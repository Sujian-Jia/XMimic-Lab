"""Independent serial substep replay of the native traces. No batched wrapper or actor."""

import json

import mujoco as mj
import numpy as np
from common import D, write_csv
from xmimic.model import load_model


def replay(path):
    cfg = json.loads((path / "run.json").read_text())["spec"]
    m, meta = load_model()
    torso = m.body("robot/torso_link").id
    m.geom_friction[meta["robot_geom_ids"] + meta["ground_geom_ids"], 0] = cfg.get("mu", 1.0)
    if "mass" in cfg:
        m.body_mass[torso] *= cfg["mass"]
        m.body_inertia[torso] *= cfg["mass"]
        mj.mj_setConst(m, mj.MjData(m))
    q0 = np.asarray(meta["default_joint_pos"], dtype="f4").astype("f8")
    alpha = np.asarray(meta["action_scale"], dtype="f4").astype("f8")
    with np.load(path / "trace.npz") as z:
        counts = z["counts"]
        initial = z["initial"]
        post = z["post"]
        actions = z["a"]
        ix = np.r_[0, counts.cumsum()]
    delay = cfg.get("delay", 0) * 4 + cfg.get("partial", 0)
    actual = []
    # Up to 3.1 s per motion family, including both edges of any 100 ms pulse.
    for world in [0, 10, 15, 20, 23, 35]:
        if world >= len(counts):
            continue
        d = mj.MjData(m)
        x = initial[world]
        d.qpos[:] = x[:36]
        d.qvel[:] = x[36:]
        d.ctrl[:] = x[7:36]
        tmax = min(counts[world], 155)
        ctrl = (q0 + alpha * actions[ix[world] : ix[world] + tmax].astype("f8")).astype("f4")
        for step in range(tmax * 4):
            cmd = (step - delay) // 4
            d.ctrl[:] = x[7:36] if cmd < 0 else ctrl[cmd]
            if "force" in cfg:
                d.xfrc_applied[torso, :3] = (
                    cfg["force"] if cfg["onset"] * 4 <= step < (cfg["onset"] + cfg["duration"]) * 4 else 0.0
                )
            mj.mj_step(m, d)
            if step % 4 == 3:
                err = np.abs(np.r_[d.qpos, d.qvel].astype("f4") - post[ix[world] + step // 4])
                actual.append(err.max())
    print(path.parent.name, path.name, "checked", len(actual), "steps, max error", max(actual))
    return dict(iteration=path.parent.name, case=path.name, n=len(actual), max_error=float(max(actual)))


if __name__ == "__main__":
    cases = sorted(f.parent for f in (D / "native").glob("*/*/run.json"))
    rows = [replay(case) for case in cases]
    write_csv(D / "replay.csv", rows)
    assert max(r["max_error"] for r in rows) < 1e-6
