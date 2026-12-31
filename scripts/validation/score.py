"""Re-score stored closed-loop trajectories with the upstream reward and termination kernels."""

import argparse
import dataclasses
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from common import REF, D, arr, dump_json, ends, names, starts, write_csv
from xmimic.kin import Kinematics
from xmimic.mdp import MAX_STEP_REWARD, MDP
from xmimic.model import load_meta
from xmimic.motion import Motion
from xmimic.rot import mv3, quat_to_mat, rot_angle_sq
from xmimic.sim import XiLayout


def ref_motion():
    fields = json.loads((REF / "meta.json").read_text())
    fields["names"] = tuple(fields["names"])
    for field in dataclasses.fields(Motion):
        if field.name not in fields:
            fields[field.name] = jnp.asarray(arr(field.name))
    return Motion(**fields)


def scorer():
    meta = load_meta()
    feet = [meta["tracked_bodies"].index(s + "_ankle_roll_link") for s in ("left", "right")]
    kin = Kinematics(meta)
    task = MDP(kin, meta["default_joint_pos"], feet, XiLayout(meta).dim)

    @jax.jit
    def metrics(m, f, x, a, prev):
        R = quat_to_mat(x[:, 3:7])
        S = (x[:, :3], R, x[:, 36:39], mv3(R, x[:, 39:42]), x[:, 7:36], x[:, 42:])
        r, parts = task.reward(m, S, f, a, prev, terms=True)
        term = task.termination(m, S, f)
        d = S[4] - m.q[f]
        err_root = jnp.sqrt(parts["e_root_pos"])
        err_rot = jnp.sqrt(rot_angle_sq(R, m.root_R[f]))
        dz = jnp.abs(S[0][:, 2] - m.root_p[f, 2])
        tilt = jnp.abs(R[:, 2, 2] - m.root_R[f, 2, 2])
        return jnp.stack(
            (
                r,
                term,
                jnp.abs(d).mean(1),
                (d * d).mean(1),
                err_root,
                err_rot,
                jnp.sqrt(parts["e_body_pos"]),
                dz,
                tilt,
            ),
            1,
        )

    return metrics


def score(directory, fn, m):
    with np.load(directory / "trace.npz") as z:
        ids, first, steps, counts, failed, post, a = (
            z[k] for k in ("ids", "first", "steps", "counts", "failed", "post", "a")
        )
        slip = z["slip"] if "slip" in z else None
    assert (
        len(ids) == len(counts)
        and np.all((counts > 0) & (counts <= steps))
        and np.all(failed | (counts == steps))
    )
    assert np.all(first >= starts[ids]) and np.all(first + steps <= ends[ids])
    assert post.shape == (sum(counts), 71) and a.shape == (sum(counts), 29)
    assert np.isfinite(post).all() and np.isfinite(a).all()
    norm = np.linalg.norm(post[:, 3:7], axis=1)
    assert np.max(np.abs(norm - 1)) < 0.001
    f = np.concatenate(
        [np.arange(s + 1, s + c + 1, dtype=np.int32) for s, c in zip(first, counts, strict=True)]
    )
    offsets = np.r_[0, np.cumsum(counts)]
    prev = np.roll(a, 1, axis=0)
    prev[offsets[:-1]] = 0
    data = []
    block = 4096
    for i in range(0, len(f), block):
        ix = np.minimum(np.arange(i, i + block), len(f) - 1)
        data.append(np.array(fn(m, f[ix], post[ix], a[ix], prev[ix]))[: len(f) - i])
    metrics = np.concatenate(data)
    assert np.isfinite(metrics).all()
    assert np.array_equal(np.flatnonzero(metrics[:, 1]), offsets[1:][failed] - 1), "termination mismatch"
    rows = []
    for i, c in enumerate(ids):
        values = metrics[offsets[i] : offsets[i + 1]]
        reward = values[:, 0]
        total = float(np.cumsum(reward, dtype="f4")[-1])
        ret = total / (float(steps[i]) * MAX_STEP_REWARD)
        assert ret <= 1.00001
        sl = slip[i] if slip is not None else None
        row = dict(
            world=i,
            clip=names[c],
            start=int(first[i] - starts[c]),
            steps=int(steps[i]),
            played=int(counts[i]),
            failed=int(failed[i]),
            fail_height=int(values[-1, 7] > 0.25),
            fail_tilt=int(values[-1, 8] > 0.8),
            norm_return=ret,
            raw_return=total,
            joint_mae_rad=float(values[:, 2].mean()),
            joint_rmse_rad=float(np.sqrt(values[:, 3].mean())),
            root_err_m=float(values[:, 4].mean()),
            root_end_m=float(values[-1, 4]),
            root_angle_deg=float(np.rad2deg(values[:, 5].mean())),
            body_rms_m=float(values[:, 6].mean()),
            height_mae_m=float(values[:, 7].mean()),
            slip_m=float(sl[0]) if sl is not None else "",
            foot_contact_s=float(sl[1]) if sl is not None else "",
        )
        rows.append(row)
    write_csv(directory / "clips.csv", rows)
    result = aggregate(rows)
    dump_json(directory / "score.json", result)
    print(
        directory.relative_to(D), result["n"], round(result["norm_return"], 6), result["failures"], flush=True
    )
    return result


def aggregate(rows):
    def total(field):
        return sum(float(r[field]) for r in rows)

    n = len(rows)
    fail = int(total("failed"))
    t = total("played")
    duration = total("steps")
    out = dict(
        n=n,
        norm_return=total("norm_return") / n,
        frame_weighted=total("raw_return") / (duration * MAX_STEP_REWARD),
        failures=fail,
        completion=(n - fail) / n,
        played_steps=int(t),
        planned_steps=int(duration),
        coverage=t / duration,
    )
    for field in (
        "joint_mae_rad",
        "joint_rmse_rad",
        "root_err_m",
        "root_angle_deg",
        "body_rms_m",
        "height_mae_m",
    ):
        out[field] = total(field) / n
    if rows[0]["slip_m"] != "":
        out.update(
            slip_m_per_clip=total("slip_m") / n,
            slip_m_per_foot_s=total("slip_m") / max(1.0e-12, total("foot_contact_s")),
        )
    out["failed_clips"] = [r["clip"] for r in rows if int(r["failed"])]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    fn = scorer()
    m = ref_motion()
    for path in a.paths:
        for trace in sorted(path.rglob("trace.npz")):
            if not (trace.parent / "run.json").is_file():
                continue
            if (trace.parent / "score.json").exists() and not a.force:
                continue
            score(trace.parent, fn, m)
