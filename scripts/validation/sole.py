"""Compare foot motion using a common geometric proxy, without equating it to force-based slip."""

import jax
import jax.numpy as jnp
import mujoco as mj
import numpy as np
from common import D, dump_json
from summary import OUT, publish, read
from xmimic.kin import Kinematics
from xmimic.model import load_model
from xmimic.rot import mv3, quat_to_mat


def calculator():
    m, meta = load_model()
    kin = Kinematics(meta)
    feet = ["left_ankle_roll_link", "right_ankle_roll_link"]
    tracked = np.array([meta["tracked_bodies"].index(k) for k in feet])
    geoms = np.array(
        [
            [
                g
                for g in meta["robot_geom_ids"]
                if (m.geom_contype[g] or m.geom_conaffinity[g])
                and m.geom_bodyid[g] == m.body("robot/" + key).id
            ]
            for key in feet
        ]
    )
    assert geoms.shape == (2, 4) and (m.geom_type[geoms] == mj.mjtGeom.mjGEOM_SPHERE).all()
    assert np.allclose(m.geom_size[geoms, 0], 0.005)
    centers = jnp.asarray(m.geom_pos[geoms], dtype=jnp.float32)
    down = jnp.array([0.0, 0.0, -0.005], dtype=jnp.float32)

    @jax.jit
    def geometry(x):
        r = quat_to_mat(x[:, 3:7])
        pos, rot, vel, w = kin.forward(x[:, :3], r, x[:, 36:39], mv3(r, x[:, 39:42]), x[:, 7:36], x[:, 42:])
        offset = jnp.einsum("nfij,fkj->nfki", rot[:, tracked], centers) + down
        h = pos[:, tracked][:, :, None, 2] + offset[..., 2]
        v = vel[:, tracked][:, :, None, :] + jnp.cross(w[:, tracked][:, :, None, :], offset)
        return jnp.stack([h, v[..., 0], v[..., 1]], axis=-1)

    # Independent 40-state check using native geom positions and world velocities.
    with np.load(D / "native/600/base/trace.npz") as trace:
        x = trace["post"][trace["counts"].cumsum() - 1]
    candidate = np.asarray(geometry(x))
    actual = np.empty_like(candidate)
    state = mj.MjData(m)
    twist = np.empty(6)
    for i, frame in enumerate(x):
        state.qpos[:] = frame[:36]
        state.qvel[:] = frame[36:]
        mj.mj_forward(m, state)
        for index, g in np.ndenumerate(geoms):
            mj.mj_objectVelocity(m, state, mj.mjtObj.mjOBJ_GEOM, int(g), twist, 0)
            v = twist[3:] + np.cross(twist[:3], [0, 0, -0.005])
            actual[(i,) + index] = [state.geom_xpos[g, 2] - 0.005, v[0], v[1]]
    error = np.abs(candidate - actual)
    audit = dict(
        poses=len(x),
        points=geoms.size,
        max_height_m=float(error[..., 0].max()),
        max_velocity_mps=float(error[..., 1:].max()),
    )
    print("Sole check", audit, flush=True)
    assert audit["max_height_m"] < 2e-5 and audit["max_velocity_mps"] < 0.0002
    dump_json(D / "sole-check.json", audit)
    return geometry


def compare():
    fk = calculator()
    results = []
    for run in read(OUT / "backends.csv"):
        name, it = run["backend"], run["iteration"]
        root = D / name / it / "base"
        with np.load(root / "trace.npz") as z:
            x = z["post"]
            episodes = len(z["counts"])
        assert episodes == int(run["replicas"]) * 40
        total = np.zeros((3, 2))
        levels = (0.0, 0.002, 0.005)
        block = 8192
        for i in range(0, len(x), block):
            sample = x[i : i + block]
            g = np.asarray(fk(x[np.minimum(np.arange(i, i + block), len(x) - 1)]))[: len(sample)]
            assert np.isfinite(g).all()
            v = np.linalg.norm(g[..., 1:].astype("f8"), axis=-1)
            for j, zmax in enumerate(levels):
                mask = g[..., 0] <= zmax
                n = mask.sum(-1)
                # Give each near-ground foot equal weight per sample.
                total[j, 0] += np.sum((v * mask).sum(-1) / np.maximum(n, 1))
                total[j, 1] += (n > 0).sum()
        assert np.all(np.diff(total[:, 1]) >= 0)
        for threshold, (speed_sum, frames) in zip(levels, total, strict=True):
            results.append(
                dict(
                    backend=name,
                    iteration=it,
                    max_height_mm=int(threshold * 1000),
                    foot_seconds_per_clip=frames * 0.02 / episodes,
                    travel_m_per_clip=speed_sum * 0.02 / episodes,
                    horizontal_speed_mps=speed_sum / frames if frames > 0 else "",
                )
            )
        print(name, it, results[-2]["horizontal_speed_mps"], flush=True)
    publish("sole.csv", results)


if __name__ == "__main__":
    compare()
