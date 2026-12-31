"""Native MuJoCo at 200 Hz, frozen upstream JAX observation/actor at 50 Hz on CPU."""

import argparse
import json
import time
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import mujoco as mj
import numpy as np
from common import (
    D,
    arr,
    checkpoint,
    dump_json,
    ends,
    init,
    names,
    save_trace,
    starts,
    term,
)
from engine import Physics
from xmimic.evaluate import load_ckpt
from xmimic.kin import Kinematics
from xmimic.mdp import MDP
from xmimic.model import load_model
from xmimic.motion import GOAL_Q_OFFSET
from xmimic.rot import mv3, quat_to_mat
from xmimic.sim import DECIMATION, XiLayout

from xmimic import nets


def scenarios():
    plans = {"base": {}}
    for delay in (20, 40, 60):
        plans[f"delay{delay}"] = dict(delay=delay // 20)
    for delay in (5, 10, 15, 25, 30, 35):
        plans[f"delay{delay}"] = dict(delay=delay // 20, partial=(delay % 20) // 5)
    for mu in (0.3, 0.5, 0.8, 1.2):
        plans[f"mu{mu:.1f}"] = dict(mu=mu)
    for mass in (0.90, 0.95, 1.05, 1.1):
        plans[f"mass{mass:.2f}"] = dict(mass=mass)
    for amp in (60, 120, 200):
        for key, xy in dict(xp=(1, 0), xm=(-1, 0), yp=(0, 1), ym=(0, -1)).items():
            plans[f"push{amp}{key}"] = dict(force=[amp * xy[0], amp * xy[1], 0], onset=100, duration=5)
    for seed in (0, 1, 2):
        for level in (0.5, 1.0, 2.0):
            plans[f"noise{level:.1f}s{seed}"] = dict(noise=level, seed=seed)
            plans[f"init{level:.1f}s{seed}"] = dict(initial=level, seed=seed)
    return plans


def make_actor(ck, cfg, m, meta):
    params, bufs, _ = load_ckpt(ck)
    nets.configure(cfg)
    feet = [meta["tracked_bodies"].index(s + "_ankle_roll_link") for s in ("left", "right")]
    task = MDP(Kinematics(meta), meta["default_joint_pos"], feet, XiLayout(meta).dim)
    act = meta["actuator_of_joint"]
    q0, scale = (jnp.asarray(meta[k], dtype=jnp.float32) for k in ("default_joint_pos", "action_scale"))
    ratio = jnp.asarray(-m.actuator_biasprm[act, 2] / m.actuator_gainprm[act, 0], dtype=jnp.float32)
    prior = (GOAL_Q_OFFSET, q0, scale, cfg["action_prior_rho"], ratio)

    @jax.jit
    def infer(x, h, prev, g, rR, fresh, noise):
        R = quat_to_mat(x[:, 3:7])
        S = (x[:, :3], R, x[:, 36:39], mv3(R, x[:, 39:42]), x[:, 7:36], x[:, 42:])
        o = (
            task.obs(
                SimpleNamespace(root_R=rR), S, prev, jnp.zeros((len(x), task.xi_dim)), jnp.arange(len(x))
            )
            + noise
        )
        h = jnp.where(fresh, o[:, None], jnp.concatenate([h[:, 1:], o[:, None]], axis=1))
        a = nets.pi_apply(params, bufs, h, g, prior)
        return h, a, q0 + scale * a

    return infer, task.obs_noise


def rollout(dest, spec, infer, noise_width, ids, start, steps, threads, info):
    t0 = time.monotonic()
    dest.mkdir(exist_ok=True, parents=True)
    n = len(ids)
    rng = np.random.default_rng(spec.get("seed", 0))
    first = starts[ids] + start
    steps = np.minimum(steps, ends[ids] - first)
    if np.any(steps < 1):
        raise ValueError("Invalid rollout interval")
    x = init[ids].copy()
    p = arr("root_p")
    R = arr("root_R")
    g = arr("goals")
    if np.any(start):
        from xmimic.rot import mat_to_quat, tr3

        x = np.asarray(
            jnp.concatenate(
                [
                    p[first],
                    mat_to_quat(jnp.asarray(R[first])),
                    arr("q")[first],
                    arr("root_v")[first],
                    mv3(tr3(jnp.asarray(R[first])), jnp.asarray(arr("root_w")[first])),
                    arr("qd")[first],
                ],
                1,
            )
        ).copy()
    if "initial" in spec:
        x[:, 7:36] += rng.uniform(-0.05, 0.05, (n, 29)) * spec["initial"]
        x[:, 42:] += rng.uniform(-0.5, 0.5, (n, 29)) * spec["initial"]
    initial = x.copy()
    env = Physics(x, threads, mu=spec.get("mu", 1.0), mass=spec.get("mass", 1.0))
    active = np.ones(n, bool)
    failed = np.zeros(n, bool)
    counts = np.zeros(n, np.int32)
    h = jnp.zeros((n, 10, 99))
    prev = jnp.zeros((n, 29))
    post = np.zeros((max(steps), n, 71), "f4")
    actions = np.zeros((max(steps), n, 29), "f4")
    noise = np.zeros((n, 99), "f4")
    force = np.zeros((n, 3), "f4")
    delay = spec.get("delay", 0)
    previous = np.ascontiguousarray(x[:, 7:36])
    queue = [previous] * delay
    partial = spec.get("partial", 0)
    for t in range(max(steps)):
        f = first + np.minimum(t, steps - 1)
        if "noise" in spec:
            noise[:] = rng.uniform(-1.0, 1.0, noise.shape) * noise_width * spec["noise"]
        h, prev, target = infer(x, h, prev, g[f], R[f], t == 0, noise)
        queue.append(np.ascontiguousarray(target))
        if "force" in spec:
            if t == spec["onset"]:
                force[:] = spec["force"]
            if t == spec["onset"] + spec["duration"]:
                force.fill(0)
        if partial:
            env.step(active, previous, force, partial)
        previous = queue.pop(0)
        x = env.step(active, previous, force, DECIMATION - partial)
        post[t] = x
        actions[t] = np.asarray(prev)
        counts += active
        failed |= active & term(x, p[f + 1, 2], R[f + 1, 2, 2])
        active &= (~failed) & (counts < steps)
        if t in (0, 100, 500) or (t + 1) % 2000 == 0:
            print(
                dest.name,
                t + 1,
                "active",
                active.sum(),
                "failed",
                failed.sum(),
                round(time.monotonic() - t0, 2),
                "s",
                flush=True,
            )
        if not active.any():
            break
    for d, k in zip(env.worlds, counts, strict=True):
        assert abs(d.time - k * 0.02) < 1e-6
    save_trace(dest, ids, post, actions, counts, failed, first, steps, initial=initial, slip=env.slip)
    summary = dict(
        **info,
        spec=spec,
        seconds=time.monotonic() - t0,
        episodes=n,
        n_failed=int(failed.sum()),
        steps=int(counts.sum()),
    )
    dump_json(dest / "run.json", summary)
    print(dest, "done", summary["n_failed"], "failed", round(summary["seconds"], 2), "s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, nargs="+", default=[600])
    parser.add_argument("--cases", nargs="+", default=["base"])
    parser.add_argument("--threads", type=int, default=7)
    parser.add_argument("--limit", type=int, default=99999)
    parser.add_argument("--folder", default="native")
    parser.add_argument("--clips", nargs="+", default=names)
    parser.add_argument("--start", type=int, nargs="+", default=[0])
    args = parser.parse_args()
    if (
        not args.folder.replace("-", "").isalnum()
        or args.threads < 1
        or args.limit < 1
        or min(args.start) < 0
    ):
        parser.error("positive length, non-negative start and simple folder name required")
    plans = scenarios()
    assert jax.default_backend() == "cpu"
    ids = np.array([names.index(s) for s in args.clips])
    for iteration in args.iterations:
        ck, digest, cfg = checkpoint(iteration)
        actor, width = make_actor(ck, cfg, *load_model())
        for label in plans if args.cases == ["all"] else args.cases:
            dest = D / args.folder / str(iteration) / label
            info = dict(
                backend="MuJoCo CPU",
                mujoco=mj.__version__,
                jax=jax.__version__,
                iteration=iteration,
                sha256=digest,
                clips=args.clips,
                start=args.start,
                limit=args.limit,
                threads=args.threads,
            )
            if (dest / "run.json").exists():
                old = json.loads((dest / "run.json").read_text())
                assert (
                    all(old[k] == v for k, v in info.items())
                    and old["spec"] == plans[label]
                    and (dest / "trace.npz").exists()
                )
                continue
            rollout(
                dest, plans[label], actor, width, ids, np.array(args.start), args.limit, args.threads, info
            )
