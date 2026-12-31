"""Backend-neutral, frozen-policy rollouts with real simulator feedback."""

import argparse
import os
import subprocess
import time

import numpy as np
import torch
from actor import Actor, References
from common import D, arr, dump_json, ends, init, names, save_trace, starts, term


def options():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda:0", choices=["cpu", "cuda:0"])
    p.add_argument("--iterations", nargs="+", type=int, default=[600, 500, 250])
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--limit", type=int, default=99999)
    p.add_argument("--clips", nargs="+", choices=names, default=names)
    p.add_argument("--folder", required=True)
    args = p.parse_args()
    if args.reps < 1 or args.limit < 1 or not args.folder.replace("-", "").isalnum():
        p.error("positive count and a simple output directory name required")
    if args.device.startswith("cuda"):
        busy = subprocess.check_output(
            ["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
        )
        if any(pid.strip() != str(os.getpid()) for pid in busy.splitlines() if pid.strip()):
            raise RuntimeError("GPU busy. Retry after the other computation finishes.")
    return args


class Controller:
    def __init__(self, policy, ids, ref):
        self.ref = ref
        self.policy = policy
        dev = policy.device
        n = len(ids)
        self.h = torch.zeros((n, 10, 99), device=dev)
        self.prev = torch.zeros((n, 29), device=dev)
        self.f = torch.tensor(starts[ids], device=dev, dtype=torch.long)
        self.end = torch.tensor(ends[ids], device=dev, dtype=torch.long)
        self.fresh = torch.ones((), device=dev, dtype=torch.bool)
        self.x = torch.tensor(init[ids], device=dev)
        self.graph = None
        if dev.startswith("cuda"):
            for _ in range(4):
                self.forward()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                self.out = self.forward()

    def forward(self):
        return self.policy.step(self.x, self.h, self.prev, self.f, self.end, self.ref, self.fresh)

    def __call__(self, x):
        self.x.copy_(x)
        if self.graph is not None:
            self.graph.replay()
            h, a, u = self.out
        else:
            h, a, u = self.forward()
        self.h.copy_(h)
        self.prev.copy_(a)
        self.f.copy_(torch.minimum(self.f + 1, self.end - 1))
        self.fresh.zero_()
        return a, u


@torch.no_grad()
def run(args, sim, ids):
    ref = References(args.device)
    p, R = arr("root_p"), arr("root_R")
    first = starts[ids]
    steps = np.minimum(args.limit, ends[ids] - first)
    n = len(ids)
    assert min(steps) > 0 and n > 0
    for it in args.iterations:
        dest = D / args.folder / str(it) / "base"
        dest.mkdir(parents=True, exist_ok=True)
        policy = Actor(it, args.device)
        info = dict(
            **sim.info,
            device=args.device,
            iteration=it,
            sha256=policy.sha,
            clips=args.clips,
            reps=args.reps,
            limit=args.limit,
            torch=torch.__version__,
        )
        if (dest / "run.json").exists():
            import json

            old = json.loads((dest / "run.json").read_text())
            assert all(old[k] == v for k, v in info.items()) and (dest / "trace.npz").exists()
            continue
        t0 = time.monotonic()
        controller = Controller(policy, ids, ref)
        x0 = torch.tensor(init[ids], device=args.device)
        x = sim.reset(x0)
        reset_err = float((x - x0).abs().max().item())
        print("Reset max error", reset_err, flush=True)
        assert reset_err < 0.001
        active = np.ones(n, bool)
        failed = np.zeros(n, bool)
        counts = np.zeros(n, np.int32)
        post = np.zeros((max(steps), n, 71), "f4")
        actions = np.zeros((max(steps), n, 29), "f4")
        for t in range(max(steps)):
            a, u = controller(x)
            x = sim.step(u, active)
            data = torch.cat([x, a], 1).cpu().numpy()
            post[t] = data[:, :71]
            actions[t] = data[:, 71:]
            if not np.isfinite(data).all():
                raise RuntimeError(f"Nonfinite values at step {t}")
            f = first + np.minimum(t + 1, steps)
            counts += active
            failed |= active & term(data[:, :71], p[f, 2], R[f, 2, 2])
            active &= (~failed) & (counts < steps)
            if t in (0, 100, 500) or (t + 1) % 2000 == 0:
                print(
                    it,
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
        extras = {"slip": sim.engine.slip} if hasattr(sim, "engine") else {}
        save_trace(dest, ids, post, actions, counts, failed, first, steps, initial=init[ids], **extras)
        dump_json(
            dest / "run.json",
            dict(
                **info,
                reset_err=reset_err,
                seconds=time.monotonic() - t0,
                episodes=n,
                n_failed=int(failed.sum()),
                steps=int(counts.sum()),
            ),
        )
        print(dest, "done", failed.sum(), "failed", round(time.monotonic() - t0, 2), "s", flush=True)


def worlds(args):
    return np.tile([names.index(s) for s in args.clips], args.reps)
