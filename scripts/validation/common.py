"""Local files and trace conventions shared by the three simulation adapters."""

import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

D = Path(os.environ["D"])
SRC = Path(os.environ["SRC"])
V = Path(os.environ["V"])
REF = D / "ref"


def arr(key):
    return np.load(REF / (key + ".npy"), mmap_mode="r", allow_pickle=False)


names = json.loads((REF / "meta.json").read_text())["names"]
starts = arr("clip_start")
ends = arr("clip_end")
init = arr("init")
lengths = ends - starts


def checkpoint(iteration=600, source=SRC):
    ck = source / f"ckpt_{iteration:06d}.npz"
    expected = {k: h for h, k in (s.split() for s in (source / "weights.sha256").read_text().splitlines())}
    with ck.open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    if actual != expected[ck.name]:
        raise ValueError(f"Unexpected hash {ck}")
    with np.load(ck) as z:
        meta = json.loads(str(z["meta"]))
    cfg = meta["args"]
    assert meta["iteration"] == iteration
    assert (
        cfg["hist"],
        cfg["goal_frames"],
        cfg["pi_body"],
        cfg["pi_skip"],
        cfg["obs_mode"],
        cfg["settled_starts"],
    ) == (10, 10, 3, 3, "default", 0)
    return ck, actual, cfg


def dump_json(target, obj):
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(target)


def write_csv(target, rows):
    assert rows
    tmp = target.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(target)


def save_trace(dest, ids, x, a, counts, failed, first, steps, **extra):
    # x[t] is [qpos(36), qvel(35)] *after* applying a[t]. Initial states are separate.
    assert np.all((counts > 0) & (counts <= steps))
    ix = np.arange(x.shape[0])[:, None] < counts
    post = x.transpose(1, 0, 2)[ix.T]
    control = a.transpose(1, 0, 2)[ix.T]
    assert np.isfinite(post).all() and np.isfinite(control).all()
    tmp = dest / "trace.tmp.npz"
    np.savez(
        tmp, post=post, a=control, ids=ids, counts=counts, failed=failed, first=first, steps=steps, **extra
    )
    tmp.replace(dest / "trace.npz")


def term(x, ref_z, ref_zz):
    quat = x[:, 3:7]
    zz = 1 - 2 * (quat[:, 1:3] ** 2).sum(1) / (quat**2).sum(1)
    return (np.abs(x[:, 2] - ref_z) > 0.25) | (np.abs(zz - ref_zz) > 0.8)
