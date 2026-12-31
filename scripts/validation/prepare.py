"""Build leak-free training stores and the 50 Hz evaluation cache from verified CSV files."""

import dataclasses
import hashlib
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from xmimic.bones_benchmark import check_training_store
from xmimic.compact_motion import _build_bins_np, load_bones_store
from xmimic.kin import Kinematics
from xmimic.model import load_model
from xmimic.motion import load_motion
from xmimic.rot import mat_to_quat, mv3, tr3

D = Path(os.environ["D"])


def digest(x):
    with tempfile.TemporaryFile(dir=D) as file:
        np.save(file, x, allow_pickle=False)
        file.seek(0)
        return hashlib.file_digest(file, "sha256").hexdigest()


def store(path, names, lengths, x):
    first = (lengths.cumsum() - lengths).astype("i4")
    last = first + lengths - 1
    ids, clips, starts, bins, _ = _build_bins_np(lengths, first)
    h = digest(x)
    dest = path / "compact"
    dest.mkdir(parents=True, exist_ok=True)
    arrays = dict(
        root_p=x[:, :3],
        rest_fp16=x[:, 3:].astype("f2"),
        clip_start=first,
        clip_end=last,
        clip_id=ids,
        bin_clip=clips,
        bin_start=starts,
        frame_bin=bins,
    )
    for name, val in arrays.items():
        np.save(dest / name, val, allow_pickle=False)
    meta = dict(
        names=names, num_frames=len(x), num_bins=len(clips), num_joints=29, library_sha256=h, is_compact=True
    )
    report = dict(
        library="lafan1_g1",
        clips=len(names),
        frames=len(x),
        intervals=len(clips),
        ordered_names_sha256=hashlib.sha256("\n".join(names).encode()).hexdigest(),
        states_sha256=h,
    )
    (dest / "meta.json").write_text(json.dumps(meta) + "\n")
    (path / "selection.json").write_text(json.dumps(report, indent=1) + "\n")
    actual = load_bones_store(str(path))
    check_training_store(SimpleNamespace(bones_store=path, bones_clip_list="", bones_limit=0), actual)
    assert list(actual.names) == names
    for k, v in arrays.items():
        assert np.array_equal(np.asarray(getattr(actual, k)), v), k
    return report


def main():
    _, meta = load_model()
    feet = [meta["tracked_bodies"].index(side + "_ankle_roll_link") for side in ("left", "right")]
    motion = load_motion("data/lafan1_g1", Kinematics(meta), feet)
    n = motion.num_frames
    assert (len(set(motion.names)), n, motion.num_joints) == (40, 441140, 29)
    x = np.concatenate(
        [
            np.asarray(getattr(motion, k)).reshape(n, -1)
            for k in ("root_p", "root_R", "root_v", "root_w", "q", "qd")
        ],
        1,
    )
    assert x.shape == (441140, 76) and np.isfinite(x).all()
    original = json.loads(Path("data/lafan1_compact/compact/meta.json").read_text())
    print("SHA256 of full reference", digest(x), flush=True)
    assert digest(x) == original["library_sha256"] and list(motion.names) == original["names"]
    ref = D / "ref"
    ref.mkdir(exist_ok=True)
    scalars = {}
    for field in dataclasses.fields(motion):
        value = getattr(motion, field.name)
        if hasattr(value, "shape"):
            np.save(ref / field.name, np.asarray(value))
        else:
            scalars[field.name] = value
    (ref / "meta.json").write_text(json.dumps(scalars))
    start = np.asarray(motion.clip_start)
    lengths = np.asarray(motion.clip_end) - start + 1
    p, R, v, w, q, qd = motion.ref_state(start)
    np.save(ref / "init", np.asarray(jnp.concatenate([p, mat_to_quat(R), q, v, mv3(tr3(R), w), qd], axis=1)))
    names = list(motion.names)
    groups = {f"subject{i}": [s for s in names if s.endswith(f"_subject{i}")] for i in range(1, 6)}
    for label, prefix in dict(
        dance=("dance",),
        fall=("fallAndGetUp",),
        fight=("fight",),
        jumps=("jumps",),
        run=("run", "sprint"),
        walk=("walk",),
    ).items():
        groups[label] = [s for s in names if s.startswith(prefix)]
    for name in names:
        assert sum(name in g for label, g in groups.items() if label.startswith("subject")) == 1
        assert sum(name in g for label, g in groups.items() if not label.startswith("subject")) == 1
    folds = {}
    for fold, test in groups.items():
        train = [s for s in names if s not in test]
        indices = [names.index(s) for s in train]
        mask = np.isin(np.asarray(motion.clip_id), indices)
        assert not set(train) & set(test) and len(set(train + test)) == 40
        report = store(D / "folds" / fold / "store", train, lengths[indices], x[mask])
        folds[fold] = dict(train=train, test=test, **report)
        print(fold, len(train), len(test), report["frames"], report["states_sha256"][:12])
    (D / "folds.json").write_text(json.dumps(folds, indent=2) + "\n")
    # Precompute goals with the upstream routine. No policy sees another clip's frames.
    goals = np.lib.format.open_memmap(ref / "goals.npy", mode="w+", shape=(n, 730), dtype="f4")
    calc = jax.jit(lambda m, f: m.goal(f, 10))
    for i in range(0, n, 8192):
        size = min(n - i, 8192)
        goals[i : i + size] = np.asarray(calc(motion, jnp.minimum(jnp.arange(8192) + i, n - 1)))[:size]
    goals.flush()
    assert np.isfinite(goals).all()
    print("Reference ready", goals.shape)


if __name__ == "__main__":
    main()
