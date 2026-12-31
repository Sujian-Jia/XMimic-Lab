"""Read per-clip returns after the pinned evaluator has finished its JIT scan."""

import argparse
import hashlib
import importlib.util
import json
import subprocess
import time
from pathlib import Path

import numpy as np
from common import SRC, D, checkpoint, dump_json, names, write_csv


def batch(mode):
    if mode == "full":
        return [(str(i), i, SRC) for i in range(50, 601, 50)]
    if mode == "repeat":
        return [(f"copy{i}", 600, SRC) for i in range(12)]
    if mode == "solo":
        return [("600", 600, SRC)]
    if mode == "folds":
        folds = json.loads((D / "folds.json").read_text())
        jobs = []
        for key, spec in folds.items():
            root = D / "folds" / key
            source = Path((root / "completed").read_text().strip())
            assert source.parent == root
            cfg = json.loads((source / "args.json").read_text())
            assert Path(cfg["bones_store"]) == root / "store"
            actual = json.loads((root / "store/compact/meta.json").read_text())
            assert actual["names"] == spec["train"] and not set(spec["test"]) & set(actual["names"])
            assert actual["library_sha256"] == spec["states_sha256"]
            assert spec["states_sha256"][:12] in (source / "train.log").read_text()
            jobs.append((key, 600, source))
        return jobs + [("seen", 600, SRC)]
    raise ValueError(mode)


def run(args):
    jobs = batch(args.mode)
    dest = D / "warp" / f"{args.mode}-r{args.reps}"
    dest.mkdir(exist_ok=True, parents=True)
    manifest = []
    for i, (label, it, src) in enumerate(jobs):
        ck, sha, cfg = checkpoint(it, src)
        link = dest / f"ckpt_{i:06d}.npz"
        if not link.exists():
            link.symlink_to(ck)
        assert link.resolve() == ck
        manifest.append(dict(label=label, iteration=it, sha256=sha))
    assert len(jobs) == len(list(dest.glob("ckpt_*.npz")))
    dump_json(dest / "manifest.json", manifest)
    if args.check:
        return
    if (dest / "run.json").exists():
        raise FileExistsError(f"Already complete: {dest}")
    busy = subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
    )
    if busy.strip():
        raise RuntimeError("GPU already in use")
    original = Path("xmimic/evaluate.py")
    assert (
        hashlib.sha256(original.read_bytes()).hexdigest()
        == "4010652d2b65aef9e28e0293d5171e90dcb0c0e878f6f4ebac9b9fe278f22ac6"
    )
    code = original.read_text()
    marker = "        for m, (f, (_, _, mt)) in enumerate(zip(grp, cks)):"
    assert code.count(marker) == 1
    # No changes to compiled code, reductions or grouping. Only copy values already on the host.
    addition = '        np.savez(os.path.join(args.run_dir, "returns.npz"), ret=ret, failed=failed, norm=norm, names=motion.names)\n'
    snapshot = dest / "inspect_eval.py"
    snapshot.write_text(code.replace(marker, addition + marker))
    spec = importlib.util.spec_from_file_location("xmimic.inspect_eval", snapshot)
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    t0 = time.monotonic()
    evaluator.main([str(dest), "--reps", str(args.reps), "--motion_dir", "data/lafan1_g1"])
    seconds = time.monotonic() - t0
    with np.load(dest / "returns.npz") as z:
        assert z["names"].tolist() == names
        norm = z["norm"]
        failed = z["failed"]
    assert norm.shape == (len(jobs), args.reps, 40) and failed.shape == norm.shape and np.isfinite(norm).all()
    assert norm.max() < 1.0001
    rows = []
    for i, (label, it, _) in enumerate(jobs):
        for rep in range(args.reps):
            for c, clip in enumerate(names):
                rows.append(
                    dict(
                        model=label,
                        iteration=it,
                        rep=rep,
                        clip=clip,
                        norm_return=float(norm[i, rep, c]),
                        failed=int(failed[i, rep, c]),
                    )
                )
    write_csv(dest / "clips.csv", rows)
    dump_json(
        dest / "run.json", dict(seconds=seconds, models=len(jobs), clips=40, reps=args.reps, mode=args.mode)
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["folds", "full", "repeat", "solo"])
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--check", action="store_true")
    run(ap.parse_args())
