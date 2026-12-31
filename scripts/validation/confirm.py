"""Repeat the 12-checkpoint, four-replica protocol without any evaluator instrumentation."""

import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from common import D, checkpoint
from summary import load, publish, read

REFERENCE_SHA = "4010652d2b65aef9e28e0293d5171e90dcb0c0e878f6f4ebac9b9fe278f22ac6"
STEPS = list(range(50, 601, 50))


def validated_rows(root, monitored):
    if monitored:
        assert load(root / "measure.json")["exit"] == 0
        assert "group of 12 checkpoints x 4 reps x 40 clips = 1920 worlds" in (root / "eval.log").read_text()
        for it in STEPS:
            target = checkpoint(it)[0]
            assert (root / target.name).resolve() == target
    rows = read(root / "eval_jax_r4.csv")
    assert [int(r["iteration"]) for r in rows] == STEPS
    for r in rows:
        score = float(r["norm_return"])
        fails = float(r["n_failed"])
        assert np.isfinite(score) and score <= 1.00001 and 0 <= fails <= 40 and (fails * 4).is_integer()
    return rows


def paths():
    root = D / "warp"
    yield root / "full-r4"
    for i in range(1, 5):
        yield root / f"confirm-{i}"


def run():
    evaluator = Path("xmimic/evaluate.py")
    assert hashlib.sha256(evaluator.read_bytes()).hexdigest() == REFERENCE_SHA
    monitor = Path(os.environ["R"]) / "scripts/monitor.py"
    for idx, dest in enumerate(paths()):
        if dest.is_dir():
            validated_rows(dest, idx > 0)
            print("Verified existing batch", idx, flush=True)
            continue
        assert idx > 0, "Run the initial full sweep first"
        work = Path(tempfile.mkdtemp(prefix=f"run-{idx}-", dir=dest.parent))
        for it in STEPS:
            ck = checkpoint(it)[0]
            (work / ck.name).symlink_to(ck)
        command = [
            sys.executable,
            str(monitor),
            str(work),
            sys.executable,
            "-m",
            "xmimic.evaluate",
            str(work),
            "--reps",
            "4",
            "--group",
            "12",
        ]
        print("Full sweep", idx, "of 4", work.name, flush=True)
        with (work / "eval.log").open("w") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        rows = validated_rows(work, True)
        work.rename(dest)
        print("Iteration 600:", rows[-1]["norm_return"], rows[-1]["n_failed"], flush=True)


def aggregate():
    details = []
    for i, root in enumerate(paths()):
        rows = validated_rows(root, i > 0)
        for source in rows:
            details.append(
                dict(
                    batch=i + 1,
                    iteration=int(source["iteration"]),
                    replicas=4,
                    norm_return=float(source["norm_return"]),
                    frame_weighted=float(source["norm_return_framew"]),
                    mean_failed=float(source["n_failed"]),
                )
            )
    assert len(details) == 60
    publish("sweeps.csv", details)
    stats = []
    for it in STEPS:
        selected = [r for r in details if r["iteration"] == it]
        values = np.asarray([r["norm_return"] for r in selected])
        stats.append(
            dict(
                iteration=it,
                batches=len(values),
                mean=values.mean(),
                minimum=values.min(),
                maximum=values.max(),
                std_sample=values.std(ddof=1),
                mean_failed=np.mean([r["mean_failed"] for r in selected]),
                at_least_082=int((values >= 0.82).sum()),
            )
        )
    publish("sweep_stats.csv", stats)


if __name__ == "__main__":
    run()
    aggregate()
