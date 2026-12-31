"""Create the public aggregates. Per-clip results, weights and trajectories stay local."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from common import D, checkpoint, ends, names, starts, write_csv

OUT = D / "share"


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def load(path):
    return json.loads(path.read_text())


def publish(filename, rows):
    if not rows:
        return

    def clean(value):
        if isinstance(value, (np.floating, float)):
            assert np.isfinite(value)
            return f"{value:.9g}" if filename in ("checks.csv", "pairs.csv", "drift.csv") else f"{value:.6f}"
        return value

    write_csv(OUT / filename, [{k: clean(v) for k, v in row.items()} for row in rows])
    print(filename, len(rows))


def stats(rows):
    return np.mean([float(r["norm_return"]) for r in rows]), sum(int(r["failed"]) for r in rows)


def checked(root, iteration, reps=1):
    run = load(root / "run.json")
    assert run["sha256"] == checkpoint(iteration)[1]
    rows = read(root / "clips.csv")
    assert [r["clip"] for r in rows] == names * reps
    assert all(
        int(r["start"]) == 0 and int(r["steps"]) == ends[i % 40] - starts[i % 40] for i, r in enumerate(rows)
    )
    agg = load(root / "score.json")
    score, fail = stats(rows)
    assert abs(agg["norm_return"] - score) < 1.0e-8 and agg["failures"] == fail and agg["n"] == 40 * reps
    assert run["n_failed"] == fail and run["steps"] == agg["played_steps"]
    return rows, agg


fields = (
    "norm_return",
    "frame_weighted",
    "coverage",
    "joint_mae_rad",
    "joint_rmse_rad",
    "root_err_m",
    "root_angle_deg",
    "body_rms_m",
    "height_mae_m",
    "slip_m_per_clip",
    "slip_m_per_foot_s",
)


def platforms(partial):
    table = []
    for backend, iterations in [
        ("native", (250, 500, 600)),
        ("mjlab-gpu", (250, 500, 600)),
        ("physx-cpu", (250, 500, 600)),
        ("mjlab-cpu", (250, 500, 600)),
        ("physx-gpu", (250, 500, 600)),
        ("torch-native", (250, 500, 600)),
        ("torch-mj311", (250, 500, 600)),
    ]:
        for it in iterations:
            base = D / backend / str(it) / "base"
            if not (base / "score.json").exists() and (
                partial or backend in ("mjlab-cpu", "physx-gpu", "torch-native", "torch-mj311")
            ):
                continue
            src = load(base / "run.json")
            reps = src.get("reps", 1)
            rows, agg = checked(base, it, reps)
            if backend.startswith("physx"):
                separation = load(base / "separation.json")
                assert separation["min_gap"] > 5.0 and separation["spacing"] == src["spacing"]
            table.append(
                dict(
                    backend=backend,
                    iteration=it,
                    replicas=reps,
                    failed_per_40=agg["failures"] / reps,
                    rollout_seconds=src["seconds"],
                    completion=agg["completion"],
                    **{k: agg.get(k, "") for k in fields},
                )
            )
    publish("backends.csv", table)


def placement():
    # One deterministic jump, repeated at 40 locations, not 40 independent motions.
    root = D / "physx-placement/600/base"
    if not (root / "score.json").exists():
        return
    run = load(root / "run.json")
    assert run["sha256"] == checkpoint(600)[1] and run["reps"] == 40 and run["device"] == "cpu"
    sep = load(root / "separation.json")
    assert sep["min_gap"] > 5.0 and sep["spacing"] == run["spacing"]
    clips = read(root / "clips.csv")
    assert len(clips) == 40 and all(c["clip"] == "jumps1_subject2" for c in clips)
    assert all(int(c["start"]) == 0 and int(c["steps"]) == 12221 for c in clips)
    scores = [float(c["norm_return"]) for c in clips]
    fail = [int(c["failed"]) for c in clips]
    assert sum(fail) == run["n_failed"]
    original = names.index("jumps1_subject2")
    publish(
        "placement.csv",
        [
            dict(
                backend="physx-cpu",
                iteration=600,
                clip="jumps1_subject2",
                locations=40,
                grid_spacing_m=run["spacing"],
                min_gap_m=sep["min_gap"],
                failed=sum(fail),
                mean_return=np.mean(scores),
                min_return=np.min(scores),
                max_return=np.max(scores),
                origin_return=scores[0],
                origin_failed=fail[0],
                original_cell_return=scores[original],
                original_cell_failed=fail[original],
            )
        ],
    )


def push_stats(path):
    # Paired responses at the same motion time. Count a 0.5 s sustained return to
    # within 5 degrees and 4 cm in the two seconds after the end of the pulse.
    flags = []
    peak = []
    distances = []
    with np.load(D / "native/600/base/trace.npz") as b, np.load(path / "trace.npz") as p:
        bo = np.r_[0, b["counts"].cumsum()]
        po = np.r_[0, p["counts"].cumsum()]
        x, y = b["post"], p["post"]
        for i in range(40):
            ref = x[bo[i] : bo[i + 1]]
            cur = y[po[i] : po[i + 1]]
            assert np.array_equal(ref[:100], cur[:100]) and len(ref) >= 205 and len(cur) >= 105
            k = min(205, len(cur))
            qa = ref[100:k, 3:7].astype("f8")
            qb = cur[100:k, 3:7].astype("f8")
            dot = (qa * qb).sum(1) / np.linalg.norm(qa, axis=1) / np.linalg.norm(qb, axis=1)
            angle = np.rad2deg(2 * np.arccos(np.clip(np.abs(dot), 0.0, 1.0)))
            peak.append(angle.max())
            stable = (angle[5:] < 5) & (np.abs(ref[105:k, 2] - cur[105:k, 2]) < 0.04)
            ok = len(stable) >= 25 and np.any(np.convolve(stable.astype(int), np.ones(25), "valid") == 25)
            flags.append(ok)
            if k == 205:
                distances.append(np.linalg.norm(cur[204, :2] - ref[204, :2]))
    return dict(
        recovered=int(sum(flags)),
        alive_2s=len(distances),
        median_peak_deg=np.median(peak),
        median_xy_2s_m=np.median(distances) if distances else "",
    )


def robustness(partial):
    from native import scenarios

    plans = scenarios()
    rows = []
    pushes = []
    baseline, _ = checked(D / "native/600/base", 600)
    for key, spec in plans.items():
        path = D / "native/600" / key
        if partial and not (path / "score.json").exists():
            continue
        clips, agg = checked(path, 600)
        assert load(path / "run.json")["spec"] == spec
        lost = sum(not int(b["failed"]) and int(c["failed"]) for b, c in zip(baseline, clips, strict=True))
        gained = sum(int(b["failed"]) and not int(c["failed"]) for b, c in zip(baseline, clips, strict=True))
        rows.append(
            dict(
                case=key,
                failed=agg["failures"],
                lost_vs_base=lost,
                gained_vs_base=gained,
                completion=agg["completion"],
                median_played_s=np.median([int(r["played"]) * 0.02 for r in clips]),
                **{k: agg[k] for k in fields},
            )
        )
        if "force" in spec:
            pushes.append(
                dict(case=key, newton_x=spec["force"][0], newton_y=spec["force"][1], **push_stats(path))
            )
    publish("robustness.csv", rows)
    publish("pushes.csv", pushes)
    summary = []
    for variable in ("initial", "noise"):
        for level in (0.5, 1.0, 2.0):
            match = [row for row in rows if plans[row["case"]].get(variable) == level]
            if len(match) != 3:
                if partial:
                    continue
                raise RuntimeError(variable)
            summary.append(
                dict(
                    variable=variable,
                    multiplier=level,
                    seeds=3,
                    mean_return=np.mean([row["norm_return"] for row in match]),
                    min_return=min(row["norm_return"] for row in match),
                    max_return=max(row["norm_return"] for row in match),
                    failed_per_40=np.mean([row["failed"] for row in match]),
                )
            )
    publish("randomized.csv", summary)


def warp_set(mode, reps=4):
    dest = D / "warp" / f"{mode}-r{reps}"
    with np.load(dest / "returns.npz") as z:
        assert z["names"].tolist() == names
        norm = z["norm"]
        fail = z["failed"]
    labels = [a["label"] for a in load(dest / "manifest.json")]
    assert norm.shape == fail.shape == (len(labels), reps, 40) and np.isfinite(norm).all()
    return labels, norm, fail


def cross_validation():
    folds = load(D / "folds.json")
    labels, norm, fail = warp_set("folds")
    ref = labels.index("seen")
    assert len(labels) == len(folds) + 1 == 12
    rows = []
    details = []
    for kind in ("subject", "family"):
        all_test = []

        def report(label, indices, test, kind):
            # Index the model and clip together, keeping the four replicas grouped.
            pred = norm[indices, :, test].reshape(-1, 4)
            failures = fail[indices, :, test].reshape(-1, 4)
            baseline = norm[ref][:, test].T
            base_fail = fail[ref][:, test].T
            assert pred.shape == baseline.shape
            rows.append(
                dict(
                    split=kind,
                    held_out=label,
                    test_clips=len(test),
                    return_unseen=pred.mean(),
                    return_seen=baseline.mean(),
                    delta=(pred - baseline).mean(),
                    failed_unseen=failures.sum() / 4,
                    failed_seen=base_fail.sum() / 4,
                    completion_unseen=1 - failures.mean(),
                    completion_seen=1 - base_fail.mean(),
                )
            )

        for key, spec in folds.items():
            if key.startswith("subject") != (kind == "subject"):
                continue
            test = np.array([names.index(s) for s in spec["test"]])
            idx = labels.index(key)
            all_test.extend((idx, c) for c in test)
            report(key, idx, test, kind)
            for c in test:
                details.append(
                    dict(
                        split=kind,
                        model=key,
                        clip=names[c],
                        unseen=norm[idx, :, c].mean(),
                        seen=norm[ref, :, c].mean(),
                        fail_unseen=fail[idx, :, c].mean(),
                        fail_seen=fail[ref, :, c].mean(),
                    )
                )
        indices, test = np.asarray(all_test).T
        assert sorted(test) == list(range(40))
        report("all", indices, test, kind)
    publish("generalization.csv", rows)
    write_csv(D / "cv-clips.csv", details)


def audits():
    rows = []
    for kind, reps in [("full", 4), ("repeat", 4), ("solo", 4), ("solo", 1)]:
        labels, norm, failed = warp_set(kind, reps)
        for i, k in enumerate(labels):
            raw = norm[i]
            rows.append(
                dict(
                    batch=kind,
                    models=len(labels),
                    replicas=reps,
                    policy=k,
                    norm_return=raw.mean(),
                    mean_failed=failed[i].sum(1).mean(),
                    min_replica=raw.mean(1).min(),
                    max_replica=raw.mean(1).max(),
                    max_clip_spread=np.ptp(raw, axis=0).max(),
                )
            )
    publish("warp_batch.csv", rows)
    # This describes where variation is concentrated. Correlations between clips
    # mean the sum of their variances is not the variance of the overall mean.
    labels, ret, failed = warp_set("repeat")
    ret = ret.reshape(-1, 40)
    failed = failed.reshape(-1, 40).astype(bool)
    assert len(ret) == 48 and len(labels) == 12
    groups = {
        "completed_all": ~failed.any(0),
        "mixed": failed.any(0) & ~failed.all(0),
        "failed_all": failed.all(0),
    }
    variances = ret.var(0)
    summary = []
    local = []
    for status, mask in groups.items():
        summary.append(
            dict(
                outcome=status,
                clips=mask.sum(),
                rollouts_per_clip=len(ret),
                failed_episodes=failed[:, mask].sum(),
                sum_clip_variances=variances[mask].sum(),
                fraction_variance=variances[mask].sum() / variances.sum() if variances.sum() > 0 else "",
            )
        )
        for i in np.flatnonzero(mask):
            local.append(
                dict(
                    clip=names[i],
                    outcome=status,
                    failed=failed[:, i].sum(),
                    minimum=ret[:, i].min(),
                    maximum=ret[:, i].max(),
                    std=ret[:, i].std(),
                )
            )
    publish("repeat_groups.csv", summary)
    write_csv(D / "repeat-clips.csv", local)


def training():
    folds = load(D / "folds.json")
    rows = []
    for key, spec in folds.items():
        fold = D / "folds" / key
        src = Path((fold / "completed").read_text().strip())
        digest = checkpoint(600, src)[1]
        measure = load(src / "measure.json")
        assert measure["exit"] == 0
        rows.append(
            dict(
                excluded=key,
                train_clips=spec["clips"],
                frames=spec["frames"],
                test_clips=len(spec["test"]),
                seed=0,
                iteration=600,
                peak_process_MiB=measure["process_MiB"],
                elapsed_s=measure["seconds"],
                weights_sha256=digest,
            )
        )
    publish("training.csv", rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--partial", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    platforms(args.partial)
    placement()
    robustness(args.partial)
    if not args.partial:
        training()
        cross_validation()
        audits()
