"""Offline consistency checks for the published aggregates. Python 3.11+, no simulator required."""

import csv
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1] / "results/validation"


def table(name):
    with (RESULTS / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows and None not in rows[0]
    for row in rows:
        assert all(v is not None and v.lower() not in {"inf", "nan", "-inf"} for v in row.values())
    return rows


def close(a, b, tol=1.1e-6):
    assert math.isclose(float(a), float(b), abs_tol=tol), (a, b)


def check_scores():
    details = table("sweeps")
    stats = table("sweep_stats")
    assert len(details) == 60 and len(stats) == 12
    full = [r for r in table("warp_batch") if r["batch"] == "full"]
    assert [int(r["policy"]) for r in full] == list(range(50, 601, 50))
    for row, first in zip(stats, full, strict=True):
        it = row["iteration"]
        entries = [r for r in details if r["iteration"] == it]
        assert [int(r["batch"]) for r in entries] == list(range(1, 6))
        assert all(r["replicas"] == "4" for r in entries)
        assert it == first["policy"] and row["batches"] == "5"
        scores = [float(r["norm_return"]) for r in entries]
        close(scores[0], first["norm_return"])
        close(min(scores), row["minimum"])
        close(max(scores), row["maximum"])
        close(statistics.mean(scores), row["mean"])
        close(statistics.stdev(scores), row["std_sample"])
        close(statistics.mean(float(s["mean_failed"]) for s in entries), row["mean_failed"])
        assert sum(value >= 0.82 for value in scores) == int(row["at_least_082"])
    copies = [r for r in table("warp_batch") if r["batch"] == "repeat"]
    grouped = table("repeat_groups")
    assert len(copies) == 12 and sum(int(g["clips"]) for g in grouped) == 40
    close(sum(float(g["fraction_variance"]) for g in grouped), 1.0, 2e-6)
    close(sum(int(g["failed_episodes"]) for g in grouped), 4 * sum(float(r["mean_failed"]) for r in copies))


def check_transfer():
    platforms = table("backends")
    assert len(platforms) == len({(r["backend"], r["iteration"]) for r in platforms})
    runs = {(r["backend"], r["iteration"]): r for r in platforms}
    expected = {"native", "mjlab-cpu", "mjlab-gpu", "physx-cpu", "physx-gpu", "torch-native", "torch-mj311"}
    assert set(runs) == {(backend, it) for backend in expected for it in ("250", "500", "600")}
    soles = table("sole")
    assert len(soles) == 3 * len(platforms)
    for r in platforms:
        n = int(r["replicas"])
        assert n == (4 if r["backend"] == "mjlab-gpu" else 1)
        assert 0 <= float(r["failed_per_40"]) <= 40 and 0 <= float(r["completion"]) <= 1
        assert math.isfinite(float(r["norm_return"])) and math.isfinite(float(r["frame_weighted"]))
        close(float(r["completion"]), 1.0 - float(r["failed_per_40"]) / 40)
        assert (float(r["failed_per_40"]) * n).is_integer()
        assert 0 < float(r["coverage"]) <= 1 and float(r["rollout_seconds"]) > 0
        samples = [s for s in soles if (s["backend"], s["iteration"]) == (r["backend"], r["iteration"])]
        assert [int(s["max_height_mm"]) for s in samples] == [0, 2, 5]
        durations = [float(s["foot_seconds_per_clip"]) for s in samples]
        assert durations == sorted(durations)
        for s in samples:
            if float(s["foot_seconds_per_clip"]) > 0:
                close(
                    float(s["travel_m_per_clip"]) / float(s["foot_seconds_per_clip"]),
                    s["horizontal_speed_mps"],
                )
    pairs = table("pairs")
    drift = table("drift")
    assert len(pairs) == len({(p["left"], p["right"]) for p in pairs}) == 9
    assert len(drift) == 5 * len(pairs)
    for r in pairs:
        left, right = r["left"], r["right"]
        n = int(r["paired"])
        assert n == 40 * int(runs[right, "600"]["replicas"])
        assert sum(int(r[k]) for k in ["new_failures", "recovered_clips", "both_failed"]) <= n
        assert (
            int(r["both_completed"])
            + sum(int(r[k]) for k in ("new_failures", "recovered_clips", "both_failed"))
            == n
        )
        assert 0 <= int(r["lower_on_right"]) <= n
        close(
            float(runs[right, "600"]["norm_return"]) - float(runs[left, "600"]["norm_return"]),
            r["mean_delta"],
        )
        close(
            sum(
                float(r[k])
                for k in (
                    "delta_from_completed",
                    "delta_from_new_failures",
                    "delta_from_recovered",
                    "delta_from_both_failed",
                )
            ),
            r["mean_delta"],
            1e-8,
        )
        left_failed = n * float(runs[left, "600"]["failed_per_40"]) / 40
        right_failed = n * float(runs[right, "600"]["failed_per_40"]) / 40
        close(left_failed, int(r["both_failed"]) + int(r["recovered_clips"]))
        close(right_failed, int(r["both_failed"]) + int(r["new_failures"]))
        series = [v for v in drift if (v["left"], v["right"]) == (left, right)]
        assert [float(v["elapsed_s"]) for v in series] == [0.02, 1, 10, 30, 120]
        counts = [int(v["paired"]) for v in series]
        assert counts == sorted(counts, reverse=True) and counts[0] == n and counts[-1] > 0
        assert all(
            float(v[k]) >= 0 for v in series for k in ("joint_mae_rad", "median_root_m", "median_angle_deg")
        )
    checks = table("checks")
    assert len(checks) == len({r["check"] for r in checks})
    assert all(math.isfinite(float(r["value"])) for r in checks)
    for backend in ("physx-cpu", "physx-gpu"):
        for it in ("250", "500", "600"):
            (r,) = [r for r in checks if r["check"] == f"{backend}_{it}_min_gap"]
            assert float(r["value"]) > 5
    (placement,) = table("placement")
    assert int(placement["locations"]) == 40 and float(placement["min_gap_m"]) > 5
    assert 0 <= int(placement["failed"]) <= 40
    assert float(placement["min_return"]) <= float(placement["mean_return"]) <= float(placement["max_return"])


def check_splits():
    general = table("generalization")
    sizes = {v["excluded"]: v for v in table("training")}
    assert len(sizes) == 11 and len(general) == 13
    for kind, n in [("subject", 5), ("family", 6)]:
        selected = [r for r in general if r["split"] == kind and r["held_out"] != "all"]
        (total,) = [r for r in general if r["split"] == kind and r["held_out"] == "all"]
        assert len(selected) == n and sum(int(r["test_clips"]) for r in selected) == 40
        for r in selected:
            m = sizes[r["held_out"]]
            assert int(r["test_clips"]) == int(m["test_clips"]) == 40 - int(m["train_clips"])
            assert m["iteration"] == "600" and m["seed"] == "0"
            close(float(r["return_unseen"]) - float(r["return_seen"]), r["delta"])
        for side in ("seen", "unseen"):
            for col in ("return_" + side, "completion_" + side):
                close(sum(float(r[col]) * int(r["test_clips"]) for r in selected) / 40, total[col])
            close(sum(float(r["failed_" + side]) for r in selected), total["failed_" + side])


def check_scenarios():
    rows = table("robustness")
    assert len(rows) == len({r["case"] for r in rows}) == 48
    (base,) = [r for r in rows if r["case"] == "base"]
    for r in rows:
        close(1 - float(r["failed"]) / 40, r["completion"])
        assert int(r["failed"]) == int(base["failed"]) + int(r["lost_vs_base"]) - int(r["gained_vs_base"])
    modes = table("randomized")
    assert len(modes) == 6
    for r in modes:
        var = "init" if r["variable"] == "initial" else "noise"
        prefix = var + format(float(r["multiplier"]), ".1f") + "s"
        runs = [s for s in rows if s["case"].startswith(prefix)]
        assert len(runs) == 3
        close(statistics.mean(float(s["norm_return"]) for s in runs), r["mean_return"])
        close(statistics.mean(float(s["failed"]) for s in runs), r["failed_per_40"])
    impulses = table("pushes")
    assert len(impulses) == 12 and {r["case"] for r in impulses} == {
        r["case"] for r in rows if r["case"].startswith("push")
    }
    for r in impulses:
        assert 0 <= int(r["recovered"]) <= 40 and 0 <= int(r["alive_2s"]) <= 40


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so assertions are active.")
    check_scores()
    check_transfer()
    check_splits()
    check_scenarios()
    print("Published tables agree: sweeps, backends, splits and perturbations.")
