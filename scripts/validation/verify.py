"""Audit the recorded experiments, then emit only aggregate parity and drift numbers."""

import argparse

import numpy as np
from common import D, checkpoint, dump_json, init, starts
from summary import OUT, checked, load, publish, read, warp_set


def samples(path):
    """Sample states only where a simulator was still active, never pad a fallen clip."""
    rows = read(path / "clips.csv")
    scores = np.asarray([float(row["norm_return"]) for row in rows])
    with np.load(path / "trace.npz") as z:
        ids = z["ids"]
        assert np.array_equal(ids, np.tile(np.arange(40), len(ids) // 40))
        assert np.array_equal(z["first"], starts[ids])
        assert np.array_equal(z["initial"], init[ids])
        counts = z["counts"]
        offsets = np.r_[0, counts.cumsum()[:-1]]
        a0 = z["a"][offsets]
        times = np.array([1, 50, 500, 1500, 6000])
        alive = counts[None, :] >= times[:, None]
        at = offsets[None, :] + np.minimum(counts[None, :], times[:, None]) - 1
        x = z["post"][at]
        assert len(rows) == len(ids) and np.array_equal(z["failed"], [int(row["failed"]) for row in rows])
        return dict(times=times, x=x, alive=alive, ids=ids, actions=a0, failed=z["failed"], scores=scores)


def drift():
    """All pairwise comparisons use the same clip and surviving control step."""
    table = []
    pairs = []
    states = {}
    for row in read(OUT / "backends.csv"):
        name = row["backend"]
        if row["iteration"] != "600":
            continue
        states[name] = samples(D / name / "600/base")
    for a, b in [
        ("native", "torch-native"),
        ("torch-native", "torch-mj311"),
        ("torch-mj311", "mjlab-cpu"),
        ("mjlab-cpu", "mjlab-gpu"),
        ("torch-native", "physx-cpu"),
        ("physx-cpu", "physx-gpu"),
        ("native", "mjlab-gpu"),
        ("native", "physx-cpu"),
        ("native", "physx-gpu"),
    ]:
        if a not in states or b not in states:
            continue
        u, v = states[a], states[b]
        assert len(u["ids"]) == 40
        ids = v["ids"]
        delta = np.abs(u["actions"][ids] - v["actions"])
        lost = ~u["failed"][ids] & v["failed"]
        gained = u["failed"][ids] & ~v["failed"]
        completed = ~u["failed"][ids] & ~v["failed"]
        both = u["failed"][ids] & v["failed"]
        assert np.all(np.stack((lost, gained, completed, both)).sum(axis=0) == 1)
        # Each term uses the full pair count as its denominator, so they add to the total.
        changes = v["scores"] - u["scores"][ids]
        contributions = [changes[mask].sum() / len(ids) for mask in (completed, lost, gained, both)]
        assert abs(changes.mean() - sum(contributions)) < 1e-10
        pairs.append(
            dict(
                left=a,
                right=b,
                paired=len(ids),
                first_action_mae=delta.mean(),
                first_action_max=delta.max(),
                new_failures=int(lost.sum()),
                recovered_clips=int(gained.sum()),
                both_failed=int(both.sum()),
                both_completed=int(completed.sum()),
                lower_on_right=int((changes < 0).sum()),
                mean_delta=changes.mean(),
                median_delta=np.median(changes),
                delta_from_completed=contributions[0],
                delta_from_new_failures=contributions[1],
                delta_from_recovered=contributions[2],
                delta_from_both_failed=contributions[3],
            )
        )
        for k, t in enumerate(u["times"]):
            valid = u["alive"][k, ids] & v["alive"][k]
            if not np.any(valid):
                continue
            p = u["x"][k, ids][valid].astype("f8")
            q = v["x"][k][valid].astype("f8")
            rot1 = p[:, 3:7]
            rot2 = q[:, 3:7]
            dot = (rot1 * rot2).sum(1) / np.linalg.norm(rot1, axis=1) / np.linalg.norm(rot2, axis=1)
            theta = np.rad2deg(2 * np.arccos(np.clip(np.abs(dot), 0.0, 1.0)))
            dist = np.linalg.norm(p[:, :3] - q[:, :3], axis=1)
            table.append(
                dict(
                    left=a,
                    right=b,
                    elapsed_s=t * 0.02,
                    paired=int(valid.sum()),
                    joint_mae_rad=np.abs(p[:, 7:36] - q[:, 7:36]).mean(),
                    median_root_m=np.median(dist),
                    median_angle_deg=np.median(theta),
                )
            )
    publish("pairs.csv", pairs)
    publish("drift.csv", table)


def checks(partial):
    rows = []

    def report(what, n, value, unit):
        assert np.isfinite(value)
        rows.append(dict(check=what, samples=int(n), value=float(value), unit=unit))

    path = D / "replay.csv"
    if not partial or path.exists():
        replay = read(path)
        observed = {(r["iteration"], r["case"]) for r in replay}
        expected = {(p.parent.parent.name, p.parent.name) for p in (D / "native").glob("*/*/run.json")}
        if not partial:
            assert len(observed) == len(replay) == 50 and observed == expected
        worst = max(float(r["max_error"]) for r in replay)
        assert worst < 1e-6
        report("replay_max_state_error", sum(int(r["n"]) for r in replay), worst, "mixed")
    for kind in ("cpu", "cuda0"):
        path = D / ("parity-" + kind + ".json")
        if not path.exists() and (partial or kind == "cpu"):
            continue
        parity = load(path)
        for vector in ("obs", "goals", "body", "same_input_actor", "full_actor", "recorded_actor"):
            for stat in ("mean_abs", "max_abs"):
                report(
                    f"{kind}_{vector}_{stat}",
                    400,
                    parity[vector][stat],
                    "mixed" if vector in ("obs", "goals", "body") else "action",
                )
        for it in (250, 500, 600):
            assert parity[f"train_test_{it}"]["max_abs"] < 0.05
    if (D / "physx_fk.json").exists() or not partial:
        fk = load(D / "physx_fk.json")
        n = fk["poses"] * fk["tracked_links"]
        assert n == 560 and fk["max_position_m"] < 0.0001 and fk["max_rotation_entry"] < 1e-5
        report("physx_fk_max_position", n, fk["max_position_m"], "m")
        report("physx_fk_max_rotation_entry", n, fk["max_rotation_entry"], "matrix entry")
        for back in read(OUT / "backends.csv"):
            if not back["backend"].startswith("physx-"):
                continue
            root = D / back["backend"] / back["iteration"] / "base"
            result = load(root / "separation.json")
            assert result["min_gap"] > 5
            assert load(root / "run.json")["link_count"] == fk["link_count"]
            report(back["backend"] + "_" + back["iteration"] + "_min_gap", 40, result["min_gap"], "m")
    publish("checks.csv", rows)


def verify_warp():
    from warp_audit import batch

    for mode, r in [("full", 4), ("folds", 4), ("solo", 4), ("solo", 1), ("repeat", 4)]:
        labels, values, fail = warp_set(mode, r)
        path = D / "warp" / f"{mode}-r{r}"
        jobs = batch(mode)
        assert [j[0] for j in jobs] == labels
        manifest = load(path / "manifest.json")
        reference = read(path / f"eval_jax_r{r}.csv")
        assert len(reference) == len(manifest) == len(jobs)
        for i, (_, it, source) in enumerate(jobs):
            ck, sha, _ = checkpoint(it, source)
            assert ck == (path / f"ckpt_{i:06d}.npz").resolve()
            assert manifest[i]["sha256"] == sha
            assert int(reference[i]["iteration"]) == it
            assert abs(float(reference[i]["norm_return"]) - float(values[i].mean())) <= 0.00000061
            assert float(reference[i]["n_failed"]) == fail[i].sum() / r
    rows = read(OUT / "generalization.csv")
    assert len(rows) == 13
    for split in ("subject", "family"):
        folds = [z for z in rows if z["split"] == split and z["held_out"] != "all"]
        overall = next(z for z in rows if z["split"] == split and z["held_out"] == "all")
        assert sum(int(z["test_clips"]) for z in folds) == 40
        for col in ("return_seen", "return_unseen", "completion_seen", "completion_unseen", "delta"):
            score = sum(float(z[col]) * int(z["test_clips"]) for z in folds) / 40.0
            assert abs(score - float(overall[col])) < 1.1e-6
        for col in ("failed_seen", "failed_unseen"):
            assert sum(float(z[col]) for z in folds) == float(overall[col])


def main(partial):
    checks(partial)
    drift()
    if partial:
        return
    verify_warp()
    # The repeated, unmodified sweeps are a supplementary threshold check.
    if (D / "warp/confirm-4").is_dir():
        from confirm import aggregate

        aggregate()

    # Revalidate every saved input digest and requested complete rollout count.
    backends = read(OUT / "backends.csv")
    robust = read(OUT / "robustness.csv")
    assert len(robust) == 48 and len(read(OUT / "randomized.csv")) == 6
    assert len(read(OUT / "pushes.csv")) == 12 and len(read(OUT / "training.csv")) == 11
    assert len(read(OUT / "warp_batch.csv")) == 26
    for r in backends:
        root = D / r["backend"] / r["iteration"] / "base"
        checked(root, int(r["iteration"]), int(r["replicas"]))
    for r in robust:
        assert int(r["failed"]) == int(robust[0]["failed"]) + int(r["lost_vs_base"]) - int(
            r["gained_vs_base"]
        )
    counts = dict(
        full_scenarios=len(robust),
        backend_rows=len(backends),
        fold_models=11,
        runs_native=50,
        paired_replay_cases=len(read(D / "replay.csv")),
        source_checkpoint_hashes={str(it): checkpoint(it)[1] for it in (250, 500, 600)},
    )
    dump_json(D / "verified.json", counts)
    print("Validated", counts["runs_native"], "native runs and", len(backends), "backend rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true")
    main(parser.parse_args().partial)
