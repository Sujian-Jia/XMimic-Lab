"""Build figures and an offline local browser for complete rollouts. Never export the HTML."""

import json

import numpy as np
from common import D, V, names
from figures import generalization, repeatability, stress
from summary import OUT, read, warp_set

LABELS = {
    "native": "原生 MuJoCo · JAX",
    "mjlab-gpu": "mjlab · GPU",
    "mjlab-cpu": "mjlab · CPU",
    "physx-cpu": "Isaac Lab PhysX · CPU",
    "physx-gpu": "Isaac Lab PhysX · GPU",
    "torch-native": "MuJoCo 3.17 · Torch",
    "torch-mj311": "MuJoCo 3.11 · Torch",
}
FAMILY = {
    "run": "跑步与冲刺",
    "dance": "舞蹈",
    "jumps": "跳跃",
    "fall": "跌倒起身",
    "fight": "格斗与运动",
    "walk": "步行",
}


def condition(key):
    if key == "base":
        return "原始条件"
    if key.startswith("delay"):
        return f"指令延迟 {key[5:]} ms"
    if key.startswith("mu"):
        return "接触摩擦系数 " + key[2:]
    if key.startswith("mass"):
        return f"躯干质量与惯量 {(float(key[4:]) - 1):+.0%}"
    if key.startswith("push"):
        return "推力 " + key[4:-2] + " N · " + {"xp": "+X", "xm": "−X", "yp": "+Y", "ym": "−Y"}[key[-2:]]
    level, seed = key.rstrip("0123456789")[:-1], key[-1]
    label = "初态扰动" if key.startswith("init") else "观测噪声"
    return f"{label} ×{level[4:] if key.startswith('init') else level[5:]} · 种子 {seed}"


def clip_table(root):
    rows = read(root / "clips.csv")
    assert [r["clip"] for r in rows] == names * (len(rows) // 40)
    data = []
    for i in range(len(names)):
        group = rows[i::40]

        def mean(field, entries=group):
            return np.mean([float(r[field]) for r in entries])

        flags = [int(r["failed"]) for r in group]
        reason = []
        if mean("fail_height"):
            reason.append("高度")
        if mean("fail_tilt"):
            reason.append("倾斜")
        data.append(
            [
                round(mean("norm_return"), 7),
                int(len(group) - sum(flags)),
                len(group),
                round(mean("played") * 0.02, 2),
                round(mean("joint_mae_rad"), 5),
                "、".join(reason),
            ]
        )
    return data


def warp_table(values, flags):
    return [
        [round(float(np.mean(score)), 7), int(len(f) - f.sum()), len(f), None, None, ""]
        for score, f in zip(values.T, flags.T, strict=True)
    ]


def build(partial=False):
    stress(OUT)
    generalization(OUT)
    if (OUT / "sweeps.csv").is_file():
        repeatability(OUT)
    backends = read(OUT / "backends.csv")
    cv = read(OUT / "generalization.csv")
    rows = []

    def attach(key, group, label, items, control):
        rows.append(dict(key=key, group=group, label=label, items=items, control=control))

    for r in backends:
        mode, it = r["backend"], r["iteration"]
        attach(
            f"{mode}-{it}",
            "仿真后端",
            LABELS[mode] + " · " + it + " 轮",
            clip_table(D / mode / it / "base"),
            f"native-{it}" if mode != "native" else ("native-250" if it == "600" else "native-600"),
        )
    if (D / "warp/full-r4/run.json").exists() or not partial:
        labels, values, flags = warp_set("full")
        for i, label in enumerate(labels):
            attach(
                "warp-" + label,
                "上游整批评测",
                "MuJoCo Warp · " + label + " 轮",
                warp_table(values[i], flags[i]),
                "warp-250" if label == "600" else "warp-600",
            )
    labels, values, flags = warp_set("folds")
    i = labels.index("seen")
    attach("seen", "留出验证", "全量训练 · 同批对照", warp_table(values[i], flags[i]), "seen")
    detail = read(D / "cv-clips.csv")
    for kind, label in [("subject", "按受试者留出"), ("family", "按动作类别留出")]:
        pairs = {r["clip"]: r for r in detail if r["split"] == kind}
        items = []
        for clip in names:
            r = pairs[clip]
            caption = FAMILY.get(r["model"], r["model"].replace("subject", "受试者 "))
            items.append(
                [round(float(r["unseen"]), 7), 4 - round(float(r["fail_unseen"]) * 4), 4, None, None, caption]
            )
        attach(kind, "留出验证", label, items, "seen")
    robust = read(OUT / "robustness.csv")

    def order(key):
        if key.startswith("delay"):
            return (0, int(key[5:]))
        if key.startswith("mu"):
            return (1, float(key[2:]))
        if key.startswith("mass"):
            return (2, float(key[4:]))
        if key.startswith("push"):
            return (3, int(key[4:-2]))
        return (4, key)

    for name in sorted((r["case"] for r in robust if r["case"] != "base"), key=order):
        attach(name, "扰动测试", condition(name), clip_table(D / "native/600" / name), "native-600")
    assert len({r["key"] for r in rows}) == len(rows)
    assert all(len(r["items"]) == 40 for r in rows)
    for r in rows:
        assert any(alt["key"] == r["control"] for alt in rows)
        assert all(0 <= c[1] <= c[2] for c in r["items"])
    if not partial:
        for r in cv:
            if r["held_out"] != "all":
                continue
            items = next(s["items"] for s in rows if s["key"] == r["split"])
            assert abs(np.mean([v[0] for v in items]) - float(r["return_unseen"])) < 1.0e-6
    demo = all((D / "media" / f"{key}.gif").is_file() for key in ["sprint", "landing", "dance"])
    data = dict(
        names=names,
        rows=rows,
        cv=cv,
        backends=backends,
        demo=demo,
        sweeps=read(OUT / "sweep_stats.csv") if (OUT / "sweep_stats.csv").is_file() else [],
        batches=read(OUT / "sweeps.csv") if (OUT / "sweeps.csv").is_file() else [],
        transfer=(D / "media/transfer.gif").exists(),
    )
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    template = (V / "dashboard.html").read_text()
    assert template.count("__EXPERIMENT_DATA__") == 1
    tmp = D / "report.tmp.html"
    tmp.write_text(template.replace("__EXPERIMENT_DATA__", payload), encoding="utf-8")
    tmp.replace(D / "report.html")
    print("Offline report", D / "report.html", len(rows), "comparisons")


if __name__ == "__main__":
    build()
