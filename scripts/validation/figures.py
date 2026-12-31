"""Render the public figures from the aggregate CSVs only. Standard library, no browser."""

import csv
import sys
from html import escape
from pathlib import Path

INK = "#182c3d"
MUTED = "#516475"
FAINT = "#dbe3e9"
TEAL = "#007b70"
RUST = "#bd4e27"
BLUE = "#315889"
PAPER = "#f8fafb"


class Drawing:
    def __init__(self, height, title, desc):
        self.elements = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="{height}" viewBox="0 0 1080 {height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title><desc id="desc">{escape(desc)}</desc>',
            '<g font-family="DejaVu Sans, Arial, sans-serif">',
        ]
        self.rect(0, 0, 1080, height, PAPER, 14)

    def text(self, x, y, label, size=17, fill=INK, bold=False, anchor="start"):
        self.elements.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{700 if bold else 400}" fill="{fill}" text-anchor="{anchor}">{escape(str(label))}</text>'
        )

    def rect(self, x, y, w, h, color, r=0):
        self.elements.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r}" fill="{color}"/>'
        )

    def line(self, x, y, x1, y1, color=FAINT, width=1):
        self.elements.append(
            f'<path d="M{x:.1f},{y:.1f} L{x1:.1f},{y1:.1f}" stroke="{color}" stroke-width="{width}" stroke-linecap="round"/>'
        )

    def dot(self, x, y, r, color):
        self.elements.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}" stroke="{PAPER}" stroke-width="1.5"/>'
        )

    def save(self, where):
        where.write_text("\n".join(self.elements + ["</g></svg>"]) + "\n", encoding="utf-8")


def read(path):
    with path.open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def stress(out):
    rows = {r["case"]: r for r in read(out / "robustness.csv")}
    fig = Drawing(
        426,
        "Command delay and contact friction",
        "Native MuJoCo. Each condition runs the same 40 full clips. The lines connect the sampled delay settings. The bars count clips without early termination.",
    )
    fig.text(34, 46, "Command delay", 24, INK, True)
    fig.text(656, 46, "Contact friction", 24, INK, True)
    fig.line(619, 28, 619, 393)
    fig.line(38, 80, 59, 80, TEAL, 4)
    fig.text(70, 86, "Completion rate", 17, TEAL, True)
    fig.line(268, 80, 289, 80, RUST, 4)
    fig.text(300, 86, "Mean return", 17, RUST, True)
    fig.text(656, 86, "Completed clips", 17, MUTED)
    fig.text(1044, 86, "n = 40", 17, MUTED, anchor="end")
    x = lambda t: 78 + 8.18 * t
    y = lambda v: 332 - v * 210.0
    for i in range(5):
        v = i * 0.25
        fig.line(x(0), y(v), x(60), y(v), FAINT, 1.5)
        fig.text(63, y(v) + 5, f"{v:.2f}", 15, MUTED, anchor="end")
    for t in range(0, 61, 10):
        fig.text(x(t), 359, t, 16, MUTED, anchor="middle")
    fig.text(325, 398, "Delay (ms)", 17, MUTED, anchor="middle")
    delay = [(0, rows["base"])] + sorted((int(k[5:]), r) for k, r in rows.items() if k.startswith("delay"))
    for key, color in [("completion", TEAL), ("norm_return", RUST)]:
        pts = [(x(t), y(float(r[key]))) for t, r in delay]
        for a, b in zip(pts, pts[1:], strict=False):
            fig.line(*a, *b, color, 3.2)
        for u, v in pts:
            fig.dot(u, v, 5.3, color)
    for t, dx, dy in [(20, 13, -3), (30, -69, 14), (40, 0, -22)]:
        r = rows[f"delay{t}"]
        fig.text(x(t) + dx, y(float(r["completion"])) + dy, f"{40 - int(r['failed'])}/40", 16, TEAL, True)
    for j, mu in enumerate([1.2, 1.0, 0.8, 0.5, 0.3]):
        r = rows["base" if mu == 1 else f"mu{mu:.1f}"]
        v = 40 - int(r["failed"])
        cy = 132 + j * 50
        fig.text(656, cy + 6, f"{mu:.1f}", 18, INK, mu == 1)
        fig.rect(706, cy - 10, 280, 20, "#e6ecf1", 4)
        fig.rect(706, cy - 10, 7 * v, 20, TEAL if mu == 1 else BLUE, 4)
        fig.text(1040, cy + 6, v, 18, INK, True, "end")
    fig.text(656, 398, "Same coefficient on floor and robot", 17, MUTED)
    fig.save(out / "stress.svg")


def generalization(out):
    rows = read(out / "generalization.csv")
    labels = {
        "fall": "Fall / get up",
        "fight": "Fight / sports",
        "dance": "Dance",
        "walk": "Walk",
        "run": "Run / sprint",
        "jumps": "Jump",
    }
    for i in range(1, 6):
        labels[f"subject{i}"] = f"Subject {i}"
    fig = Drawing(
        672,
        "Paired generalization test",
        "The same test clips evaluated with the all-data checkpoint and with a model retrained without one person or motion family. Each dot is the mean normalized return.",
    )
    fig.text(33, 47, "Held-out tracking", 25, INK, True)
    fig.dot(533, 39, 7, BLUE)
    fig.text(550, 45, "All training clips", 17, BLUE, True)
    fig.dot(770, 39, 7, RUST)
    fig.text(788, 45, "Held-out model", 17, RUST, True)
    fig.text(33, 84, "Each row compares two policies on exactly the same clips.", 17, MUTED)
    fig.line(34, 103, 1046, 103)
    x = lambda v: 245 + 552 * v
    fig.text(35, 132, "Excluded", 16, MUTED, True)
    fig.text(205, 132, "Clips", 16, MUTED, True, "end")
    for k in range(6):
        fig.text(x(0.2 * k), 132, f"{k / 5:.1f}", 15, MUTED, anchor="middle")
        fig.line(x(0.2 * k), 145, x(0.2 * k), 620)
    for tx, txt in ((894, "All"), (1025, "Held out")):
        fig.text(tx, 132, txt, 16, MUTED, True, "end")
    for family, start in [("subject", 168), ("family", 391)]:
        data = [r for r in rows if r["split"] == family and r["held_out"] != "all"]
        for j, r in enumerate(data):
            cy = start + 43 * j
            a, b = map(float, (r["return_seen"], r["return_unseen"]))
            fig.text(35, cy + 6, labels[r["held_out"]], 17, INK)
            fig.text(204, cy + 6, r["test_clips"], 17, MUTED, anchor="end")
            fig.line(x(a), cy, x(b), cy, "#aebdc8", 4)
            if abs(a - b) < 0.018:
                fig.dot(x(a), cy - 4, 6, BLUE)
                fig.dot(x(b), cy + 4, 6, RUST)
            else:
                fig.dot(x(a), cy, 7, BLUE)
                fig.dot(x(b), cy, 7, RUST)
            fig.text(894, cy + 6, f"{a:.3f}", 17, BLUE, True, "end")
            fig.text(1025, cy + 6, f"{b:.3f}", 17, RUST, True, "end")
    fig.line(34, 365, 1046, 365)
    fig.text(
        35,
        650,
        "Mean normalized return   /   600 iterations   /   4 replicas per clip   /   MuJoCo Warp",
        16,
        MUTED,
    )
    fig.save(out / "generalization.svg")


def repeatability(out):
    """Compare fresh processes with copies in one large batch. Keep the 0.82 line fixed."""
    import math

    history = [float(r["norm_return"]) for r in read(out / "sweeps.csv") if r["iteration"] == "600"]
    positions = [float(r["norm_return"]) for r in read(out / "warp_batch.csv") if r["batch"] == "repeat"]
    assert len(history) == 5 and len(positions) == 12
    all_values = history + positions + [0.82]
    tick = 0.005
    low = math.floor((min(all_values) - 0.001) / tick) * tick
    high = math.ceil((max(all_values) + 0.001) / tick) * tick
    fig = Drawing(
        420,
        "How much does one frozen policy vary?",
        "The first five dots are separate full checkpoint sweeps. The last twelve are identical copies within a single batch. The orange reference line marks 0.82.",
    )
    fig.text(31, 43, "Iteration 600", 25, INK, True)
    fig.text(236, 42, "Mean normalized return", 18, MUTED)
    fig.line(846, 36, 885, 36, RUST, 2)
    fig.text(898, 42, "Target 0.82", 18, RUST, True)
    fig.line(33, 65, 1048, 65)
    fig.text(104, 99, "Five full sweeps", 18, INK, True)
    fig.text(445, 99, "Twelve slots with identical weights", 18, INK, True)
    fig.line(413, 86, 413, 368, FAINT)
    y = lambda v: 322 - 195 * (v - low) / (high - low)
    for i in range(round((high - low) / tick) + 1):
        v = low + tick * i
        color = RUST if abs(v - 0.82) < 1e-6 else FAINT
        fig.text(86, y(v) + 5, f"{v:.3f}", 16, RUST if color == RUST else MUTED, anchor="end")
        for a, b in [(104, 385), (445, 1042)]:
            fig.line(a, y(v), b, y(v), color, 2 if color == RUST else 1.3)
    for values, start, step, c in [(history, 131, 57, TEAL), (positions, 469, 50, BLUE)]:
        for i, v in enumerate(values):
            x = start + i * step
            fig.line(x, y(0.82), x, y(v), c, 2.3)
            fig.dot(x, y(v), 6.8, c)
            fig.text(x, 351, i + 1, 16, MUTED, anchor="middle")
    fig.text(
        104,
        394,
        "Each dot averages 40 clips with four replicas per clip. All dots use the same policy.",
        17,
        MUTED,
    )
    fig.save(out / "repeatability.svg")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    stress(out)
    if (out / "generalization.csv").exists():
        generalization(out)

    if (out / "sweeps.csv").exists():
        repeatability(out)
