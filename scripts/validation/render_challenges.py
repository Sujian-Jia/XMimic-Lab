"""Side-by-side policy rollouts with a live root error trace. No reference animation."""

import importlib.util
import os
import sys
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
from common import D, arr, names
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

R = Path(os.environ["R"])
os.chdir(R)
source = R / "scripts/lafan/render.py"
s = importlib.util.spec_from_file_location("tracking_scene", source)
gallery = importlib.util.module_from_spec(s)
s.loader.exec_module(gallery)
OUT = D / "media"
OUT.mkdir(exist_ok=True)
W, H = 408, 264
navy = "#101e2f"
white = "#f6f9fc"
sea = "#47deb8"
gold = "#ffb25a"
red = "#ff775d"
muted = "#96aabc"
cases = [
    ("sprint", 0, 205, 2.85, "side", "Side push   /   144 N", 10, 100),
    ("landing", 1, 43, 2.94, "hard", "Landing   /   200 N", 26, 127),
    ("dance", 2, 60, 3.06, "low_mu", "Low friction   /   µ = 0.3", 70, None),
]


@lru_cache
def font(size, bold=False):
    f = "DejaVuSans" + ("-Bold" if bold else "") + ".ttf"
    return ImageFont.truetype(f, size)


# Start 30 control steps before the first visible frame for camera smoothing.
STARTS = {"transfer": 11420, "rise": 1610, "drift": 3570}
PLATFORM = "Isaac Lab   /   PhysX"
comparisons = [
    ("transfer", names.index("jumps1_subject2"), 141, 2.48, "transfer", PLATFORM, 100, None),
    ("rise", names.index("fallAndGetUp1_subject1"), 235, 2.95, "rise", PLATFORM, 30, None),
    ("drift", names.index("dance1_subject1"), 130, 3.0, "drift", PLATFORM, 3, None),
]


def transfer_states(backend, i, case):
    start = STARTS[case]
    with np.load(D / backend / "600/base/trace.npz") as trace:
        assert trace["ids"][i] == i and trace["counts"][i] > start + 30
        offset = int(trace["counts"][:i].sum())
        t_end = min(start + 260, int(trace["counts"][i]))
        times = np.arange(start, t_end + 1)
        q = trace["post"][offset + times - 1, :36]
        frames = trace["first"][i] + times
        if case == "rise":
            err = np.abs(q[:, 2] - arr("root_p")[frames, 2]) * 100.0
        elif case == "drift":
            err = np.linalg.norm(q[:, :3] - arr("root_p")[frames], axis=1)
        else:
            ref = arr("root_R")[frames]
            rot = Rotation.from_quat(q[:, 3:7], scalar_first=True)
            err = (rot.inv() * Rotation.from_matrix(ref)).magnitude() * 180 / np.pi
        return q, err


def states(case, i):
    z = np.load(D / "challenges" / case / "trace.npz")
    start = sum(z["counts"][:i])
    n = z["counts"][i]
    q = np.vstack([z["initial"][i, :36], z["post"][start : start + n, :36]])
    f = z["first"][i] + np.arange(n + 1)
    rot = Rotation.from_quat(q[:, 3:7], scalar_first=True)
    err = (rot.inv() * Rotation.from_matrix(arr("root_R")[f])).magnitude() * 180 / np.pi
    return q, err


def graph(draw, x, ang, t, cap, color, hit, case):
    left = x + 17
    top = H + 75

    def gx(k):
        return left + (k - 30) / 198 * (W - 34)

    def gy(v):
        return top + 37 - 36 * v / cap

    k = min(t, len(ang) - 1)
    if case == "rise":
        title, value = "Root height error", f"{ang[k]:.1f} cm"
    elif case == "drift":
        title, value = "Root position error", f"{ang[k]:.2f} m"
    else:
        title, value = "Root orientation error", f"{ang[k]:.1f}°"
    draw.text((left, top - 27), title, font=font(13), fill=muted)
    draw.text((x + W - 17, top - 29), value, font=font(16, True), fill=color, anchor="ra")
    for a in (0, cap):
        y = gy(a)
        draw.line((left, y, x + W - 17, y), fill="#344354")
    if case == "rise":
        line = gy(25)
        for start in range(left, x + W - 24, 10):
            draw.line((start, line, start + 5, line), fill=red)
        # The cursor marks playback time even when both simulations have already stopped.
        draw.line((gx(t), top, gx(t), top + 37), fill=muted, width=1)
    if hit is not None:
        draw.rectangle((gx(hit), top, gx(hit + 5), top + 37), fill="#554131")
    if k > 30:
        draw.line([(gx(i), gy(ang[i])) for i in range(30, k + 1)], fill=color, width=2)
    xx, yy = gx(k), gy(ang[k])
    draw.ellipse((xx - 3, yy - 3, xx + 3, yy + 3), fill=color)


def render(model, renderer, entry, preview=False):
    name, i, az, dist, case, label, cap, hit = entry
    cross = case in STARTS
    if cross:
        pair = [transfer_states(c, i, case) for c in ("torch-native", "physx-cpu")]
    else:
        pair = [states(c, i) for c in ("base", case)]
    assert all(np.isfinite(q).all() and np.isfinite(err).all() and len(q) > 30 for q, err in pair)
    # Keep the scale shared across both panels, including when a replay differs slightly.
    tick = 0.5 if case == "drift" else 5
    cap = max(cap, tick * np.ceil(max(err[30:229].max() for q, err in pair) / tick))
    q0 = pair[0][0]
    origin = q0[130, :2].copy()
    data = mj.MjData(model)
    cam = mj.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = az, (-33 if cross else -26), dist
    model.stat.extent = 7.0
    model.vis.map.shadowclip = 2.0
    model.vis.map.shadowscale = 1.2
    for q, _ in pair:
        q[:, :2] -= origin
    center = gaussian_filter1d(q0[:, :2], 6, axis=0, mode="nearest")
    n = min(len(q0), len(pair[1][0]))
    center[:n] = 0.5 * (center[:n] + gaussian_filter1d(pair[1][0][:, :2], 6, axis=0, mode="nearest")[:n])
    cameras = [gaussian_filter1d(q[:, :2], 6, axis=0, mode="nearest") if cross else center for q, _ in pair]
    frames = []
    for t in [40, hit + 3 if hit else 162, 192, 228] if preview else range(30, 230, 2):
        canvas = Image.new("RGB", (W * 2 + 2, H + 129), navy)
        draw = ImageDraw.Draw(canvas)
        for j, (q, err) in enumerate(pair):
            center = cameras[j]
            x = j * (W + 2)
            k = min(t, len(q) - 1)
            color = gold if j else sea
            stopped = k < t
            force = bool(j and hit and hit <= t <= hit + 5)
            draw.rectangle((x + 16, 15, x + 20, 27), fill=color)
            draw.text(
                (x + 30, 11),
                label if j else ("MuJoCo   /   Native" if cross else "Baseline   /   µ = 1.0"),
                font=font(16, True),
                fill=white,
            )
            text = "STOP" if stopped else "PUSH" if force else f"{(k + STARTS.get(case, 0)) / 50:.2f} s"
            draw.text(
                (x + W - 17, 13), text, font=font(14, True), fill=red if stopped else color, anchor="ra"
            )
            data.qpos[:] = q[k]
            model.light_pos[0] = [*center[k], 4.0]
            mj.mj_forward(model, data)
            cam.lookat[:] = [*center[k], {"transfer": 0.32, "rise": 0.58, "low_mu": 0.62}.get(case, 0.76)]
            renderer.update_scene(data, camera=cam)
            if force:
                geom = renderer.scene.geoms[renderer.scene.ngeom]
                mj.mjv_initGeom(
                    geom,
                    mj.mjtGeom.mjGEOM_ARROW,
                    np.zeros(3),
                    np.zeros(3),
                    np.eye(3).ravel(),
                    np.array([1.0, 0.35, 0.04, 1.0], "f4"),
                )
                pos = data.body("robot/torso_link").xpos.copy()
                pos[2] += 0.13
                vec = np.array([0.63, 0.78, 0.0]) if case == "side" else np.array([0.0, 1.0, 0.0])
                mj.mjv_connector(geom, mj.mjtGeom.mjGEOM_ARROW, 0.038, pos - vec * 0.82, pos - vec * 0.13)
                renderer.scene.ngeom += 1
            image = Image.fromarray(renderer.render()).resize((W, H), Image.Resampling.LANCZOS)
            canvas.paste(image, (x, 41))
            graph(draw, x, err, t, cap, color, hit, case)
        frames.append(canvas)
    if preview:
        sheet = Image.new("RGB", (2 * W + 2, len(frames) * canvas.height))
        for k, frame in enumerate(frames):
            sheet.paste(frame, (0, frame.height * k))
        sheet.resize((560, round(sheet.height * 560 / sheet.width))).save(OUT / (name + "-preview.png"))
    else:
        # Shared palette and explicit loop timing. Keep the stopped state on screen.
        sampler = Image.new("RGB", (canvas.width, canvas.height * 11))
        for k, frame in enumerate(frames[::10] + [frames[-1]]):
            sampler.paste(frame, (0, canvas.height * k))
        palette = sampler.quantize(colors=192)
        frames = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
        dest = OUT / (name + ".gif")
        frames[0].save(
            dest, save_all=True, append_images=frames[1:], duration=40, loop=0, optimize=True, disposal=1
        )
        with Image.open(dest) as f:
            assert f.info["loop"] == 0 and f.n_frames == 100
            for k in range(100):
                f.seek(k)
                f.load()
                assert f.info["duration"] == 40
        print(dest.name, dest.stat().st_size, flush=True)


if __name__ == "__main__":
    model = gallery.scene()
    model.vis.quality.shadowsize = 1024
    with mj.Renderer(model, height=396, width=612) as renderer:
        selected = comparisons if "--platform" in sys.argv else cases
        if "--extra" in sys.argv:
            selected = comparisons[1:]
        for entry in selected:
            render(model, renderer, entry, "--preview" in sys.argv)
