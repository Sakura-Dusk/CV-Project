"""Record and render three independent Gym pushes on each of a, b, Q and V.

Run from the repository root with the PushAny package and Pillow installed.
Video encoding additionally requires ffmpeg with libx264.
"""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import shutil
import subprocess

import cv2
import gymnasium as gym
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pushany.analytic_env import save_tool_rollout
from pushany.analytic_geometry import build_asset, save_asset
from pushany.analytic_import import import_source
from pushany_bank import PrimitiveConfig

FONT = Path(__file__).resolve().parents[1] / "data/pushany/mixed-v1/fonts/DejaVuSans-Bold.ttf"
ENV = "PushAnyAnalyticAction-v0"
POSE = (256., 256., 0.)
SEED = 0
SHOTS = {
    "lower-a": (208, 51, 187),
    "lower-b": (63, 33, 32),
    "upper-Q": (56, 22, 10),
    "upper-V": (102, 0, 137),
}
SHAPES = tuple(SHOTS)
ROUNDS = ("近似平移", "顺时针旋转", "逆时针旋转")
SIZE = (1408, 1024)
FPS = 20
BG, WHITE, INK, SUB, RULE = "#eff4f6", "#ffffff", "#122d3c", "#466176", "#d6e2e8"
TEAL, RUBY, VIOLET = "#00685f", "#b13f15", "#6741b6"
FONTS = {kind: FONT for kind in ("cn", "en", "num")}
ENGLISH = {
    "近似平移": "Translation",
    "顺时针旋转": "CW turn",
    "逆时针旋转": "CCW turn",
    "初始轮廓": "Start",
    "推杆": "Pusher",
    "接触点": "Contact",
    "质心轨迹": "COM path",
    "字母推动实验": "Letter pushes",
    "候选": "Point",
    "质心位移": "Displacement",
    "转角": "Rotation",
    "仿真时间": "Sim time",
    "每轮重置初态": "Reset pose",
    "接近": "Approach",
    "首碰": "Contact",
    "推动": "Push",
    "终态": "Final",
    "四个字母的推动终态": "Final poses of four letters",
    "每次从相同初态开始，箭头表示推杆的接近方向。下方列出质心位移与转角，逆时针为正。":
        "Every push starts at the same pose. Arrows show approach direction. Rotation is positive counterclockwise.",
}


def record(output):
    cases = []
    primitive = PrimitiveConfig(push_distance=40., push_targets=45, hold_substeps=195)
    for shape, choices in SHOTS.items():
        region, provenance = import_source(FONT, character=shape[-1])
        asset = build_asset(region)
        save_asset(asset, output / "assets" / shape, source_metadata=provenance, source_path=FONT)
        env = gym.make(ENV, shape_asset=asset, object_pose=POSE, primitive=primitive)
        try:
            for round_id, cid in enumerate(choices, 1):
                obs, reset = env.reset(seed=SEED)
                if not obs["action_mask"][cid]:
                    raise RuntimeError(f"{shape} candidate {cid} is inaccessible")
                _, _, terminated, truncated, info = env.step(cid)
                if not (terminated and not truncated and info["contact_success"] and info["status"] == "ok"):
                    raise RuntimeError(f"{shape} candidate {cid} did not complete: {info['status']}")
                rollout = env.unwrapped.last_rollout
                states = rollout.arrays["states"]
                np.testing.assert_allclose(states[0, 6:9], POSE, rtol=0., atol=1e-10)
                delta = states[-1, 6:9] - states[0, 6:9]
                save_tool_rollout(rollout, output / shape / str(round_id))
                cases.append(dict(
                    shape_id=shape, round=round_id, candidate_id=cid, status=info["status"],
                    role=("translation", "clockwise", "counterclockwise")[round_id - 1],
                    n_valid=reset["n_valid"], n_reachable=reset["n_reachable"],
                    displacement_px=float(np.linalg.norm(delta[:2])), translation_xy_px=delta[:2].tolist(),
                    angle_change_degrees=float(np.degrees(delta[2])),
                    first_contact_time_s=info["first_contact_time"], end_time_s=float(rollout.arrays["time"][-1]),
                ))
        finally:
            env.close()
    manifest = dict(env_id=ENV, seed=SEED, initial_pose=POSE, selection="manual", cases=cases)
    (output / "summary.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf8")


@lru_cache(None)
def font(kind, size):
    return ImageFont.truetype(FONTS[kind], size)


def label(draw, x, y, text, size=20, color=INK, kind="cn", anchor="lm"):
    if kind == "cn" and FONTS["cn"] == FONT:
        text = ENGLISH.get(text, text)
        for zh in (*ROUNDS, "候选"):
            text = text.replace(zh, ENGLISH[zh])
    draw.text((x, y), text, fill=color, font=font(kind, size), anchor=anchor)


def legend(d, x, y):
    size = 17 if FONTS["cn"] == FONT else 19
    for left in range(x, x+33, 13):
        d.line((left, y, left+7, y), width=3, fill="#75869b")
    label(d, x+46, y, "初始轮廓", size, SUB)
    d.ellipse((x+155, y-11, x+177, y+11), fill="#ffb85a", outline="#bf5216", width=2)
    label(d, x+188, y, "推杆", size, SUB)
    d.ellipse((x+261, y-7, x+275, y+7), fill=RUBY)
    label(d, x+285, y, "接触点", size, SUB)
    d.line((x+373, y, x+406, y), width=4, fill=VIOLET)
    d.ellipse((x+399, y-6, x+411, y+6), fill=VIOLET)
    label(d, x+421, y, "质心轨迹", size, SUB)


def pixels(coords):
    return np.rint(coords * 16).astype(np.int32)


def dashed(points):
    loop = np.vstack((points, points[:1]))
    arc = np.r_[0., np.linalg.norm(np.diff(loop, axis=0), axis=1).cumsum()]
    count = max(4, round(arc[-1] / 13))
    sample_t = arc[-1] / count * (np.arange(count)[:, None] + np.linspace(0., .57, 4))
    return list(pixels(np.stack([np.interp(sample_t, arc, axis) for axis in loop.T], axis=-1)))


class Clip:
    def __init__(self, output, shape, rnd):
        self.shape = shape
        path = output / shape / str(rnd)
        m = self.meta = json.loads((path / "rollout.json").read_text())
        source = output / "assets" / shape
        asset = json.loads((source / "asset.json").read_text())
        if any(asset[key] != m[key] for key in ("geometry_hash", "sampling_hash", "mesh_hash")):
            raise ValueError(f"Recorded asset hashes do not match {shape}")
        with np.load(path / "trajectory.npz") as recording:
            s = self.states = recording["states"]
            self.times = recording["time"]
            self.contact_steps = recording["contact_substep"]
            self.contacts = recording["contact_object_points"]
        with np.load(source / "physics_mesh.npz") as mesh:
            self.rings = np.split(mesh["vertices"], mesh["offsets"][1:-1])
        c, h = np.cos(s[:, 8]), np.sin(s[:, 8])
        self.R = np.stack((np.c_[c, h], np.c_[-h, c]), axis=1)
        self.angle = np.degrees(s[:, 8] - s[0, 8])
        self.distance = np.linalg.norm(s[:, 6:8] - s[0, 6:8], axis=1)
        self.first = m["first_contact_substep"]
        self.last = len(s)-1

        r = m["tool_radius_px"]
        self.extents = np.vstack([(self.rings[0] @ self.R + s[:, None, 6:8]).reshape(-1, 2),
                                  s[:, :2]+r, s[:, :2]-r])
        self.direction = s[self.first, :2]-s[0, :2]
        self.direction /= np.linalg.norm(self.direction)

    def draw(self, image, k, cx, cy, scale):
        state = self.states[k]
        def view(xy):
            return (xy-self.center)*(scale, -scale) + (cx, cy)
        def line(points, rgb, width=2, closed=False):
            cv2.polylines(image, [pixels(points)], closed, rgb, width, cv2.LINE_AA, shift=4)
        def dot(center, size, rgb, width=-1):
            cv2.circle(image, tuple(pixels(center)), round(size*16), rgb, width, cv2.LINE_AA, shift=4)
        ghost = [view(ring @ self.R[0] + self.states[0, 6:8]) for ring in self.rings]
        current = [view(ring @ self.R[k] + state[6:8]) for ring in self.rings]
        cv2.fillPoly(image, [pixels(g) for g in ghost], (236, 240, 245), cv2.LINE_AA, shift=4)
        cv2.fillPoly(image, [pixels(c) for c in current], (146, 214, 204), cv2.LINE_AA, shift=4)
        for c in current:
            line(c, (10, 97, 94), 3, True)
        if self.distance[k] > 1.5:
            for g in ghost:
                cv2.polylines(image, dashed(g), False, (102, 120, 145), 2, cv2.LINE_AA, shift=4)
        trail = view(self.states[:k+1, 6:8])
        line(trail, (255, 255, 255), 6)
        line(trail, (103, 65, 182), 3)
        dot(trail[0], 4, (255, 255, 255))
        dot(trail[0], 4, (103, 65, 182), 2)
        dot(trail[-1], 7, (255, 255, 255))
        dot(trail[-1], 5, (103, 65, 182))
        p = view(state[:2])
        r = self.meta["tool_radius_px"] * scale
        dot(p, r, (255, 190, 104))
        dot(p, r, (185, 79, 10), 2)
        u = self.direction * (1., -1.)
        v = np.array((-u[1], u[0]))
        line(np.stack((p-.50*r*u, p+.45*r*u)), (116, 53, 13), 3)
        line(np.stack((p+.10*r*u+.33*r*v, p+.45*r*u, p+.10*r*u-.33*r*v)), (116, 53, 13), 3)
        for pt in view(self.contacts[self.contact_steps == k]):
            dot(pt, 7, (255, 255, 255))
            dot(pt, 5, (197, 54, 19))


def clips_for_demo(output):
    clips = [[Clip(output, s, rnd) for s in SHAPES] for rnd in (1, 2, 3)]
    for group in clips:
        if len({(clip.first, clip.last, clip.meta["dt"]) for clip in group}) != 1:
            raise RuntimeError("Clips in the same round must have matching time steps and contact timing")
    for column in zip(*clips):
        coords = np.vstack([clip.extents for clip in column])
        for clip in column:
            clip.center = (coords.min(0) + coords.max(0)) / 2.
    return clips


def angle_text(degrees):
    return f"{degrees:+.2f}°" if abs(degrees) >= .005 else "0.00°"


def make_bg(rnd, clips):
    image = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(image)
    label(d, 28, 32, "PushAny", 23, TEAL, "en")
    label(d, 158, 32, "Gym  /  v4", 18, SUB, "en")
    label(d, 28, 74, "字母推动实验", 35)
    legend(d, 868, 73)
    for j, desc in enumerate(ROUNDS):
        x = 328 + j*170
        selected = j == rnd
        if selected:
            d.rounded_rectangle((x, 31, x+156, 84), 13, fill=TEAL)
        size = 18 if FONTS["cn"] == FONT else 20
        label(d, x+78, 57, f"{j+1}   {desc}", size, WHITE if selected else SUB, anchor="mm")
    for i, clip in enumerate(clips):
        x, y = 24+(i%2)*688, 112+(i//2)*422
        d.rounded_rectangle((x, y, x+672, y+406), 18, fill=WHITE, outline=RULE, width=1)
        label(d, x+34, y+53, clip.shape[-1], 55, TEAL, "en")
        label(d, x+34, y+111, f"候选  #{clip.meta['candidate_id']}", 20, SUB)
        d.line((x+34, y+144, x+202, y+144), fill=RULE, width=2)
        label(d, x+34, y+184, "质心位移", 21, SUB)
        label(d, x+34, y+294, "转角", 21, SUB)
        for gx in range(x+241, x+647, 30):
            for gy in range(y+24, y+395, 30):
                d.ellipse((gx-1, gy-1, gx+1, gy+1), fill="#dbe5eb")
    label(d, 28, 982, "仿真时间", 20, SUB)
    label(d, 1376, 982, "每轮重置初态", 20, SUB, anchor="rm")
    return image


def frame(bg, clips, k):
    img = bg.copy()
    d = ImageDraw.Draw(img)
    for i, clip in enumerate(clips):
        x, y = 24+(i%2)*688, 112+(i//2)*422
        label(d, x+32, y+231, f"{clip.distance[k]:.2f} px", 32, INK, "num")
        label(d, x+32, y+341, angle_text(clip.angle[k]), 34, INK, "num")
    first, last = clips[0].first, clips[0].last
    stage = "接近" if k < first else "首碰" if k == first else "推动" if k < last else "终态"
    label(d, 145, 982, f"{clips[0].times[k]:.2f} s", 23, INK, "num")
    label(d, 1105, 982, stage, 22, RUBY if k == first else TEAL)
    x0, x1, y0 = 270, 1068, 982
    d.line((x0, y0, x1, y0), fill="#c9d6de", width=7)
    xk = x0 + (x1-x0)*k/last
    d.line((x0, y0, xk, y0), fill=TEAL, width=7)
    xf = x0 + (x1-x0)*first/last
    d.line((xf, y0-11, xf, y0+11), fill="#db7e1a", width=4)
    d.ellipse((xk-8, y0-8, xk+8, y0+8), fill=TEAL, outline=WHITE, width=2)
    arr = np.array(img)
    for i, clip in enumerate(clips):
        clip.draw(arr, k, 24+(i%2)*688+442, 112+(i//2)*422+203, 1.89)
    return arr


def overview(clips, output):
    img = Image.new("RGB", (1776, 1456), BG)
    d = ImageDraw.Draw(img)
    label(d, 32, 46, "PushAny", 24, TEAL, "en")
    label(d, 170, 46, "四个字母的推动终态", 34)
    legend(d, 1218, 46)
    label(d, 32, 101, "每次从相同初态开始，箭头表示推杆的接近方向。下方列出质心位移与转角，逆时针为正。", 21, SUB)
    for i, name in enumerate(SHAPES):
        label(d, 412+384*i, 163, name[-1], 41, TEAL, "en", anchor="mm")
    for j, group in enumerate(clips):
        y = 202 + j*413
        label(d, 32, y+124, f"0{j+1}", 28, SUB, "en")
        label(d, 32, y+173, ROUNDS[j], 28)
        label(d, 32, y+231, f"{group[0].times[-1]:.2f} s", 20, SUB, "num")
        for i, clip in enumerate(group):
            x = 228 + i*384
            d.rounded_rectangle((x, y, x+368, y+399), 18, fill=WHITE, outline=RULE)
            d.line((x+22, y+332, x+346, y+332), fill=RULE, width=2)
            label(d, x+28, y+364, f"{clip.distance[-1]:.2f} px", 24, INK, "num")
            label(d, x+340, y+364, angle_text(clip.angle[-1]), 24, TEAL, "num", "rm")
    arr = np.array(img)
    for j, group in enumerate(clips):
        for i, clip in enumerate(group):
            clip.draw(arr, clip.last, 412+384*i, 368+413*j, 1.54)
    Image.fromarray(arr).save(output / "overview.png")


def video(clips, output, ffmpeg):
    common = [ffmpeg, "-loglevel", "error", "-y", "-hide_banner"]
    video_path = output / "abQV-gym.mp4"
    cmd = [*common, "-f", "rawvideo", "-pix_fmt", "rgb24", "-s:v", f"{SIZE[0]}x{SIZE[1]}",
           "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-threads", "4", "-crf", "16",
           "-preset", "fast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video_path)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for j, group in enumerate(clips):
            bg = make_bg(j, group)
            first, last = group[0].first, group[0].last
            sequence = [0]*7 + sorted(set(range(0, last+1, 2)) | {first, last}) + [last]*15
            idx = sequence.index(first)
            sequence[idx:idx] = [first]*7
            prev = None
            for k in sequence:
                if k != prev:
                    raw = frame(bg, group, k).tobytes()
                    prev = k
                proc.stdin.write(raw)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("FFmpeg video encoding failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for assets, trajectories, overview and video")
    parser.add_argument("--stills-only", action="store_true", help="skip video encoding")
    parser.add_argument("--cjk-font", type=Path, help="label the demo in Chinese with this font")
    parser.add_argument("--mono-font", type=Path, help="optional font for numeric labels")
    args = parser.parse_args()
    for kind, path in (("cn", args.cjk_font), ("num", args.mono_font)):
        if path is not None:
            if not path.is_file():
                parser.error(f"font file does not exist: {path}")
            FONTS[kind] = path
    ffmpeg = None if args.stills_only else shutil.which("ffmpeg")
    if not args.stills_only and not ffmpeg:
        parser.error("ffmpeg is required for video encoding, or use --stills-only")
    args.output.mkdir(parents=True, exist_ok=False)
    record(args.output)
    clips = clips_for_demo(args.output)
    overview(clips, args.output)
    for j, group in enumerate(clips):
        Image.fromarray(frame(make_bg(j, group), group, group[0].last)).save(
            args.output / f"round-{j+1}.png"
        )
    if ffmpeg:
        video(clips, args.output, ffmpeg)
    print(f"Recorded Gym pushes in {args.output}")


if __name__ == "__main__":
    main()
