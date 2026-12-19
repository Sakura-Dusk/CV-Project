"""Render recorded lookup episodes to PNG/MP4/GIF without running physics.

Example:
    .venv-pusht/bin/python -m archive.lookup.pusht_lookup_media --run-dir runs/pusht-lookup-closed-loop-v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile

import cv2
import numpy as np
from shapely.geometry import Polygon


OUTLINE = np.array([[-60., 0.], [60., 0.], [60., 30.], [15., 30.],
                    [15., 120.], [-15., 120.], [-15., 30.], [-60., 30.]])
DT = .01
STAGE_NAMES = {"TRANSIT": "TRANSIT / MOVE AROUND", "RETRACT": "RETRACT",
               "APPROACH": "ESTABLISH CONTACT", "PUSH": "FIXED SHORT PUSH",
               "SETTLE": "WAIT FOR REST", "READY": "READY TO OBSERVE"}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def points_for_poses(poses):
    poses = np.asarray(poses, dtype=np.float64)
    cosine, sine = np.cos(poses[..., 2]), np.sin(poses[..., 2])
    rotations = np.stack([cosine, -sine, sine, cosine], axis=-1).reshape(poses.shape[:-1] + (2, 2))
    return np.einsum("...ij,kj->...ki", rotations, OUTLINE) + poses[..., None, :2]


def recorded_frame_substeps(summary, count):
    """Recover exact logged callback times, including extra endpoint frames.

    The recorder calls back every third physical substep, once after preparing
    an observation, twice at execution end, and once before the first action.
    Explicit summary frame indices validate this reconstruction.
    """
    result = [0]
    previous_end = 0
    for push in summary["pushes"]:
        prepare, execute = push["prepare"], push["executor"]
        start, end = int(prepare["start_substep"]), int(prepare["end_substep"])
        if start != previous_end:
            raise ValueError("Recorded prepare windows are not continuous")
        result.extend(range((start // 3 + 1) * 3, end + 1, 3))
        result.append(end)
        if len(result) != push["frame_start"]:
            raise ValueError("Prepare callback count differs from recorded frame_start")
        start, end = int(execute["start_substep"]), int(execute["end_substep"])
        if start != result[-1]:
            raise ValueError("Recorded execute window does not follow preparation")
        result.extend(range((start // 3 + 1) * 3, end + 1, 3))
        result.extend([end, end])
        if len(result) - 1 != push["frame_end"]:
            raise ValueError("Execution callback count differs from recorded frame_end")
        previous_end = end
    if len(result) != count or previous_end != summary["control_steps_logged"]:
        raise ValueError("Frame callback timing cannot be verified from the saved summary")
    return np.asarray(result, dtype=np.int64)


def load_episode(run_dir, seed):
    directory = Path(run_dir) / "episodes" / f"lookup-seed{seed}"
    summary_path, frames_path = directory / "summary.json", directory / "frames.npz"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    with np.load(frames_path, allow_pickle=False) as stored:
        states, stages, decisions = (stored[key].copy() for key in ("states", "stages", "decision"))
    if (states.ndim != 2 or states.shape[1] != 5 or not np.isfinite(states).all()
            or stages.shape != (len(states),) or decisions.shape != (len(states),)):
        raise ValueError("Invalid recorded frame arrays")
    if (summary["method"] != "lookup" or summary["seed"] != seed
            or summary["environment"] != "pusht_legacy_no_wall_v1"
            or summary["frame_count"] != len(states)):
        raise ValueError("Only matching no-wall lookup recordings are supported")
    substeps = recorded_frame_substeps(summary, len(states))
    outline = points_for_poses(states[:, :3])
    goal_points = points_for_poses(np.asarray(summary["goal_pose"]))
    goal_polygon = Polygon(goal_points)
    coverages = np.array([Polygon(vertices).intersection(goal_polygon).area / goal_polygon.area
                          for vertices in outline])
    if (abs(coverages[0] - summary["initial_coverage"]) > 1e-5
            or abs(coverages[-1] - summary["final_coverage"]) > 1e-5):
        raise ValueError("Rendered coverage disagrees with the saved episode outcome")
    active = np.full(len(states), -1, dtype=np.int64)
    completed = np.zeros(len(states), dtype=np.int64)
    for index, push in enumerate(summary["pushes"]):
        active[int(push["frame_start"]):int(push["frame_end"]) + 1] = index
        completed[int(push["frame_end"]) + 1:] = int(push["actual_pushes_so_far"])
    return {"summary": summary, "states": states, "stages": stages,
            "decision": decisions, "substeps": substeps, "time": substeps * DT,
            "outlines": outline, "goal_points": goal_points, "coverage": coverages,
            "active": active, "completed": completed,
            "input_hashes": {str(path.resolve()): sha256(path) for path in (summary_path, frames_path)}}


class Renderer:
    """Render with an isotropic scale fixed over the complete recorded episode."""

    def __init__(self, episode, width=768):
        self.episode = episode
        self.width = int(width)
        self.height = int(round(width * 832 / 768 / 2) * 2)
        self.factor = width / 768
        scene = np.array([36., 150., 696., 580.]) * self.factor
        self.scene = scene
        values = [episode["outlines"].reshape(-1, 2), episode["goal_points"],
                  episode["states"][:, 3:5] - 15, episode["states"][:, 3:5] + 15]
        for push in episode["summary"]["pushes"]:
            values.extend([points_for_poses(np.asarray(push["short_target"])),
                           points_for_poses(np.asarray(push["observation_pose"])),
                           np.asarray(push["contact"])[None]])
        combined = np.vstack(values)
        self.low, self.high = combined.min(axis=0) - 18, combined.max(axis=0) + 18
        self.scale = float(min(scene[2:] / (self.high - self.low)))
        self.origin = (scene[:2] + (scene[2:] - (self.high - self.low) * self.scale) / 2
                       - self.low * self.scale)

    def pixel(self, values):
        return np.rint(np.asarray(values) * self.scale + self.origin).astype(np.int32)

    def text(self, image, text, position, size=.5, color=(61, 54, 46), thickness=1):
        cv2.putText(image, text, tuple(np.rint(np.asarray(position) * self.factor).astype(int)),
                    cv2.FONT_HERSHEY_SIMPLEX, size * self.factor, color,
                    max(1, round(thickness * self.factor)), cv2.LINE_AA)

    def render(self, index, *, speed=None, scope="FULL RECORDED EPISODE", still=None):
        episode, summary = self.episode, self.episode["summary"]
        image = np.full((self.height, self.width, 3), (247, 248, 250), dtype=np.uint8)
        self.text(image, f"LOOKUP CONTACT | SEED {summary['seed']}", (34, 35), .78, thickness=2)
        self.text(image, "ShortFlowPlanner -> ResponseBankLookup64 -> fixed normal push", (34, 61), .43)
        label = f"{speed:g}x SIMULATION SPEED | {scope}" if speed is not None else f"{still} RECORDED FRAME"
        self.text(image, label, (34, 87), .48, (132, 91, 43))
        active = int(episode["active"][index])
        push = summary["pushes"][active] if active >= 0 else None
        push_label = str(push["actual_pushes_so_far"]) if push else str(episode["completed"][index])
        self.text(image, f"Sim {episode['time'][index]:7.2f}s  |  substep {episode['substeps'][index]}"
                  f"  |  push {push_label}/{summary['actual_pushes']}", (34, 113), .48)
        coverage = float(episode["coverage"][index])
        self.text(image, f"Coverage {100 * coverage:5.2f}%  |  {STAGE_NAMES.get(str(episode['stages'][index]), str(episode['stages'][index]))}",
                  (34, 138), .5, (64, 85, 46), thickness=1)
        # A fixed grid and fixed transform preserve the xy aspect ratio and do
        # not hide large physical pusher transfers with changing camera zoom.
        for axis in (0, 1):
            for coordinate in np.arange(math.ceil(self.low[axis] / 50) * 50, self.high[axis], 50):
                start, end = self.low.copy(), self.high.copy()
                start[axis] = end[axis] = coordinate
                cv2.line(image, tuple(self.pixel(start)), tuple(self.pixel(end)), (232, 235, 239),
                         1, cv2.LINE_AA)
        goal = self.pixel(episode["goal_points"])
        tint = image.copy()
        cv2.fillPoly(tint, [goal], (205, 234, 208), cv2.LINE_AA)
        cv2.addWeighted(tint, .55, image, .45, 0, dst=image)
        now = self.pixel(episode["outlines"][index])
        cv2.fillPoly(image, [now], (213, 207, 224), cv2.LINE_AA)
        cv2.polylines(image, [now], True, (105, 85, 128), max(1, round(2 * self.factor)), cv2.LINE_AA)
        cv2.polylines(image, [goal], True, (70, 154, 67), max(1, round(2 * self.factor)), cv2.LINE_AA)
        if push is not None:
            future = points_for_poses(np.asarray(push["short_target"]))
            observed = points_for_poses(np.asarray(push["observation_pose"]))
            cv2.polylines(image, [self.pixel(future)], True, (40, 145, 232),
                          max(1, round(1.7 * self.factor)), cv2.LINE_AA)
            for start, end in zip(observed, future):
                a, b = self.pixel(start), self.pixel(end)
                if np.linalg.norm(a - b) >= 1:
                    cv2.arrowedLine(image, tuple(a), tuple(b), (206, 113, 32),
                                    max(1, round(self.factor)), cv2.LINE_AA, tipLength=.25)
            contact = np.asarray(push["contact"])
            end = contact + 20 * np.asarray(push["direction"])
            cv2.arrowedLine(image, tuple(self.pixel(contact)), tuple(self.pixel(end)),
                            (65, 65, 216), max(1, round(2 * self.factor)), cv2.LINE_AA, tipLength=.3)
            cv2.circle(image, tuple(self.pixel(contact)), max(3, round(5 * self.factor)),
                       (62, 62, 219), -1, cv2.LINE_AA)
        trail = self.pixel(episode["states"][max(0, index - 80):index + 1, 3:5])
        if len(trail) > 1:
            cv2.polylines(image, [trail], False, (202, 191, 170), 1, cv2.LINE_AA)
        tool = self.pixel(episode["states"][index, 3:5])
        cv2.circle(image, tuple(tool), max(2, round(15 * self.scale)), (205, 122, 43), -1, cv2.LINE_AA)
        cv2.circle(image, tuple(tool), max(2, round(15 * self.scale)), (157, 80, 23),
                   max(1, round(self.factor)), cv2.LINE_AA)
        cv2.circle(image, tuple(tool), max(1, round(2 * self.factor)), (245, 247, 250), -1, cv2.LINE_AA)
        final = f"Final {100 * summary['final_coverage']:.2f}% | " + (
            "SUCCESS (>95%)" if summary["task_success"] else "NOT SUCCESSFUL (<=95%)")
        self.text(image, final, (34, 763), .57,
                  (67, 130, 52) if summary["task_success"] else (76, 80, 169), thickness=2)
        self.text(image, "Green: final goal | Orange: short target | Blue arrows: reference flow", (34, 789), .40)
        self.text(image, "Red: selected contact / inward push | Blue disk: actual recorded pusher", (34, 810), .40)
        return image


def playback_frames(episode, end_index, speed, fps):
    end = float(episode["time"][end_index])
    count = int(math.ceil(end / speed * fps)) + 1
    timestamps = np.minimum(np.arange(count) * speed / fps, end)
    indices = np.searchsorted(episode["time"][:end_index + 1], timestamps, side="right") - 1
    indices = np.clip(indices, 0, end_index)
    indices[0], indices[-1] = 0, end_index
    return indices


def encode(path, renderer, indices, fps, speed, scope, kind):
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{renderer.width}x{renderer.height}",
               "-r", str(fps), "-i", "pipe:0", "-an", "-threads", "2",
               "-filter_threads", "1", "-filter_complex_threads", "1"]
    if kind == "mp4":
        command += ["-c:v", "libx264", "-preset", "medium", "-crf", "21",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
    else:
        command += ["-filter_complex", "split[a][b];[a]palettegen=stats_mode=diff[p];"
                    "[b][p]paletteuse=dither=bayer:bayer_scale=3", "-loop", "0"]
    command.append(str(path))
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors)
        try:
            for index in indices:
                process.stdin.write(renderer.render(int(index), speed=speed, scope=scope).tobytes())
            process.stdin.close()
            code = process.wait()
        except BaseException:
            process.kill()
            process.wait()
            raise
        errors.seek(0)
        message = errors.read().decode("utf-8", errors="replace")
    if code:
        raise RuntimeError(f"ffmpeg failed: {message}")


def verify_video(path, expected_frames):
    """Probe metadata, then perform one complete decode of the produced file."""
    command = ["ffprobe", "-v", "error", "-select_streams", "v:0",
               "-show_entries", "stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_frames,duration",
               "-of", "json", str(path)]
    probe = json.loads(subprocess.run(command, check=True, capture_output=True, text=True).stdout)["streams"][0]
    capture = cv2.VideoCapture(str(path))
    decoded = 0
    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            if frame is None or frame.shape[:2] != (probe["height"], probe["width"]):
                raise ValueError("Decoded media frame has incorrect dimensions")
            decoded += 1
    finally:
        capture.release()
    if decoded != expected_frames:
        raise ValueError(f"Decoded {decoded} frames instead of {expected_frames}: {path}")
    if path.suffix == ".mp4" and (probe["codec_name"] != "h264" or probe["pix_fmt"] != "yuv420p"):
        raise ValueError("MP4 codec/pixel format is not browser-compatible H.264/yuv420p")
    return {**probe, "decoded_frames": decoded, "complete_decode_passed": True}


def generate_media(run_dir, output=None, *, speed=8., fps=30):
    run_dir = Path(run_dir).resolve()
    output = Path(output).resolve() if output is not None else run_dir / "media"
    if (not np.isfinite(speed) or speed <= 0 or not isinstance(fps, int) or fps <= 0):
        raise ValueError("speed and fps must be positive")
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("ffmpeg and ffprobe must already be installed")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Media output already contains files; use a new output directory")
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"status": "offline_render_of_recorded_states", "run_directory": str(run_dir),
                "renderer_sha256": sha256(__file__), "physics_executed": False,
                "timing": "Exact substep indices reconstructed and checked against push frame boundaries",
                "resampling": "Previous recorded state at each playback timestamp; no pose interpolation or time cuts",
                "mp4_speed": speed, "mp4_fps": fps, "episodes": {}, "files": {}}
    for seed in (0, 4):
        episode = load_episode(run_dir, seed)
        renderer = Renderer(episode)
        summary = episode["summary"]
        for label, index in (("initial", 0), ("final", len(episode["states"]) - 1)):
            path = output / f"lookup-seed{seed}-{label}.png"
            if not cv2.imwrite(str(path), renderer.render(index, still=label.upper())):
                raise RuntimeError(f"Could not write image: {path}")
            manifest["files"][path.name] = {"sha256": sha256(path), "bytes": path.stat().st_size,
                                           "source_frame": index, "coverage": float(episode["coverage"][index])}
        indices = playback_frames(episode, len(episode["states"]) - 1, speed, fps)
        path = output / f"lookup-seed{seed}.mp4"
        encode(path, renderer, indices, fps, speed, "FULL EPISODE / NO CUTS", "mp4")
        verified = verify_video(path, len(indices))
        manifest["files"][path.name] = {"sha256": sha256(path), "bytes": path.stat().st_size,
                                       "simulation_speed": speed, "output_frames": len(indices),
                                       "source_frame_range": [0, len(episode["states"]) - 1], **verified}
        manifest["episodes"][str(seed)] = {
            "input_sha256": episode["input_hashes"], "source_frames": len(episode["states"]),
            "physical_substeps": int(episode["substeps"][-1]),
            "simulation_duration_s": float(episode["time"][-1]),
            "initial_coverage": float(episode["coverage"][0]),
            "final_coverage": float(episode["coverage"][-1]),
            "task_success": summary["task_success"], "actual_pushes": summary["actual_pushes"],
            "scene_world_bounds": [renderer.low.tolist(), renderer.high.tolist()],
            "scene_px_per_world_px": renderer.scale,
        }
        if seed == 0:
            end = int(summary["pushes"][2]["frame_end"])
            gif_indices = playback_frames(episode, end, 4., 12)
            gif = output / "lookup-preview.gif"
            gif_renderer = Renderer(episode, width=512)
            encode(gif, gif_renderer, gif_indices, 12, 4., "FIRST 3 PUSHES ONLY / NO CUTS", "gif")
            info = verify_video(gif, len(gif_indices))
            if gif.stat().st_size > 10_000_000 or float(info["duration"]) > 15:
                raise ValueError("Preview GIF exceeds its size or duration budget")
            manifest["files"][gif.name] = {"sha256": sha256(gif), "bytes": gif.stat().st_size,
                                          "simulation_speed": 4., "source_frame_range": [0, end],
                                          "source_simulation_duration_s": float(episode["time"][end]),
                                          "scope": "First three pushes continuously; final episode state is not appended",
                                          "output_frames": len(gif_indices), **info}
        print(json.dumps({"seed": seed, "source_frames": len(episode["states"]),
                          "mp4": str(path), "decoded_output_frames": len(indices)}, ensure_ascii=False), flush=True)
    (output / "media-manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    readme = ["# 响应库接触闭环：真实轨迹媒体", "", "所有画面由已记录状态离线绘制，没有重跑物理。", "",
              f"- [seed 0 完整视频](lookup-seed0.mp4)：{speed:g} 倍仿真速度，30 次短推，最终覆盖率 86.34%，未达到成功阈值。",
              f"- [seed 4 完整视频](lookup-seed4.mp4)：{speed:g} 倍仿真速度，18 次短推，最终覆盖率 95.46%，成功。",
              "- [GIF 预览](lookup-preview.gif)：仅 seed 0 前三次短推的连续过程，4 倍速；没有拼接整轮终态。",
              "- 首尾 PNG 保留 seed、当前覆盖率和最终结果。", "",
              "绿色为最终目标，橙色为本次短目标，蓝箭头为参考 flow，红点为所选 contact，蓝圆为真实工具。",
              "flow 仍由原 ShortFlowPlanner 的 SE(2) 目标构造；响应库负责选择 contact。",
              "完整校验、输入哈希、精确仿真时长、帧数与编码信息见 [manifest](media-manifest.json)。", ""]
    (output / "README.md").write_text("\n".join(readme), encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--speed", type=float, default=8.)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()
    generate_media(args.run_dir, args.output, speed=args.speed, fps=args.fps)


if __name__ == "__main__":
    main()
