"""Render saved multiscale lookup episodes and separate physical stop probes.

No physics or prediction runs here. All poses, times, phases and coverage values
come from the recorded episode. MP4 playback preserves the entire chronology.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
from shapely.geometry import Polygon

from .pusht_lookup_media import (
    Renderer, encode, playback_frames, points_for_poses, sha256, verify_video,
)


def load_multiscale_episode(run_dir, seed):
    directory = Path(run_dir) / "episodes" / f"lookup-multiscale-seed{seed}"
    summary_path, frames_path = directory / "summary.json", directory / "frames.npz"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    with np.load(frames_path, allow_pickle=False) as stored:
        values = {name: stored[name].copy()
                  for name in ("states", "stages", "decision", "time", "coverage")}
    states, time, coverage = values["states"], values["time"], values["coverage"]
    count = len(states)
    if (states.shape != (count, 5) or count < 1 or not np.isfinite(states).all()
            or any(values[name].shape != (count,) for name in ("stages", "decision", "time", "coverage"))
            or not np.isfinite(time).all() or np.any(np.diff(time) < -1e-10)
            or not np.isfinite(coverage).all() or np.any((coverage < 0) | (coverage > 1 + 1e-8))):
        raise ValueError("Invalid multiscale recorded frame arrays")
    if (summary["method"] != "lookup-multiscale" or summary["seed"] != seed
            or summary["environment"] != "pusht_legacy_no_wall_v1"
            or summary["frame_count"] != count):
        raise ValueError("Episode summary does not match the requested multiscale recording")
    terminal = int(summary["terminal_frame"])
    if not 0 <= terminal < count or abs(time[terminal] - summary["terminal_time"]) > 1e-8:
        raise ValueError("Recorded terminal frame/time mismatch")
    for actual, expected in ((coverage[0], summary["initial_coverage"]),
                             (coverage[terminal], summary["terminal_coverage"]),
                             (coverage[-1], summary["final_coverage"])):
        if abs(actual - expected) > 1e-5:
            raise ValueError("Recorded coverage disagrees with the episode summary")
    goal_points = points_for_poses(np.asarray(summary["goal_pose"]))
    goal = Polygon(goal_points)
    for index in (0, terminal, count - 1):
        recomputed = Polygon(points_for_poses(states[index, :3])).intersection(goal).area / goal.area
        if abs(recomputed - coverage[index]) > 1e-5:
            raise ValueError("Geometry-derived coverage disagrees with the recorded endpoint")
    active = np.full(count, -1, dtype=np.int64)
    hold_mask = np.zeros(count, dtype=bool)
    completed = np.zeros(count, dtype=np.int64)
    for index, push in enumerate(summary["pushes"]):
        start, end = int(push["frame_start"]), int(push["frame_end"])
        if push["command_distance_px"] > 0:
            active[start:end + 1] = index
        else:
            hold_mask[start:end + 1] = True
        completed[end + 1:] = int(push["started_pushes_so_far"])
    active[terminal + 1:] = -1
    # Adapt only a copy for the shared geometric renderer. Its fixed 20px arrow
    # becomes the true commanded distance through this explicit visual scale.
    display_summary = copy.deepcopy(summary)
    display_summary["actual_pushes"] = summary["started_pushes"]
    display_summary["task_success"] = summary["first_hit_success"]
    for push in display_summary["pushes"]:
        push["actual_pushes_so_far"] = push["started_pushes_so_far"]
        push["direction"] = (np.asarray(push["direction"]) * push["command_distance_px"] / 20).tolist()
    return {**values, "summary": display_summary, "source_summary": summary,
            "outlines": points_for_poses(states[:, :3]), "goal_points": goal_points,
            "substeps": np.rint(time / .01).astype(np.int64),
            "active": active, "completed": completed, "hold_mask": hold_mask,
            "input_hashes": {str(path.resolve()): sha256(path) for path in (summary_path, frames_path)}}


class MultiscaleRenderer(Renderer):
    def render(self, index, *, speed=None, scope="FULL TASK + REAL STOP PROBE", still=None):
        image = super().render(index, speed=speed, scope=scope, still=still)
        summary = self.episode["source_summary"]
        factor = self.factor
        background = (247, 248, 250)
        # Replace metadata text; scene pixels retain the shared isotropic camera.
        cv2.rectangle(image, (0, 0), (self.width, round(149 * factor)), background, -1)
        self.text(image, f"MULTISCALE LOOKUP | SEED {summary['seed']}", (34, 35), .76, thickness=2)
        self.text(image, "Reference flow -> 64 contacts x [2,5,10,20] px + hold -> controller", (34, 60), .43)
        playback = f"{speed:g}x SIMULATION SPEED" if speed is not None else f"{still} RECORDED FRAME"
        self.text(image, playback + " | " + scope, (34, 85), .44, (132, 91, 43))
        terminal = int(summary["terminal_frame"])
        after = index > terminal
        stage = str(self.episode["stages"][index])
        if after and stage == "VERIFIED":
            stage = "CHECK COMPLETE / " + ("PASS" if summary["stable_success"] else "FAIL")
        segment = "POST-TASK PHYSICAL STOP CHECK" if after else "TASK / ONLINE FIRST-HIT CHECK"
        self.text(image, f"{segment} | {stage}", (34, 111), .48,
                  (121, 74, 139) if after else (63, 95, 51))
        active = int(self.episode["active"][index])
        command = (summary["pushes"][active]["command_distance_px"] if active >= 0 else None)
        command_text = ("HOLD / no contact action" if self.episode["hold_mask"][index]
                        else f"command {command:g}px" if command is not None else "no push command")
        self.text(image, f"Sim {self.episode['time'][index]:.2f}s | coverage "
                  f"{self.episode['coverage'][index] * 100:.2f}% | {command_text}", (34, 137), .48)
        cv2.rectangle(image, (0, round(741 * factor)), (self.width, self.height), background, -1)
        hit = "FIRST HIT" if summary["first_hit_success"] else "NO FIRST HIT"
        self.text(image, f"{hit}: {100 * summary['terminal_coverage']:.2f}% | "
                  f"{summary['started_pushes']} pushes", (34, 764), .53,
                  (58, 125, 52) if summary["first_hit_success"] else (68, 77, 174), thickness=2)
        if summary["stability_probe"]:
            status = "PASS" if summary["stable_success"] else "FAIL"
            self.text(image, f"Separate real stop check: {status} | post-stop coverage "
                      f"{100 * summary['post_stop_coverage']:.2f}%", (34, 790), .48,
                      (58, 125, 52) if summary["stable_success"] else (68, 77, 174))
        else:
            self.text(image, "Stop stability was not checked; hold does not imply task success.", (34, 790), .43)
        self.text(image, "Green goal | Orange short target | Blue flow / real pusher | Red contact", (34, 813), .39)
        return image


def choose_seeds(run_dir, requested):
    if requested:
        return list(dict.fromkeys(requested))
    seeds = [0]
    for folder in sorted((Path(run_dir) / "episodes").glob("lookup-multiscale-seed*")):
        summary = json.loads((folder / "summary.json").read_text())
        if summary["seed"] != 0 and summary["first_hit_success"] and summary["stability_probe"] and not summary["stable_success"]:
            seeds.append(int(summary["seed"]))
            break
    if len(seeds) == 1 and (Path(run_dir) / "episodes/lookup-multiscale-seed5/summary.json").exists():
        seeds.append(5)
    return seeds


def generate_multiscale_media(run_dir, output=None, *, seeds=None, speed=8., fps=30):
    run_dir = Path(run_dir).resolve()
    output = Path(output).resolve() if output is not None else run_dir / "media"
    if not np.isfinite(speed) or speed <= 0 or not isinstance(fps, int) or fps <= 0:
        raise ValueError("speed and fps must be positive")
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("ffmpeg and ffprobe must already be installed")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Media output is not empty; select a new output directory")
    output.mkdir(parents=True, exist_ok=True)
    seeds = choose_seeds(run_dir, seeds)
    manifest = {"status": "offline_render_of_actual_multiscale_recording", "physics_executed": False,
                "run_directory": str(run_dir), "renderer_sha256": sha256(__file__),
                "shared_renderer_sha256": sha256(Path(__file__).with_name("pusht_lookup_media.py")),
                "seeds": seeds, "mp4_speed": speed, "mp4_fps": fps,
                "time_source": "Recorded simulation_time array, including the entire separate physical stop probe",
                "resampling": "Previous recorded frame at each playback timestamp; no pose interpolation, cuts or appended final state",
                "episodes": {}, "files": {}}
    for seed in seeds:
        episode = load_multiscale_episode(run_dir, seed)
        summary = episode["source_summary"]
        renderer = MultiscaleRenderer(episode)
        endpoints = (("initial", 0), ("terminal", int(summary["terminal_frame"])),
                     ("poststop", len(episode["states"]) - 1))
        for label, index in endpoints:
            path = output / f"multiscale-seed{seed}-{label}.png"
            if not cv2.imwrite(str(path), renderer.render(index, still=label.upper())):
                raise RuntimeError(f"Could not write static frame: {path}")
            manifest["files"][path.name] = {"sha256": sha256(path), "bytes": path.stat().st_size,
                                           "source_frame": index, "simulation_time_s": float(episode["time"][index]),
                                           "coverage": float(episode["coverage"][index])}
        indices = playback_frames(episode, len(episode["states"]) - 1, speed, fps)
        path = output / f"multiscale-seed{seed}.mp4"
        encode(path, renderer, indices, fps, speed, "TASK + SEPARATE REAL STOP CHECK / NO CUTS", "mp4")
        info = verify_video(path, len(indices))
        manifest["files"][path.name] = {"sha256": sha256(path), "bytes": path.stat().st_size,
                                       "simulation_speed": speed, "output_frames": len(indices),
                                       "source_frame_range": [0, len(episode["states"]) - 1], **info}
        manifest["episodes"][str(seed)] = {
            "input_sha256": episode["input_hashes"], "source_frames": len(episode["states"]),
            "terminal_frame": int(summary["terminal_frame"]),
            "terminal_time_s": float(summary["terminal_time"]),
            "simulation_duration_s": float(episode["time"][-1]),
            "terminal_coverage": summary["terminal_coverage"],
            "post_stop_coverage": summary["post_stop_coverage"],
            "first_hit_success": summary["first_hit_success"],
            "stable_success": summary["stable_success"],
            "started_pushes": summary["started_pushes"],
            "distance_histogram": summary["distance_histogram"],
            "scene_world_bounds": [renderer.low.tolist(), renderer.high.tolist()],
            "scene_px_per_world_px": renderer.scale,
        }
        if seed == 0:
            push_indices = [i for i, push in enumerate(summary["pushes"]) if push["executor"]["n_push"] > 0]
            if len(push_indices) < 3:
                raise ValueError("Seed0 must contain three real pushes for the requested continuous preview")
            end = int(summary["pushes"][push_indices[2]]["frame_end"])
            gif_indices = playback_frames(episode, end, 4., 12)
            gif = output / "multiscale-preview.gif"
            encode(gif, MultiscaleRenderer(episode, width=512), gif_indices, 12, 4.,
                   "FIRST 3 PUSHES ONLY / NO CUTS", "gif")
            info = verify_video(gif, len(gif_indices))
            if gif.stat().st_size > 10_000_000 or float(info["duration"]) > 15:
                raise ValueError("Continuous GIF preview exceeds its size or duration budget")
            manifest["files"][gif.name] = {"sha256": sha256(gif), "bytes": gif.stat().st_size,
                                          "simulation_speed": 4., "source_frame_range": [0, end],
                                          "source_simulation_duration_s": float(episode["time"][end]),
                                          "scope": "Only the continuous first three actual pushes; no terminal frame appended",
                                          "output_frames": len(gif_indices), **info}
        print(json.dumps({"seed": seed, "mp4": str(path), "frames": len(indices),
                          "first_hit": summary["terminal_coverage"], "post_stop": summary["post_stop_coverage"],
                          "stable": summary["stable_success"]}), flush=True)
    (output / "media-manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# 多推距响应检索：真实闭环与停止检查", "",
             "所有媒体从本轮真实记录离线渲染，没有重跑物理或插值物体位姿。", "",
             f"完整 MP4 为 {speed:g} 倍仿真速度，包含任务首次到达后的真实制动、退离与 VERIFY；两个阶段在画面上分开标明。", ""]
    for seed, item in manifest["episodes"].items():
        post = "未检查" if item["post_stop_coverage"] is None else f"{100 * item['post_stop_coverage']:.2f}%"
        lines.append(f"- [seed {seed} 完整视频](multiscale-seed{seed}.mp4)：任务终点 {100 * item['terminal_coverage']:.2f}%；"
                     f"停止后 {post}；稳定检查{'通过' if item['stable_success'] else '未通过'}。")
    lines += ["", "[GIF 预览](multiscale-preview.gif)只含 seed 0 前三次真实短推的连续过程，4 倍速，没有拼接整轮终态。", "",
              "每个 seed 另存 initial／terminal／poststop 三张真实状态 PNG。首次到达、停止后保持、hold 三种结果分别解释。", "",
              "输入哈希、帧数、真实时间、编码和完整解码校验见 [media manifest](media-manifest.json)。", ""]
    (output / "README.md").write_text("\n".join(lines), encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--speed", type=float, default=8.)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()
    generate_multiscale_media(args.run_dir, args.output, seeds=args.seeds, speed=args.speed, fps=args.fps)


if __name__ == "__main__":
    main()
