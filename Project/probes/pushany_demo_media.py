"""生成几个 ShapeAsset→PushAnyContactEnv 的真实短推动 demo。"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import cv2
import numpy as np

import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from flow_contact_pushany_import import import_shape
from pushany_env import PushAnyContactEnv


DEFAULT_INPUTS = (
    ROOT / "examples/pushany_inputs/c-shape.json",
    ROOT / "examples/pushany_inputs/star.json",
    ROOT / "examples/pushany_inputs/arrow.json",
    ROOT / "examples/pushany_inputs/ring.svg",
)


def load_input(path: Path):
    if path.suffix.lower() == ".json":
        from flow_contact_pushany_geometry import asset_from_vertex_json
        asset = asset_from_vertex_json(path)
        from types import SimpleNamespace
        return SimpleNamespace(asset=asset, report={})
    return import_shape(path)


def pick_left_contact(asset):
    # 从物体左侧接触并向右推；这只是 demo 的固定动作选择，不是 learned contact。
    normals = asset.normals_local
    return int(np.argmax(-normals[:, 0]))


def make_demo(input_path: Path, output_root: Path) -> dict:
    imported = load_input(input_path)
    asset = imported.asset
    candidate = pick_left_contact(asset)
    point = asset.points_local[candidate]
    outward = asset.normals_local[candidate]
    inward = -outward
    object_pose = np.array([256.0, 256.0, 0.0])
    tool_center = object_pose[:2] + point + (asset.config.pusher_radius + asset.config.precontact_gap) * outward
    goal_pose = np.array([286.0, 256.0, 0.0])
    env = PushAnyContactEnv(asset, render_mode="rgb_array", object_pose=object_pose,
                            tool_pose=[*tool_center, 0.0], goal_pose=goal_pose)
    frames = []
    records = []
    try:
        env.reset(options={"object_pose": object_pose, "tool_pose": [*tool_center, 0.0],
                           "goal_pose": goal_pose})
        frames.append(env.render())
        records.append({"phase": "initial", "object_pose": env.current_pose().tolist(),
                        "tool_pose": env.tool_pose().tolist(), "coverage": env.coverage(),
                        "contacts": len(env.contact_events)})

        contact_before = 0
        for index in range(45):
            target = tool_center + inward * (index + 1) * 0.3
            env.step(target)
            frames.append(env.render())
            records.append({"phase": "approach", "step": index + 1,
                            "object_pose": env.current_pose().tolist(),
                            "tool_pose": env.tool_pose().tolist(), "coverage": env.coverage(),
                            "contacts": len(env.contact_events)})
            if len(env.contact_events) > contact_before:
                break
        contact_before = len(env.contact_events)
        if contact_before:
            push_start = np.asarray(env.agent.position, dtype=float).copy()
            for index in range(30):
                target = push_start + (index + 1) / 30.0 * 20.0 * inward
                env.step(target)
                frames.append(env.render())
                records.append({"phase": "push", "step": index + 1,
                                "object_pose": env.current_pose().tolist(),
                                "tool_pose": env.tool_pose().tolist(), "coverage": env.coverage(),
                                "contacts": len(env.contact_events)})
        for _ in range(8):
            frames.append(env.render())
            records.append({"phase": "final", "object_pose": env.current_pose().tolist(),
                            "tool_pose": env.tool_pose().tolist(), "coverage": env.coverage(),
                            "contacts": len(env.contact_events)})

        directory = output_root / input_path.stem
        directory.mkdir(parents=True, exist_ok=True)
        height, width = frames[0].shape[:2]
        writer = cv2.VideoWriter(str(directory / "pushany-demo.mp4"),
                                 cv2.VideoWriter_fourcc(*"mp4v"), 12.0, (width, height))
        if not writer.isOpened():
            raise RuntimeError("无法创建 MP4 视频")
        for frame in frames:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        writer.release()
        cv2.imwrite(str(directory / "initial.png"), cv2.cvtColor(frames[0], cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(directory / "final.png"), cv2.cvtColor(frames[-1], cv2.COLOR_RGB2BGR))
        summary = {
            "input": str(input_path.relative_to(ROOT)), "name": imported.report.get("selected_component", {}).get("index", input_path.stem),
            "candidate_id": candidate, "candidate_point_local": point.tolist(),
            "outward_normal_local": outward.tolist(), "inward_push_local": inward.tolist(),
            "frame_count": len(frames), "contact_event_count": len(env.contact_events),
            "first_contact": bool(contact_before), "initial_coverage": records[0]["coverage"],
            "final_coverage": records[-1]["coverage"],
            "initial_object_pose": records[0]["object_pose"],
            "final_object_pose": records[-1]["object_pose"],
            "geometry_hash": asset.geometry_hash, "sampling_hash": asset.sampling_hash,
        }
        (directory / "trajectory.json").write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n")
        (directory / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
        return summary
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/pushany-demos-v1")
    parser.add_argument("inputs", nargs="*", type=Path, default=list(DEFAULT_INPUTS))
    args = parser.parse_args()
    summaries = [make_demo(path if path.is_absolute() else ROOT / path, args.output)
                 for path in args.inputs]
    print(json.dumps(summaries, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
