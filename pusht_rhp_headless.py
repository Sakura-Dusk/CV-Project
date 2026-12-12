"""在无图形桌面的服务器上运行 PushT，并保存轨迹、视频与运行摘要。"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

# 必须在导入 pygame 和 gym-pusht 前选择 SDL 驱动。
os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import cv2
import numpy as np
import pygame

from pusht_rhp_adapter import (
    DryRunRHPBackend,
    PlanarFlowGeometryBackend,
    PushTContactEnv,
    RHP2DAdapter,
    ShortFlowPlanner,
    draw_overlay,
    load_official_rhp,
)
from pusht_rhp_visualize import ContactAwareExecutor, predict_short_flow
from pusht_contact_pipeline import BANK_BACKENDS, DEFAULT_BANK, make_adapter, configure_environment, executor_options


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("rhp", "geometry", "dry-run", "lookup", "lookup-multiscale", "rhp-contact"), default="rhp")
    parser.add_argument("--bank-dir", type=Path, default=DEFAULT_BANK)
    parser.add_argument(
        "--rhp-root",
        type=Path,
        default=Path(__file__).resolve().parent / "third_party/Receding-Horizon-Pushing",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--replans", type=int, default=3)
    parser.add_argument("--points", type=int, default=64)
    parser.add_argument("--flow-step", type=float, default=30.0)
    parser.add_argument("--flow-angle-deg", type=float, default=10.0)
    parser.add_argument("--output-dir", type=Path, help="结果目录；默认在 runs/ 下新建带时间的目录")
    args = parser.parse_args()
    if args.replans < 1 or args.points < 3:
        parser.error("--replans 必须大于 0，--points 必须至少为 3")
    if args.flow_step <= 0 or args.flow_angle_deg <= 0:
        parser.error("flow 步长和角度必须大于 0")
    return args


class RecordingExecutor(ContactAwareExecutor):
    """复用交互入口的执行器，逐帧记录同一套接触与 flow 可视化。"""

    def __init__(self, env: PushTContactEnv, writer: cv2.VideoWriter) -> None:
        super().__init__(env)
        self.writer = writer
        self.frame_count = 0

    def capture(self) -> np.ndarray:
        rgb = pygame.surfarray.array3d(self.env.window).transpose(1, 0, 2)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        self.writer.write(bgr)
        self.frame_count += 1
        return bgr

    def _draw(self, adapter_input, prediction) -> None:
        super()._draw(adapter_input, prediction)
        self.capture()


def make_recording_executor(env, writer, backend_name):
    if backend_name not in BANK_BACKENDS:
        return RecordingExecutor(env, writer)
    from pusht_lookup_executor import BankPrimitiveExecutor

    class RecordingBankExecutor(BankPrimitiveExecutor):
        capture = RecordingExecutor.capture

        def __init__(self):
            super().__init__(env, frame_callback=self.record_frame, **executor_options(backend_name))
            self.writer, self.frame_count = writer, 0

        def record_frame(self, adapter_input, prediction, executor):
            env.render()
            draw_overlay(env, adapter_input, prediction, env.contact_events[-20:],
                         f"{backend_name} | {self.state} | {self.status}", transit_path=self.last_transit_path)
            self.capture()

    return RecordingBankExecutor()


def main() -> None:
    args = parse_args()
    output_dir = (
        args.output_dir
        or Path("runs") / f"{args.backend}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    ).resolve()
    artifacts = ("summary.json", "episode.npz", "initial.png", "final.png", "rollout.mp4")
    if any((output_dir / name).exists() for name in artifacts):
        raise SystemExit(f"结果目录已有运行产物，请指定新的 --output-dir：{output_dir}")
    adapter = make_adapter(args.backend, args.points, args.bank_dir, args.rhp_root)
    backend = adapter.predictor

    output_dir.mkdir(parents=True, exist_ok=True)
    env = PushTContactEnv(obs_type="state", render_mode="human", damping=0.0)
    env.control_hz = 30
    env.k_p = 50.0
    env.k_v = 14.0
    # dummy 窗口仍使用原有绘制逻辑，但无需等待真实播放时间。
    env.metadata = dict(env.metadata, render_fps=0)
    writer = None
    try:
        observation, _ = env.reset(seed=args.seed)
        configure_environment(env, adapter, args.backend)
        if not env.observation_space.contains(observation):
            raise RuntimeError("reset 的观测不符合 observation_space")
        initial_pose = env.current_pose().copy()
        initial_coverage = float(env._get_coverage())
        env.render()
        writer = cv2.VideoWriter(
            str(output_dir / "rollout.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"),
            env.control_hz,
            env.window.get_size(),
        )
        if not writer.isOpened():
            raise RuntimeError("无法打开 MP4 编码器")
        executor = make_recording_executor(env, writer, args.backend)
        draw_overlay(env, None, None, [], f"{args.backend} | initial | seed={args.seed}")
        if not cv2.imwrite(str(output_dir / "initial.png"), executor.capture()):
            raise RuntimeError("无法保存 initial.png")
        planner = ShortFlowPlanner(
            max_translation=args.flow_step,
            max_rotation=np.deg2rad(args.flow_angle_deg),
        )
        pushes = []
        for index in range(args.replans):
            if args.backend in BANK_BACKENDS and not executor.prepare_for_observation():
                break
            if getattr(executor, "first_hit_success", False):
                break
            adapter_input, prediction, short_target = predict_short_flow(env, adapter, planner)
            if not np.isfinite(
                np.r_[prediction.contact_point, prediction.orientation, prediction.push_distance]
            ).all():
                raise RuntimeError("预测包含非有限值")
            contacts_before = len(env.contact_events)
            confirmed = executor.execute(adapter_input, prediction)
            if args.backend in BANK_BACKENDS:
                confirmed = executor.last_result.get("first_contact_state") is not None
            pushes.append({
                "replan": index + 1,
                "short_target": short_target.tolist(),
                "predicted_contact": prediction.contact_point.tolist(),
                "push_distance": prediction.push_distance,
                "contact_confirmed": confirmed,
                "contact_events": len(env.contact_events) - contacts_before,
                "coverage": float(env._get_coverage()),
                "final_executor_status": executor.status,
                "contact_backend": args.backend,
                "diagnostics": getattr(adapter, "last_diagnostics", None),
                "primitive_substeps": getattr(executor, "last_result", {}).get("n_push"),
                "first_hit_success": getattr(executor, "first_hit_success", False),
                "primitive_completed": getattr(executor, "last_result", {}).get("primitive_completed"),
            })
            print(json.dumps(pushes[-1], ensure_ascii=False), flush=True)
            if env._get_coverage() > env.success_threshold:
                break
            if getattr(executor, "last_result", {}).get("stopped"):
                break

        if not np.isfinite(np.asarray(env.state_history)).all():
            raise RuntimeError("仿真状态包含非有限值")
        env.save_episode(output_dir / "episode.npz")
        if not cv2.imwrite(str(output_dir / "final.png"), executor.capture()):
            raise RuntimeError("无法保存 final.png")
        summary = {
            "backend": type(backend).__name__,
            "seed": args.seed,
            "replans": len(pushes),
            "steps": len(env.action_history),
            "contact_events": len(env.contact_events),
            "video_frames": executor.frame_count,
            "initial_pose": initial_pose.tolist(),
            "final_pose": env.current_pose().tolist(),
            "initial_coverage": initial_coverage,
            "final_coverage": float(env._get_coverage()),
            "task_success": bool(getattr(executor, "first_hit_success", False) or env._get_coverage() > env.success_threshold),
            "first_hit": getattr(executor, "first_hit", None),
            "pushes": pushes,
        }
        (output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"运行完成，结果目录：{output_dir}")
    finally:
        if writer is not None:
            writer.release()
        env.close()


if __name__ == "__main__":
    main()
