#!/usr/bin/env python3
"""Evaluate the training-free RGB pose frontend on gym-pusht resets.

Example
-------
``python tools/evaluate_rgb_pose_frontend.py --episodes 100 --seed 0``

The script reports errors in simulator pixels and degrees.  Every pose is
estimated from the RGB frame alone.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
from gym_pusht.envs import PushTEnv

# Running ``python tools/evaluate_rgb_pose_frontend.py`` places ``tools/``
# first on sys.path.  Add the repository root explicitly so the local
# ``rgb_pose_frontend.py`` module is found without requiring an editable
# package install.
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from rgb_pose_frontend import PushTRGBPoseEstimator, rigid_flow, wrap_angle


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--observation-size", type=int, default=96)
    parser.add_argument("--save-overlay", type=Path, default=None)
    return parser.parse_args()


def _pose_error(estimate: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    translation = float(np.linalg.norm(estimate[:2] - truth[:2]))
    angle = float(abs(wrap_angle(float(estimate[2] - truth[2]))))
    return translation, angle


def _draw_overlay(
    frame: np.ndarray,
    estimator: PushTRGBPoseEstimator,
    estimate,
) -> np.ndarray:
    image = np.asarray(frame, dtype=np.uint8).copy()
    for pose, colour in (
        (estimate.object_pose, (255, 0, 0)),
        (estimate.goal_pose, (0, 150, 0)),
    ):
        polygon = np.round(estimator._pose_polygon(pose, image.shape[:2])).astype(np.int32)
        cv2.polylines(image, [polygon], True, colour, 1)
    centre = np.round(
        estimator._world_to_pixel(
            estimate.pusher_pose.reshape(1, 2), image.shape[:2]
        )[0]
    ).astype(int)
    cv2.circle(image, tuple(centre), 3, (0, 0, 255), 1)
    return image


def main() -> None:
    args = parse_args()
    if args.episodes <= 0:
        raise SystemExit("--episodes must be positive")
    env = PushTEnv(
        obs_type="pixels",
        render_mode="rgb_array",
        observation_width=args.observation_size,
        observation_height=args.observation_size,
    )
    estimator = PushTRGBPoseEstimator(
        canvas_size=512.0,
    )
    object_errors: list[tuple[float, float]] = []
    goal_errors: list[tuple[float, float]] = []
    pusher_errors: list[float] = []
    flow_errors: list[float] = []
    overlay = None
    try:
        for episode in range(args.episodes):
            frame, _ = env.reset(seed=args.seed + episode)
            estimate = estimator.estimate(frame)
            object_truth = np.array([*env.block.position, env.block.angle], dtype=np.float32)
            goal_truth = np.asarray(env.goal_pose, dtype=np.float32)
            pusher_truth = np.asarray(env.agent.position, dtype=np.float32)
            object_errors.append(_pose_error(estimate.object_pose, object_truth))
            goal_errors.append(_pose_error(estimate.goal_pose, goal_truth))
            pusher_errors.append(float(np.linalg.norm(estimate.pusher_pose - pusher_truth)))
            flow_estimate = rigid_flow(
                estimator.outline_local, estimate.object_pose, estimate.goal_pose
            )
            flow_truth = rigid_flow(estimator.outline_local, object_truth, goal_truth)
            flow_errors.append(float(np.sqrt(np.mean((flow_estimate - flow_truth) ** 2))))
            if episode == 0 and args.save_overlay is not None:
                overlay = _draw_overlay(frame, estimator, estimate)
    finally:
        env.close()

    object_array = np.asarray(object_errors)
    goal_array = np.asarray(goal_errors)
    pusher_array = np.asarray(pusher_errors)
    flow_array = np.asarray(flow_errors)
    print(f"episodes={args.episodes} observation={args.observation_size}x{args.observation_size}")
    print(
        "object translation px "
        f"mean={object_array[:, 0].mean():.3f} "
        f"median={np.median(object_array[:, 0]):.3f} "
        f"p95={np.percentile(object_array[:, 0], 95):.3f}"
    )
    print(
        "object angle deg "
        f"mean={np.degrees(object_array[:, 1]).mean():.3f} "
        f"median={np.degrees(np.median(object_array[:, 1])):.3f} "
        f"p95={np.degrees(np.percentile(object_array[:, 1], 95)):.3f}"
    )
    print(
        "goal translation px "
        f"mean={goal_array[:, 0].mean():.3f} "
        f"median={np.median(goal_array[:, 0]):.3f} "
        f"p95={np.percentile(goal_array[:, 0], 95):.3f}"
    )
    print(
        "goal angle deg "
        f"mean={np.degrees(goal_array[:, 1]).mean():.3f} "
        f"median={np.degrees(np.median(goal_array[:, 1])):.3f} "
        f"p95={np.degrees(np.percentile(goal_array[:, 1], 95)):.3f}"
    )
    print(
        "pusher translation px "
        f"mean={pusher_array.mean():.3f} "
        f"median={np.median(pusher_array):.3f} "
        f"p95={np.percentile(pusher_array, 95):.3f}"
    )
    print(
        "boundary Flow RMSE px "
        f"mean={flow_array.mean():.3f} "
        f"median={np.median(flow_array):.3f} "
        f"p95={np.percentile(flow_array, 95):.3f}"
    )
    if overlay is not None:
        args.save_overlay.parent.mkdir(parents=True, exist_ok=True)
        # OpenCV expects BGR when writing, while gym-pusht returned RGB.
        cv2.imwrite(str(args.save_overlay), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        print(f"saved overlay: {args.save_overlay}")


if __name__ == "__main__":
    main()
