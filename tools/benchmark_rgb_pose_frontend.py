#!/usr/bin/env python3
"""Benchmark the RGB pose frontend and report the local runtime configuration.

This isolates RGB rendering and known-shape registration from FlowContact model
inference.  Run the same command on two machines to distinguish dependency or
hardware differences from controller overhead.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import platform
import sys
import time

import cv2
import numpy as np
import torch

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from feedback_pusht_baseline import PushTFeedbackEnv
from rgb_pose_frontend import PushTRGBPoseEstimator, render_pusht_rgb_frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--image-size", type=int, choices=(96, 512), default=512)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.episodes <= 0 or args.warmup < 0:
        raise SystemExit("--episodes must be positive and --warmup must be non-negative")

    env = PushTFeedbackEnv(obs_type="state", render_mode=None)
    estimator = PushTRGBPoseEstimator(canvas_size=float(env.world_size))
    render_times: list[float] = []
    estimate_times: list[float] = []
    try:
        for index in range(args.warmup + args.episodes):
            env.reset(seed=args.seed + index)
            started = time.perf_counter()
            frame = render_pusht_rgb_frame(env, image_size=args.image_size)
            rendered = time.perf_counter()
            estimator.estimate(frame)
            finished = time.perf_counter()
            if index >= args.warmup:
                render_times.append(rendered - started)
                estimate_times.append(finished - rendered)
    finally:
        env.close()

    render_array = np.asarray(render_times, dtype=np.float64)
    estimate_array = np.asarray(estimate_times, dtype=np.float64)
    total_array = render_array + estimate_array
    print(f"python={platform.python_version()}")
    print(f"platform={platform.platform()}")
    print(f"processor={platform.processor() or 'unknown'}")
    print(f"numpy={np.__version__}")
    print(f"opencv={cv2.__version__} opencv_threads={cv2.getNumThreads()} optimized={cv2.useOptimized()}")
    print(f"torch={torch.__version__} cuda_available={torch.cuda.is_available()}")
    print(f"torch_threads={torch.get_num_threads()} torch_interop_threads={torch.get_num_interop_threads()}")
    print(f"image={args.image_size}x{args.image_size} episodes={args.episodes} warmup={args.warmup}")
    for name, values in (
        ("render_ms", render_array),
        ("estimate_ms", estimate_array),
        ("total_ms", total_array),
    ):
        print(
            f"{name}=mean:{values.mean() * 1000:.2f} "
            f"median:{np.median(values) * 1000:.2f} "
            f"p95:{np.percentile(values, 95) * 1000:.2f}"
        )


if __name__ == "__main__":
    main()
