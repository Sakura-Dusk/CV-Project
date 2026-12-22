"""Run one top-1 FlowContact contact through the Feedback MPC push stack.

The model predicts 256 contact scores for a BIT* short flow.  The highest
scoring boundary point is converted into a ``ContactApproach`` and passed to
``run_short_feedback_push`` with ``contact_override``.  The baseline's transit,
contact acquisition, and Family-of-Modes MPC then generate the actual pusher
actions.

Usage:
    python pusht_flow_contact_push_test.py --seed 0 --max-steps 40
    python pusht_flow_contact_push_test.py --seed 0 --video outputs/push.mp4
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from feedback_pusht_baseline import (
    ContactApproach,
    FamilyOfModesMPC,
    FeedbackMPCConfig,
    FeedbackVisualizer,
    PushTFeedbackEnv,
    run_short_feedback_push,
)
from pusht_flow_contact_viz import (
    build_planner,
    choose_device,
    is_reflex_corner,
    load_geometry_template,
    load_model,
    predict_heatmap,
)
from pusht_adapter import PusherTransitPlanner, active_tee_face


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("runs/flow-contact-final-gpu4567/best.pt"),
    )
    parser.add_argument(
        "--geometry-template",
        type=Path,
        default=Path("training/samples/pusht/sample_000.npz"),
    )
    parser.add_argument(
        "--planner-root",
        type=Path,
        default=Path("third_party/Receding-Horizon-Pushing"),
    )
    parser.add_argument(
        "--flow-planner",
        choices=("generator", "bitstar", "linear"),
        default="generator",
    )
    parser.add_argument("--planner-scale", type=float, default=0.002)
    parser.add_argument("--flow-step", type=float, default=17.0)
    parser.add_argument("--flow-angle-deg", type=float, default=12.03)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=40)
    parser.add_argument("--safety-margin", type=float, default=8.0)
    parser.add_argument("--contact-tolerance", type=float, default=3.0)
    parser.add_argument(
        "--top-k",
        type=int,
        default=16,
        help="try this many highest-scoring contacts until one is feasible",
    )
    parser.add_argument(
        "--candidate-rank",
        type=int,
        default=None,
        help="force one score rank (0 = literal top-1) instead of searching",
    )
    parser.add_argument(
        "--allow-corners",
        action="store_true",
        help=(
            "also try reflex/concave corners; convex corners are tried by "
            "default"
        ),
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help="optional MP4 of transit/contact/MPC steps",
    )
    return parser.parse_args()


def build_contact_override(
    env: PushTFeedbackEnv,
    prediction,
    index: int,
    safety_margin: float,
) -> ContactApproach:
    top_world = prediction.current_points_world[index]
    outward = prediction.normals_world[index].astype(np.float32)
    contact = active_tee_face(
        top_world,
        env.current_pose(),
        approach_direction_world=-outward,
    )
    outward = contact.normal_world.astype(np.float32)
    radius = float(next(iter(env.agent.shapes)).radius)
    approach = (
        contact.point_world
        + outward * (radius + safety_margin + 4.0)
    ).astype(np.float32)
    return ContactApproach(
        face=contact.face,
        contact_point_local=contact.point_local.astype(np.float32),
        contact_point=contact.point_world.astype(np.float32),
        outward=outward,
        approach=approach,
        fast_score=float(prediction.scores[index]),
        full_score=float("inf"),
        transit_path=None,
    )


def main() -> None:
    args = parse_args()
    device = choose_device(args.device)
    model, _, epoch = load_model(args.checkpoint, device)
    template_points, template_normals, shift = load_geometry_template(
        args.geometry_template,
        int(model.config.point_count),
    )

    env = PushTFeedbackEnv(obs_type="state", render_mode=None)
    # FeedbackMPCConfig.dt is 0.1 s; keep the gym control period consistent
    # with the baseline (10 Hz), not the 30 Hz used for mouse teleoperation.
    env.control_hz = 10.0
    env.reset(seed=args.seed)
    initial_pose = env.current_pose().copy()

    body_points = template_points - shift
    stride = max(1, len(body_points) // 64)
    planner_points = body_points[::stride]
    planner = build_planner(
        args,
        planner_points,
        world_size=float(env.world_size),
        include_walls=False,
    )

    print("BIT* planning and model inference...")
    prediction = predict_heatmap(
        env,
        planner,
        model,
        template_points,
        template_normals,
        shift,
        device,
    )
    order = np.argsort(-prediction.scores)
    top = int(order[0])
    print(
        f"epoch={epoch} top_index={top} "
        f"score={float(prediction.scores[top]):.4f} "
        f"target={np.round(prediction.target_pose, 3)}"
    )

    if args.candidate_rank is not None:
        rank = int(np.clip(args.candidate_rank, 0, len(order) - 1))
        ranks = [rank]
    else:
        ranks = list(range(min(max(1, args.top_k), len(order))))

    controller = FamilyOfModesMPC(FeedbackMPCConfig())
    transit_check = PusherTransitPlanner(
        env,
        grid_resolution=8.0,
        safety_margin=args.safety_margin,
    )
    visualizer = None
    if args.video is not None:
        visualizer = FeedbackVisualizer(
            env,
            show=False,
            video_path=args.video,
            fps=10,
        )

    attempts: list[dict[str, object]] = []
    chosen_rank: int | None = None
    chosen_index: int | None = None
    contact_override: ContactApproach | None = None
    result: dict[str, object] | None = None
    started = time.perf_counter()
    try:
        for rank in ranks:
            index = int(order[rank])
            contact = active_tee_face(
                prediction.current_points_world[index],
                env.current_pose(),
                approach_direction_world=-prediction.normals_world[index],
            )
            if contact.is_corner and not args.allow_corners:
                if contact.corner_index is None or is_reflex_corner(
                    contact.corner_index
                ):
                    attempts.append(
                        {
                            "rank": rank,
                            "index": index,
                            "score": float(prediction.scores[index]),
                            "status": "skipped_reflex_corner",
                        }
                    )
                    continue

            outward = contact.normal_world.astype(np.float32)
            radius = float(next(iter(env.agent.shapes)).radius)
            approach = (
                contact.point_world
                + outward * (radius + args.safety_margin + 4.0)
            ).astype(np.float32)
            if not transit_check._point_is_free(approach):
                attempts.append(
                    {
                        "rank": rank,
                        "index": index,
                        "score": float(prediction.scores[index]),
                        "status": "approach_not_free",
                    }
                )
                continue

            candidate = build_contact_override(
                env,
                prediction,
                index,
                args.safety_margin,
            )
            print(
                f"try rank={rank} index={index} "
                f"score={float(prediction.scores[index]):.4f} "
                f"face={candidate.face.index}"
            )
            result = run_short_feedback_push(
                env,
                controller,
                prediction.target_pose,
                args.max_steps,
                visualizer=visualizer,
                replan_index=1,
                contact_override=candidate,
                contact_tolerance_pixels=args.contact_tolerance,
            )
            attempts.append(
                {
                    "rank": rank,
                    "index": index,
                    "score": float(prediction.scores[index]),
                    "status": str(result["status"]),
                    "steps": int(result["steps"]),
                    "short_coverage": float(result["short_coverage"]),
                    "contact_error": float(result.get("contact_error", 0.0)),
                }
            )
            if result["status"] not in (
                "contact_transit_failed",
                "contact_acquisition_failed",
                "mpc_failed",
            ):
                chosen_rank = rank
                chosen_index = index
                contact_override = candidate
                break
    finally:
        if visualizer is not None:
            visualizer.close()
    elapsed = time.perf_counter() - started

    if result is None:
        summary: dict[str, object] = {
            "ok": False,
            "status": "no_feasible_candidate",
            "attempts": attempts,
            "initial_pose": initial_pose.tolist(),
            "final_pose": env.current_pose().tolist(),
            "target_pose": prediction.target_pose.tolist(),
            "elapsed_s": elapsed,
        }
    else:
        summary = {
            "ok": bool(result["ok"]),
            "status": str(result["status"]),
            "steps": int(result["steps"]),
            "short_coverage": float(result["short_coverage"]),
            "global_coverage": float(env._get_coverage()),
            "contact_events": len(env.contact_events),
            "elapsed_s": elapsed,
            "initial_pose": initial_pose.tolist(),
            "final_pose": env.current_pose().tolist(),
            "target_pose": prediction.target_pose.tolist(),
            "chosen_rank": chosen_rank,
            "chosen_index": chosen_index,
            "chosen_score": (
                None
                if chosen_index is None
                else float(prediction.scores[chosen_index])
            ),
            "contact_point": (
                None
                if contact_override is None
                else contact_override.contact_point.tolist()
            ),
            "outward": (
                None
                if contact_override is None
                else contact_override.outward.tolist()
            ),
            "attempts": attempts,
        }
    print(json.dumps(summary, indent=2))
    env.close()


if __name__ == "__main__":
    main()
