"""Evaluate FlowContact with direct target re-planning on no-wall PushT.

Each iteration creates a bounded straight-line SE(2) subgoal from the current
pose to ``env.goal_pose``.  The trained FlowContact model scores the boundary,
the normal push backend executes one selected contact, and the next iteration
starts from the resulting state.  BIT* is not used.

Example
-------
``.venv-pusht/bin/python -m archive.adaptive.target_replan_experiment --seeds 0 1 2 3 4``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from feedback_pusht_baseline import PushTFeedbackEnv, coverage_for_pose
from pusht_adapter import PusherTransitPlanner, ShortFlowPlanner, active_tee_face, wrap_angle
from pusht_flow_contact_viz import (
    ActiveAdaptiveContact,
    choose_device,
    is_reflex_corner,
    load_generator_push_geometry,
    load_geometry_template,
    load_model,
    predict_heatmap,
    release_adaptive_contact,
    run_normal_peak_push,
    scored_candidate_order,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/flow_contact_ddp_4gpu_bs32/best.pt"))
    parser.add_argument("--geometry-template", type=Path, default=Path("train/sample_000.npz"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--max-replans", type=int, default=40)
    parser.add_argument("--flow-step", type=float, default=17.0)
    parser.add_argument("--flow-angle-deg", type=float, default=12.03)
    parser.add_argument("--push-top-k", type=int, default=16)
    parser.add_argument("--push-backend", choices=("normal", "mpc"), default="normal")
    parser.add_argument("--push-steps", type=int, default=40, help="MPC steps per short target when --push-backend=mpc")
    parser.add_argument("--normal-step-pixels", type=float, default=0.75)
    parser.add_argument("--normal-max-travel", type=float, default=58.0)
    parser.add_argument("--normal-patience", type=int, default=4)
    parser.add_argument("--normal-min-gain", type=float, default=0.0005)
    parser.add_argument("--normal-drop-tolerance", type=float, default=0.01)
    parser.add_argument("--normal-release-pixels", type=float, default=5.0)
    parser.add_argument("--normal-distance-mode", choices=("flow", "fixed"), default="flow")
    parser.add_argument("--normal-fixed-push", type=float, default=20.0)
    parser.add_argument("--normal-min-push", type=float, default=4.0)
    parser.add_argument("--normal-max-push", type=float, default=30.0)
    parser.add_argument("--normal-overshoot", type=float, default=0.0)
    parser.add_argument("--push-safety-margin", type=float, default=8.0)
    parser.add_argument("--allow-corners", action="store_true")
    parser.add_argument("--allow-occluded", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("runs/target-replan/direct-target-results.json"))
    return parser.parse_args()


def pose_metrics(env: PushTFeedbackEnv) -> dict[str, float]:
    current = np.asarray(env.current_pose(), dtype=np.float32)
    goal = np.asarray(env.goal_pose, dtype=np.float32)
    return {
        "translation_error": float(np.linalg.norm(goal[:2] - current[:2])),
        "rotation_error": abs(float(wrap_angle(float(goal[2] - current[2])))),
        "goal_coverage": float(coverage_for_pose(env, goal)),
        "x": float(current[0]),
        "y": float(current[1]),
        "angle": float(current[2]),
    }


def run_episode(args: argparse.Namespace, model, template_points, template_normals, shift, device, seed: int) -> dict:
    from feedback_pusht_baseline import (
        ContactApproach,
        FamilyOfModesMPC,
        FeedbackMPCConfig,
        FixedContactTracker,
        run_short_feedback_push,
    )

    # This historical executor has approach paths for the base samples only.
    generator_points, generator_normals, _, _, tangent_offsets = load_generator_push_geometry()
    count = len(generator_points)
    if (len(template_points) < count
            or not np.allclose(template_points[:count] - shift, generator_points, atol=1e-4)
            or not np.allclose(template_normals[:count], generator_normals, atol=1e-4)):
        raise ValueError("Base candidates must match the PushT generator geometry")
    action_mask = np.arange(len(template_points)) < count
    env = PushTFeedbackEnv(obs_type="state", render_mode=None)
    env.control_hz = 30
    env.k_p = 50.0
    env.k_v = 14.0
    env.reset(seed=int(seed))
    planner = ShortFlowPlanner(
        max_translation=float(args.flow_step),
        max_rotation=np.deg2rad(float(args.flow_angle_deg)),
    )
    transit_check = PusherTransitPlanner(
        env, grid_resolution=8.0, safety_margin=float(args.push_safety_margin)
    )
    radius = float(next(iter(env.agent.shapes)).radius)
    controller = FamilyOfModesMPC(FeedbackMPCConfig()) if args.push_backend == "mpc" else None
    episode = {
        "seed": int(seed),
        "initial": pose_metrics(env),
        "replans": [],
    }
    failed_reason = None

    try:
        for replan_index in range(1, max(1, int(args.max_replans)) + 1):
            before = pose_metrics(env)
            if before["goal_coverage"] >= float(env.success_threshold):
                break
            if planner.reached(env.current_pose(), env.goal_pose):
                break

            prediction = predict_heatmap(
                env,
                planner,
                model,
                template_points,
                template_normals,
                shift,
                device,
                reachability_mask=action_mask,
                adaptive_window=1,
            )
            short_before = float(coverage_for_pose(env, prediction.target_pose))
            order = scored_candidate_order(prediction)
            attempts = []
            chosen = None
            result = None
            # Match the normal backend's candidate filtering and retry logic.
            for rank in range(min(max(1, int(args.push_top_k)), len(order))):
                index = int(order[rank])
                contact = active_tee_face(
                    prediction.current_points_world[index],
                    env.current_pose(),
                    approach_direction_world=-prediction.normals_world[index],
                )
                if contact.is_corner and not args.allow_corners:
                    if contact.corner_index is None or is_reflex_corner(contact.corner_index):
                        attempts.append({"rank": rank, "index": index, "score": float(prediction.scores[index]), "status": "skipped_reflex_corner"})
                        continue
                if not args.allow_occluded and float(tangent_offsets[index]) > radius + 1.0:
                    attempts.append({"rank": rank, "index": index, "score": float(prediction.scores[index]), "status": "skipped_occluded"})
                    continue
                if args.push_backend == "normal":
                    if not transit_check._point_is_free(np.asarray(env.agent.position)):
                        attempts.append({"rank": rank, "index": index, "score": float(prediction.scores[index]), "status": "start_in_collision"})
                        break
                    result = run_normal_peak_push(
                        env,
                        prediction,
                        index,
                        step_pixels=float(args.normal_step_pixels),
                        max_travel=float(args.normal_max_travel),
                        patience=int(args.normal_patience),
                        min_gain=float(args.normal_min_gain),
                        drop_tolerance=float(args.normal_drop_tolerance),
                        distance_mode=args.normal_distance_mode,
                        fixed_push=float(args.normal_fixed_push),
                        min_push=float(args.normal_min_push),
                        max_push=float(args.normal_max_push),
                        overshoot=float(args.normal_overshoot),
                    )
                    if result["status"] in {"normal_peak", "normal_max_travel"}:
                        point, normal = generator_points[index], generator_normals[index]
                        active = ActiveAdaptiveContact(
                            index, point, normal, FixedContactTracker(point, normal, radius)
                        )
                        before_release = len(env.contact_events)
                        # The next transit starts here and checks the full safety margin.
                        release = release_adaptive_contact(
                            env, active,
                            release_distance=max(args.normal_release_pixels, args.push_safety_margin + 1.0),
                        )
                        result["retreat_contacts"] = len(env.contact_events) - before_release
                        if not release["released"] or not transit_check._point_is_free(env.agent.position):
                            result["status"] = "release_clearance_failed"
                else:
                    # Use the same model-selected contact override as the
                    # visualization script's MPC backend.  The MPC routine
                    # performs its own retract, transit and contact recovery.
                    current_pose = np.asarray(env.current_pose(), dtype=np.float32)
                    rotation = np.array(
                        [[np.cos(current_pose[2]), -np.sin(current_pose[2])],
                         [np.sin(current_pose[2]), np.cos(current_pose[2])]],
                        dtype=np.float32,
                    )
                    contact_point_local = generator_points[index].astype(np.float32)
                    contact_point_world = contact_point_local @ rotation.T + current_pose[:2]
                    outward = (generator_normals[index] @ rotation.T).astype(np.float32)
                    outward /= max(float(np.linalg.norm(outward)), 1e-8)
                    contact = active_tee_face(
                        contact_point_world,
                        current_pose,
                        approach_direction_world=-outward,
                        corner_tolerance=1e-4,
                    )
                    approach = contact_point_world + outward * (radius + float(args.push_safety_margin) + 4.0)
                    if not transit_check._point_is_free(approach):
                        attempts.append({"rank": rank, "index": index, "score": float(prediction.scores[index]), "status": "approach_not_free"})
                        continue
                    candidate = ContactApproach(
                        face=contact.face,
                        contact_point_local=contact_point_local,
                        contact_point=contact_point_world.astype(np.float32),
                        outward=outward,
                        approach=approach.astype(np.float32),
                        fast_score=float(prediction.scores[index]),
                        full_score=float("inf"),
                        transit_path=None,
                    )
                    old_dynamics = (env.control_hz, env.k_p, env.k_v)
                    env.control_hz, env.k_p, env.k_v = 10.0, 100.0, 20.0
                    try:
                        result = run_short_feedback_push(
                            env,
                            controller,
                            prediction.target_pose,
                            int(args.push_steps),
                            contact_override=candidate,
                        )
                    finally:
                        env.control_hz, env.k_p, env.k_v = old_dynamics
                attempts.append({
                    "rank": rank,
                    "index": index,
                    "score": float(prediction.scores[index]),
                    "status": str(result["status"]),
                    "steps": int(result.get("steps", 0)),
                    "short_coverage": float(result.get("short_coverage", short_before)),
                    "flow_push": float(result.get("flow_push", 0.0)),
                    "push_distance": float(result.get("push_distance", 0.0)),
                    "transit_margin": float(result.get("transit_margin", 0.0)),
                    "transit_contacts": int(result.get("transit_contacts", 0)),
                    "retreat_contacts": int(result.get("retreat_contacts", 0)),
                })
                planning_failures = {
                    "normal_pre_ready_failed", "normal_ready_out_of_bounds",
                    "normal_contact_out_of_range", "normal_transit_failed",
                    "normal_start_in_collision", "contact_transit_failed",
                    "contact_acquisition_failed", "contact_selection_failed",
                    "contact_recovery_failed",
                }
                if str(result["status"]) not in planning_failures:
                    chosen = (rank, index)
                    break

            after = pose_metrics(env)
            record = {
                "replan": replan_index,
                "current_before": before,
                "target_pose": np.asarray(prediction.target_pose, dtype=float).tolist(),
                "flow_translation": float(np.linalg.norm(prediction.target_pose[:2] - prediction.current_pose[:2])),
                "flow_rotation": abs(float(wrap_angle(float(prediction.target_pose[2] - prediction.current_pose[2])))),
                "short_coverage_before": short_before,
                "chosen_rank": None if chosen is None else int(chosen[0]),
                "chosen_index": None if chosen is None else int(chosen[1]),
                "chosen_score": None if chosen is None else float(prediction.scores[chosen[1]]),
                "attempts": attempts,
                "current_after": after,
                "goal_coverage_gain": after["goal_coverage"] - before["goal_coverage"],
            }
            episode["replans"].append(record)
            if result is not None and result["status"] == "release_clearance_failed":
                failed_reason = result["status"]
                break
            if chosen is None:
                failed_reason = "no_feasible_candidate"
                break
        else:
            failed_reason = "max_replans"
        final = pose_metrics(env)
        episode["final"] = final
        episode["replans_count"] = len(episode["replans"])
        episode["success"] = bool(
            final["goal_coverage"] >= float(env.success_threshold)
            or planner.reached(env.current_pose(), env.goal_pose)
        )
        episode["failure_reason"] = None if episode["success"] else (failed_reason or "goal_not_reached")
        episode["successful_pushes"] = sum(
            1 for item in episode["replans"] if item["chosen_index"] is not None
        )
        episode["mean_goal_coverage_gain"] = float(np.mean([item["goal_coverage_gain"] for item in episode["replans"]])) if episode["replans"] else 0.0
        episode["max_goal_coverage"] = max([episode["initial"]["goal_coverage"]] + [item["current_after"]["goal_coverage"] for item in episode["replans"]])
        return episode
    finally:
        env.close()


def main() -> None:
    args = parse_args()
    device = choose_device(args.device)
    model, _, epoch = load_model(args.checkpoint, device)
    template_points, template_normals, shift = load_geometry_template(
        args.geometry_template, int(model.config.point_count)
    )
    results = [run_episode(args, model, template_points, template_normals, shift, device, seed) for seed in args.seeds]
    summary = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": int(epoch),
        "flow_planner": "direct_target_linear",
        "flow_step_pixels": float(args.flow_step),
        "flow_step_angle_degrees": float(args.flow_angle_deg),
        "push_backend": args.push_backend,
        "environment": "PushTFeedbackEnv_1024_no_walls",
        "results": results,
        "aggregate": {
            "episodes": len(results),
            "successes": sum(bool(item["success"]) for item in results),
            "success_rate": float(np.mean([bool(item["success"]) for item in results])) if results else 0.0,
            "mean_replans": float(np.mean([item["replans_count"] for item in results])) if results else 0.0,
            "mean_final_goal_coverage": float(np.mean([item["final"]["goal_coverage"] for item in results])) if results else 0.0,
            "mean_final_translation_error": float(np.mean([item["final"]["translation_error"] for item in results])) if results else 0.0,
            "mean_final_rotation_error": float(np.mean([item["final"]["rotation_error"] for item in results])) if results else 0.0,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["aggregate"], indent=2))
    for item in results:
        print(json.dumps({
            "seed": item["seed"], "success": item["success"],
            "replans": item["replans_count"], "final": item["final"],
            "failure_reason": item["failure_reason"],
        }, indent=2))


if __name__ == "__main__":
    main()
