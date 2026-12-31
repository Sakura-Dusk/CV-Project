"""Shared trajectory controller and viewer for PushT-family objects.

The viewer deliberately knows nothing about a particular polygon.  An object
adapter supplies the environment, local boundary candidates, Flow scorer,
trajectory planner and goal metric.  PushT and PushAny therefore execute the
same measured trajectory loop and use the same pause, overlay and recording
behaviour.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pygame

from adaptive_force_trajectory import TrajectoryPlan
from feedback_pusht_baseline import FeedbackVisualizer, VisualizationStopped


class SharedTrajectoryVisualizer(FeedbackVisualizer):
    """PushT's FeedbackVisualizer with object-provided rings and overlays."""

    def __init__(self, adapter, *, show: bool, video: Path | None, fps: int):
        super().__init__(
            adapter.env,
            show=show,
            video_path=video,
            fps=fps,
            window_size=768,
        )
        self.adapter = adapter
        self.plan = None
        self.flow_index = 0
        self.control_index = 0
        self.path_error = 0.0
        self.max_path_error = 0.0
        self.max_prediction_error = 0.0
        self.final_state = None
        self.pusher_path: list[tuple[int, int]] = []
        if self.window is not None:
            pygame.display.set_caption(f"{adapter.name} FlowContact")

    def _rings_for_pose(self, pose):
        angle = float(pose[2])
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, -s], [s, c]], dtype=np.float64)
        return [
            [
                tuple(np.rint(point @ rotation.T + pose[:2]).astype(int))
                for point in ring
            ]
            for ring in self.adapter.rings_local
        ]

    def _draw_pose(self, pose, fill, outline, width):
        if self.surface is None:
            return
        rings = self._rings_for_pose(np.asarray(pose, dtype=np.float64))
        if fill is not None and rings:
            pygame.draw.polygon(self.surface, fill, rings[0])
            for hole in rings[1:]:
                pygame.draw.polygon(self.surface, (248, 248, 248), hole)
        for ring in rings:
            pygame.draw.lines(self.surface, outline, True, ring, width)

    def set_plan(self, plan):
        self.plan = plan
        self.final_state = None
        self.flow_index = 0
        self.control_index = 0
        self.path_error = 0.0
        self.max_path_error = 0.0
        self.max_prediction_error = 0.0
        self.pusher_path = []

    def set_progress(self, *, flow_index, control_index, path_error,
                     max_path_error, max_prediction_error):
        self.flow_index = int(flow_index)
        self.control_index = int(control_index)
        self.path_error = float(path_error)
        self.max_path_error = float(max_path_error)
        self.max_prediction_error = float(max_prediction_error)

    def set_final(self, *, success, coverage, seed, plans, strokes,
                  point_changes, direction_changes=0):
        self.final_state = {
            "success": bool(success),
            "coverage": float(coverage),
            "seed": int(seed),
            "plans": int(plans),
            "strokes": int(strokes),
            "point_changes": int(point_changes),
            "direction_changes": int(direction_changes),
        }

    def capture_shared(
        self,
        status,
        *,
        points_local,
        normals_local,
        candidate_mask,
        scores,
        selected,
        path,
        detail=None,
        planned_contact=None,
        planned_contact_local=None,
        transit_path=None,
        replan_index=0,
        stroke_index=0,
    ):
        from pusht_flow_contact_viz import draw_stroke_paths, draw_text_panel, pixel

        def overlay(surface):
            if self.final_state is not None:
                outcome = "Goal reached" if self.final_state["success"] else "Stopped before goal"
                goal_text = getattr(self.adapter, "goal_text", "goal")
                draw_text_panel(
                    surface,
                    [
                        f"{outcome} | coverage {self.final_state['coverage']:.2%} | {goal_text}",
                        f"Seed {self.final_state['seed']} | {self.adapter.name} | "
                        f"plans {self.final_state['plans']} | strokes {self.final_state['strokes']} | "
                        f"point changes {self.final_state['point_changes']} | "
                        f"direction changes {self.final_state['direction_changes']}",
                    ],
                    height=48,
                )
                return

            plan = self.plan
            if plan is not None:
                draw_stroke_paths(
                    surface,
                    plan,
                    self.flow_index,
                    self.control_index,
                    rings_local=self.adapter.rings_local,
                )
            if path is not None and len(path) > 1:
                # The base FeedbackVisualizer draws the pusher transit path.
                # Draw the measured object trajectory here so the shared
                # PushT/PushAny view exposes both predicted and actual paths.
                pygame.draw.lines(
                    surface,
                    (30, 180, 190),
                    False,
                    [pixel(np.asarray(pose)[:2]) for pose in path],
                    3,
                )

            current = self.adapter.env.current_pose()
            valid = np.flatnonzero(candidate_mask)
            if getattr(self.adapter, "show_contact_heatmap", False) and scores is not None and len(valid):
                values = np.asarray(scores, dtype=np.float32)[valid]
                from pusht_flow_contact_viz import normalized_scores, score_color, draw_legend

                norm = normalized_scores(values)
                world = np.asarray(points_local)[valid] @ self._rotation(float(current[2])).T + current[:2]
                for position in range(len(valid)):
                    next_position = (position + 1) % len(valid)
                    color = score_color(
                        (float(norm[position]) + float(norm[next_position])) / 2.0
                    )
                    pygame.draw.line(
                        surface,
                        color,
                        pixel(world[position]),
                        pixel(world[next_position]),
                        6,
                    )
                    pygame.draw.circle(surface, color, pixel(world[position]), 3)
                draw_legend(surface, "0.00", "1.00")

            if selected is not None and candidate_mask[selected]:
                point = (
                    np.asarray(points_local[selected]) @ self._rotation(float(current[2])).T
                    + current[:2]
                )
                outward = self._rotation(float(current[2])) @ normals_local[selected]
                outward = outward / max(float(np.linalg.norm(outward)), 1e-8)
                inward = -outward
                pygame.draw.circle(surface, (255, 125, 20), pixel(point), 8, 3)
                pygame.draw.line(surface, (255, 125, 20), pixel(point), pixel(point + 32 * inward), 3)

            panel = status
            if plan is not None:
                panel = (
                    f"Plan {replan_index} | Model Flow {self.flow_index + 1}/{len(plan.flow_scores)} | "
                    f"control {self.control_index + 1}/{len(plan.path) - 1} | "
                    f"stroke {stroke_index}/{len(plan.strokes)} | {status}"
                )
            draw_text_panel(
                surface,
                [
                    panel,
                    detail or (
                        f"path error {self.path_error:.2f}px | "
                        f"max path error {self.max_path_error:.2f}px | "
                        "Space pause | Esc stop"
                    ),
                ],
                height=82 if plan is not None else 48,
            )
            if plan is not None:
                # Keep the planning status and the two sampling scales visible
                # while a stroke is running. The model Flow boundaries are
                # shown on the first bar and the finer control reference on
                # the second bar.
                left = 12
                right = surface.get_width() - 12
                bar_left = left + 48
                width = max(1, right - bar_left)
                flow_count = max(1, len(plan.flow_poses) - 1)
                control_count = max(1, len(plan.control_poses) - 1)
                flow_index = int(np.clip(self.flow_index + 1, 0, flow_count))
                control_index = int(np.clip(self.control_index + 1, 0, control_count))
                flow_y, control_y = 55, 71
                pygame.draw.line(surface, (210, 214, 218), (bar_left, flow_y), (right, flow_y), 4)
                pygame.draw.line(surface, (210, 214, 218), (bar_left, control_y), (right, control_y), 4)
                pygame.draw.line(
                    surface,
                    (0, 147, 165),
                    (bar_left, flow_y),
                    (bar_left + round(width * flow_index / flow_count), flow_y),
                    4,
                )
                pygame.draw.line(
                    surface,
                    (147, 61, 193),
                    (bar_left, control_y),
                    (bar_left + round(width * control_index / control_count), control_y),
                    4,
                )
                flow_font = pygame.font.Font(None, 14)
                surface.blit(flow_font.render("Flow", True, (0, 105, 120)), (left, flow_y - 7))
                surface.blit(flow_font.render("control", True, (105, 45, 145)), (left, control_y - 7))
                # Orange ticks identify the model-Flow boundaries on the
                # control-scale bar, matching the previous PushT display.
                for boundary in np.asarray(plan.control_offsets, dtype=int):
                    x = bar_left + round(width * int(boundary) / control_count)
                    pygame.draw.line(surface, (220, 117, 13), (x, control_y - 6), (x, control_y + 6), 2)
                pygame.draw.circle(
                    surface,
                    (147, 61, 193),
                    (bar_left + round(width * control_index / control_count), control_y),
                    5,
                )

        self.capture(
            status,
            planned_contact=planned_contact,
            planned_contact_local=planned_contact_local,
            transit_path=transit_path,
            replan_index=replan_index,
            mpc_step=stroke_index,
            draw_overlay=overlay,
        )

    @staticmethod
    def _rotation(angle):
        c, s = np.cos(float(angle)), np.sin(float(angle))
        return np.array([[c, -s], [s, c]], dtype=np.float64)


def run_shared_trajectory_viewer(adapter, args) -> None:
    """Run the common PushT trajectory controller for one object adapter."""

    env = adapter.env
    env.reset(seed=args.seed, options=adapter.reset_options())
    after_reset = getattr(adapter, "after_reset", None)
    if callable(after_reset):
        after_reset()
    renderer = SharedTrajectoryVisualizer(
        adapter,
        show=not args.headless,
        video=args.video,
        fps=args.video_fps,
    )
    renderer.font = None

    path = [env.current_pose().copy()]
    previous_index = None
    window_index = 0
    stroke_count = 0
    point_changes = 0
    direction_changes = 0
    rgb_runtime_deadline = (
        time.monotonic() + float(args.rgb_max_runtime_seconds)
        if getattr(args, "pose_source", "state") == "rgb"
        else None
    )
    runtime_limit_reported = False

    def check_rgb_runtime() -> None:
        nonlocal runtime_limit_reported
        if rgb_runtime_deadline is None or time.monotonic() < rgb_runtime_deadline:
            return
        if not runtime_limit_reported:
            print(
                "RGB runtime limit reached "
                f"({float(args.rgb_max_runtime_seconds):.1f}s)"
            )
            runtime_limit_reported = True
        raise VisualizationStopped()

    def goal_reached_for_plan(pose):
        return bool(adapter.goal_reached(np.asarray(pose, dtype=np.float64)))

    def goal_reached_from_feedback():
        feedback_checker = getattr(adapter, "feedback_goal_reached", None)
        if callable(feedback_checker):
            return bool(feedback_checker())
        return bool(adapter.goal_reached(np.asarray(env.current_pose(), dtype=np.float64)))

    def one_window():
        nonlocal previous_index, window_index, stroke_count, point_changes, direction_changes
        check_rgb_runtime()
        current = env.current_pose().copy()
        adapter.refresh()
        check_rgb_runtime()
        started = time.perf_counter()
        renderer.plan = None
        reference_path = adapter.reference_path(current)
        scores_cache = []
        last_score_frame = 0.0

        def score(source, target):
            check_rgb_runtime()
            values = np.asarray(adapter.score(source, target), dtype=np.float32)
            scores_cache.append(values.copy())
            return values

        if callable(getattr(adapter, "score_batch", None)):
            adapter_score_batch = adapter.score_batch
            adapter_supports_progress = bool(
                getattr(adapter_score_batch, "supports_progress", False)
            )

            def score_batch(sources, targets, *, progress=None):
                check_rgb_runtime()
                values = np.asarray(
                    adapter_score_batch(sources, targets, progress=progress)
                    if adapter_supports_progress
                    else adapter_score_batch(sources, targets),
                    dtype=np.float32,
                )
                scores_cache.extend(row.copy() for row in values)
                return values

            score.batch = score_batch
            score.supports_batch = True
            score_batch.supports_progress = adapter_supports_progress

        def scoring_progress(index, count):
            """Keep a visible run responsive while model Flows are scored."""
            nonlocal last_score_frame
            if renderer.surface is None:
                return
            now = time.perf_counter()
            if index < count and now - last_score_frame < 0.08:
                renderer._handle_events()
                return
            last_score_frame = now
            renderer._handle_events()
            renderer.capture_shared(
                f"Scoring model Flow {index}/{count}",
                points_local=adapter.points,
                normals_local=adapter.normals,
                candidate_mask=adapter.selection_mask,
                scores=None,
                selected=None,
                path=path,
                detail="Model inference in progress | Esc stop",
                replan_index=window_index + 1,
            )

        plan = adapter.controller.plan(
            reference_path,
            score,
            previous=previous_index,
            flow_step=args.flow_step,
            flow_angle=np.deg2rad(args.flow_angle_deg),
            reached=goal_reached_for_plan,
            on_score=scoring_progress if renderer.surface is not None else None,
        )
        planning_seconds = time.perf_counter() - started
        window_index += 1
        renderer.set_plan(plan)
        scores = scores_cache[0] if scores_cache else None
        print(
            f"plan {window_index}/{args.max_replans} coverage={adapter.coverage():.3f}"
        )
        print(
            f"planner: {adapter.planner_name} | {len(plan.flow_poses) - 1} model Flows | "
            f"{len(plan.control_poses) - 1} controls ({args.flow_step:g} px / "
            f"{args.flow_angle_deg:g} deg) | {len(plan.strokes)} strokes | "
            f"rollout tolerance {plan.tolerance:g} px | "
            f"execution tolerance {getattr(adapter.controller, 'execution_tolerance', plan.tolerance):g} px | "
            f"{planning_seconds:.2f}s"
        )
        print(
            "planned (index, force ticks): "
            f"{[(int(s.index), len(s.states)) for s in plan.strokes]}"
        )
        if not plan.strokes:
            print("trajectory stopped: no normal push makes progress inside tolerance")
            return False

        for number, stroke in enumerate(plan.strokes):
            selected = int(stroke.index)
            material_changed = (
                previous_index is not None
                and not np.array_equal(adapter.points[previous_index], adapter.points[selected])
            )
            direction_changed = (
                previous_index is not None
                and not np.allclose(adapter.normals[previous_index], adapter.normals[selected], atol=1e-7)
            )

            def on_step(_point):
                check_rgb_runtime()
                feedback_pose = getattr(
                    adapter.controller, "last_feedback_pose", None
                )
                if feedback_pose is None:
                    feedback_pose = env.current_pose()
                measured = adapter.controller.state(feedback_pose)
                flow, control, error = plan.project(stroke.segment, measured)
                renderer.set_progress(
                    flow_index=flow,
                    control_index=control,
                    path_error=error,
                    max_path_error=max(renderer.max_path_error, error),
                    max_prediction_error=renderer.max_prediction_error,
                )
                path.append(np.asarray(feedback_pose, dtype=np.float32).copy())
                renderer.capture_shared(
                    f"contact {selected}",
                    points_local=adapter.points,
                    normals_local=adapter.normals,
                    candidate_mask=adapter.selection_mask,
                    scores=scores,
                    selected=selected,
                    path=path,
                    detail=(
                        f"anchor error {getattr(getattr(env, 'measurements', None), 'max_contact_error_pixels', 0.0):.2g}px | "
                        f"impulse angle {getattr(getattr(env, 'measurements', None), 'max_impulse_angle_degrees', 0.0):.2g}deg"
                    ),
                    planned_contact_local=adapter.points[selected],
                    replan_index=window_index,
                    stroke_index=number + 1,
                )

            def on_move(phase):
                check_rgb_runtime()
                # Physical pusher environments expose the complete planned
                # transit polyline. Direct-force environments never call this
                # callback, so the shared loop remains backend agnostic.
                transit_path = getattr(env, "planned_transit_path", None)
                renderer.capture_shared(
                    f"pusher {phase} contact {selected}",
                    points_local=adapter.points,
                    normals_local=adapter.normals,
                    candidate_mask=adapter.selection_mask,
                    scores=scores,
                    selected=selected,
                    path=path,
                    planned_contact_local=adapter.points[selected],
                    transit_path=transit_path,
                    replan_index=window_index,
                    stroke_index=number + 1,
                )

            result = adapter.controller.execute(
                env,
                plan,
                number,
                check_steps=max(
                    1,
                    int(
                        getattr(
                            args,
                            "adaptive_max_flow_steps",
                            getattr(args, "max_steps_per_flow", 120),
                        )
                    ),
                ),
                on_step=on_step,
                on_move=on_move,
            )
            end_pose = (
                np.asarray(adapter.controller.last_feedback_pose, dtype=np.float32).copy()
                if getattr(adapter.controller, "last_feedback_pose", None) is not None
                else env.current_pose().copy()
            )
            path.append(end_pose.copy())
            record = {
                **result,
                "plan_index": window_index,
                "stroke_index": number + 1,
                "material_point_changed": bool(material_changed),
                "direction_changed": bool(direction_changed),
                "coverage": float(adapter.coverage()),
            }
            print(json.dumps(record, indent=2, default=float))
            if result["steps"]:
                stroke_count += 1
                point_changes += int(material_changed)
                direction_changes += int(direction_changed)
                previous_index = selected
            if goal_reached_from_feedback():
                return True
            if result["status"] != "stroke_complete":
                print(f"trajectory requests replan reason={result['status']}")
                # Match PushT's trajectory loop. A stroke that made measured
                # progress is recoverable by replanning from that measured
                # pose. A pusher that failed before applying pressure has no
                # valid execution state to continue from, so stop cleanly.
                if result.get("actuator") == "pusher" and not result["steps"]:
                    print(
                        f"pusher stopped before applying pressure reason={result['status']}"
                    )
                    return False
                return True
        print("trajectory requests replan reason=plan_exhausted")
        return True

    try:
        if (
            getattr(args, "auto", False)
            or getattr(args, "auto_record", False)
            or getattr(args, "auto_replan", False)
            or getattr(args, "once", False)
        ):
            for _ in range(1 if args.once else int(args.max_replans)):
                check_rgb_runtime()
                if goal_reached_from_feedback():
                    break
                if not one_window():
                    break
        else:
            renderer.capture_shared(
                f"{adapter.name} seed={args.seed} | SPACE plan | A auto | ESC quit",
                points_local=adapter.points,
                normals_local=adapter.normals,
                candidate_mask=adapter.selection_mask,
                scores=None,
                selected=None,
                path=path,
            )
            while True:
                check_rgb_runtime()
                for event in pygame.event.get():
                    if event.type == pygame.QUIT or (
                        event.type == pygame.KEYDOWN and event.key in (pygame.K_ESCAPE, pygame.K_q)
                    ):
                        return
                    if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                        one_window()
                    if event.type == pygame.KEYDOWN and event.key == pygame.K_a:
                        for _ in range(int(args.max_replans)):
                            if goal_reached_from_feedback() or not one_window():
                                break
                if renderer.clock is not None:
                    renderer.clock.tick(30)
    except VisualizationStopped:
        pass
    finally:
        if runtime_limit_reported:
            # Do not perform a new RGB inference during timeout cleanup.  A
            # previously accepted estimate can still determine the displayed
            # success flag, while the physical coverage remains the final
            # evaluation metric.
            latest_estimate = getattr(adapter, "latest_rgb_estimate", None)
            success = bool(adapter.feedback_goal_reached()) if latest_estimate is not None else False
        else:
            success = goal_reached_from_feedback()
        renderer.set_final(
            success=success,
            coverage=adapter.coverage(),
            seed=args.seed,
            plans=window_index,
            strokes=stroke_count,
            point_changes=point_changes,
            direction_changes=direction_changes,
        )
        renderer.capture_shared(
            "final",
            points_local=adapter.points,
            normals_local=adapter.normals,
            candidate_mask=adapter.selection_mask,
            scores=None,
            selected=None,
            path=path,
        )
        renderer.close()
        close = getattr(env, "close", None)
        if callable(close):
            close()
    # Reuse the value computed before closing the environment.  In RGB mode
    # this also prevents a timeout from triggering one more frame estimation
    # after the watchdog has already stopped the episode.
    final_success = success
    print(
        f"trajectory plans={window_index} replans={max(0, window_index - 1)} "
        f"strokes={stroke_count} point_changes={point_changes} "
        f"direction_changes={direction_changes}"
    )
    if final_success:
        print(f"success coverage={adapter.coverage():.3f} after plan {window_index}")
    print(f"auto final coverage={adapter.coverage():.3f}")
