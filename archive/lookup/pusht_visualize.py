"""Interactive PushT viewer for geometry and response-library backends."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pygame

from pusht_adapter import (
    BITStar2DPlanner,
    DryRunFlowBackend,
    PlanarFlowGeometryBackend,
    PusherTransitPlanner,
    PushTContactEnv,
    PushTAdapter,
    PushTPrediction,
    PushTInput,
    ShortFlowPlanner,
    draw_overlay,
)
from .pusht_contact_pipeline import BACKENDS, DEFAULT_BANK, make_adapter, configure_environment, executor_options


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--planner-root", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--backend",
        choices=("geometry", "dry-run", "lookup", "lookup-multiscale"),
        help="contact backend",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bank-dir", type=Path, default=DEFAULT_BANK)
    parser.add_argument("--points", type=int, default=64)
    parser.add_argument(
        "--damping",
        type=float,
        default=0.0,
        help="Pymunk space damping used by PushT",
    )
    parser.add_argument(
        "--flow-step",
        type=float,
        default=30.0,
        help="maximum translation of each short reference flow in pixels",
    )
    parser.add_argument(
        "--flow-angle-deg",
        type=float,
        default=10.0,
        help="maximum rotation of each short reference flow in degrees",
    )
    parser.add_argument(
        "--max-replans",
        type=int,
        default=30,
        help="maximum short pushes for the A key",
    )
    parser.add_argument(
        "--flow-planner",
        choices=("linear", "bitstar"),
        default="linear",
        help="short-flow planner used before the contact predictor",
    )
    parser.add_argument(
        "--planner-scale",
        type=float,
        default=0.002,
        help="PushT pixels to metres scale used by the optional BIT* planner",
    )
    parser.add_argument("--save", type=Path, default=Path("runs/pusht-episode.npz"))
    return parser.parse_args()


def predict_short_flow(
    env: PushTContactEnv,
    adapter: PushTAdapter,
    flow_planner: ShortFlowPlanner,
) -> tuple[PushTInput, PushTPrediction, np.ndarray]:
    current_pose = env.current_pose()
    short_target = flow_planner.next_pose(current_pose, env.goal_pose)
    adapter_input, prediction = adapter.predict_poses(current_pose, short_target)
    return adapter_input, prediction, short_target


class ContactAwareExecutor:
    """Execute one predicted push with safe transit and contact checks."""

    def __init__(self, env: PushTContactEnv) -> None:
        self.env = env
        self.transit_planner = PusherTransitPlanner(
            env,
            grid_resolution=8.0,
            safety_margin=4.0,
        )
        self.state = "TRANSIT"
        self.status = "idle"
        self.last_push_direction: np.ndarray | None = None
        self.last_contact_point: np.ndarray | None = None
        self.last_transit_path: np.ndarray | None = None
        self.switch_distance = 32.0
        self.retract_distance = 45.0
        self.contact_tolerance = 16.0

    def reset(self) -> None:
        self.state = "TRANSIT"
        self.status = "idle"
        self.last_push_direction = None
        self.last_contact_point = None
        self.last_transit_path = None

    def _distance_to_block(self) -> float:
        point = tuple(np.asarray(self.env.agent.position, dtype=np.float64))
        return min(
            float(shape.point_query(point).distance)
            for shape in self.env.block.shapes
        )

    def _draw(
        self,
        adapter_input: PushTInput,
        prediction: PushTPrediction,
    ) -> None:
        self.env.render()
        draw_overlay(
            self.env,
            adapter_input,
            prediction,
            self.env.contact_events[-20:],
            f"{self.state} | {self.status} | contacts={len(self.env.contact_events)}",
            transit_path=self.last_transit_path,
        )

    def _execute_path(
        self,
        path: np.ndarray,
        state: str,
        adapter_input: PushTInput,
        prediction: PushTPrediction,
    ) -> None:
        self.state = state
        self.last_transit_path = np.asarray(path, dtype=np.float32)
        for start, end in zip(self.last_transit_path[:-1], self.last_transit_path[1:]):
            distance = float(np.linalg.norm(end - start))
            steps = max(1, int(np.ceil(distance / 5.0)))
            for target in np.linspace(start, end, steps + 1, dtype=np.float32)[1:]:
                self.env.step(np.clip(target, 0, 512))
                self._draw(adapter_input, prediction)

    def _retract(
        self,
        adapter_input: PushTInput,
        prediction: PushTPrediction,
    ) -> None:
        if self.last_push_direction is None:
            return
        current = np.asarray(self.env.agent.position, dtype=np.float32)
        target = current - self.last_push_direction * self.retract_distance
        target = np.clip(target, 20.0, 492.0)
        self.status = "retracting before transfer"
        # The reverse push direction points away from the contacted boundary.
        # A short direct withdrawal avoids asking the grid planner to start
        # from a configuration that can still be touching the block.
        self._execute_path(
            np.vstack((current, target)),
            "RETRACT",
            adapter_input,
            prediction,
        )
        if self._distance_to_block() < self.switch_distance:
            self.status = "retraction clearance insufficient"
        else:
            self.status = "clear of block"

    def execute(
        self,
        adapter_input: PushTInput,
        prediction: PushTPrediction,
    ) -> bool:
        if (
            self.last_push_direction is not None
            and self._distance_to_block() < self.switch_distance
        ):
            self._retract(adapter_input, prediction)

        direction = prediction.orientation
        radius = float(next(iter(self.env.agent.shapes)).radius)
        approach = prediction.contact_point - direction * (radius + 8.0)
        push_target = prediction.contact_point + direction * prediction.push_distance
        current = np.asarray(self.env.agent.position, dtype=np.float32)

        try:
            transit_path = self.transit_planner.plan(current, approach)
        except RuntimeError as error:
            self.state = "TRANSIT"
            self.status = f"blocked: {error}"
            self.last_transit_path = None
            return False

        self.status = "moving to approach pose"
        contact_count_before = len(self.env.contact_events)
        self._execute_path(
            transit_path,
            "TRANSIT",
            adapter_input,
            prediction,
        )

        if len(self.env.contact_events) > contact_count_before:
            self.state = "CONTACT"
            self.status = "unexpected contact during transit"
            self.last_push_direction = direction.copy()
            self._retract(adapter_input, prediction)
            return False

        self.state = "CONTACT"
        self.status = "checking predicted contact"
        self._draw(adapter_input, prediction)

        self.state = "PUSH"
        self.status = "pushing"
        confirmed_contact = False
        contact_mismatch = False
        for target in np.linspace(
            approach,
            push_target,
            30,
            dtype=np.float32,
        ):
            self.env.step(np.clip(target, 0, 512))
            new_events = self.env.contact_events[contact_count_before:]
            if new_events and not confirmed_contact:
                first_contact = new_events[0]
                contact_error = float(
                    np.linalg.norm(first_contact.point - prediction.contact_point)
                )
                if contact_error > self.contact_tolerance:
                    contact_mismatch = True
                    self.status = f"contact mismatch {contact_error:.1f}px"
                    break
                confirmed_contact = True
                self.status = "contact confirmed"
            self._draw(adapter_input, prediction)

        self.last_push_direction = direction.copy()
        self.last_contact_point = prediction.contact_point.copy()
        if not confirmed_contact and not contact_mismatch:
            self.status = "no contact"

        self._retract(adapter_input, prediction)
        return confirmed_contact and not contact_mismatch


def main() -> None:
    args = parse_args()
    selected_backend = "dry-run" if args.dry_run else (args.backend or "geometry")
    if selected_backend not in ("geometry", "dry-run", "lookup", "lookup-multiscale"):
        raise SystemExit(f"未知接触后端：{selected_backend}")
    if selected_backend in ("lookup", "lookup-multiscale") and args.flow_planner != "linear":
        raise SystemExit("响应库演示当前只支持 linear 短目标")

    adapter = make_adapter(selected_backend, args.points, args.bank_dir)
    env = PushTContactEnv(obs_type="state", render_mode="human", damping=args.damping)
    env.control_hz = 30
    env.k_p = 50.0
    env.k_v = 14.0

    if args.flow_planner == "bitstar":
        if args.planner_root is None:
            raise SystemExit("--flow-planner bitstar requires --planner-root")
        flow_planner = BITStar2DPlanner(
            adapter.local_points,
            planner_root=args.planner_root,
            max_translation=args.flow_step,
            max_rotation=np.deg2rad(args.flow_angle_deg),
            pixel_scale=args.planner_scale,
        )
    else:
        flow_planner = ShortFlowPlanner(
            max_translation=args.flow_step,
            max_rotation=np.deg2rad(args.flow_angle_deg),
        )

    from .pusht_lookup_executor import BankPrimitiveExecutor
    if selected_backend in ("lookup", "lookup-multiscale"):
        executor = None
    else:
        executor = ContactAwareExecutor(env)

    try:
        env.reset(seed=args.seed)
        configure_environment(env, adapter, selected_backend)
        if selected_backend in ("lookup", "lookup-multiscale"):
            executor = BankPrimitiveExecutor(
                env,
                frame_callback=lambda inp, pred, exe: exe._draw(inp, pred),
                **executor_options(selected_backend),
            )
        prediction: PushTPrediction | None = None
        adapter_input: PushTInput | None = None
        running = True
        control_period = 1.0 / env.control_hz

        while running:
            started = time.perf_counter()
            execute_requested = False
            auto_requested = False
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_p:
                        adapter_input, prediction, _ = predict_short_flow(env, adapter, flow_planner)
                    elif event.key == pygame.K_e and prediction is not None and adapter_input is not None:
                        execute_requested = True
                    elif event.key == pygame.K_a:
                        auto_requested = True
                    elif event.key == pygame.K_r:
                        env.reset()
                        configure_environment(env, adapter, selected_backend)
                        if selected_backend in ("lookup", "lookup-multiscale"):
                            executor = BankPrimitiveExecutor(
                                env,
                                frame_callback=lambda inp, pred, exe: exe._draw(inp, pred),
                                **executor_options(selected_backend),
                            )
                        else:
                            executor.reset()
                        prediction = None
                        adapter_input = None
                    elif event.key == pygame.K_s:
                        env.save_episode(args.save)
                        print(f"saved {args.save}")

            if auto_requested:
                for _ in range(args.max_replans):
                    if selected_backend in ("lookup", "lookup-multiscale"):
                        if not executor.prepare_for_observation():
                            break
                        if executor.first_hit_success:
                            break
                    elif flow_planner.reached(env.current_pose(), env.goal_pose):
                        break
                    adapter_input, prediction, _ = predict_short_flow(env, adapter, flow_planner)
                    executor.execute(adapter_input, prediction)
                    if getattr(executor, "first_hit_success", False):
                        break
            elif execute_requested and prediction is not None and adapter_input is not None:
                if selected_backend in ("lookup", "lookup-multiscale"):
                    if executor.prepare_for_observation():
                        adapter_input, prediction, _ = predict_short_flow(env, adapter, flow_planner)
                executor.execute(adapter_input, prediction)
            elif selected_backend in ("lookup", "lookup-multiscale") and not executor.first_hit_success:
                mouse = np.asarray(pygame.mouse.get_pos(), dtype=np.float32)
                executor._advance(mouse, "MANUAL")
            elif selected_backend in ("geometry", "dry-run") and prediction is None:
                env.step(np.asarray(pygame.mouse.get_pos(), dtype=np.float32))

            backend_label = type(adapter.predictor).__name__
            planner_label = getattr(flow_planner, "last_status", "linear short flow")
            executor_label = f"{executor.state} {executor.status}"
            draw_overlay(
                env,
                adapter_input,
                prediction,
                env.contact_events[-20:],
                f"{backend_label} | {planner_label} | {executor_label} | P 预测 | E 推动 | A 自动 | S 保存 | R 重置",
                transit_path=executor.last_transit_path,
            )
            time.sleep(max(0.0, control_period - (time.perf_counter() - started)))
    finally:
        env.close()


if __name__ == "__main__":
    main()
