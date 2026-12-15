"""Feedback Pusher-Slider baseline adapted to gym-pusht.

The controller follows the motion-cone and Family-of-Modes formulation from
Hogan and Rodriguez, while keeping PushT's native Pymunk simulation as the
execution ground truth. It uses an oracle state observation and converts the
paper's contact-frame velocity command into PushT's target-position action.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cvxpy as cp
from gym_pusht.envs.pusht import pymunk_to_shapely
import numpy as np
import pygame

from pusht_adapter import (
    BoundaryFace,
    BITStar2DPlanner,
    PushTContactEnv,
    PusherTransitPlanner,
    ShortFlowPlanner,
    TeeContact,
    active_tee_face,
    rotation_2d,
    tee_boundary_faces,
    tee_boundary_local,
    tee_center_of_gravity_local,
    tee_outline_local,
    wrap_angle,
)


MODE_STICK = "sticking"
MODE_SLIDE_UP = "sliding_up"
MODE_SLIDE_DOWN = "sliding_down"
SCREEN_TO_MODEL = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.float64)


@dataclass
class FeedbackMPCConfig:
    pixel_scale: float = 0.002
    horizon_steps: int = 11
    horizon_seconds: float = 1.1
    pusher_radius_pixels: float = 15.0
    pusher_friction: float = 1.0
    table_friction: float = 1.0
    limit_surface_radius_m: float = 0.12
    max_normal_speed_mps: float = 0.10
    min_normal_speed_mps: float = 0.005
    max_tangent_speed_mps: float = 0.10
    mode_margin_mps: float = 1e-4
    position_weight: float = 10.0
    angle_weight: float = 3.0
    terminal_position_weight: float = 200.0
    terminal_angle_weight: float = 100.0
    control_weight: float = 0.5
    finite_difference_state: float = 1e-5
    finite_difference_control: float = 1e-5
    solver: str = "OSQP"
    flow_step_pixels: float = 30.0
    flow_angle_degrees: float = 10.0
    short_pose_translation_tolerance_pixels: float = 8.0
    short_pose_rotation_tolerance_degrees: float = 5.0

    @property
    def dt(self) -> float:
        return self.horizon_seconds / self.horizon_steps

    @property
    def pusher_radius_m(self) -> float:
        return self.pusher_radius_pixels * self.pixel_scale

    @property
    def limit_surface_c(self) -> float:
        return 1.0 / self.limit_surface_radius_m

    @property
    def short_pose_rotation_tolerance(self) -> float:
        return np.deg2rad(self.short_pose_rotation_tolerance_degrees)


@dataclass
class FeedbackState:
    cog_pose: np.ndarray
    pusher_position: np.ndarray
    pusher_velocity: np.ndarray
    contact: TeeContact
    p_x: float
    p_y: float


@dataclass
class ContactApproach:
    """A feasible candidate contact and its scored transit path."""

    face: BoundaryFace
    contact_point_local: np.ndarray
    contact_point: np.ndarray
    outward: np.ndarray
    approach: np.ndarray
    fast_score: float
    full_score: float
    transit_path: np.ndarray | None = None


@dataclass
class MPCResult:
    command_local: np.ndarray
    mode: str
    cost: float
    predicted_states: np.ndarray
    status: str


class PushTFeedbackEnv(PushTContactEnv):
    """PushT with the requested free 1024-pixel workspace."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("world_size", 1024.0)
        kwargs.setdefault("remove_walls", True)
        kwargs.setdefault(
            "goal_pose",
            np.array([512.0, 512.0, np.pi / 4.0], dtype=np.float32),
        )
        super().__init__(*args, **kwargs)


class VisualizationStopped(RuntimeError):
    """Raised when the interactive viewer is closed by the user."""


class FeedbackVisualizer:
    """Render Feedback baseline state and optionally encode it as an MP4."""

    def __init__(
        self,
        env: PushTFeedbackEnv,
        show: bool = False,
        video_path: Path | None = None,
        fps: int = 10,
        window_size: int = 768,
    ) -> None:
        self.env = env
        self.show = bool(show)
        self.video_path = None if video_path is None else Path(video_path)
        self.fps = max(1, int(fps))
        self.canvas_size = int(round(env.world_size))
        self.window_size = int(window_size)
        self.surface: pygame.Surface | None = None
        self.window: pygame.Surface | None = None
        self.clock: pygame.time.Clock | None = None
        self.font: pygame.font.Font | None = None
        self.writer = None
        self.paused = False

        if not self.show and self.video_path is None:
            return

        pygame.init()
        self.surface = pygame.Surface((self.canvas_size, self.canvas_size))
        self.font = pygame.font.Font(None, 24)
        if self.show:
            try:
                self.window = pygame.display.set_mode(
                    (self.window_size, self.window_size),
                    pygame.DOUBLEBUF,
                )
            except pygame.error:
                self.window = pygame.display.set_mode(
                    (self.window_size, self.window_size)
                )
            pygame.display.set_caption("Feedback PushT baseline")
            self.clock = pygame.time.Clock()

        if self.video_path is not None:
            try:
                import cv2
            except ImportError as error:
                self.close()
                raise RuntimeError("Video export requires OpenCV") from error
            self.video_path.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.writer = cv2.VideoWriter(
                str(self.video_path),
                fourcc,
                float(self.fps),
                (self.canvas_size, self.canvas_size),
            )
            if not self.writer.isOpened():
                self.close()
                raise RuntimeError(f"Unable to open video output {self.video_path}")

    @staticmethod
    def _points_for_pose(pose: np.ndarray) -> list[tuple[int, int]]:
        pose = np.asarray(pose, dtype=np.float32)
        rotation = rotation_2d(float(pose[2]))
        points = tee_outline_local()
        world_points = points @ rotation.T + pose[:2]
        return [tuple(np.round(point).astype(int)) for point in world_points]

    def _draw_pose(
        self,
        pose: np.ndarray,
        fill: tuple[int, int, int] | None,
        outline: tuple[int, int, int],
        width: int,
    ) -> None:
        if self.surface is None:
            return
        points = self._points_for_pose(pose)
        if fill is not None:
            pygame.draw.polygon(self.surface, fill, points)
        pygame.draw.lines(self.surface, outline, True, points, width)

    def _draw_line_path(
        self,
        path: np.ndarray | None,
        color: tuple[int, int, int],
        width: int,
    ) -> None:
        if self.surface is None or path is None or len(path) < 2:
            return
        points = [tuple(np.round(point[:2]).astype(int)) for point in path]
        pygame.draw.lines(self.surface, color, False, points, width)

    def _handle_events(self) -> None:
        if not self.show:
            return
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                raise VisualizationStopped
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    raise VisualizationStopped
                if event.key == pygame.K_SPACE:
                    self.paused = not self.paused

        while self.paused:
            if self.clock is not None:
                self.clock.tick(30)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    raise VisualizationStopped
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        raise VisualizationStopped
                    if event.key == pygame.K_SPACE:
                        self.paused = False

    def capture(
        self,
        status: str,
        short_target: np.ndarray | None = None,
        planned_contact: np.ndarray | None = None,
        planned_contact_local: np.ndarray | None = None,
        predicted_contact: np.ndarray | None = None,
        active_contact: TeeContact | None = None,
        predicted_agent_target: np.ndarray | None = None,
        transit_path: np.ndarray | None = None,
        replan_index: int = 0,
        mpc_step: int = 0,
        present: bool = True,
    ) -> None:
        if self.surface is None:
            return
        self._handle_events()
        self.surface.fill((248, 248, 248))

        self._draw_pose(
            np.asarray(self.env.goal_pose),
            fill=None,
            outline=(80, 170, 90),
            width=4,
        )
        if short_target is not None:
            self._draw_pose(
                short_target,
                fill=None,
                outline=(150, 80, 190),
                width=3,
            )
        current_pose = np.array(
            [self.env.block.position.x, self.env.block.position.y, self.env.block.angle],
            dtype=np.float32,
        )
        if planned_contact_local is not None:
            planned_contact = (
                rotation_2d(float(current_pose[2]))
                @ np.asarray(planned_contact_local, dtype=np.float32)
                + current_pose[:2]
            )
        self._draw_pose(
            current_pose,
            fill=(185, 185, 185),
            outline=(25, 25, 25),
            width=3,
        )
        self._draw_line_path(transit_path, (30, 180, 190), 3)

        for event in self.env.contact_events[-40:]:
            point = tuple(np.round(event.point).astype(int))
            pygame.draw.circle(self.surface, (245, 150, 30), point, 4, 2)

        if planned_contact is not None:
            point = tuple(np.round(planned_contact).astype(int))
            pygame.draw.circle(self.surface, (220, 35, 35), point, 8, 3)
        if predicted_contact is not None:
            point = tuple(np.round(predicted_contact).astype(int))
            pygame.draw.circle(self.surface, (210, 45, 210), point, 6, 2)
        if active_contact is not None:
            point = tuple(np.round(active_contact.point_world).astype(int))
            pygame.draw.circle(self.surface, (255, 125, 20), point, 7, 3)
            normal_end = active_contact.point_world + 18.0 * active_contact.normal_world
            pygame.draw.line(
                self.surface,
                (255, 125, 20),
                point,
                tuple(np.round(normal_end).astype(int)),
                3,
            )

        agent_point = np.asarray(self.env.agent.position, dtype=np.float32)
        agent_xy = tuple(np.round(agent_point).astype(int))
        radius = int(round(float(next(iter(self.env.agent.shapes)).radius)))
        pygame.draw.circle(self.surface, (45, 100, 220), agent_xy, radius)
        if predicted_agent_target is not None:
            target_xy = tuple(np.round(predicted_agent_target).astype(int))
            pygame.draw.line(self.surface, (235, 190, 30), agent_xy, target_xy, 3)
            pygame.draw.circle(self.surface, (235, 190, 30), target_xy, 5, 2)

        if self.font is not None:
            global_coverage = float(self.env._get_coverage())
            lines = [
                f"{status}",
                f"replan={replan_index}  mpc_step={mpc_step}",
                f"global coverage={global_coverage:.3f}",
                f"contacts={len(self.env.contact_events)}",
                "Space pause/resume   Esc stop",
            ]
            if short_target is not None:
                lines.append(
                    f"short coverage={coverage_for_pose(self.env, short_target):.3f}"
                )
            if planned_contact is not None and active_contact is not None:
                contact_error = float(
                    np.linalg.norm(
                        np.asarray(active_contact.point_world) - planned_contact
                    )
                )
                lines.append(f"contact error={contact_error:.1f}px")
            if predicted_contact is not None and active_contact is not None:
                model_contact_error = float(
                    np.linalg.norm(
                        np.asarray(active_contact.point_world) - predicted_contact
                    )
                )
                lines.append(f"model contact error={model_contact_error:.1f}px")
            panel_height = 8 + 22 * len(lines)
            pygame.draw.rect(
                self.surface,
                (255, 255, 255),
                pygame.Rect(6, 6, 420, panel_height),
            )
            for index, line in enumerate(lines):
                text = self.font.render(line, True, (20, 20, 20))
                self.surface.blit(text, (12, 10 + 22 * index))

        frame_rgb = np.transpose(
            pygame.surfarray.array3d(self.surface),
            axes=(1, 0, 2),
        )
        if self.writer is not None:
            import cv2

            self.writer.write(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
        if self.window is not None and present:
            display_surface = pygame.transform.smoothscale(
                self.surface,
                (self.window_size, self.window_size),
            )
            self.window.blit(display_surface, (0, 0))
            pygame.display.flip()
            if self.clock is not None:
                self.clock.tick(self.fps)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        if self.show:
            pygame.display.quit()
        if self.surface is not None:
            pygame.quit()


def _body_to_world(body_pose: np.ndarray, local_point: np.ndarray) -> np.ndarray:
    return rotation_2d(float(body_pose[2])) @ np.asarray(local_point) + body_pose[:2]


def _body_cog_pose(env: PushTContactEnv) -> np.ndarray:
    body_pose = np.array(
        [env.block.position.x, env.block.position.y, env.block.angle],
        dtype=np.float32,
    )
    cog_local = np.asarray(env.block.center_of_gravity, dtype=np.float32)
    cog_world = _body_to_world(body_pose, cog_local)
    return np.array([cog_world[0], cog_world[1], body_pose[2]], dtype=np.float32)


def _model_cog_pose(env: PushTContactEnv, pixel_scale: float) -> np.ndarray:
    screen_pose = _body_cog_pose(env)
    return np.array(
        [
            float(screen_pose[0]) * pixel_scale,
            -float(screen_pose[1]) * pixel_scale,
            -float(screen_pose[2]),
        ],
        dtype=np.float64,
    )


def _goal_cog_pose(env: PushTContactEnv) -> np.ndarray:
    goal_pose = np.asarray(env.goal_pose, dtype=np.float32)
    cog_local = tee_center_of_gravity_local()
    cog_world = _body_to_world(goal_pose, cog_local)
    return np.array([cog_world[0], cog_world[1], goal_pose[2]], dtype=np.float32)


def _model_goal_cog_pose(
    env: PushTContactEnv,
    pixel_scale: float,
) -> np.ndarray:
    screen_pose = _goal_cog_pose(env)
    return _model_cog_pose_from_body_pose(screen_pose, pixel_scale)


def _model_cog_pose_from_body_pose(
    body_pose: np.ndarray,
    pixel_scale: float,
) -> np.ndarray:
    body_pose = np.asarray(body_pose, dtype=np.float32)
    cog_local = tee_center_of_gravity_local()
    cog_world = _body_to_world(body_pose, cog_local)
    return np.array(
        [
            float(cog_world[0]) * pixel_scale,
            -float(cog_world[1]) * pixel_scale,
            -float(body_pose[2]),
        ],
        dtype=np.float64,
    )


def coverage_for_pose(env: PushTContactEnv, target_pose: np.ndarray) -> float:
    """Measure overlap with a temporary target pose without changing env.goal_pose."""

    goal_body = env.get_goal_pose_body(np.asarray(target_pose, dtype=np.float32))
    goal_geometry = pymunk_to_shapely(goal_body, env.block.shapes)
    block_geometry = pymunk_to_shapely(env.block, env.block.shapes)
    goal_area = float(goal_geometry.area)
    if goal_area <= 1e-8:
        return 0.0
    return float(goal_geometry.intersection(block_geometry).area / goal_area)


def _face_basis_body(face: BoundaryFace, pose: np.ndarray) -> np.ndarray:
    """Return columns [inward normal, tangent] in world coordinates."""

    return rotation_2d(float(pose[2])) @ np.column_stack(
        [-face.outward_normal, face.tangent]
    )


def _model_face_basis_body(face: BoundaryFace) -> np.ndarray:
    outward_model = SCREEN_TO_MODEL @ face.outward_normal
    tangent_model = SCREEN_TO_MODEL @ face.tangent
    return np.column_stack([-outward_model, tangent_model])


def _contact_state(
    env: PushTContactEnv,
    contact: TeeContact,
    config: FeedbackMPCConfig,
) -> FeedbackState:
    body_pose = np.array(
        [env.block.position.x, env.block.position.y, env.block.angle],
        dtype=np.float32,
    )
    cog_local_screen = np.asarray(env.block.center_of_gravity, dtype=np.float64)
    cog_world_screen = _body_to_world(body_pose, cog_local_screen)
    cog_world_model = SCREEN_TO_MODEL @ (
        cog_world_screen.astype(np.float64) * config.pixel_scale
    )
    cog_pose = np.array(
        [cog_world_model[0], cog_world_model[1], -float(body_pose[2])],
        dtype=np.float64,
    )
    contact_relative_world = (
        contact.point_world.astype(np.float64) - cog_world_screen.astype(np.float64)
    ) * config.pixel_scale
    contact_relative_model = SCREEN_TO_MODEL @ contact_relative_world
    face_basis = rotation_2d(-float(body_pose[2])) @ _model_face_basis_body(
        contact.face
    )
    p_x = float(np.dot(contact_relative_model, face_basis[:, 0]))
    p_y = float(np.dot(contact_relative_model, face_basis[:, 1]))
    return FeedbackState(
        cog_pose=cog_pose,
        pusher_position=np.asarray(env.agent.position, dtype=np.float32).copy(),
        pusher_velocity=np.asarray(env.agent.velocity, dtype=np.float32).copy(),
        contact=contact,
        p_x=p_x,
        p_y=p_y,
    )


class PusherSliderModel:
    """Quasi-static hybrid model from the motion-cone formulation."""

    def __init__(self, config: FeedbackMPCConfig):
        self.config = config

    def motion_cone(self, p_x: float, p_y: float) -> tuple[float, float]:
        mu = self.config.pusher_friction
        c = self.config.limit_surface_c
        denominator_up = c * c + p_y * p_y - mu * p_x * p_y
        denominator_down = c * c + p_y * p_y + mu * p_x * p_y
        gamma_up = (mu * c * c - p_x * p_y + mu * p_x * p_x) / denominator_up
        gamma_down = (-mu * c * c - p_x * p_y - mu * p_x * p_x) / denominator_down
        return float(gamma_up), float(gamma_down)

    def continuous_dynamics(
        self,
        state: np.ndarray,
        control: np.ndarray,
        face: BoundaryFace,
        p_x: float,
        mode: str,
    ) -> np.ndarray:
        theta = float(state[2])
        p_y = float(state[3])
        v_n, v_t = np.asarray(control, dtype=np.float64)
        gamma_up, gamma_down = self.motion_cone(p_x, p_y)
        denominator = self.config.limit_surface_c**2 + p_x * p_x + p_y * p_y
        c2 = self.config.limit_surface_c**2
        q_matrix = np.array(
            [
                [c2 + p_y * p_y, p_x * p_y],
                [p_x * p_y, c2 + p_x * p_x],
            ],
            dtype=np.float64,
        ) / denominator
        if mode == MODE_STICK:
            projection = np.eye(2)
            theta_row = np.array([-p_y, p_x], dtype=np.float64) / denominator
            p_y_row = np.zeros(2, dtype=np.float64)
        elif mode == MODE_SLIDE_UP:
            projection = np.array([[1.0, 0.0], [gamma_up, 0.0]])
            theta_row = np.array([-p_y + gamma_up * p_x, 0.0]) / denominator
            p_y_row = np.array([-gamma_up, 0.0])
        elif mode == MODE_SLIDE_DOWN:
            projection = np.array([[1.0, 0.0], [gamma_down, 0.0]])
            theta_row = np.array([-p_y + gamma_down * p_x, 0.0]) / denominator
            p_y_row = np.array([-gamma_down, 0.0])
        else:
            raise ValueError(f"Unknown contact mode {mode}")

        face_basis_body = _model_face_basis_body(face)
        body_to_world = rotation_2d(theta) @ face_basis_body
        position_velocity = body_to_world @ q_matrix @ projection @ np.array(
            [v_n, v_t],
            dtype=np.float64,
        )
        theta_velocity = float(theta_row @ np.array([v_n, v_t], dtype=np.float64))
        p_y_velocity = float(p_y_row @ np.array([v_n, v_t], dtype=np.float64))
        return np.array(
            [position_velocity[0], position_velocity[1], theta_velocity, p_y_velocity],
            dtype=np.float64,
        )

    def linearize(
        self,
        state: np.ndarray,
        control: np.ndarray,
        face: BoundaryFace,
        p_x: float,
        mode: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        state = np.asarray(state, dtype=np.float64)
        control = np.asarray(control, dtype=np.float64)
        f0 = self.continuous_dynamics(state, control, face, p_x, mode)
        state_step = self.config.finite_difference_state
        control_step = self.config.finite_difference_control
        state_jacobian = np.zeros((4, 4), dtype=np.float64)
        control_jacobian = np.zeros((4, 2), dtype=np.float64)
        for index in range(4):
            perturbation = np.zeros(4, dtype=np.float64)
            perturbation[index] = state_step
            plus = self.continuous_dynamics(
                state + perturbation,
                control,
                face,
                p_x,
                mode,
            )
            minus = self.continuous_dynamics(
                state - perturbation,
                control,
                face,
                p_x,
                mode,
            )
            state_jacobian[:, index] = (plus - minus) / (2.0 * state_step)
        for index in range(2):
            perturbation = np.zeros(2, dtype=np.float64)
            perturbation[index] = control_step
            plus = self.continuous_dynamics(
                state,
                control + perturbation,
                face,
                p_x,
                mode,
            )
            minus = self.continuous_dynamics(
                state,
                control - perturbation,
                face,
                p_x,
                mode,
            )
            control_jacobian[:, index] = (plus - minus) / (2.0 * control_step)
        return f0, state_jacobian, control_jacobian


class FamilyOfModesMPC:
    """Finite-horizon QP controller using the paper's three mode schedules."""

    def __init__(self, config: FeedbackMPCConfig):
        self.config = config
        self.model = PusherSliderModel(config)
        self.mode_schedules = (
            (MODE_SLIDE_UP,) * (config.horizon_steps // 2)
            + (MODE_STICK,) * (config.horizon_steps - config.horizon_steps // 2),
            (MODE_SLIDE_DOWN,) * (config.horizon_steps // 2)
            + (MODE_STICK,) * (config.horizon_steps - config.horizon_steps // 2),
            (MODE_STICK,) * config.horizon_steps,
        )

    def _reference_states(
        self,
        current: np.ndarray,
        target: np.ndarray,
    ) -> np.ndarray:
        reference = np.empty((self.config.horizon_steps + 1, 4), dtype=np.float64)
        rotation_delta = wrap_angle(float(target[2] - current[2]))
        for step in range(self.config.horizon_steps + 1):
            fraction = step / self.config.horizon_steps
            reference[step, :2] = current[:2] + fraction * (target[:2] - current[:2])
            reference[step, 2] = current[2] + fraction * rotation_delta
            reference[step, 3] = current[3]
        return reference

    def _mode_constraints(
        self,
        state_nominal: np.ndarray,
        control_nominal: np.ndarray,
        state_error: cp.Expression,
        control_error: cp.Expression,
        face: BoundaryFace,
        p_x: float,
        mode: str,
    ) -> list[cp.Constraint]:
        gamma_up, gamma_down = self.model.motion_cone(p_x, state_nominal[3])
        v_n, v_t = control_nominal
        if mode == MODE_STICK:
            functions = (
                lambda u, g: u[1] - g * u[0],
                lambda u, g: -u[1] + g * u[0],
            )
            gammas = (gamma_up, gamma_down)
        elif mode == MODE_SLIDE_UP:
            functions = (lambda u, g: g * u[0] - u[1],)
            gammas = (gamma_up,)
        elif mode == MODE_SLIDE_DOWN:
            functions = (lambda u, g: u[1] - g * u[0],)
            gammas = (gamma_down,)
        else:
            raise ValueError(f"Unknown contact mode {mode}")

        constraints: list[cp.Constraint] = []
        for function, gamma in zip(functions, gammas):
            nominal_value = float(function(control_nominal, gamma))
            state_gradient = np.zeros(4, dtype=np.float64)
            state_step = self.config.finite_difference_state
            for index in range(4):
                plus = state_nominal.copy()
                minus = state_nominal.copy()
                plus[index] += state_step
                minus[index] -= state_step
                plus_gamma = self.model.motion_cone(p_x, plus[3])
                minus_gamma = self.model.motion_cone(p_x, minus[3])
                gamma_index = 0 if gamma == gamma_up else 1
                state_gradient[index] = (
                    function(control_nominal, plus_gamma[gamma_index])
                    - function(control_nominal, minus_gamma[gamma_index])
                ) / (2.0 * state_step)
            control_gradient = np.zeros(2, dtype=np.float64)
            for index in range(2):
                plus = control_nominal.copy()
                minus = control_nominal.copy()
                plus[index] += self.config.finite_difference_control
                minus[index] -= self.config.finite_difference_control
                control_gradient[index] = (
                    function(plus, gamma) - function(minus, gamma)
                ) / (2.0 * self.config.finite_difference_control)
            margin = 0.0 if mode == MODE_STICK else -self.config.mode_margin_mps
            constraints.append(
                nominal_value
                + state_gradient @ state_error
                + control_gradient @ control_error
                <= margin
            )

        constraints.extend(
            [
                control_nominal[0] + control_error[0]
                >= self.config.min_normal_speed_mps,
                control_nominal[0] + control_error[0]
                <= self.config.max_normal_speed_mps,
                control_nominal[1] + control_error[1]
                <= self.config.max_tangent_speed_mps,
                control_nominal[1] + control_error[1]
                >= -self.config.max_tangent_speed_mps,
            ]
        )
        return constraints

    def _solve_schedule(
        self,
        current: np.ndarray,
        target: np.ndarray,
        face: BoundaryFace,
        p_x: float,
        schedule: tuple[str, ...],
    ) -> MPCResult | None:
        horizon = self.config.horizon_steps
        reference = self._reference_states(current, target)
        state_error = cp.Variable((horizon + 1, 4))
        control_error = cp.Variable((horizon, 2))
        constraints: list[cp.Constraint] = [
            state_error[0] == current - reference[0]
        ]
        objective_terms: list[cp.Expression] = []
        state_weights = np.diag(
            [
                self.config.position_weight,
                self.config.position_weight,
                self.config.angle_weight,
                0.1,
            ]
        )
        terminal_weights = np.diag(
            [
                self.config.terminal_position_weight,
                self.config.terminal_position_weight,
                self.config.terminal_angle_weight,
                0.1,
            ]
        )
        zero_control = np.zeros(2, dtype=np.float64)
        identity = np.eye(4)
        for step, mode in enumerate(schedule):
            f0, state_jacobian, control_jacobian = self.model.linearize(
                reference[step],
                zero_control,
                face,
                p_x,
                mode,
            )
            defect = self.config.dt * f0 - (reference[step + 1] - reference[step])
            constraints.append(
                state_error[step + 1]
                == (identity + self.config.dt * state_jacobian) @ state_error[step]
                + self.config.dt * control_jacobian @ control_error[step]
                + defect
            )
            constraints.extend(
                self._mode_constraints(
                    reference[step],
                    zero_control,
                    state_error[step],
                    control_error[step],
                    face,
                    p_x,
                    mode,
                )
            )
            objective_terms.append(cp.quad_form(state_error[step + 1], state_weights))
            objective_terms.append(
                self.config.control_weight
                * cp.sum_squares(control_error[step])
            )
        objective_terms.append(cp.quad_form(state_error[horizon], terminal_weights))
        problem = cp.Problem(cp.Minimize(sum(objective_terms)), constraints)
        try:
            problem.solve(solver=self.config.solver, warm_start=True, verbose=False)
        except cp.error.SolverError:
            problem.solve(solver="CLARABEL", warm_start=True, verbose=False)
        if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            return None
        command = np.asarray(control_error.value[0], dtype=np.float64)
        predicted = np.asarray(state_error.value + reference, dtype=np.float64)
        return MPCResult(
            command_local=command,
            mode=schedule[0],
            cost=float(problem.value),
            predicted_states=predicted,
            status=str(problem.status),
        )

    def solve(
        self,
        current: np.ndarray,
        target: np.ndarray,
        face: BoundaryFace,
        p_x: float,
    ) -> MPCResult:
        results = [
            result
            for schedule in self.mode_schedules
            if (result := self._solve_schedule(current, target, face, p_x, schedule))
            is not None
        ]
        if not results:
            raise RuntimeError("All Family-of-Modes QPs were infeasible")
        return min(results, key=lambda result: result.cost)


def predicted_pusher_target(
    env: PushTContactEnv,
    state: np.ndarray,
    face: BoundaryFace,
    p_x: float,
    command_local: np.ndarray,
    mode: str,
    controller: FamilyOfModesMPC,
) -> np.ndarray:
    """Convert one model step into the next target position of the circle pusher."""

    _, pusher_target = predicted_contact_and_pusher_target(
        env,
        state,
        face,
        p_x,
        command_local,
        mode,
        controller,
    )
    return pusher_target


def predicted_contact_and_pusher_target(
    env: PushTContactEnv,
    state: np.ndarray,
    face: BoundaryFace,
    p_x: float,
    command_local: np.ndarray,
    mode: str,
    controller: FamilyOfModesMPC,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the model contact point and corresponding pusher action target."""

    state = np.asarray(state, dtype=np.float64)
    derivative = controller.model.continuous_dynamics(
        state,
        command_local,
        face,
        p_x,
        mode,
    )
    next_state = state + controller.config.dt * derivative
    theta = float(next_state[2])
    rotation = rotation_2d(theta)
    cog_world_pixels_model = next_state[:2] / controller.config.pixel_scale
    cog_local_pixels_model = SCREEN_TO_MODEL @ tee_center_of_gravity_local()
    body_position_model = cog_world_pixels_model - rotation @ cog_local_pixels_model
    face_basis_body = _model_face_basis_body(face)
    relative_contact_pixels = face_basis_body @ np.array(
        [p_x, next_state[3]],
        dtype=np.float64,
    ) / controller.config.pixel_scale
    contact_local_pixels_model = cog_local_pixels_model + relative_contact_pixels
    contact_world_model = body_position_model + rotation @ contact_local_pixels_model
    outward_model = rotation @ (SCREEN_TO_MODEL @ face.outward_normal)
    contact_world_screen = SCREEN_TO_MODEL @ contact_world_model
    outward_world_screen = SCREEN_TO_MODEL @ outward_model
    radius = float(next(iter(env.agent.shapes)).radius)
    pusher_target = np.clip(
        contact_world_screen + radius * outward_world_screen,
        0.0,
        env.world_size,
    ).astype(np.float32)
    return contact_world_screen.astype(np.float32), pusher_target


def choose_initial_contact(
    env: PushTContactEnv,
    target_pose: np.ndarray,
) -> tuple[np.ndarray, BoundaryFace]:
    """Choose a boundary midpoint opposite the desired translation."""

    body_pose = np.array(
        [env.block.position.x, env.block.position.y, env.block.angle],
        dtype=np.float32,
    )
    current = np.array(
        [env.block.position.x, env.block.position.y],
        dtype=np.float32,
    )
    target = np.asarray(target_pose, dtype=np.float32)
    desired = target[:2] - current[:2]
    desired_norm = float(np.linalg.norm(desired))
    if desired_norm < 1e-6:
        desired = np.array([1.0, 0.0], dtype=np.float32)
    else:
        desired = desired / desired_norm
    faces = tee_boundary_faces()
    rotation = rotation_2d(float(body_pose[2]))
    scores = []
    for face in faces:
        outward = rotation @ face.outward_normal
        scores.append(float(np.dot(outward, desired)))
    face = faces[int(np.argmin(scores))]
    local_midpoint = face.start + 0.5 * face.length * face.tangent
    point_world = rotation @ local_midpoint + body_pose[:2]
    return point_world.astype(np.float32), face


def select_clear_contact_approach(
    env: PushTFeedbackEnv,
    face: BoundaryFace,
    transit_planner: PusherTransitPlanner,
    safety_margin: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Choose a face point whose approach point clears the whole T geometry."""

    body_pose = np.array(
        [env.block.position.x, env.block.position.y, env.block.angle],
        dtype=np.float32,
    )
    rotation = rotation_2d(float(body_pose[2]))
    outward = rotation @ face.outward_normal
    radius = float(next(iter(env.agent.shapes)).radius)
    approach_clearance = radius + safety_margin + 4.0

    fractions = np.linspace(0.1, 0.9, 17, dtype=np.float32)
    fractions = sorted(fractions, key=lambda value: abs(float(value) - 0.5))
    for fraction in fractions:
        local_point = face.start + float(fraction) * face.length * face.tangent
        contact_point = rotation @ local_point + body_pose[:2]
        approach = contact_point + outward * approach_clearance
        if transit_planner._point_is_free(approach):
            return contact_point.astype(np.float32), outward.astype(np.float32), approach.astype(np.float32)
    return None


def fast_contact_se2_score(
    env: PushTFeedbackEnv,
    controller: FamilyOfModesMPC,
    target_body_pose: np.ndarray,
    contact: TeeContact,
) -> float:
    """Score a contact with a short analytical motion-cone rollout."""

    feedback_state = _contact_state(env, contact, controller.model.config)
    current = np.array(
        [*feedback_state.cog_pose, feedback_state.p_y],
        dtype=np.float64,
    )
    target = _model_cog_pose_from_body_pose(
        target_body_pose,
        controller.config.pixel_scale,
    )
    position_scale = max(float(np.linalg.norm(target[:2] - current[:2])), 0.01)
    angle_scale = max(
        abs(wrap_angle(float(target[2] - current[2]))),
        np.deg2rad(5.0),
    )
    horizon = min(controller.config.horizon_seconds, 0.5)
    normal_speeds = np.linspace(
        controller.config.min_normal_speed_mps,
        controller.config.max_normal_speed_mps,
        3,
    )
    tangent_speeds = (
        -controller.config.max_tangent_speed_mps,
        0.0,
        controller.config.max_tangent_speed_mps,
    )
    best_score = np.inf
    for mode in (MODE_STICK, MODE_SLIDE_UP, MODE_SLIDE_DOWN):
        for normal_speed in normal_speeds:
            for tangent_speed in tangent_speeds:
                control = np.array(
                    [normal_speed, tangent_speed],
                    dtype=np.float64,
                )
                derivative = controller.model.continuous_dynamics(
                    current,
                    control,
                    contact.face,
                    feedback_state.p_x,
                    mode,
                )
                predicted = current[:3] + horizon * derivative[:3]
                position_error = float(
                    np.linalg.norm(predicted[:2] - target[:2])
                ) / position_scale
                angle_error = abs(
                    wrap_angle(float(predicted[2] - target[2]))
                ) / angle_scale
                best_score = min(best_score, position_error + 0.5 * angle_error)
    return float(best_score)


def select_contact_approach_for_flow(
    env: PushTFeedbackEnv,
    controller: FamilyOfModesMPC,
    target_body_pose: np.ndarray,
    transit_planner: PusherTransitPlanner,
    safety_margin: float,
    samples_per_face: int = 5,
    shortlist_size: int = 3,
) -> ContactApproach | None:
    """Select a contact using fast SE(2) scoring and full MPC refinement."""

    body_pose = np.array(
        [env.block.position.x, env.block.position.y, env.block.angle],
        dtype=np.float32,
    )
    rotation = rotation_2d(float(body_pose[2]))
    radius = float(next(iter(env.agent.shapes)).radius)
    approach_clearance = radius + safety_margin + 4.0
    fractions = np.linspace(
        0.1,
        0.9,
        max(3, int(samples_per_face)),
        dtype=np.float32,
    )
    candidates: list[ContactApproach] = []
    for face in tee_boundary_faces():
        outward = rotation @ face.outward_normal
        for fraction in fractions:
            local_point = face.start + float(fraction) * face.length * face.tangent
            contact_point = rotation @ local_point + body_pose[:2]
            approach = contact_point + outward * approach_clearance
            if not transit_planner._point_is_free(approach):
                continue
            contact = active_tee_face(
                contact_point,
                body_pose,
                approach_direction_world=-outward,
            )
            fast_score = fast_contact_se2_score(
                env,
                controller,
                target_body_pose,
                contact,
            )
            candidates.append(
                ContactApproach(
                    face=contact.face,
                    contact_point_local=local_point.copy(),
                    contact_point=contact.point_world.copy(),
                    outward=outward.astype(np.float32),
                    approach=approach.astype(np.float32),
                    fast_score=fast_score,
                    full_score=np.inf,
                )
            )

    candidates.sort(key=lambda candidate: candidate.fast_score)
    shortlist_limit = max(1, int(shortlist_size))
    shortlisted: list[ContactApproach] = []
    shortlisted_faces: set[int] = set()
    body_translation = np.asarray(target_body_pose[:2], dtype=np.float64) - body_pose[:2]
    translation_norm = float(np.linalg.norm(body_translation))
    if translation_norm > 1e-8:
        translation_direction = body_translation / translation_norm
        normal_candidate = max(
            candidates,
            key=lambda candidate: float(
                np.dot(-candidate.outward, translation_direction)
            ),
        )
        shortlisted.append(normal_candidate)
        shortlisted_faces.add(normal_candidate.face.index)
    for candidate in candidates:
        if candidate.face.index in shortlisted_faces:
            continue
        shortlisted.append(candidate)
        shortlisted_faces.add(candidate.face.index)
        if len(shortlisted) >= shortlist_limit:
            break
    shortlisted = shortlisted[:shortlist_limit]
    feasible: list[ContactApproach] = []
    for candidate in shortlisted:
        try:
            candidate.transit_path = transit_planner.plan(
                np.asarray(env.agent.position),
                candidate.approach,
            )
        except RuntimeError:
            continue
        contact = active_tee_face(
            candidate.contact_point,
            body_pose,
            approach_direction_world=-candidate.outward,
        )
        feedback_state = _contact_state(
            env,
            contact,
            controller.model.config,
        )
        current = np.array(
            [*feedback_state.cog_pose, feedback_state.p_y],
            dtype=np.float64,
        )
        target = _model_cog_pose_from_body_pose(
            target_body_pose,
            controller.config.pixel_scale,
        )
        try:
            mpc_result = controller.solve(
                current,
                target,
                contact.face,
                feedback_state.p_x,
            )
        except RuntimeError:
            continue
        candidate.full_score = float(mpc_result.cost)
        feasible.append(candidate)

    if not feasible:
        return None
    return min(feasible, key=lambda candidate: candidate.full_score)


def acquire_contact_on_face(
    env: PushTFeedbackEnv,
    face: BoundaryFace,
    safety_margin: float = 8.0,
    visualizer: FeedbackVisualizer | None = None,
    short_target: np.ndarray | None = None,
    replan_index: int = 0,
    mpc_step: int = 0,
) -> TeeContact | None:
    """Move around the object and re-establish contact on a body-fixed face."""

    retract_from_block(env)
    planner = PusherTransitPlanner(
        env,
        grid_resolution=8.0,
        safety_margin=safety_margin,
    )
    selected = select_clear_contact_approach(
        env,
        face,
        planner,
        safety_margin,
    )
    if selected is None:
        return None
    contact_point, outward, approach = selected
    radius = float(next(iter(env.agent.shapes)).radius)
    contact_acquisition_distance = radius + safety_margin + 8.0
    try:
        path = planner.plan(np.asarray(env.agent.position), approach)
    except RuntimeError:
        return None
    for start, end in zip(path[:-1], path[1:]):
        segment_steps = max(1, int(np.ceil(np.linalg.norm(end - start) / 5.0)))
        for target in np.linspace(start, end, segment_steps + 1)[1:]:
            env.step(np.clip(target, 0.0, env.world_size))
            if visualizer is not None:
                visualizer.capture(
                    "recontact transit",
                    short_target=short_target,
                    transit_path=path,
                    replan_index=replan_index,
                    mpc_step=mpc_step,
                )

    contact_count_before = len(env.contact_events)
    current_agent = np.asarray(env.agent.position, dtype=np.float32)
    for target in np.linspace(
        current_agent,
        current_agent - outward * contact_acquisition_distance,
        10,
        dtype=np.float32,
    )[1:]:
        env.step(np.clip(target, 0.0, env.world_size))
        if visualizer is not None:
            visualizer.capture(
                "recontact approach",
                short_target=short_target,
                transit_path=path,
                replan_index=replan_index,
                mpc_step=mpc_step,
            )
        if len(env.contact_events) > contact_count_before:
            event = env.contact_events[-1]
            return active_tee_face(
                event.point,
                np.array([env.block.position.x, env.block.position.y, env.block.angle]),
                approach_direction_world=-outward,
                corner_tolerance=1e-4,
            )
    return None


def retract_from_block(env: PushTFeedbackEnv, distance: float = 45.0) -> None:
    """Create transfer clearance before planning to a new contact face."""

    current = np.asarray(env.agent.position, dtype=np.float32)
    block = np.asarray([env.block.position.x, env.block.position.y], dtype=np.float32)
    direction = current - block
    norm = float(np.linalg.norm(direction))
    if norm < 1e-6:
        direction = np.array([1.0, 0.0], dtype=np.float32)
        norm = 1.0
    target = current + direction / norm * distance
    for waypoint in np.linspace(current, target, 10, dtype=np.float32)[1:]:
        env.step(np.clip(waypoint, 0.0, env.world_size))


def execute_feedback_contact_push(
    env: PushTFeedbackEnv,
    controller: FamilyOfModesMPC,
    target_body_pose: np.ndarray,
    feedback_state: FeedbackState,
    outward: np.ndarray,
    contact_point: np.ndarray,
    contact_point_local: np.ndarray | None,
    max_steps: int,
    visualizer: FeedbackVisualizer | None = None,
    replan_index: int = 0,
) -> dict[str, float | int | bool | str]:
    """Run MPC steps from an already established contact state."""

    target_model = _model_cog_pose_from_body_pose(
        target_body_pose,
        controller.config.pixel_scale,
    )
    short_coverage = coverage_for_pose(env, target_body_pose)
    if visualizer is not None:
        visualizer.capture(
            f"contact acquired face={feedback_state.contact.face.index}",
            short_target=target_body_pose,
            planned_contact=contact_point,
            planned_contact_local=contact_point_local,
            active_contact=feedback_state.contact,
            replan_index=replan_index,
        )
    for step in range(max_steps):
        current = np.array(
            [*feedback_state.cog_pose, feedback_state.p_y],
            dtype=np.float64,
        )
        try:
            result = controller.solve(
                current,
                target_model,
                feedback_state.contact.face,
                feedback_state.p_x,
            )
        except RuntimeError as error:
            return {
                "ok": False,
                "steps": step,
                "short_coverage": short_coverage,
                "status": f"mpc_failed:{error}",
            }
        predicted_contact, target_agent = predicted_contact_and_pusher_target(
            env,
            current,
            feedback_state.contact.face,
            feedback_state.p_x,
            result.command_local,
            result.mode,
            controller,
        )
        contact_count_before = len(env.contact_events)
        env.step(target_agent.astype(np.float32))
        short_coverage = coverage_for_pose(env, target_body_pose)
        current_body_pose = np.array(
            [env.block.position.x, env.block.position.y, env.block.angle],
            dtype=np.float32,
        )
        short_translation_error = float(
            np.linalg.norm(target_body_pose[:2] - current_body_pose[:2])
        )
        short_rotation_error = abs(
            wrap_angle(float(target_body_pose[2] - current_body_pose[2]))
        )
        visual_contact = feedback_state.contact
        if len(env.contact_events) > contact_count_before:
            visual_contact = active_tee_face(
                env.contact_events[-1].point,
                np.array(
                    [env.block.position.x, env.block.position.y, env.block.angle]
                ),
                approach_direction_world=-outward,
                corner_tolerance=1e-4,
            )
        if visualizer is not None:
            visualizer.capture(
                f"push mpc={step + 1}",
                short_target=target_body_pose,
                planned_contact=contact_point,
                planned_contact_local=contact_point_local,
                predicted_contact=predicted_contact,
                active_contact=visual_contact,
                predicted_agent_target=target_agent,
                replan_index=replan_index,
                mpc_step=step + 1,
            )
        if (
            short_coverage >= env.success_threshold
            or (
                short_translation_error
                <= controller.config.short_pose_translation_tolerance_pixels
                and short_rotation_error
                <= controller.config.short_pose_rotation_tolerance
            )
        ):
            return {
                "ok": True,
                "steps": step + 1,
                "short_coverage": short_coverage,
                "status": "short_target_reached",
            }
        if len(env.contact_events) > contact_count_before:
            contact = active_tee_face(
                env.contact_events[-1].point,
                np.array(
                    [env.block.position.x, env.block.position.y, env.block.angle]
                ),
                approach_direction_world=-outward,
                corner_tolerance=1e-4,
            )
            feedback_state = _contact_state(
                env,
                contact,
                controller.model.config,
            )
            outward = rotation_2d(float(env.block.angle)) @ (
                feedback_state.contact.face.outward_normal
            )
        else:
            distance_to_block = min(
                float(shape.point_query(tuple(env.agent.position)).distance)
                for shape in env.block.shapes
            )
            if distance_to_block > float(next(iter(env.agent.shapes)).radius) + 3.0:
                recovered_contact = acquire_contact_on_face(
                    env,
                    feedback_state.contact.face,
                    visualizer=visualizer,
                    short_target=target_body_pose,
                    replan_index=replan_index,
                    mpc_step=step + 1,
                )
                if recovered_contact is None:
                    return {
                        "ok": False,
                        "steps": step + 1,
                        "short_coverage": short_coverage,
                        "status": "contact_recovery_failed",
                    }
                feedback_state = _contact_state(
                    env,
                    recovered_contact,
                    controller.model.config,
                )
    return {
        "ok": True,
        "steps": max_steps,
        "short_coverage": short_coverage,
        "status": "short_max_steps",
    }


def run_short_feedback_push(
    env: PushTFeedbackEnv,
    controller: FamilyOfModesMPC,
    target_body_pose: np.ndarray,
    max_steps: int,
    visualizer: FeedbackVisualizer | None = None,
    replan_index: int = 0,
    contact_override: ContactApproach | None = None,
) -> dict[str, float | int | bool | str]:
    """Execute one short target Flow with Feedback MPC.

    When ``contact_override`` is provided, its contact point is used instead
    of the geometric contact search.  The transit path is still planned here,
    after ``retract_from_block``, because retraction changes the pusher start
    pose.
    """

    radius = float(next(iter(env.agent.shapes)).radius)

    retract_from_block(env)
    transit_safety_margin = 8.0
    transit_planner = PusherTransitPlanner(
        env,
        grid_resolution=8.0,
        safety_margin=transit_safety_margin,
    )
    if contact_override is not None:
        selection = contact_override
        try:
            selection.transit_path = transit_planner.plan(
                np.asarray(env.agent.position),
                selection.approach,
            )
        except RuntimeError:
            return {
                "ok": False,
                "steps": 0,
                "short_coverage": coverage_for_pose(env, target_body_pose),
                "status": "contact_transit_failed",
            }
    else:
        selection = select_contact_approach_for_flow(
            env,
            controller,
            target_body_pose,
            transit_planner,
            transit_safety_margin,
        )
    if selection is None or selection.transit_path is None:
        return {
            "ok": False,
            "steps": 0,
            "short_coverage": coverage_for_pose(env, target_body_pose),
            "status": "contact_selection_failed",
        }
    face = selection.face
    contact_point = selection.contact_point
    contact_point_local = selection.contact_point_local
    outward = selection.outward
    approach = selection.approach
    contact_acquisition_distance = radius + transit_safety_margin + 8.0
    transit_path = selection.transit_path
    if visualizer is not None:
        visualizer.capture(
            f"transit executing face={face.index} fast={selection.fast_score:.2f} full={selection.full_score:.2f}",
            short_target=target_body_pose,
            planned_contact=contact_point,
            planned_contact_local=contact_point_local,
            transit_path=transit_path,
            replan_index=replan_index,
        )
    contact_count_before_transit = len(env.contact_events)
    for start, end in zip(transit_path[:-1], transit_path[1:]):
        segment_steps = max(1, int(np.ceil(np.linalg.norm(end - start) / 5.0)))
        for target in np.linspace(start, end, segment_steps + 1)[1:]:
            env.step(np.clip(target, 0.0, env.world_size))
            if visualizer is not None:
                visualizer.capture(
                    f"transit face={face.index}",
                    short_target=target_body_pose,
                    planned_contact=contact_point,
                    planned_contact_local=contact_point_local,
                    transit_path=transit_path,
                    replan_index=replan_index,
                )

    if len(env.contact_events) == contact_count_before_transit:
        current_agent = np.asarray(env.agent.position, dtype=np.float32)
        for target in np.linspace(
            current_agent,
            current_agent - outward * contact_acquisition_distance,
            10,
            dtype=np.float32,
        )[1:]:
            env.step(np.clip(target, 0.0, env.world_size))
            if visualizer is not None:
                visualizer.capture(
                    f"contact approach face={face.index}",
                    short_target=target_body_pose,
                    planned_contact=contact_point,
                    planned_contact_local=contact_point_local,
                    transit_path=transit_path,
                    replan_index=replan_index,
                )
            if len(env.contact_events) > contact_count_before_transit:
                break
    if len(env.contact_events) == contact_count_before_transit:
        return {"ok": False, "steps": 0, "short_coverage": coverage_for_pose(env, target_body_pose), "status": "contact_acquisition_failed"}

    contact = active_tee_face(
        env.contact_events[-1].point,
        np.array([env.block.position.x, env.block.position.y, env.block.angle]),
        approach_direction_world=-outward,
        corner_tolerance=1e-4,
    )
    feedback_state = _contact_state(env, contact, controller.model.config)
    return execute_feedback_contact_push(
        env,
        controller,
        target_body_pose,
        feedback_state,
        outward,
        contact_point,
        contact_point_local,
        max_steps,
        visualizer=visualizer,
        replan_index=replan_index,
    )


def run_feedback_episode(
    env: PushTFeedbackEnv,
    controller: FamilyOfModesMPC,
    max_steps: int = 200,
    seed: int | None = None,
    max_replans: int = 30,
    flow_planner: ShortFlowPlanner | BITStar2DPlanner | None = None,
    visualizer: FeedbackVisualizer | None = None,
    steps_per_flow: int = 40,
) -> dict[str, float | int | bool | list[float] | str]:
    """Run receding-horizon short Flow targets with Feedback MPC."""

    env.reset(seed=seed)
    if visualizer is not None:
        visualizer.capture("reset")
    if flow_planner is None:
        flow_planner = ShortFlowPlanner(
            max_translation=controller.config.flow_step_pixels,
            max_rotation=np.deg2rad(controller.config.flow_angle_degrees),
        )
    short_coverages: list[float] = []
    total_steps = 0
    status = "max_steps"
    completed_short_flows = 0
    for replan_index in range(max_replans):
        if total_steps >= max_steps or env._get_coverage() >= env.success_threshold:
            break
        current_body_pose = np.array([env.block.position.x, env.block.position.y, env.block.angle], dtype=np.float32)
        if flow_planner.reached(current_body_pose, env.goal_pose):
            status = "goal_reached"
            break
        short_target = flow_planner.next_pose(current_body_pose, env.goal_pose)
        remaining_steps = max_steps - total_steps
        result = run_short_feedback_push(
            env,
            controller,
            short_target,
            min(steps_per_flow, remaining_steps),
            visualizer=visualizer,
            replan_index=replan_index + 1,
        )
        total_steps += int(result["steps"])
        short_coverages.append(float(result["short_coverage"]))
        status = str(result["status"])
        if status == "short_target_reached":
            completed_short_flows += 1
            continue
        if not bool(result["ok"]):
            break
    global_coverage = float(env._get_coverage())
    return {
        "success": global_coverage >= env.success_threshold,
        "steps": total_steps,
        "coverage": global_coverage,
        "short_coverages": short_coverages,
        "short_coverage_last": short_coverages[-1] if short_coverages else 0.0,
        "short_coverage_mean": float(np.mean(short_coverages)) if short_coverages else 0.0,
        "replans": len(short_coverages),
        "completed_short_flows": completed_short_flows,
        "solver_status": status,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--max-replans", type=int, default=30)
    parser.add_argument(
        "--steps-per-flow",
        type=int,
        default=40,
        help="MPC action budget for each short Flow target",
    )
    parser.add_argument("--flow-step", type=float, default=30.0)
    parser.add_argument("--flow-angle-deg", type=float, default=10.0)
    parser.add_argument("--flow-planner", choices=("linear", "bitstar"), default="linear")
    parser.add_argument("--planner-root", type=Path)
    parser.add_argument("--render", action="store_true")
    parser.add_argument(
        "--video",
        type=Path,
        help="export the rollout visualization to an MP4 file",
    )
    parser.add_argument(
        "--video-fps",
        type=int,
        default=10,
        help="frames per second for the rollout visualization",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = FeedbackMPCConfig()
    config.flow_step_pixels = args.flow_step
    config.flow_angle_degrees = args.flow_angle_deg
    controller = FamilyOfModesMPC(config)
    env = PushTFeedbackEnv(
        obs_type="state",
        render_mode=None,
    )
    visualizer = FeedbackVisualizer(
        env,
        show=args.render,
        video_path=args.video,
        fps=args.video_fps,
    )
    if args.flow_planner == "bitstar":
        if args.planner_root is None:
            raise SystemExit("--flow-planner bitstar requires --planner-root")
        local_points, _ = tee_boundary_local()
        try:
            flow_planner = BITStar2DPlanner(
                local_points,
                planner_root=args.planner_root,
                max_translation=args.flow_step,
                max_rotation=np.deg2rad(args.flow_angle_deg),
                pixel_scale=config.pixel_scale,
                world_size=env.world_size,
                include_walls=False,
            )
        except (FileNotFoundError, ImportError, ModuleNotFoundError) as error:
            raise SystemExit(f"Unable to load the official BIT* planner: {error}") from error
    else:
        flow_planner = ShortFlowPlanner(
            max_translation=args.flow_step,
            max_rotation=np.deg2rad(args.flow_angle_deg),
        )
    results = []
    try:
        for episode in range(args.episodes):
            result = run_feedback_episode(
                env,
                controller,
                args.max_steps,
                seed=args.seed + episode,
                max_replans=args.max_replans,
                flow_planner=flow_planner,
                visualizer=visualizer,
                steps_per_flow=args.steps_per_flow,
            )
            result["final_pose"] = [
                float(env.block.position.x),
                float(env.block.position.y),
                float(env.block.angle),
            ]
            result["goal_pose"] = [float(value) for value in env.goal_pose]
            result["contact_events"] = len(env.contact_events)
            results.append(result)
    except VisualizationStopped:
        print("Visualization stopped by user")
    finally:
        visualizer.close()
        env.close()
    if args.video is not None:
        print(f"saved video {args.video}")
    for index, result in enumerate(results):
        print(index, result)


if __name__ == "__main__":
    main()
