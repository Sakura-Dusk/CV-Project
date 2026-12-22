"""Feedback Pusher-Slider baseline adapted to gym-pusht.

The controller follows the motion-cone and Family-of-Modes formulation from
Hogan and Rodriguez, while keeping PushT's native Pymunk simulation as the
execution ground truth. It uses an oracle state observation and converts the
paper's contact-frame velocity command into PushT's target-position action.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cvxpy as cp
from gym_pusht.envs.pusht import pymunk_to_shapely
import numpy as np
import pygame
import pymunk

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


class PushTDirectForceEnv(PushTFeedbackEnv):
    """Feedback workspace with the kinematic pusher removed from physics.

    The detached ``agent`` body is kept as an observation-compatible placeholder
    because the base Gym environment exposes its position in the state
    observation.  Direct-force execution never advances or collides this body.
    """

    direct_force_mode = True

    def _setup(self) -> None:
        super()._setup()
        self.direct_force_history: list[list[float]] = []
        if self.agent in self.space.bodies:
            self.space.remove(*self.agent.shapes, self.agent)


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
        draw_overlay: Callable[[pygame.Surface], None] | None = None,
        video_frames: int = 1,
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

        if getattr(self.env, "show_contact_trail", True):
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

        if not getattr(self.env, "direct_force_mode", False):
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

        if draw_overlay is not None:
            draw_overlay(self.surface)
        if self.writer is not None:
            import cv2

            frame_rgb = np.transpose(
                pygame.surfarray.array3d(self.surface),
                axes=(1, 0, 2),
            )
            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            for _ in range(video_frames):
                self.writer.write(frame_bgr)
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


def _body_vector_to_world(body_pose: np.ndarray, local_vector: np.ndarray) -> np.ndarray:
    """Transform a body-frame vector without applying body translation."""

    vector = rotation_2d(float(body_pose[2])) @ np.asarray(
        local_vector, dtype=np.float64
    )
    norm = float(np.linalg.norm(vector))
    return vector / max(norm, 1e-8)


@dataclass
class FixedContactTracker:
    """Track one body-fixed contact configuration during a push.

    ``point_local`` and ``outward_normal_local`` are kept in the same local
    frame as the selected candidate.  The pusher target is rebuilt from the
    current body pose at every physics substep.  This gives the target the
    tangential motion induced by object rotation while its relative motion
    toward the object remains along the selected normal.
    """

    point_local: np.ndarray
    outward_normal_local: np.ndarray
    pusher_radius: float
    tolerance_pixels: float = 3.0
    progress_pixels: float = 0.0
    max_error_pixels: float = 0.0
    last_contact_local: np.ndarray | None = None
    corner_contact_tolerance_pixels: float = 3.0
    normal_line_tolerance_pixels: float = 1.5
    radial_tolerance_pixels: float = 3.0
    minimum_compression_pixels: float = 0.15
    maximum_compression_fraction: float = 0.25
    corner_compression_pixels: float = 0.5
    contact_normal_alignment_tolerance: float = 0.25
    last_compression_pixels: float = 0.15
    last_line_error_pixels: float = 0.0
    last_radial_error_pixels: float = 0.0
    last_collision_count: int = 0

    # Collision callbacks at a sharp corner can report the midpoint between
    # the circle and polygon contact on either incident edge.  Keep the
    # requested corner-direction anchor as the authoritative contact and use
    # this tolerance only to reject a genuine switch to a distant edge.

    def __post_init__(self) -> None:
        self.point_local = np.asarray(self.point_local, dtype=np.float64).copy()
        normal = np.asarray(self.outward_normal_local, dtype=np.float64)
        normal_norm = float(np.linalg.norm(normal))
        if self.point_local.shape != (2,) or normal.shape != (2,):
            raise ValueError("fixed contact point and normal must have shape (2,)")
        if normal_norm <= 1e-8:
            raise ValueError("fixed contact normal must be non-zero")
        self.outward_normal_local = normal / normal_norm
        self.pusher_radius = float(self.pusher_radius)
        self.tolerance_pixels = max(0.0, float(self.tolerance_pixels))
        self.corner_contact_tolerance_pixels = max(
            self.tolerance_pixels,
            float(self.corner_contact_tolerance_pixels),
        )
        self.normal_line_tolerance_pixels = max(
            0.0, float(self.normal_line_tolerance_pixels)
        )
        self.radial_tolerance_pixels = max(
            self.tolerance_pixels,
            float(self.radial_tolerance_pixels),
        )
        self.minimum_compression_pixels = max(
            0.0, float(self.minimum_compression_pixels)
        )
        self.maximum_compression_fraction = float(
            np.clip(self.maximum_compression_fraction, 0.0, 0.9)
        )
        self.corner_compression_pixels = max(
            0.0, float(self.corner_compression_pixels)
        )
        self.contact_normal_alignment_tolerance = float(
            np.clip(self.contact_normal_alignment_tolerance, 0.0, 1.0)
        )
        self.last_compression_pixels = self.minimum_compression_pixels
        self.progress_pixels = max(0.0, float(self.progress_pixels))
        self.max_error_pixels = max(0.0, float(self.max_error_pixels))

    def world_geometry(
        self,
        env: PushTContactEnv,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the anchored point, outward normal, and body pose."""

        body_pose = np.array(
            [env.block.position.x, env.block.position.y, env.block.angle],
            dtype=np.float64,
        )
        # Use Pymunk's own transform here.  This is the same transform used
        # by the point-force data generator and remains correct when the
        # body's centre-of-gravity convention changes.
        point_world = np.asarray(
            env.block.local_to_world(tuple(self.point_local)),
            dtype=np.float64,
        )
        outward_world = _body_vector_to_world(
            body_pose,
            self.outward_normal_local,
        )
        return point_world, outward_world, body_pose

    def target_for_step(
        self,
        env: PushTContactEnv,
        inward_step_pixels: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return a one-substep target on the selected contact normal.

        ``progress_pixels`` used to be accumulated across the whole push.
        That progressively drove the kinematic circle deep into the object,
        so the collision solver could move the circle to an incident edge.
        The command is now a bounded local compression for this substep.  The
        anchor is rebuilt from the current object pose, which keeps the circle
        centre on the requested normal line while a small overlap supplies a
        sustained contact impulse.
        """

        drive = max(float(inward_step_pixels), 0.0)
        # Keep the cumulative command for diagnostics and flow-progress
        # reporting.  It is deliberately not used as geometric penetration.
        self.progress_pixels += drive
        maximum = self.pusher_radius * self.maximum_compression_fraction
        outline = tee_outline_local()
        is_corner_anchor = bool(
            np.min(np.linalg.norm(outline - self.point_local[None], axis=1))
            <= 1e-3
        )
        if is_corner_anchor:
            # A finite circle can turn a large corner compression into two
            # incident-edge contacts.  Keep the commanded overlap small at a
            # vertex while retaining the requested centre-to-corner line.
            maximum = min(maximum, self.corner_compression_pixels)
        compression = float(
            np.clip(
                max(self.minimum_compression_pixels, drive),
                0.0,
                max(self.minimum_compression_pixels, maximum),
            )
        )
        self.last_compression_pixels = compression
        point_world, outward_world, _ = self.world_geometry(env)
        target = point_world + outward_world * (self.pusher_radius - compression)
        return (
            target.astype(np.float32),
            point_world.astype(np.float32),
            outward_world.astype(np.float32),
        )

    def observe(
        self,
        env: PushTContactEnv,
        new_events: list[object] | None = None,
    ) -> tuple[bool, float, str]:
        """Check that the pusher still touches this body-fixed point.

        Collision events are projected back onto the boundary before they are
        compared with the anchor because PushTContactEnv stores the midpoint
        between the object and pusher contact positions.  A geometric check
        is used when a physics step produced no callback.
        """

        point_world, outward_world, body_pose = self.world_geometry(env)
        agent_position = np.asarray(env.agent.position, dtype=np.float64)
        radial = agent_position - point_world
        radial_norm = float(np.linalg.norm(radial))
        line_error = (
            abs(float(radial[0] * outward_world[1] - radial[1] * outward_world[0]))
            / max(radial_norm, 1e-8)
        )
        radial_projection = float(np.dot(radial, outward_world))
        expected_radius = self.pusher_radius - self.last_compression_pixels
        radial_error = abs(radial_norm - expected_radius)
        geometry_error = max(line_error, radial_error)
        self.max_error_pixels = max(self.max_error_pixels, geometry_error)
        self.last_line_error_pixels = float(line_error)
        self.last_radial_error_pixels = float(radial_error)

        # A valid contact must remain on the prescribed normal ray.  This is
        # the condition that prevents a corner candidate from silently
        # becoming contact with one of its incident edges.
        line_valid = (
            radial_norm > 1e-8
            and radial_projection >= -self.normal_line_tolerance_pixels
            and line_error <= self.normal_line_tolerance_pixels
            and radial_error <= self.radial_tolerance_pixels
        )
        errors: list[float] = []
        for event in new_events or []:
            # PushTContactEnv records the midpoint between the body-side and
            # pusher-side contact positions. Recover the body-side position
            # from the current circle center before projecting to the local
            # boundary. This is important for corner-expanded candidates,
            # where classifying the midpoint against the nearest incident edge
            # can create a several-pixel artificial drift.
            midpoint = np.asarray(event.point, dtype=np.float64)
            radial = midpoint - agent_position
            radial_norm = float(np.linalg.norm(radial))
            if radial_norm > 1e-8:
                radial /= radial_norm
                pusher_contact_world = (
                    agent_position + self.pusher_radius * radial
                )
                body_contact_world = (
                    2.0 * midpoint - pusher_contact_world
                )
            else:
                body_contact_world = point_world
            # Invert the same Pymunk transform used to produce the anchored
            # point.  Manually subtracting ``body.position`` is subtly wrong
            # for PushT because the rigid body has a nonzero local
            # centre-of-gravity offset.
            contact_local = np.asarray(
                env.block.world_to_local(tuple(body_contact_world)),
                dtype=np.float64,
            )
            event_normal = np.asarray(event.normal, dtype=np.float64)
            event_normal_norm = float(np.linalg.norm(event_normal))
            if event_normal_norm > 1e-8:
                event_normal /= event_normal_norm
                # Pymunk's callback normal depends on shape ordering. Orient
                # it from the object toward the pusher using the midpoint.
                midpoint_to_pusher = agent_position - midpoint
                if float(np.dot(event_normal, midpoint_to_pusher)) < 0.0:
                    event_normal = -event_normal
                normal_error = abs(
                    float(
                        event_normal[0] * outward_world[1]
                        - event_normal[1] * outward_world[0]
                    )
                )
                if normal_error > self.contact_normal_alignment_tolerance:
                    return (
                        False,
                        max(normal_error * self.pusher_radius, geometry_error),
                        "collision_event",
                    )
            errors.append(
                float(np.linalg.norm(contact_local - self.point_local))
            )
            self.last_contact_local = contact_local.astype(np.float64)
        self.last_collision_count = len(errors)
        if errors:
            # Every reported contact must belong to the anchored material
            # point.  Taking the minimum would silently accept an additional
            # contact on another boundary location.
            error = max(errors)
            self.max_error_pixels = max(self.max_error_pixels, float(error))
            # A direction-expanded corner is represented by one material
            # vertex with several approach normals.  The finite-radius pusher
            # is accepted only when the reconstructed body-side contacts stay
            # close to that vertex.  Contact on an incident edge is reported
            # as a switch and can trigger replan.
            outline = tee_outline_local()
            is_corner_anchor = bool(
                np.min(np.linalg.norm(outline - self.point_local[None], axis=1))
                <= 1e-3
            )
            allowed_error = self.corner_contact_tolerance_pixels if is_corner_anchor else self.tolerance_pixels
            if error > allowed_error:
                return False, max(error, geometry_error), "collision_event"

        if errors:
            error = max(errors)
            valid = line_valid and error <= self.tolerance_pixels
            return valid, max(error, geometry_error), "collision_event"

        shape_distance = min(
            float(shape.point_query(tuple(agent_position)).distance)
            for shape in env.block.shapes
        )
        error = geometry_error
        self.max_error_pixels = max(self.max_error_pixels, float(error))
        valid = (
            line_valid
            and shape_distance <= self.pusher_radius + self.radial_tolerance_pixels
        )
        return valid, error, "geometric_check"


@dataclass
class DirectForceConfig:
    """Parameters for force application at one body-fixed material point."""

    mode: str = "follow"
    point_speed_pixels_per_second: float = 45.0
    minimum_speed_pixels_per_second: float = 2.0
    maximum_force: float = 10000.0
    stall_patience: int = 20
    progress_epsilon: float = 1e-3
    lookahead_steps: int = 2
    point_tracking_gain: float = 5.0

    def __post_init__(self) -> None:
        if self.mode not in {"fixed", "follow"}:
            raise ValueError("direct-force mode must be 'fixed' or 'follow'")
        self.point_speed_pixels_per_second = max(
            0.0,
            float(self.point_speed_pixels_per_second),
        )
        self.minimum_speed_pixels_per_second = float(
            np.clip(
                self.minimum_speed_pixels_per_second,
                0.0,
                self.point_speed_pixels_per_second,
            )
        )
        self.maximum_force = max(0.0, float(self.maximum_force))
        self.stall_patience = max(1, int(self.stall_patience))
        self.progress_epsilon = max(0.0, float(self.progress_epsilon))
        self.lookahead_steps = max(0, int(self.lookahead_steps))
        self.point_tracking_gain = max(0.0, float(self.point_tracking_gain))


@dataclass
class DirectForceContact:
    """A body-fixed contact point used as the force application point."""

    point_local: np.ndarray
    outward_normal_local: np.ndarray
    initial_angle: float
    mode: str = "follow"

    def __post_init__(self) -> None:
        self.point_local = np.asarray(self.point_local, dtype=np.float64).copy()
        normal = np.asarray(self.outward_normal_local, dtype=np.float64)
        if self.point_local.shape != (2,) or normal.shape != (2,):
            raise ValueError("direct-force contact geometry must have shape (2,)")
        if not np.all(np.isfinite(self.point_local)) or not np.all(np.isfinite(normal)):
            raise ValueError("direct-force contact geometry must be finite")
        normal_norm = float(np.linalg.norm(normal))
        if normal_norm <= 1e-8:
            raise ValueError("direct-force contact normal must be non-zero")
        self.outward_normal_local = normal / normal_norm
        self.initial_angle = float(self.initial_angle)
        if self.mode not in {"fixed", "follow"}:
            raise ValueError("direct-force mode must be 'fixed' or 'follow'")

    def world_geometry(
        self,
        env: PushTContactEnv,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        body_pose = np.array(
            [env.block.position.x, env.block.position.y, env.block.angle],
            dtype=np.float64,
        )
        point_world = np.asarray(
            env.block.local_to_world(tuple(self.point_local)),
            dtype=np.float64,
        )
        outward_world = _force_rotation(body_pose[2]) @ self.outward_normal_local
        outward_world /= max(float(np.linalg.norm(outward_world)), 1e-8)
        return point_world, outward_world, body_pose


def _perpendicular(vector: np.ndarray) -> np.ndarray:
    return np.array([-vector[1], vector[0]], dtype=np.float64)


def _force_rotation(angle: float) -> np.ndarray:
    """Keep Pymunk precision through the rollout and force calculation."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def _normal_travel(
    translation: np.ndarray,
    rotation: float,
    linear_response: np.ndarray,
    angular_response: float,
    translation_tolerance: float,
    rotation_tolerance: float,
) -> float:
    """Select a nonnegative distance along the single available push direction.

    Responses are body-origin displacement and turn per pixel of normal
    point travel. Recompute after each integration as the body rotates.
    """
    t = max(translation_tolerance, 1e-8)
    a = max(rotation_tolerance, 1e-8)
    linear_gain = float(linear_response @ linear_response)
    projection = float(linear_response @ translation)
    # Where possible finish the translation within the allowed angle range.
    if linear_gain > 1e-12:
        travel = max(0.0, projection / linear_gain)
        if abs(angular_response) > 1e-12:
            center = rotation / angular_response
            # Stay just inside the limit after roundoff in angle wrapping.
            radius = max(a - 1e-9, 0.0) / abs(angular_response)
            travel = max(0.0, min(max(travel, center - radius), center + radius))
        if (np.linalg.norm(translation - linear_response * travel) <= t
                and abs(rotation - angular_response * travel) <= a + 1e-12):
            return travel
    # When the two tolerance intervals don't overlap, minimize the larger
    # normalized error. Both squared errors are convex in travel. Bisect
    # the slope of the active one between zero and the farther minimum.
    low = 0.0
    high = max(
        0.0,
        projection / max(linear_gain, 1e-12),
        rotation / angular_response if abs(angular_response) > 1e-8 else 0.0,
    )
    for _ in range(30):
        travel = (low + high) / 2
        distance = np.linalg.norm(translation - linear_response * travel)
        angle_error = rotation - angular_response * travel
        if distance / t >= abs(angle_error) / a:
            slope = linear_gain * travel - projection
        else:
            slope = -angle_error * angular_response
        if slope < 0:
            low = travel
        else:
            high = travel
    return low


def _direct_force_state_step(
    env: PushTContactEnv,
    contact: DirectForceContact,
    position: np.ndarray,
    angle: float,
    velocity: np.ndarray,
    angular_velocity: float,
    desired_point_speed_pixels_per_second: float,
    maximum_force: float,
    target_pose: np.ndarray | None = None,
    point_tracking_gain: float = 5.0,
    *,
    translation_tolerance: float = 2.0,
    rotation_tolerance: float = np.deg2rad(2.0),
    minimum_speed: float = 0.0,
    lookahead_steps: int = 2,
) -> dict[str, object]:
    """Predict one native Pymunk step with a unilateral normal point force."""
    dt = float(env.dt)
    block = env.block
    mass = float(block.mass)
    moment = float(block.moment)
    damping = float(env.space.damping) ** dt
    cog = np.asarray(block.center_of_gravity, dtype=np.float64)

    # Like pusht_generator, evaluate geometry after position integration.
    next_angle = angle + angular_velocity * dt
    frame = _force_rotation(next_angle)
    offset = frame @ cog
    next_position = position + _force_rotation(angle) @ cog + velocity * dt - offset
    point = next_position + frame @ contact.point_local
    lever = frame @ (contact.point_local - cog)
    inward = -(frame @ contact.outward_normal_local)
    arm = float(_perpendicular(lever) @ inward)
    inverse_mass = 1.0 / mass + arm**2 / moment
    point_velocity = velocity + angular_velocity * _perpendicular(lever)
    speed = max(float(desired_point_speed_pixels_per_second), 0.0)
    if contact.mode == "fixed":
        # Keep only the compressive projection of the initial world command.
        speed *= max(0.0, float(np.cos(next_angle - contact.initial_angle)))

    if target_pose is not None:
        turn = arm / (moment * inverse_mass)
        move = inward / (mass * inverse_mass) - _perpendicular(offset) * turn
        remaining = _normal_travel(
            target_pose[:2] - next_position,
            wrap_angle(float(target_pose[2] - next_angle)),
            move, turn, translation_tolerance, rotation_tolerance,
        )
        if remaining <= lookahead_steps * speed * dt:
            speed = min(speed, max(minimum_speed, point_tracking_gain * remaining))
        speed = min(speed, remaining / dt)
        if remaining < 1e-7:
            speed = 0.0

    magnitude = min(speed / (dt * inverse_mass), max(0.0, float(maximum_force)))
    force = inward * magnitude
    return {
        "position": next_position,
        "angle": next_angle,
        "velocity": damping * velocity + (np.asarray(env.space.gravity) + force / mass) * dt,
        "angular_velocity": damping * angular_velocity + arm * magnitude * dt / moment,
        "point": point,
        "normal": -inward,
        "force": force,
        "force_magnitude": magnitude,
        "current_point_speed": float(np.linalg.norm(point_velocity)),
        "current_normal_speed": float(point_velocity @ inward),
        "desired_point_speed": speed,
    }


def _apply_direct_force_step(
    env: PushTContactEnv, contact: DirectForceContact, step: dict[str, object]
) -> None:
    """Use the generator's timing and delegate integration to Pymunk."""
    block = env.block
    magnitude = float(step["force_magnitude"])
    if not np.isfinite(magnitude) or magnitude < 0.0:
        raise ValueError("direct-force magnitude must be finite and nonnegative")
    applied = False

    def apply(body, gravity, damping, dt):
        nonlocal applied
        # Only a scalar crosses the actuator boundary. Reconstruct the
        # material point and inward normal from the live pose, even on turns.
        point = body.local_to_world(tuple(contact.point_local))
        inward = -pymunk.Vec2d(*contact.outward_normal_local).rotated(body.angle)
        force = inward * magnitude
        if magnitude > 0.0:
            body.apply_force_at_world_point(force, point)
        pymunk.Body.update_velocity(body, gravity, damping, dt)
        step["point"] = np.asarray(point)
        step["force"] = np.asarray(force)
        step["normal"] = np.asarray(-inward)
        applied = True

    block.velocity_func = apply
    try:
        env.space.step(float(env.dt))
    finally:
        block.velocity_func = pymunk.Body.update_velocity
    if not applied:
        raise RuntimeError("Pymunk did not integrate the direct-force substep")
    env.state_history.append(env.get_obs().copy())
    env._active_step += 1
    if hasattr(env, "direct_force_history"):
        if getattr(env, "direct_force_history_columns", 7) == 9:
            env.direct_force_history.append([
                float(env._active_step), *step["point"], *step["normal"],
                *step["force"], step["desired_point_speed"],
                step["current_point_speed"],
            ])
        else:
            env.direct_force_history.append([
                float(env._active_step), *step["point"], *step["force"],
                step["desired_point_speed"], step["current_point_speed"],
            ])


def _direct_force_state(env: PushTContactEnv) -> tuple[np.ndarray, float, np.ndarray, float]:
    block = env.block
    return (
        np.asarray(block.position, dtype=np.float64),
        float(block.angle),
        np.asarray(block.velocity, dtype=np.float64),
        float(block.angular_velocity),
    )


def _direct_force_flow(
    env: PushTContactEnv,
    contact: DirectForceContact,
    target_pose: np.ndarray,
    *,
    config: DirectForceConfig,
    max_steps: int,
    translation_tolerance: float,
    rotation_tolerance: float,
    initial_state: tuple[np.ndarray, float, np.ndarray, float] | None = None,
    min_steps: int = 0,
    execute: bool = False,
    on_step: object | None = None,
) -> dict[str, object]:
    """Run identical control and stopping rules in shadow and measured mode."""
    target = np.asarray(target_pose, dtype=np.float64)
    state = _direct_force_state(env) if initial_state is None else initial_state
    start = np.asarray(state[0], dtype=np.float64).copy()
    dt = float(env.dt)
    max_steps = max(0, int(max_steps))
    t = max(0.0, float(translation_tolerance))
    a = max(0.0, float(rotation_tolerance))

    def errors(position: np.ndarray, angle: float) -> tuple[float, float]:
        return (
            float(np.linalg.norm(position - target[:2])),
            abs(wrap_angle(float(angle - target[2]))),
        )

    best_error = float("inf")
    stall_steps = 0
    last = {}
    for steps in range(max_steps + 1):
        position, angle, velocity, angular_velocity = state
        te, ae = errors(position, angle)
        reached = te <= t and ae <= a and steps >= min_steps
        # A zero-force update naturally consumes the last pending motion
        # in PushT (space.damping == 0). Never reset body velocities here.
        at_rest = not np.any(velocity) and angular_velocity == 0.0
        if reached and (at_rest or steps == max_steps):
            outcome = "target_reached"
            break

        # Only errors outside their tolerance count toward a stall. Count
        # cumulative improvement since the last significant gain, so tiny
        # individual steps can still make progress.
        error = float(np.hypot(
            max(te - t, 0.0) / max(t, 1e-8),
            max(ae - a, 0.0) / max(a, 1e-8),
        ))
        improved = error < best_error - config.progress_epsilon
        if reached or improved:
            best_error = error
            stall_steps = 0
        elif steps > 1:
            stall_steps += 1
        stalled = stall_steps >= config.stall_patience
        if stalled and at_rest:
            outcome = "stalled"
            break
        if steps == max_steps:
            outcome = "timeout"
            break

        # A force on the last integration cannot affect its position.
        release = stalled or steps + 1 == max_steps
        last = _direct_force_state_step(
            env, contact, *state,
            0.0 if release else config.point_speed_pixels_per_second,
            config.maximum_force,
            target_pose=target,
            point_tracking_gain=config.point_tracking_gain,
            translation_tolerance=t,
            rotation_tolerance=a,
            minimum_speed=config.minimum_speed_pixels_per_second,
            lookahead_steps=config.lookahead_steps,
        )
        if execute:
            _apply_direct_force_step(env, contact, last)
            state = _direct_force_state(env)
            if on_step is not None:
                on_step("force", np.asarray(last["point"], dtype=np.float32))
        else:
            state = (last["position"], last["angle"], last["velocity"], last["angular_velocity"])

    return {
        "status": ("direct_force_" if execute else "predicted_") + outcome,
        "force_path": "normal",
        "steps": steps,
        "time_seconds": steps * dt,
        "target_distance_pixels": float(np.linalg.norm(start - target[:2])),
        "distance_pixels": float(np.linalg.norm(position - start)),
        "pose": np.array([*position, angle], dtype=np.float32),
        "target_reached": outcome == "target_reached",
        "translation_tolerance": t,
        "rotation_tolerance": a,
        "translation_error": te,
        "rotation_error": ae,
        "stall_steps": stall_steps,
        "force_magnitude": last.get("force_magnitude", 0.0),
        "current_point_speed": last.get("current_point_speed", 0.0),
        "desired_point_speed": last.get("desired_point_speed", 0.0),
        "desired_normal_speed": last.get("desired_point_speed", 0.0),
    }


def predict_direct_force_rollout(
    env: PushTContactEnv,
    contact: DirectForceContact,
    target_pose: np.ndarray,
    *,
    config: DirectForceConfig,
    max_steps: int,
    translation_tolerance: float,
    rotation_tolerance: float,
    initial_state: tuple[np.ndarray, float, np.ndarray, float] | None = None,
    min_steps: int = 0,
) -> dict[str, object]:
    """Estimate duration and body-origin displacement without moving the body."""
    return _direct_force_flow(
        env, contact, target_pose, config=config, max_steps=max_steps,
        translation_tolerance=translation_tolerance,
        rotation_tolerance=rotation_tolerance,
        initial_state=initial_state, min_steps=min_steps,
    )


def predict_direct_force_sequence(
    env: PushTContactEnv,
    contact: DirectForceContact,
    target_poses: np.ndarray,
    *,
    config: DirectForceConfig,
    max_steps: int,
    translation_tolerance: float,
    rotation_tolerance: float,
) -> dict[str, object]:
    """Shadow-roll out a complete adaptive Flow window.

    Each successful segment starts the next one from the predicted pose with
    zero velocity after the final unforced integration in PushT.
    This diagnostic has no effect on contact selection.
    """

    target_poses = np.asarray(target_poses, dtype=np.float64)
    if target_poses.ndim != 2 or target_poses.shape[1] != 3:
        raise ValueError("target_poses must have shape (N, 3)")
    if len(target_poses) == 0:
        return {
            "status": "predicted_sequence_target_reached",
            "target_reached": True,
            "reached_count": 0,
            "target_count": 0,
            "segments": [],
            "pose": np.asarray(env.current_pose(), dtype=np.float32),
            "steps": 0,
        }

    state = (
        np.asarray(env.block.position, dtype=np.float64).copy(),
        float(env.block.angle),
        np.asarray(env.block.velocity, dtype=np.float64).copy(),
        float(env.block.angular_velocity),
    )
    segment_results: list[dict[str, object]] = []
    for target_pose in target_poses:
        result = predict_direct_force_rollout(
            env,
            contact,
            target_pose,
            config=config,
            max_steps=max_steps,
            translation_tolerance=translation_tolerance,
            rotation_tolerance=rotation_tolerance,
            initial_state=state,
        )
        segment_results.append(result)
        if not bool(result["target_reached"]):
            break
        pose = np.asarray(result["pose"], dtype=np.float64)
        # PushT consumes the pending velocity during the release step.
        state = (
            pose[:2].copy(),
            float(pose[2]),
            np.zeros(2, dtype=np.float64),
            0.0,
        )

    reached_count = sum(
        1 for result in segment_results if bool(result["target_reached"])
    )
    final_result = segment_results[-1] if segment_results else None
    return {
        "status": (
            "predicted_sequence_target_reached"
            if reached_count == len(target_poses)
            else "predicted_sequence_incomplete"
        ),
        "target_reached": reached_count == len(target_poses),
        "reached_count": reached_count,
        "target_count": int(len(target_poses)),
        "segments": segment_results,
        "pose": (
            np.asarray(final_result["pose"], dtype=np.float32)
            if final_result is not None
            else np.array(
                [state[0][0], state[0][1], state[1]], dtype=np.float32
            )
        ),
        "steps": int(
            sum(int(result["steps"]) for result in segment_results)
        ),
    }


def advance_direct_force_substep(
    env: PushTContactEnv,
    contact: DirectForceContact,
    desired_point_speed_pixels_per_second: float,
    *,
    maximum_force: float = 10000.0,
    target_pose: np.ndarray | None = None,
    point_tracking_gain: float = 5.0,
) -> dict[str, object]:
    """Apply one inward normal push at the selected material point."""
    step = _direct_force_state_step(
        env, contact, *_direct_force_state(env),
        desired_point_speed_pixels_per_second, maximum_force,
        target_pose=target_pose, point_tracking_gain=point_tracking_gain,
    )
    _apply_direct_force_step(env, contact, step)
    return {
        **step,
        "desired_normal_speed": step["desired_point_speed"],
        "target_pose": target_pose,
        "pose": env.current_pose(),
    }


def run_direct_force_flow_target(
    env: PushTContactEnv,
    contact: DirectForceContact,
    target_pose: np.ndarray,
    *,
    config: DirectForceConfig | None = None,
    max_steps: int,
    min_steps: int = 1,
    translation_tolerance: float = 2.0,
    rotation_tolerance: float = np.deg2rad(2.0),
    on_step: object | None = None,
) -> dict[str, object]:
    """Predict and execute one Flow. Only measured pose can authorize continuation."""
    if config is None:
        config = DirectForceConfig(mode=contact.mode)
    contact.mode = config.mode
    options = dict(
        config=config,
        max_steps=max(1, int(max_steps)),
        min_steps=max(0, int(min_steps)),
        translation_tolerance=translation_tolerance,
        rotation_tolerance=rotation_tolerance,
    )
    prediction = predict_direct_force_rollout(env, contact, target_pose, **options)
    result = _direct_force_flow(
        env, contact, target_pose, execute=True, on_step=on_step, **options
    )
    physics_per_control = _physics_substeps(env)
    return {
        **result,
        "physics_substeps": result["steps"],
        "control_steps": int(np.ceil(result["steps"] / physics_per_control)),
        "planned_substeps": physics_per_control,
        "prediction_status": prediction["status"],
        "predicted_steps": prediction["steps"],
        "predicted_time_seconds": prediction["time_seconds"],
        "predicted_distance_pixels": prediction["distance_pixels"],
    }


def _physics_substeps(env: PushTContactEnv) -> int:
    """Number of physics integrations represented by one control period."""

    return max(1, int(round(1.0 / (float(env.dt) * float(env.control_hz)))))


def advance_fixed_contact(
    env: PushTContactEnv,
    tracker: FixedContactTracker,
    inward_step_pixels: float,
    substeps: int | None = None,
) -> dict[str, object]:
    """Advance one control period while updating the anchored target.

    The requested normal displacement is divided across the physics
    substeps.  Both the target and the contact validation are evaluated after
    each substep, which prevents a stale target from carrying the pusher to a
    different boundary location during a single ``env.step`` call.
    """

    if substeps is None:
        substeps = _physics_substeps(env)
    substeps = max(1, int(substeps))
    per_substep = max(float(inward_step_pixels), 0.0) / substeps
    last_target: np.ndarray | None = None
    last_point: np.ndarray | None = None
    last_normal: np.ndarray | None = None
    last_error = float("inf")
    last_source = "geometric_check"
    for _ in range(substeps):
        target, point_world, outward_world = tracker.target_for_step(
            env,
            per_substep,
        )
        unclipped_target = target.copy()
        target = np.clip(target, 0.0, float(env.world_size))
        if float(np.linalg.norm(target - unclipped_target)) > 1e-5:
            return {
                "ok": False,
                "status": "fixed_contact_target_out_of_bounds",
                "target": target,
                "point": point_world,
                "normal": outward_world,
                "error": float("inf"),
                "source": "target_bounds",
                "max_error": float(tracker.max_error_pixels),
                "line_error": float(tracker.last_line_error_pixels),
                "radial_error": float(tracker.last_radial_error_pixels),
                "collision_count": int(tracker.last_collision_count),
            }
        contact_count_before = len(env.contact_events)
        # The agent is a kinematic circle.  Exact substep tracking removes
        # PD lag and makes the commanded centre-to-corner normal explicit.
        env.step_substep(target, exact_target=True)
        new_events = env.contact_events[contact_count_before:]
        valid, error, source = tracker.observe(env, new_events)
        last_target = target
        last_point = point_world
        last_normal = outward_world
        last_error = float(error)
        last_source = source
        if not valid:
            return {
                "ok": False,
                "status": (
                    "contact_switched"
                    if source == "collision_event"
                    else "contact_lost"
                ),
                "target": last_target,
                "point": last_point,
                "normal": last_normal,
                "error": last_error,
                "source": last_source,
                "max_error": float(tracker.max_error_pixels),
                "line_error": float(tracker.last_line_error_pixels),
                "radial_error": float(tracker.last_radial_error_pixels),
                "collision_count": int(tracker.last_collision_count),
            }
    return {
        "ok": True,
        "status": "ok",
        "target": last_target,
        "point": last_point,
        "normal": last_normal,
        "error": last_error,
        "source": last_source,
        "max_error": float(tracker.max_error_pixels),
        "line_error": float(tracker.last_line_error_pixels),
        "radial_error": float(tracker.last_radial_error_pixels),
        "collision_count": int(tracker.last_collision_count),
    }


def advance_normal_approach(
    env: PushTContactEnv,
    outward_local: np.ndarray,
    inward_step_pixels: float,
) -> list[object]:
    """Advance toward a contact one physics substep at a time."""

    substeps = _physics_substeps(env)
    events: list[object] = []
    outward_local = np.asarray(outward_local, dtype=np.float64)
    step_pixels = max(float(inward_step_pixels), 0.0) / substeps
    for _ in range(substeps):
        body_pose = np.array(
            [env.block.position.x, env.block.position.y, env.block.angle],
            dtype=np.float64,
        )
        inward_world = -_body_vector_to_world(body_pose, outward_local)
        current_agent = np.asarray(env.agent.position, dtype=np.float64)
        target = current_agent + inward_world * step_pixels
        contact_count_before = len(env.contact_events)
        env.step_substep(
            np.clip(target, 0.0, float(env.world_size)),
            exact_target=True,
        )
        events.extend(env.contact_events[contact_count_before:])
    return events


def advance_to_target(
    env: PushTContactEnv,
    target: np.ndarray,
    *,
    exact_target: bool = False,
) -> list[object]:
    """Move the pusher to one target while exposing every physics substep.

    Contact acquisition can request exact tracking after the collision-free
    transit.  Transit itself keeps the ordinary PD motion for a smooth path.
    """

    target = np.asarray(target, dtype=np.float64)
    events: list[object] = []
    substeps = _physics_substeps(env)
    for substep in range(substeps):
        current_agent = np.asarray(env.agent.position, dtype=np.float64)
        remaining = substeps - substep
        sub_target = current_agent + (target - current_agent) / remaining
        contact_count_before = len(env.contact_events)
        env.step_substep(
            np.clip(sub_target, 0.0, float(env.world_size)),
            exact_target=exact_target,
        )
        events.extend(env.contact_events[contact_count_before:])
        if events:
            break
    return events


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


def coverage_for_pose(
    env: PushTContactEnv, target_pose: np.ndarray, *, body_pose: np.ndarray | None = None
) -> float:
    """Measure overlap with a temporary target pose without changing env.goal_pose."""

    goal_body = env.get_goal_pose_body(np.asarray(target_pose, dtype=np.float32))
    goal_geometry = pymunk_to_shapely(goal_body, env.block.shapes)
    body = env.block if body_pose is None else env.get_goal_pose_body(body_pose)
    block_geometry = pymunk_to_shapely(body, env.block.shapes)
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
    normal_only: bool = True,
    contact_tolerance_pixels: float = 3.0,
) -> dict[str, float | int | bool | str]:
    """Run MPC steps from an already established contact state.

    The selected contact is represented by a body-fixed point and an
    outward normal.  At every control step the pusher target is rebuilt from
    the current body pose, so rotation-induced tangential motion follows the
    same material point.  The MPC supplies the normal progress.  A contact
    point that moves beyond ``contact_tolerance_pixels`` ends this push and
    lets the caller explicitly replan or change contact.

    ``normal_only`` is retained for compatibility with older callers.  The
    default and all current visualization calls use the fixed-normal path.
    """

    if not normal_only:
        raise ValueError(
            "Tangential MPC action is disabled. Use the fixed-contact normal controller."
        )

    target_model = _model_cog_pose_from_body_pose(
        target_body_pose,
        controller.config.pixel_scale,
    )
    short_coverage = coverage_for_pose(env, target_body_pose)
    initial_body_pose = np.array(
        [env.block.position.x, env.block.position.y, env.block.angle],
        dtype=np.float32,
    )
    initial_rotation = rotation_2d(float(initial_body_pose[2]))
    normal_outward_local = initial_rotation.T @ np.asarray(outward, dtype=np.float64)
    normal_outward_local /= max(float(np.linalg.norm(normal_outward_local)), 1e-8)
    fixed_point_local = (
        np.asarray(contact_point_local, dtype=np.float64).copy()
        if contact_point_local is not None
        else np.asarray(feedback_state.contact.point_local, dtype=np.float64).copy()
    )
    fixed_contact = FixedContactTracker(
        fixed_point_local,
        normal_outward_local,
        float(next(iter(env.agent.shapes)).radius),
        tolerance_pixels=contact_tolerance_pixels,
    )
    initial_anchor_error = float(
        np.linalg.norm(
            np.asarray(feedback_state.contact.point_local, dtype=np.float64)
            - fixed_contact.point_local
        )
    )
    if initial_anchor_error > fixed_contact.tolerance_pixels:
        return {
            "ok": False,
            "steps": 0,
            "short_coverage": short_coverage,
            "status": "contact_anchor_mismatch",
            "contact_error": initial_anchor_error,
        }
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
        contact_count_before = len(env.contact_events)
        if normal_only:
            normal_step_pixels = (
                float(result.command_local[0])
                * controller.config.dt
                / controller.config.pixel_scale
            )
            normal_step_pixels = max(normal_step_pixels, 1e-3)
            fixed_step = advance_fixed_contact(
                env,
                fixed_contact,
                normal_step_pixels,
            )
            target_agent = np.asarray(fixed_step["target"], dtype=np.float32)
            predicted_contact = np.asarray(
                fixed_step["point"],
                dtype=np.float32,
            )
            outward_world = np.asarray(
                fixed_step["normal"],
                dtype=np.float32,
            )
            if not bool(fixed_step["ok"]):
                return {
                    "ok": False,
                    "steps": step + 1,
                    "short_coverage": short_coverage,
                    "status": str(fixed_step["status"]),
                    "contact_error": float(fixed_step["error"]),
                    "contact_progress": float(fixed_contact.progress_pixels),
                }
        else:
            predicted_contact, target_agent = predicted_contact_and_pusher_target(
                env,
                current,
                feedback_state.contact.face,
                feedback_state.p_x,
                result.command_local,
                result.mode,
                controller,
            )
            env.step(target_agent.astype(np.float32))
        if normal_only:
            predicted_contact, outward_world, _ = fixed_contact.world_geometry(env)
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
        if normal_only:
            current_body_pose = np.array(
                [env.block.position.x, env.block.position.y, env.block.angle],
                dtype=np.float32,
            )
            fixed_contact_now = active_tee_face(
                predicted_contact,
                current_body_pose,
                approach_direction_world=-outward_world,
                corner_tolerance=1.0,
            )
            feedback_state = _contact_state(
                env,
                fixed_contact_now,
                controller.model.config,
            )
            outward = (
                rotation_2d(float(current_body_pose[2]))
                @ fixed_contact.outward_normal_local
            )
        elif len(env.contact_events) > contact_count_before:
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
            if normal_only:
                outward = rotation_2d(float(env.block.angle)) @ normal_outward_local
            else:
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
        "contact_error": float(fixed_contact.max_error_pixels),
        "contact_progress": float(fixed_contact.progress_pixels),
    }


def run_short_feedback_push(
    env: PushTFeedbackEnv,
    controller: FamilyOfModesMPC,
    target_body_pose: np.ndarray,
    max_steps: int,
    visualizer: FeedbackVisualizer | None = None,
    replan_index: int = 0,
    contact_override: ContactApproach | None = None,
    normal_only: bool = True,
    contact_tolerance_pixels: float = 3.0,
) -> dict[str, float | int | bool | str]:
    """Execute one short target Flow with Feedback MPC.

    When ``contact_override`` is provided, its contact point is used instead
    of the geometric contact search.  The transit path is still planned here,
    after ``retract_from_block``, because retraction changes the pusher start
    pose.  ``normal_only`` keeps the MPC normal-speed decision and removes its
    tangential action component for every executed control step.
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
    body_pose_before_transit = np.array(
        [env.block.position.x, env.block.position.y, env.block.angle],
        dtype=np.float64,
    )
    outward_local = rotation_2d(float(body_pose_before_transit[2])).T @ np.asarray(
        outward,
        dtype=np.float64,
    )
    fixed_contact = FixedContactTracker(
        contact_point_local,
        outward_local,
        radius,
        tolerance_pixels=contact_tolerance_pixels,
    )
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

    transit_events = env.contact_events[contact_count_before_transit:]
    if transit_events:
        valid, error, source = fixed_contact.observe(env, transit_events)
        if not valid:
            return {
                "ok": False,
                "steps": 0,
                "short_coverage": coverage_for_pose(env, target_body_pose),
                "status": "contact_acquisition_mismatch",
                "contact_error": float(error),
            }

    if not transit_events:
        current_agent = np.asarray(env.agent.position, dtype=np.float32)
        contact_world, outward_world, _ = fixed_contact.world_geometry(env)
        # End slightly inside the nominal circle-contact offset.  The
        # collision solver then creates a persistent contact event while the
        # realised pusher centre remains at approximately one radius from the
        # material point.
        acquisition_target = contact_world + outward_world * (radius - 1.0)
        for target in np.linspace(
            current_agent,
            acquisition_target,
            10,
            dtype=np.float32,
        )[1:]:
            advance_to_target(env, target, exact_target=True)
            if visualizer is not None:
                visualizer.capture(
                    f"contact approach face={face.index}",
                    short_target=target_body_pose,
                    planned_contact=contact_point,
                    planned_contact_local=contact_point_local,
                    transit_path=transit_path,
                    replan_index=replan_index,
                )
            new_events = env.contact_events[contact_count_before_transit:]
            if new_events:
                valid, error, source = fixed_contact.observe(env, new_events)
                if not valid:
                    return {
                        "ok": False,
                        "steps": 0,
                        "short_coverage": coverage_for_pose(
                            env,
                            target_body_pose,
                        ),
                        "status": "contact_acquisition_mismatch",
                        "contact_error": float(error),
                    }
                break
        if not env.contact_events[contact_count_before_transit:]:
            # The kinematic PD target can still lag behind the final
            # acquisition point after the interpolation loop.  Hold that
            # point for additional control periods before declaring failure.
            for _ in range(20):
                advance_to_target(env, acquisition_target, exact_target=True)
                if visualizer is not None:
                    visualizer.capture(
                        "contact acquisition hold",
                        short_target=target_body_pose,
                        planned_contact=contact_point,
                        planned_contact_local=contact_point_local,
                        transit_path=transit_path,
                        replan_index=replan_index,
                    )
                if env.contact_events[contact_count_before_transit:]:
                    break
    all_acquisition_events = env.contact_events[contact_count_before_transit:]
    valid, acquisition_error, acquisition_source = fixed_contact.observe(
        env,
        all_acquisition_events,
    )
    if not valid:
        contact_world_now, outward_world_now, _ = fixed_contact.world_geometry(env)
        agent_position_now = np.asarray(env.agent.position, dtype=np.float32)
        return {
            "ok": False,
            "steps": 0,
            "short_coverage": coverage_for_pose(env, target_body_pose),
            "status": (
                "contact_acquisition_failed"
                if not all_acquisition_events
                else "contact_acquisition_mismatch"
            ),
            "contact_error": float(acquisition_error),
            "agent_position": agent_position_now.tolist(),
            "expected_contact": contact_world_now.tolist(),
            "expected_center_distance": float(
                np.linalg.norm(agent_position_now - contact_world_now)
            ),
            "expected_outward": outward_world_now.tolist(),
            "actual_contact_local": (
                None
                if fixed_contact.last_contact_local is None
                else fixed_contact.last_contact_local.tolist()
            ),
            "expected_contact_local": fixed_contact.point_local.tolist(),
        }

    body_pose = np.array(
        [env.block.position.x, env.block.position.y, env.block.angle],
        dtype=np.float32,
    )
    _, current_outward_world, _ = fixed_contact.world_geometry(env)
    if all_acquisition_events:
        contact = active_tee_face(
            all_acquisition_events[-1].point,
            body_pose,
            approach_direction_world=-current_outward_world,
            corner_tolerance=1e-4,
        )
    else:
        contact_world, _, _ = fixed_contact.world_geometry(env)
        contact = active_tee_face(
            contact_world,
            body_pose,
            approach_direction_world=-current_outward_world,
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
        normal_only=normal_only,
        contact_tolerance_pixels=contact_tolerance_pixels,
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
