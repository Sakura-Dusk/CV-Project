"""Seeded PushAny Flow -> Contact visualization in a 512px wall-free scene.

The controller uses the final seven-field FlowContact model and a physical
kinematic circular pusher.  Each adaptive window scores the same SE(2) Flow
sequence used by PushT, predicts normal-push rollouts, and executes the
resulting strokes.  Contact selection, path monitoring, replan decisions,
pause handling, and recording are all provided by the shared PushT trajectory
viewer.  PushAny supplies only its geometry, model-input adapter, goal metric,
and Pymunk collision environment.

Examples
--------
Interactive scene with the default upper-Q shape::

    .venv-pusht/bin/python pushany_flow_contact_viz.py --seed 0

Automatic MP4 recording::

    .venv-pusht/bin/python pushany_flow_contact_viz.py --auto-record --seed 0

Headless smoke run for one adaptive window::

    .venv-pusht/bin/python pushany_flow_contact_viz.py --headless --once --seed 0
"""

from __future__ import annotations

import argparse
from datetime import datetime
import math
import os
from pathlib import Path
import sys

if "--headless" in sys.argv:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np
import pymunk
import torch
from shapely.geometry import LineString, Polygon

from adaptive_force_trajectory import NormalPushPlanner
from flow_contact_viewer import run_shared_trajectory_viewer
from adaptive_pusher import (
    DIRECTION_TOLERANCE,
    OVERLAP,
    POINT_TOLERANCE,
    PusherMeasurements,
)
from feedback_pusht_baseline import DirectForceConfig
from models.flow_contact_model_final import FlowContactModelFinal, FlowContactModelFinalConfig
from pushany_generator.pushany_generator import generate as pushany_generator
from pusht_adapter import PusherTransitPlanner

# The reusable PushAny Gym module defaults to SDL's dummy backend so that its
# own tests never require a desktop.  This visualization explicitly requests a
# real window unless ``--headless`` was supplied, so undo that library default
# before the first ``pygame.init()`` call.  A machine without a display will
# still select SDL's ``offscreen`` backend and receive a clear warning below.
if "--headless" not in sys.argv and os.environ.get("SDL_VIDEODRIVER") == "dummy":
    os.environ.pop("SDL_VIDEODRIVER", None)


WORLD_SIZE = 512.0
DEFAULT_SHAPE = "upper-Q"
DEFAULT_CHECKPOINT = Path("checkpoints/pushany/latest/best.pt")
DEFAULT_TRAINING_ROOT = Path("training")
DEFAULT_FLOW_STEP = 8.0
DEFAULT_FLOW_ANGLE_DEG = 5.0
# The learned contact model was generated from the PushT/PushAny generator's
# short Flow convention.  Control intervals remain independently configurable
# through --flow-step/--flow-angle-deg.
MODEL_FLOW_STEP = 17.0
MODEL_FLOW_ANGLE = 0.21
DEFAULT_FORCE_SPEED = 45.0
DEFAULT_GOAL_ANGLE_DEG = 20.0
DEFAULT_DT = 0.01
DEFAULT_CONTROL_HZ = 10
DEFAULT_MAX_REPLANS = 40


def wrap_angle(angle: float) -> float:
    return float((angle + math.pi) % (2.0 * math.pi) - math.pi)


def rotation(angle: float) -> np.ndarray:
    c, s = math.cos(float(angle)), math.sin(float(angle))
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def placed_points(points: np.ndarray, pose: np.ndarray) -> np.ndarray:
    return np.asarray(points, dtype=np.float64) @ rotation(float(pose[2])).T + pose[:2]


def _pose_inside_world(asset, pose: np.ndarray, world_size: float, margin: float) -> bool:
    rings = [placed_points(ring, pose) for ring in asset.rings]
    points = np.vstack(rings)
    return bool(
        np.all(points[:, 0] >= margin)
        and np.all(points[:, 1] >= margin)
        and np.all(points[:, 0] <= world_size - margin)
        and np.all(points[:, 1] <= world_size - margin)
    )


def seeded_goal(
    asset,
    start: np.ndarray,
    seed: int,
    world_size: float,
    distance_min: float,
    distance_max: float,
    angle_max: float,
) -> np.ndarray:
    """Generate one reproducible, safely visible target pose."""
    rng = np.random.default_rng(int(seed))
    # ``_pose_inside_world`` checks the actual boundary points. Adding the
    # object radius here would count the radius twice and leaves no feasible
    # 130px-scale targets for the 512px scene. Keep a small boundary margin
    # and let the actual shape points determine the occupied extent.
    margin = 24.0
    for _ in range(2000):
        distance = float(rng.uniform(distance_min, distance_max))
        direction = float(rng.uniform(-math.pi, math.pi))
        center = start[:2] + distance * np.array([math.cos(direction), math.sin(direction)])
        angle = wrap_angle(float(start[2] + rng.uniform(-angle_max, angle_max)))
        goal = np.array([center[0], center[1], angle], dtype=np.float64)
        if _pose_inside_world(asset, goal, world_size, margin):
            return goal
    raise RuntimeError(
        "seeded goal sampling failed to find a pose inside the "
        f"{world_size:g}px workspace. Reduce the goal-distance range or "
        "increase --world-size."
    )



def build_pushany_model_flows(
    planner: NormalPushPlanner,
    vertices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build generator-compatible model Flows for the shared planner."""
    def next_pose(current: np.ndarray, target: np.ndarray) -> np.ndarray:
        translation = np.asarray(target[:2] - current[:2], dtype=np.float64)
        angle = float(target[2] - current[2])
        scale = 1.0
        length = float(np.linalg.norm(translation))
        if length > MODEL_FLOW_STEP:
            scale = min(scale, MODEL_FLOW_STEP / length)
        if abs(angle) > MODEL_FLOW_ANGLE:
            scale = min(scale, MODEL_FLOW_ANGLE / abs(angle))
        return np.array(
            [*(current[:2] + scale * translation), current[2] + scale * angle],
            dtype=np.float64,
        )

    poses = [planner.pose(vertices[0])]
    offsets = [0]
    for vertex in vertices[1:]:
        target = planner.pose(vertex)
        while True:
            candidate = next_pose(poses[-1], target)
            poses.append(candidate)
            if (
                np.linalg.norm(candidate[:2] - target[:2]) < 1e-7
                and abs(candidate[2] - target[2]) < 1e-9
            ):
                break
        offsets.append(len(poses) - 1)
    return np.asarray(poses), np.asarray(offsets)


def rigid_flow(points_local: np.ndarray, current_pose: np.ndarray, target_pose: np.ndarray) -> np.ndarray:
    current_rotation = rotation(float(current_pose[2]))
    world_current = placed_points(points_local, current_pose)
    world_target = placed_points(points_local, target_pose)
    return (world_target - world_current) @ current_rotation


def load_shape_data(shape: str, training_root: Path):
    roots = [training_root]
    if training_root.name not in {"train", "dev", "validation", "test"}:
        roots.extend(
            training_root / name
            for name in ("train", "dev", "validation", "test")
        )
    sample_path = asset_path = None
    for root in roots:
        candidate_sample = root / "samples" / shape / "sample_000.npz"
        candidate_asset = root / "assets" / f"{shape}.npz"
        if candidate_sample.is_file() and candidate_asset.is_file():
            sample_path = candidate_sample
            asset_path = candidate_asset
            break
    if sample_path is None or asset_path is None:
        searched = ", ".join(str(root) for root in roots)
        raise FileNotFoundError(
            f"shape {shape!r} was not found below training roots: {searched}"
        )
    with np.load(sample_path, allow_pickle=False) as sample:
        required = ("points_local", "normals_local", "candidate_mask")
        missing = [key for key in required if key not in sample.files]
        if missing:
            raise ValueError(f"{sample_path} is missing {missing}")
        points = np.asarray(sample["points_local"], dtype=np.float32)
        normals = np.asarray(sample["normals_local"], dtype=np.float32)
        candidate_mask = np.asarray(sample["candidate_mask"], dtype=bool)
    with np.load(asset_path, allow_pickle=False) as static:
        required = ("geometry_points", "ring_offset", "moment_per_mass")
        missing = [key for key in required if key not in static.files]
        if missing:
            raise ValueError(f"{asset_path} is missing {missing}")
        geometry_points = np.asarray(static["geometry_points"], dtype=np.float32)
        ring_offset = np.asarray(static["ring_offset"], dtype=np.int64)
        moment_per_mass = np.asarray(static["moment_per_mass"], dtype=np.float32)
    if points.shape != (400, 2) or normals.shape != (400, 2) or candidate_mask.shape != (400,):
        raise ValueError(f"{sample_path} does not use the final [400] candidate interface")
    if geometry_points.shape != (400, 2) or ring_offset.ndim != 1 or ring_offset[0] != 0 or ring_offset[-1] != 400:
        raise ValueError(f"{asset_path} does not use the final geometry interface")
    if moment_per_mass.shape != (1,) or not np.isfinite(moment_per_mass).all():
        raise ValueError(f"{asset_path} has an invalid moment_per_mass")
    if candidate_mask.sum() == 0:
        raise ValueError(f"{sample_path} has no valid candidates")

    # Rebuild the exact analytic collision asset used by the PushAny data
    # generator. The serialized training asset contains the 400-point model
    # geometry, while this object also carries the full convex collision mesh.
    candidates = pushany_generator.make_candidates(shape)
    valid = int(candidate_mask.sum())
    if candidates.n_valid != valid:
        raise ValueError(
            f"{shape}: training candidate count {valid} differs from generator {candidates.n_valid}"
        )
    np.testing.assert_allclose(
        points[:valid], candidates.body_points, rtol=0.0, atol=1e-4,
        err_msg=f"{shape}: candidate positions disagree with the physics asset",
    )
    np.testing.assert_allclose(
        normals[:valid], candidates.body_normals, rtol=0.0, atol=1e-4,
        err_msg=f"{shape}: candidate normals disagree with the physics asset",
    )
    return (
        points,
        normals,
        candidate_mask,
        geometry_points,
        ring_offset,
        moment_per_mass,
        candidates.shape.asset,
    )


class _PushAnyCircleTransitPlanner(PusherTransitPlanner):
    """Transit checks for the swept disk around a PushAny object."""

    def _segment_is_free(self, start, end):
        return self.polygon.distance(LineString([start, end])) > (
            float(self.env.agent_shape.radius) + self.safety_margin
        )


class PushAnyTrajectoryPusherEnv(pushany_generator.AnalyticRawEnv):
    """PushAny environment with the physical kinematic circle enabled.

    This is the PushAny equivalent of PushT's ``TrajectoryPusherEnv``.  The
    object collision mesh and its Pymunk solver remain untouched.  This class
    implements the same pusher protocol as PushT's ``TrajectoryPusherEnv``
    against PushAny's collision mesh.  Planning and stroke execution remain in
    ``NormalPushPlanner``.
    """

    direct_force_mode = False
    is_trajectory_pusher = True
    show_contact_trail = False
    # PushAny's analytic boundary is tessellated into many convex Pymunk
    # pieces. A sampled boundary point can therefore be a few hundredths of a
    # pixel outside the nearest piece, and a decomposition seam can report the
    # same contact more than once. These tolerances only affect candidate
    # acquisition and contact diagnostics. They do not alter the simulator.
    contact_query_tolerance = 0.02
    contact_point_tolerance = 0.5
    contact_normal_tolerance = 0.03
    contact_depth_tolerance = 0.05

    def __init__(self, *args, safety_margin: float = 4.0, **kwargs):
        self.safety_margin = float(safety_margin)
        if not np.isfinite(self.safety_margin) or self.safety_margin < 0.0:
            raise ValueError("pusher safety margin must be finite and nonnegative")
        super().__init__(*args, **kwargs)

    def _setup(self) -> None:
        super()._setup()
        self.radius = float(self.agent_shape.radius)
        self.transit = _PushAnyCircleTransitPlanner(
            self, grid_resolution=8.0, safety_margin=self.safety_margin
        )
        self.locked = None
        self.expected_center = None
        self.driving = False
        self.transferring = False
        self.last_impulse = None
        self.body_point = None
        self.inward = None
        self.center_velocity = None
        self.spin = 0.0
        self.desired_impulse = 0.0
        self.manifolds = 0
        self.failure = None
        self.measurements = PusherMeasurements()
        self.last_transit_path = None
        self.planned_transit_path = None
        self.pusher_path: list[np.ndarray] = []

        # AnalyticRawEnv already installed the ordinary contact logger.  Add
        # the trajectory controller's pre/post validation to that same pair.
        handler = self.space.add_collision_handler(1, 2)
        handler.pre_solve = self._before_contact
        handler.post_solve = self._handle_driven_collision

    def reset(self, *, seed=None, options=None):
        result = super().reset(seed=seed, options=options)
        self.locked = None
        self.expected_center = None
        self.failure = None
        self.last_impulse = None
        self.body_point = None
        self.inward = None
        self.last_transit_path = None
        self.planned_transit_path = None
        self.pusher_path = []
        self.measurements = PusherMeasurements()
        return result

    def _anchor(self, contact):
        point = pymunk.Vec2d(*contact.point_local)
        normal = pymunk.Vec2d(*contact.outward_normal_local).normalized()
        return point + normal * (self.radius - OVERLAP)

    def ready_position(self, contact):
        center = self._anchor(contact)
        normal = pymunk.Vec2d(*contact.outward_normal_local).normalized()
        return self.block.local_to_world(
            center + normal * (self.safety_margin + 2.0 + OVERLAP)
        )

    def _is_convex_vertex_contact(self, point_local) -> bool:
        """Return whether a candidate lies at a corner with two active faces.

        A circular pusher cannot maintain the locked single-manifold protocol
        at a convex polygon vertex. The analytic candidate generator includes
        several directional rows at every vertex for direct-force inference,
        so physical-pusher reachability must remove those rows while retaining
        ordinary edge points and concave vertices.
        """

        point = np.asarray(point_local, dtype=np.float64)
        for ring in self.shape_asset.rings:
            vertices = np.asarray(ring, dtype=np.float64)
            if len(vertices) < 3:
                continue
            distances = np.linalg.norm(vertices - point[None, :], axis=1)
            vertex = int(np.argmin(distances))
            if float(distances[vertex]) > self.contact_point_tolerance:
                continue
            previous = vertices[(vertex - 1) % len(vertices)]
            current = vertices[vertex]
            following = vertices[(vertex + 1) % len(vertices)]
            incoming = current - previous
            outgoing = following - current
            cross = float(incoming[0] * outgoing[1] - incoming[1] * outgoing[0])
            area_twice = float(
                np.sum(
                    vertices[:, 0] * np.roll(vertices[:, 1], -1)
                    - vertices[:, 1] * np.roll(vertices[:, 0], -1)
                )
            )
            if abs(cross) > 1e-9 and abs(area_twice) > 1e-9:
                # The ring orientation determines whether a positive turn is
                # convex. This also handles clockwise inner-hole rings.
                if cross * area_twice > 0.0:
                    return True
        return False

    def available(self, contact):
        """Require one valid body-side point and a collision-free approach."""
        if self._is_convex_vertex_contact(contact.point_local):
            return False
        center = self.block.local_to_world(self._anchor(contact))
        ready = self.ready_position(contact)
        if not self.transit._point_is_free(ready):
            return False
        hits = []
        for shape in self.block.shapes:
            hit = shape.point_query(center)
            if hit.distance <= self.radius + self.contact_query_tolerance:
                hits.append(hit)
            elif shape.segment_query(ready, center, self.radius).shape is not None:
                return False
        if len(hits) != 1:
            # Convex decomposition seams can duplicate the same smooth
            # boundary contact. Accept duplicates only when their positions
            # and normals agree. Distinct contacts at a corner remain
            # unreachable for this locked pusher configuration.
            if not hits:
                return False
            locations = np.asarray([hit.point for hit in hits], dtype=np.float64)
            gradients = np.asarray([hit.gradient for hit in hits], dtype=np.float64)
            if (
                np.max(np.linalg.norm(locations - locations[0], axis=1))
                > self.contact_point_tolerance
                or np.max(np.linalg.norm(gradients - gradients[0], axis=1))
                > self.contact_normal_tolerance
            ):
                return False
        hit = min(hits, key=lambda item: item.distance)
        local = self.block.world_to_local(hit.point)
        normal = hit.gradient.rotated(-self.block.angle)
        return (
            (local - pymunk.Vec2d(*contact.point_local)).length
            <= self.contact_point_tolerance
            and (normal - pymunk.Vec2d(*contact.outward_normal_local)).length
            <= self.contact_normal_tolerance
        )

    def _snap_contact_to_collision_mesh(self, contact):
        """Move a candidate onto the nearest point of the Pymunk mesh.

        Training candidates come from the analytic boundary, while the
        simulator uses a convex decomposition. Their difference is subpixel
        but enough to leave the pusher one collision slop outside the mesh.
        Snapping the physical contact preserves the selected candidate while
        making the subsequent anchor and normal checks refer to the actual
        collision surface.
        """
        center = self.block.local_to_world(self._anchor(contact))
        hits = [
            shape.point_query(center)
            for shape in self.block.shapes
        ]
        hit = min(hits, key=lambda item: item.distance)
        local = self.block.world_to_local(hit.point)
        normal = hit.gradient.rotated(-self.block.angle).normalized()
        contact.point_local = np.asarray(local, dtype=np.float64)
        contact.outward_normal_local = np.asarray(normal, dtype=np.float64)

    def _stop(self):
        self.agent.velocity = (0.0, 0.0)
        self.agent.angular_velocity = 0.0

    def _step_exact(self, target):
        current = np.asarray(self.agent.position, dtype=np.float64)
        self.agent.velocity = tuple(
            (np.asarray(target, dtype=np.float64) - current) / max(self.dt, 1e-8)
        )
        self._substep += 1
        self.space.step(self.dt)
        self.substep_history.append(self._full_state())
        self.state_history.append(self.get_obs().copy())
        self.action_history.append(np.asarray(target, dtype=np.float32).copy())

    def _move(self, target, speed, phase, on_move):
        start = np.asarray(self.agent.position, dtype=np.float64)
        target = np.asarray(target, dtype=np.float64)
        length = float(np.linalg.norm(target - start))
        count = max(1, int(np.ceil(length / max(self.dt * speed, 1e-8))))
        self.last_transit_path = np.vstack((start, target)).astype(np.float32)
        self._stop()
        for point in np.linspace(start, target, count + 1)[1:]:
            before = len(self.contact_events)
            self.transferring = True
            try:
                self._step_exact(point)
            finally:
                self.transferring = False
            self.measurements.transit_steps += 1
            self.pusher_path.append(np.asarray(self.agent.position, dtype=np.float32).copy())
            if len(self.contact_events) != before:
                self._stop()
                self.failure = "unexpected_transit_contact"
                return False
            if on_move is not None:
                on_move(phase)
        self._stop()
        return True

    def _body_side(self, arbiter):
        a, b = arbiter.shapes
        if a.body is self.block and b.body is self.agent:
            return 1
        if b.body is self.block and a.body is self.agent:
            return -1
        return 0

    def verify_lock(self):
        if self.locked is None:
            return False
        actual = self.block.world_to_local(self.agent.position)
        if (actual - self.expected_center).length > POINT_TOLERANCE:
            self.failure = "contact_lost"
            self._stop()
            self.locked = None
            return False
        return True

    def prepare(self, contact, config, on_move=None):
        """Transit to a candidate and lock the pusher to its material point."""
        self.measurements = PusherMeasurements()
        self.failure = None
        self.last_impulse = None
        self.body_point = None
        self.pusher_path = [np.asarray(self.agent.position, dtype=np.float32).copy()]
        if self.locked is not None:
            if not self.verify_lock():
                return
            # ``locked`` is snapped to the convex-decomposition collision
            # mesh during acquisition. The next plan reconstructs the same
            # candidate from the analytic boundary, so exact array equality
            # would mistake a subpixel mesh offset for a contact change and
            # unnecessarily withdraw and reacquire the same material point.
            same = (
                np.linalg.norm(self.locked.point_local - contact.point_local)
                <= self.contact_point_tolerance
            )
            same = same and (
                np.linalg.norm(
                    self.locked.outward_normal_local - contact.outward_normal_local
                )
                <= self.contact_normal_tolerance
            )
            if same:
                # Preserve the snapped point and normal for the physical
                # contact checks. Only the execution mode can change here.
                self.locked.mode = contact.mode
                return
            ready = self.ready_position(self.locked)
            self.locked = None
            if not self._move(ready, 150.0, "withdraw", on_move):
                return
        if not self.available(contact):
            self.failure = "unreachable_contact"
            return
        self._snap_contact_to_collision_mesh(contact)
        ready = np.asarray(self.ready_position(contact), dtype=np.float64)
        start = np.asarray(self.agent.position, dtype=np.float64)
        object_pose = self.current_pose()
        world_rings = [placed_points(ring, object_pose) for ring in self.shape_asset.rings]
        self.transit.polygon = Polygon(world_rings[0], world_rings[1:])
        if not self.transit._point_is_free(start):
            nearest = min(
                (shape.point_query(tuple(start)) for shape in self.block.shapes),
                key=lambda hit: hit.distance,
            )
            clear = np.asarray(
                nearest.point + nearest.gradient * (self.radius + self.safety_margin + 2.0)
            )
            swept = LineString([start, clear])
            if (
                self.transit.polygon.distance(swept)
                <= self.radius + self.safety_margin
                or not self.transit._point_is_free(clear)
            ):
                self.failure = "unsafe_pusher_start"
                return
            if not self._move(clear, 150.0, "withdraw", on_move):
                return
            start = clear
        if self.transit._segment_is_free(start, ready):
            path = [start, ready]
        else:
            try:
                path = self.transit.plan(start, ready)
            except RuntimeError:
                self.failure = "no_pusher_path"
                return
        self.planned_transit_path = np.asarray(path, dtype=np.float32)
        i = 0
        while i < len(path) - 1:
            j = len(path) - 1
            while j > i + 1 and not self.transit._segment_is_free(path[i], path[j]):
                j -= 1
            if not self._move(path[j], 300.0, "transit", on_move):
                return
            i = j
        _, outward, _ = contact.world_geometry(self)
        gap = np.clip(
            self.dt * config.point_speed_pixels_per_second - OVERLAP, 0.01, 0.9
        )
        touch = self.block.local_to_world(self._anchor(contact))
        approach = np.asarray(touch) + outward * (OVERLAP + gap)
        if self._move(approach, 90.0, "approach", on_move):
            self.locked = contact
            # The convex decomposition can resolve the final approach by a
            # small numerical amount. Lock the measured tool center after the
            # approach, then use the material anchor for subsequent physics
            # steps. Comparing against the requested point here would report a
            # false contact_lost before the first push tick.
            self.expected_center = self.block.world_to_local(
                tuple(self.agent.position)
            )

    def _before_contact(self, arbiter, space, data):
        side = self._body_side(arbiter)
        if self.transferring and side:
            self._stop()
        if not self.driving or not side:
            return True
        self.manifolds += 1
        points = arbiter.contact_point_set
        if self.manifolds != 1 or len(points.points) != 1:
            self.failure = "multiple_contacts"
        else:
            pair = points.points[0]
            self.body_point = pair.point_a if side == 1 else pair.point_b
            local = self.block.world_to_local(self.body_point)
            drift = (local - pymunk.Vec2d(*self.locked.point_local)).length
            outward = points.normal * side
            angle = abs(
                math.atan2(outward.cross(-self.inward), outward.dot(-self.inward))
            )
            stats = self.measurements
            stats.max_contact_error_pixels = max(stats.max_contact_error_pixels, drift)
            stats.max_normal_error_degrees = max(
                stats.max_normal_error_degrees, math.degrees(angle)
            )
            if drift > self.contact_point_tolerance:
                self.failure = "contact_switched"
            elif angle > self.contact_normal_tolerance:
                self.failure = "normal_mismatch"
            elif abs(pair.distance + OVERLAP) > self.contact_depth_tolerance:
                self.failure = "contact_depth_error"
        if self.failure:
            self._stop()
        else:
            self.agent.velocity = self.center_velocity
            self.agent.angular_velocity = self.spin
        return True

    def _handle_driven_collision(self, arbiter, space, data):
        # Keep PushAny's regular contact log and add PushT's trajectory metrics.
        pushany_generator.AnalyticRawEnv._handle_collision(self, arbiter, space, data)
        side = self._body_side(arbiter)
        if not self.driving or not side or self.failure:
            return
        stats = self.measurements
        stats.contact_steps += 1
        impulse = arbiter.total_impulse * side
        self.last_impulse = impulse
        error = (np.asarray(impulse) - np.asarray(self.inward) * self.desired_impulse)
        stats.max_impulse_error = max(stats.max_impulse_error, float(np.linalg.norm(error)))
        if self.desired_impulse > 1e-8:
            stats.driven_steps += 1
            angle = abs(math.atan2(impulse.cross(self.inward), impulse.dot(self.inward)))
            stats.max_impulse_angle_degrees = max(
                stats.max_impulse_angle_degrees, math.degrees(angle)
            )
            if angle > DIRECTION_TOLERANCE:
                self.failure = "impulse_direction_error"
        relative = (
            self.agent.velocity_at_world_point(self.body_point)
            - self.block.velocity_at_world_point(self.body_point)
        )
        slip = abs(relative.cross(self.inward))
        stats.max_slip_speed = max(stats.max_slip_speed, float(slip))
        if float(np.linalg.norm(error)) > 1e-5 * max(1.0, self.desired_impulse) or slip > 1e-4:
            self.failure = self.failure or "contact_response_error"

    def advance(self, config: DirectForceConfig, release: bool):
        """Apply one physical pusher substep at the locked material point."""
        if not self.verify_lock():
            self.failure = self.failure or "contact_lost"
            return None
        contact = self.locked
        block = self.block
        dt = float(self.dt)
        angle = block.angle + block.angular_velocity * dt
        cog = block.local_to_world(block.center_of_gravity) + block.velocity * dt
        self.expected_center = self._anchor(contact)
        offset = (self.expected_center - block.center_of_gravity).rotated(angle)
        target = cog + offset
        self.inward = -pymunk.Vec2d(*contact.outward_normal_local).rotated(angle)
        lever = (pymunk.Vec2d(*contact.point_local) - block.center_of_gravity).rotated(angle)
        arm = lever.cross(self.inward)
        speed = 0.0 if release else config.point_speed_pixels_per_second
        if contact.mode == "fixed":
            speed *= max(0.0, math.cos(angle - contact.initial_angle))
        inverse_mass = 1.0 / block.mass + arm**2 / block.moment
        self.desired_impulse = min(speed / inverse_mass, config.maximum_force * dt)
        self.spin = arm * self.desired_impulse / block.moment
        self.center_velocity = (
            self.inward * (self.desired_impulse / block.mass)
            + offset.perpendicular() * self.spin
        )
        self.manifolds = 0
        self.last_impulse = None
        before = self.measurements.contact_steps
        self.driving = True
        try:
            self._step_exact(target)
        finally:
            self.driving = False
        self.pusher_path.append(np.asarray(self.agent.position, dtype=np.float32).copy())
        if self.measurements.contact_steps == before and not self.failure:
            self.failure = "contact_lost"
        if self.failure:
            self._stop()
            self.locked = None
        return np.asarray(block.local_to_world(tuple(contact.point_local)))


class PushAnyDirectForceEnv(pushany_generator.AnalyticRawEnv):
    """PushAny physics with the kinematic tool removed from the space."""

    direct_force_mode = True
    direct_force_history_columns = 9
    show_contact_trail = False

    def _get_coverage(self) -> float:
        return float(self.coverage())

    def _setup(self) -> None:
        super()._setup()
        self._active_step = 0
        self.direct_force_history: list[list[float]] = []
        if self.agent in self.space.bodies:
            self.space.remove(*self.agent.shapes, self.agent)
        self._hide_agent()

    def _hide_agent(self) -> None:
        # AnalyticRawEnv keeps an observation-compatible tool body and draws
        # it in _draw(). Direct force has no physical tool, so move that
        # placeholder well outside the 512px canvas.
        self.agent.position = (-1.0e6, -1.0e6)
        self.agent.angle = 0.0

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        observation, info = super().reset(seed=seed, options=options)
        self._active_step = 0
        self.direct_force_history.clear()
        self._hide_agent()
        return observation, info



def load_model(checkpoint: Path, device: torch.device):
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint does not exist: {checkpoint}")
    payload = torch.load(checkpoint, map_location=device, weights_only=True)
    config = FlowContactModelFinalConfig(**payload["model_config"])
    model = FlowContactModelFinal(config).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, int(payload.get("epoch", -1))


def predict(
    model: FlowContactModelFinal,
    device: torch.device,
    points: np.ndarray,
    normals: np.ndarray,
    flow: np.ndarray,
    candidate_mask: np.ndarray,
    geometry_points: np.ndarray,
    ring_offset: np.ndarray,
    moment_per_mass: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    tensors = {
        "points_local": torch.from_numpy(points[None]).to(device=device),
        "normals_local": torch.from_numpy(normals[None]).to(device=device),
        "flow_ref": torch.from_numpy(flow.astype(np.float32, copy=False)[None]).to(device=device),
        "candidate_mask": torch.from_numpy(candidate_mask[None]).to(device=device),
        "geometry_points": torch.from_numpy(geometry_points[None]).to(device=device),
        "ring_offset": torch.from_numpy(ring_offset[None]).to(device=device),
        "moment_per_mass": torch.from_numpy(moment_per_mass[None]).to(device=device),
    }
    with torch.inference_mode():
        output = model(**tensors)
    scores = output["contact_score"].squeeze(0).float().cpu().numpy()
    logits = output["contact_logits"].squeeze(0).float().cpu().numpy()
    return scores, logits


def predict_batch(
    model: FlowContactModelFinal,
    device: torch.device,
    points: np.ndarray,
    normals: np.ndarray,
    flows: np.ndarray,
    candidate_mask: np.ndarray,
    geometry_points: np.ndarray,
    ring_offset: np.ndarray,
    moment_per_mass: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Score all model Flows in one network call.

    The geometry and candidate template are static during one adaptive
    window, so only ``flows`` varies across the batch.  Keeping this as a
    separate helper also preserves the scalar ``predict`` path used by the
    interactive single-flow tools.
    """
    flows = np.asarray(flows, dtype=np.float32)
    if flows.ndim != 3 or flows.shape[1:] != points.shape:
        raise ValueError(f"expected flows [N, {points.shape[0]}, 2], got {flows.shape}")
    count = len(flows)
    if count == 0:
        return np.empty((0, len(points)), dtype=np.float32), np.empty((0, len(points)), dtype=np.float32)
    tensors = {
        "points_local": torch.from_numpy(np.repeat(points[None], count, axis=0)).to(device=device),
        "normals_local": torch.from_numpy(np.repeat(normals[None], count, axis=0)).to(device=device),
        "flow_ref": torch.from_numpy(flows).to(device=device),
        "candidate_mask": torch.from_numpy(np.repeat(candidate_mask[None], count, axis=0)).to(device=device),
        "geometry_points": torch.from_numpy(np.repeat(geometry_points[None], count, axis=0)).to(device=device),
        "ring_offset": torch.from_numpy(np.repeat(ring_offset[None], count, axis=0)).to(device=device),
        "moment_per_mass": torch.from_numpy(np.repeat(moment_per_mass[None], count, axis=0)).to(device=device),
    }
    with torch.inference_mode():
        output = model(**tensors)
    scores = output["contact_score"].float().cpu().numpy()
    logits = output["contact_logits"].float().cpu().numpy()
    return scores, logits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        choices=("state",),
        default="state",
        help="PushAny currently accepts exact simulator coordinates only",
    )
    parser.add_argument("--shape", default=DEFAULT_SHAPE)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--training-root", type=Path, default=DEFAULT_TRAINING_ROOT)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--world-size", type=float, default=WORLD_SIZE)
    parser.add_argument(
        "--flow-step",
        type=float,
        default=DEFAULT_FLOW_STEP,
        help="maximum motion of one fine control interval in pixels",
    )
    parser.add_argument(
        "--flow-angle-deg",
        type=float,
        default=DEFAULT_FLOW_ANGLE_DEG,
        help="maximum rotation of one fine control interval in degrees",
    )
    parser.add_argument("--force-speed-pixels", type=float, default=DEFAULT_FORCE_SPEED)
    parser.add_argument(
        "--force-mode",
        choices=("follow", "fixed"),
        default="follow",
        help="normal: follow the current inward normal, fixed: keep the initial world direction",
    )
    parser.add_argument("--force-min-speed-pixels", type=float, default=2.0)
    parser.add_argument("--force-max-force", type=float, default=10000.0)
    parser.add_argument("--force-stall-patience", type=int, default=20)
    parser.add_argument(
        "--push-backend",
        choices=("pusher", "force"),
        default="pusher",
        help="physical circular pusher by default, or legacy direct-force fallback",
    )
    parser.add_argument("--push-safety-margin", type=float, default=4.0)
    parser.add_argument("--max-replans", type=int, default=DEFAULT_MAX_REPLANS)
    parser.add_argument(
        "--max-steps-per-flow",
        "--adaptive-check-steps",
        dest="max_steps_per_flow",
        type=int,
        default=120,
        help="physics steps between adaptive progress checks",
    )
    parser.add_argument("--translation-tolerance", type=float, default=1.5)
    parser.add_argument("--angle-tolerance-deg", type=float, default=1.5)
    parser.add_argument(
        "--trajectory-tolerance-pixels",
        type=float,
        default=15.0,
        help="maximum measured deviation from the adaptive reference trajectory",
    )
    parser.add_argument(
        "--model-score-stride",
        type=int,
        default=4,
        help=(
            "score every Nth model Flow and linearly interpolate the remaining "
            "Flow scores during replanning (1 keeps exact scoring)"
        ),
    )
    # The previous 1024px scene used 130--260px. Keep the same relative
    # displacement range after moving the default scene to 512px.
    parser.add_argument("--goal-distance-min", type=float, default=65.0)
    parser.add_argument("--goal-distance-max", type=float, default=130.0)
    parser.add_argument("--goal-angle-max-deg", type=float, default=DEFAULT_GOAL_ANGLE_DEG)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--auto", action="store_true", help="run the complete seeded task")
    parser.add_argument("--auto-record", action="store_true", help="run and save an MP4")
    parser.add_argument("--once", action="store_true", help="plan and execute one adaptive window")
    parser.add_argument("--video", type=Path, default=None)
    parser.add_argument(
        "--video-fps",
        type=int,
        default=None,
        help="MP4 frame rate. Auto-record defaults to 60 fps, otherwise 10 fps.",
    )
    parser.add_argument("--save-frame", type=Path, default=None)
    parser.add_argument("--log", type=Path, default=None)
    return parser.parse_args()


def choose_device(value: str) -> torch.device:
    if value == "auto":
        value = "cuda" if torch.cuda.is_available() else "cpu"
    if value == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda was requested but CUDA is unavailable")
    return torch.device(value)


class PushAnyViewerAdapter:
    """Object adapter consumed by the shared PushT trajectory viewer."""

    name = "PushAny"
    goal_text = "goal 95%"
    # Match the PushT execution view. Contact scores still drive selection,
    # but their color band is hidden while the object is being pushed.
    show_contact_heatmap = False

    def __init__(
        self,
        *,
        env,
        model,
        device,
        points,
        normals,
        candidate_mask,
        geometry_points,
        ring_offset,
        moment_per_mass,
        asset,
        controller,
        goal,
        start,
        epoch,
        args,
    ):
        self.env = env
        self.model = model
        self.device = device
        self.points = np.asarray(points, dtype=np.float64)
        self.normals = np.asarray(normals, dtype=np.float64)
        self.selection_mask = np.asarray(candidate_mask, dtype=bool)
        self.geometry_points = np.asarray(geometry_points, dtype=np.float32)
        self.ring_offset = np.asarray(ring_offset, dtype=np.int64)
        self.moment_per_mass = np.asarray(moment_per_mass, dtype=np.float32)
        self.rings_local = [np.asarray(ring, dtype=np.float64) for ring in asset.rings]
        self.controller = controller
        self.goal = np.asarray(goal, dtype=np.float64)
        self.start = np.asarray(start, dtype=np.float64)
        self.epoch = int(epoch)
        self.args = args
        self.planner_name = type(controller).__name__

    def reset_options(self):
        return {
            "object_pose": self.start,
            "goal_pose": self.goal,
            "tool_pose": [64.0, 64.0, 0.0],
        }

    def refresh(self):
        self.controller.refresh_reachability()
        self.selection_mask = self.controller.eligible.copy()

    def reference_path(self, current):
        return np.stack((np.asarray(current, dtype=np.float64), self.goal))

    def score(self, source, target):
        flow = rigid_flow(
            self.points.astype(np.float32),
            np.asarray(source),
            np.asarray(target),
        )
        flow[~self.selection_mask] = 0.0
        values, _ = predict(
            self.model,
            self.device,
            self.points.astype(np.float32),
            self.normals.astype(np.float32),
            flow,
            self.selection_mask,
            self.geometry_points,
            self.ring_offset,
            self.moment_per_mass,
        )
        return values

    def score_batch(self, sources, targets, *, progress=None):
        source_count = len(sources)
        stride = max(1, int(getattr(self.args, "model_score_stride", 1)))
        sample_indices = np.unique(
            np.r_[np.arange(0, source_count, stride), source_count - 1]
        ).astype(int)
        flows = np.stack(
            [
                rigid_flow(self.points.astype(np.float32), sources[i], targets[i])
                for i in sample_indices
            ]
        )
        flows[:, ~self.selection_mask] = 0.0
        # Keep inference in small batches so a visible run can service the
        # event queue and update its scoring progress instead of freezing for
        # one large forward pass. The numerical result is identical to one
        # call over all sampled Flows.
        chunks = []
        chunk_size = 2
        for begin in range(0, len(flows), chunk_size):
            end = min(begin + chunk_size, len(flows))
            chunks.append(
                predict_batch(
                    self.model,
                    self.device,
                    self.points.astype(np.float32),
                    self.normals.astype(np.float32),
                    flows[begin:end],
                    self.selection_mask,
                    self.geometry_points,
                    self.ring_offset,
                    self.moment_per_mass,
                )[0]
            )
            if progress is not None:
                progress(int(sample_indices[end - 1]) + 1, source_count)
        sampled = np.concatenate(chunks, axis=0)
        values = np.empty((source_count, len(self.points)), dtype=np.float32)
        for candidate in range(len(self.points)):
            values[:, candidate] = np.interp(
                np.arange(source_count), sample_indices, sampled[:, candidate]
            )
        return values

    score_batch.supports_progress = True

    def goal_reached(self, pose):
        return bool(self.coverage_for_pose(pose) >= self.env.success_threshold)

    def coverage_for_pose(self, pose):
        pose = np.asarray(pose, dtype=np.float64)
        current = Polygon(
            [placed_points(ring, pose) for ring in self.rings_local][0],
            [placed_points(ring, pose) for ring in self.rings_local[1:]],
        )
        target = Polygon(
            [placed_points(ring, self.goal) for ring in self.rings_local][0],
            [placed_points(ring, self.goal) for ring in self.rings_local[1:]],
        )
        if target.area <= 0:
            return 0.0
        return float(np.clip(current.intersection(target).area / target.area, 0.0, 1.0))

    def coverage(self):
        return float(self.env.coverage())

    def force_config(self, args):
        return DirectForceConfig(
            mode=args.force_mode,
            point_speed_pixels_per_second=float(args.force_speed_pixels),
            minimum_speed_pixels_per_second=float(args.force_min_speed_pixels),
            maximum_force=float(args.force_max_force),
            stall_patience=int(args.force_stall_patience),
        )


def main() -> int:
    args = parse_args()
    if args.world_size <= 0 or args.flow_step <= 0 or args.flow_angle_deg <= 0:
        raise SystemExit("world-size, flow-step and flow-angle-deg must be positive")
    if args.max_replans <= 0 or args.max_steps_per_flow <= 0:
        raise SystemExit("max-replans and max-steps-per-flow must be positive")
    if args.force_speed_pixels <= 0 or args.force_min_speed_pixels < 0:
        raise SystemExit("force speeds must be nonnegative, with force-speed-pixels positive")
    if args.force_max_force <= 0 or args.force_stall_patience <= 0:
        raise SystemExit("force-max-force and force-stall-patience must be positive")
    if args.model_score_stride <= 0:
        raise SystemExit("model-score-stride must be positive")
    if not np.isfinite(args.trajectory_tolerance_pixels) or args.trajectory_tolerance_pixels <= 0:
        raise SystemExit("trajectory-tolerance-pixels must be positive and finite")
    if not np.isfinite(args.push_safety_margin) or args.push_safety_margin < 0:
        raise SystemExit("push-safety-margin must be finite and nonnegative")
    if args.auto_record:
        args.auto = True
        if args.video is None:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            args.video = Path("outputs") / f"pushany_{args.shape}_seed{args.seed}_{stamp}.mp4"
    if args.video_fps is None:
        args.video_fps = 60 if args.auto_record else 10
    if args.video_fps < 1:
        raise SystemExit("--video-fps must be positive")
    if args.headless and not (args.auto or args.once):
        args.once = True
    device = choose_device(args.device)
    points, normals, candidate_mask, geometry_points, ring_offset, moment_per_mass, asset = load_shape_data(
        args.shape, args.training_root
    )
    model, epoch = load_model(args.checkpoint, device)
    start = np.array([args.world_size / 2.0, args.world_size / 2.0, 0.0], dtype=np.float64)
    if args.goal_distance_min <= 0 or args.goal_distance_max < args.goal_distance_min:
        raise SystemExit("goal-distance range is invalid")
    if args.goal_angle_max_deg < 0 or not np.isfinite(args.goal_angle_max_deg):
        raise SystemExit("goal-angle-max-deg must be nonnegative and finite")
    goal = seeded_goal(
        asset,
        start,
        args.seed,
        args.world_size,
        args.goal_distance_min,
        args.goal_distance_max,
        math.radians(args.goal_angle_max_deg),
    )
    # Keep the training asset's inertial parameter even if the collision mesh
    # came from a separately serialized ShapeAsset.
    env_class = (
        PushAnyTrajectoryPusherEnv
        if args.push_backend == "pusher"
        else PushAnyDirectForceEnv
    )
    env_kwargs = dict(
        obs_type="state",
        render_mode=None,
        world_size=args.world_size,
        object_pose=start,
        tool_pose=[64.0, 64.0, 0.0],
        goal_pose=goal,
        dt=DEFAULT_DT,
        control_hz=DEFAULT_CONTROL_HZ,
        damping=0.0,
    )
    if args.push_backend == "pusher":
        env_kwargs["safety_margin"] = float(args.push_safety_margin)
    env = env_class(asset, **env_kwargs)
    env.block.moment = float(moment_per_mass[0]) * float(env.block.mass)
    env.reset(
        seed=args.seed,
        options={"object_pose": start, "goal_pose": goal, "tool_pose": [64.0, 64.0, 0.0]},
    )
    shared_force_config = DirectForceConfig(
        mode=args.force_mode,
        point_speed_pixels_per_second=float(args.force_speed_pixels),
        minimum_speed_pixels_per_second=float(args.force_min_speed_pixels),
        maximum_force=float(args.force_max_force),
        stall_patience=int(args.force_stall_patience),
    )
    shared_controller = NormalPushPlanner(
        env,
        points.astype(np.float64),
        normals.astype(np.float64),
        shared_force_config,
        tolerance=float(args.trajectory_tolerance_pixels),
        # Keep rollout selection at 15 px while allowing a one-pixel
        # numerical/physical tracking margin during execution, matching the
        # PushT trajectory controller.
        execution_tolerance=float(args.trajectory_tolerance_pixels) + 1.0,
        reachability_mask=candidate_mask,
        model_flow_builder=lambda planner, vertices: build_pushany_model_flows(
            planner,
            vertices,
        ),
    )
    # Keep one physical contact throughout a planned window whenever that
    # contact can still advance along the reference. A new point is selected
    # only when the locked contact becomes infeasible, which prevents every
    # fine Flow boundary from becoming an actuator switch.
    shared_controller.lock_contact_within_plan = True
    shared_adapter = PushAnyViewerAdapter(
        env=env,
        model=model,
        device=device,
        points=points,
        normals=normals,
        candidate_mask=candidate_mask,
        geometry_points=geometry_points,
        ring_offset=ring_offset,
        moment_per_mass=moment_per_mass,
        asset=asset,
        controller=shared_controller,
        goal=goal,
        start=start,
        epoch=epoch,
        args=args,
    )
    # All PushAny modes use the same PushT trajectory controller and viewer.
    run_shared_trajectory_viewer(shared_adapter, args)
    if args.video is not None:
        print(f"Video saved to {args.video}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
