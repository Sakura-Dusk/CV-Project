"""Gymnasium interfaces for analytic assets with a finite-radius Pymunk pusher."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Mapping

from gymnasium import Env, spaces
import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon

from pushany_bank import (
    DEFAULT_POSE, PHASE_APPROACH, PHASE_PUSH, PrimitiveConfig, Rollout,
)
from pushany_env import PushAnyContactEnv, _as_pose, _rotation, pygame, pymunk

ACTION_VERSION = "analytic_mesh_disk_push_v2"
PHASE_TRANSFER = 3
DEFAULT_N_MAX = 512


def _load_asset(asset):
    if isinstance(asset, (str, Path)):
        from .analytic_geometry import load_asset
        return load_asset(asset)
    return asset


class AnalyticRawEnv(PushAnyContactEnv):
    """Continuous world-space pusher control with the asset's collision mesh."""

    def __init__(self, shape_asset, *, show_mesh=False, **kwargs):
        self.show_mesh = bool(show_mesh)
        super().__init__(_load_asset(shape_asset), **kwargs)

    @staticmethod
    def _validate_shape_asset(shape_asset):
        from .analytic_geometry import AnalyticAsset
        if not isinstance(shape_asset, AnalyticAsset):
            raise TypeError("shape_asset must be an AnalyticAsset or its directory")

    def _candidate_observation_size(self):
        return 2 * len(self.shape_asset.points_local)

    def reset(self, *, seed=None, options=None):
        # Reset the collision solver's cached contacts as well as body poses.
        if self.state_history:
            self._setup()
        return super().reset(seed=seed, options=options)

    def boundary_points_world(self):
        base = self.shape_asset.candidates.corner_id < 0
        return self.candidate_points_world()[base]

    def _get_info(self):
        info = super()._get_info()
        info.update(shape_mesh_hash=self.shape_asset.mesh_hash, action_version=ACTION_VERSION)
        return info

    def _draw(self):
        size = int(self.world_size)
        surface = pygame.Surface((size, size))
        surface.fill(pygame.Color("white"))
        goal_color, material_color, edge_color = "#e8f2de", "#a4cfd0", "#41717a"
        current = self.current_pose()
        turn = _rotation(current[2])
        self._draw_polygon(surface, self._polygon_at(self.goal_pose), goal_color)
        self._draw_polygon(surface, self._polygon_at(current), material_color)
        if self.show_mesh:
            for part in self.shape_asset.convex_parts:
                pixels = [pymunk.pygame_util.to_pygame(tuple(p), surface)
                          for p in part @ turn.T + current[:2]]
                pygame.draw.lines(surface, edge_color, True, pixels, 1)
        for ring in self.shape_asset.rings:
            pixels = [pymunk.pygame_util.to_pygame(tuple(p), surface)
                      for p in ring @ turn.T + current[:2]]
            pygame.draw.lines(surface, edge_color, True, pixels, 1)
        tool_pixel = pymunk.pygame_util.to_pygame(tuple(self.agent.position), surface)
        radius = max(1, int(round(self.agent_shape.radius)))
        pygame.draw.circle(surface, "#edb85f", tool_pixel, radius)
        pygame.draw.circle(surface, "#9d6522", tool_pixel, radius, 1)
        return surface


@dataclass(frozen=True)
class ToolActionPlan:
    action_mask: np.ndarray
    reasons: np.ndarray
    precontact_centers_local: np.ndarray
    mesh_contacts_local: np.ndarray
    approach_travel: np.ndarray
    mesh_hash: str
    sampling_hash: str
    tool_geometry: tuple[float, float]
    tool_start_local: tuple[float, float] | None
    primitive: PrimitiveConfig


class _MeshBoundary:
    """Projection and exact disk sweeps against finite polygon edges."""

    def __init__(self, asset):
        self.asset = asset
        self.starts = np.concatenate(asset.rings)
        self.ends = np.concatenate([np.roll(ring, -1, axis=0) for ring in asset.rings])
        vectors = self.ends - self.starts
        self.lengths = np.linalg.norm(vectors, axis=1)
        self.units = vectors / self.lengths[:, None]
        self.left = np.column_stack((-self.units[:, 1], self.units[:, 0]))
        self.offsets = np.r_[0, np.cumsum([len(r) for r in asset.rings])]
        self.rings = np.repeat(np.arange(len(asset.rings)), np.diff(self.offsets))
        self.edges = np.arange(len(self.starts)) - self.offsets[self.rings]
        self.ring_lengths = np.array([self.lengths[a:b].sum()
                                      for a, b in zip(self.offsets, self.offsets[1:])])
        self.arc_starts = np.concatenate(
            [np.r_[0., np.cumsum(self.lengths[a:b - 1])] for a, b in zip(self.offsets, self.offsets[1:])]
        )

    def project(self, p, ring=None):
        sl = slice(None) if ring is None else slice(self.offsets[ring], self.offsets[ring + 1])
        fractions = np.clip(np.einsum("ij,ij->i", p - self.starts[sl], self.units[sl]),
                            0., self.lengths[sl])
        points = self.starts[sl] + fractions[:, None] * self.units[sl]
        distances = np.linalg.norm(points - p, axis=1)
        local = int(np.argmin(distances))
        index = local if ring is None else int(self.offsets[ring] + local)
        return index, points[local], float(distances[local]), float(fractions[local])

    def coordinate(self, index, length):
        ring, edge = int(self.rings[index]), int(self.edges[index])
        primitive, t0, t1 = self.asset.mesh_spans[ring][edge]
        return dict(ring_id=ring, edge_id=edge, primitive_id=int(primitive),
                    parameter=float(t0 + (t1 - t0) * length / self.lengths[index]),
                    mesh_arc=float(self.arc_starts[index] + length))

    def arc_distance(self, coord_a, coord_b):
        if coord_a["ring_id"] != coord_b["ring_id"]:
            return math.inf
        length = self.ring_lengths[coord_a["ring_id"]]
        delta = abs(coord_a["mesh_arc"] - coord_b["mesh_arc"])
        return min(delta, max(0., length - delta))

    def first_hit(self, pre, normal, radius, limit):
        offsets = pre - self.starts
        denom = self.left @ normal
        lateral = np.einsum("ij,ij->i", offsets, self.left)
        along = np.einsum("ij,ij->i", offsets, self.units)
        rate = self.units @ normal
        times = []
        for side in (-1, 1):
            vals = np.divide(lateral - side * radius, denom,
                             out=np.full_like(denom, np.inf), where=np.abs(denom) > 1.e-12)
            with np.errstate(invalid="ignore"):
                shift = along - vals * rate
            valid = (vals >= 0) & (vals <= limit) & (shift >= 0) & (shift <= self.lengths)
            times.append(float(np.min(vals[valid], initial=math.inf)))
        along_ray = offsets @ normal
        cross_ray = offsets - along_ray[:, None] * normal
        square = radius * radius - np.einsum("ij,ij->i", cross_ray, cross_ray)
        vals = along_ray - np.sqrt(np.maximum(0., square))
        valid = (square >= 0.) & (vals >= 0.) & (vals <= limit)
        times.append(float(np.min(vals[valid], initial=math.inf)))
        earliest = min(times)
        if not math.isfinite(earliest):
            return None
        index, pt, _, fraction = self.project(pre - earliest * normal)
        return earliest, index, pt, self.coordinate(index, fraction)


def _point(value, name):
    p = np.asarray(value, dtype=float)
    if p.shape != (2,) or not np.isfinite(p).all():
        raise ValueError(f"{name} must be a finite pair")
    return p


def _action_id(candidate, count):
    if (isinstance(candidate, (bool, np.bool_)) or not isinstance(candidate, (int, np.integer))
            or not 0 <= candidate < count):
        raise ValueError(f"candidate_id must be an integer in [0, {count})")
    return int(candidate)


def prepare_tool_actions(asset, *, tool_start_local=None, primitive=None):
    """Screen a straight approach for a radius-r disk against the collision mesh.

    Without a tool start, deploy at a verified exterior precontact pose. A
    supplied start also requires a clear straight transfer to that pose.
    Local screening does not guarantee an actual Pymunk contact response.
    """
    asset = _load_asset(asset)
    primitive = _primitive_config(primitive)
    boundary = _MeshBoundary(asset)
    polygon = asset.polygon
    radius, gap = asset.config.pusher_radius, asset.config.precontact_gap
    tol = max(1e-8, asset.config.length_scale * 1.e-10)
    quad_segs = 64
    expanded_radius = radius / math.cos(math.pi / (4 * quad_segs)) + tol
    outside_outline = Polygon(polygon.buffer(expanded_radius, quad_segs=quad_segs).exterior)
    start = None if tool_start_local is None else _point(tool_start_local, "tool_start_local")
    if start is not None:
        start_point = Point(start)
        start_in_collision = polygon.distance(start_point) <= radius + tol
        start_is_exterior = not outside_outline.covers(start_point)
    points, normals = asset.points_local, asset.normals_local
    pre = points + (radius + gap) * normals
    # Chipmunk 7 can report a spurious deep overlap for a disk exactly
    # collinear with a triangle edge extension. At a convex fan endpoint,
    # move the approach line a sub-pixel distance onto the corresponding
    # face. Check this adjusted trajectory below, keeping the original
    # analytic candidate and push direction for all comparisons.
    candidates = asset.candidates
    convex = candidates.corner_type == "convex"
    first = convex & (candidates.direction_id == 0)
    last = convex & np.r_[candidates.corner_id[:-1] != candidates.corner_id[1:], True]
    tangent = np.column_stack((-normals[:, 1], normals[:, 0]))
    inset = min(1.e-4, radius * 1.e-5, gap * 1.e-4, primitive.contact_tolerance * 1.e-3)
    pre[first] -= inset * tangent[first]
    pre[last] += inset * tangent[last]
    predicted = np.full_like(points, np.nan, dtype=float)
    travel = np.full(len(points), np.nan)
    reasons = np.full(len(points), "ok", dtype="<U40")
    match_tol = primitive.contact_tolerance + asset.config.mesh_error
    amount = radius + gap
    for i, (pt, normal, approach) in enumerate(zip(points, normals, pre)):
        if asset.candidates.ring_id[i] != 0:
            reasons[i] = "enclosed_hole"
            continue
        approach_point = Point(approach)
        if polygon.distance(approach_point) <= radius + tol:
            reasons[i] = "precontact_overlap"
            continue
        if outside_outline.covers(approach_point):
            reasons[i] = "enclosed_free_space"
            continue
        if start is not None:
            if start_in_collision or not start_is_exterior:
                reasons[i] = "tool_start_not_exterior"
                continue
            if np.linalg.norm(start - approach) > tol and polygon.distance(LineString(
                    (start, approach))) <= radius + tol:
                reasons[i] = "transfer_blocked"
                continue
        hit = boundary.first_hit(approach, normal, radius, amount)
        if hit is None:
            reasons[i] = "no_mesh_contact"
            continue
        distance, _, mesh_point, mesh_coord = hit
        index, _, _, fraction = boundary.project(pt, ring=0)
        desired = boundary.coordinate(index, fraction)
        if (np.linalg.norm(mesh_point - pt) > match_tol
                or boundary.arc_distance(mesh_coord, desired) > 2. * match_tol):
            reasons[i] = "first_mesh_contact_elsewhere"
            continue
        if distance >= primitive.approach_speed * primitive.dt * primitive.approach_max_substeps:
            reasons[i] = "approach_window_too_short"
            continue
        predicted[i], travel[i] = mesh_point, distance
    action_mask = reasons == "ok"
    for array in (action_mask, reasons, pre, predicted, travel):
        array.setflags(write=False)
    return ToolActionPlan(action_mask, reasons, pre, predicted, travel, asset.mesh_hash, asset.sampling_hash,
                          (radius, gap), None if start is None else tuple(start), primitive)


def _first_contact_status(boundary, contact_events, pose, point, normal, ring, config, primitive):
    """Map contacts to boundary neighborhoods, keeping all original events."""
    rot = _rotation(pose[2])
    i, _, _, frac = boundary.project(point, ring)
    desired = boundary.coordinate(i, frac)
    position_tol = primitive.contact_tolerance + config.mesh_error
    angle_tol = min(75., max(20., 3. * config.mesh_angle_degrees))
    normals = []
    hits = []
    for event in contact_events:
        local = (event.object_point - pose[:2]) @ rot
        measured_normal = event.normal_object_to_tool @ rot
        index, _, residual, fraction = boundary.project(local)
        coord = boundary.coordinate(index, fraction)
        normals.append(measured_normal)
        hits.append(dict(**coord,
                         point_local=local.tolist(),
                         normal_local=measured_normal.tolist(),
                         mesh_distance_px=residual,
                         position_error_px=float(np.linalg.norm(local - point)),
                         arc_error_px=boundary.arc_distance(coord, desired),
                         normal_error_deg=float(np.degrees(np.arccos(np.clip(measured_normal @ normal, -1., 1.))))))
    if len(hits) > 1:
        points = np.asarray([h["point_local"] for h in hits])
        separation = np.max(np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2))
        normal_alignment = np.min(np.asarray(normals) @ np.asarray(normals).T)
        arc_separation = max(boundary.arc_distance(a, b) for a in hits for b in hits)
        # An adjacent convex part can produce duplicate manifold points. Only
        # group nearby compatible ones in this diagnostic, leaving impulses intact.
        if (separation > 2. * position_tol or arc_separation > 2. * position_tol
                or normal_alignment < math.cos(math.radians(angle_tol))
                or len({h["ring_id"] for h in hits}) > 1):
            return "initial_multi_contact", hits
    if any(h["position_error_px"] > position_tol or h["arc_error_px"] > 2. * position_tol
           or h["mesh_distance_px"] > position_tol or h["normal_error_deg"] > angle_tol
           for h in hits):
        return "contact_mismatch", hits
    return "ok", hits


def _primitive_config(primitive):
    if isinstance(primitive, Mapping):
        return PrimitiveConfig(**primitive)
    if primitive is None or isinstance(primitive, PrimitiveConfig):
        return primitive or PrimitiveConfig()
    raise TypeError("primitive must be PrimitiveConfig, a mapping or None")


def rollout_tool_action(asset, candidate_id, *, object_pose=DEFAULT_POSE, primitive=None,
                        seed=None, tool_start_local=None, plan=None):
    """Execute one proposal with the real disk. Results include unmerged contacts."""
    asset = _load_asset(asset)
    candidate_id = _action_id(candidate_id, len(asset.points_local))
    settings = _primitive_config(primitive)
    pose = _as_pose(object_pose, "object_pose")
    tool_start_local = None if tool_start_local is None else _point(tool_start_local, "tool_start_local")
    start_key = None if tool_start_local is None else tuple(tool_start_local)
    if plan is None:
        plan = prepare_tool_actions(asset, tool_start_local=tool_start_local, primitive=settings)
    elif (not isinstance(plan, ToolActionPlan) or plan.mesh_hash != asset.mesh_hash
          or plan.sampling_hash != asset.sampling_hash or plan.primitive != settings
          or plan.tool_geometry != (asset.config.pusher_radius, asset.config.precontact_gap)
          or plan.tool_start_local != start_key):
        raise ValueError("Action plan differs from asset, pusher start or primitive configuration")
    transform = _rotation(pose[2])
    normal = transform @ asset.normals_local[candidate_id]
    pre = transform @ plan.precontact_centers_local[candidate_id] + pose[:2]
    start = pre if tool_start_local is None else transform @ tool_start_local + pose[:2]
    meta = dict(version=ACTION_VERSION, candidate_id=candidate_id,
                predicted_reachable=bool(plan.action_mask[candidate_id]), geometry_hash=asset.geometry_hash,
                mesh_hash=asset.mesh_hash, sampling_hash=asset.sampling_hash,
                primitive=asdict(settings), tool_start_local=start_key,
                tool_deployment="verified_exterior_precontact" if tool_start_local is None else "straight_transfer")
    if not plan.action_mask[candidate_id]:
        state = np.r_[start, 0., 0., 0., 0., pose, 0., 0., 0.][None]
        meta.update(status=str(plan.reasons[candidate_id]), numeric_valid=True, contact_success=False,
                    initial_object_pose=pose.tolist(), end_object_pose=pose.tolist(),
                    first_contact_substep=None, first_contacts=[])
        return Rollout(dict(states=state, time=np.array([0.]), contact_object_points=np.empty((0, 2)),
                            phase=np.empty(0, dtype=np.int8), pd_targets=np.empty((0, 2))), meta)

    boundary = _MeshBoundary(asset)
    env = AnalyticRawEnv(asset, object_pose=pose, tool_pose=np.r_[start, 0.],
                         dt=settings.dt, control_hz=settings.control_hz, k_p=settings.k_p, k_v=settings.k_v)
    event_list, states, targets, phases = [], [], [], []

    def advance(target, phase):
        before = len(env.contact_events)
        env._step_substep(target)
        states.append(env._full_state().copy())
        targets.append(np.asarray(target).copy())
        phases.append(phase)
        current = env.contact_events[before:]
        event_list.extend(current)
        return np.isfinite(states[-1]).all(), current

    try:
        status = "ok"
        first_substep = None
        first_contacts = []
        first_center = None
        try:
            env.reset(seed=seed)
        except ValueError as exc:
            if str(exc) != "工具初始位置与物体重叠":
                raise
            status = "initial_overlap"
        states.append(env._full_state().copy())
        if status == "ok" and tool_start_local is not None:
            status = "transfer_timeout"
            threshold = min(0.05, asset.config.precontact_gap * 0.1)
            for _ in range(math.ceil(4.0 / settings.dt)):
                if np.linalg.norm(np.asarray(env.agent.position) - pre) <= threshold and np.linalg.norm(
                        env.agent.velocity) <= 0.1:
                    status = "ok"
                    break
                finite, events = advance(pre, PHASE_TRANSFER)
                if not finite or events:
                    status = "nonfinite_state" if not finite else "transfer_contact"
                    break
        if status == "ok":
            status = "no_contact_timeout"
            for step in range(settings.approach_max_substeps):
                cycle = step // settings.target_substeps + 1
                target = pre - normal * settings.approach_speed * settings.dt * settings.target_substeps * cycle
                finite, events = advance(target, PHASE_APPROACH)
                if not finite:
                    status = "nonfinite_state"
                    break
                if events:
                    first_substep = len(phases)
                    first_center = np.asarray(env.agent.position).copy()
                    status, first_contacts = _first_contact_status(
                        boundary, events, env.current_pose(), asset.points_local[candidate_id],
                        asset.normals_local[candidate_id], int(asset.candidates.ring_id[candidate_id]),
                        asset.config, settings)
                    break
        if status == "ok":
            for k in range(1, settings.push_targets + 1):
                target = first_center - normal * (k / settings.push_targets) * settings.push_distance
                for _ in range(settings.target_substeps):
                    finite, _ = advance(target, PHASE_PUSH)
                    if not finite:
                        status = "nonfinite_state"
                        break
                if status != "ok":
                    break
            if status == "ok" and len(phases) - event_list[-1].substep > settings.detach_substeps:
                status = "early_detach"
        min_distance = min((entry.distance for entry in event_list), default=0.)
        numeric = bool(np.isfinite(states).all() and np.isfinite(min_distance))
        if not numeric:
            status = "nonfinite_state"
        elif min_distance < -settings.max_penetration:
            numeric = False
            status = "excessive_penetration"
        for item in first_contacts:
            if not math.isfinite(item["arc_error_px"]):
                item["arc_error_px"] = None
        meta.update(status=status, numeric_valid=numeric,
                    contact_success=bool(first_substep is not None and status in ("ok", "early_detach")),
                    first_contact_substep=first_substep, first_contacts=first_contacts,
                    first_contact_time=None if first_substep is None else first_substep * settings.dt,
                    first_contact_event_count=len(first_contacts), event_count=len(event_list),
                    predicted_contact_local=plan.mesh_contacts_local[candidate_id].tolist(),
                    predicted_approach_travel_px=float(plan.approach_travel[candidate_id]),
                    precontact_center_local=plan.precontact_centers_local[candidate_id].tolist(),
                    min_contact_distance_px=float(min_distance) if numeric else None,
                    initial_object_pose=pose.tolist(),
                    end_object_pose=states[-1][6:9].tolist() if np.isfinite(states[-1][6:9]).all() else None,
                    tool_radius_px=asset.config.pusher_radius, dt=settings.dt)
        arrays = dict(states=np.asarray(states), time=np.arange(len(states)) * settings.dt,
                      phase=np.asarray(phases, dtype=np.int8),
                      pd_targets=np.asarray(targets).reshape(-1, 2),
                      contact_object_points=np.asarray([e.object_point for e in event_list]).reshape(-1, 2),
                      contact_tool_points=np.asarray([e.tool_point for e in event_list]).reshape(-1, 2),
                      contact_normals=np.asarray([e.normal_object_to_tool for e in event_list]).reshape(-1, 2),
                      contact_distances=np.asarray([e.distance for e in event_list]),
                      contact_impulses=np.asarray([e.impulse_on_object for e in event_list]).reshape(-1, 2),
                      contact_substep=np.asarray([e.substep for e in event_list], dtype=np.int32),
                      contact_event_id=np.asarray([e.contact_event_id for e in event_list], dtype=np.int32),
                      contact_object_shape_id=np.asarray([e.object_shape_id for e in event_list], dtype=np.int32))
        return Rollout(arrays, meta)
    finally:
        env.close()


def save_tool_rollout(rollout, directory):
    """Save a single real-tool response and its diagnostics to a new directory."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(directory / "trajectory.npz", **rollout.arrays)
    (directory / "rollout.json").write_text(
        json.dumps(rollout.metadata, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    return directory


def _placed_polygon(polygon, pose):
    return affinity.translate(affinity.rotate(polygon, float(pose[2]), origin=(0, 0), use_radians=True),
                              xoff=float(pose[0]), yoff=float(pose[1]))


class AnalyticActionEnv(Env):
    """Choose one padded candidate ID to execute one real tool response."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(self, shape_asset, *, n_max=DEFAULT_N_MAX, primitive=None,
                 object_pose=DEFAULT_POSE, goal_pose=None, tool_start_local=None, render_mode=None):
        if render_mode not in (None, "rgb_array"):
            raise ValueError("render_mode must be None or rgb_array")
        self.render_mode = render_mode
        self.shape_asset = _load_asset(shape_asset)
        AnalyticRawEnv._validate_shape_asset(self.shape_asset)
        count = len(self.shape_asset.points_local)
        if isinstance(n_max, bool) or not isinstance(n_max, int) or n_max < count:
            raise ValueError(f"n_max must accommodate all {count} candidates")
        self.n_max = n_max
        self.configured_object = _as_pose(object_pose, "object_pose")
        self.configured_goal = None if goal_pose is None else _as_pose(goal_pose, "goal_pose")
        self.configured_start = None if tool_start_local is None else _point(tool_start_local, "tool_start_local")
        self.primitive = _primitive_config(primitive)
        self.action_space = spaces.Discrete(n_max)
        self.observation_space = spaces.Dict({
            "points_local": spaces.Box(-np.inf, np.inf, (n_max, 2), np.float32),
            "normals_local": spaces.Box(-1., 1., (n_max, 2), np.float32),
            "flow_ref": spaces.Box(-np.inf, np.inf, (n_max, 2), np.float32),
            "candidate_mask": spaces.MultiBinary(n_max),
            "action_mask": spaces.MultiBinary(n_max),
        })
        self._done = True
        self._plan = None
        self.last_rollout = None
        self._render_env = None

    def _observation(self):
        return {name: val.copy() for name, val in self._obs.items()}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        self.object_pose = _as_pose(options.get("object_pose", self.configured_object), "object_pose")
        goal = options.get("goal_pose", self.configured_goal)
        self.goal_pose = self.object_pose.copy() if goal is None else _as_pose(goal, "goal_pose")
        start = options.get("tool_start_local", self.configured_start)
        self.tool_start_local = None if start is None else _point(start, "tool_start_local")
        self._plan = prepare_tool_actions(self.shape_asset, tool_start_local=self.tool_start_local,
                                          primitive=self.primitive)
        points = self.shape_asset.points_local
        normals = self.shape_asset.normals_local
        flow = (
            points @ _rotation(self.goal_pose[2] - self.object_pose[2]).T - points
            + (self.goal_pose[:2] - self.object_pose[:2]) @ _rotation(self.object_pose[2])
        )
        count = len(points)
        self._obs = dict(points_local=np.zeros((self.n_max, 2), dtype=np.float32),
                         normals_local=np.zeros((self.n_max, 2), dtype=np.float32),
                         flow_ref=np.zeros((self.n_max, 2), dtype=np.float32),
                         candidate_mask=np.zeros(self.n_max, dtype=np.int8),
                         action_mask=np.zeros(self.n_max, dtype=np.int8))
        self._obs["points_local"][:count] = points / self.shape_asset.config.length_scale
        self._obs["normals_local"][:count] = normals
        self._obs["flow_ref"][:count] = flow / self.shape_asset.config.length_scale
        self._obs["candidate_mask"][:count] = 1
        self._obs["action_mask"][:count] = self._plan.action_mask
        self.last_rollout, self._done = None, False
        if self._render_env is not None:
            self._render_env.close()
            self._render_env = None
        info = dict(n_valid=count, n_max=self.n_max, n_reachable=int(self._plan.action_mask.sum()),
                    action_reasons=tuple(self._plan.reasons.tolist()) + ("padding",) * (self.n_max - count),
                    geometry_hash=self.shape_asset.geometry_hash, mesh_hash=self.shape_asset.mesh_hash)
        return self._observation(), info

    def step(self, action):
        if self._done:
            raise RuntimeError("Call reset() before choosing another candidate")
        action = _action_id(action, self.n_max)
        self._done = True
        if not self._obs["candidate_mask"][action]:
            return self._observation(), 0., True, False, dict(status="padding", candidate_id=action)
        self.last_rollout = rollout_tool_action(self.shape_asset, action, object_pose=self.object_pose,
                                                primitive=self.primitive, tool_start_local=self.tool_start_local,
                                                plan=self._plan)
        info = dict(self.last_rollout.metadata)
        reward = 0.
        if info["predicted_reachable"] and info["numeric_valid"]:
            reference = self.shape_asset.reference_polygon
            target = _placed_polygon(reference, self.goal_pose)
            coverage = np.asarray([_placed_polygon(reference, pose).intersection(target).area / target.area
                                   for pose in self.last_rollout.arrays["states"][:, 6:9]])
            coverage = np.clip(coverage, 0., 1.)
            info.update(coverage_initial=float(coverage[0]), coverage_max=float(coverage.max()),
                        coverage_end=float(coverage[-1]), coverage_geometry="analytic_reference")
            reward = info["coverage_max"]
        return self._observation(), reward, True, False, info

    def render(self):
        if self.render_mode is None or self._plan is None:
            return None
        if self._render_env is None:
            exterior_x = self.shape_asset.polygon.bounds[0] - 4. * self.shape_asset.config.pusher_radius
            start = self.tool_start_local if self.tool_start_local is not None else (exterior_x, 0.)
            start_world = _rotation(self.object_pose[2]) @ start + self.object_pose[:2]
            self._render_env = AnalyticRawEnv(self.shape_asset, object_pose=self.object_pose, show_mesh=True,
                                             tool_pose=np.r_[start_world, 0.], goal_pose=self.goal_pose,
                                             render_mode=self.render_mode)
        if (self.last_rollout is not None and self.last_rollout.metadata["numeric_valid"]
                and self.last_rollout.metadata["predicted_reachable"]):
            state = self.last_rollout.arrays["states"][-1]
            self._render_env.agent.position, self._render_env.agent.angle = tuple(state[:2]), float(state[2])
            self._render_env.block.position, self._render_env.block.angle = tuple(state[6:8]), float(state[8])
        return self._render_env.render()

    def close(self):
        if self._render_env is not None:
            self._render_env.close()
            self._render_env = None
