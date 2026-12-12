"""Adapters between gym-pusht and the Receding-Horizon Pushing interface.

The official Receding-Horizon Pushing predictor consumes a 3D object point
cloud and a 7D relative pose target. This module keeps PushT in its native 2D
physics while exposing that interface through a thin z=0 embedding.
"""

from __future__ import annotations

import importlib
import heapq
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pygame
import pymunk
from gymnasium import spaces
from gym_pusht.envs import PushTEnv


def wrap_angle(angle: float) -> float:
    return float((angle + np.pi) % (2 * np.pi) - np.pi)


def rotation_2d(angle: float) -> np.ndarray:
    cosine = np.cos(angle)
    sine = np.sin(angle)
    return np.array([[cosine, -sine], [sine, cosine]], dtype=np.float32)


@dataclass
class BoundaryFace:
    """One counter-clockwise polygon edge in the object's local frame."""

    index: int
    start: np.ndarray
    end: np.ndarray
    length: float
    arc_start: float
    arc_end: float
    tangent: np.ndarray
    outward_normal: np.ndarray


@dataclass
class TeeContact:
    """The active T-block face and a contact expressed in both frames."""

    face: BoundaryFace
    point_local: np.ndarray
    normal_local: np.ndarray
    tangent_local: np.ndarray
    point_world: np.ndarray
    normal_world: np.ndarray
    tangent_world: np.ndarray
    arc_length: float
    distance: float
    is_corner: bool
    corner_index: int | None


def tee_outline_local(scale: float = 30.0, length: float = 4.0) -> np.ndarray:
    """Return the outer boundary induced by ``PushTEnv.add_tee``.

    The gym environment creates a horizontal bar with dimensions
    ``length * scale`` by ``scale`` and a vertical stem with width ``scale``.
    The returned vertices are counter-clockwise and omit the internal seam
    between the two Pymunk polygons.
    """

    half_bar = length * scale / 2.0
    half_stem = scale / 2.0
    bar_top = scale
    stem_top = length * scale
    return np.array(
        [
            [-half_bar, 0.0],
            [half_bar, 0.0],
            [half_bar, bar_top],
            [half_stem, bar_top],
            [half_stem, stem_top],
            [-half_stem, stem_top],
            [-half_stem, bar_top],
            [-half_bar, bar_top],
        ],
        dtype=np.float32,
    )


def tee_center_of_gravity_local(
    scale: float = 30.0,
    length: float = 4.0,
) -> np.ndarray:
    """Return the COG convention used by ``PushTEnv.add_tee``.

    ``add_tee`` assigns the body COG to the arithmetic mean of the two
    rectangle shape COGs. This is distinct from the area-weighted centroid of
    the union and is the convention used by the simulator body.
    """

    horizontal_bar_cog = np.array([0.0, scale / 2.0], dtype=np.float32)
    vertical_stem_cog = np.array(
        [0.0, (scale + length * scale) / 2.0],
        dtype=np.float32,
    )
    return (horizontal_bar_cog + vertical_stem_cog) / 2.0


def _boundary_faces(vertices: np.ndarray) -> list[BoundaryFace]:
    vertices = np.asarray(vertices, dtype=np.float32)
    next_vertices = np.roll(vertices, -1, axis=0)
    edges = next_vertices - vertices
    lengths = np.linalg.norm(edges, axis=1)
    if np.any(lengths <= 1e-8):
        raise ValueError("Polygon boundary contains a zero-length edge")

    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    faces: list[BoundaryFace] = []
    for index, (start, end, edge, length) in enumerate(
        zip(vertices, next_vertices, edges, lengths)
    ):
        tangent = edge / length
        faces.append(
            BoundaryFace(
                index=index,
                start=start.copy(),
                end=end.copy(),
                length=float(length),
                arc_start=float(cumulative[index]),
                arc_end=float(cumulative[index + 1]),
                tangent=tangent.astype(np.float32),
                outward_normal=np.array(
                    [tangent[1], -tangent[0]],
                    dtype=np.float32,
                ),
            )
        )
    return faces


def _sample_polygon_boundary(
    vertices: np.ndarray,
    count: int,
    centroid: np.ndarray | None = None,
    corner_tolerance: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample points and outward normals on a counter-clockwise polygon."""

    vertices = np.asarray(vertices, dtype=np.float32)
    faces = _boundary_faces(vertices)
    perimeter = float(faces[-1].arc_end)
    distances = np.arange(count, dtype=np.float32) * perimeter / count

    points = np.empty((count, 2), dtype=np.float32)
    normals = np.empty((count, 2), dtype=np.float32)

    for index, distance in enumerate(distances):
        face_index = int(
            np.searchsorted(
                np.array([face.arc_end for face in faces]),
                distance,
                side="right",
            )
        )
        face_index = min(face_index, len(faces) - 1)
        face = faces[face_index]
        fraction = (distance - face.arc_start) / face.length
        points[index] = face.start + fraction * face.tangent * face.length
        normals[index] = face.outward_normal

        if centroid is not None:
            vertex_distances = np.linalg.norm(vertices - points[index], axis=1)
            corner_index = int(np.argmin(vertex_distances))
            if float(vertex_distances[corner_index]) <= corner_tolerance:
                radial = vertices[corner_index] - np.asarray(centroid, dtype=np.float32)
                radial_norm = float(np.linalg.norm(radial))
                if radial_norm > 1e-8:
                    normals[index] = radial / radial_norm

    return points, normals


def tee_boundary_faces(
    scale: float = 30.0,
    length: float = 4.0,
) -> list[BoundaryFace]:
    """Return T-block edges with arc-length and local-frame geometry."""

    return _boundary_faces(tee_outline_local(scale=scale, length=length))


def active_tee_face(
    contact_point_world: np.ndarray,
    pose: np.ndarray,
    corner_tolerance: float = 1.0,
    approach_direction_world: np.ndarray | None = None,
    scale: float = 30.0,
    length: float = 4.0,
) -> TeeContact:
    """Classify a world contact point against the gym T-block boundary.

    The closest boundary segment becomes the active face. At a corner, the
    active edge is chosen deterministically, while the contact normal points
    from the gym-defined T-block COG to the corner. An approach direction can
    break the edge tie by choosing the incident edge whose outward normal is
    most aligned with the direction from the object toward the pusher.
    """

    pose = np.asarray(pose, dtype=np.float32)
    contact_point_world = np.asarray(contact_point_world, dtype=np.float32)
    rotation = rotation_2d(float(pose[2]))
    inverse_rotation = rotation.T
    point_local = inverse_rotation @ (contact_point_world - pose[:2])
    outline = tee_outline_local(scale=scale, length=length)
    faces = tee_boundary_faces(scale=scale, length=length)
    centroid = tee_center_of_gravity_local(scale=scale, length=length)

    projections: list[tuple[float, BoundaryFace, np.ndarray, float]] = []
    for face in faces:
        offset = point_local - face.start
        fraction = float(np.dot(offset, face.tangent) / face.length)
        fraction = float(np.clip(fraction, 0.0, 1.0))
        projection = face.start + fraction * face.tangent * face.length
        distance = float(np.linalg.norm(point_local - projection))
        arc_length = face.arc_start + fraction * face.length
        projections.append((distance, face, projection, arc_length))

    distance, face, projection, arc_length = min(projections, key=lambda item: item[0])
    vertex_distances = np.linalg.norm(outline - point_local, axis=1)
    corner_index = int(np.argmin(vertex_distances))
    is_corner = float(vertex_distances[corner_index]) <= corner_tolerance

    if is_corner:
        incident_faces = [
            faces[(corner_index - 1) % len(faces)],
            faces[corner_index],
        ]
        if approach_direction_world is not None:
            approach_local = inverse_rotation @ np.asarray(
                approach_direction_world,
                dtype=np.float32,
            )
            approach_norm = float(np.linalg.norm(approach_local))
        else:
            approach_local = np.zeros(2, dtype=np.float32)
            approach_norm = 0.0

        if approach_norm > 1e-8:
            outward_from_pusher = -approach_local / approach_norm
            face = max(
                incident_faces,
                key=lambda candidate: float(
                    np.dot(candidate.outward_normal, outward_from_pusher)
                ),
            )
        else:
            face = min(incident_faces, key=lambda candidate: candidate.index)

        projection = outline[corner_index].copy()
        arc_length = face.arc_start if face.index == corner_index else face.arc_end
        radial = projection - centroid
        radial_norm = float(np.linalg.norm(radial))
        normal_local = (
            radial / radial_norm
            if radial_norm > 1e-8
            else face.outward_normal.copy()
        )
    else:
        normal_local = face.outward_normal.copy()

    point_world = rotation @ projection + pose[:2]
    normal_world = rotation @ normal_local
    tangent_world = rotation @ face.tangent
    return TeeContact(
        face=face,
        point_local=projection.astype(np.float32),
        normal_local=normal_local.astype(np.float32),
        tangent_local=face.tangent.copy(),
        point_world=point_world.astype(np.float32),
        normal_world=normal_world.astype(np.float32),
        tangent_world=tangent_world.astype(np.float32),
        arc_length=float(arc_length),
        distance=distance,
        is_corner=is_corner,
        corner_index=corner_index if is_corner else None,
    )


def tee_boundary_local(
    count: int = 64,
    scale: float = 30.0,
    length: float = 4.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return material points and outward normals for gym-pusht's T block."""

    outline = tee_outline_local(scale=scale, length=length)
    return _sample_polygon_boundary(
        outline,
        count,
        centroid=tee_center_of_gravity_local(scale=scale, length=length),
    )


def transform_boundary(
    pose: np.ndarray,
    local_points: np.ndarray,
    local_normals: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    rotation = rotation_2d(float(pose[2]))
    points = local_points @ rotation.T + np.asarray(pose[:2], dtype=np.float32)
    normals = local_normals @ rotation.T
    return points, normals


def pose_from_env(env: PushTEnv) -> np.ndarray:
    return np.array(
        [env.block.position.x, env.block.position.y, env.block.angle],
        dtype=np.float32,
    )


def pose_to_rhp_target(current_pose: np.ndarray, target_pose: np.ndarray) -> np.ndarray:
    """Convert PushT SE(2) to RHP's [tx, ty, tz, qw, qx, qy, qz]."""

    current_angle = float(current_pose[2])
    world_delta = np.asarray(target_pose[:2] - current_pose[:2], dtype=np.float32)
    local_delta = rotation_2d(-current_angle) @ world_delta
    relative_angle = wrap_angle(float(target_pose[2] - current_angle))
    half_angle = relative_angle / 2.0

    return np.array(
        [
            local_delta[0],
            local_delta[1],
            0.0,
            np.cos(half_angle),
            0.0,
            0.0,
            np.sin(half_angle),
        ],
        dtype=np.float32,
    )


@dataclass
class ShortFlowPlanner:
    """Generate bounded SE(2) subgoals for receding-horizon prediction."""

    max_translation: float = 30.0
    max_rotation: float = np.deg2rad(10.0)
    translation_tolerance: float = 1.0
    rotation_tolerance: float = np.deg2rad(1.0)
    last_path: np.ndarray | None = field(default=None, init=False, repr=False)

    def next_pose(self, current_pose: np.ndarray, goal_pose: np.ndarray) -> np.ndarray:
        current_pose = np.asarray(current_pose, dtype=np.float32)
        goal_pose = np.asarray(goal_pose, dtype=np.float32)
        self.last_path = np.vstack((current_pose, goal_pose)).astype(np.float32)
        translation_delta = goal_pose[:2] - current_pose[:2]
        translation_distance = float(np.linalg.norm(translation_delta))
        rotation_delta = wrap_angle(float(goal_pose[2] - current_pose[2]))

        translation_fraction = 1.0
        if translation_distance > self.translation_tolerance:
            translation_fraction = min(
                1.0,
                self.max_translation / translation_distance,
            )

        rotation_fraction = 1.0
        if abs(rotation_delta) > self.rotation_tolerance:
            rotation_fraction = min(
                1.0,
                self.max_rotation / abs(rotation_delta),
            )

        fraction = min(translation_fraction, rotation_fraction)
        next_pose = current_pose.copy()
        next_pose[:2] += fraction * translation_delta
        next_pose[2] = wrap_angle(float(current_pose[2] + fraction * rotation_delta))
        return next_pose

    def reached(self, current_pose: np.ndarray, goal_pose: np.ndarray) -> bool:
        current_pose = np.asarray(current_pose, dtype=np.float32)
        goal_pose = np.asarray(goal_pose, dtype=np.float32)
        translation_error = float(np.linalg.norm(goal_pose[:2] - current_pose[:2]))
        rotation_error = abs(wrap_angle(float(goal_pose[2] - current_pose[2])))
        return (
            translation_error <= self.translation_tolerance
            and rotation_error <= self.rotation_tolerance
        )


class BITStar2DPlanner:
    """Use the official object-planner BIT* implementation for PushT.

    The official planner operates on an SE(2) object configuration and point
    clouds. PushT is embedded into that interface by scaling pixels to metres,
    passing the T boundary as the local object cloud, and sampling the four
    simulator walls as fixed obstacles.
    """

    def __init__(
        self,
        local_points: np.ndarray,
        rhp_root: str | Path,
        max_translation: float = 30.0,
        max_rotation: float = np.deg2rad(10.0),
        pixel_scale: float = 0.002,
        world_size: float = 512.0,
        include_walls: bool = True,
        max_batches: int = 20,
        samples_per_batch: int = 200,
        point_inflation: float = 0.004,
        collision_check_resolution: float = 0.002,
    ) -> None:
        root = Path(rhp_root).expanduser().resolve()
        module_root = root / "RHP_OCP"
        if not module_root.is_dir():
            raise FileNotFoundError(f"RHP_OCP was not found under {root}")

        sys.path.insert(0, str(module_root))
        try:
            from path_planner.planner import Path_planner
            import object_planner_py as object_planner
        except ModuleNotFoundError as error:
            raise ImportError(
                "The official BIT* planner requires the RHP path_planner and "
                "object_planner_py modules"
            ) from error

        self._path_planner_type = Path_planner
        self._object_planner = object_planner
        self.local_points = np.asarray(local_points, dtype=np.float64).copy()
        self.pixel_scale = float(pixel_scale)
        if self.pixel_scale <= 0:
            raise ValueError("pixel_scale must be positive")
        self.world_size = float(world_size)
        if self.world_size <= 0:
            raise ValueError("world_size must be positive")
        self.include_walls = bool(include_walls)
        self.short_step = ShortFlowPlanner(
            max_translation=max_translation,
            max_rotation=max_rotation,
        )
        self.max_batches = int(max_batches)
        self.samples_per_batch = int(samples_per_batch)
        self.point_inflation = float(point_inflation)
        self.collision_check_resolution = float(collision_check_resolution)
        self.last_path: np.ndarray | None = None
        self.last_status = "uninitialized"

        self._planner = self._path_planner_type(
            {
                "max_batches": self.max_batches,
                "samples_per_batch": self.samples_per_batch,
                "collision_check_resolution": self.collision_check_resolution,
                "simplify_path": True,
                "simplify_max_relative_cost_increase": 0.0,
                "simplify_absolute_cost_tolerance": 1e-9,
                "point_inflation": self.point_inflation,
            }
        )

    def _wall_points(self) -> np.ndarray:
        margin = min(5.0, self.world_size / 10.0)
        pixel_positions = np.linspace(
            margin,
            self.world_size - margin,
            max(2, int(round(self.world_size / 2.0))),
            dtype=np.float64,
        )
        top = np.column_stack((pixel_positions, np.full_like(pixel_positions, margin)))
        bottom = np.column_stack(
            (
                pixel_positions,
                np.full_like(pixel_positions, self.world_size - margin),
            )
        )
        left = np.column_stack((np.full_like(pixel_positions, margin), pixel_positions))
        right = np.column_stack(
            (
                np.full_like(pixel_positions, self.world_size - margin),
                pixel_positions,
            )
        )
        wall_pixels = np.vstack((top, bottom, left, right))
        return np.column_stack(
            (
                wall_pixels * self.pixel_scale,
                np.zeros(len(wall_pixels), dtype=np.float64),
            )
        )

    def _scene(self) -> dict[str, object]:
        local_points_m = np.column_stack(
            (
                self.local_points * self.pixel_scale,
                np.zeros(len(self.local_points), dtype=np.float64),
            )
        )
        if self.include_walls:
            obstacle_points = self._wall_points()
            margin = min(5.0, self.world_size / 10.0)
            bounds = (
                margin * self.pixel_scale,
                (self.world_size - margin) * self.pixel_scale,
            )
        else:
            obstacle_points = np.empty((0, 3), dtype=np.float64)
            bounds = (0.0, self.world_size * self.pixel_scale)
        return {
            "object_points": local_points_m,
            "all_obstacle_points": obstacle_points,
            "map_x_bounds": bounds,
            "map_y_bounds": bounds,
            "map_theta_bound": (-np.pi, np.pi),
            "point_inflation": self.point_inflation,
        }

    def _plan(self, current_pose: np.ndarray, goal_pose: np.ndarray) -> np.ndarray:
        planner = self._planner
        planner.set_up_planner(self._scene())
        start = self._object_planner.Config(
            float(current_pose[0] * self.pixel_scale),
            float(current_pose[1] * self.pixel_scale),
            wrap_angle(float(current_pose[2])),
        )
        goal = self._object_planner.Config(
            float(goal_pose[0] * self.pixel_scale),
            float(goal_pose[1] * self.pixel_scale),
            wrap_angle(float(goal_pose[2])),
        )
        path = planner.plan_path(start, goal)
        if path is None or len(path) < 2:
            raise RuntimeError("Official BIT* did not find a valid PushT path")
        return np.asarray(
            [
                [
                    float(config.x) / self.pixel_scale,
                    float(config.y) / self.pixel_scale,
                    wrap_angle(float(config.theta)),
                ]
                for config in path
            ],
            dtype=np.float32,
        )

    def next_pose(self, current_pose: np.ndarray, goal_pose: np.ndarray) -> np.ndarray:
        current_pose = np.asarray(current_pose, dtype=np.float32)
        goal_pose = np.asarray(goal_pose, dtype=np.float32)
        try:
            path = self._plan(current_pose, goal_pose)
            self.last_path = path
            self.last_status = f"BIT* path with {len(path)} states"
        except (RuntimeError, ValueError) as error:
            self.last_path = np.vstack((current_pose, goal_pose)).astype(np.float32)
            self.last_status = f"BIT* fallback: {error}"
            return self.short_step.next_pose(current_pose, goal_pose)

        waypoint = path[-1]
        for candidate in path[1:]:
            translation_error = np.linalg.norm(candidate[:2] - current_pose[:2])
            rotation_error = abs(wrap_angle(float(candidate[2] - current_pose[2])))
            if (
                translation_error > self.short_step.translation_tolerance
                or rotation_error > self.short_step.rotation_tolerance
            ):
                waypoint = candidate
                break
        next_pose = self.short_step.next_pose(current_pose, waypoint)
        self.last_path = path
        return next_pose

    def reached(self, current_pose: np.ndarray, goal_pose: np.ndarray) -> bool:
        return self.short_step.reached(current_pose, goal_pose)


class PusherTransitPlanner:
    """Plan collision-free pusher transfer paths in the PushT workspace."""

    def __init__(
        self,
        env: PushTContactEnv,
        grid_resolution: float = 8.0,
        safety_margin: float = 4.0,
    ) -> None:
        self.env = env
        self.grid_resolution = float(grid_resolution)
        self.safety_margin = float(safety_margin)
        self.last_path: np.ndarray | None = None

    def _is_agent_shape(self, shape: Any) -> bool:
        return any(shape is candidate for candidate in self.env.agent.shapes)

    def _point_is_free(self, point: np.ndarray) -> bool:
        radius = float(next(iter(self.env.agent.shapes)).radius)
        queries = self.env.space.point_query(
            tuple(np.asarray(point, dtype=np.float64)),
            radius + self.safety_margin,
            pymunk.ShapeFilter(),
        )
        return all(self._is_agent_shape(query.shape) for query in queries)

    def _segment_is_free(self, start: np.ndarray, end: np.ndarray) -> bool:
        radius = float(next(iter(self.env.agent.shapes)).radius)
        queries = self.env.space.segment_query(
            tuple(np.asarray(start, dtype=np.float64)),
            tuple(np.asarray(end, dtype=np.float64)),
            radius + self.safety_margin,
            pymunk.ShapeFilter(),
        )
        return all(self._is_agent_shape(query.shape) for query in queries)

    def _grid_geometry(self) -> tuple[float, float, int, int]:
        radius = float(next(iter(self.env.agent.shapes)).radius)
        clearance = radius + self.safety_margin
        minimum = clearance
        maximum = self.env.world_size - clearance
        columns = int(np.floor((maximum - minimum) / self.grid_resolution)) + 1
        return minimum, maximum, columns, columns

    def _cell_point(
        self,
        cell: tuple[int, int],
        minimum: float,
    ) -> np.ndarray:
        return np.array(
            [
                minimum + cell[0] * self.grid_resolution,
                minimum + cell[1] * self.grid_resolution,
            ],
            dtype=np.float32,
        )

    def _nearest_free_cell(
        self,
        point: np.ndarray,
        minimum: float,
        columns: int,
        rows: int,
        free_cache: dict[tuple[int, int], bool],
    ) -> tuple[int, int]:
        raw = np.round((np.asarray(point) - minimum) / self.grid_resolution).astype(int)
        initial = (
            int(np.clip(raw[0], 0, columns - 1)),
            int(np.clip(raw[1], 0, rows - 1)),
        )
        candidates = [initial]
        visited = {initial}
        while candidates:
            cell = candidates.pop(0)
            if cell not in free_cache:
                free_cache[cell] = self._point_is_free(
                    self._cell_point(cell, minimum)
                )
            if free_cache[cell]:
                return cell
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                neighbour = (cell[0] + dx, cell[1] + dy)
                if (
                    0 <= neighbour[0] < columns
                    and 0 <= neighbour[1] < rows
                    and neighbour not in visited
                ):
                    visited.add(neighbour)
                    candidates.append(neighbour)
        raise RuntimeError("No collision-free grid cell is available")

    def plan(self, start: np.ndarray, goal: np.ndarray) -> np.ndarray:
        minimum, _, columns, rows = self._grid_geometry()
        free_cache: dict[tuple[int, int], bool] = {}
        start_cell = self._nearest_free_cell(
            start, minimum, columns, rows, free_cache
        )
        goal_cell = self._nearest_free_cell(
            goal, minimum, columns, rows, free_cache
        )

        frontier: list[tuple[float, float, tuple[int, int]]] = []
        heapq.heappush(frontier, (0.0, 0.0, start_cell))
        came_from: dict[tuple[int, int], tuple[int, int] | None] = {
            start_cell: None
        }
        cost_so_far = {start_cell: 0.0}

        while frontier:
            _, current_cost, current = heapq.heappop(frontier)
            if current == goal_cell:
                break
            if current_cost > cost_so_far[current] + 1e-6:
                continue

            for dx, dy in (
                (-1, -1),
                (-1, 0),
                (-1, 1),
                (0, -1),
                (0, 1),
                (1, -1),
                (1, 0),
                (1, 1),
            ):
                neighbour = (current[0] + dx, current[1] + dy)
                if not (
                    0 <= neighbour[0] < columns
                    and 0 <= neighbour[1] < rows
                ):
                    continue
                if neighbour not in free_cache:
                    free_cache[neighbour] = self._point_is_free(
                        self._cell_point(neighbour, minimum)
                    )
                if not free_cache[neighbour]:
                    continue

                current_point = self._cell_point(current, minimum)
                neighbour_point = self._cell_point(neighbour, minimum)
                if not self._segment_is_free(current_point, neighbour_point):
                    continue

                step_cost = float(np.linalg.norm(neighbour_point - current_point))
                new_cost = current_cost + step_cost
                if new_cost < cost_so_far.get(neighbour, np.inf):
                    cost_so_far[neighbour] = new_cost
                    heuristic = float(
                        np.linalg.norm(
                            self._cell_point(goal_cell, minimum) - neighbour_point
                        )
                    )
                    heapq.heappush(
                        frontier,
                        (new_cost + heuristic, new_cost, neighbour),
                    )
                    came_from[neighbour] = current

        if goal_cell not in came_from:
            raise RuntimeError("No collision-free pusher transit path found")

        cells = []
        current = goal_cell
        while current is not None:
            cells.append(current)
            current = came_from[current]
        cells.reverse()

        path = [np.asarray(start, dtype=np.float32)]
        path.extend(self._cell_point(cell, minimum) for cell in cells)
        path.append(np.asarray(goal, dtype=np.float32))
        path_array = np.asarray(path, dtype=np.float32)
        for segment_start, segment_end in zip(path_array[:-1], path_array[1:]):
            if not self._segment_is_free(segment_start, segment_end):
                raise RuntimeError("Smoothed pusher transit path is in collision")
        self.last_path = path_array
        return path_array


@dataclass
class ContactEvent:
    step: int
    point: np.ndarray
    normal: np.ndarray
    impulse: np.ndarray
    distance: float


class PushTContactEnv(PushTEnv):
    """PushTEnv with block-pusher contact and trajectory logging."""

    def __init__(
        self,
        *args: Any,
        world_size: float = 512.0,
        remove_walls: bool = False,
        goal_pose: np.ndarray | None = None,
        **kwargs: Any,
    ) -> None:
        self.world_size = float(world_size)
        if self.world_size <= 0:
            raise ValueError("world_size must be positive")
        self.remove_walls = bool(remove_walls)
        self._configured_goal_pose = (
            None
            if goal_pose is None
            else np.asarray(goal_pose, dtype=np.float32).copy()
        )
        self.contact_events: list[ContactEvent] = []
        self.state_history: list[np.ndarray] = []
        self.action_history: list[np.ndarray] = []
        self._active_step = 0
        super().__init__(*args, **kwargs)
        self.action_space = spaces.Box(
            low=np.zeros(2, dtype=np.float32),
            high=np.full(2, self.world_size, dtype=np.float32),
            dtype=np.float32,
        )
        if self.obs_type == "state":
            self.observation_space = spaces.Box(
                low=np.array([0.0, 0.0, 0.0, 0.0, 0.0]),
                high=np.array(
                    [
                        self.world_size,
                        self.world_size,
                        self.world_size,
                        self.world_size,
                        2.0 * np.pi,
                    ]
                ),
                dtype=np.float64,
            )
        elif self.obs_type == "environment_state_agent_pos":
            self.observation_space = spaces.Dict(
                {
                    "environment_state": spaces.Box(
                        low=np.zeros(16),
                        high=np.full(16, self.world_size),
                        dtype=np.float64,
                    ),
                    "agent_pos": spaces.Box(
                        low=np.zeros(2),
                        high=np.full(2, self.world_size),
                        dtype=np.float64,
                    ),
                }
            )

    def _setup(self) -> None:
        super()._setup()
        if self.remove_walls:
            static_shapes = [
                shape
                for shape in self.space.shapes
                if shape.body is self.space.static_body
            ]
            if static_shapes:
                self.space.remove(*static_shapes)
        if self._configured_goal_pose is not None:
            self.goal_pose = self._configured_goal_pose.copy()
        self.contact_events = []
        self.state_history = []
        self.action_history = []
        self._active_step = 0

    def reset(self, *args: Any, **kwargs: Any):
        result = super().reset(*args, **kwargs)
        # Ignore any collision callback produced while applying the reset state.
        self.contact_events = []
        self.state_history = [self.get_obs().copy()]
        self.action_history = []
        self._active_step = 0
        return result

    def _is_block_shape(self, shape: Any) -> bool:
        return any(shape is candidate for candidate in self.block.shapes)

    def _is_agent_shape(self, shape: Any) -> bool:
        return any(shape is candidate for candidate in self.agent.shapes)

    def _handle_collision(self, arbiter: Any, space: Any, data: Any) -> None:
        shape_a, shape_b = arbiter.shapes
        is_block_agent = (
            self._is_block_shape(shape_a) and self._is_agent_shape(shape_b)
        ) or (
            self._is_agent_shape(shape_a) and self._is_block_shape(shape_b)
        )

        if is_block_agent:
            contact_set = arbiter.contact_point_set
            normal = np.asarray(contact_set.normal, dtype=np.float32)
            impulse = np.asarray(arbiter.total_impulse, dtype=np.float32)
            for point in contact_set.points:
                point_a = np.asarray(point.point_a, dtype=np.float32)
                point_b = np.asarray(point.point_b, dtype=np.float32)
                self.contact_events.append(
                    ContactEvent(
                        step=self._active_step,
                        point=(point_a + point_b) / 2.0,
                        normal=normal.copy(),
                        impulse=impulse.copy(),
                        distance=float(point.distance),
                    )
                )

        super()._handle_collision(arbiter, space, data)

    def step(self, action: Iterable[float]):
        action_array = np.asarray(action, dtype=np.float32)
        result = super().step(action_array)
        self.state_history.append(self.get_obs().copy())
        self.action_history.append(action_array.copy())
        self._active_step += 1
        return result

    def current_pose(self) -> np.ndarray:
        return pose_from_env(self)

    def save_episode(self, path: str | Path) -> None:
        """Save the current trajectory and contact events as a portable npz."""

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if self.contact_events:
            contacts = np.array(
                [
                    [
                        event.step,
                        *event.point,
                        *event.normal,
                        *event.impulse,
                        event.distance,
                    ]
                    for event in self.contact_events
                ],
                dtype=np.float32,
            )
        else:
            contacts = np.empty((0, 8), dtype=np.float32)

        np.savez_compressed(
            path,
            states=np.asarray(self.state_history, dtype=np.float32),
            actions=np.asarray(self.action_history, dtype=np.float32),
            contacts=contacts,
        )


@dataclass
class RHPInput:
    current_pose: np.ndarray
    target_pose: np.ndarray
    current_points_2d: np.ndarray
    future_points_2d: np.ndarray
    point_motion_2d: np.ndarray
    current_points_3d: np.ndarray
    pose7: np.ndarray


@dataclass
class RHP2DPrediction:
    contact_point: np.ndarray
    orientation: np.ndarray
    push_distance: float
    backend_name: str
    contact_scores: np.ndarray | None = None
    score_points: np.ndarray | None = None


class RHP2DAdapter:
    """Prepare PushT geometry and call an RHP-compatible predictor."""

    def __init__(self, predictor: Any, point_count: int = 64) -> None:
        self.predictor = predictor
        self.local_points, self.local_normals = tee_boundary_local(point_count)

    def make_input_from_poses(
        self,
        current_pose: np.ndarray,
        target_pose: np.ndarray,
    ) -> RHPInput:
        current_pose = np.asarray(current_pose, dtype=np.float32)
        target_pose = np.asarray(target_pose, dtype=np.float32)
        current_points, _ = transform_boundary(
            current_pose,
            self.local_points,
            self.local_normals,
        )
        future_points, _ = transform_boundary(
            target_pose,
            self.local_points,
            self.local_normals,
        )
        point_motion = future_points - current_points
        current_points_3d = np.column_stack(
            [current_points, np.zeros(len(current_points), dtype=np.float32)]
        )

        return RHPInput(
            current_pose=current_pose,
            target_pose=np.asarray(target_pose, dtype=np.float32).copy(),
            current_points_2d=current_points,
            future_points_2d=future_points,
            point_motion_2d=point_motion,
            current_points_3d=current_points_3d,
            pose7=pose_to_rhp_target(current_pose, target_pose),
        )

    def make_input(self, env: PushTContactEnv, target_pose: np.ndarray) -> RHPInput:
        return self.make_input_from_poses(env.current_pose(), target_pose)

    def predict_poses(
        self,
        current_pose: np.ndarray,
        target_pose: np.ndarray,
    ) -> tuple[RHPInput, RHP2DPrediction]:
        rhp_input = self.make_input_from_poses(current_pose, target_pose)
        return self._predict_input(rhp_input)

    def predict(
        self,
        env: PushTContactEnv,
        target_pose: np.ndarray,
    ) -> tuple[RHPInput, RHP2DPrediction]:
        return self.predict_poses(env.current_pose(), target_pose)

    def _predict_input(
        self,
        rhp_input: RHPInput,
    ) -> tuple[RHPInput, RHP2DPrediction]:
        result = self.predictor.predict(
            rhp_input.current_points_3d,
            rhp_input.pose7,
        )

        if isinstance(result, dict):
            contact_point = result["contact_point"]
            orientation = result["orientation"]
            push_distance = result["push_distance"]
            contact_scores = result.get("contact_scores")
            score_points = result.get("score_points")
        else:
            contact_point, orientation, push_distance = result
            contact_scores = None
            score_points = None

        contact_point = np.asarray(contact_point, dtype=np.float32)[:2]
        orientation = np.asarray(orientation, dtype=np.float32)[:2]
        norm = float(np.linalg.norm(orientation))
        if norm < 1e-6:
            orientation = np.array([1.0, 0.0], dtype=np.float32)
        else:
            orientation = orientation / norm

        prediction = RHP2DPrediction(
            contact_point=contact_point,
            orientation=orientation,
            push_distance=max(0.0, float(push_distance)),
            backend_name=type(self.predictor).__name__,
            contact_scores=(
                None
                if contact_scores is None
                else np.asarray(contact_scores, dtype=np.float32).reshape(-1)
            ),
            score_points=(
                None
                if score_points is None
                else np.asarray(score_points, dtype=np.float32)[:, :2]
            ),
        )
        return rhp_input, prediction


class OfficialRHPBackend:
    """Thin wrapper around the public RHP contact_predictor class."""

    def __init__(self, predictor: Any) -> None:
        self.predictor = predictor

    def predict(self, current_points_3d: np.ndarray, pose7: np.ndarray):
        # The original selector assumes a full 3D point cloud and filters
        # points by height. PushT is a planar z=0 embedding, so use the same
        # trained network heads and select the highest contact score here.
        if np.ptp(current_points_3d[:, 2]) < 1e-6:
            return self._predict_planar(current_points_3d, pose7)
        return self.predictor.predict(current_points_3d, pose7)

    def _predict_planar(self, current_points_3d: np.ndarray, pose7: np.ndarray):
        import torch
        import torch.nn.functional as torch_functional

        furthest_distance = float(np.max(np.linalg.norm(current_points_3d, axis=1)))
        if furthest_distance <= 1e-8:
            raise ValueError("The PushT point cloud has zero extent")

        normalized_points = current_points_3d / furthest_distance
        normalized_pose = np.asarray(pose7, dtype=np.float32).copy()
        normalized_pose[:3] /= furthest_distance

        points_tensor = torch.tensor(
            normalized_points,
            dtype=torch.float32,
            device=self.predictor.device,
        ).view(1, -1, 3)
        pose_tensor = torch.tensor(
            normalized_pose,
            dtype=torch.float32,
            device=self.predictor.device,
        ).view(1, 7)

        with torch.no_grad():
            contact_logits, orientations, push_distances = self.predictor.model(
                points_tensor,
                pose_tensor,
            )

        contact_scores = torch.sigmoid(contact_logits[0]).cpu().numpy().squeeze()
        orientations = torch_functional.normalize(
            orientations,
            p=2,
            dim=-1,
        )[0].cpu().numpy()
        push_distances = push_distances[0].cpu().numpy()

        selected_index = int(np.argmax(contact_scores))
        return {
            "contact_point": current_points_3d[selected_index],
            "orientation": orientations[selected_index],
            "push_distance": float(push_distances[selected_index]) * furthest_distance,
            "contact_scores": contact_scores,
            "score_points": current_points_3d[:, :2],
        }


def load_official_rhp(rhp_root: str | Path) -> OfficialRHPBackend:
    """Load RHP from a checkout of its public repository.

    The RHP repository expects its checkpoint at
    ``checkpoints/model_100/checkpoint_epoch_149.pth`` relative to its
    ``RHP_OCP`` working directory. The public repository does not ship that
    checkpoint, so this function reports the missing file clearly.
    """

    root = Path(rhp_root).expanduser().resolve()
    module_root = root / "RHP_OCP"
    if not module_root.is_dir():
        raise FileNotFoundError(f"RHP_OCP was not found under {root}")

    sys.path.insert(0, str(module_root))
    previous_cwd = Path.cwd()
    try:
        os.chdir(module_root)
        module = importlib.import_module("predictor.contact_predictor")
        predictor = module.contact_predictor()
    finally:
        os.chdir(previous_cwd)

    return OfficialRHPBackend(predictor)


class DryRunRHPBackend:
    """Geometry-only backend for checking the adapter visualization."""

    def predict(self, current_points_3d: np.ndarray, pose7: np.ndarray):
        direction = np.asarray(pose7[:2], dtype=np.float32)
        norm = float(np.linalg.norm(direction))
        if norm < 1e-6:
            direction = np.array([1.0, 0.0], dtype=np.float32)
        else:
            direction = direction / norm

        scores = current_points_3d[:, :2] @ (-direction)
        index = int(np.argmax(scores))
        score_min = float(scores.min())
        score_range = float(scores.max() - score_min)
        normalized_scores = (
            np.zeros_like(scores)
            if score_range < 1e-6
            else (scores - score_min) / score_range
        )
        return {
            "contact_point": current_points_3d[index],
            "orientation": direction,
            "push_distance": 30.0,
            "contact_scores": normalized_scores,
            "score_points": current_points_3d[:, :2],
        }


class PlanarFlowGeometryBackend:
    """A lightweight 2D flow-to-contact baseline.

    This is a model-driven baseline for PushT, rather than a learned
    checkpoint.  It estimates the desired velocity of every sampled boundary
    point under the requested planar SE(2) change and selects the point whose
    outward normal is most opposed to that velocity.  A pusher approaching
    along the selected velocity then implements the same interface as RHP.
    """

    def predict(self, current_points_3d: np.ndarray, pose7: np.ndarray):
        points = np.asarray(current_points_3d, dtype=np.float32)[:, :2]
        if len(points) < 3:
            raise ValueError("PlanarFlowGeometryBackend needs at least three points")

        # The adapter preserves the boundary order.  The first sampled edge is
        # the horizontal top edge of the T, which gives the current yaw.
        first_edge = points[1] - points[0]
        current_angle = float(np.arctan2(first_edge[1], first_edge[0]))
        rotation = rotation_2d(current_angle)

        translation = rotation @ np.asarray(pose7[:2], dtype=np.float32)
        relative_angle = float(
            2.0 * np.arctan2(float(pose7[6]), float(pose7[3]))
        )

        edges = np.roll(points, -1, axis=0) - points
        edge_lengths = np.linalg.norm(edges, axis=1, keepdims=True)
        edge_lengths = np.maximum(edge_lengths, 1e-6)
        # The sampled T outline is counter-clockwise, so this is its outward
        # normal, consistent with tee_boundary_local().
        normals = np.column_stack((edges[:, 1], -edges[:, 0])) / edge_lengths

        center = points.mean(axis=0)
        radius_vectors = points - center
        rotational_velocity = np.column_stack(
            (-radius_vectors[:, 1], radius_vectors[:, 0])
        )
        desired_velocity = translation[None, :] + relative_angle * rotational_velocity
        speeds = np.linalg.norm(desired_velocity, axis=1)

        # A valid pushing point has a desired velocity directed into the
        # object.  The small speed term keeps pure-rotation requests from
        # degenerating when the normal component is nearly zero.
        inward_drive = -np.sum(desired_velocity * normals, axis=1)
        scores = inward_drive + 0.05 * speeds
        index = int(np.argmax(scores))

        orientation = desired_velocity[index]
        orientation_norm = float(np.linalg.norm(orientation))
        if orientation_norm < 1e-6:
            orientation = -normals[index]
        else:
            orientation = orientation / orientation_norm

        # Keep this as a short receding-horizon primitive.  The next call can
        # recompute the contact after the object has moved.
        push_distance = float(np.clip(0.25 * speeds[index], 8.0, 60.0))
        score_min = float(scores.min())
        score_range = float(scores.max() - score_min)
        normalized_scores = (
            np.zeros_like(scores)
            if score_range < 1e-6
            else (scores - score_min) / score_range
        )
        return {
            "contact_point": points[index],
            "orientation": orientation,
            "push_distance": push_distance,
            "contact_scores": normalized_scores,
            "score_points": points,
        }


def draw_overlay(
    env: PushTContactEnv,
    rhp_input: RHPInput | None,
    prediction: RHP2DPrediction | None,
    recent_contacts: list[ContactEvent],
    label: str,
    secondary_prediction: RHP2DPrediction | None = None,
    transit_path: np.ndarray | None = None,
) -> None:
    """Draw reference Flow, prediction and contacts on the human window."""

    if env.window is None:
        return

    surface = env.window
    if transit_path is not None and len(transit_path) > 1:
        transit_path = np.asarray(transit_path, dtype=np.float32)
        for start, end in zip(transit_path[:-1], transit_path[1:]):
            pygame.draw.line(
                surface,
                (30, 190, 190),
                tuple(np.round(start[:2]).astype(int)),
                tuple(np.round(end[:2]).astype(int)),
                3,
            )

    if prediction is not None:
        scores = prediction.contact_scores
        score_points = prediction.score_points
        if scores is not None and score_points is not None and len(scores) == len(score_points):
            score_min = float(np.min(scores))
            score_range = float(np.max(scores) - score_min)
            normalized_scores = (
                np.zeros_like(scores)
                if score_range < 1e-6
                else (scores - score_min) / score_range
            )
            for point, score in zip(score_points, normalized_scores):
                score = float(np.clip(score, 0.0, 1.0))
                color = (
                    int(40 + 215 * score),
                    int(100 - 70 * score),
                    int(255 - 215 * score),
                )
                pygame.draw.circle(
                    surface,
                    color,
                    tuple(np.round(point).astype(int)),
                    5,
                )

    if rhp_input is not None:
        for current, future in zip(
            rhp_input.current_points_2d[::4],
            rhp_input.future_points_2d[::4],
        ):
            current_pixel = tuple(np.round(current).astype(int))
            future_pixel = tuple(np.round(future).astype(int))
            pygame.draw.line(surface, (80, 150, 255), current_pixel, future_pixel, 1)
            pygame.draw.circle(surface, (80, 180, 255), future_pixel, 2)

    for event in recent_contacts:
        point = tuple(np.round(event.point).astype(int))
        pygame.draw.circle(surface, (255, 150, 20), point, 5, 2)
        normal_end = event.point + 12.0 * event.normal
        pygame.draw.line(
            surface,
            (255, 150, 20),
            point,
            tuple(np.round(normal_end).astype(int)),
            2,
        )

    def draw_prediction(
        prediction_to_draw: RHP2DPrediction,
        color: tuple[int, int, int],
    ) -> None:
        contact = prediction_to_draw.contact_point
        direction_end = contact + prediction_to_draw.push_distance * prediction_to_draw.orientation
        contact_pixel = tuple(np.round(contact).astype(int))
        end_pixel = tuple(np.round(direction_end).astype(int))
        pygame.draw.circle(surface, color, contact_pixel, 7, 3)
        pygame.draw.line(surface, color, contact_pixel, end_pixel, 3)
        pygame.draw.circle(surface, color, end_pixel, 4)

    if secondary_prediction is not None:
        draw_prediction(secondary_prediction, (30, 150, 60))
    if prediction is not None:
        draw_prediction(prediction, (220, 30, 30))

    font = pygame.font.Font(None, 20)
    text = font.render(label, True, (20, 20, 20))
    surface.blit(text, (8, 8))
    pygame.display.flip()
