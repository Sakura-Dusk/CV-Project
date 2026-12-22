"""ShapeAsset 驱动的通用二维 PushAny Gymnasium 环境。

这个环境不依赖 gym-pusht 的 T 形硬编码：Pymunk 使用 ShapeAsset 的凸分解
作为碰撞几何，coverage 使用同一个资产的完整外环／内孔区域。默认无墙，
与 5.3 的局部接触采集约定一致。
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import cv2
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame
import pymunk
import pymunk.pygame_util
from gymnasium import Env, spaces
from shapely import affinity
from shapely.geometry import Polygon

from .flow_contact_pushany_geometry import ShapeAsset, load_shape_asset


DT = 0.01
CONTROL_HZ = 30
KP = 50.0
KV = 14.0


@dataclass(frozen=True)
class PushAnyContactEvent:
    substep: int
    object_point: np.ndarray
    tool_point: np.ndarray
    normal_object_to_tool: np.ndarray
    impulse_on_object: np.ndarray
    distance: float
    object_shape_id: int = -1
    contact_event_id: int = -1


def _rotation(angle: float) -> np.ndarray:
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.array([[cosine, -sine], [sine, cosine]], dtype=np.float64)


def _as_pose(value, name: str) -> np.ndarray:
    pose = np.asarray(value, dtype=np.float64)
    if pose.shape != (3,) or not np.isfinite(pose).all():
        raise ValueError(f"{name} 必须是有限的 [x, y, angle]")
    return pose.copy()


class PushAnyContactEnv(Env):
    """用一个 ShapeAsset 创建可推动的单刚体环境。

    state observation 为 ``[tool_x, tool_y, object_x, object_y, object_angle]``。
    ``environment_state_agent_pos`` 使用当前外部区域的 256 个候选点世界坐标
    与工具坐标；这与完整碰撞凸块顶点数量无关。
    """

    metadata = {"render_modes": ["rgb_array", "human"], "render_fps": CONTROL_HZ}

    def __init__(
        self,
        shape_asset: ShapeAsset | str | Path,
        *,
        obs_type: str = "state",
        render_mode: str | None = None,
        world_size: float = 512.0,
        object_pose: Iterable[float] = (256.0, 256.0, 0.0),
        tool_pose: Iterable[float] = (100.0, 100.0, 0.0),
        goal_pose: Iterable[float] | None = None,
        dt: float = DT,
        control_hz: int = CONTROL_HZ,
        k_p: float = KP,
        k_v: float = KV,
        damping: float = 0.0,
        success_threshold: float = 0.95,
        observation_width: int = 96,
        observation_height: int = 96,
        visualization_width: int = 680,
        visualization_height: int = 680,
    ) -> None:
        if isinstance(shape_asset, (str, Path)):
            shape_asset = load_shape_asset(shape_asset)
        self._validate_shape_asset(shape_asset)
        if render_mode not in (None, "rgb_array", "human"):
            raise ValueError("render_mode 必须是 None、rgb_array 或 human")
        if not np.isfinite(world_size) or world_size <= 0:
            raise ValueError("world_size 必须是有限正数")
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt 必须是有限正数")
        if isinstance(control_hz, bool) or not isinstance(control_hz, int) or control_hz <= 0:
            raise ValueError("control_hz 必须是正整数")
        if not np.isfinite(k_p) or k_p <= 0 or not np.isfinite(k_v) or k_v < 0:
            raise ValueError("PD 参数无效")
        if not np.isfinite(damping) or damping < 0:
            raise ValueError("damping 必须是有限非负数")
        if not 0 < success_threshold <= 1:
            raise ValueError("success_threshold 必须在 (0,1] 内")
        self.shape_asset = shape_asset
        self.obs_type = obs_type
        self.render_mode = render_mode
        self.world_size = float(world_size)
        self.initial_object_pose = _as_pose(object_pose, "object_pose")
        self.initial_tool_pose = _as_pose(tool_pose, "tool_pose")
        self.initial_goal_pose = (
            self.initial_object_pose.copy() if goal_pose is None else _as_pose(goal_pose, "goal_pose")
        )
        self.dt = float(dt)
        self.control_hz = int(control_hz)
        self.k_p = float(k_p)
        self.k_v = float(k_v)
        self.damping = float(damping)
        self.success_threshold = float(success_threshold)
        self.observation_width = int(observation_width)
        self.observation_height = int(observation_height)
        self.visualization_width = int(visualization_width)
        self.visualization_height = int(visualization_height)
        if self.observation_width <= 0 or self.observation_height <= 0:
            raise ValueError("observation 尺寸必须为正整数")

        self.n_substeps = int(round(1.0 / (self.dt * self.control_hz)))
        if self.n_substeps < 1:
            raise ValueError("dt*control_hz 必须允许至少一个物理子步")
        self.action_space = spaces.Box(
            low=np.full(2, -np.inf, dtype=np.float32),
            high=np.full(2, np.inf, dtype=np.float32),
            dtype=np.float32,
        )
        if obs_type == "state":
            self.observation_space = spaces.Box(
                low=np.array([-np.inf, -np.inf, -np.inf, -np.inf, -np.inf], dtype=np.float64),
                high=np.full(5, np.inf, dtype=np.float64), dtype=np.float64,
            )
        elif obs_type == "environment_state_agent_pos":
            self.observation_space = spaces.Dict({
                "environment_state": spaces.Box(
                    low=np.full(self._candidate_observation_size(), -np.inf, dtype=np.float64),
                    high=np.full(self._candidate_observation_size(), np.inf, dtype=np.float64), dtype=np.float64,
                ),
                "agent_pos": spaces.Box(
                    low=np.full(2, -np.inf, dtype=np.float64),
                    high=np.full(2, np.inf, dtype=np.float64), dtype=np.float64,
                ),
            })
        elif obs_type == "pixels":
            self.observation_space = spaces.Box(
                low=0, high=255,
                shape=(self.observation_height, self.observation_width, 3), dtype=np.uint8,
            )
        else:
            raise ValueError("obs_type 必须是 state、environment_state_agent_pos 或 pixels")

        self.space: pymunk.Space | None = None
        self.block: pymunk.Body | None = None
        self._block_shapes: list[pymunk.Poly] = []
        self.agent: pymunk.Body | None = None
        self.agent_shape: pymunk.Circle | None = None
        self.goal_pose = self.initial_goal_pose.copy()
        self.contact_events: list[PushAnyContactEvent] = []
        self.state_history: list[np.ndarray] = []
        self.action_history: list[np.ndarray] = []
        self.substep_history: list[np.ndarray] = []
        self._substep = 0
        self._last_action: np.ndarray | None = None
        self.window = None
        self.clock = None
        self.n_contact_points = 0
        self._contact_event_count = 0
        self.np_random = np.random.default_rng()
        self._setup()

    @staticmethod
    def _validate_shape_asset(shape_asset) -> None:
        if not isinstance(shape_asset, ShapeAsset):
            raise TypeError("shape_asset 必须是 ShapeAsset 或资产目录")
        if not shape_asset.region_candidate_available_mask[0]:
            raise ValueError("ShapeAsset 没有完整的外部 256 个合法候选")

    def _candidate_observation_size(self) -> int:
        return 512

    def _setup(self) -> None:
        self.space = pymunk.Space()
        self.space.gravity = (0.0, 0.0)
        self.space.damping = self.damping
        self.space.iterations = 30
        self.space.collision_slop = 0.1
        self.space.collision_bias = (1.0 - 0.1) ** 60

        # ShapeAsset 已在面积质心坐标系中；所有凸块绑定同一 dynamic body。
        self.block = pymunk.Body(float(self.shape_asset.mass), float(self.shape_asset.moment))
        self.block.position = tuple(self.initial_object_pose[:2])
        self.block.angle = float(self.initial_object_pose[2])
        self._block_shapes = []
        for vertices in self.shape_asset.convex_parts:
            shape = pymunk.Poly(self.block, [tuple(point) for point in vertices])
            shape.friction = 0.0
            shape.elasticity = 0.0
            shape.collision_type = 1
            self._block_shapes.append(shape)
        self.space.add(self.block, *self._block_shapes)

        self.agent = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        self.agent.position = tuple(self.initial_tool_pose[:2])
        self.agent.angle = float(self.initial_tool_pose[2])
        self.agent_shape = pymunk.Circle(self.agent, float(self.shape_asset.config.pusher_radius))
        self.agent_shape.friction = 0.0
        self.agent_shape.elasticity = 0.0
        self.agent_shape.collision_type = 2
        self.space.add(self.agent, self.agent_shape)

        handler = self.space.add_collision_handler(1, 2)
        handler.post_solve = self._handle_collision
        self.space.reindex_shapes_for_body(self.block)
        self.space.reindex_shapes_for_body(self.agent)

    def _clear_trajectory(self) -> None:
        self.contact_events = []
        self.state_history = []
        self.action_history = []
        self.substep_history = []
        self._substep = 0
        self._last_action = None
        self.n_contact_points = 0
        self._contact_event_count = 0

    def _set_pose(self, object_pose, tool_pose, goal_pose) -> None:
        object_pose = _as_pose(object_pose, "object_pose")
        tool_pose = _as_pose(tool_pose, "tool_pose")
        goal_pose = _as_pose(goal_pose, "goal_pose")
        self.block.position = tuple(object_pose[:2])
        self.block.angle = float(object_pose[2])
        self.agent.position = tuple(tool_pose[:2])
        self.agent.angle = float(tool_pose[2])
        self.block.velocity = (0.0, 0.0)
        self.block.angular_velocity = 0.0
        self.block.force = (0.0, 0.0)
        self.block.torque = 0.0
        self.agent.velocity = (0.0, 0.0)
        self.agent.angular_velocity = 0.0
        self.agent.force = (0.0, 0.0)
        self.agent.torque = 0.0
        self.goal_pose = goal_pose
        self.space.reindex_shapes_for_body(self.block)
        self.space.reindex_shapes_for_body(self.agent)
        if self.space.shape_query(self.agent_shape):
            raise ValueError("工具初始位置与物体重叠")

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        if self.space is None:
            self._setup()
        options = options or {}
        object_pose = options.get("object_pose", self.initial_object_pose)
        tool_pose = options.get("tool_pose", self.initial_tool_pose)
        goal_pose = options.get("goal_pose", self.initial_goal_pose)
        self.contact_events = []
        self._set_pose(object_pose, tool_pose, goal_pose)
        self._clear_trajectory()
        observation = self.get_obs()
        self.state_history = [self._full_state()]
        info = self._get_info()
        if self.render_mode == "human":
            self.render()
        return observation, info

    def _handle_collision(self, arbiter, space, data) -> None:
        shape_a, shape_b = arbiter.shapes
        if not ((shape_a in self._block_shapes and shape_b is self.agent_shape)
                or (shape_b in self._block_shapes and shape_a is self.agent_shape)):
            return
        contact_set = arbiter.contact_point_set
        block_first = shape_a in self._block_shapes
        normal = np.asarray(contact_set.normal, dtype=np.float64)
        if not block_first:
            normal = -normal
        impulse = np.asarray(arbiter.total_impulse, dtype=np.float64)
        if not block_first:
            impulse = -impulse
        object_shape = shape_a if block_first else shape_b
        event_id = self._contact_event_count
        self._contact_event_count += 1
        for point in contact_set.points:
            object_point = np.asarray(point.point_a if block_first else point.point_b, dtype=np.float64)
            tool_point = np.asarray(point.point_b if block_first else point.point_a, dtype=np.float64)
            self.contact_events.append(PushAnyContactEvent(
                substep=self._substep,
                object_point=object_point,
                tool_point=tool_point,
                normal_object_to_tool=normal.copy(),
                impulse_on_object=impulse.copy(),
                distance=float(point.distance),
                object_shape_id=self._block_shapes.index(object_shape),
                contact_event_id=event_id,
            ))
            self.n_contact_points += 1

    def _full_state(self) -> np.ndarray:
        return np.array([
            *self.agent.position, self.agent.angle,
            *self.agent.velocity, self.agent.angular_velocity,
            *self.block.position, self.block.angle,
            *self.block.velocity, self.block.angular_velocity,
        ], dtype=np.float64)

    def current_pose(self) -> np.ndarray:
        return np.array([*self.block.position, self.block.angle], dtype=np.float64)

    def tool_pose(self) -> np.ndarray:
        return np.array([*self.agent.position, self.agent.angle], dtype=np.float64)

    def candidate_points_world(self) -> np.ndarray:
        rotation = _rotation(float(self.block.angle))
        return self.shape_asset.points_local @ rotation.T + np.asarray(self.block.position)

    def boundary_points_world(self) -> np.ndarray:
        rotation = _rotation(float(self.block.angle))
        return self.shape_asset.boundary_points_local @ rotation.T + np.asarray(self.block.position)

    def _step_substep(self, target: np.ndarray) -> None:
        velocity = np.asarray(self.agent.velocity, dtype=np.float64)
        acceleration = self.k_p * (target - np.asarray(self.agent.position)) - self.k_v * velocity
        self.agent.velocity = tuple(velocity + acceleration * self.dt)
        self._substep += 1
        self.space.step(self.dt)
        self.substep_history.append(self._full_state())

    def step(self, action: Iterable[float]):
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise ValueError("action 必须是有限的二维工具目标")
        self._last_action = action.astype(np.float32)
        self.n_contact_points = 0
        for _ in range(self.n_substeps):
            self._step_substep(action)
        self.action_history.append(action.astype(np.float32).copy())
        self.state_history.append(self._full_state())
        coverage = self.coverage()
        terminated = bool(coverage > self.success_threshold)
        observation = self.get_obs()
        info = self._get_info()
        info["is_success"] = terminated
        info["coverage"] = coverage
        return observation, float(np.clip(coverage / self.success_threshold, 0.0, 1.0)), terminated, False, info

    def _polygon_at(self, pose: np.ndarray) -> Polygon:
        rotation = _rotation(float(pose[2]))
        rings = [ring @ rotation.T + pose[:2] for ring in self.shape_asset.rings]
        return Polygon(rings[0], rings[1:])

    def coverage(self) -> float:
        target = self._polygon_at(self.goal_pose)
        current = self._polygon_at(self.current_pose())
        if target.area <= 0:
            raise RuntimeError("目标材料区域面积非正")
        return float(np.clip(current.intersection(target).area / target.area, 0.0, 1.0))

    def _get_info(self) -> dict:
        return {
            "pos_agent": np.asarray(self.agent.position, dtype=np.float64).copy(),
            "vel_agent": np.asarray(self.agent.velocity, dtype=np.float64).copy(),
            "object_pose": self.current_pose(),
            "tool_pose": self.tool_pose(),
            "goal_pose": self.goal_pose.copy(),
            "coverage": self.coverage(),
            "n_contacts": int(self.n_contact_points),
            "active_contact_policy": self.shape_asset.report["active_contact_policy"],
            "shape_geometry_hash": self.shape_asset.geometry_hash,
            "shape_sampling_hash": self.shape_asset.sampling_hash,
        }

    def get_obs(self):
        if self.obs_type == "state":
            return np.array([
                *self.agent.position, *self.block.position, self.block.angle % (2 * np.pi)
            ], dtype=np.float64)
        if self.obs_type == "environment_state_agent_pos":
            return {
                "environment_state": self.candidate_points_world().reshape(-1).astype(np.float64),
                "agent_pos": np.asarray(self.agent.position, dtype=np.float64).copy(),
            }
        return self._render_image(self.observation_width, self.observation_height)

    def _draw_polygon(self, surface, polygon, color):
        options = pymunk.pygame_util.DrawOptions(surface)
        exterior = [pymunk.pygame_util.to_pygame((float(x), float(y)), surface)
                    for x, y in np.asarray(polygon.exterior.coords)[:-1]]
        pygame.draw.polygon(surface, color, exterior)
        for interior in polygon.interiors:
            hole = [pymunk.pygame_util.to_pygame((float(x), float(y)), surface)
                    for x, y in np.asarray(interior.coords)[:-1]]
            pygame.draw.polygon(surface, pygame.Color("white"), hole)

    def _draw(self):
        surface = pygame.Surface((int(self.world_size), int(self.world_size)))
        surface.fill(pygame.Color("white"))
        self._draw_polygon(surface, self._polygon_at(self.goal_pose), pygame.Color("LightGreen"))
        draw_options = pymunk.pygame_util.DrawOptions(surface)
        draw_options.shape_dynamic = pygame.Color("LightSlateGray")
        draw_options.shape_kinematic = pygame.Color("RoyalBlue")
        self.space.debug_draw(draw_options)
        # 清除凸分解在孔洞内的 debug draw 像素，确保预览与完整轮廓一致。
        object_polygon = self._polygon_at(self.current_pose())
        hole_pixel_polygons = []
        for interior in object_polygon.interiors:
            hole_pixel_polygons.append([
                pymunk.pygame_util.to_pygame((float(x), float(y)), surface)
                for x, y in np.asarray(interior.coords)[:-1]
            ])
        for points in hole_pixel_polygons:
            pygame.draw.polygon(surface, pygame.Color("white"), points)
        return surface

    def _render_image(self, width: int, height: int):
        screen = self._draw()
        image = np.transpose(np.array(pygame.surfarray.pixels3d(screen)), axes=(1, 0, 2))
        if (width, height) != image.shape[:2][::-1]:
            image = cv2.resize(image, (width, height))
        return image.astype(np.uint8)

    def render(self):
        screen = self._draw()
        if self.render_mode == "rgb_array":
            return self._render_image(self.visualization_width, self.visualization_height)
        if self.render_mode == "human":
            if self.window is None:
                pygame.init(); pygame.display.init()
                self.window = pygame.display.set_mode((int(self.world_size), int(self.world_size)))
                self.clock = pygame.time.Clock()
            self.window.blit(screen, screen.get_rect())
            pygame.event.pump(); pygame.display.update()
            self.clock.tick(self.metadata["render_fps"])
            return None
        return None

    def save_episode(self, path: str | Path) -> None:
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        contacts = np.array([
            [event.substep, *event.object_point, *event.tool_point,
             *event.normal_object_to_tool, *event.impulse_on_object, event.distance]
            for event in self.contact_events
        ], dtype=np.float64) if self.contact_events else np.empty((0, 10), dtype=np.float64)
        np.savez_compressed(path, states=np.asarray(self.state_history),
                            substep_states=np.asarray(self.substep_history),
                            actions=np.asarray(self.action_history), contacts=contacts,
                            goal_pose=self.goal_pose, object_pose=self.current_pose(),
                            tool_pose=self.tool_pose())

    def close(self):
        if self.window is not None:
            pygame.display.quit(); pygame.quit(); self.window = None
