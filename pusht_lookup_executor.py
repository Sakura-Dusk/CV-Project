"""从真实工具状态执行响应库法向原语；真实退离、无墙绕行与逐子步日志。"""

from __future__ import annotations

import heapq
import math
from typing import Callable

import numpy as np
import pymunk
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points, unary_union

from flow_contact_bank import (
    APPROACH_MAX, APPROACH_SPEED, CONTACT_TOLERANCE, DT, EPS, KP, KV,
    OUTLINE, PUSH_DISTANCE, PUSH_TARGETS, RADIUS, TARGET_SUBSTEPS,
    rotation,
)
from pusht_rhp_adapter import PushTContactEnv
from pusht_rhp_visualize import ContactAwareExecutor


def remove_walls(env: PushTContactEnv) -> int:
    """只移除物理静态墙；执行器自身不使用有边界的旧 transit planner。"""
    walls = [shape for shape in env.space.shapes
             if isinstance(shape, pymunk.Segment)
             and shape.body.body_type == pymunk.Body.STATIC]
    if walls:
        env.space.remove(*walls)
    return len(walls)


def make_bank_env(seed: int = 0, render_mode: str = "rgb_array") -> PushTContactEnv:
    """只在创建环境时 reset；之后的执行器绝不修改 body 位姿或速度。"""
    env = PushTContactEnv(obs_type="state", render_mode=render_mode, damping=0.0)
    env.control_hz, env.k_p, env.k_v = 30, KP, KV
    env.reset(seed=seed)
    remove_walls(env)
    return env


class _ExecutionFailure(RuntimeError):
    pass


class _TaskSuccess(RuntimeError):
    """仅在受监测的prepare/execute内部截断实际控制，不代表完成90步原语。"""


class BankPrimitiveExecutor(ContactAwareExecutor):
    """contact 点决定内法向，接触后严格执行响应库的90个物理子步。

    env 的 history 每个物理子步记录一项，contact_events.step 与这些 action
    索引对齐。substep_history / contact_log 另含实际时间和物体侧接触。
    发生空移误触或物体在原语前移动时返回 False，调用者应重新观察并查询。
    """

    def __init__(self, env: PushTContactEnv, frame_callback: Callable | None = None,
                 allowed_push_distances=(20.0,), stop_on_success=False,
                 success_check_substeps=3) -> None:
        super().__init__(env)
        distances = np.asarray(allowed_push_distances, dtype=float)
        if (distances.ndim != 1 or not len(distances) or not np.isfinite(distances).all()
                or not np.isin(distances, [2., 5., 10., 20.]).all()
                or len(np.unique(distances)) != len(distances)):
            raise ValueError("allowed_push_distances必须为2/5/10/20中不重复的非空序列")
        if (isinstance(success_check_substeps, (bool, np.bool_))
                or not isinstance(success_check_substeps, (int, np.integer))
                or success_check_substeps < 1):
            raise ValueError("success_check_substeps必须为正整数")
        self.allowed_push_distances = tuple(float(d) for d in distances)
        self.stop_on_success = bool(stop_on_success)
        self.success_check_substeps = int(success_check_substeps)
        self.first_hit: dict | None = None
        self.first_hit_success = False
        self.last_verification_result: dict = {}
        self._monitor_active = False
        self._monitor_suspended = False
        self._verification_active = False
        self.frame_callback = frame_callback
        self.walls_removed = remove_walls(env)
        env.k_p, env.k_v, env.control_hz = KP, KV, 30
        if abs(env.dt - DT) > 1e-12 or env.space.damping != 0:
            raise ValueError("响应库原语要求 dt=.01、damping=0")
        tool = list(env.agent.shapes)
        if (len(tool) != 1 or not isinstance(tool[0], pymunk.Circle)
                or abs(tool[0].radius - RADIUS) > 1e-12
                or env.agent.body_type != pymunk.Body.KINEMATIC):
            raise ValueError("响应库原语要求半径15的kinematic圆工具")
        if any(shape.friction != 0 for shape in [*env.block.shapes, *tool]):
            raise ValueError("响应库原语要求工具与物体shape接触摩擦为0")
        if (abs(env.block.mass - 1.0) > 1e-12 or abs(env.block.moment - 3000.0) > 1e-9
                or not np.allclose(env.block.center_of_gravity, [0.0, 45.0], rtol=0, atol=1e-12)):
            raise ValueError("响应库原语要求legacy T质量/惯量/局部质心为1/3000/(0,45)")
        self.tool_shape = tool[0]
        self.safety_margin = 1.0
        self.transit_speed = 50.0
        self.position_tolerance = 0.015
        self.speed_tolerance = 0.015
        self.precontact_position_tolerance = 1e-5
        self.precontact_speed_tolerance = 1e-4
        self.query_drift_tolerance = 0.02
        self.contact_tolerance = CONTACT_TOLERANCE
        self.substep_history: list[dict] = []
        self.contact_log: list[dict] = []
        self.last_result: dict = {}
        self.last_prepare_result: dict = {}
        self.total_substeps = 0
        self.simulation_time = float(getattr(env, "simulation_time", 0.0))
        self.env.simulation_time = self.simulation_time
        self.env.history_resolution = "physical_substep_dt_0.01"
        self._adapter_input = self._prediction = None
        self._phase = "IDLE"
        self._step_events: list[dict] = []
        self._install_collision_logger()

    def reset(self) -> None:
        """清执行器日志和状态，不 reset 环境、不挪 body。"""
        super().reset()
        self.substep_history = []
        self.contact_log = []
        self.last_result = {}
        self.last_prepare_result = {}
        self.first_hit = None
        self.first_hit_success = False
        self.last_verification_result = {}
        self._monitor_active = False
        self._monitor_suspended = False
        self._verification_active = False
        self.total_substeps = 0
        self.simulation_time = float(getattr(self.env, "simulation_time", 0.0))
        self._adapter_input = self._prediction = None
        self._phase = "IDLE"
        self._step_events = []
        self._install_collision_logger()

    def _install_collision_logger(self) -> None:
        self.env.collision_handeler.post_solve = self._collision

    def _collision(self, arbiter, space, data) -> None:
        # 兼容原draw/save_episode；其旧字段为中点与raw normal，另存严格字段。
        self.env._handle_collision(arbiter, space, data)
        sa, sb = arbiter.shapes
        block_a = any(sa is shape for shape in self.env.block.shapes)
        block_b = any(sb is shape for shape in self.env.block.shapes)
        if not ((block_a and sb is self.tool_shape) or (block_b and sa is self.tool_shape)):
            return
        contact = arbiter.contact_point_set
        points = []
        for pair in contact.points:
            po = pair.point_a if block_a else pair.point_b
            pt = pair.point_b if block_a else pair.point_a
            points.append(dict(object_point=list(po), tool_point=list(pt),
                               object_point_local=list(self.env.block.world_to_local(po)),
                               distance=float(pair.distance)))
        event = dict(
            substep=self.total_substeps, simulation_time=self.simulation_time + DT,
            env_action_index=int(self.env._active_step), phase=self._phase,
            outward_normal=(np.asarray(contact.normal) * (1 if block_a else -1)).tolist(),
            total_impulse_on_shape_a=list(arbiter.total_impulse),
            shape_a="block" if block_a else "tool", shape_b="block" if block_b else "tool",
            points=points,
        )
        self.contact_log.append(event)
        self._step_events.append(event)

    def _full_state(self) -> np.ndarray:
        block, tool = self.env.block, self.env.agent
        return np.array([*block.position, block.angle, *block.velocity, block.angular_velocity,
                         *tool.position, tool.angle, *tool.velocity, tool.angular_velocity])

    def _material_points(self) -> np.ndarray:
        # 同一固定轮廓材料身份；只用于执行诊断，不估计像素光流。
        return np.array([self.env.block.local_to_world(tuple(point)) for point in OUTLINE])

    def _polygon(self):
        return unary_union([Polygon([self.env.block.local_to_world(v) for v in shape.get_vertices()])
                            for shape in self.env.block.shapes])

    def _frame(self) -> None:
        if self.frame_callback is not None:
            self.frame_callback(self._adapter_input, self._prediction, self)
        elif self.env.render_mode == "human":
            self._draw(self._adapter_input, self._prediction)

    def _check_task_success(self, *, raise_on_hit=True) -> bool:
        """在调用方定义的检查时刻读取真实coverage；首次命中信息只写一次。"""
        if not self.stop_on_success or self._monitor_suspended:
            return False
        coverage = float(self.env._get_coverage())
        if self.first_hit is None and coverage > self.env.success_threshold:
            self.first_hit = dict(
                substep=self.total_substeps, simulation_time=self.simulation_time,
                coverage=coverage, pose=self._full_state()[:3].tolist(),
                state=self._full_state().tolist(), phase=self._phase,
                success_threshold=float(self.env.success_threshold),
                check_interval_substeps=self.success_check_substeps,
            )
            self.first_hit_success = True
        if self.first_hit is not None and raise_on_hit:
            self.state, self.status = "SUCCESS", "first online coverage hit; primitive truncated"
            self._frame()
            raise _TaskSuccess
        return self.first_hit is not None

    def _advance(self, target: np.ndarray, phase: str) -> list[dict]:
        if (self.stop_on_success and self._monitor_active and not self._monitor_suspended
                and self.first_hit is not None):
            raise _TaskSuccess
        target = np.asarray(target, dtype=np.float64)
        if target.shape != (2,) or not np.isfinite(target).all():
            raise _ExecutionFailure("nonfinite_control_target")
        self._phase = phase
        self.state = phase
        self._step_events = []
        self.total_substeps += 1
        tool = self.env.agent
        velocity = np.asarray(tool.velocity)
        acceleration = KP * (target - np.asarray(tool.position)) - KV * velocity
        tool.velocity = tuple(velocity + acceleration * DT)
        self.env._last_action = target.copy()
        self.env.n_contact_points = 0
        self.env.space.step(DT)
        self.simulation_time += DT
        self.env.simulation_time = self.simulation_time
        self.env.action_history.append(target.copy())
        self.env.state_history.append(self.env.get_obs().copy())
        self.env._active_step += 1
        sample = dict(substep=self.total_substeps, simulation_time=self.simulation_time,
                      phase=phase, state=self._full_state().tolist(), target=target.tolist(),
                      contact_count=len(self._step_events), success_checked=False)
        if self._verification_active:
            sample["coverage"] = float(self.env._get_coverage())
        self.substep_history.append(sample)
        if (self.stop_on_success and self._monitor_active and not self._monitor_suspended
                and self.total_substeps % self.success_check_substeps == 0):
            sample["success_checked"] = True
            sample["coverage"] = float(self.env._get_coverage())
            self._check_task_success()
        if self.total_substeps % TARGET_SUBSTEPS == 0:
            self._frame()
        return self._step_events

    def stop_and_verify(self, **kwargs) -> dict:
        """首次命中后的制动/退离诊断；不继续规划或恢复任务。"""
        return self.verify_stable_success(**kwargs)

    def verify_stable_success(self, brake_substeps=30, verify_substeps=180,
                              stable_substeps=30) -> dict:
        """真实PD制动、退离后检查最后连续0.3s；不改位姿或直接清零速度。"""
        if any(isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1
               for n in (brake_substeps, verify_substeps, stable_substeps)):
            raise ValueError("制动/验证/稳定窗口的子步数必须为正整数")
        if verify_substeps < stable_substeps:
            raise ValueError("verify_substeps不能小于stable_substeps")
        start, initial = self.total_substeps, self._full_state()
        start_coverage = float(self.env._get_coverage())
        result = dict(
            role="post_first_hit_physical_stop_probe", first_hit_success=self.first_hit_success,
            first_hit=None if self.first_hit is None else dict(self.first_hit),
            stable_success=False, failure=None, initial_state=initial.tolist(),
            start_substep=start, start_time=self.simulation_time, start_coverage=start_coverage,
            pusher_teleports=0, block_teleports=0, response_bank_comparable=False,
            stable_window_substeps=int(stable_substeps), stable_window_seconds=stable_substeps * DT,
            thresholds=dict(coverage=float(self.env.success_threshold), body_speed_px_s=1e-7,
                            body_angular_speed_rad_s=1e-8, tool_speed_px_s=1e-4),
        )
        self.last_verification_result = result
        old_suspended, old_active = self._monitor_suspended, self._monitor_active
        self._monitor_suspended, self._verification_active = True, True
        self._monitor_active = False
        stable_run = 0
        try:
            # 将PD目标固定在当下真实圆心；不将速度赋0，制动期间运动如实记录。
            target = np.asarray(self.env.agent.position).copy()
            self.status = "braking at actual tool position after first hit"
            for _ in range(brake_substeps):
                self._advance(target, "BRAKE")
            self._retreat()
            target = np.asarray(self.env.agent.position).copy()
            self.status = "verifying coverage and stationary body/tool after retreat"
            for _ in range(verify_substeps):
                self._advance(target, "VERIFY")
                state = self._full_state()
                coverage = self.substep_history[-1]["coverage"]
                steady = (coverage > self.env.success_threshold
                          and np.linalg.norm(state[3:5]) <= 1e-7 and abs(state[5]) <= 1e-8
                          and np.linalg.norm(state[9:11]) <= 1e-4)
                stable_run = stable_run + 1 if steady else 0
                if stable_run >= stable_substeps:
                    break
            result["stable_success"] = bool(self.first_hit_success and stable_run >= stable_substeps)
            self.state, self.status = "VERIFIED", ("stable success after physical stop" if result["stable_success"]
                                                   else "first hit retained; stable success not established")
        except _ExecutionFailure as error:
            result["failure"] = str(error)
            self.status = str(error)
        finally:
            samples = self.substep_history[start:]
            coverages = [start_coverage] + [sample["coverage"] for sample in samples]
            tail = [sample["coverage"] for sample in samples[-stable_substeps:]]
            result.update(
                end_substep=self.total_substeps, end_time=self.simulation_time,
                n_total=self.total_substeps - start, end_state=self._full_state().tolist(),
                end_coverage=float(self.env._get_coverage()),
                minimum_coverage=float(min(coverages)), maximum_coverage=float(max(coverages)),
                tail_minimum_coverage=float(min(tail)) if tail else start_coverage,
                stable_tail_substeps=stable_run,
                phase_counts={phase: sum(sample["phase"] == phase for sample in samples)
                              for phase in ("BRAKE", "RETRACT", "SETTLE", "VERIFY")},
            )
            self._monitor_suspended, self._monitor_active = old_suspended, old_active
            self._verification_active = False
            self._frame()
        return result

    def _move_segment(self, end: np.ndarray, phase: str, allow_contact: bool = False,
                      tight: bool = False) -> None:
        start = np.asarray(self.env.agent.position).copy()
        distance = float(np.linalg.norm(end - start))
        cycles = max(1, math.ceil(distance / (self.transit_speed * DT * TARGET_SUBSTEPS)))
        self.status = "retreating from object" if phase == "RETRACT" else "tracking collision-free path"

        def step(target):
            events = self._advance(target, phase)
            if events and not allow_contact:
                raise _ExecutionFailure("unexpected_contact_during_" + phase.lower())

        for index in range(1, cycles + 1):
            target = start + index / cycles * (end - start)
            for _ in range(TARGET_SUBSTEPS):
                step(target)
        pos_tol = self.precontact_position_tolerance if tight else self.position_tolerance
        speed_tol = self.precontact_speed_tolerance if tight else self.speed_tolerance
        for _ in range(420):
            position_error = np.linalg.norm(np.asarray(self.env.agent.position) - end)
            speed = np.linalg.norm(self.env.agent.velocity)
            if position_error <= pos_tol and speed <= speed_tol:
                return
            step(end)
        raise _ExecutionFailure("pd_tracking_timeout_" + phase.lower())

    def _retreat(self) -> None:
        polygon = self._polygon()
        start = np.asarray(self.env.agent.position).copy()
        distance = polygon.distance(Point(start))
        if polygon.contains(Point(start)):
            raise _ExecutionFailure("tool_center_inside_object")
        if distance >= RADIUS + 6.0:
            # 远离物体时也通过物理PD消除残余工具速度。
            self._move_segment(start, "SETTLE", tight=False)
            return
        nearest = np.array(nearest_points(Point(start), polygon)[1].coords[0])
        outward = start - nearest
        if np.linalg.norm(outward) < 1e-8:
            raise _ExecutionFailure("undefined_retract_direction")
        outward /= np.linalg.norm(outward)
        directions = [outward]
        if self.last_push_direction is not None:
            directions.insert(0, -self.last_push_direction)
        directions.extend(rotation(angle) @ outward for angle in np.linspace(-np.pi, np.pi, 33))
        choices = []
        for direction in directions:
            direction = np.asarray(direction) / np.linalg.norm(direction)
            for travel in (12.0, 24.0, 40.0, 64.0):
                samples = start + np.linspace(0, travel, 65)[:, None] * direction
                clearances = np.array([polygon.distance(Point(p)) for p in samples])
                if (clearances[-1] >= RADIUS + 7
                        and clearances.min() >= distance - .02
                        and np.min(np.diff(clearances)) >= -.02):
                    choices.append((travel, -float(direction @ outward), samples[-1]))
                    break
        if not choices:
            raise _ExecutionFailure("no_safe_retract_ray")
        choices.sort(key=lambda item: (item[0], item[1]))
        target = choices[0][2]
        self.last_transit_path = np.array([start, target])
        self._move_segment(target, "RETRACT", allow_contact=True)
        if self._polygon().distance(Point(self.env.agent.position)) < RADIUS + 5:
            raise _ExecutionFailure("insufficient_retract_clearance")

    def _visibility_path(self, start: np.ndarray, goal: np.ndarray) -> np.ndarray:
        polygon = self._polygon()
        clearance = RADIUS + self.safety_margin
        if min(polygon.distance(Point(start)), polygon.distance(Point(goal))) < clearance - 1e-6:
            raise _ExecutionFailure("transit_endpoint_has_insufficient_clearance")
        obstacle = polygon.buffer(clearance, join_style=2)
        if obstacle.geom_type != "Polygon":
            raise _ExecutionFailure("unsupported_transit_obstacle")
        vertices = np.asarray(obstacle.exterior.coords[:-1])
        nodes = [np.asarray(start), np.asarray(goal)]
        for point in vertices:
            if all(np.linalg.norm(point - existing) > 1e-8 for existing in nodes):
                nodes.append(point)
        nodes = np.array(nodes)
        neighbors = [[] for _ in nodes]
        for a in range(len(nodes)):
            for b in range(a + 1, len(nodes)):
                line = LineString([nodes[a], nodes[b]])
                if polygon.distance(line) >= clearance - 1e-7:
                    cost = float(np.linalg.norm(nodes[a] - nodes[b]))
                    neighbors[a].append((b, cost))
                    neighbors[b].append((a, cost))
        costs = np.full(len(nodes), np.inf)
        costs[0] = 0
        previous = np.full(len(nodes), -1, dtype=int)
        queue = [(0.0, 0)]
        while queue:
            cost, index = heapq.heappop(queue)
            if cost > costs[index] + 1e-10:
                continue
            if index == 1:
                break
            for other, extra in neighbors[index]:
                proposed = cost + extra
                if proposed < costs[other] - 1e-10:
                    costs[other], previous[other] = proposed, index
                    heapq.heappush(queue, (proposed, other))
        if not np.isfinite(costs[1]):
            raise _ExecutionFailure("no_collision_free_transit_path")
        route, index = [], 1
        while index >= 0:
            route.append(nodes[index])
            index = previous[index]
        return np.array(route[::-1])

    def _contact_geometry(self, world_contact: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        local = np.asarray(self.env.block.world_to_local(tuple(world_contact)))
        next_vertices = np.roll(OUTLINE, -1, axis=0)
        edges = next_vertices - OUTLINE
        fractions = np.clip(np.sum((local - OUTLINE) * edges, axis=1) / np.sum(edges * edges, axis=1), 0, 1)
        projections = OUTLINE + fractions[:, None] * edges
        edge = int(np.argmin(np.linalg.norm(local - projections, axis=1)))
        if np.linalg.norm(local - projections[edge]) > self.contact_tolerance:
            raise _ExecutionFailure("predicted_contact_off_boundary")
        if fractions[edge] < 1e-6 or fractions[edge] > 1 - 1e-6:
            raise _ExecutionFailure("predicted_contact_at_ambiguous_corner")
        normal = np.array([edges[edge, 1], -edges[edge, 0]]) / np.linalg.norm(edges[edge])
        return projections[edge], normal

    def prepare_for_observation(self) -> bool:
        """先真实退离并静止，再由调用者观察/生成下一条query。

        退离产生的物体运动属于本阶段的真实动力学，允许发生；空移和接近期间
        的意外接触仍失败。此方法不生成contact、不更新last_result。
        """
        self._adapter_input = self._prediction = None
        self._install_collision_logger()
        start, event_start = self.total_substeps, len(self.contact_log)
        initial = self._full_state()
        initial_points = self._material_points()
        result = dict(success=False, failure=None, start_substep=start,
                      initial_state=initial.tolist(), initial_time=self.simulation_time,
                      pusher_teleports=0, block_teleports=0)
        self.last_prepare_result = result
        previous_monitor = self._monitor_active
        self._monitor_active = True
        try:
            self._phase = "PREPARE"
            self._check_task_success()
            self._retreat()
            target = np.asarray(self.env.agent.position).copy()
            stable = 0
            for _ in range(420):
                if self._advance(target, "SETTLE"):
                    raise _ExecutionFailure("unexpected_contact_during_prepare_settle")
                stationary = (np.linalg.norm(self.env.block.velocity) <= 1e-7
                              and abs(self.env.block.angular_velocity) <= 1e-8
                              and np.linalg.norm(self.env.agent.velocity) <= self.precontact_speed_tolerance
                              and np.linalg.norm(np.asarray(self.env.agent.position) - target)
                              <= self.precontact_position_tolerance)
                stable = stable + 1 if stationary else 0
                if stable >= 2:
                    break
            else:
                raise _ExecutionFailure("prepare_stationary_timeout")
            result["success"] = True
            self.state, self.status = "READY", "stationary scene ready for fresh observation"
        except _TaskSuccess:
            result["success"] = True
            result["interrupted_by_task_success"] = True
        except _ExecutionFailure as error:
            result["failure"] = str(error)
            self.status = str(error)
        finally:
            samples = self.substep_history[start:]
            result.update(
                end_substep=self.total_substeps, n_total=self.total_substeps - start,
                n_retract=sum(s["phase"] == "RETRACT" for s in samples),
                n_settle=sum(s["phase"] == "SETTLE" for s in samples),
                end_state=self._full_state().tolist(), end_time=self.simulation_time,
                contact_event_count=len(self.contact_log) - event_start,
                object_drift_max_px=float(np.max(np.linalg.norm(self._material_points() - initial_points, axis=1))),
                first_hit_success=self.first_hit_success,
                first_hit=None if self.first_hit is None else dict(self.first_hit),
            )
            self._monitor_active = previous_monitor
            self._frame()
        return bool(result["success"])

    def execute(self, adapter_input, prediction) -> bool:
        self._adapter_input, self._prediction = adapter_input, prediction
        self._install_collision_logger()
        start_substep, start_event = self.total_substeps, len(self.contact_log)
        start_state = self._full_state()
        observed_points = self._material_points()
        result = dict(
            success=False, stopped=False, failure=None, observation_state=start_state.tolist(),
            observation_time=self.simulation_time, start_substep=start_substep,
            history_resolution="physical_substep_dt_0.01",
            stop_rule="无接触PD等待，物体速度<=1e-7和角速度<=1e-8；预接触工具速度<=1e-4px/s",
            pusher_teleports=0, block_teleports=0, primitive_version="normal_approach_then_20px_90substeps_v1",
            n_retract=0, n_transit=0, n_settle=0, n_approach=0, n_push=0,
            first_contact_state=None, primitive_initial_state=None,
            primitive_completed=False, response_bank_comparable=False,
            first_hit_success=False, first_hit=None,
        )
        self.last_result = result
        previous_monitor = self._monitor_active
        self._monitor_active = True
        try:
            self._phase = "OBSERVE"
            self._check_task_success()
            predicted_distance = float(prediction.push_distance)
            if not np.isfinite(predicted_distance) or predicted_distance < 0:
                raise _ExecutionFailure("invalid_push_distance")
            distance = (PUSH_DISTANCE if self.allowed_push_distances == (20.0,)
                        else predicted_distance)
            if predicted_distance != 0 and not any(np.isclose(distance, d, rtol=0, atol=1e-8)
                                                    for d in self.allowed_push_distances):
                raise _ExecutionFailure("push_distance_not_in_allowed_set")
            result["command_distance_px"] = 0.0 if predicted_distance == 0 else distance
            result["allowed_push_distances_px"] = list(self.allowed_push_distances)
            if distance != 20.:
                result["primitive_version"] = f"normal_approach_then_{distance:g}px_90substeps_v1"
            query_pose = np.asarray(adapter_input.current_pose, dtype=np.float64)
            if query_pose.shape != (3,) or not np.isfinite(query_pose).all():
                raise _ExecutionFailure("invalid_query_pose")
            query_points = OUTLINE @ rotation(float(query_pose[2])).T + query_pose[:2]
            if np.max(np.linalg.norm(query_points - observed_points, axis=1)) > self.query_drift_tolerance:
                raise _ExecutionFailure("object_moved_since_query_reobserve")
            visible_flow = np.asarray(adapter_input.point_motion_2d, dtype=np.float64)
            if (visible_flow.ndim != 2 or visible_flow.shape[-1] != 2
                    or not len(visible_flow) or not np.isfinite(visible_flow).all()):
                raise _ExecutionFailure("invalid_visible_reference_flow")
            visible_rms = float(np.sqrt(np.mean(np.sum(visible_flow * visible_flow, axis=1))))
            result["visible_flow_rms_px"] = visible_rms
            explicit_stop = bool(getattr(prediction, "stopped", False)
                                 or getattr(prediction, "stop_requested", False)
                                 or predicted_distance == 0)
            if visible_rms <= .5 or explicit_stop:
                result["stopped"] = True
                result["stop_reason"] = "visible_flow_rms_le_0.5px" if visible_rms <= .5 else "explicit_stop_prediction"
                self.state, self.status = "STOP", result["stop_reason"]
                return False
            local_contact, local_normal = self._contact_geometry(np.asarray(prediction.contact_point))
            self._retreat()
            if np.max(np.linalg.norm(self._material_points() - observed_points, axis=1)) > self.query_drift_tolerance:
                raise _ExecutionFailure("object_moved_during_retract_reobserve")
            # 静止判据仅通过真实物理积分满足，绝不直接归零速度。
            fixed_target = np.asarray(self.env.agent.position).copy()
            for _ in range(60):
                if (np.linalg.norm(self.env.block.velocity) <= 1e-7
                        and abs(self.env.block.angular_velocity) <= 1e-8):
                    break
                if self._advance(fixed_target, "SETTLE"):
                    raise _ExecutionFailure("unexpected_contact_during_settle")
            else:
                raise _ExecutionFailure("object_not_stationary")
            if np.max(np.linalg.norm(self._material_points() - observed_points, axis=1)) > self.query_drift_tolerance:
                raise _ExecutionFailure("object_moved_while_settling_reobserve")
            contact = np.asarray(self.env.block.local_to_world(tuple(local_contact)))
            normal = rotation(float(self.env.block.angle)) @ local_normal
            pre = contact + (RADIUS + EPS) * normal
            # 预接触圆工具扫掠必须合法；凹部由真实轮廓几何判断。
            polygon = self._polygon()
            approach_segment = LineString([pre, contact + RADIUS * normal])
            if polygon.distance(approach_segment) < RADIUS - 1e-7:
                raise _ExecutionFailure("contact_not_reachable_by_round_tool")
            path = self._visibility_path(np.asarray(self.env.agent.position), pre)
            self.last_transit_path = path.copy()
            for index, end in enumerate(path[1:]):
                self._move_segment(end, "TRANSIT", tight=index == len(path) - 2)
            # 零长度路由也必须通过真实PD将速度收敛。
            if len(path) == 1:
                self._move_segment(pre, "TRANSIT", tight=True)
            if np.max(np.linalg.norm(self._material_points() - observed_points, axis=1)) > self.query_drift_tolerance:
                raise _ExecutionFailure("object_moved_during_transit_reobserve")
            if np.linalg.norm(self.env.block.velocity) > 1e-7 or abs(self.env.block.angular_velocity) > 1e-8:
                raise _ExecutionFailure("object_not_stationary_before_primitive")
            result["primitive_initial_state"] = self._full_state().tolist()
            result["primitive_initial_time"] = self.simulation_time
            result["primitive_start_substep"] = self.total_substeps
            result["precontact_target"] = pre.tolist()
            result["precontact_position_error_px"] = float(np.linalg.norm(np.asarray(self.env.agent.position) - pre))
            result["precontact_tool_speed_px_s"] = float(np.linalg.norm(self.env.agent.velocity))
            result["candidate_local"] = local_contact.tolist()
            result["normal_local"] = local_normal.tolist()
            inward = -normal
            initial_points = self._material_points()
            initial_pose = self._full_state()[:3]
            first_events = None
            first_points = None
            self.status = "approaching expected boundary"
            for cycle in range(1, APPROACH_MAX // TARGET_SUBSTEPS + 1):
                target = pre + inward * APPROACH_SPEED * DT * TARGET_SUBSTEPS * cycle
                for _ in range(TARGET_SUBSTEPS):
                    events = self._advance(target, "APPROACH")
                    result["n_approach"] += 1
                    if events:
                        first_events = events
                        result["first_contact_state"] = self._full_state().tolist()
                        result["first_contact_substep"] = self.total_substeps
                        result["first_contact_time"] = self.simulation_time
                        result["previous_pd_target"] = target.tolist()
                        first_points = self._material_points()
                        break
                if first_events is not None:
                    break
            if first_events is None:
                raise _ExecutionFailure("no_contact_timeout")
            all_points = [point for event in first_events for point in event["points"]]
            contact_error = min(np.linalg.norm(np.array(point["object_point_local"]) - local_contact)
                                for point in all_points)
            result["first_contact_local_error_px"] = float(contact_error)
            if contact_error > self.contact_tolerance:
                raise _ExecutionFailure("first_contact_mismatch")
            if len(all_points) != 1:
                raise _ExecutionFailure("initial_multi_contact")
            center = np.asarray(self.env.agent.position).copy()
            self.last_push_direction = inward.copy()
            self.last_contact_point = contact.copy()
            self.status = f"executing fixed {distance:g}px / 90-substep push"
            for k in range(1, PUSH_TARGETS + 1):
                target = center + k / PUSH_TARGETS * distance * inward
                for _ in range(TARGET_SUBSTEPS):
                    self._advance(target, "PUSH")
                    result["n_push"] += 1
            self.last_push_direction = inward.copy()
            self.last_contact_point = contact.copy()
            result["success"] = True
            result["primitive_completed"] = True
            result["response_bank_comparable"] = True
            result["initial_pose"] = initial_pose.tolist()
            result["end_pose"] = self._full_state()[:3].tolist()
            result["flow_exec_vertices"] = (self._material_points() - initial_points).tolist()
            result["flow_approach_vertices"] = (first_points - initial_points).tolist()
            result["flow_post_vertices"] = (self._material_points() - first_points).tolist()
            result["flow_material_points_local"] = OUTLINE.tolist()
            result["n_primitive"] = result["n_approach"] + result["n_push"]
            last_event = self.contact_log[-1] if self.contact_log else None
            result["early_detach"] = bool(last_event is None or self.total_substeps - last_event["substep"] > 9)
            self.status = "fixed primitive completed"
        except _TaskSuccess:
            result["success"] = True
            result["interrupted_by_task_success"] = True
        except _ExecutionFailure as error:
            result["failure"] = str(error)
            self.status = str(error)
        finally:
            phase_samples = self.substep_history[start_substep:]
            result["n_retract"] = sum(s["phase"] == "RETRACT" for s in phase_samples)
            result["n_transit"] = sum(s["phase"] == "TRANSIT" for s in phase_samples)
            result["n_settle"] = sum(s["phase"] == "SETTLE" for s in phase_samples)
            # 在线检查可能在_advance返回前截断，因此计数以真实已记录子步为准。
            result["n_approach"] = sum(s["phase"] == "APPROACH" for s in phase_samples)
            result["n_push"] = sum(s["phase"] == "PUSH" for s in phase_samples)
            result["n_primitive"] = result["n_approach"] + result["n_push"]
            if (result["n_push"] == PUSH_TARGETS * TARGET_SUBSTEPS
                    and result["first_contact_state"] is not None):
                # 首次命中恰在第90子步时，完整终态仍可与该推距的库响应比较。
                result["primitive_completed"] = True
                result["response_bank_comparable"] = True
            result["end_state"] = self._full_state().tolist()
            result["end_time"] = self.simulation_time
            result["end_substep"] = self.total_substeps
            result["n_total"] = self.total_substeps - start_substep
            result["contact_event_count"] = len(self.contact_log) - start_event
            result["contact_log_start"] = start_event
            result["contact_log_end"] = len(self.contact_log)
            result["object_observation_drift_max_px"] = float(np.max(np.linalg.norm(self._material_points() - observed_points, axis=1)))
            result["last_transit_path"] = None if self.last_transit_path is None else self.last_transit_path.tolist()
            result["first_hit_success"] = self.first_hit_success
            result["first_hit"] = None if self.first_hit is None else dict(self.first_hit)
            if result["primitive_initial_state"] is not None:
                primitive_pose = np.asarray(result["primitive_initial_state"][:3])
                primitive_points = OUTLINE @ rotation(primitive_pose[2]).T + primitive_pose[:2]
                result["initial_pose"] = primitive_pose.tolist()
                result["end_pose"] = self._full_state()[:3].tolist()
                result["flow_exec_vertices"] = (self._material_points() - primitive_points).tolist()
                result["flow_material_points_local"] = OUTLINE.tolist()
                if result["first_contact_state"] is not None:
                    contact_pose = np.asarray(result["first_contact_state"][:3])
                    contact_points = OUTLINE @ rotation(contact_pose[2]).T + contact_pose[:2]
                    result["flow_approach_vertices"] = (contact_points - primitive_points).tolist()
                    result["flow_post_vertices"] = (self._material_points() - contact_points).tolist()
            result["requires_reobservation"] = not result["success"] and not result["stopped"]
            self._monitor_active = previous_monitor
            self._frame()
        return bool(result["success"])
