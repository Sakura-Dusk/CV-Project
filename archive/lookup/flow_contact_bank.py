"""采集固定 T、固定法向短推的最小响应库；无渲染、无模型推理。"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np
import pymunk
from gym_pusht.envs.pusht import PushTEnv
from shapely.geometry import Point, Polygon


OUTLINE = np.array(
    [(-60, 0), (60, 0), (60, 30), (15, 30), (15, 120),
     (-15, 120), (-15, 30), (-60, 30)], dtype=np.float64,
)
INITIAL_POSE = np.array([256.0, 196.0, 0.0])
DT, KP, KV, RADIUS = 0.01, 50.0, 14.0, 15.0
EPS, APPROACH_SPEED, APPROACH_MAX = 2.0, 10.0, 60
PUSH_TARGETS, TARGET_SUBSTEPS, PUSH_DISTANCE = 30, 3, 20.0
CONTACT_TOLERANCE, CORNER_MARGIN = 2.0, 2.0
N, K = 128, 64


def rotation(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]])


def json_write(path: Path, value: dict | list) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def boundary_data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    edge_vectors = np.roll(OUTLINE, -1, axis=0) - OUTLINE
    lengths = np.linalg.norm(edge_vectors, axis=1)
    normals = np.column_stack((edge_vectors[:, 1], -edge_vectors[:, 0])) / lengths[:, None]
    return edge_vectors, lengths, normals


def make_geometry() -> dict:
    """半格材料点；按圆工具可达的平滑边段弧长配置 64 候选。"""
    vectors, lengths, normals = boundary_data()
    cumulative = np.r_[0.0, np.cumsum(lengths)]
    material_s = (np.arange(N) + 0.5) * cumulative[-1] / N
    edge_ids = np.searchsorted(cumulative[1:], material_s, side="right")
    fractions = (material_s - cumulative[edge_ids]) / lengths[edge_ids]
    material = OUTLINE[edge_ids] + fractions[:, None] * vectors[edge_ids]
    polygon = Polygon(OUTLINE)
    intervals = []

    def legal(edge: int, s: float) -> bool:
        contact = OUTLINE[edge] + s / lengths[edge] * vectors[edge]
        # 全部接近圆心均在预接触点与初触圆心之间；不进入凹部邻边。
        return all(polygon.distance(Point(contact + (RADIUS + gap) * normals[edge]))
                   >= RADIUS - 1e-8 for gap in (0.0, EPS / 2, EPS))

    for edge, length in enumerate(lengths):
        grid = np.linspace(CORNER_MARGIN, length - CORNER_MARGIN, 2049)
        valid = np.array([legal(edge, float(s)) for s in grid])
        starts = np.flatnonzero(valid & ~np.r_[False, valid[:-1]])
        ends = np.flatnonzero(valid & ~np.r_[valid[1:], False])
        for start, end in zip(starts, ends):
            lo, hi = float(grid[start]), float(grid[end])
            if start:
                bad, good = float(grid[start - 1]), lo
                for _ in range(35):
                    mid = (bad + good) / 2
                    if legal(edge, mid):
                        good = mid
                    else:
                        bad = mid
                lo = good
            if end < len(grid) - 1:
                good, bad = hi, float(grid[end + 1])
                for _ in range(35):
                    mid = (good + bad) / 2
                    if legal(edge, mid):
                        good = mid
                    else:
                        bad = mid
                hi = good
            if hi > lo:
                intervals.append({"edge_id": edge, "s_edge_start": lo, "s_edge_end": hi})
    interval_lengths = np.array([i["s_edge_end"] - i["s_edge_start"] for i in intervals])
    # 各合法区间至少一候选，其余按剩余长度分配；平局规则按区间顺序。
    raw = interval_lengths / interval_lengths.sum() * (K - len(intervals))
    counts = 1 + np.floor(raw).astype(int)
    for index in np.argsort(-(raw - np.floor(raw)), kind="stable")[:K - counts.sum()]:
        counts[index] += 1
    candidates, candidate_ids, candidate_s = [], [], []
    for interval, count in zip(intervals, counts):
        edge = interval["edge_id"]
        samples = interval["s_edge_start"] + (np.arange(count) + 0.5) / count * (
            interval["s_edge_end"] - interval["s_edge_start"])
        interval["candidate_count"] = int(count)
        for s in samples:
            assert legal(edge, float(s))
            candidates.append(OUTLINE[edge] + s / lengths[edge] * vectors[edge])
            candidate_ids.append(edge)
            candidate_s.append(cumulative[edge] + s)
    candidates = np.asarray(candidates)
    candidate_ids = np.asarray(candidate_ids, dtype=np.int32)
    world_material = material @ rotation(INITIAL_POSE[2]).T + INITIAL_POSE[:2]
    return dict(
        outline_local=OUTLINE, material_points_local=material,
        material_normals_local=normals[edge_ids], material_edge_id=edge_ids,
        material_arclength=material_s, initial_points=world_material,
        initial_normals=normals[edge_ids], candidates_local=candidates,
        candidate_normals_local=normals[candidate_ids],
        candidate_points=candidates + INITIAL_POSE[:2],
        candidate_normals=normals[candidate_ids], candidate_arclength=np.array(candidate_s),
        candidate_edge_id=candidate_ids, candidate_valid_mask=np.ones(K, dtype=bool),
        length_scale=np.linalg.norm(np.ptp(OUTLINE, axis=0)),
        initial_pose=INITIAL_POSE, center=world_material.mean(axis=0),
        pusher_radius=np.array(RADIUS), legal_intervals=intervals,
        corner_margin=np.array(CORNER_MARGIN),
    )


class Recorder:
    """直接执行物理子步，接触事件每 arbiter 一条，冲量不逐接触点复制。"""

    def __init__(self, material: np.ndarray, pose: np.ndarray, pusher: np.ndarray) -> None:
        self.env = PushTEnv(obs_type="state", render_mode="rgb_array", damping=0.0)
        # _setup 本身不推进物理；避免 legacy reset 的隐藏积分和碰撞缓存。
        self.env._setup()
        env = self.env
        walls = [shape for shape in env.space.shapes if isinstance(shape, pymunk.Segment)]
        env.space.remove(*walls)
        self.wall_count = sum(isinstance(s, pymunk.Segment) for s in env.space.shapes)
        assert self.wall_count == 0
        env.k_p, env.k_v, env.control_hz = KP, KV, 30
        env.block.angle = float(pose[2])
        env.block.position = tuple(pose[:2])
        env.agent.angle = 0.0
        env.agent.position = tuple(pusher)
        for body in (env.block, env.agent):
            body.velocity = (0.0, 0.0)
            body.angular_velocity = 0.0
            body.force = (0.0, 0.0)
            body.torque = 0.0
            env.space.reindex_shapes_for_body(body)
        env._last_action = None
        self.material = material
        self.states = [self.state()]
        self.targets: list[np.ndarray] = []
        self.phases: list[int] = []
        self.events: list[dict] = []
        self.step_number = 0
        self.block_shapes = list(env._block_shapes)
        self.agent_shape = next(iter(env.agent.shapes))
        self.shape_ids = {id(self.agent_shape): 0}
        self.shape_ids.update({id(s): i + 1 for i, s in enumerate(self.block_shapes)})
        env.collision_handeler.post_solve = self.on_contact
        assert self.agent_shape.radius == RADIUS
        assert env.space.damping == 0.0
        assert all(s.friction == 0 for s in env.space.shapes)

    def state(self) -> np.ndarray:
        b, a = self.env.block, self.env.agent
        return np.array([*b.position, b.angle, *b.velocity, b.angular_velocity,
                         *a.position, a.angle, *a.velocity, a.angular_velocity])

    def points(self) -> np.ndarray:
        return np.array([self.env.block.local_to_world(tuple(p)) for p in self.material])

    def on_contact(self, arbiter, space, data) -> None:
        sa, sb = arbiter.shapes
        block_a = sa in self.block_shapes
        if not ((block_a and sb is self.agent_shape)
                or (sb in self.block_shapes and sa is self.agent_shape)):
            raise RuntimeError("无墙采集环境出现非预期碰撞对象")
        contact_set = arbiter.contact_point_set
        outward = np.asarray(contact_set.normal) * (1 if block_a else -1)
        object_points, tool_points, local_points, distances = [], [], [], []
        for point in contact_set.points:
            po = point.point_a if block_a else point.point_b
            pt = point.point_b if block_a else point.point_a
            object_points.append(list(po))
            tool_points.append(list(pt))
            local_points.append(list(self.env.block.world_to_local(po)))
            distances.append(float(point.distance))
        self.events.append(dict(
            step=self.step_number, shape_pair=[self.shape_ids[id(sa)], self.shape_ids[id(sb)]],
            # normal 为物体朝工具；total_impulse 保留 Pymunk 对 shape A 的约定。
            outward_normal=list(outward), total_impulse_on_shape_a=list(arbiter.total_impulse),
            object_points=object_points, tool_points=tool_points,
            object_points_local=local_points, distances=distances,
        ))

    def advance(self, target: np.ndarray, phase: int) -> None:
        a = self.env.agent
        velocity = np.asarray(a.velocity)
        acceleration = KP * (target - np.asarray(a.position)) - KV * velocity
        a.velocity = tuple(velocity + acceleration * DT)
        self.step_number += 1
        self.env.space.step(DT)
        self.states.append(self.state())
        self.targets.append(np.asarray(target).copy())
        self.phases.append(phase)

    def parameters(self) -> dict:
        e = self.env
        return dict(
            mass=float(e.block.mass), moment=float(e.block.moment),
            center_of_gravity_local=list(e.block.center_of_gravity),
            pusher_radius=float(self.agent_shape.radius), pusher_body_type="KINEMATIC",
            shape_frictions=[float(s.friction) for s in [self.agent_shape, *self.block_shapes]],
            shape_elasticities=[float(s.elasticity) for s in [self.agent_shape, *self.block_shapes]],
            gravity=list(e.space.gravity), damping=float(e.space.damping),
            iterations=int(e.space.iterations), collision_slop=float(e.space.collision_slop),
            collision_bias=float(e.space.collision_bias),
            collision_persistence=int(e.space.collision_persistence),
            walls=self.wall_count, initial_state=self.states[0].tolist(),
        )

    def save(self, path: Path, metadata: dict) -> None:
        event_keys = ("step", "shape_pair", "outward_normal", "total_impulse_on_shape_a")
        event_data = {"contact_" + key: np.asarray([e[key] for e in self.events])
                      for key in event_keys}
        point_data = {"point_" + key: np.asarray([p for e in self.events for p in e[key]])
                      for key in ("object_points", "tool_points", "object_points_local", "distances")}
        point_ids = np.array([i for i, e in enumerate(self.events) for _ in e["distances"]], dtype=np.int32)
        np.savez_compressed(
            path, states=np.asarray(self.states), pd_targets=np.asarray(self.targets),
            phase=np.asarray(self.phases, dtype=np.int8),
            time=np.arange(len(self.states)) * DT,
            contact_point_event_id=point_ids,
            contact_point_count=np.array([len(e["distances"]) for e in self.events], dtype=np.int32),
            **event_data, **point_data,
        )
        json_write(path.with_suffix(".json"), metadata)
        self.env.close()


def run_push(geometry: dict, candidate: int, pose: np.ndarray) -> tuple[Recorder, dict]:
    local = geometry["candidates_local"][candidate]
    rot = rotation(float(pose[2]))
    normal = rot @ geometry["candidate_normals_local"][candidate]
    contact = rot @ local + pose[:2]
    pre = contact + (RADIUS + EPS) * normal
    inward = -normal
    recorder = Recorder(geometry["material_points_local"], pose, pre)
    initial_points = recorder.points()
    # 圆工具完整形状的初始合法性检查，不只查圆心。
    assert not recorder.env.space.shape_query(recorder.agent_shape)
    first_state = None
    first_points = None
    old_target = None
    first_error = None
    status = "no_contact_timeout"
    first_step = None
    max_target_cycles = APPROACH_MAX // TARGET_SUBSTEPS
    for cycle in range(1, max_target_cycles + 1):
        target = pre + inward * APPROACH_SPEED * DT * TARGET_SUBSTEPS * cycle
        for _ in range(TARGET_SUBSTEPS):
            before = len(recorder.events)
            recorder.advance(target, phase=0)
            if len(recorder.events) > before:
                first_events = recorder.events[before:]
                first_step = recorder.step_number
                first_state = recorder.state().copy()
                first_points = recorder.points()
                old_target = target.copy()
                local_points = np.array([p for e in first_events for p in e["object_points_local"]])
                first_error = float(np.min(np.linalg.norm(local_points - local, axis=1)))
                multi = sum(len(e["distances"]) for e in first_events) != 1
                status = ("contact_mismatch" if first_error > CONTACT_TOLERANCE
                          else "initial_multi_contact" if multi else "ok")
                break
        if first_step is not None:
            break
    if status == "ok":
        actual_center = np.asarray(recorder.env.agent.position).copy()
        for k in range(1, PUSH_TARGETS + 1):
            target = actual_center + k / PUSH_TARGETS * PUSH_DISTANCE * inward
            for _ in range(TARGET_SUBSTEPS):
                recorder.advance(target, phase=1)
        last_contact = max((e["step"] for e in recorder.events), default=-1)
        if last_contact < recorder.step_number - 9:
            status = "early_detach"
    else:
        actual_center = None if first_state is None else first_state[6:8].copy()
    states = np.asarray(recorder.states)
    distances = [d for e in recorder.events for d in e["distances"]]
    # 大穿透作为数值质检，不把普通求解容差当作未接触或未知数据。
    min_distance = min(distances, default=0.0)
    numeric_valid = bool(np.isfinite(states).all() and min_distance >= -2.0)
    output = dict(
        candidate_id=int(candidate), initial_pose=states[0, :3].tolist(),
        end_pose=states[-1, :3].tolist(), status=status,
        numeric_valid=numeric_valid, contact_success=status in ("ok", "early_detach"),
        n_approach=first_step if first_step is not None else APPROACH_MAX,
        n_push=recorder.step_number - first_step if first_step is not None else 0,
        n_total=recorder.step_number, first_contact_substep=first_step,
        first_contact_local_error_px=first_error,
        first_contact_state=None if first_state is None else first_state.tolist(),
        first_contact_center=None if actual_center is None else actual_center.tolist(),
        previous_pd_target=None if old_target is None else old_target.tolist(),
        min_contact_distance_px=float(min_distance),
        event_count=len(recorder.events), contact_point_count=len(distances),
        initial_points=initial_points,
        flow_exec=recorder.points() - initial_points,
        flow_approach=None if first_points is None else first_points - initial_points,
        flow_post=None if first_points is None else recorder.points() - first_points,
    )
    return recorder, output


def save_push(recorder: Recorder, result: dict, path: Path, extra: dict) -> None:
    metadata = {key: value for key, value in result.items()
                if key not in ("initial_points", "flow_exec", "flow_approach", "flow_post")}
    metadata.update(extra)
    metadata["state_columns"] = ["block_x", "block_y", "block_angle", "block_vx", "block_vy",
                                 "block_omega", "tool_x", "tool_y", "tool_angle", "tool_vx",
                                 "tool_vy", "tool_omega"]
    metadata["phase_codes"] = {"0": "approach", "1": "post_contact_push", "2": "hold"}
    metadata["contact_normal_convention"] = "物体指向工具的外法向"
    metadata["impulse_convention"] = "每 arbiter/子步存一次，Pymunk total_impulse 对 shape A"
    recorder.save(path, metadata)


def plot_geometry(geometry: dict, output: Path, results: list[dict]) -> None:
    # cv2 已是当前 gym-pusht 依赖，不额外安装绘图库。
    import cv2

    canvas = np.full((760, 1400, 3), 255, dtype=np.uint8)
    def xy(point, panel=0):
        return tuple(np.round((np.asarray(point) + [95, 25]) * 4 + [panel * 700, 70]).astype(int))
    def text(label, position, scale=.65):
        cv2.putText(canvas, label, position, cv2.FONT_HERSHEY_SIMPLEX, scale, (30, 30, 30), 1, cv2.LINE_AA)
    closed = np.vstack((OUTLINE, OUTLINE[0]))
    for panel in (0, 1):
        cv2.polylines(canvas, [np.array([xy(p, panel) for p in closed])], False, (20, 20, 20), 2)
    p = geometry["material_points_local"]
    for point in p:
        cv2.circle(canvas, xy(point), 2, (130, 130, 130), -1)
    vectors, lengths, _ = boundary_data()
    for interval in geometry["legal_intervals"]:
        edge = interval["edge_id"]
        endpoints = OUTLINE[edge] + np.array([interval["s_edge_start"], interval["s_edge_end"]])[:, None] / lengths[edge] * vectors[edge]
        cv2.line(canvas, xy(endpoints[0]), xy(endpoints[1]), (100, 190, 100), 6)
    c, n = geometry["candidates_local"], geometry["candidate_normals_local"]
    for candidate, normal in zip(c, n):
        cv2.circle(canvas, xy(candidate), 4, (220, 80, 30), -1)
        cv2.arrowedLine(canvas, xy(candidate), xy(candidate + 7 * normal), (220, 80, 30), 1, tipLength=.25)
    rms = np.array([np.sqrt(np.mean(np.sum(r["flow_exec"] ** 2, axis=1))) for r in results])
    colors = cv2.applyColorMap(np.round((rms - rms.min()) / max(np.ptp(rms), 1e-12) * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS).reshape(-1, 3)
    for candidate, color in zip(c, colors):
        cv2.circle(canvas, xy(candidate, 1), 7, tuple(int(v) for v in color), -1)
    text("Boundary: 128 material points / 64 contacts", (35, 40))
    text("Measured response RMS", (750, 40))
    text("Green: legal intervals; gray: material points", (35, 690), .55)
    text("Blue: candidates and outward normals", (35, 720), .55)
    text(f"Dark: {rms.min():.3f} px   Bright: {rms.max():.3f} px", (750, 690), .55)
    text("Body local coordinates; equal xy scale; +y downward", (750, 720), .5)
    if not cv2.imwrite(str(output / "qc" / "boundary-and-response.png"), canvas):
        raise RuntimeError("无法保存边界覆盖图")


def finalize_assets(output: Path, geometry: dict, results: list[dict], report: dict) -> None:
    """仅生成图、报告和校验和；可恢复后处理而完全不重跑物理。"""
    plot_geometry(geometry, output, results)
    rms, angles, qc = report["flow_rms_px"], report["rotation_deg"], report["checks"]
    report_lines = ["# 固定 T 最小响应库：实际采集质检", "", f"真实执行：{report['execution_count']} 条（64 候选、1 hold、6 复测、4 等变）。",
                    f"总体验收：{'通过' if report['passed'] else '未通过'}。", "",
                    f"数值有效 {report['numeric_valid_count']}/64，初触成功 {report['contact_success_count']}/64；状态 {report['status_counts']}。",
                    f"材料点初态最大误差：{report['max_initial_material_error_px']:.6g} px；hold 最大 RMS：{report['max_hold_flow_rms_px']:.6g} px。",
                    f"执行 flow RMS：{rms['min']:.4f}–{rms['max']:.4f} px；转角 {angles['min']:.4f}–{angles['max']:.4f}°。",
                    f"初触 {report['approach_substeps']} 子步；总窗口 {report['total_substeps']} 子步；初触位置误差最大 {report['first_contact_error_max_px']:.6g} px。", "",
                    "| QC | 候选 | flow RMS 差 (px) | 通过 |", "|---|---:|---:|---|", ]
    report_lines += [f"| {q['kind']} | {q['candidate_id']} | {q['flow_rms_difference_px']:.9g} | {q['passed']} |" for q in qc]
    report_lines += ["", "初态速度均显式清零；无物理墙、无目标裁剪。每条日志按物理子步记录；冲量按 arbiter 保存一次。",
                     "独立质量参数预检查曾调用一次 reset（内部1物理子步），没有执行短推；正式采集器不调用 reset。",
                     "本轮没有训练模型、没有RHP推理；响应库仅覆盖固定T和固定物理的局部法向短推原语。", ""]
    (output / "qc" / "bank-report.md").write_text("\n".join(report_lines))
    context = json.loads((output / "context.json").read_text())
    context["postprocessing_source_sha256"] = sha256(Path(__file__))
    collection_snapshot = output / "source" / "flow_contact_bank_at_collection.py"
    if collection_snapshot.exists():
        context["collection_source_snapshot"] = str(collection_snapshot.relative_to(output))
    for entry in report["checks"]:
        if entry["kind"] != "equivariance":
            continue
        metadata_path = output / "rollouts" / (entry["execution"] + ".json")
        metadata = json.loads(metadata_path.read_text())
        metadata["rotation_pivot_world"] = INITIAL_POSE[:2].tolist()
        metadata["effective_se2_translation"] = (
            INITIAL_POSE[:2] + np.array(metadata["translation"])
            - rotation(metadata["rotation"]) @ INITIAL_POSE[:2]).tolist()
        metadata["transform_convention"] = "x'=R(x-pivot)+pivot+translation=R*x+effective_se2_translation"
        json_write(metadata_path, metadata)
    json_write(output / "context.json", context)
    own_qc = {"bank-report.md", "bank-report.json", "legal-intervals.json",
              "boundary-and-response.png", "independent-bank-validation.json"}
    manifest = dict(
        dataset_id="pilot_t_v1", created_at_utc=datetime.now(timezone.utc).isoformat(),
        environment_id=context["environment_id"], primitive_id=context["primitive_id"],
        counts=dict(contexts=1, candidates=K, material_points=N, physics_executions=report["execution_count"],
                    bank=64, hold=1, repeat_qc=6, equivariance_qc=4, debug_short_pushes=0),
        passed=report["passed"], physical_metadata="context.json", qc_report="qc/bank-report.json",
        files={str(path.relative_to(output)): sha256(path) for path in sorted(output.rglob("*"))
               if path.is_file() and (
                   str(path.relative_to(output)).split("/")[0] in ("rollouts", "source")
                   or path.parent == output / "qc" and path.name in own_qc
                   or path.name in ("context.json", "geometry.npz", "response_bank.npz", "execution-journal.jsonl"))},
    )
    json_write(output / "manifest-bank.json", manifest)
    print(json.dumps(dict(output=str(output), passed=report["passed"], execution_count=report["execution_count"],
                          flow_rms_px=rms, rotation_deg=angles), ensure_ascii=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--finalize-existing", action="store_true", help="只恢复现有数据的后处理，不推进仿真")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.finalize_existing:
        with np.load(output / "geometry.npz") as data:
            geometry = dict(data)
        geometry["legal_intervals"] = json.loads((output / "qc" / "legal-intervals.json").read_text())["intervals"]
        with np.load(output / "response_bank.npz") as data:
            results = [dict(flow_exec=flow) for flow in data["flow_exec"]]
        report = json.loads((output / "qc" / "bank-report.json").read_text())
        finalize_assets(output, geometry, results, report)
        return
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"输出目录非空，拒绝覆盖：{output}")
    (output / "rollouts").mkdir(parents=True)
    (output / "qc").mkdir()
    geometry = make_geometry()
    np.savez_compressed(output / "geometry.npz", **{
        key: value for key, value in geometry.items() if key != "legal_intervals"})
    json_write(output / "qc" / "legal-intervals.json", dict(
        intervals=geometry["legal_intervals"],
        excluded_reasons=["角点 2 px 邻域", "圆工具与其他边段重叠或接近路径不可达"],
        candidate_edge_counts=np.bincount(geometry["candidate_edge_id"], minlength=8).tolist(),
    ))
    journal = output / "execution-journal.jsonl"
    sequence = 0

    def begin(kind: str, candidate: int | None) -> str:
        nonlocal sequence
        sequence += 1
        name = f"{sequence:03d}-{kind}" + ("" if candidate is None else f"-{candidate:02d}")
        with journal.open("a") as handle:
            handle.write(json.dumps(dict(sequence=sequence, id=name, kind=kind,
                                         candidate_id=candidate, status="started")) + "\n")
        return name

    def finish(name: str, result: dict) -> None:
        with journal.open("a") as handle:
            handle.write(json.dumps(dict(id=name, status="finished", outcome=result["status"],
                                         n_total=result["n_total"])) + "\n")

    # 每条合法边段先选中间的候选；试采无改动时直接并入正式响应库。
    pilot_ids = [int(np.flatnonzero(geometry["candidate_edge_id"] == edge)[
        len(np.flatnonzero(geometry["candidate_edge_id"] == edge)) // 2]) for edge in range(8)]
    order = pilot_ids + [i for i in range(K) if i not in pilot_ids]
    results: list[dict | None] = [None] * K
    rollout_names: list[str | None] = [None] * K
    parameters = None
    for position, candidate in enumerate(order):
        name = begin("bank", candidate)
        recorder, result = run_push(geometry, candidate, INITIAL_POSE)
        if parameters is None:
            parameters = recorder.parameters()
        save_push(recorder, result, output / "rollouts" / f"{name}.npz",
                  dict(execution_id=name, role="response_bank", pilot=position < 8))
        finish(name, result)
        results[candidate], rollout_names[candidate] = result, name
        print(json.dumps(dict(execution=name, status=result["status"],
                              contact_step=result["first_contact_substep"],
                              n_total=result["n_total"], numeric_valid=result["numeric_valid"])), flush=True)
        if position == 7 and (not all(results[i]["numeric_valid"] for i in pilot_ids)
                              or not all(results[i]["contact_success"] for i in pilot_ids)):
            raise RuntimeError("8 点试采未通过，保留日志，先定位原语或几何问题")
    assert all(r is not None for r in results)

    name = begin("hold", None)
    hold = Recorder(geometry["material_points_local"], INITIAL_POSE, np.array([10.0, 10.0]))
    hold_initial = hold.points()
    hold_flows = [hold_initial - hold_initial]
    for _ in range(APPROACH_MAX + PUSH_TARGETS * TARGET_SUBSTEPS):
        hold.advance(np.array([10.0, 10.0]), phase=2)
        hold_flows.append(hold.points() - hold_initial)
    assert not hold.events
    hold.save(output / "rollouts" / f"{name}.npz", dict(
        execution_id=name, role="hold", n_total=150,
        state_columns=["block_x", "block_y", "block_angle", "block_vx", "block_vy", "block_omega",
                       "tool_x", "tool_y", "tool_angle", "tool_vx", "tool_vy", "tool_omega"],
    ))
    finish(name, dict(status="ok", n_total=150))
    hold_flows = np.array(hold_flows)

    qc = []
    repeat_ids = [pilot_ids[i] for i in (0, 1, 2, 3, 4, 6)]
    equivariance = [(pilot_ids[0], .37, [23.0, -17.0]),
                    (pilot_ids[3], -.83, [-31.0, 12.0]),
                    (pilot_ids[4], 1.29, [10.0, 25.0]),
                    (pilot_ids[6], -1.11, [-19.0, -21.0])]
    for kind, candidate, angle, shift in (
        [("repeat", i, 0.0, [0.0, 0.0]) for i in repeat_ids]
        + [("equivariance", i, angle, shift) for i, angle, shift in equivariance]
    ):
        name = begin(kind, candidate)
        transformed_pose = INITIAL_POSE.copy()
        transformed_pose[:2] += shift
        transformed_pose[2] += angle
        recorder, result = run_push(geometry, candidate, transformed_pose)
        save_push(recorder, result, output / "rollouts" / f"{name}.npz",
                  dict(execution_id=name, role=kind, rotation=angle, translation=shift))
        finish(name, result)
        restored_flow = result["flow_exec"] @ rotation(angle)
        difference = restored_flow - results[candidate]["flow_exec"]
        error = float(np.sqrt(np.mean(np.sum(difference ** 2, axis=1))))
        qc.append(dict(execution=name, kind=kind, candidate_id=candidate,
                       flow_rms_difference_px=error,
                       tolerance_px=float(1e-4 * geometry["length_scale"]),
                       passed=bool(error <= 1e-4 * geometry["length_scale"]
                                   and result["numeric_valid"]
                                   and result["status"] == results[candidate]["status"]
                                   and result["n_total"] == results[candidate]["n_total"]),
                       status=result["status"], n_total=result["n_total"]))
        print(json.dumps(qc[-1]), flush=True)

    initial_differences = [float(np.max(np.linalg.norm(r["initial_points"] - geometry["initial_points"], axis=1)))
                           for r in results]
    flows = np.stack([r["flow_exec"] for r in results])
    n_total = np.array([r["n_total"] for r in results], dtype=np.int32)
    response = dict(
        flow_exec=flows, initial_pose=INITIAL_POSE,
        end_poses=np.array([r["end_pose"] for r in results]),
        observed_mask=np.ones(K, dtype=bool),
        numeric_valid_mask=np.array([r["numeric_valid"] for r in results]),
        contact_success=np.array([r["contact_success"] for r in results]),
        status=np.array([r["status"] for r in results]), n_total=n_total,
        n_approach=np.array([r["n_approach"] for r in results], dtype=np.int32),
        n_push=np.array([r["n_push"] for r in results], dtype=np.int32),
        first_contact_error=np.array([r["first_contact_local_error_px"]
                                      if r["first_contact_local_error_px"] is not None else np.nan for r in results]),
        flow_approach=np.stack([r["flow_approach"] if r["flow_approach"] is not None else np.full((N, 2), np.nan) for r in results]),
        flow_post=np.stack([r["flow_post"] if r["flow_post"] is not None else np.full((N, 2), np.nan) for r in results]),
        flow_hold=hold_flows[n_total], rollout_id=np.array(rollout_names),
        hold_flow_trajectory=hold_flows,
    )
    np.savez_compressed(output / "response_bank.npz", **response)
    env_source = Path(__import__("gym_pusht.envs.pusht", fromlist=["__file__"]).__file__)
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        commit = None
    context = dict(
        environment_id="pusht_legacy_no_wall_v1", primitive_id="normal_approach_then_20px_90substeps_v1",
        units=dict(length="px", time="s", angle="rad"),
        coordinates="Pymunk xy；角度按 rotation=[[cos,-sin],[sin,cos]]；body position 为局部原点",
        initial_pose=INITIAL_POSE.tolist(), center=geometry["center"].tolist(),
        physical_parameters=parameters,
        primitive=dict(dt=DT, kp=KP, kv=KV, target_substeps=TARGET_SUBSTEPS,
                       nominal_control_hz=30, actual_control_period_s=DT * TARGET_SUBSTEPS,
                       precontact_gap_px=EPS, approach_target_speed_px_s=APPROACH_SPEED,
                       approach_max_substeps=APPROACH_MAX,
                       post_contact_targets=PUSH_TARGETS, post_contact_substeps=90,
                       post_contact_target_distance_px=PUSH_DISTANCE,
                       first_contact_tolerance_px=CONTACT_TOLERANCE,
                       preserve_velocities_at_contact=True, clip_targets=False,
                       end_window="公共 t0 到实际初触后90子步；无初触在60子步终止；误触即止"),
        initialization="每条新建space，调用_setup但不调用reset；去物理墙；angle后position；零速度与force/torque；刷新索引；t0前无积分",
        geometry=dict(material_count=N, candidate_count=K, length_scale=float(geometry["length_scale"]),
                      material_sampling="外轮廓半格等弧长", candidate_sampling="合法区间分层、按长度分配"),
        versions={package: importlib.metadata.version(package) for package in ("gym-pusht", "pymunk", "numpy", "shapely")},
        python=platform.python_version(), git_commit=commit,
        source_hashes={str(Path(__file__).resolve()): sha256(Path(__file__)), str(env_source): sha256(env_source)},
        random_seed=None, randomness="无随机采样；候选、执行、QC变换均显式固定",
    )
    json_write(output / "context.json", context)
    rms = np.sqrt(np.mean(np.sum(flows ** 2, axis=2), axis=1))
    angles = np.array([r["end_pose"][2] - INITIAL_POSE[2] for r in results])
    report = dict(
        execution_count=sequence, bank_rollouts=K, hold_rollouts=1, repeat_rollouts=6,
        equivariance_rollouts=4, debugging_rollouts=0,
        initial_state_probe_before_collection="一次独立环境reset用于读质量参数；无短推；reset内隐含1子步；不属于本采集器75条rollout",
        pilot_candidate_ids=pilot_ids, all_observed=True,
        numeric_valid_count=int(response["numeric_valid_mask"].sum()),
        contact_success_count=int(response["contact_success"].sum()),
        status_counts={str(s): int(np.sum(response["status"] == s)) for s in np.unique(response["status"])},
        max_initial_material_error_px=max(initial_differences),
        initial_material_tolerance_px=float(1e-5 * geometry["length_scale"]),
        max_hold_flow_rms_px=float(np.sqrt(np.mean(np.sum(hold_flows ** 2, axis=2), axis=1)).max()),
        flow_rms_px=dict(min=float(rms.min()), median=float(np.median(rms)), p95=float(np.quantile(rms, .95)), max=float(rms.max())),
        rotation_deg=dict(min=float(np.rad2deg(angles.min())), max=float(np.rad2deg(angles.max())),
                          abs_p95=float(np.rad2deg(np.quantile(np.abs(angles), .95)))),
        approach_substeps=dict(min=int(response["n_approach"].min()), max=int(response["n_approach"].max())),
        total_substeps=dict(min=int(n_total.min()), max=int(n_total.max())),
        first_contact_error_max_px=float(np.nanmax(response["first_contact_error"])),
        min_contact_distance_px=min(r["min_contact_distance_px"] for r in results),
        checks=qc,
    )
    report["passed"] = bool(report["numeric_valid_count"] == K
                            and report["max_initial_material_error_px"] <= report["initial_material_tolerance_px"]
                            and report["max_hold_flow_rms_px"] <= 1e-8
                            and all(check["passed"] for check in qc)
                            and all(r["n_push"] == 90 for r in results if r["contact_success"]))
    json_write(output / "qc" / "bank-report.json", report)
    finalize_assets(output, geometry, results, report)
    if not report["passed"]:
        raise SystemExit("数据已保存，但质检未通过；不得当作已验收教师库")


if __name__ == "__main__":
    main()
