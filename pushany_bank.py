"""PushAny 外部区域逐点响应库：真实子步、失败记录、hold、QC 与断点续采。"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import time

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np

from flow_contact_pushany_geometry import ShapeAsset, load_shape_asset
from pushany_env import CONTROL_HZ, DT, KP, KV, PushAnyContactEnv, _rotation


SCHEMA_VERSION = 1
ENV_VERSION = "pushany_uniform_legacy_damping_no_wall_v1"
PRIMITIVE_VERSION = "initial_normal_20px_v1"
DEFAULT_POSE = (256.0, 256.0, 0.0)
STATE_COLUMNS = ["tool_x", "tool_y", "tool_angle", "tool_vx", "tool_vy", "tool_omega",
                 "object_x", "object_y", "object_angle", "object_vx", "object_vy", "object_omega"]
PHASE_APPROACH, PHASE_PUSH, PHASE_HOLD = 0, 1, 2


@dataclass(frozen=True)
class PrimitiveConfig:
    dt: float = DT
    control_hz: int = CONTROL_HZ
    k_p: float = KP
    k_v: float = KV
    target_substeps: int = 3
    approach_speed: float = 10.0
    approach_max_substeps: int = 60
    push_distance: float = 20.0
    push_targets: int = 30
    contact_tolerance: float = 2.0
    max_penetration: float = 2.0
    detach_substeps: int = 9
    hold_substeps: int = 150

    def __post_init__(self):
        for key in ("dt", "k_p", "approach_speed", "push_distance",
                    "contact_tolerance", "max_penetration"):
            value = getattr(self, key)
            if isinstance(value, bool) or not np.isfinite(value) or value <= 0:
                raise ValueError(f"{key} 必须是有限正数")
        if not np.isfinite(self.k_v) or self.k_v < 0:
            raise ValueError("k_v 必须是有限非负数")
        for key in ("control_hz", "target_substeps", "approach_max_substeps",
                    "push_targets", "detach_substeps", "hold_substeps"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{key} 必须是正整数")
        if self.hold_substeps < self.approach_max_substeps + self.push_targets * self.target_substeps:
            raise ValueError("hold 必须覆盖最长响应窗口")


@dataclass
class Rollout:
    arrays: dict[str, np.ndarray]
    metadata: dict


def _pose(value) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (3,) or not np.isfinite(result).all():
        raise ValueError("object_pose 必须是有限的 [x,y,angle]")
    return result.copy()


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_json(path: Path, value) -> None:
    content = _json(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=".writing-", delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(content)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_npz(path: Path, arrays: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".writing-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.savez_compressed(stream, **arrays)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _boundary_identity(asset: ShapeAsset, points: np.ndarray):
    starts = np.vstack(asset.rings)
    ends = np.vstack([np.roll(ring, -1, axis=0) for ring in asset.rings])
    ring_ids = np.concatenate([np.full(len(ring), i) for i, ring in enumerate(asset.rings)])
    edge_ids = np.concatenate([np.arange(len(ring)) for ring in asset.rings])
    vectors = ends - starts
    offsets = points[:, None, :] - starts
    fractions = np.clip(np.sum(offsets * vectors, axis=2) / np.sum(vectors * vectors, axis=1), 0, 1)
    distances = np.linalg.norm(offsets - fractions[:, :, None] * vectors, axis=2)
    nearest = distances.argmin(axis=1)
    return ring_ids[nearest], edge_ids[nearest], distances[np.arange(len(points)), nearest]


class _Trace:
    def __init__(self, env: PushAnyContactEnv):
        self.env = env
        self.states = [env._full_state().copy()]
        self.initial_points = env.candidate_points_world().copy()
        self.flows = [np.zeros_like(self.initial_points)]
        self.targets: list[np.ndarray] = []
        self.phases: list[int] = []
        self.contact_local: list[np.ndarray] = []

    def advance(self, target, phase) -> bool:
        before = len(self.env.contact_events)
        self.env._step_substep(np.asarray(target, dtype=np.float64))
        self.targets.append(np.asarray(target).copy())
        self.phases.append(phase)
        self.states.append(self.env._full_state().copy())
        self.flows.append(self.env.candidate_points_world() - self.initial_points)
        for event in self.env.contact_events[before:]:
            self.contact_local.append(np.asarray(self.env.block.world_to_local(tuple(event.object_point))))
        return bool(np.isfinite(self.states[-1]).all() and np.isfinite(self.flows[-1]).all())

    def arrays(self) -> dict[str, np.ndarray]:
        events = self.env.contact_events
        local = np.asarray(self.contact_local, dtype=np.float64).reshape(-1, 2)
        if len(local) and np.isfinite(local).all():
            rings, edges, errors = _boundary_identity(self.env.shape_asset, local)
        else:
            rings = edges = np.full(len(local), -1, dtype=np.int32)
            errors = np.full(len(local), np.nan)
        return dict(
            states=np.asarray(self.states), candidate_flow_trajectory=np.asarray(self.flows),
            initial_candidate_points_world=self.initial_points,
            pd_targets=np.asarray(self.targets, dtype=np.float64).reshape(-1, 2),
            phase=np.asarray(self.phases, dtype=np.int8), time=np.arange(len(self.states)) * self.env.dt,
            contact_substep=np.asarray([e.substep for e in events], dtype=np.int32),
            contact_event_id=np.asarray([e.contact_event_id for e in events], dtype=np.int32),
            contact_object_shape_id=np.asarray([e.object_shape_id for e in events], dtype=np.int32),
            contact_object_points=np.asarray([e.object_point for e in events], dtype=np.float64).reshape(-1, 2),
            contact_tool_points=np.asarray([e.tool_point for e in events], dtype=np.float64).reshape(-1, 2),
            contact_object_points_local=local,
            contact_normals=np.asarray([e.normal_object_to_tool for e in events], dtype=np.float64).reshape(-1, 2),
            contact_impulses=np.asarray([e.impulse_on_object for e in events], dtype=np.float64).reshape(-1, 2),
            contact_distances=np.asarray([e.distance for e in events], dtype=np.float64),
            contact_boundary_ring_ids=np.asarray(rings, dtype=np.int32),
            contact_boundary_edge_ids=np.asarray(edges, dtype=np.int32),
            contact_boundary_distance=np.asarray(errors),
        )


def _environment(asset, pose, tool, primitive, seed) -> tuple[PushAnyContactEnv, bool]:
    env = PushAnyContactEnv(asset, object_pose=pose, tool_pose=[*tool, 0.0], goal_pose=pose,
                           dt=primitive.dt, control_hz=primitive.control_hz,
                           k_p=primitive.k_p, k_v=primitive.k_v)
    try:
        env.reset(seed=seed)
    except ValueError as error:
        if str(error) == "工具初始位置与物体重叠":
            return env, True
        env.close()
        raise
    except BaseException:
        env.close()
        raise
    return env, False


def _finish(trace: _Trace, status: str, candidate, primitive, *, first_contact=None,
            first_error=None, first_center=None) -> Rollout:
    arrays = trace.arrays()
    finite = all(np.isfinite(value).all() for value in arrays.values())
    minimum = float(np.min(arrays["contact_distances"], initial=0.0))
    numeric_valid = bool(finite and minimum >= -primitive.max_penetration)
    if not finite:
        status = "nonfinite_state"
    elif not numeric_valid:
        status = "excessive_penetration"
    phases = arrays["phase"]
    env = trace.env
    metadata = dict(
        schema_version=SCHEMA_VERSION, kind="hold" if candidate is None else "candidate",
        candidate_id=candidate, pusher_region_id=0, active_contact_policy="exterior_only",
        status=status, observed=True, numeric_valid=numeric_valid,
        contact_success=bool(first_contact is not None and first_error is not None
                             and status in ("ok", "early_detach")),
        n_total=len(phases), n_approach=int(np.sum(phases == PHASE_APPROACH)),
        n_push=int(np.sum(phases == PHASE_PUSH)), event_count=len(env.contact_events),
        first_contact_substep=first_contact, first_contact_local_error_px=first_error,
        first_contact_center=None if first_center is None else first_center.tolist(),
        first_contact_state=None if first_contact is None else arrays["states"][first_contact].tolist(),
        last_contact_substep=int(arrays["contact_substep"][-1]) if len(arrays["contact_substep"]) else None,
        min_contact_distance_px=minimum if np.isfinite(minimum) else None,
        initial_state=arrays["states"][0].tolist(),
        initial_object_pose=arrays["states"][0, 6:9].tolist(),
        end_object_pose=(arrays["states"][-1, 6:9].tolist()
                         if np.isfinite(arrays["states"][-1, 6:9]).all() else None),
        physics=dict(mass=float(env.block.mass), moment=float(env.block.moment),
                     center_of_gravity_local=list(env.block.center_of_gravity),
                     pusher_radius=float(env.agent_shape.radius), damping=float(env.space.damping),
                     gravity=list(env.space.gravity), iterations=env.space.iterations,
                     collision_slop=env.space.collision_slop, collision_bias=env.space.collision_bias,
                     collision_persistence=env.space.collision_persistence, friction=0.0,
                     elasticity=0.0, walls=0, pusher_body_type="KINEMATIC"),
    )
    return Rollout(arrays, metadata)


def collect_candidate(asset: ShapeAsset, candidate: int, *, object_pose=DEFAULT_POSE,
                      primitive: PrimitiveConfig | None = None, seed: int = 0) -> Rollout:
    """每次新建 Space，不使用 query、coverage 或成功阈值来提前终止。"""
    primitive = primitive or PrimitiveConfig()
    if (isinstance(candidate, bool) or not isinstance(candidate, (int, np.integer))
            or not 0 <= candidate < len(asset.points_local)):
        raise ValueError("candidate 必须是有效的外部候选索引")
    candidate = int(candidate)
    if not asset.geom_valid_mask[candidate]:
        raise ValueError("候选不是合法外部接触点")
    pose = _pose(object_pose)
    local = asset.points_local[candidate]
    normal = _rotation(pose[2]) @ asset.normals_local[candidate]
    pre = _rotation(pose[2]) @ asset.precontact_centers[candidate] + pose[:2]
    env, initial_overlap = _environment(asset, pose, pre, primitive, seed)
    try:
        trace = _Trace(env)
        if initial_overlap:
            return _finish(trace, "initial_overlap", candidate, primitive)
        first_contact = first_error = first_center = None
        status = "no_contact_timeout"
        for step in range(primitive.approach_max_substeps):
            cycle = step // primitive.target_substeps + 1
            target = pre - normal * primitive.approach_speed * primitive.dt * primitive.target_substeps * cycle
            before = len(env.contact_events)
            if not trace.advance(target, PHASE_APPROACH):
                status = "nonfinite_state"
                break
            if len(env.contact_events) > before:
                first_contact = len(trace.targets)
                first_center = np.asarray(env.agent.position).copy()
                local_points = np.asarray(trace.contact_local[before:])
                first_error = float(np.min(np.linalg.norm(local_points - local, axis=1)))
                rings, edges, _ = _boundary_identity(asset, local_points)
                match = ((rings == asset.ring_ids[candidate]) & (edges == asset.edge_ids[candidate])).all()
                status = ("contact_mismatch" if first_error > primitive.contact_tolerance or not match
                          else "initial_multi_contact" if len(local_points) != 1 else "ok")
                break
        if status == "ok":
            for k in range(1, primitive.push_targets + 1):
                target = first_center - normal * (k / primitive.push_targets) * primitive.push_distance
                for _ in range(primitive.target_substeps):
                    if not trace.advance(target, PHASE_PUSH):
                        status = "nonfinite_state"
                        break
                if status != "ok":
                    break
            if status == "ok":
                last = max(e.substep for e in env.contact_events)
                if last < len(trace.targets) - primitive.detach_substeps:
                    status = "early_detach"
        return _finish(trace, status, candidate, primitive, first_contact=first_contact,
                       first_error=first_error, first_center=first_center)
    finally:
        env.close()


def collect_hold(asset: ShapeAsset, *, object_pose=DEFAULT_POSE,
                 primitive: PrimitiveConfig | None = None, seed: int = 0) -> Rollout:
    primitive = primitive or PrimitiveConfig()
    pose = _pose(object_pose)
    # 不依赖显示窗口：沿局部包围盒外侧放置，凹形／孔洞／旋转后仍远离物体。
    tool_local = np.array([asset.polygon.bounds[0] - 4 * asset.config.pusher_radius,
                           asset.polygon.bounds[1] - 4 * asset.config.pusher_radius])
    tool = tool_local @ _rotation(pose[2]).T + pose[:2]
    env, initial_overlap = _environment(asset, pose, tool, primitive, seed)
    try:
        trace = _Trace(env)
        for _ in range(0 if initial_overlap else primitive.hold_substeps):
            if not trace.advance(tool, PHASE_HOLD):
                break
        drift = float(np.max(np.abs(np.asarray(trace.states)[:, 6:9] - trace.states[0][6:9])))
        status = ("initial_overlap" if initial_overlap else "hold_contact" if env.contact_events
                  else "hold_drift" if drift > 1e-9 else "ok")
        result = _finish(trace, status, None, primitive)
        result.metadata["max_object_pose_drift"] = drift if np.isfinite(drift) else None
        return result
    finally:
        env.close()


def _runtime() -> dict:
    root = Path(__file__).resolve().parent
    versions = {name: importlib.metadata.version(name)
                for name in ("numpy", "pymunk", "shapely", "gymnasium")}
    versions["python"] = platform.python_version()
    import shapely
    versions["geos"] = shapely.geos_version_string
    return dict(dependencies=versions, source_sha256={
        name: _hash(root / name) for name in
        ("pushany_bank.py", "pushany_env.py", "flow_contact_pushany_geometry.py")})


def _contract(asset, pose, primitive, seed) -> dict:
    return dict(schema_version=SCHEMA_VERSION, environment_version=ENV_VERSION,
                primitive_version=PRIMITIVE_VERSION, primitive=asdict(primitive),
                geometry_hash=asset.geometry_hash, sampling_hash=asset.sampling_hash,
                geometry_config=asdict(asset.config), object_pose=pose.tolist(), seed=int(seed),
                pusher_region_id=0, active_contact_policy="exterior_only", runtime=_runtime())


def _initialize(asset_dir, output, asset, contract) -> dict:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".pushany-bank-", dir=output.parent))
    try:
        shutil.copytree(asset_dir, temporary / "shape_asset")
        with np.load(asset_dir / "geometry.npz", allow_pickle=False) as saved:
            geometry = {key: saved[key] for key in saved.files}
        geometry.update(candidate_points_local=asset.points_local, candidate_normals_local=asset.normals_local,
                        candidate_ring_ids=asset.ring_ids, candidate_edge_ids=asset.edge_ids,
                        candidate_arclength=asset.arclength, geom_valid_mask=asset.geom_valid_mask,
                        geometry_hash=np.asarray(asset.geometry_hash), sampling_hash=np.asarray(asset.sampling_hash),
                        length_scale=np.asarray(asset.config.length_scale), mass=np.asarray(asset.mass),
                        moment=np.asarray(asset.moment), pusher_radius=np.asarray(asset.config.pusher_radius))
        _atomic_npz(temporary / "geometry.npz", geometry)
        _atomic_json(temporary / "context.json", dict(
            object_pose=contract["object_pose"], primitive=contract["primitive"],
            units="px, s, rad", state_columns=STATE_COLUMNS,
            phase_codes={"approach": PHASE_APPROACH, "push": PHASE_PUSH, "hold": PHASE_HOLD},
            flow_frame="world displacement from t=0; rotate by -initial_object_angle for local flow",
            time_index="states[k] is after substep k; target[k-1] and phase[k-1] drive substep k",
            impulse_semantics="total impulse on object per arbiter; shared event_id rows repeat this impulse",
        ))
        fixed_files = {str(path.relative_to(temporary)): _hash(path)
                       for path in temporary.rglob("*") if path.is_file()}
        try:
            git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                cwd=Path(__file__).parent, text=True,
                                                stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            git_commit = None
        manifest = dict(contract=contract, contract_sha256=hashlib.sha256(_json(contract).encode()).hexdigest(),
                        fixed_files_sha256=fixed_files, git_commit=git_commit,
                        created_utc=datetime.now(timezone.utc).isoformat(),
                        source_asset_directory=str(asset_dir.resolve()), candidate_count=len(asset.points_local),
                        labels_generated=False)
        _atomic_json(temporary / "manifest.json", manifest)
        if output.exists():
            raise FileExistsError(f"输出目录已存在：{output}")
        temporary.rename(output)
        return manifest
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def _read_rollout(path: Path, contract_sha256: str) -> Rollout | None:
    metadata_path = path.with_suffix(".json")
    # JSON 是提交标志；中断留下的不完整 pair 可按同一合同重采。
    if not metadata_path.exists():
        return None
    metadata = json.loads(metadata_path.read_text())
    if metadata.get("contract_sha256") != contract_sha256:
        raise ValueError(f"响应合同不匹配：{metadata_path}")
    if not path.exists():
        return None
    if _hash(path) != metadata.get("npz_sha256"):
        raise ValueError(f"响应文件校验失败：{path}")
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    if len(arrays["states"]) != metadata["n_total"] + 1 or arrays["states"].shape[1:] != (12,):
        raise ValueError(f"响应状态维度错误：{path}")
    return Rollout(arrays, metadata)


def _journal(output: Path, event: dict) -> None:
    with (output / "executions.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _execute(output, relative, contract_hash, collect) -> Rollout:
    path = output / relative
    attempt = dict(rollout=relative, started_utc=datetime.now(timezone.utc).isoformat())
    _journal(output, dict(event="started", **attempt))
    started = time.perf_counter()
    result = collect()
    result.metadata.update(contract_sha256=contract_hash, execution_started_utc=attempt["started_utc"],
                           collection_seconds=time.perf_counter() - started)
    _atomic_npz(path, result.arrays)
    result.metadata["npz_sha256"] = _hash(path)
    _atomic_json(path.with_suffix(".json"), result.metadata)
    _journal(output, dict(event="completed", status=result.metadata["status"], **attempt))
    return result


def _local_states(states, pose):
    result = states.copy()
    rotation = _rotation(pose[2])
    for columns in (slice(0, 2), slice(6, 8)):
        result[:, columns] = (result[:, columns] - pose[:2]) @ rotation
    for columns in (slice(3, 5), slice(9, 11)):
        result[:, columns] = result[:, columns] @ rotation
    result[:, 8] -= pose[2]
    # 圆工具的初始角固定为 0，没有朝向语义。
    return result[:, [0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11]]


def _compare(reference: Rollout, replay: Rollout, pose, replay_pose) -> dict:
    a, b = reference.arrays, replay.arrays
    same_shape = all(a[key].shape == b[key].shape for key in
                     ("states", "candidate_flow_trajectory", "contact_object_points_local"))
    errors = dict(max_state_abs_error=None, max_flow_abs_error=None, max_contact_local_error=None)
    if same_shape and reference.metadata["numeric_valid"] and replay.metadata["numeric_valid"]:
        errors["max_state_abs_error"] = float(np.max(np.abs(
            _local_states(a["states"], pose) - _local_states(b["states"], replay_pose))))
        errors["max_flow_abs_error"] = float(np.max(np.abs(
            a["candidate_flow_trajectory"] @ _rotation(pose[2])
            - b["candidate_flow_trajectory"] @ _rotation(replay_pose[2]))))
        errors["max_contact_local_error"] = float(np.max(np.abs(
            a["contact_object_points_local"] - b["contact_object_points_local"]), initial=0.0))
    passed = bool(same_shape and reference.metadata["status"] == replay.metadata["status"]
                  and np.array_equal(a["contact_substep"], b["contact_substep"])
                  and all(error is not None and error <= 1e-6 for error in errors.values()))
    return dict(passed=passed, tolerance=1e-6, same_trace_shapes=same_shape, **errors)


def _collect_qc(output, asset, contract_hash, pose, primitive, seed, observed, enabled):
    count = len(asset.points_local)
    tasks = [("repeat", 0, pose.copy()),
             ("translation", count // 2, pose + np.array([37.0, -23.0, 0.0])),
             ("rotation", count - 1, pose + np.array([-19.0, 31.0, 0.63]))]
    reports = []
    for name, candidate, replay_pose in tasks:
        relative = f"qc/{name}-{candidate:04d}.npz"
        replay = _read_rollout(output / relative, contract_hash)
        if replay is None and enabled and candidate in observed:
            def collect():
                result = collect_candidate(asset, candidate, object_pose=replay_pose, primitive=primitive, seed=seed)
                result.metadata.update(kind="qc", qc_kind=name, object_pose=replay_pose.tolist())
                result.metadata["comparison"] = _compare(observed[candidate], result, pose, replay_pose)
                return result
            replay = _execute(output, relative, contract_hash, collect)
        reports.append(dict(kind=name, candidate_id=candidate, state="pending" if replay is None else "completed",
                            comparison=None if replay is None else replay.metadata["comparison"]))
    return reports


def _write_index(output, asset, observed, hold, qc_reports) -> dict:
    count = len(asset.points_local)
    index = dict(candidate_id=np.arange(count, dtype=np.int32),
                 observed_mask=np.zeros(count, dtype=bool), numeric_valid_mask=np.zeros(count, dtype=bool),
                 contact_success_mask=np.zeros(count, dtype=bool),
                 status=np.full(count, "unknown", dtype="<U32"),
                 n_substeps=np.full(count, -1, dtype=np.int32), duration=np.full(count, np.nan),
                 first_contact_substep=np.full(count, -1, dtype=np.int32),
                 rollout_file=np.full(count, "", dtype="<U64"))
    for candidate, result in observed.items():
        metadata = result.metadata
        index["observed_mask"][candidate] = True
        index["numeric_valid_mask"][candidate] = metadata["numeric_valid"]
        index["contact_success_mask"][candidate] = metadata["contact_success"]
        index["status"][candidate] = metadata["status"]
        index["n_substeps"][candidate] = metadata["n_total"]
        index["duration"][candidate] = result.arrays["time"][-1]
        index["first_contact_substep"][candidate] = metadata["first_contact_substep"] or -1
        index["rollout_file"][candidate] = f"rollouts/candidate-{candidate:04d}.npz"
    _atomic_npz(output / "bank.npz", index)
    journal_path = output / "executions.jsonl"
    events = [json.loads(line) for line in journal_path.read_text().splitlines()] if journal_path.exists() else []
    summary = dict(candidate_count=count, observed_count=len(observed), unknown_count=count-len(observed),
                   all_candidates_observed=len(observed) == count,
                   status_counts=dict(Counter(r.metadata["status"] for r in observed.values())),
                   numeric_valid_count=int(index["numeric_valid_mask"].sum()),
                   contact_success_count=int(index["contact_success_mask"].sum()),
                   hold_status=None if hold is None else hold.metadata["status"],
                   hold_max_object_pose_drift=None if hold is None else hold.metadata["max_object_pose_drift"],
                   qc=qc_reports, execution_attempts=sum(e["event"] == "started" for e in events),
                   execution_commits=sum(e["event"] == "completed" for e in events), labels_generated=False)
    _atomic_json(output / "qc" / "summary.json", summary)
    return summary


def collect_bank(asset_dir: str | Path, output: str | Path, *, candidate_start=0, candidate_end=None,
                 candidate_ids=None, resume=True, seed=0, object_pose=DEFAULT_POSE,
                 primitive: PrimitiveConfig | None = None, run_qc=True, progress=None) -> dict:
    asset_dir, output = Path(asset_dir), Path(output)
    asset = load_shape_asset(asset_dir)
    if asset.config.candidate_count != 256:
        raise ValueError("当前 PushAny 数据合同要求外部区域恰好 256 个合法候选")
    primitive = primitive or PrimitiveConfig()
    pose = _pose(object_pose)
    count = len(asset.points_local)
    end = count if candidate_end is None else candidate_end
    if candidate_ids is not None:
        if candidate_start != 0 or candidate_end is not None:
            raise ValueError("candidate_ids 不能与候选范围同时指定")
        requested = list(candidate_ids)
    else:
        if not 0 <= candidate_start <= end <= count:
            raise ValueError("候选范围必须满足 0 <= start <= end <= 256")
        requested = list(range(candidate_start, end))
    if any(isinstance(i, bool) or not isinstance(i, (int, np.integer)) or not 0 <= i < count for i in requested):
        raise ValueError("候选索引必须在 [0,256) 内")
    requested = sorted(set(int(i) for i in requested))
    contract = _contract(asset, pose, primitive, seed)
    if output.exists():
        if not resume:
            raise FileExistsError(f"输出目录已存在：{output}")
        manifest = json.loads((output / "manifest.json").read_text())
        expected_hash = hashlib.sha256(_json(contract).encode()).hexdigest()
        if manifest.get("contract") != contract or manifest.get("contract_sha256") != expected_hash:
            raise ValueError("响应库合同不匹配：几何／采样／初态／原语／源码／依赖／种子发生变化，请使用新输出目录")
        for relative, checksum in manifest["fixed_files_sha256"].items():
            if _hash(output / relative) != checksum:
                raise ValueError(f"响应库静态文件校验失败：{relative}")
    else:
        manifest = _initialize(asset_dir, output, asset, contract)
    contract_hash = manifest["contract_sha256"]
    with (output / ".collect.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("该响应库已有采集进程，请等待它结束") from error
        observed = {}
        # 扫描全部 committed 条目，防止断点后 index 落后；校验全部已采条目。
        for candidate in range(count):
            result = _read_rollout(output / f"rollouts/candidate-{candidate:04d}.npz", contract_hash)
            if result is not None:
                if result.metadata["candidate_id"] != candidate or result.metadata["kind"] != "candidate":
                    raise ValueError("响应候选身份不匹配")
                observed[candidate] = result
        hold = _read_rollout(output / "rollouts/hold.npz", contract_hash)
        if hold is None:
            hold = _execute(output, "rollouts/hold.npz", contract_hash,
                            lambda: collect_hold(asset, object_pose=pose, primitive=primitive, seed=seed))
        skipped, collected = 0, 0
        for candidate in requested:
            if candidate in observed:
                skipped += 1
                continue
            result = _execute(output, f"rollouts/candidate-{candidate:04d}.npz", contract_hash,
                              lambda: collect_candidate(asset, candidate, object_pose=pose, primitive=primitive, seed=seed))
            observed[candidate] = result
            collected += 1
            _write_index(output, asset, observed, hold, [])
            if progress is not None:
                progress(f"candidate {candidate:04d}: {result.metadata['status']} ({len(observed)}/{count})")
        qc_reports = _collect_qc(output, asset, contract_hash, pose, primitive, seed, observed, run_qc)
        summary = _write_index(output, asset, observed, hold, qc_reports)
        manifest.update(summary=summary, bank_npz_sha256=_hash(output / "bank.npz"),
                        updated_utc=datetime.now(timezone.utc).isoformat())
        _atomic_json(output / "manifest.json", manifest)
    return dict(output=str(output), collected_this_run=collected, skipped_this_run=skipped, **summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", required=True, type=Path, help="schema v3 ShapeAsset 目录")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--candidate-start", type=int, default=0)
    parser.add_argument("--candidate-end", type=int, default=None, help="不含末尾索引；默认 256")
    parser.add_argument("--candidates", type=int, nargs="+", help="稀疏试采的候选索引")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--object-pose", type=float, nargs=3, default=DEFAULT_POSE)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--skip-qc", action="store_true", help="暂缓重复／等变重放；hold 仍采集")
    args = parser.parse_args()
    result = collect_bank(args.asset, args.output, candidate_start=args.candidate_start,
                          candidate_end=args.candidate_end, candidate_ids=args.candidates,
                          seed=args.seed, object_pose=args.object_pose, resume=not args.no_resume,
                          run_qc=not args.skip_qc, progress=lambda value: print(value, flush=True))
    print(_json(result), end="")


if __name__ == "__main__":
    main()
