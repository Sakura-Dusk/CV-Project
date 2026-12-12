"""复用 PushAny 真实响应，生成刚体 flow 查询与完整子步的面积覆盖率标签。"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np
import shapely
from shapely.geometry import Polygon

from flow_contact_pushany_geometry import ShapeAsset, load_shape_asset


SCHEMA_VERSION = 1
QUERY_VERSION = "pushany_com_rigid_queries_v1"
LABEL_VERSION = "pushany_full_substep_peak_coverage_v1"
SCORABLE_STATUSES = {"ok", "early_detach", "no_contact_timeout", "contact_mismatch", "initial_multi_contact"}
INVALID_STATUSES = {"initial_overlap", "excessive_penetration", "nonfinite_state"}


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def _rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def rigid_flow(points, motion):
    """motion=[dx,dy,phi] 绕资产面积质心原点旋转；不减采样点均值。"""
    points, motion = np.asarray(points, dtype=float), np.asarray(motion, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 2 or motion.ndim != 2 or motion.shape[1] != 3
            or not np.isfinite(points).all() or not np.isfinite(motion).all()):
        raise ValueError("points/motion 必须是有限的 [N,2]/[Q,3]")
    c, s = np.cos(motion[:, 2]), np.sin(motion[:, 2])
    matrices = np.stack([c, -s, s, c], axis=-1).reshape(-1, 2, 2)
    return np.einsum("qij,nj->qni", matrices, points) + motion[:, None, :2] - points


def target_poses(initial_pose, motion):
    initial_pose, motion = np.asarray(initial_pose, dtype=float), np.asarray(motion, dtype=float)
    if (initial_pose.shape != (3,) or motion.ndim != 2 or motion.shape[1] != 3
            or not np.isfinite(initial_pose).all() or not np.isfinite(motion).all()):
        raise ValueError("initial_pose/motion 必须为有限的 [3]/[Q,3]")
    result = motion.copy()
    result[:, :2] = motion[:, :2] @ _rotation(initial_pose[2]).T + initial_pose[:2]
    result[:, 2] += initial_pose[2]
    return result


def _local_motion(poses, initial):
    motion = np.asarray(poses).copy()
    motion[:, :2] = (motion[:, :2] - initial[:2]) @ _rotation(initial[2])
    motion[:, 2] = (motion[:, 2] - initial[2] + np.pi) % (2 * np.pi) - np.pi
    return motion


@dataclass(frozen=True)
class QueryConfig:
    response_neighborhood: int = 48
    random_se2: int = 48
    difficult_combination: int = 16
    near_zero: int = 8
    out_of_range: int = 8
    calibration_count: int = 8
    translation_over_L: float = .08
    rotation_degrees: float = 10.0

    def __post_init__(self):
        for name in ("response_neighborhood", "random_se2", "difficult_combination", "near_zero",
                     "out_of_range", "calibration_count"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} 必须为非负整数")
        if sum(getattr(self, name) for name in ("response_neighborhood", "random_se2",
               "difficult_combination", "near_zero", "out_of_range")) == 0:
            raise ValueError("至少需要一个普通查询")
        for name in ("translation_over_L", "rotation_degrees"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} 必须为有限正数")


@dataclass(frozen=True)
class LabelConfig:
    tie_tolerance: float = 1e-10
    gain_epsilon: float = 1e-3
    improvement_threshold: float = 1e-4
    temperature: float | None = None
    geometry_chunk_size: int = 2048

    def __post_init__(self):
        for name in ("tie_tolerance", "gain_epsilon", "improvement_threshold"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} 必须为有限正数")
        if self.temperature is not None and (not np.isfinite(self.temperature) or self.temperature <= 0):
            raise ValueError("temperature 必须为有限正数")
        if (isinstance(self.geometry_chunk_size, bool) or not isinstance(self.geometry_chunk_size, int)
                or self.geometry_chunk_size < 1):
            raise ValueError("geometry_chunk_size 必须为正整数")


@dataclass
class ResponseBank:
    asset: ShapeAsset
    initial_pose: np.ndarray
    traces: dict[int, dict]
    observed_mask: np.ndarray
    numeric_valid_mask: np.ndarray
    contact_success_mask: np.ndarray
    status: np.ndarray
    hold: dict
    source_hashes: dict[str, str]
    contract: dict

    @property
    def label_mask(self):
        return self.observed_mask & self.numeric_valid_mask & np.isin(self.status, list(SCORABLE_STATUSES))


def load_response_bank(directory: str | Path) -> ResponseBank:
    """校验来源与子步合同，只读加载；不要求当前执行代码与历史采集源码相同。"""
    directory = Path(directory)
    hashes = {}

    def checked(relative, expected=None):
        path = directory / relative
        actual = _hash(path)
        if expected is not None and actual != expected:
            raise ValueError(f"文件校验失败：{relative}")
        hashes[relative] = actual
        return path

    manifest = json.loads(checked("manifest.json").read_text())
    contract = manifest["contract"]
    contract_hash = hashlib.sha256(_json(contract).encode()).hexdigest()
    if manifest.get("contract_sha256") != contract_hash or contract.get("schema_version") != 1:
        raise ValueError("响应库合同校验失败")
    if contract.get("pusher_region_id") != 0 or contract.get("active_contact_policy") != "exterior_only":
        raise ValueError("仅支持外部区域响应库")
    for relative, checksum in manifest["fixed_files_sha256"].items():
        checked(relative, checksum)
    asset = load_shape_asset(directory / "shape_asset")
    if (asset.config.candidate_count != 256 or contract["geometry_hash"] != asset.geometry_hash
            or contract["sampling_hash"] != asset.sampling_hash):
        raise ValueError("几何与响应库不匹配")
    geometry = _load(directory / "geometry.npz")
    for name, value in (("candidate_points_local", asset.points_local),
                        ("candidate_normals_local", asset.normals_local), ("geom_valid_mask", asset.geom_valid_mask)):
        if not np.array_equal(geometry[name], value):
            raise ValueError(f"候选几何不匹配：{name}")
    index = _load(checked("bank.npz", manifest["bank_npz_sha256"]))
    for name in ("observed_mask", "numeric_valid_mask", "contact_success_mask", "status"):
        if index[name].shape != (256,):
            raise ValueError(f"候选索引维度错误：{name}")
    if not np.array_equal(index["candidate_id"], np.arange(256)):
        raise ValueError("候选索引身份错误")
    pose = np.asarray(contract["object_pose"], dtype=float)
    if pose.shape != (3,) or not np.isfinite(pose).all():
        raise ValueError("公共初态无效")

    def read_trace(relative, kind, candidate=None):
        metadata = json.loads(checked(str(Path(relative).with_suffix(".json"))).read_text())
        if (metadata["contract_sha256"] != contract_hash or metadata["kind"] != kind
                or metadata["candidate_id"] != candidate):
            raise ValueError(f"轨迹身份不匹配：{relative}")
        data = _load(checked(relative, metadata["npz_sha256"]))
        states, times, phases = data["states"], data["time"], data["phase"]
        n = metadata["n_total"]
        if (states.shape != (n + 1, 12) or times.shape != (n + 1,) or phases.shape != (n,)
                or data["pd_targets"].shape != (n, 2)
                or not np.allclose(times, np.arange(n + 1) * contract["primitive"]["dt"], rtol=0, atol=1e-12)):
            raise ValueError(f"子步时钟／维度错误：{relative}")
        if not np.array_equal(states[0, 6:9], pose) or np.any(states[0, [3, 4, 5, 9, 10, 11]] != 0):
            raise ValueError(f"静止初态不一致：{relative}")
        if metadata["numeric_valid"]:
            if not all(np.isfinite(value).all() for value in data.values()):
                raise ValueError(f"有效响应包含非有限值：{relative}")
            expected = rigid_flow(asset.points_local, _local_motion(states[:, 6:9], pose)) @ _rotation(pose[2]).T
            if (data["candidate_flow_trajectory"].shape != (n + 1, 256, 2)
                    or not np.allclose(expected, data["candidate_flow_trajectory"], rtol=0, atol=1e-8)):
                raise ValueError(f"材料点 flow 与位姿不一致：{relative}")
        if kind == "candidate":
            for key in ("numeric_valid", "contact_success", "status"):
                index_key = key + "_mask" if key != "status" else key
                if metadata[key] != index[index_key][candidate]:
                    raise ValueError(f"索引与轨迹状态不一致：{relative}")
        return dict(states=states, time=times, phase=phases, metadata=metadata)

    traces = {}
    for candidate in range(256):
        if index["observed_mask"][candidate]:
            if str(index["status"][candidate]) not in SCORABLE_STATUSES | INVALID_STATUSES:
                raise ValueError("未知响应状态，需明确标签规则后再评分")
            traces[candidate] = read_trace(f"rollouts/candidate-{candidate:04d}.npz", "candidate", candidate)
        elif (directory / f"rollouts/candidate-{candidate:04d}.json").exists():
            raise ValueError("存在尚未纳入索引的响应，请先续采以完成响应库提交")
        elif (index["status"][candidate] != "unknown" or index["numeric_valid_mask"][candidate]
              or index["contact_success_mask"][candidate]):
            raise ValueError("未采点必须保持 unknown 且掩码为 False")
    hold = read_trace("rollouts/hold.npz", "hold")
    if (hold["metadata"]["status"] != "ok" or not hold["metadata"]["numeric_valid"]
            or len(hold["phase"]) != contract["primitive"]["hold_substeps"]
            or not np.all(hold["phase"] == 2)
            or not np.allclose(hold["states"][:, 6:9], pose, rtol=0, atol=1e-9)):
        raise ValueError("hold 质检未通过，不能生成正式面积标签")
    return ResponseBank(asset, pose, traces, index["observed_mask"], index["numeric_valid_mask"],
                        index["contact_success_mask"], index["status"], hold, hashes, contract)


def generate_queries(bank: ResponseBank, config: QueryConfig | None = None, *, seed=0,
                     split="train", shape_group_id=None):
    config = config or QueryConfig()
    if split not in ("train", "validation", "test", "diagnostic"):
        raise ValueError("无效 split；同形状的所有查询必须在同一划分")
    rng = np.random.default_rng(seed)
    length = bank.asset.config.length_scale
    radius, angle_max = config.translation_over_L * length, np.deg2rad(config.rotation_degrees)
    shape_group_id = shape_group_id or bank.asset.geometry_hash
    sources = []
    for candidate, trace in sorted(bank.traces.items()):
        if not bank.label_mask[candidate] or not bank.contact_success_mask[candidate]:
            continue
        motion = _local_motion(trace["states"][:, 6:9], bank.initial_pose)
        for step in np.flatnonzero(trace["phase"] == 1) + 1:
            if step < len(motion) - 1 and np.linalg.norm(rigid_flow(bank.asset.points_local, motion[step:step+1])) > 1e-5:
                sources.append((candidate, int(step), motion[step]))
    if not sources and (config.response_neighborhood or config.difficult_combination or config.calibration_count):
        raise ValueError("响应邻域与校准需要至少一条成功短推的非零中途位姿")

    def random_motion(radius_scale=1.0, angle_scale=1.0, kind="coupled"):
        direction = rng.uniform(-np.pi, np.pi)
        magnitude = radius_scale * radius * np.sqrt(rng.uniform(.01, 1.0))
        translation = magnitude * np.array([np.cos(direction), np.sin(direction)])
        angle = angle_scale * angle_max * rng.uniform(-1, 1)
        if kind == "translation":
            angle = 0.0
        elif kind == "rotation":
            translation[:] = 0.0
        return np.r_[translation, angle]

    ordinary, anchors, accepted = [], [], []

    def unique(motion):
        # 排除重复／几乎相同的材料点 flow，不把一次静止状态复制为多条查询。
        flow = rigid_flow(bank.asset.points_local, np.asarray(motion)[None])[0]
        if any(np.sqrt(np.mean(np.sum((flow - old)**2, axis=1))) < 1e-5 * length for old in accepted):
            return False
        accepted.append(flow)
        return True

    def record(destination, motion, source, candidate=-1, substep=-1, kind="coupled"):
        destination.append(dict(motion=np.asarray(motion), source=source, source_candidate=candidate,
                                source_substep=substep, motion_kind=kind))

    # 校准与普通查询分开；优先分散候选，再随机选择中途子步。
    available = sorted(set(item[0] for item in sources))
    for k in range(config.calibration_count):
        candidate = available[(k * len(available) // max(config.calibration_count, 1)) % len(available)]
        pool = [item for item in sources if item[0] == candidate]
        for _ in range(1000):
            candidate, step, motion = pool[rng.integers(len(pool))]
            if unique(motion):
                record(anchors, motion, "calibration", candidate, step)
                break
        else:
            raise ValueError("校准位姿不足，不能复制静止或重复子步来凑数")
    for source in ("response_neighborhood", "random_se2", "difficult_combination", "near_zero", "out_of_range"):
        count = getattr(config, source)
        for k in range(count):
            for _ in range(1000):
                candidate = step = -1
                kind = "coupled"
                if source in ("response_neighborhood", "difficult_combination"):
                    candidate, step, base = sources[rng.integers(len(sources))]
                    if source == "response_neighborhood":
                        scale = rng.uniform(.05, .2)
                        motion = base + random_motion(scale, scale)
                    else:
                        # 反转实测平移而保留旋转趋势，制造耦合挑战；不声称经教师证明不可实现。
                        motion = base.copy()
                        norm = np.linalg.norm(base[:2])
                        motion[:2] = (-base[:2] / norm if norm > 1e-12 else np.array([1., 0.])) * radius * rng.uniform(.5, 1)
                        motion[2] = np.clip(base[2] * rng.uniform(.75, 1.25), -angle_max, angle_max)
                elif source == "random_se2":
                    kind = ("translation", "rotation", "coupled", "coupled")[k % 4]
                    motion = random_motion(kind=kind)
                elif source == "near_zero":
                    motion = np.zeros(3) if k == 0 else random_motion(.03, .03)
                    kind = "zero" if k == 0 else "coupled"
                else:
                    kind = ("translation", "rotation", "coupled")[k % 3]
                    motion = random_motion(kind=kind)
                    if kind != "rotation":
                        motion[:2] *= radius * rng.uniform(1.25, 2) / np.linalg.norm(motion[:2])
                    if kind != "translation":
                        motion[2] = rng.choice([-1., 1.]) * angle_max * rng.uniform(1.25, 2)
                if unique(motion):
                    record(ordinary, motion, source, candidate, step, kind)
                    break
            else:
                raise ValueError(f"无法生成足量不同查询：{source}")

    def arrays(rows, prefix):
        motion = np.asarray([row["motion"] for row in rows], dtype=float).reshape(-1, 3)
        groups = [f"{shape_group_id}:response:{row['source_candidate']}" if row["source_candidate"] >= 0
                  else f"{shape_group_id}:{prefix}:{i}" for i, row in enumerate(rows)]
        return dict(motion_local=motion, target_pose_world=target_poses(bank.initial_pose, motion),
                    flow_ref=rigid_flow(bank.asset.points_local, motion),
                    query_id=np.asarray([f"{prefix}-{i:04d}" for i in range(len(rows))], dtype="<U32"),
                    source=np.asarray([row["source"] for row in rows], dtype="<U32"),
                    motion_kind=np.asarray([row["motion_kind"] for row in rows], dtype="<U16"),
                    source_candidate=np.asarray([row["source_candidate"] for row in rows], dtype=np.int32),
                    source_substep=np.asarray([row["source_substep"] for row in rows], dtype=np.int32),
                    group_id=np.asarray(groups), split=np.full(len(rows), split),
                    shape_group_id=np.asarray(shape_group_id))
    return arrays(ordinary, "query"), arrays(anchors, "calibration")


def _polygon_at(asset, motion):
    rotation = _rotation(motion[2])
    rings = [ring @ rotation.T + motion[:2] for ring in asset.rings]
    return Polygon(rings[0], rings[1:])


class CoverageCache:
    """只合并完全相同的位姿，保留每个原始子步的逆索引；不跳帧。"""

    def __init__(self, bank: ResponseBank):
        self.slices = {}
        poses, offset = [], 0
        for candidate in np.flatnonzero(bank.label_mask):
            motion = _local_motion(bank.traces[int(candidate)]["states"][:, 6:9], bank.initial_pose)
            self.slices[int(candidate)] = slice(offset, offset + len(motion))
            poses.append(motion)
            offset += len(motion)
        if not poses:
            raise ValueError("没有可评分的实测响应")
        hold_motion = _local_motion(bank.hold["states"][:, 6:9], bank.initial_pose)
        self.hold_slice = slice(offset, offset + len(hold_motion))
        poses.append(hold_motion)
        self.unique_poses, self.inverse = np.unique(np.vstack(poses), axis=0, return_inverse=True)
        self.polygons = np.asarray([_polygon_at(bank.asset, pose) for pose in self.unique_poses], dtype=object)

    def coverage(self, asset, motion, chunk_size):
        target = _polygon_at(asset, motion)
        values = np.empty(len(self.polygons))
        for start in range(0, len(values), chunk_size):
            objects = self.polygons[start:start + chunk_size]
            values[start:start + len(objects)] = shapely.area(shapely.intersection(objects, target)) / target.area
        if not np.isfinite(values).all() or np.any(values < -1e-8) or np.any(values > 1 + 1e-8):
            raise ValueError("面积覆盖率计算产生无效值")
        return np.clip(values, 0., 1.)[self.inverse]


def _peak(values, tolerance):
    maximum = float(np.max(values))
    # 返回原始最大值；容差仅用于选择最早的并列峰值时刻。
    step = int(np.flatnonzero(values >= maximum - tolerance)[0])
    return maximum, step


def score_queries(bank: ResponseBank, queries: dict, config: LabelConfig | None = None,
                  *, cache: CoverageCache | None = None, progress=None):
    config = config or LabelConfig()
    cache = cache or CoverageCache(bank)
    motions = np.asarray(queries["motion_local"], dtype=float)
    if motions.ndim != 2 or motions.shape[1:] != (3,) or not np.isfinite(motions).all():
        raise ValueError("查询运动必须为有限 [Q,3]")
    count = len(motions)
    valid = bank.label_mask
    output = {key: np.full((count, 256), np.nan) for key in
              ("coverage_max", "coverage_end", "peak_time", "coverage_at_peak", "flow_rms_at_peak")}
    output.update(coverage_initial=np.empty(count), peak_substep=np.full((count, 256), -1, dtype=np.int32),
                  peak_pose_world=np.full((count, 256, 3), np.nan),
                  label_mask=np.broadcast_to(valid, (count, 256)).copy(),
                  observed_mask=bank.observed_mask.copy(), numeric_valid_mask=bank.numeric_valid_mask.copy(),
                  contact_success_mask=bank.contact_success_mask.copy(), status=bank.status.copy(),
                  hold_coverage_max=np.empty(count), hold_coverage_end=np.empty(count),
                  hold_max_abs_error=np.empty(count))
    for q, motion in enumerate(motions):
        coverages = cache.coverage(bank.asset, motion, config.geometry_chunk_size)
        target = _polygon_at(bank.asset, motion)
        initial = float(np.clip(bank.asset.polygon.intersection(target).area / target.area, 0, 1))
        output["coverage_initial"][q] = initial
        hold = coverages[cache.hold_slice]
        output["hold_coverage_max"][q] = np.max(hold)
        output["hold_coverage_end"][q] = hold[-1]
        output["hold_max_abs_error"][q] = np.max(np.abs(hold - initial))
        if output["hold_max_abs_error"][q] > 1e-6:
            raise ValueError("hold 面积覆盖率与初态不一致")
        for candidate, indices in cache.slices.items():
            curve = coverages[indices]
            peak, step = _peak(curve, config.tie_tolerance)
            trace = bank.traces[candidate]
            pose = trace["states"][step, 6:9]
            output["coverage_max"][q, candidate] = peak
            output["coverage_end"][q, candidate] = curve[-1]
            output["peak_substep"][q, candidate] = step
            output["peak_time"][q, candidate] = trace["time"][step]
            output["peak_pose_world"][q, candidate] = pose
            output["coverage_at_peak"][q, candidate] = curve[step]
            actual_motion = _local_motion(pose[None], bank.initial_pose)
            delta = rigid_flow(bank.asset.points_local, actual_motion)[0] - rigid_flow(bank.asset.points_local, motion[None])[0]
            output["flow_rms_at_peak"][q, candidate] = np.sqrt(np.mean(np.sum(delta * delta, axis=1)))
        if progress is not None and (q % 8 == 0 or q + 1 == count):
            progress(f"scored {q + 1}/{count} queries against {int(valid.sum())} measured candidates")
    output["contact_score"] = output["coverage_max"].copy()
    output["gain"] = output["coverage_max"] - output["coverage_initial"][:, None]
    output["normalized_gain"] = np.clip(output["gain"] / np.maximum(
        1 - output["coverage_initial"][:, None], config.gain_epsilon), 0, 1)
    output["best_gain_observed"] = np.max(output["gain"][:, valid], axis=1)
    output["has_improving_contact_observed"] = output["best_gain_observed"] > config.improvement_threshold
    output["near_complete"] = output["coverage_initial"] >= 1 - config.gain_epsilon
    output["ranking_mask"] = output["has_improving_contact_observed"] & ~output["near_complete"]
    output["all_candidates_labeled"] = np.asarray(bool(valid.all()))
    if config.temperature is not None:
        probability = np.full((count, 256), np.nan)
        probability[:, valid] = 0
        for q in np.flatnonzero(output["ranking_mask"]):
            scores = output["normalized_gain"][q, valid]
            weights = np.exp((scores - scores.max()) / config.temperature)
            probability[q, valid] = weights / weights.sum()
        output["selection_probability"] = probability
    return output


def _write_npz(path, arrays):
    np.savez_compressed(path, **arrays)


def build_dataset(bank_directory: str | Path, output: str | Path, *, seed=0, split="train",
                  shape_group_id=None, query_config: QueryConfig | None = None,
                  label_config: LabelConfig | None = None, progress=None):
    """生成独立派生目录，原始响应只读；同合同的已完成输出可直接复用。"""
    started = time.perf_counter()
    bank_directory, output = Path(bank_directory), Path(output)
    query_config, label_config = query_config or QueryConfig(), label_config or LabelConfig()
    bank = load_response_bank(bank_directory)
    contract = dict(schema_version=SCHEMA_VERSION, query_version=QUERY_VERSION, label_version=LABEL_VERSION,
                    source_files_sha256=bank.source_hashes, bank_contract=bank.contract,
                    query_config=asdict(query_config), label_config=asdict(label_config), seed=seed, split=split,
                    shape_group_id=shape_group_id or bank.asset.geometry_hash,
                    source_sha256=_hash(Path(__file__)), dependencies=dict(numpy=np.__version__, shapely=shapely.__version__,
                                                                         geos=shapely.geos_version_string))
    if output.exists():
        manifest = json.loads((output / "manifest.json").read_text())
        if manifest["contract"] != contract:
            raise ValueError("派生数据合同不匹配，请使用新的输出目录")
        for relative, checksum in manifest["files_sha256"].items():
            if _hash(output / relative) != checksum:
                raise ValueError(f"派生文件校验失败：{relative}")
        return dict(output=str(output), reused=True, **manifest["summary"])
    references, calibration = generate_queries(bank, query_config, seed=seed, split=split,
                                               shape_group_id=shape_group_id)
    cache = CoverageCache(bank)
    labels = score_queries(bank, references, label_config, cache=cache, progress=progress)
    calibration_labels = score_queries(bank, calibration, label_config, cache=cache, progress=progress)
    source_candidates = calibration["source_candidate"]
    anchor_scores = calibration_labels["contact_score"][np.arange(len(source_candidates)), source_candidates]
    if len(anchor_scores) and np.any(anchor_scores < 1 - 1e-6):
        raise ValueError("中途位姿校准未达到覆盖率 1，拒绝输出")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".pushany-labels-", dir=output.parent))
    try:
        _write_npz(temporary / "references.npz", references)
        _write_npz(temporary / "labels.npz", labels)
        _write_npz(temporary / "calibration_references.npz", calibration)
        _write_npz(temporary / "calibration_labels.npz", calibration_labels)
        length = bank.asset.config.length_scale
        _write_npz(temporary / "training.npz", dict(
            points_local=(bank.asset.points_local / length).astype(np.float32),
            normals_local=bank.asset.normals_local.astype(np.float32),
            flow_ref=(references["flow_ref"] / length).astype(np.float32),
            contact_score=labels["contact_score"].astype(np.float32), label_mask=labels["label_mask"],
            query_id=references["query_id"], group_id=references["group_id"], split=references["split"],
            shape_group_id=references["shape_group_id"], length_scale=np.asarray(length)))
        shutil.copyfile(bank_directory / "geometry.npz", temporary / "geometry.npz")
        summary = dict(query_count=len(references["motion_local"]), calibration_count=len(source_candidates),
                       source_counts=dict(Counter(references["source"].tolist())),
                       observed_candidates=int(bank.observed_mask.sum()), labeled_candidates=int(bank.label_mask.sum()),
                       unknown_candidates=int((~bank.observed_mask).sum()),
                       all_candidates_labeled=bool(bank.label_mask.all()),
                       calibration_min_source_coverage=float(anchor_scores.min()) if len(anchor_scores) else None,
                       max_hold_coverage_error=float(labels["hold_max_abs_error"].max()),
                       improving_queries_observed=int(labels["has_improving_contact_observed"].sum()),
                       near_complete_queries=int(labels["near_complete"].sum()),
                       full_substep_states=len(cache.inverse), unique_poses=len(cache.unique_poses),
                       split=split, generation_seconds=time.perf_counter() - started,
                       physics_executions_added=0)
        (temporary / "qc.json").write_text(_json(summary))
        manifest = dict(contract=contract, summary=summary, source_bank=str(bank_directory.resolve()),
                        created_utc=datetime.now(timezone.utc).isoformat(),
                        score_semantics="max target-area coverage over t=0 and every executed physics substep",
                        coordinates="asset area-centroid local frame; training points and flow divided by L",
                        invalid_score="NaN in archives; mask required in training",
                        failure_policy={"scorable": sorted(SCORABLE_STATUSES), "excluded": sorted(INVALID_STATUSES)},
                        files_sha256={path.name: _hash(path) for path in temporary.iterdir()})
        (temporary / "manifest.json").write_text(_json(manifest))
        if output.exists():
            raise FileExistsError(f"输出目录已存在：{output}")
        temporary.rename(output)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return dict(output=str(output), reused=False, **summary)


def load_training_sample(directory: str | Path, index: int):
    """返回有限的模型张量与显式掩码；未知分数只在加载时使用 0 占位。"""
    arrays = _load(Path(directory) / "training.npz")
    if isinstance(index, bool) or not isinstance(index, (int, np.integer)) or not 0 <= index < len(arrays["flow_ref"]):
        raise ValueError("无效查询索引")
    mask = arrays["label_mask"][index]
    return dict(points_local=arrays["points_local"], normals_local=arrays["normals_local"],
                flow_ref=arrays["flow_ref"][index],
                contact_score=np.where(mask, arrays["contact_score"][index], 0), label_mask=mask)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split", choices=["train", "validation", "test", "diagnostic"], default="train")
    parser.add_argument("--shape-group-id")
    parser.add_argument("--temperature", type=float)
    args = parser.parse_args()
    result = build_dataset(args.bank, args.output, seed=args.seed, split=args.split,
                           shape_group_id=args.shape_group_id, label_config=LabelConfig(temperature=args.temperature),
                           progress=lambda value: print(value, flush=True))
    print(_json(result), end="")


if __name__ == "__main__":
    main()
