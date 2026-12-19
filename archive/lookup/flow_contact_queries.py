"""从固定物理响应库生成无观测噪声的刚体 flow 请求及效果标签。"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np


QUERY_VERSION = "clean_rigid_queries_v1"
SPLITS = ("train", "validation", "test")
QUOTAS = {
    "response_neighborhood": (488, 97, 195),
    "random_se2": (362, 73, 145),
    "near_zero": (50, 10, 20),
    "out_of_range": (100, 20, 40),
}


def _parameters(translation, angle):
    translation = np.asarray(translation, dtype=np.float64)
    angle = np.asarray(angle, dtype=np.float64)
    if translation.ndim != 2 or translation.shape[1] != 2:
        raise ValueError("translation 必须为 [Q,2]")
    if angle.shape != (len(translation),):
        raise ValueError("angle 必须为 [Q]")
    if not np.isfinite(translation).all() or not np.isfinite(angle).all():
        raise ValueError("目标参数存在非有限值")
    return translation, angle


def rigid_flow(points, translation, angle):
    """以材料点均值为旋转中心，返回 [Q,N,2] 的精确刚体 flow。"""
    points = np.asarray(points, dtype=np.float64)
    translation, angle = _parameters(translation, angle)
    if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 3
            or not np.isfinite(points).all()):
        raise ValueError("points 必须为有限的 [N,2]")
    centered = points - points.mean(axis=0)
    cosine, sine = np.cos(angle)[:, None], np.sin(angle)[:, None]
    flow = np.empty((len(angle), len(points), 2), dtype=np.float64)
    flow[:, :, 0] = ((cosine - 1) * centered[:, 0]
                     - sine * centered[:, 1] + translation[:, 0, None])
    flow[:, :, 1] = (sine * centered[:, 0]
                     + (cosine - 1) * centered[:, 1] + translation[:, 1, None])
    return flow


def target_poses(initial_pose, center, translation, angle):
    """将以材料点中心描述的运动转换成 body 原点的世界目标位姿。"""
    translation, angle = _parameters(translation, angle)
    initial_pose = np.asarray(initial_pose, dtype=np.float64)
    center = np.asarray(center, dtype=np.float64)
    if (initial_pose.shape != (3,) or center.shape != (2,)
            or not np.isfinite(initial_pose).all() or not np.isfinite(center).all()):
        raise ValueError("initial_pose/center 的形状应为 [3]/[2]")
    offset = initial_pose[:2] - center
    cosine, sine = np.cos(angle), np.sin(angle)
    result = np.empty((len(angle), 3), dtype=np.float64)
    result[:, 0] = center[0] + translation[:, 0] + cosine * offset[0] - sine * offset[1]
    result[:, 1] = center[1] + translation[:, 1] + sine * offset[0] + cosine * offset[1]
    result[:, 2] = initial_pose[2] + angle
    return result


def score_flows(flow_target, flow_exec, length_scale, valid_mask=None):
    """计算 mean_i ||F_exec-F_target||²/L²；未知响应列保留 NaN。"""
    targets = np.asarray(flow_target, dtype=np.float64)
    responses = np.asarray(flow_exec, dtype=np.float64)
    if (targets.ndim != 3 or responses.ndim != 3
            or targets.shape[1:] != responses.shape[1:] or targets.shape[-1] != 2):
        raise ValueError("flow_target/flow_exec 必须为 [Q,N,2]/[K,N,2]")
    if not np.isfinite(length_scale) or length_scale <= 0 or not np.isfinite(targets).all():
        raise ValueError("查询必须有限且 length_scale 为正")
    valid = (np.ones(len(responses), dtype=bool) if valid_mask is None
             else np.asarray(valid_mask, dtype=bool))
    if valid.shape != (len(responses),) or not np.isfinite(responses[valid]).all():
        raise ValueError("响应掩码形状错误，或有效响应含非有限值")
    scores = np.full((len(targets), len(responses)), np.nan)
    physical = responses[valid].reshape(int(valid.sum()), targets.shape[1] * 2)
    # 分块计算；每块仅 [256,K,N,2]，避免全量广播和内积相减的近零精度损失。
    for start in range(0, len(targets), 256):
        query = targets[start:start + 256].reshape(-1, targets.shape[1] * 2)
        delta = query[:, None, :] - physical[None, :, :]
        scores[start:start + len(query), valid] = np.sum(delta * delta, axis=2) / (
            targets.shape[1] * length_scale**2)
    return scores


def _distance_squared(translation, angle, other_translation, other_angle, radius_squared):
    """两个刚体 flow 的精确材料点 RMS 距离平方，无需展开所有点。"""
    return (np.sum((np.asarray(other_translation) - translation)**2, axis=-1)
            + 4 * radius_squared * np.sin((np.asarray(other_angle) - angle) / 2)**2)


def _load_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _counts(values):
    return dict(sorted(Counter(np.asarray(values).tolist()).items()))


def _nearest_report(translation, angle, splits, radius_squared, scale):
    report = {}
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        a, b = np.flatnonzero(splits == left), np.flatnonzero(splits == right)
        distances = _distance_squared(
            translation[a, None, :], angle[a, None],
            translation[None, b, :], angle[None, b], radius_squared)
        nearest = np.sqrt(np.min(distances, axis=1))
        report[f"{left}:{right}"] = {
            "minimum_px": float(nearest.min()),
            "minimum_over_a95": float(nearest.min() / scale),
            "median_left_nearest_px": float(np.median(nearest)),
        }
    return report


def _motion_schedule(source, split_index, count, rng):
    if source == "random_se2":
        exact = ((109, 72, 181), (22, 15, 36), (43, 29, 73))[split_index]
        types = np.repeat(["translation", "rotation", "coupled"], exact)
    elif source in ("response_neighborhood", "near_zero"):
        # 近零纯旋转只是一条很短的一维区间，可能被少量桶占尽。
        # 用小幅耦合目标覆盖三维邻域，同时保留唯一精确零请求。
        types = np.repeat("coupled", count)
    else:
        types = np.resize(np.array(["translation", "rotation", "coupled"]), count)
    rng.shuffle(types)
    return types


def generate_clean_queries(bank_dir: Path, output_dir: Path, seed=20261203):
    """读取真实响应库，生成 1600 个 clean 请求、校准集、效果标签和验收报告。"""
    bank_dir, output_dir = Path(bank_dir), Path(output_dir)
    geometry_path, bank_path = bank_dir / "geometry.npz", bank_dir / "response_bank.npz"
    geometry, bank = _load_npz(geometry_path), _load_npz(bank_path)
    points = np.asarray(geometry["initial_points"], dtype=np.float64)
    pose = np.asarray(geometry["initial_pose"], dtype=np.float64)
    if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 3
            or not np.isfinite(points).all() or pose.shape != (3,)
            or not np.isfinite(pose).all()):
        raise ValueError("初始材料点／位姿的形状或数值无效")
    center = points.mean(axis=0)
    length = float(geometry["length_scale"])
    if "center" in geometry and not np.allclose(geometry["center"], center, atol=1e-8):
        raise ValueError("geometry.center 与材料点均值不一致")
    responses = np.asarray(bank["flow_exec"], dtype=np.float64)
    if responses.ndim != 3 or responses.shape[1:] != points.shape:
        raise ValueError("响应与材料点维度不一致")
    candidate_count = len(responses)
    observed = np.asarray(bank["observed_mask"], dtype=bool)
    numeric = np.asarray(bank["numeric_valid_mask"], dtype=bool)
    contact = np.asarray(bank["contact_success"], dtype=bool)
    for mask in (observed, numeric, contact):
        if mask.shape != (candidate_count,):
            raise ValueError("响应状态掩码必须为 [K]")
    valid = observed & numeric
    if not valid.any() or not np.isfinite(responses[valid]).all():
        raise ValueError("没有可用的有限实测响应")
    end_poses = np.asarray(bank["end_poses"], dtype=np.float64)
    if end_poses.shape != (candidate_count, 3) or not np.isfinite(end_poses[valid]).all():
        raise ValueError("end_poses 必须为有限的 [K,3]")
    bank_d = responses.mean(axis=1)
    bank_angle = (end_poses[:, 2] - pose[2] + np.pi) % (2 * np.pi) - np.pi
    expected_end = target_poses(pose, center, bank_d[valid], bank_angle[valid])
    endpoint_residual = np.linalg.norm(expected_end[:, :2] - end_poses[valid, :2], axis=1)
    if endpoint_residual.max() > 1e-6 * length:
        raise ValueError("end_poses 终态平移与 flow_exec 不一致")
    reconstructed = rigid_flow(points, bank_d[valid], bank_angle[valid])
    rigid_residual = np.sqrt(np.mean(np.sum((reconstructed - responses[valid])**2, axis=2), axis=1))
    if rigid_residual.max() > 1e-6 * length:
        raise ValueError("响应不是与 end_poses 一致的刚体 flow")
    radius_squared = float(np.mean(np.sum((points - center)**2, axis=1)))
    if radius_squared <= 0 or not np.isfinite(length) or length <= 0:
        raise ValueError("几何尺度无效")
    radius = np.sqrt(radius_squared)
    eligible = np.flatnonzero(valid & contact)
    if len(eligible) < 2:
        raise ValueError("成功且数值有效的响应少于 2 条，不能定标邻域请求")
    motion_rms = np.sqrt(np.mean(np.sum(responses[eligible]**2, axis=2), axis=1))
    a95 = float(np.percentile(motion_rms, 95))
    measured_b95 = float(np.percentile(np.abs(bank_angle[eligible]), 95))
    if a95 <= 1e-6 * length:
        raise ValueError("响应几乎无运动，请先检查采集原语")
    rotation_fallback = measured_b95 * radius < 1e-4 * a95
    b95 = np.deg2rad(5.0) if rotation_fallback else measured_b95
    # 分桶与近邻阈值只由库与预设常数确定，测试集不参与调参。
    bucket_width, cross_gap, duplicate_gap = 0.01, 0.003 * a95, 1e-6 * a95
    rng = np.random.default_rng(seed)
    bucket_owner = {}
    rows = []
    accepted_d = np.empty((1600, 2), dtype=np.float64)
    accepted_angle = np.empty(1600, dtype=np.float64)
    accepted_split = np.empty(1600, dtype="U10")
    rejections = Counter()
    proposals = 0

    def accept(d, angle, split, source, motion, anchor):
        nonlocal proposals
        proposals += 1
        count = len(rows)
        d = np.asarray(d, dtype=np.float64)
        normalized = np.r_[d / a95, angle * radius / a95]
        bucket = tuple(np.floor(normalized / bucket_width).astype(np.int64).tolist())
        if bucket in bucket_owner and bucket_owner[bucket] != split:
            rejections["bucket_owned_by_other_split"] += 1
            return False
        if count:
            distance = _distance_squared(d, angle, accepted_d[:count], accepted_angle[:count], radius_squared)
            other_split = accepted_split[:count] != split
            if np.any(distance[other_split] < cross_gap**2):
                rejections["cross_split_near_duplicate"] += 1
                return False
            if np.any(distance < duplicate_gap**2):
                rejections["duplicate_query"] += 1
                return False
        if motion != "zero":
            anchor_distance = _distance_squared(d, angle, bank_d[valid], bank_angle[valid], radius_squared)
            if np.any(anchor_distance < duplicate_gap**2):
                rejections["exact_calibration_anchor"] += 1
                return False
        bucket_owner[bucket] = split
        accepted_d[count], accepted_angle[count], accepted_split[count] = d, angle, split
        rows.append((source, motion, split, ":".join(map(str, bucket)), anchor))
        return True

    # 唯一精确停止请求预先固定到训练集；不计算相对噪声。
    accept(np.zeros(2), 0.0, "train", "near_zero", "zero", -1)
    for source, quotas in QUOTAS.items():
        counts = [n - int(source == "near_zero" and i == 0) for i, n in enumerate(quotas)]
        schedules = [_motion_schedule(source, i, count, rng) for i, count in enumerate(counts)]
        anchor_schedules = [np.resize(rng.permutation(eligible), count) for count in counts]
        done = [0, 0, 0]
        # 交替填三个 split，避免先填满训练集再挤占所有近零／邻域参数桶。
        while done != counts:
            for split_index, split in enumerate(SPLITS):
                if done[split_index] == counts[split_index]:
                    continue
                ordinal = done[split_index]
                motion = str(schedules[split_index][ordinal])
                anchor = int(anchor_schedules[split_index][ordinal]) if source == "response_neighborhood" else -1
                motion_ordinal = int(np.sum(schedules[split_index][:ordinal] == motion))
                for attempt in range(20000):
                    # 分层方向与旋转符号在拒绝重采时保持不变。
                    direction = 2 * np.pi * ((ordinal % 12) + rng.random()) / 12
                    unit = np.array([np.cos(direction), np.sin(direction)])
                    # 在每个来源／split／运动类型内部平衡正负转角。
                    sign = 1 if motion_ordinal % 2 == 0 else -1
                    if source == "response_neighborhood":
                        d = bank_d[anchor] + unit * rng.uniform(0.05, 0.20) * a95
                        angle = bank_angle[anchor] + rng.uniform(-0.20, 0.20) * b95
                    elif source == "random_se2":
                        d = unit * rng.uniform(0.1, 1.5) * a95 if motion != "rotation" else np.zeros(2)
                        angle = sign * rng.uniform(0.1, 1.5) * b95 if motion != "translation" else 0.0
                    elif source == "near_zero":
                        # 将平移与旋转分量分配到指定 RMS，总幅度严格小于停止阈值。
                        amplitude = rng.uniform(0.02, 1.0) * min(0.45, 0.05 * a95)
                        ratio = {"translation": 1.0, "rotation": 0.0}.get(motion, rng.uniform(0.15, 0.85))
                        d = unit * amplitude * np.sqrt(ratio)
                        angle = sign * 2 * np.arcsin(min(1.0, amplitude * np.sqrt(1 - ratio) / (2 * radius)))
                    else:
                        d = unit * rng.uniform(2.0, 3.0) * a95 if motion != "rotation" else np.zeros(2)
                        angle = sign * rng.uniform(2.0, 3.0) * b95 if motion != "translation" else 0.0
                    if accept(d, angle, split, source, motion, anchor):
                        break
                else:
                    raise RuntimeError(f"{source}/{split} 无法满足近重复约束；请检查定标或显式修改版本")
                done[split_index] += 1

    translation, angle = accepted_d.copy(), accepted_angle.copy()
    # 文件按 split 排列，顺序只影响存储；所有元信息始终同行变换。
    order = np.concatenate([np.flatnonzero(accepted_split == split) for split in SPLITS])
    translation, angle = translation[order], angle[order]
    meta = np.asarray(rows, dtype=object)[order]
    source, motion, split, groups = [meta[:, i].astype(str) for i in range(4)]
    anchor_index = meta[:, 4].astype(np.int64)
    flow = rigid_flow(points, translation, angle)
    targets = target_poses(pose, center, translation, angle)
    errors = score_flows(flow, responses, length, valid)
    hold = np.asarray(bank["flow_hold"], dtype=np.float64)
    if hold.shape == points.shape:
        hold = np.broadcast_to(hold, responses.shape)
    if hold.shape != responses.shape:
        raise ValueError("flow_hold 必须为 [K,N,2] 或 [N,2]")
    hold_errors = score_flows(flow, hold, length, valid)
    best = np.nanargmin(errors, axis=1)
    best_error = errors[np.arange(len(flow)), best]
    ranks = np.full(errors.shape, -1, dtype=np.int64)
    valid_indices = np.flatnonzero(valid)
    order_by_score = valid_indices[np.argsort(errors[:, valid], axis=1, kind="stable")]
    ranks[np.arange(len(flow))[:, None], order_by_score] = np.arange(int(valid.sum()))
    actual_rms = np.sqrt(np.mean(np.sum(flow**2, axis=2), axis=1))
    nearest = _nearest_report(translation, angle, split, radius_squared, a95)
    assert len(flow) == 1600 and _counts(split) == {"test": 400, "train": 1000, "validation": 200}
    assert _counts(source) == {name: sum(counts) for name, counts in QUOTAS.items()}
    assert np.sum(np.all(flow == 0, axis=(1, 2))) == 1
    if min(item["minimum_px"] for item in nearest.values()) < cross_gap * (1 - 1e-10):
        raise RuntimeError("跨 split 距离验收失败")
    if any(len(set(split[groups == group])) != 1 for group in np.unique(groups)):
        raise RuntimeError("参数桶分组跨 split")

    output_dir.mkdir(parents=True, exist_ok=True)
    protected = ["references_clean.npz", "labels_clean.npz", "calibration_anchors.npz", "clean_query_report.json"]
    if any((output_dir / name).exists() for name in protected):
        raise FileExistsError("输出已存在；请使用新的目录，避免覆盖冻结查询")
    query_path = output_dir / "references_clean.npz"
    np.savez_compressed(
        query_path, query_id=np.array([f"clean_{i:05d}" for i in range(len(flow))]),
        flow_clean=flow, flow_input=flow, flow_target=flow,
        translation=translation, rotation=angle, target_pose=targets,
        source=source, motion_type=motion, split=split, group_id=groups,
        anchor_index=anchor_index, flow_rms_px=actual_rms,
        supervision_semantics=np.array("clean_request"),
        observation_mask=np.ones(flow.shape[:2], dtype=bool),
        stop_by_input=actual_rms <= 0.5,
    )
    np.savez_compressed(
        output_dir / "labels_clean.npz", errors=errors, hold_errors=hold_errors,
        rank=ranks, regret=errors - best_error[:, None],
        improvement=hold_errors - errors, best_index=best,
        minimum_error=best_error, minimum_rms_px=np.sqrt(best_error) * length,
        reachable_1px=np.sqrt(best_error) * length <= 1.0,
        no_candidate_improves=~np.any(errors < hold_errors - 1e-12, axis=1),
        valid_mask=valid, observed_mask=observed, numeric_valid_mask=numeric,
    )
    calibration_errors = score_flows(responses[valid], responses, length, valid)
    np.savez_compressed(
        output_dir / "calibration_anchors.npz", candidate_index=valid_indices,
        flow_exec=responses[valid], translation=bank_d[valid], rotation=bank_angle[valid],
        target_pose=end_poses[valid], errors=calibration_errors,
        split=np.repeat("calibration_only", int(valid.sum())),
    )
    source_stats = {}
    for name in QUOTAS:
        mask = source == name
        source_stats[name] = {
            "count": int(mask.sum()), "split_counts": _counts(split[mask]),
            "motion_counts": _counts(motion[mask]),
            "rotation_sign_counts": _counts(np.sign(angle[mask]).astype(int)),
            "translation_direction_12bins": _counts(
                (np.floor((np.arctan2(translation[mask, 1], translation[mask, 0]) % (2 * np.pi))
                          / (2 * np.pi) * 12).astype(int))[np.linalg.norm(translation[mask], axis=1) > 0]),
            "flow_rms_px_min_median_max": [float(x) for x in np.percentile(actual_rms[mask], [0, 50, 100])],
            "reachable_1px_fraction": float(np.mean(np.sqrt(best_error[mask]) * length <= 1)),
            "no_candidate_improves_fraction": float(np.mean(~np.any(errors[mask] < hold_errors[mask] - 1e-12, axis=1))),
        }
    report = {
        "version": QUERY_VERSION, "seed": int(seed),
        "status": "generated_and_validated_clean_queries",
        "task_scope": "固定 T、固定响应库下的未见请求；不代表未见动力学泛化",
        "bank_directory": str(bank_dir.resolve()),
        "input_sha256": {str(path.name): _sha256(path) for path in (geometry_path, bank_path)},
        "generator_sha256": _sha256(__file__),
        "query_count": len(flow), "candidate_count": candidate_count,
        "material_point_count": len(points), "split_counts": _counts(split),
        "source_counts": _counts(source), "sources": source_stats,
        "calibration_count": int(valid.sum()),
        "successful_response_count_for_scale": len(eligible),
        "scale": {"a95_px": a95, "measured_b95_rad": measured_b95,
                  "sampling_b95_rad": b95, "rotation_fallback_5deg": bool(rotation_fallback),
                  "material_radius_rms_px": float(radius), "length_scale_px": length},
        "sampling": {"response_translation_jitter_over_a95": [0.05, 0.20],
                     "response_rotation_jitter_over_b95": [-0.20, 0.20],
                     "random_translation_magnitude_over_a95": [0.1, 1.5],
                     "random_rotation_magnitude_over_b95": [0.1, 1.5],
                     "random_motion_counts": {"translation": 174, "rotation": 116, "coupled": 290},
                     "near_zero_rms_max_px": min(0.45, 0.05 * a95),
                     "near_zero_motion": "79 coupled + 1 exact zero",
                     "out_of_range_magnitude_over_scale": [2.0, 3.0],
                     "stop_by_visible_input_rms_px": 0.5},
        "split_policy": {"bucket_width_over_a95": bucket_width,
                         "rotation_bucket_coordinate": "rotation_rad * material_radius_rms_px / a95_px",
                         "bucket_key_excludes": ["source", "anchor_index"],
                         "cross_split_gap_over_a95": 0.003,
                         "cross_split_gap_px": cross_gap,
                         "duplicate_and_anchor_exclusion_px": duplicate_gap,
                         "zero_query_split": "train"},
        "cross_split_nearest_flow": nearest,
        "proposal_count": proposals, "rejections": dict(rejections),
        "maximum_bank_rigid_residual_px": float(rigid_residual.max()),
        "maximum_bank_endpoint_residual_px": float(endpoint_residual.max()),
        "maximum_calibration_self_error": float(calibration_errors[np.arange(len(valid_indices)), valid_indices].max()),
        "hold_maximum_rms_px": float(np.sqrt(np.mean(np.sum(hold[valid]**2, axis=2), axis=1)).max()),
        "best_candidate_counts": {str(key): value for key, value in sorted(Counter(best.tolist()).items())},
        "query_sha256": _sha256(query_path),
        "output_sha256": {name: _sha256(output_dir / name) for name in (
            "references_clean.npz", "labels_clean.npz", "calibration_anchors.npz")},
        "limitations": ["仅 clean 请求，尚未生成观测噪声版本或训练模型",
                        "实测响应邻域不保证可达；可达性以候选效果分数判定",
                        "尚未加入冻结上游 planner 的实际访问状态查询"],
    }
    (output_dir / "clean_query_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output_dir / "flow_contact_queries_at_generation.py").write_bytes(Path(__file__).read_bytes())
    _write_report(output_dir, report)
    _write_preview(output_dir, points, flow, translation, angle, source, split)
    return report


def _write_report(output_dir, report):
    scales = report["scale"]
    lines = ["# clean flow 查询生成结果", "", "性质：实际生成与验收结果。", "",
             "已生成 1,600 个 clean 请求，训练／验证／测试为 1,000／200／400。",
             "原始响应锚点另存校准集，未混入正式请求。", "",
             f"定标响应：{report['successful_response_count_for_scale']} 条；"
             f"a95={scales['a95_px']:.6f} px；"
             f"b95={np.rad2deg(scales['measured_b95_rad']):.6f}°。", "",
             "| 来源 | 数量 | 训练／验证／测试 | flow RMS：最小／中位／最大（px） | 推动候选内 1 px 可达比例 |",
             "|---|---:|---|---|---:|"]
    for name, item in report["sources"].items():
        counts = item["split_counts"]
        lines.append(f"| {name} | {item['count']} | "
                     + "/".join(str(counts[s]) for s in SPLITS) + " | "
                     + "/".join(f"{v:.3f}" for v in item["flow_rms_px_min_median_max"]) + " | "
                     + f"{item['reachable_1px_fraction']:.1%} |")
    lines += ["", "可达比例仅评价 64 个推动候选，不包含停止；近零请求使用统一停止规则。",
              "参数桶不跨集合；另外拒绝跨集合的近重复刚体 flow。", "",
              "| 集合对 | 最近 flow RMS 距离（px） | 除以 a95 |", "|---|---:|---:|"]
    for pair, item in report["cross_split_nearest_flow"].items():
        lines.append(f"| {pair} | {item['minimum_px']:.6f} | {item['minimum_over_a95']:.6f} |")
    lines += ["", f"距离下限为 {report['split_policy']['cross_split_gap_px']:.6f} px。",
              f"响应刚体重建最大残差 {report['maximum_bank_rigid_residual_px']:.3g} px；"
              f"锚点自评分最大值 {report['maximum_calibration_self_error']:.3g}。", "",
              "文件：", "", "- `references_clean.npz`：flow、SE(2) 目标、来源、group ID、split。",
              "- `labels_clean.npz`：候选误差、排名、同窗 hold、改善量及可达诊断。",
              "- `calibration_anchors.npz`：独立校准集。",
              "- [查询预览](clean_query_preview.html)：灰色初态、橙色目标、蓝色位移箭头。",
              "- [完整验收记录](clean_query_report.json)：随机种子、阈值和输入／输出哈希。", "",
              "局限：", ""] + [f"- {item}" for item in report["limitations"]]
    (output_dir / "clean_query_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_preview(output_dir, points, flow, translation, angle, sources, splits):
    """输出可直接打开的几何预览；箭头使用真实位移，不放大 flow。"""
    cards = []
    center = points.mean(axis=0)
    for name in QUOTAS:
        indices = np.flatnonzero(sources == name)
        rms = np.sqrt(np.mean(np.sum(flow[indices]**2, axis=2), axis=1))
        ranked = indices[np.argsort(rms)]
        for index in ranked[[0, len(ranked) // 2, -1]]:
            initial, target = points - center, points + flow[index] - center
            joint = np.vstack((initial, target))
            minimum, maximum = joint.min(axis=0) - 12, joint.max(axis=0) + 12
            polygon = " ".join(f"{p[0]:.4f},{p[1]:.4f}" for p in initial)
            future = " ".join(f"{p[0]:.4f},{p[1]:.4f}" for p in target)
            arrows = []
            for start, end in zip(initial[::8], target[::8]):
                arrows.append(f'<line x1="{start[0]}" y1="{start[1]}" x2="{end[0]}" y2="{end[1]}" '
                              'stroke="#176ca4" stroke-width="0.7" marker-end="url(#arrow)"/>')
            cards.append(f'<article><p><b>{name}</b> · {splits[index]} · clean_{index:05d}</p>'
                         f'<svg viewBox="{minimum[0]} {minimum[1]} {maximum[0]-minimum[0]} {maximum[1]-minimum[1]}">'
                         '<defs><marker id="arrow" markerWidth="4" markerHeight="4" refX="3" refY="2" orient="auto">'
                         '<path d="M0,0 L4,2 L0,4" fill="none" stroke="#176ca4"/></marker></defs>'
                         f'<polygon points="{polygon}" fill="#eceff1" stroke="#8a969d" stroke-width="0.6"/>'
                         f'<polygon points="{future}" fill="none" stroke="#db6b19" stroke-width="1"/>'
                         + "".join(arrows) + '</svg>'
                         f'<p>中心平移 ({translation[index,0]:.3f}, {translation[index,1]:.3f}) px；'
                         f'转角 {np.rad2deg(angle[index]):.3f}°</p></article>')
    html = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>clean flow 查询预览</title>'
            '<style>body{font:15px system-ui;margin:28px;color:#253443;background:#f8fafc}'
            'main{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px}'
            'article{background:white;border:1px solid #dce4eb;border-radius:10px;padding:14px}'
            'svg{width:100%;height:250px}p{line-height:1.6}</style>'
            '<h1>clean flow 查询预览</h1><p>每类取幅度最小、中位、最大的请求。灰色为初态，橙色为目标，'
            '蓝色箭头为真实位移；每个面板自动适配视野。近零位移在此比例下较小。</p><main>'
            + "".join(cards) + '</main></html>')
    (output_dir / "clean_query_preview.html").write_text(html, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261203)
    args = parser.parse_args()
    report = generate_clean_queries(args.bank_dir, args.output, args.seed)
    print(json.dumps({key: report[key] for key in ("query_count", "split_counts", "source_counts", "scale")},
                     ensure_ascii=False, indent=2))
    print(f"结果：{args.output.resolve()}")


if __name__ == "__main__":
    main()
