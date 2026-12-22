"""Adaptive Flow 的二维候选采样和推杆首次接触可达性预处理。

这个模块实现 ``2d-geometry-generation.md`` 中的候选协议。资产目录读取复用
``pushany_generator`` 内置的几何资产格式。

每个几何包含：

* 沿全部边界环弧长均匀采样的 256 个基础候选；
* 在真实折角处追加多个法向方向候选；
* 对有限半径圆形推杆从无界外部接近时的首次接触做几何检查。

不可达候选不会从候选表删除。``candidate_mask`` 表示候选行是否存在，
``reachability_mask`` 表示当前推杆配置是否可以执行该候选。这样同一套
Contact 候选仍可以被不同的 Action 后端复用。

当前推杆模型是局部坐标中的圆盘。更换推杆半径时重新运行预处理即可。
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from shapely.geometry import LineString, Point, Polygon


ARRAY_NAMES = (
    "points_local", "normals_local", "candidate_mask", "parent_index",
    "corner_id", "direction_id", "ring_id", "edge_id", "arclength",
    "corner_type", "reachability_mask", "unreachable_reason",
    "precontact_centers", "touch_centers", "precontact_region",
    "first_contact_margin",
)


@dataclass(frozen=True)
class AdaptiveContactConfig:
    """候选和圆形推杆可达性检查参数。"""

    base_count: int = 256
    corner_step_degrees: float = 30.0
    sharp_corner_degrees: float = 30.0
    pusher_radius: float = 15.0
    precontact_gap: float = 2.0
    tolerance: float = 1e-7
    approach_samples: int = 65

    def __post_init__(self):
        if isinstance(self.base_count, bool) or not isinstance(self.base_count, int) or self.base_count < 3:
            raise ValueError("base_count 必须是至少为 3 的整数")
        for name in ("corner_step_degrees", "sharp_corner_degrees"):
            value = getattr(self, name)
            if not np.isfinite(value) or not 0.0 < value < 180.0:
                raise ValueError(f"{name} 必须在 0 和 180 度之间")
        for name in ("pusher_radius", "precontact_gap"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} 必须是有限正数")
        if not np.isfinite(self.tolerance) or self.tolerance <= 0.0:
            raise ValueError("tolerance 必须是有限正数")
        if isinstance(self.approach_samples, bool) or not isinstance(self.approach_samples, int) or self.approach_samples < 5:
            raise ValueError("approach_samples 必须至少为 5")


def _canonical_ring(value: Any, *, clockwise: bool, name: str) -> np.ndarray:
    """清理闭合端点并统一环方向，不进行几何近似。"""
    ring = np.asarray(value, dtype=np.float64)
    if ring.ndim != 2 or ring.shape[1] != 2 or len(ring) < 3:
        raise ValueError(f"{name} 必须是至少包含 3 个二维点的数组")
    if not np.isfinite(ring).all():
        raise ValueError(f"{name} 含有非有限坐标")
    keep = np.r_[True, np.any(np.diff(ring, axis=0) != 0.0, axis=1)]
    ring = ring[keep]
    if len(ring) > 1 and np.array_equal(ring[0], ring[-1]):
        ring = ring[:-1]
    if len(ring) < 3:
        raise ValueError(f"{name} 清理重复点后不足 3 个点")
    area = float(np.sum(ring[:, 0] * np.roll(ring[:, 1], -1)
                        - np.roll(ring[:, 0], -1) * ring[:, 1]) / 2.0)
    if not np.isfinite(area) or abs(area) <= np.finfo(float).eps:
        raise ValueError(f"{name} 面积为零")
    if (area < 0.0) != clockwise:
        ring = ring[::-1]
    # 起点规范化，保证同一个几何的输出顺序稳定。
    start = int(np.lexsort((ring[:, 1], ring[:, 0]))[0])
    return np.roll(ring, -start, axis=0).copy()


def _prepare_rings(rings: Sequence[np.ndarray]) -> tuple[np.ndarray, ...]:
    if not isinstance(rings, Sequence) or len(rings) == 0:
        raise ValueError("至少需要一个外环")
    prepared = [_canonical_ring(rings[0], clockwise=False, name="outer")]
    prepared.extend(_canonical_ring(ring, clockwise=True, name=f"hole[{i}]")
                    for i, ring in enumerate(rings[1:]))
    polygon = Polygon(prepared[0], prepared[1:])
    if polygon.is_empty or not polygon.is_valid or polygon.area <= 0:
        raise ValueError("边界环不能构成有效的二维材料区域")
    for i, ring in enumerate(prepared[1:], 1):
        if not Polygon(prepared[0]).contains(Polygon(ring)):
            raise ValueError(f"hole[{i - 1}] 必须严格位于外环内部")
    return tuple(prepared)


def _ring_geometry(ring: np.ndarray):
    vectors = np.roll(ring, -1, axis=0) - ring
    lengths = np.linalg.norm(vectors, axis=1)
    if np.any(lengths <= 0.0):
        raise ValueError("边界不能包含零长度边")
    tangents = vectors / lengths[:, None]
    normals = np.column_stack((tangents[:, 1], -tangents[:, 0]))
    cumulative = np.r_[0.0, np.cumsum(lengths)]
    return vectors, lengths, tangents, normals, cumulative


def _allocate_counts(rings: Sequence[np.ndarray], total: int) -> np.ndarray:
    lengths = np.array([_ring_geometry(ring)[4][-1] for ring in rings], dtype=float)
    if total < 3 * len(rings):
        raise ValueError("base_count 不足以为每个边界环分配 3 个点")
    minimum = np.full(len(rings), 3, dtype=np.int64)
    counts = minimum.copy()
    remaining = total - int(counts.sum())
    if remaining:
        raw = remaining * lengths / lengths.sum()
        extra = np.floor(raw).astype(np.int64)
        counts += extra
        leftover = remaining - int(extra.sum())
        order = np.argsort(-(raw - extra), kind="stable")
        counts[order[:leftover]] += 1
    return counts


def _sample_base(rings: Sequence[np.ndarray], config: AdaptiveContactConfig) -> dict[str, np.ndarray]:
    counts = _allocate_counts(rings, config.base_count)
    result: dict[str, list[Any]] = {
        "points_local": [], "normals_local": [], "ring_id": [], "edge_id": [],
        "arclength": [],
    }
    for ring_id, (ring, count) in enumerate(zip(rings, counts)):
        _, lengths, tangents, normals, cumulative = _ring_geometry(ring)
        total = float(cumulative[-1])
        # 半格相位避免基础点精确落在顶点，角点由扩展候选单独表达。
        s_values = (np.arange(count, dtype=float) + 0.5) * total / count
        edge_ids = np.searchsorted(cumulative[1:], s_values, side="right")
        fraction = (s_values - cumulative[edge_ids]) / lengths[edge_ids]
        points = ring[edge_ids] + fraction[:, None] * (np.roll(ring, -1, axis=0)[edge_ids] - ring[edge_ids])
        result["points_local"].append(points)
        result["normals_local"].append(normals[edge_ids])
        result["ring_id"].extend([ring_id] * count)
        result["edge_id"].extend(edge_ids.tolist())
        result["arclength"].extend(s_values.tolist())
    return {
        "points_local": np.vstack(result["points_local"]),
        "normals_local": np.vstack(result["normals_local"]),
        "ring_id": np.asarray(result["ring_id"], dtype=np.int32),
        "edge_id": np.asarray(result["edge_id"], dtype=np.int32),
        "arclength": np.asarray(result["arclength"], dtype=np.float64),
    }


def _corner_records(rings: Sequence[np.ndarray], config: AdaptiveContactConfig) -> list[dict[str, Any]]:
    records = []
    threshold = math.radians(config.sharp_corner_degrees)
    for ring_id, ring in enumerate(rings):
        _, lengths, tangents, normals, cumulative = _ring_geometry(ring)
        orientation = 1.0 if ring_id == 0 else -1.0
        for vertex_id, point in enumerate(ring):
            previous_tangent = tangents[vertex_id - 1]
            next_tangent = tangents[vertex_id]
            turn = math.atan2(float(np.cross(previous_tangent, next_tangent)),
                              float(np.dot(previous_tangent, next_tangent)))
            angle = abs(turn)
            if angle + 1e-12 < threshold:
                continue
            # outgoing normal of the incoming and outgoing edge.
            previous_normal = normals[vertex_id - 1]
            next_normal = normals[vertex_id]
            normal_delta = math.atan2(float(np.cross(previous_normal, next_normal)),
                                      float(np.dot(previous_normal, next_normal)))
            steps = max(1, int(math.ceil(abs(normal_delta) / math.radians(config.corner_step_degrees) - 1e-12)))
            directions = []
            for direction_id, alpha in enumerate(np.linspace(0.0, normal_delta, steps + 1)):
                c, s = math.cos(float(alpha)), math.sin(float(alpha))
                normal = np.array([c * previous_normal[0] - s * previous_normal[1],
                                   s * previous_normal[0] + c * previous_normal[1]])
                normal /= np.linalg.norm(normal)
                directions.append((direction_id, normal))
            corner_type = "convex" if orientation * turn > 0.0 else "concave"
            records.append({
                "ring_id": ring_id, "vertex_id": vertex_id,
                "point": point.copy(), "arclength": float(cumulative[vertex_id]),
                "directions": directions, "corner_type": corner_type,
                "turn_angle_degrees": math.degrees(turn),
                "normal_angle_degrees": math.degrees(normal_delta),
                "edge_ids": ((vertex_id - 1) % len(ring), vertex_id),
            })
    return records


def sample_candidates(rings: Sequence[np.ndarray], config: AdaptiveContactConfig | None = None) -> dict[str, np.ndarray]:
    """生成 256 个基础候选和角点方向扩展候选。

    返回数组长度为 ``N_valid``。如果后续批处理需要固定长度，可在外部
    padding 并把追加的有效行写入 ``candidate_mask``。
    """
    config = config or AdaptiveContactConfig()
    rings = _prepare_rings(rings)
    base = _sample_base(rings, config)
    corners = _corner_records(rings, config)

    points = [base["points_local"]]
    normals = [base["normals_local"]]
    ring_ids = [base["ring_id"]]
    edge_ids = [base["edge_id"]]
    arclength = [base["arclength"]]
    parent_index = np.full(config.base_count, -1, dtype=np.int32)
    corner_ids = np.full(config.base_count, -1, dtype=np.int32)
    direction_ids = np.full(config.base_count, -1, dtype=np.int32)
    corner_types = np.full(config.base_count, "base", dtype="U16")
    extra_parent, extra_corner, extra_direction, extra_types = [], [], [], []
    extra_ring, extra_edge, extra_arc = [], [], []

    corner_metadata = []
    for corner_id, record in enumerate(corners):
        distances = np.linalg.norm(base["points_local"] - record["point"], axis=1)
        parent = int(np.argmin(distances))
        for direction_id, normal in record["directions"]:
            points.append(record["point"][None, :])
            normals.append(normal[None, :])
            ring_ids.append(np.array([record["ring_id"]], dtype=np.int32))
            # 对角点候选保留两个相邻边 ID 的负号约定之外，edge_id 使用 -1，
            # 真实父边通过 corner metadata 和 parent_index 表达。
            edge_ids.append(np.array([-1], dtype=np.int32))
            arclength.append(np.array([record["arclength"]], dtype=np.float64))
            extra_parent.append(parent)
            extra_corner.append(corner_id)
            extra_direction.append(direction_id)
            extra_types.append(record["corner_type"])
        corner_metadata.append({
            "corner_id": corner_id, "ring_id": record["ring_id"],
            "vertex_id": record["vertex_id"], "parent_index": parent,
            "corner_type": record["corner_type"],
            "turn_angle_degrees": record["turn_angle_degrees"],
            "normal_angle_degrees": record["normal_angle_degrees"],
            "direction_count": len(record["directions"]),
            "edge_ids": list(record["edge_ids"]),
        })

    result = {
        "points_local": np.vstack(points).astype(np.float64),
        "normals_local": np.vstack(normals).astype(np.float64),
        "ring_id": np.concatenate(ring_ids).astype(np.int32),
        "edge_id": np.concatenate(edge_ids).astype(np.int32),
        "arclength": np.concatenate(arclength).astype(np.float64),
        "candidate_mask": np.ones(config.base_count + len(extra_parent), dtype=bool),
        "parent_index": np.r_[parent_index, np.asarray(extra_parent, dtype=np.int32)],
        "corner_id": np.r_[corner_ids, np.asarray(extra_corner, dtype=np.int32)],
        "direction_id": np.r_[direction_ids, np.asarray(extra_direction, dtype=np.int32)],
        "corner_type": np.r_[corner_types, np.asarray(extra_types, dtype="U16")],
    }
    result["corner_metadata"] = corner_metadata
    return result


def _point_on_ring_segment(point: np.ndarray, segment: LineString, tolerance: float) -> bool:
    return float(segment.distance(Point(point))) <= tolerance


def _external_region(expanded: Polygon, center: np.ndarray, tolerance: float) -> str:
    """返回圆心所在自由空间类别。

    ``external`` 是从无界外部可达的区域。expanded 的 interior rings 是被
    有限半径工具封闭的自由空间，属于 ``enclosed_free_space``。
    """
    point = Point(center)
    if expanded.buffer(tolerance).covers(point):
        return "obstacle"
    for interior in expanded.interiors:
        cavity = Polygon(interior)
        if cavity.buffer(-tolerance).contains(point):
            return "enclosed_free_space"
    return "external"


def compute_reachability(
    rings: Sequence[np.ndarray],
    candidates: dict[str, np.ndarray],
    config: AdaptiveContactConfig | None = None,
) -> dict[str, np.ndarray]:
    """判断圆形推杆从无界外部首次接触每个候选的几何可达性。"""
    config = config or AdaptiveContactConfig()
    rings = _prepare_rings(rings)
    polygon = Polygon(rings[0], rings[1:])
    segments: list[LineString] = []
    segment_meta: list[tuple[int, int]] = []
    for ring_id, ring in enumerate(rings):
        for edge_id, (start, end) in enumerate(zip(ring, np.roll(ring, -1, axis=0))):
            segments.append(LineString([start, end]))
            segment_meta.append((ring_id, edge_id))

    radius = config.pusher_radius
    gap = config.precontact_gap
    tolerance = config.tolerance
    points = np.asarray(candidates["points_local"], dtype=np.float64)
    normals = np.asarray(candidates["normals_local"], dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or normals.shape != points.shape:
        raise ValueError("候选 points_local 和 normals_local 的形状必须为 [N, 2]")
    if not np.isfinite(points).all() or not np.isfinite(normals).all():
        raise ValueError("候选位置和法向必须有限")

    pre_centers = points + (radius + gap) * normals
    touch_centers = points + radius * normals
    # round_join 对圆形推杆的配置空间近似足够精确，quad_segs 提高切点稳定性。
    expanded = polygon.buffer(radius, quad_segs=32)
    expanded_tol = expanded.buffer(tolerance, quad_segs=8)
    # 对终点使用内缩后的配置空间。touch center 位于理想偏置边界上，
    # 直接用 ``expanded_tol.contains`` 会把数值上位于边界的合法切点误判为
    # overlap。内缩后的区域只保留真正穿入障碍物的终点。
    expanded_interior = expanded.buffer(-tolerance, quad_segs=8)
    reachable = np.zeros(len(points), dtype=bool)
    reasons = np.full(len(points), "numeric_error", dtype="U32")
    regions = np.full(len(points), "unknown", dtype="U24")
    first_contact_margin = np.full(len(points), np.nan, dtype=np.float64)

    for i, (point, normal, pre, touch) in enumerate(zip(points, normals, pre_centers, touch_centers)):
        try:
            region = _external_region(expanded, pre, tolerance)
            regions[i] = region
            if region == "obstacle":
                reasons[i] = "precontact_overlap"
                continue
            if region == "enclosed_free_space":
                reasons[i] = "enclosed_free_space"
                continue
            if region != "external":
                reasons[i] = "outside_free_space"
                continue

            # 接近线段在终点之前不得进入配置空间障碍物。
            approach = LineString([pre, touch])
            blocked = False
            for fraction in np.linspace(0.0, 1.0, config.approach_samples, endpoint=False)[1:]:
                center = np.asarray(approach.interpolate(float(fraction), normalized=True).coords[0])
                if expanded_tol.contains(Point(center)):
                    blocked = True
                    break
            if blocked:
                reasons[i] = "approach_blocked"
                continue

            # 检查终点是否已经在配置空间内，并逐边检查首次接触是否落在目标点。
            touch_point = Point(touch)
            if expanded_interior.contains(touch_point):
                reasons[i] = "contact_overlap"
                continue
            distances = np.array([segment.distance(touch_point) for segment in segments])
            target_distance = float(np.linalg.norm(touch - point))
            own = np.array([_point_on_ring_segment(point, segment, 10.0 * tolerance)
                            for segment in segments], dtype=bool)
            other_overlap = distances < radius - tolerance
            if np.any(other_overlap):
                reasons[i] = "contact_overlap"
                first_contact_margin[i] = float(radius - distances.min())
                continue
            near = distances <= radius + tolerance
            other_near = near & ~own
            # 另一边只有在同一个角点处相切才允许。它仍然对应同一目标点。
            if np.any(other_near):
                same_target = np.array([_point_on_ring_segment(point, segment, 10.0 * tolerance)
                                        for segment in segments], dtype=bool)
                if np.any(other_near & ~same_target):
                    reasons[i] = "multiple_contact"
                    first_contact_margin[i] = float(radius - distances.min())
                    continue
            target_error = abs(target_distance - radius)
            if target_error > 10.0 * tolerance:
                reasons[i] = "target_not_tangent"
                first_contact_margin[i] = -target_error
                continue
            first_contact_margin[i] = float(np.min(distances) - radius)
            reachable[i] = True
            reasons[i] = "reachable"
        except (ValueError, RuntimeError, FloatingPointError):
            reasons[i] = "numeric_error"
    return {
        "precontact_centers": pre_centers,
        "touch_centers": touch_centers,
        "precontact_region": regions,
        "reachability_mask": reachable,
        "unreachable_reason": reasons,
        "first_contact_margin": first_contact_margin,
    }


def build_adaptive_candidates(
    rings: Sequence[np.ndarray], config: AdaptiveContactConfig | None = None,
) -> dict[str, Any]:
    """一次生成候选、角点元数据和推杆可达性结果。"""
    config = config or AdaptiveContactConfig()
    prepared = _prepare_rings(rings)
    candidates = sample_candidates(prepared, config)
    reachability = compute_reachability(prepared, candidates, config)
    result = {**candidates, **reachability}
    result["metadata"] = {
        "protocol": "adaptive_flow_contact_candidates_v1",
        "config": asdict(config),
        "base_count": config.base_count,
        "valid_candidate_count": int(len(result["points_local"])),
        "corner_count": int(len(candidates["corner_metadata"])),
        "corner_extra_count": int(len(result["points_local"]) - config.base_count),
        "reachable_count": int(result["reachability_mask"].sum()),
        "unreachable_reason_counts": {
            str(reason): int(count)
            for reason, count in zip(*np.unique(result["unreachable_reason"], return_counts=True))
        },
        "corner_metadata": candidates["corner_metadata"],
    }
    return result


def build_adaptive_candidates_from_asset(asset: Any, config: AdaptiveContactConfig | None = None) -> dict[str, Any]:
    """从现有 ``ShapeAsset`` 读取局部边界并生成新协议候选。

    这里故意不复用 legacy asset 的 `points_local`。旧资产中的 256 点是
    “已通过旧推杆检查的点”，而本协议需要保留基础采样和角点扩展后的全部候选。
    """
    if not hasattr(asset, "rings"):
        raise TypeError("asset 必须包含局部边界 rings")
    return build_adaptive_candidates(tuple(asset.rings), config)


def save_candidate_set(result: dict[str, Any], path: str | Path) -> Path:
    """保存一个几何的候选和可达性结果到压缩 NPZ。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = result.get("metadata", {})
    arrays = {name: result[name] for name in ARRAY_NAMES if name in result}
    arrays["metadata_json"] = np.asarray(json.dumps(metadata, ensure_ascii=False, sort_keys=True), dtype="U")
    np.savez_compressed(path, **arrays)
    return path


def load_candidate_set(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        result = {key: archive[key] for key in archive.files if key != "metadata_json"}
        if "metadata_json" in archive:
            result["metadata"] = json.loads(str(archive["metadata_json"].item()))
    missing = [name for name in ("points_local", "normals_local", "candidate_mask",
                                 "reachability_mask", "unreachable_reason") if name not in result]
    if missing:
        raise ValueError(f"候选文件缺少字段：{', '.join(missing)}")
    return result


def _read_rings(path: Path) -> tuple[np.ndarray, ...]:
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or "outer" not in data:
        raise ValueError("输入 JSON 必须包含 outer")
    if set(data) - {"outer", "holes", "name"}:
        raise ValueError("输入 JSON 只支持 outer、holes、name")
    return tuple([np.asarray(data["outer"], dtype=float),
                  *[np.asarray(hole, dtype=float) for hole in data.get("holes", [])]])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="生成 Adaptive Flow 候选和圆形推杆可达性掩码")
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--input", type=Path, help="包含 outer 和可选 holes 的 JSON")
    input_group.add_argument("--asset-dir", type=Path, help="现有 ShapeAsset 目录")
    parser.add_argument("--output", required=True, type=Path, help="输出 candidates.npz")
    parser.add_argument("--pusher-radius", type=float, default=15.0)
    parser.add_argument("--precontact-gap", type=float, default=2.0)
    parser.add_argument("--corner-step-degrees", type=float, default=30.0)
    parser.add_argument("--sharp-corner-degrees", type=float, default=30.0)
    args = parser.parse_args(argv)
    config = AdaptiveContactConfig(
        pusher_radius=args.pusher_radius,
        precontact_gap=args.precontact_gap,
        corner_step_degrees=args.corner_step_degrees,
        sharp_corner_degrees=args.sharp_corner_degrees,
    )
    if args.asset_dir is not None:
        # 延迟导入，保证仅使用 JSON 几何时不需要资产依赖。
        from pushany_generator.pushany_generator.vendor.flow_contact_pushany_geometry import (
            load_shape_asset,
        )
        result = build_adaptive_candidates_from_asset(load_shape_asset(args.asset_dir), config)
    else:
        result = build_adaptive_candidates(_read_rings(args.input), config)
    save_candidate_set(result, args.output)
    print(json.dumps(result["metadata"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
