"""PushAny 几何资产：单连通材料区域、孔洞、质量属性与法向候选。

本模块不创建仿真环境，不执行推动，不依赖 pygame。JSON 顶点入口用于
精确几何和批量生成；图片、SVG 与字体解析后可复用 build_shape_asset。
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile
from typing import Any

import numpy as np
import shapely
from shapely.geometry import LineString, MultiLineString, Point, Polygon, box
from shapely.ops import unary_union
from shapely.strtree import STRtree
from shapely.validation import explain_validity


SCHEMA_VERSION = 3
SAMPLING_VERSION = "legal_region_candidates_v3"


@dataclass(frozen=True)
class GeometryConfig:
    length_scale: float = 120.0 * math.sqrt(2.0)
    mass: float = 1.0
    candidate_count: int = 256
    boundary_point_count: int = 512
    outer_min_points: int = 256
    hole_min_points: int = 8
    pusher_radius: float = 15.0
    precontact_gap: float = 2.0
    corner_margin: float = 2.0
    sharp_corner_degrees: float = 30.0
    clearance_tolerance: float = 1e-7
    decomposition_tolerance: float = 1e-8
    sample_boundary_tolerance: float = 0.01  # 相对 L
    sample_area_tolerance: float = 0.01
    max_vertices: int = 8192

    def __post_init__(self):
        for name in ("length_scale", "mass", "pusher_radius", "precontact_gap",
                     "clearance_tolerance", "decomposition_tolerance",
                     "sample_boundary_tolerance", "sample_area_tolerance"):
            value = getattr(self, name)
            if isinstance(value, bool) or not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} 必须是有限正数")
        for name in ("candidate_count", "boundary_point_count", "outer_min_points",
                     "hole_min_points", "max_vertices"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 3:
                raise ValueError(f"{name} 必须是至少为 3 的整数")
        if self.outer_min_points > self.boundary_point_count:
            raise ValueError("outer_min_points 不能大于 boundary_point_count")
        if not np.isfinite(self.corner_margin) or self.corner_margin < 0:
            raise ValueError("corner_margin 必须是有限非负数")
        if not np.isfinite(self.sharp_corner_degrees) or not 0 < self.sharp_corner_degrees < 180:
            raise ValueError("sharp_corner_degrees 必须在 0 和 180 之间")
        if self.clearance_tolerance >= min(self.pusher_radius, self.precontact_gap):
            raise ValueError("clearance_tolerance 必须小于工具半径和预接触间隙")


def _readonly(value, dtype=None) -> np.ndarray:
    result = np.array(value, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(",", ":"))


def _hash_arrays(arrays, extra=None) -> str:
    digest = hashlib.sha256(_json(extra).encode())
    for array in arrays:
        array = np.asarray(array)
        # 哈希采用固定字节序；不舍入几何，细微改变也不会误用同一个响应库。
        array = np.ascontiguousarray(array.astype(array.dtype.newbyteorder("<")))
        digest.update(str(array.dtype).encode())
        digest.update(_json(list(array.shape)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _signed_area(vertices: np.ndarray) -> float:
    shifted = vertices - vertices[0]
    following = np.roll(shifted, -1, axis=0)
    return float(np.sum(shifted[:, 0] * following[:, 1] - following[:, 0] * shifted[:, 1]) / 2)


def _canonical_ring(value, *, clockwise: bool, name: str) -> np.ndarray:
    try:
        vertices = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} 必须是二维顶点数组") from error
    if vertices.ndim != 2 or vertices.shape[1] != 2 or len(vertices) < 3:
        raise ValueError(f"{name} 必须有至少 3 个二维顶点")
    if not np.isfinite(vertices).all():
        raise ValueError(f"{name} 存在非有限坐标")
    vertices = vertices[np.r_[True, np.any(np.diff(vertices, axis=0) != 0, axis=1)]]
    if len(vertices) > 1 and np.array_equal(vertices[0], vertices[-1]):
        vertices = vertices[:-1]
    if len(vertices) < 3:
        raise ValueError(f"{name} 去除重复端点后不足 3 个顶点")
    # 仅删除严格共线且位于邻点之间的冗余点，不简化曲线或改变拓扑。
    while len(vertices) > 3:
        previous = vertices - np.roll(vertices, 1, axis=0)
        following = np.roll(vertices, -1, axis=0) - vertices
        cross = previous[:, 0] * following[:, 1] - previous[:, 1] * following[:, 0]
        redundant = (cross == 0) & (np.sum(previous * following, axis=1) > 0)
        if not redundant.any():
            break
        vertices = np.delete(vertices, int(np.flatnonzero(redundant)[0]), axis=0)
    area = _signed_area(vertices)
    if not np.isfinite(area) or area == 0:
        raise ValueError(f"{name} 面积为零或数值无效")
    if (area < 0) != clockwise:
        vertices = vertices[::-1]
    start = int(np.lexsort((vertices[:, 1], vertices[:, 0]))[0])
    return np.roll(vertices, -start, axis=0).copy()


def _sort_holes(holes):
    return sorted(holes, key=lambda ring: tuple(ring.ravel()))


def _polygon(rings) -> Polygon:
    polygon = Polygon(rings[0], rings[1:])
    if not polygon.is_valid:
        raise ValueError("无效材料区域：" + explain_validity(polygon))
    if polygon.is_empty or not np.isfinite(polygon.area) or polygon.area <= 0:
        raise ValueError("材料区域必须有有限的正面积")
    shell = Polygon(rings[0])
    interiors = [Polygon(ring) for ring in rings[1:]]
    for i, hole in enumerate(interiors):
        if not shell.contains(hole) or shell.boundary.intersects(hole.boundary):
            raise ValueError("孔洞必须严格位于外环内，不能接触外边界")
        if any(hole.intersects(previous) for previous in interiors[:i]):
            raise ValueError("孔洞不能相交、嵌套或相互接触")
    return polygon


def _mass_properties(rings, mass):
    twice_area = 0.0
    first_moment = np.zeros(2)
    second_moment = 0.0
    for ring in rings:
        nxt = np.roll(ring, -1, axis=0)
        cross = ring[:, 0] * nxt[:, 1] - nxt[:, 0] * ring[:, 1]
        twice_area += float(cross.sum())
        first_moment += ((ring + nxt) * cross[:, None]).sum(axis=0)
        second_moment += float(np.sum(cross * (
            np.sum(ring * ring, axis=1) + np.sum(ring * nxt, axis=1)
            + np.sum(nxt * nxt, axis=1)))) / 12.0
    area = twice_area / 2.0
    center = first_moment / (6.0 * area)
    moment = mass * (second_moment / area - float(center @ center))
    if not np.isfinite(moment) or moment <= 0:
        raise ValueError("材料区域惯量非正或数值无效")
    return area, center, moment


def _decompose(polygon: Polygon, tolerance: float):
    if not hasattr(shapely, "constrained_delaunay_triangles") or shapely.geos_version < (3, 10, 0):
        raise RuntimeError("保孔凸分解需要 Shapely >=2.1 和 GEOS >=3.10")
    parts = [_canonical_ring(np.asarray(tri.exterior.coords)[:-1], clockwise=False,
                             name="凸分解块")
             for tri in shapely.constrained_delaunay_triangles(polygon).geoms]
    if not parts:
        raise ValueError("凸分解未产生任何材料块")
    parts.sort(key=lambda ring: tuple(ring.ravel()))
    polygons = [Polygon(part) for part in parts]
    combined = unary_union(polygons)
    difference = combined.symmetric_difference(polygon).area / polygon.area
    overlap = max(0.0, sum(part.area for part in polygons) - combined.area) / polygon.area
    if difference > tolerance or overlap > tolerance:
        raise ValueError(f"凸分解未保持材料区域：区域差={difference:g}，重叠={overlap:g}")
    return parts, {"decomposition_relative_difference": difference,
                   "decomposition_relative_overlap": overlap,
                   "convex_part_count": len(parts)}


def _allocate_boundary_samples(rings, config):
    lengths = np.array([np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1).sum()
                        for ring in rings])
    minimum = np.full(len(rings), config.hole_min_points, dtype=np.int32)
    minimum[0] = config.outer_min_points
    remaining = config.boundary_point_count - int(minimum.sum())
    if remaining < 0:
        raise ValueError("孔洞最低采样配额超过 boundary_point_count，请提高几何点数或减少输入复杂度")
    # 比例配额受最低点数约束；不在最低配额上再次偏置分配全部余量。
    active = np.ones(len(rings), dtype=bool)
    allocation = np.zeros(len(rings), dtype=float)
    remaining = config.boundary_point_count
    while active.any():
        proportional = remaining * lengths[active] / lengths[active].sum()
        indices = np.flatnonzero(active)
        constrained = indices[proportional < minimum[active]]
        if not len(constrained):
            allocation[active] = proportional
            break
        allocation[constrained] = minimum[constrained]
        remaining -= int(minimum[constrained].sum())
        active[constrained] = False
    counts = np.floor(allocation).astype(np.int32)
    remainder = config.boundary_point_count - int(counts.sum())
    counts[np.argsort(-(allocation - counts), kind="stable")[:remainder]] += 1
    return counts


def _sample_rings(rings, config, counts=None):
    counts = _allocate_boundary_samples(rings, config) if counts is None else np.asarray(counts, dtype=np.int32)
    if counts.shape != (len(rings),) or np.any(counts < 3):
        raise ValueError("每个环的采样数必须是至少为 3 的整数")
    points, normals, ring_ids, edge_ids, arc_lengths, corner_distances = [], [], [], [], [], []
    for ring_id, (ring, count) in enumerate(zip(rings, counts)):
        vectors = np.roll(ring, -1, axis=0) - ring
        lengths = np.linalg.norm(vectors, axis=1)
        tangents = vectors / lengths[:, None]
        cumulative = np.r_[0.0, lengths.cumsum()]
        total = cumulative[-1]
        # 半格通常不会命中顶点；若命中则确定性换相位，保留均匀弧长间隔。
        phase = 0.5
        for attempt in range(64):
            sampled_s = (np.arange(count) + phase) * total / count
            distance = np.abs(sampled_s[:, None] - cumulative[:-1])
            if np.min(np.minimum(distance, total - distance)) > total * 1e-12:
                break
            phase = ((attempt + 1) * 0.6180339887498949) % 1.0
        else:
            raise ValueError("无法生成避开尖角的稳定采样网格")
        ids = np.searchsorted(cumulative[1:], sampled_s, side="right")
        fraction = (sampled_s - cumulative[ids]) / lengths[ids]
        points.append(ring[ids] + fraction[:, None] * vectors[ids])
        normals.append(np.column_stack((tangents[ids, 1], -tangents[ids, 0])))
        ring_ids.extend([ring_id] * count)
        edge_ids.extend(ids)
        arc_lengths.extend(sampled_s)
        turn = np.degrees(np.arccos(np.clip(np.sum(tangents * np.roll(tangents, 1, axis=0), axis=1), -1, 1)))
        sharp_s = cumulative[:-1][turn >= config.sharp_corner_degrees - 1e-10]
        if len(sharp_s):
            delta = np.abs(sampled_s[:, None] - sharp_s)
            corner_distances.extend(np.min(np.minimum(delta, total - delta), axis=1))
        else:
            corner_distances.extend(np.full(count, total))
    return dict(
        points_local=np.vstack(points), normals_local=np.vstack(normals),
        ring_ids=np.array(ring_ids, dtype=np.int32),
        edge_ids=np.array(edge_ids, dtype=np.int32), arclength=np.array(arc_lengths),
        corner_distance=np.array(corner_distances), ring_sample_counts=counts,
    )


def _free_space_regions(polygon, rings, radius, tolerance):
    """按有限半径工具的圆心自由空间分区，0 为无界外部，其余为有界空腔。"""
    arc_segments = 128
    expanded_radius = radius / math.cos(math.pi / (4 * arc_segments)) + tolerance
    expanded = polygon.buffer(expanded_radius, quad_segs=arc_segments)
    if not isinstance(expanded, Polygon):
        raise ValueError("工具配置空间出现非单一材料分量")
    exterior = _canonical_ring(expanded.exterior.coords, clockwise=False, name="外部自由空间边界")
    cavities = [_canonical_ring(interior.coords, clockwise=False, name="有界自由空间")
                for interior in expanded.interiors]
    cavities.sort(key=lambda ring: tuple(ring.ravel()))
    boundaries = [exterior, *cavities]
    kinds, source_rings = ["exterior"], [-1]
    holes = [Polygon(ring) for ring in rings[1:]]
    for cavity in cavities:
        point = Polygon(cavity).representative_point()
        source = next((i + 1 for i, hole in enumerate(holes) if hole.covers(point)), -1)
        kinds.append("hole" if source > 0 else "enclosed_pocket")
        source_rings.append(source)
    return boundaries, np.array(kinds, dtype="U24"), np.array(source_rings, dtype=np.int32), {
        "clearance_scope": "整段局部接近路径及外部自由空间连通性；不包含真实工具转移规划",
        "configuration_buffer_excess_bound": 2 * radius * (1 / math.cos(math.pi / (4 * arc_segments)) - 1) + tolerance,
    }


def _region_for_center(center, region_polygons):
    point = Point(center)
    for region_id, polygon in enumerate(region_polygons[1:], start=1):
        if polygon.contains(point):
            return region_id
    return -1 if region_polygons[0].covers(point) else 0


def _contact_validity(polygon, rings, sampled, config):
    points, normals = sampled["points_local"], sampled["normals_local"]
    radius, gap, tol = config.pusher_radius, config.precontact_gap, config.clearance_tolerance
    touch_centers = points + radius * normals
    pre_centers = points + (radius + gap) * normals
    local_reasons = np.full(len(sampled["points_local"]), "ok", dtype="U32")
    segments, segment_ids = [], []
    for ring_id, ring in enumerate(rings):
        for edge_id, (start, end) in enumerate(zip(ring, np.roll(ring, -1, axis=0))):
            segments.append(LineString([start, end]))
            segment_ids.append((ring_id, edge_id))
    tree = STRtree(segments)
    boundaries, region_kinds, source_rings, report = _free_space_regions(polygon, rings, radius, tol)
    region_polygons = [Polygon(boundary) for boundary in boundaries]
    region_ids = np.array([_region_for_center(pre, region_polygons) for pre in pre_centers], dtype=np.int32)
    for i, (point, touch, pre) in enumerate(zip(points, touch_centers, pre_centers)):
        if sampled["corner_distance"][i] < config.corner_margin:
            local_reasons[i] = "sharp_corner_margin"
        elif polygon.distance(Point(pre)) < radius - tol:
            local_reasons[i] = "precontact_overlap"
        elif polygon.distance(Point(touch)) < radius - tol:
            local_reasons[i] = "contact_overlap"
        elif polygon.distance(LineString([touch, pre])) < radius - tol:
            local_reasons[i] = "approach_blocked"
        else:
            near = tree.query(box(*(touch - radius - tol), *(touch + radius + tol)))
            own_edge = (int(sampled["ring_ids"][i]), int(sampled["edge_ids"][i]))
            for index in near:
                segment = segments[index]
                if segment_ids[index] != own_edge and segment.distance(Point(touch)) <= radius + tol:
                    if segment.distance(Point(point)) > tol:
                        local_reasons[i] = "multiple_contact"
                        break
    local_valid = local_reasons == "ok"
    region_masks = local_valid[None, :] & (region_ids[None, :] == np.arange(len(boundaries))[:, None])
    # 维持当前外部执行约定；内孔的几何检查结果单独保存，不混成效果负例。
    reasons = local_reasons.copy()
    reasons[(region_ids != 0) & local_valid] = "enclosed_free_space"
    reasons[sampled["ring_ids"] != 0] = "inner_hole"
    return dict(geom_valid_mask=region_masks[0], invalid_reason=reasons,
                precontact_centers=pre_centers, touch_centers=touch_centers,
                precontact_region_ids=region_ids, local_contact_valid_mask=local_valid,
                local_invalid_reason=local_reasons, region_contact_masks=region_masks,
                free_region_kinds=region_kinds, free_region_source_ring_ids=source_rings), boundaries, report


def _region_candidate_data(polygon, rings, config, region_count):
    """对每个工具自由空间分量生成恰好 candidate_count 个合法接触点。

    密集扫描真实边界，对合法探针按弧长次序分位采样；每个返回点均经过
    完整工具检查，不插值标签。candidate 与 boundary 的点数相互独立。
    """
    total_length = sum(np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1).sum()
                       for ring in rings)
    probe_total = max(config.candidate_count * 32, 8192)
    probe_counts = np.maximum(64, np.ceil(
        probe_total * np.array([np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1).sum()
                                for ring in rings]) / total_length).astype(np.int32))
    probe = _sample_rings(rings, config, probe_counts)
    probe_validity, _, _ = _contact_validity(polygon, rings, probe, config)
    # probe_validity 的局部字段包含区域 ID；局部可行性不受当前外部策略限制。
    region_ids = probe_validity["precontact_region_ids"]
    local_valid = probe_validity["local_contact_valid_mask"]
    arrays = {}
    shape = (region_count, config.candidate_count, 2)
    arrays["region_candidate_points_local"] = np.full(shape, np.nan, dtype=np.float64)
    arrays["region_candidate_normals_local"] = np.full(shape, np.nan, dtype=np.float64)
    arrays["region_candidate_ring_ids"] = np.full((region_count, config.candidate_count), -1, dtype=np.int32)
    arrays["region_candidate_edge_ids"] = np.full((region_count, config.candidate_count), -1, dtype=np.int32)
    arrays["region_candidate_arclength"] = np.full((region_count, config.candidate_count), np.nan, dtype=np.float64)
    arrays["region_candidate_corner_distance"] = np.full((region_count, config.candidate_count), np.nan, dtype=np.float64)
    arrays["region_candidate_valid_mask"] = np.zeros((region_count, config.candidate_count), dtype=bool)
    arrays["region_candidate_reasons"] = np.full((region_count, config.candidate_count), "unavailable", dtype="U32")
    available = np.zeros(region_count, dtype=bool)
    probe_counts_by_region = np.zeros(region_count, dtype=np.int32)
    unavailable_reasons = np.full(region_count, "no_legal_probe", dtype="U40")

    for region_id in range(region_count):
        eligible = local_valid & (region_ids == region_id)
        indices = np.flatnonzero(eligible)
        probe_counts_by_region[region_id] = len(indices)
        if len(indices) < config.candidate_count:
            unavailable_reasons[region_id] = "insufficient_legal_probes"
            continue
        # Probe 是按环弧长排序后拼接的；按扫描顺序取分位点，覆盖所有合法区间。
        chosen = indices[np.rint(np.linspace(0, len(indices) - 1,
                                               config.candidate_count)).astype(np.int64)]
        arrays["region_candidate_points_local"][region_id] = probe["points_local"][chosen]
        arrays["region_candidate_normals_local"][region_id] = probe["normals_local"][chosen]
        arrays["region_candidate_ring_ids"][region_id] = probe["ring_ids"][chosen]
        arrays["region_candidate_edge_ids"][region_id] = probe["edge_ids"][chosen]
        arrays["region_candidate_arclength"][region_id] = probe["arclength"][chosen]
        arrays["region_candidate_corner_distance"][region_id] = probe["corner_distance"][chosen]
        arrays["region_candidate_valid_mask"][region_id] = True
        arrays["region_candidate_reasons"][region_id] = "ok"
        available[region_id] = True
        unavailable_reasons[region_id] = "ok"
    arrays["region_candidate_available_mask"] = available
    arrays["region_candidate_probe_counts"] = probe_counts_by_region
    return arrays, {
        "candidate_count": config.candidate_count,
        "candidate_probe_total": int(probe["points_local"].shape[0]),
        "region_candidate_probe_counts": probe_counts_by_region.tolist(),
        "region_candidate_available_mask": available.tolist(),
        "region_candidate_unavailable_reasons": unavailable_reasons.tolist(),
    }


@dataclass(frozen=True)
class ShapeAsset:
    config: GeometryConfig
    source_rings: tuple[np.ndarray, ...]
    rings: tuple[np.ndarray, ...]
    convex_parts: tuple[np.ndarray, ...]
    free_region_boundaries: tuple[np.ndarray, ...]
    source_centroid: np.ndarray
    source_to_local_scale: float
    source_area: float
    area: float
    centroid_local: np.ndarray
    moment: float
    boundary_points_local: np.ndarray
    boundary_normals_local: np.ndarray
    boundary_ring_ids: np.ndarray
    boundary_edge_ids: np.ndarray
    boundary_arclength: np.ndarray
    boundary_corner_distance: np.ndarray
    boundary_ring_sample_counts: np.ndarray
    boundary_geom_valid_mask: np.ndarray
    boundary_invalid_reason: np.ndarray
    boundary_precontact_centers: np.ndarray
    boundary_touch_centers: np.ndarray
    boundary_precontact_region_ids: np.ndarray
    boundary_local_contact_valid_mask: np.ndarray
    boundary_local_invalid_reason: np.ndarray
    boundary_region_contact_masks: np.ndarray
    region_candidate_points_local: np.ndarray
    region_candidate_normals_local: np.ndarray
    region_candidate_ring_ids: np.ndarray
    region_candidate_edge_ids: np.ndarray
    region_candidate_arclength: np.ndarray
    region_candidate_corner_distance: np.ndarray
    region_candidate_valid_mask: np.ndarray
    region_candidate_reasons: np.ndarray
    region_candidate_available_mask: np.ndarray
    region_candidate_probe_counts: np.ndarray
    free_region_kinds: np.ndarray
    free_region_source_ring_ids: np.ndarray
    geometry_hash: str
    sampling_hash: str
    report: dict[str, Any]

    @property
    def polygon(self) -> Polygon:
        return Polygon(self.rings[0], self.rings[1:])

    @property
    def mass(self) -> float:
        return self.config.mass

    def candidates_for_region(self, region_id=0) -> dict[str, np.ndarray]:
        """每个可用区域恰好 K 个合法点；不可用时明确报错，不返回填充点。"""
        if (isinstance(region_id, bool) or not isinstance(region_id, (int, np.integer))
                or not 0 <= region_id < len(self.free_region_boundaries)):
            raise ValueError("无效的推动器区域编号")
        if not self.region_candidate_available_mask[region_id]:
            raise ValueError(f"区域 {region_id} 的合法探针不足，无法生成 {self.config.candidate_count} 个候选")
        return {name: getattr(self, "region_candidate_" + name)[region_id]
                for name in ("points_local", "normals_local", "ring_ids", "edge_ids",
                             "arclength", "corner_distance", "valid_mask")}

    @property
    def points_local(self):
        return self.candidates_for_region()["points_local"]

    @property
    def normals_local(self):
        return self.candidates_for_region()["normals_local"]

    @property
    def ring_ids(self):
        return self.candidates_for_region()["ring_ids"]

    @property
    def edge_ids(self):
        return self.candidates_for_region()["edge_ids"]

    @property
    def arclength(self):
        return self.candidates_for_region()["arclength"]

    @property
    def corner_distance(self):
        return self.candidates_for_region()["corner_distance"]

    @property
    def geom_valid_mask(self):
        return self.region_candidate_valid_mask[0]

    @property
    def invalid_reason(self):
        return self.region_candidate_reasons[0]

    @property
    def precontact_centers(self):
        return _readonly(self.points_local + (self.config.pusher_radius + self.config.precontact_gap) * self.normals_local)

    @property
    def touch_centers(self):
        return _readonly(self.points_local + self.config.pusher_radius * self.normals_local)

    def to_local(self, source_points):
        return (np.asarray(source_points, dtype=float) - self.source_centroid) * self.source_to_local_scale

    def to_source(self, local_points):
        return np.asarray(local_points, dtype=float) / self.source_to_local_scale + self.source_centroid

    def classify_pusher_region(self, center_local) -> int:
        """仅判断静态几何区域；-1 表示障碍／边界带，0 外部，正数为有界空腔。"""
        center = np.asarray(center_local, dtype=float)
        if center.shape != (2,) or not np.isfinite(center).all():
            raise ValueError("工具圆心必须是有限二维局部坐标")
        return _region_for_center(center, [Polygon(boundary) for boundary in self.free_region_boundaries])

    def summary(self) -> dict:
        return dict(schema_version=SCHEMA_VERSION, geometry_hash=self.geometry_hash,
                    sampling_hash=self.sampling_hash, config=asdict(self.config),
                    source_centroid=self.source_centroid.tolist(),
                    source_to_local_scale=self.source_to_local_scale, source_area=self.source_area,
                    area=self.area, centroid_local=self.centroid_local.tolist(), mass=self.mass,
                    moment=self.moment, report=self.report)


def build_shape_asset(outer, holes=(), *, config: GeometryConfig | None = None) -> ShapeAsset:
    """将一个材料连通分量构造成可复用的资产；不修复、填孔或合并分离物体。"""
    config = config or GeometryConfig()
    source = [_canonical_ring(outer, clockwise=False, name="outer")]
    source.extend(_sort_holes([_canonical_ring(hole, clockwise=True, name=f"hole[{i}]")
                               for i, hole in enumerate(holes)]))
    if sum(len(ring) for ring in source) > config.max_vertices:
        raise ValueError("顶点数超过 max_vertices，请显式简化输入轮廓")
    # 在接近原点处求面积和质心，避免大坐标平移降低数值精度。
    anchor = source[0][0]
    relative = [ring - anchor for ring in source]
    raw_polygon = _polygon(relative)
    bounds = raw_polygon.bounds
    diagonal = math.hypot(bounds[2] - bounds[0], bounds[3] - bounds[1])
    if not np.isfinite(diagonal) or diagonal <= 0:
        raise ValueError("轮廓包围盒退化")
    scale = config.length_scale / diagonal
    raw_center = np.array(raw_polygon.centroid.coords[0])
    rings = [_canonical_ring((relative[0] - raw_center) * scale, clockwise=False, name="outer")]
    rings.extend(_sort_holes([_canonical_ring((ring - raw_center) * scale, clockwise=True,
                                             name="hole") for ring in relative[1:]]))
    polygon = _polygon(rings)
    area, center, moment = _mass_properties(rings, config.mass)
    if not np.isclose(area, polygon.area, rtol=1e-10, atol=0):
        raise ValueError("有向环面积与材料区域面积不一致")
    if np.linalg.norm(center) > config.length_scale * 1e-10:
        raise ValueError("面积质心归零失败")
    parts, report = _decompose(polygon, config.decomposition_tolerance)
    sampled = _sample_rings(rings, config)
    validity, free_boundaries, clearance_report = _contact_validity(polygon, rings, sampled, config)
    candidates, candidate_report = _region_candidate_data(polygon, rings, config, len(free_boundaries))
    approximate_rings = [sampled["points_local"][sampled["ring_ids"] == i] for i in range(len(rings))]
    approximation = Polygon(approximate_rings[0], approximate_rings[1:])
    boundary = MultiLineString([np.vstack((ring, ring[:1])) for ring in approximate_rings])
    boundary_error = polygon.boundary.hausdorff_distance(boundary) / config.length_scale
    area_error = (approximation.symmetric_difference(polygon).area / polygon.area
                  if approximation.is_valid else None)
    sample_fit = bool(approximation.is_valid and area_error <= config.sample_area_tolerance
                      and boundary_error <= config.sample_boundary_tolerance)
    valid_count = int(candidates["region_candidate_valid_mask"][0].sum())
    report.update(clearance_report)
    report.update(candidate_report)
    report.update(
        material_component_count=1, hole_count=len(rings) - 1,
        boundary_vertex_count=sum(len(ring) for ring in rings),
        point_count=config.candidate_count, boundary_point_count=config.boundary_point_count,
        valid_contact_count=valid_count,
        boundary_invalid_reason_counts=dict(Counter(validity["invalid_reason"].tolist())),
        boundary_ring_sample_counts=sampled["ring_sample_counts"].tolist(),
        active_candidate_available=bool(candidates["region_candidate_available_mask"][0]),
        sampled_polygon_valid=bool(approximation.is_valid),
        sampled_relative_boundary_error=boundary_error,
        sampled_relative_area_error=area_error, sample_fit_ok=sample_fit,
        recommended_for_training=bool(sample_fit and valid_count == config.candidate_count),
        active_contact_policy="exterior_only", active_pusher_region_id=0,
        free_space_regions=[dict(region_id=i, kind=str(kind), source_ring_id=int(source),
                                 boundary_semantics="outside" if i == 0 else "inside",
                                 boundary_local_valid_count=int(validity["region_contact_masks"][i].sum()),
                                 candidate_count=int(candidates["region_candidate_valid_mask"][i].sum()),
                                 candidate_set_available=bool(candidates["region_candidate_available_mask"][i]))
                            for i, (kind, source) in enumerate(zip(validity["free_region_kinds"],
                                                                  validity["free_region_source_ring_ids"]))],
    )
    geometry_hash = _hash_arrays(rings, {"schema": SCHEMA_VERSION})
    sampling_hash = _hash_arrays([*sampled.values(), *validity.values(), *candidates.values()],
                                {"geometry_hash": geometry_hash, "version": SAMPLING_VERSION,
                                 "config": asdict(config)})
    return ShapeAsset(
        config=config, source_rings=tuple(_readonly(ring) for ring in source),
        rings=tuple(_readonly(ring) for ring in rings),
        convex_parts=tuple(_readonly(part) for part in parts),
        free_region_boundaries=tuple(_readonly(boundary) for boundary in free_boundaries),
        source_centroid=_readonly(raw_center + anchor), source_to_local_scale=scale,
        source_area=raw_polygon.area, area=area, centroid_local=_readonly(center),
        moment=moment, geometry_hash=geometry_hash, sampling_hash=sampling_hash, report=report,
        **{"boundary_" + key: _readonly(value) for key, value in {**sampled, **validity}.items()
           if key not in ("free_region_kinds", "free_region_source_ring_ids")},
        **{key: _readonly(value) for key, value in candidates.items()},
        free_region_kinds=_readonly(validity["free_region_kinds"]),
        free_region_source_ring_ids=_readonly(validity["free_region_source_ring_ids"]),
    )


def _pack(rings):
    return np.vstack(rings), np.r_[0, np.cumsum([len(ring) for ring in rings])].astype(np.int64)


def _arrays(asset):
    result = {}
    for prefix, rings in (("source", asset.source_rings), ("ring", asset.rings),
                          ("convex", asset.convex_parts), ("free_region", asset.free_region_boundaries)):
        result[prefix + "_vertices"], result[prefix + "_offsets"] = _pack(rings)
    for key in ("points_local", "normals_local", "ring_ids", "edge_ids", "arclength",
                "corner_distance", "ring_sample_counts", "geom_valid_mask", "invalid_reason",
                "precontact_centers", "touch_centers", "precontact_region_ids",
                "local_contact_valid_mask", "local_invalid_reason", "region_contact_masks"):
        result["boundary_" + key] = getattr(asset, "boundary_" + key)
    for key in ("points_local", "normals_local", "ring_ids", "edge_ids", "arclength",
                "corner_distance", "valid_mask", "reasons", "available_mask", "probe_counts"):
        result["region_candidate_" + key] = getattr(asset, "region_candidate_" + key)
    result["free_region_kinds"] = asset.free_region_kinds
    result["free_region_source_ring_ids"] = asset.free_region_source_ring_ids
    return result


def save_shape_asset(asset: ShapeAsset, directory: str | Path, *, source_metadata=None,
                     source_file: str | Path | None = None,
                     source_file_name: str = "source.json") -> Path:
    """写入新的资产目录；不覆盖已有文件。失败时不留下半份正式资产。"""
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError(f"资产目录已存在：{directory}")
    metadata = asset.summary()
    metadata["source_metadata"] = source_metadata or {}
    metadata["versions"] = {"numpy": np.__version__, "shapely": shapely.__version__,
                            "geos": shapely.geos_version_string}
    source_bytes = Path(source_file).read_bytes() if source_file is not None else None
    if source_bytes is not None:
        source_file_name = Path(source_file_name).name
        if not source_file_name or source_file_name in (".", ".."):
            raise ValueError("source_file_name 必须是普通文件名")
        metadata["source_file"] = source_file_name
        metadata["source_file_sha256"] = hashlib.sha256(source_bytes).hexdigest()
    _json(metadata)  # 写盘前验证元数据可序列化。
    directory.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".shape-", dir=directory.parent))
    try:
        if source_bytes is not None:
            (temporary / source_file_name).write_bytes(source_bytes)
        np.savez_compressed(temporary / "geometry.npz", **_arrays(asset))
        metadata["geometry_file_sha256"] = hashlib.sha256((temporary / "geometry.npz").read_bytes()).hexdigest()
        (temporary / "asset.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2,
                                                       allow_nan=False) + "\n")
        if directory.exists():
            raise FileExistsError(f"资产目录已存在：{directory}")
        temporary.rename(directory)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return directory


def load_shape_asset(directory: str | Path) -> ShapeAsset:
    """校验存档并从源轮廓重建，拒绝不匹配的派生数据或 schema。"""
    directory = Path(directory)
    metadata = json.loads((directory / "asset.json").read_text())
    if metadata.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("不支持的 ShapeAsset schema；v1/v2 资产请从原始 source.json 重建为 v3")
    if "source_file" in metadata:
        source_name = Path(metadata["source_file"]).name
        if source_name != metadata["source_file"] or not source_name:
            raise ValueError("不支持的源文件记录")
        if hashlib.sha256((directory / source_name).read_bytes()).hexdigest() != metadata.get("source_file_sha256"):
            raise ValueError("源文件校验失败")
    binary = directory / "geometry.npz"
    if hashlib.sha256(binary.read_bytes()).hexdigest() != metadata["geometry_file_sha256"]:
        raise ValueError("geometry.npz 文件校验失败")
    with np.load(binary, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    vertices, offsets = arrays["source_vertices"], arrays["source_offsets"]
    if (offsets.ndim != 1 or offsets.dtype.kind not in "iu" or len(offsets) < 2
            or offsets[0] != 0 or offsets[-1] != len(vertices) or np.any(np.diff(offsets) < 3)):
        raise ValueError("源轮廓索引无效")
    rings = [vertices[start:end] for start, end in zip(offsets[:-1], offsets[1:])]
    asset = build_shape_asset(rings[0], rings[1:], config=GeometryConfig(**metadata["config"]))
    expected = _arrays(asset)
    if set(arrays) != set(expected):
        raise ValueError("资产数组字段不匹配")
    for key, value in expected.items():
        if not np.array_equal(value, arrays[key], equal_nan=value.dtype.kind in "fc"):
            raise ValueError(f"资产重建不一致：{key}；请检查算法／依赖版本")
    for key, value in asset.summary().items():
        if _json(metadata.get(key)) != _json(value):
            raise ValueError(f"资产元信息与重建不一致：{key}")
    return asset


def asset_from_vertex_json(path: str | Path, *, config=None):
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict) or "outer" not in data:
        raise ValueError("顶点 JSON 必须包含 outer，可选 holes")
    if set(data) - {"outer", "holes", "name"}:
        raise ValueError("顶点 JSON 含未知字段；首版仅支持 outer、holes、name")
    if not isinstance(data.get("holes", []), list):
        raise ValueError("holes 必须是内环数组列表")
    return build_shape_asset(data["outer"], data.get("holes", []), config=config)


def render_shape_preview(asset: ShapeAsset, path: str | Path) -> Path:
    """离线 PNG 检查图：真实材料区域、凸分解、点法向和无效候选。"""
    import cv2

    canvas = np.full((660, 1200, 3), 250, dtype=np.uint8)
    minimum = np.min(asset.rings[0], axis=0)
    maximum = np.max(asset.rings[0], axis=0)
    center = (minimum + maximum) / 2
    scale = 440.0 / float(np.max(maximum - minimum))

    def pixel(points, panel):
        return np.rint((np.asarray(points) - center) * scale + [300 + 600 * panel, 320]).astype(np.int32)

    def label(text, x, y, size=0.58, color=(50, 50, 50)):
        cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)

    for panel in (0, 1):
        cv2.fillPoly(canvas, [pixel(asset.rings[0], panel)], (221, 225, 228))
        for ring in asset.rings[1:]:
            cv2.fillPoly(canvas, [pixel(ring, panel)], (250, 250, 250))
        for ring in asset.rings:
            cv2.polylines(canvas, [pixel(ring, panel)], True, (70, 70, 70), 1, cv2.LINE_AA)
    for part in asset.convex_parts:
        cv2.polylines(canvas, [pixel(part, 1)], True, (170, 145, 120), 1, cv2.LINE_AA)
    active_points = asset.region_candidate_points_local[0] if asset.region_candidate_available_mask[0] else []
    active_normals = asset.region_candidate_normals_local[0] if asset.region_candidate_available_mask[0] else []
    for i, (point, normal) in enumerate(zip(active_points, active_normals)):
        color = ((60, 140, 50) if asset.geom_valid_mask[i] else
                 (210, 130, 40) if asset.ring_ids[i] else (100, 100, 180))
        cv2.circle(canvas, tuple(pixel(point, 0)), 2, color, -1, cv2.LINE_AA)
        if i % 4 == 0:
            cv2.line(canvas, tuple(pixel(point, 0)), tuple(pixel(point + 3 * normal, 0)), color, 1)
    label("Boundary samples and material outward normals", 30, 35)
    label("Constrained convex decomposition (holes preserved)", 620, 35)
    label(f"legal contacts={asset.report['valid_contact_count']}/{asset.config.candidate_count}  region=exterior  holes={len(asset.rings)-1}", 30, 600)
    label(f"boundary geometry stored separately: {asset.config.boundary_point_count} points", 30, 628, size=0.48)
    label(f"area={asset.area:.3f}  mass={asset.mass:g}  moment={asset.moment:.3f}", 620, 600)
    label(f"sample fit: {asset.report['sample_fit_ok']}   parts: {len(asset.convex_parts)}", 620, 628)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"无法写入几何预览：{path}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="含 outer/holes 的顶点 JSON")
    parser.add_argument("--output", required=True, type=Path, help="新的资产目录，不覆盖已有目录")
    parser.add_argument("--preview", action="store_true", help="附加生成离线几何检查图")
    args = parser.parse_args()
    try:
        asset = asset_from_vertex_json(args.input)
        save_shape_asset(asset, args.output, source_metadata={
            "name": args.input.name, "sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
            "format": "vertex_json",
        }, source_file=args.input)
        if args.preview:
            render_shape_preview(asset, args.output / "preview.png")
    except (ValueError, RuntimeError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(asset.summary(), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
