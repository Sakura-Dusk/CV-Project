"""将 PNG/JPEG mask 或静态 SVG 导入为 PushAny ShapeAsset。

输入解析、连通分量选择和预览在这里完成；几何归一化、孔洞、凸分解、
每区域 256 个合法候选由 flow_contact_pushany_geometry 统一负责。
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union

from flow_contact_pushany_geometry import ShapeAsset, build_shape_asset, save_shape_asset


class ShapeImportError(ValueError):
    """用户输入需要修改或选择参数。"""


class MultipleComponentsError(ShapeImportError):
    def __init__(self, components):
        self.components = components
        super().__init__(f"检测到 {len(components)} 个分离材料区域，请指定 component_index")


@dataclass(frozen=True)
class ImportConfig:
    threshold: int = 127
    foreground: str = "auto"  # auto / dark / bright / alpha
    component_index: int | None = None
    min_component_area_px: float = 4.0
    min_hole_area_px: float = 4.0
    approx_epsilon_px: float = 0.0
    close_iterations: int = 0
    open_iterations: int = 0
    svg_curve_steps: int = 24
    svg_arc_steps: int = 32
    allow_svg_elements: tuple[str, ...] = (
        "svg", "g", "polygon", "rect", "circle", "ellipse", "path"
    )

    def __post_init__(self):
        if not isinstance(self.threshold, int) or not 0 <= self.threshold <= 255:
            raise ValueError("threshold 必须是 0 到 255 的整数")
        if self.foreground not in ("auto", "dark", "bright", "alpha"):
            raise ValueError("foreground 必须是 auto、dark、bright 或 alpha")
        if self.component_index is not None and (
                isinstance(self.component_index, bool) or self.component_index < 0):
            raise ValueError("component_index 必须是非负整数")
        for name in ("min_component_area_px", "min_hole_area_px"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} 必须是有限正数")
        for name in ("close_iterations", "open_iterations", "svg_curve_steps", "svg_arc_steps"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} 必须是非负整数")
        if self.svg_curve_steps < 2 or self.svg_arc_steps < 4:
            raise ValueError("SVG 曲线和弧线采样步数过小")


@dataclass
class ImportedShape:
    asset: ShapeAsset
    source_format: str
    source_path: Path | None
    report: dict = field(default_factory=dict)
    source_image: np.ndarray | None = None


def _source_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _component_report(mask: np.ndarray, config: ImportConfig) -> tuple[list[dict], list[np.ndarray]]:
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None:
        return [], []
    hierarchy = hierarchy[0]
    outers = [i for i, item in enumerate(hierarchy) if item[3] < 0]
    reports, holes_by_outer = [], []
    for component_index, outer_index in enumerate(outers):
        outer = contours[outer_index]
        area = abs(float(cv2.contourArea(outer)))
        holes = []
        child = int(hierarchy[outer_index][2])
        while child >= 0:
            if abs(float(cv2.contourArea(contours[child]))) >= config.min_hole_area_px:
                holes.append(contours[child])
            child = int(hierarchy[child][0])
        x, y, width, height = cv2.boundingRect(outer)
        reports.append(dict(index=component_index, contour_index=outer_index,
                            area_px=area, hole_count=len(holes),
                            bbox_px=[int(x), int(y), int(width), int(height)]))
        holes_by_outer.append(holes)
    kept = [(report, holes) for report, holes in zip(reports, holes_by_outer)
            if report["area_px"] >= config.min_component_area_px]
    reports = [report for report, _ in kept]
    holes_by_outer = [holes for _, holes in kept]
    for index, report in enumerate(reports):
        report["index"] = index
    return reports, holes_by_outer


def _contour_to_ring(contour, height: int, epsilon: float) -> list[list[float]]:
    points = np.asarray(contour, dtype=np.float64).reshape(-1, 2)
    if epsilon > 0:
        points = cv2.approxPolyDP(points.astype(np.float32), epsilon, True).reshape(-1, 2)
    # Image y points down; ShapeAsset uses a conventional y-up local source frame.
    return [[float(x), float(height - y)] for x, y in points]


def _mask_from_image(image: np.ndarray, config: ImportConfig) -> tuple[np.ndarray, dict]:
    if image is None or image.ndim not in (2, 3):
        raise ShapeImportError("无法读取图像或图像通道数不受支持")
    channels = image.shape[2] if image.ndim == 3 else 1
    alpha = image[:, :, 3] if channels == 4 else None
    if alpha is not None and config.foreground in ("auto", "alpha") and np.any(alpha < 255):
        mask = (alpha >= config.threshold).astype(np.uint8) * 255
        mode = "alpha"
    else:
        gray = image if image.ndim == 2 else cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
        if config.foreground == "alpha":
            raise ShapeImportError("输入没有可用 alpha 通道")
        if config.foreground == "dark":
            mode = "dark"
            mask = (gray <= config.threshold).astype(np.uint8) * 255
        elif config.foreground == "bright":
            mode = "bright"
            mask = (gray >= config.threshold).astype(np.uint8) * 255
        else:
            border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
            border_is_bright = float(np.median(border)) >= config.threshold
            mode = "dark" if border_is_bright else "bright"
            mask = ((gray <= config.threshold) if border_is_bright else
                    (gray >= config.threshold)).astype(np.uint8) * 255
    kernel = np.ones((3, 3), dtype=np.uint8)
    if config.close_iterations:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=config.close_iterations)
    if config.open_iterations:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=config.open_iterations)
    if not np.any(mask):
        raise ShapeImportError("阈值／alpha 没有提取出材料区域")
    return mask, dict(mask_mode=mode, threshold=config.threshold,
                      image_height=int(image.shape[0]), image_width=int(image.shape[1]),
                      channels=int(channels), foreground_pixel_count=int(np.count_nonzero(mask)))


def asset_from_mask(mask: np.ndarray, *, config: ImportConfig | None = None,
                    geometry_config=None, source_image=None) -> ImportedShape:
    config = config or ImportConfig()
    if mask.ndim != 2 or mask.dtype.kind not in "buif":
        raise ShapeImportError("mask 必须是二维数组")
    mask = (np.asarray(mask) > 0).astype(np.uint8) * 255
    reports, holes_by_outer = _component_report(mask, config)
    if not reports:
        raise ShapeImportError("mask 中没有面积足够的材料区域")
    if config.component_index is None and len(reports) != 1:
        raise MultipleComponentsError(reports)
    index = 0 if config.component_index is None else config.component_index
    if index >= len(reports):
        raise ShapeImportError(f"component_index={index} 超出范围，共 {len(reports)} 个区域")
    height = mask.shape[0]
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    outer_indices = [i for i, item in enumerate(hierarchy[0]) if item[3] < 0]
    # _component_report 已按面积过滤，重新映射被过滤的外轮廓。
    selected_outer = [i for i in outer_indices
                      if abs(float(cv2.contourArea(contours[i]))) >= config.min_component_area_px][index]
    holes = holes_by_outer[index]
    outer_ring = _contour_to_ring(contours[selected_outer], height, config.approx_epsilon_px)
    hole_rings = [_contour_to_ring(contour, height, config.approx_epsilon_px) for contour in holes]
    asset = build_shape_asset(outer_ring, hole_rings, config=geometry_config)
    report = dict(source_type="raster_mask", components=reports,
                  selected_component_index=index, selected_component=reports[index],
                  hole_count=len(hole_rings), image_size=[int(mask.shape[1]), int(mask.shape[0])],
                  import_config={key: value for key, value in config.__dict__.items()})
    return ImportedShape(asset=asset, source_format="mask", source_path=None,
                         report=report, source_image=source_image)


def import_raster(path: str | Path, *, config: ImportConfig | None = None,
                  geometry_config=None) -> ImportedShape:
    path = Path(path)
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    config = config or ImportConfig()
    mask, report = _mask_from_image(image, config)
    imported = asset_from_mask(mask, config=config, geometry_config=geometry_config, source_image=image)
    imported.source_format = "png" if path.suffix.lower() == ".png" else "jpeg"
    imported.source_path = path
    imported.report.update(report, source_file=path.name, source_sha256=_source_digest(path))
    return imported


_NUMBER = r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?"
_TOKEN = re.compile(rf"[a-zA-Z]|{_NUMBER}")


def _transform_matrix(value: str | None) -> np.ndarray:
    matrix = np.eye(3, dtype=float)
    if not value:
        return matrix
    for name, raw in re.findall(r"([a-zA-Z]+)\s*\(([^)]*)\)", value):
        values = [float(x) for x in re.findall(_NUMBER, raw)]
        if name == "matrix" and len(values) == 6:
            current = np.array([[values[0], values[2], values[4]],
                                [values[1], values[3], values[5]], [0, 0, 1.]])
        elif name == "translate" and 1 <= len(values) <= 2:
            current = np.array([[1., 0., values[0]], [0., 1., values[1] if len(values) > 1 else 0.], [0, 0, 1.]])
        elif name == "scale" and 1 <= len(values) <= 2:
            current = np.diag([values[0], values[1] if len(values) > 1 else values[0], 1.])
        elif name == "rotate" and len(values) in (1, 3):
            angle = math.radians(values[0]); c, s = math.cos(angle), math.sin(angle)
            current = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
            if len(values) == 3:
                x, y = values[1:]
                current = np.array([[1., 0, x], [0, 1., y], [0, 0, 1.]]) @ current @ np.array([[1., 0, -x], [0, 1., -y], [0, 0, 1.]])
        else:
            raise ShapeImportError(f"不支持 SVG transform：{name}({raw})")
        matrix = matrix @ current
    return matrix


def _apply_matrix(points, matrix):
    points = np.asarray(points, dtype=float)
    homogeneous = np.column_stack([points, np.ones(len(points))])
    return (homogeneous @ matrix.T)[:, :2]


def _svg_numbers(tokens, index, count):
    if index + count > len(tokens) or any(re.fullmatch(_NUMBER, token) is None for token in tokens[index:index + count]):
        raise ShapeImportError("SVG path 参数数量或格式错误")
    return [float(token) for token in tokens[index:index + count]], index + count


def _svg_path_subpaths(path_data: str, curve_steps: int) -> list[np.ndarray]:
    tokens = _TOKEN.findall(path_data or "")
    if not tokens:
        raise ShapeImportError("SVG path 缺少 d 数据")
    index = 0; command = None; current = np.zeros(2); start = None; previous_control = None
    subpaths, path = [], []

    def finish():
        nonlocal path, start, previous_control
        if path and start is not None and np.linalg.norm(path[-1] - start) < 1e-8:
            subpaths.append(np.asarray(path[:-1] if len(path) > 1 else path))
        elif path:
            raise ShapeImportError("SVG path 含开放路径；请先转成有填充的闭合轮廓")
        path, start, previous_control = [], None, None

    while index < len(tokens):
        if re.fullmatch(r"[a-zA-Z]", tokens[index]):
            command = tokens[index]; index += 1
            if command in "Zz":
                if start is None: raise ShapeImportError("SVG Z 出现在未开始的子路径")
                path.append(start.copy()); current = start.copy(); finish(); command = None; continue
        if command is None:
            raise ShapeImportError("SVG path 缺少命令")
        relative = command.islower(); name = command.upper()
        if name == "M":
            values, index = _svg_numbers(tokens, index, 2)
            point = current + values if relative else np.asarray(values)
            if path: finish()
            current = point; start = point.copy(); path.append(point.copy()); command = "l" if relative else "L"; previous_control = None
        elif name == "L":
            values, index = _svg_numbers(tokens, index, 2); point = current + values if relative else np.asarray(values)
            path.append(point.copy()); current = point; previous_control = None
        elif name == "H":
            values, index = _svg_numbers(tokens, index, 1); point = current.copy(); point[0] = current[0] + values[0] if relative else values[0]
            path.append(point.copy()); current = point; previous_control = None
        elif name == "V":
            values, index = _svg_numbers(tokens, index, 1); point = current.copy(); point[1] = current[1] + values[0] if relative else values[0]
            path.append(point.copy()); current = point; previous_control = None
        elif name in ("C", "S", "Q", "T"):
            count = {"C": 6, "S": 4, "Q": 4, "T": 2}[name]
            values, index = _svg_numbers(tokens, index, count)
            if name == "C":
                c1 = np.asarray(values[:2]); c2 = np.asarray(values[2:4]); end = np.asarray(values[4:])
                if relative: c1, c2, end = current + c1, current + c2, current + end
                controls = (c1, c2); degree = 3
            elif name == "S":
                c1 = 2 * current - previous_control if previous_control is not None else current.copy()
                c2, end = np.asarray(values[:2]), np.asarray(values[2:])
                if relative: c2, end = current + c2, current + end
                controls = (c1, c2); degree = 3
            elif name == "Q":
                c1, end = np.asarray(values[:2]), np.asarray(values[2:])
                if relative: c1, end = current + c1, current + end
                controls = (c1,); degree = 2
            else:
                c1 = 2 * current - previous_control if previous_control is not None else current.copy()
                end = np.asarray(values[:2]); end = current + end if relative else end
                controls = (c1,); degree = 2
            start_point = current.copy()
            for t in np.linspace(0, 1, curve_steps + 1)[1:]:
                if degree == 3:
                    a = (1-t)**3*start_point + 3*(1-t)**2*t*controls[0] + 3*(1-t)*t*t*controls[1] + t**3*end
                else:
                    a = (1-t)**2*start_point + 2*(1-t)*t*controls[0] + t*t*end
                path.append(a)
            current = end; previous_control = controls[-1]
        elif name == "A":
            raise ShapeImportError("暂不支持 SVG 椭圆弧 A/a；请将 SVG 导出为多边形或使用 C/Q 曲线")
        else:
            raise ShapeImportError(f"不支持 SVG path 命令：{command}")
    finish()
    if not subpaths:
        raise ShapeImportError("SVG path 没有闭合的填充子路径")
    return subpaths


def _svg_element_rings(element, inherited, config: ImportConfig):
    tag = element.tag.rsplit("}", 1)[-1]
    if tag not in config.allow_svg_elements:
        if tag in ("line", "polyline", "image", "use", "text", "foreignObject", "script", "style"):
            raise ShapeImportError(f"SVG 元素 {tag} 不支持；请先转成闭合填充轮廓")
        return []
    matrix = inherited @ _transform_matrix(element.attrib.get("transform"))
    fill = element.attrib.get("fill", "black")
    if fill.strip().lower() == "none":
        rings = []
    else:
        rings = []
        try:
            if tag == "polygon":
                values = [float(v) for v in re.findall(_NUMBER, element.attrib.get("points", ""))]
                if len(values) < 6 or len(values) % 2: raise ShapeImportError("SVG polygon points 无效")
                rings = [np.asarray(values, dtype=float).reshape(-1, 2)]
            elif tag == "rect":
                x, y, w, h = [float(element.attrib.get(key, 0)) for key in ("x", "y", "width", "height")]
                if w <= 0 or h <= 0: raise ShapeImportError("SVG rect 尺寸必须为正")
                rx = float(element.attrib.get("rx", 0)); ry = float(element.attrib.get("ry", rx))
                if rx == 0 and ry == 0:
                    rings = [np.array([[x, y], [x+w, y], [x+w, y+h], [x, y+h]], dtype=float)]
                else:
                    rx, ry = min(rx, w/2), min(ry, h/2); points=[]
                    for cx, cy, start in ((x+rx,y+ry,math.pi), (x+w-rx,y+ry,-math.pi/2), (x+w-rx,y+h-ry,0), (x+rx,y+h-ry,math.pi/2)):
                        points.extend([[cx+rx*math.cos(t), cy+ry*math.sin(t)] for t in np.linspace(start, start+math.pi/2, config.svg_arc_steps, endpoint=False)])
                    rings = [np.asarray(points)]
            elif tag in ("circle", "ellipse"):
                cx, cy = float(element.attrib.get("cx", 0)), float(element.attrib.get("cy", 0))
                rx = float(element.attrib.get("r", element.attrib.get("rx", 0))); ry = float(element.attrib.get("r", element.attrib.get("ry", 0)))
                if rx <= 0 or ry <= 0: raise ShapeImportError("SVG circle/ellipse 半径必须为正")
                angle = np.linspace(0, 2*math.pi, config.svg_arc_steps*4, endpoint=False)
                rings = [np.column_stack([cx+rx*np.cos(angle), cy+ry*np.sin(angle)])]
            elif tag == "path":
                rings = _svg_path_subpaths(element.attrib.get("d", ""), config.svg_curve_steps)
        except ValueError as error:
            raise ShapeImportError(f"SVG {tag} 参数无效") from error
        rings = [_apply_matrix(ring, matrix) for ring in rings]
    groups = [rings] if rings else []
    for child in list(element):
        groups.extend(_svg_element_rings(child, matrix, config))
    return groups


def _rings_to_asset(ring_groups, *, config, geometry_config, source_format, source_path, source_metadata):
    if not ring_groups:
        raise ShapeImportError("输入中没有闭合填充轮廓")
    group_regions = []
    flat_ring_count = 0
    for rings in ring_groups:
        ring_polygons = []
        for ring in rings:
            if len(ring) < 3: continue
            polygon = Polygon(ring)
            if polygon.is_valid and polygon.area > config.min_component_area_px:
                ring_polygons.append(polygon)
        if not ring_polygons:
            continue
        flat_ring_count += len(ring_polygons)
        # 子路径属于同一个 SVG element 时按嵌套关系解释孔洞；不同 element
        # 之间最后求并集，因此一个填充 rect 内的 circle 不会被误判为孔。
        order = np.argsort([-polygon.area for polygon in ring_polygons])
        parents = [-1] * len(ring_polygons); depths = [0] * len(ring_polygons)
        for position, index in enumerate(order):
            point = ring_polygons[index].representative_point()
            for previous in order[:position]:
                if ring_polygons[previous].contains(point):
                    parents[index] = int(previous); depths[index] = depths[previous] + 1; break
        shells = []
        for index, polygon in enumerate(ring_polygons):
            if depths[index] % 2: continue
            holes = [np.asarray(ring_polygons[child].exterior.coords)[:-1]
                     for child, parent in enumerate(parents)
                     if parent == index and depths[child] == depths[index] + 1]
            shells.append(Polygon(np.asarray(polygon.exterior.coords)[:-1], holes))
        group_regions.append(unary_union(shells))
    if not group_regions:
        raise ShapeImportError("输入轮廓没有有效面积")
    merged = unary_union(group_regions)
    if merged.geom_type != "Polygon":
        raise MultipleComponentsError([dict(index=i, area_px=float(part.area), hole_count=len(part.interiors))
                                       for i, part in enumerate(getattr(merged, "geoms", [merged]))])
    asset = build_shape_asset(np.asarray(merged.exterior.coords)[:-1],
                              [np.asarray(interior.coords)[:-1] for interior in merged.interiors],
                              config=geometry_config)
    return ImportedShape(asset=asset, source_format=source_format, source_path=source_path,
                         report={"source_type": source_format, "source_metadata": source_metadata,
                                 "import_config": config.__dict__})


def import_svg(path: str | Path, *, config: ImportConfig | None = None,
               geometry_config=None) -> ImportedShape:
    path = Path(path); config = config or ImportConfig()
    raw = path.read_bytes()
    if b"<!DOCTYPE" in raw.upper() or b"<!ENTITY" in raw.upper() or b"<script" in raw.lower():
        raise ShapeImportError("SVG 不允许 DOCTYPE、外部实体或脚本")
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as error:
        raise ShapeImportError(f"SVG XML 解析失败：{error}") from error
    rings = _svg_element_rings(root, np.eye(3), config)
    imported = _rings_to_asset(rings, config=config, geometry_config=geometry_config,
                                source_format="svg", source_path=path,
                                source_metadata={"source_file": path.name, "source_sha256": hashlib.sha256(raw).hexdigest()})
    imported.report.update(svg_ring_count=sum(len(group) for group in rings), svg_group_count=len(rings), source_file=path.name,
                          source_sha256=hashlib.sha256(raw).hexdigest())
    return imported


def import_shape(path: str | Path, *, config: ImportConfig | None = None,
                 geometry_config=None) -> ImportedShape:
    path = Path(path); suffix = path.suffix.lower()
    if suffix == ".svg":
        return import_svg(path, config=config, geometry_config=geometry_config)
    if suffix in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
        return import_raster(path, config=config, geometry_config=geometry_config)
    raise ShapeImportError(f"不支持的图形文件扩展名：{suffix}；首版支持 PNG/JPEG/SVG")


def _preview(imported: ImportedShape, path: Path):
    """生成原图／提取区域／几何候选对照预览。"""
    canvas = np.full((720, 1500, 3), 248, dtype=np.uint8)
    asset = imported.asset
    if imported.source_image is not None:
        image = imported.source_image
        if image.ndim == 2: image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.shape[2] == 4: image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        image = cv2.resize(image, (680, 680), interpolation=cv2.INTER_AREA)
        canvas[20:700, 20:700] = image
        cv2.putText(canvas, "source raster", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 0, 0), 2)
    else:
        cv2.putText(canvas, "source SVG", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 0, 0), 2)
    minimum, maximum = np.min(asset.rings[0], axis=0), np.max(asset.rings[0], axis=0)
    center = (minimum + maximum) / 2; scale = 560 / np.max(maximum - minimum)
    def pix(points): return np.rint((np.asarray(points)-center)*scale+[1080,360]).astype(np.int32)
    cv2.fillPoly(canvas, [pix(asset.rings[0])], (220,225,230))
    for ring in asset.rings[1:]: cv2.fillPoly(canvas, [pix(ring)], (248,248,248))
    for ring in asset.rings: cv2.polylines(canvas, [pix(ring)], True, (40,40,40), 2)
    for p in asset.points_local: cv2.circle(canvas, tuple(pix(p)), 2, (40,145,70), -1)
    cv2.putText(canvas, f"ShapeAsset: outside legal candidates {len(asset.points_local)}/256; boundary {len(asset.boundary_points_local)}", (760, 680), cv2.FONT_HERSHEY_SIMPLEX, .55, (35,35,35), 1)
    cv2.putText(canvas, f"components={len(imported.report.get('components', [1]))} holes={len(asset.rings)-1}", (760, 705), cv2.FONT_HERSHEY_SIMPLEX, .55, (35,35,35), 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), canvas): raise OSError(f"无法写入导入预览：{path}")


def save_imported_shape(imported: ImportedShape, directory: str | Path, *, preview=True) -> Path:
    if imported.source_path is None:
        raise ValueError("保存导入资产需要 source_path")
    source_metadata = dict(imported.report)
    source_metadata["source_format"] = imported.source_format
    directory = save_shape_asset(imported.asset, directory, source_metadata=source_metadata,
                                 source_file=imported.source_path,
                                 source_file_name=imported.source_path.name)
    if preview:
        _preview(imported, directory / "import_preview.png")
    (directory / "import_report.json").write_text(json.dumps(imported.report, ensure_ascii=False, indent=2) + "\n")
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--foreground", choices=("auto", "dark", "bright", "alpha"), default="auto")
    parser.add_argument("--threshold", type=int, default=127)
    parser.add_argument("--component-index", type=int)
    parser.add_argument("--approx-epsilon-px", type=float, default=0.0)
    parser.add_argument("--close-iterations", type=int, default=0)
    parser.add_argument("--open-iterations", type=int, default=0)
    parser.add_argument("--no-preview", action="store_true")
    args = parser.parse_args()
    config = ImportConfig(threshold=args.threshold, foreground=args.foreground,
                          component_index=args.component_index,
                          approx_epsilon_px=args.approx_epsilon_px,
                          close_iterations=args.close_iterations, open_iterations=args.open_iterations)
    try:
        imported = import_shape(args.input, config=config)
        save_imported_shape(imported, args.output, preview=not args.no_preview)
    except (ShapeImportError, OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(imported.report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
