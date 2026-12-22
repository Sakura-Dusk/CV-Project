"""Preserve native vector curves while importing a single PushAny material component."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
from shapely.geometry import Polygon

from .analytic_geometry import Primitive, Region


IMPORT_VERSION = "analytic-source-v1"
TAU = 2.0 * math.pi
_NUMBER = re.compile(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?")
_TRANSFORM = re.compile(r"([A-Za-z]+)\s*\(([^()]*)\)")
_IDENTITY = np.eye(3, dtype=float)
_SVG_Y_UP = np.diag([1.0, -1.0, 1.0])


class AnalyticImportError(ValueError):
    """The source does not describe a supported material region."""


def _finite_scalar(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise AnalyticImportError(f"{name} must be a finite number")
    try:
        number = float(value)
    except (ValueError, TypeError) as exc:
        raise AnalyticImportError(f"{name} must be a finite number") from exc
    if not math.isfinite(number):
        raise AnalyticImportError(f"{name} must be a finite number")
    return number


def _xy(p):
    return tuple(float(x) for x in p)


def _line(a, b, source_id):
    return Primitive("line", (_xy(a), _xy(b)), source_id)


def _vertices(points, source_id):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise AnalyticImportError("a polygon ring must contain finite coordinate pairs")
    if len(points) and np.array_equal(points[0], points[-1]):
        points = points[:-1]
    if len(points) < 3:
        raise AnalyticImportError("a polygon ring needs at least three vertices")
    return tuple(_line(a, b, f"{source_id}:{i}") for i, (a, b) in
                 enumerate(zip(points, np.roll(points, -1, axis=0))) if not np.array_equal(a, b))


def _arc(center, rx, ry, phi, start, sweep, source_id):
    if rx == ry:
        return Primitive("circular_arc", (_xy(center), float(rx), float(start + phi), float(sweep)), source_id)
    return Primitive("elliptic_arc", (_xy(center), (float(rx), float(ry)), float(phi),
                                      float(start), float(sweep)), source_id)


def _rotation(phi):
    c, s = math.cos(phi), math.sin(phi)
    return np.array([[c, -s], [s, c]])


def _apply_transform(primitive, matrix):
    """Carry ellipse geometry through affine transforms, including reflection and shear."""
    offset, linear = matrix[:2, 2], matrix[:2, :2]
    if primitive.kind not in ("circular_arc", "elliptic_arc"):
        return Primitive(primitive.kind,
                         tuple(_xy(linear @ p + offset) for p in primitive.data),
                         primitive.source_id)
    if primitive.kind == "circular_arc":
        center, r, start, sweep = primitive.data
        rx = ry = r
        phi = 0.0
    else:
        center, (rx, ry), phi, start, sweep = primitive.data
    mapped = linear @ _rotation(phi) @ np.diag([rx, ry])
    u, radii, vt = np.linalg.svd(mapped)
    if radii[-1] <= 0:
        raise AnalyticImportError("elliptic arc collapsed under a singular transform")
    if np.linalg.det(u) < 0:
        u[:, 1] *= -1
        vt[1, :] *= -1
    origin = linear @ center + offset
    unit = vt @ np.array([math.cos(start), math.sin(start)])
    out_start = math.atan2(unit[1], unit[0])
    out_sweep = sweep * (1 if np.linalg.det(vt) > 0 else -1)
    out_phi = math.atan2(u[1, 0], u[0, 0])
    if abs(radii[0] - radii[1]) <= 1e-13 * radii[0]:
        return _arc(origin, radii[0], radii[0], out_phi, out_start, out_sweep, primitive.source_id)
    return _arc(origin, *radii, out_phi, out_start, out_sweep, primitive.source_id)


class _SVGScanner:
    def __init__(self, text):
        self.text = text or ""
        self.offset = 0

    def peek(self):
        while self.offset < len(self.text) and self.text[self.offset] in " \t\r\n,":
            self.offset += 1
        return self.text[self.offset:self.offset + 1]

    def pop(self):
        result = self.peek()
        self.offset += bool(result)
        return result

    def number(self):
        self.peek()
        match = _NUMBER.match(self.text, self.offset)
        if not match:
            raise AnalyticImportError(f"invalid SVG number near offset {self.offset}")
        self.offset = match.end()
        return _finite_scalar(match.group(), "SVG number")

    def numbers(self, count):
        return [self.number() for _ in range(count)]

    def until_end(self):
        values = []
        while self.peek():
            values.append(self.number())
        return values

    def flag(self):
        flag = self.pop()
        if flag not in ("0", "1"):
            raise AnalyticImportError("SVG arc flags must be 0 or 1")
        return flag == "1"


def _transform(value):
    combined = _IDENTITY.copy()
    last = 0
    for match in _TRANSFORM.finditer(value or ""):
        if value[last:match.start()].strip(" ,\t\n\r"):
            raise AnalyticImportError("unsupported SVG transform syntax")
        last = match.end()
        name, params = match.groups()
        v = _SVGScanner(params).until_end()
        current = _IDENTITY.copy()
        if name == "matrix" and len(v) == 6:
            current[:2, :] = [[v[0], v[2], v[4]], [v[1], v[3], v[5]]]
        elif name == "translate" and len(v) in (1, 2):
            current[:2, 2] = [v[0], v[1] if len(v) == 2 else 0.0]
        elif name == "scale" and len(v) in (1, 2):
            current[:2, :2] = np.diag([v[0], v[-1]])
        elif name == "rotate" and len(v) in (1, 3):
            current[:2, :2] = _rotation(math.radians(v[0]))
            if len(v) == 3:
                pivot = np.asarray(v[1:])
                current[:2, 2] = pivot - current[:2, :2] @ pivot
        elif name in ("skewX", "skewY") and len(v) == 1:
            current[(0, 1) if name == "skewX" else (1, 0)] = math.tan(math.radians(v[0]))
        else:
            raise AnalyticImportError(f"unsupported SVG transform {name}({params})")
        combined = combined @ current
    if (value or "")[last:].strip(" ,\t\n\r"):
        raise AnalyticImportError("unsupported SVG transform syntax")
    if not np.isfinite(combined).all() or np.linalg.det(combined[:2, :2]) == 0:
        raise AnalyticImportError("SVG transform is singular or nonfinite")
    return combined


def _endpoint_arc(a, b, rx, ry, phi, large, forward, source_id):
    if np.array_equal(a, b):
        return None
    rx, ry = abs(rx), abs(ry)
    if rx == 0 or ry == 0:
        return _line(a, b, source_id)
    phi = math.radians(phi % 360)
    rotate = _rotation(phi)
    d = rotate.T @ ((a - b) / 2)
    radii = np.array([rx, ry])
    norm = np.linalg.norm(d / radii)
    if norm > 1:
        radii *= norm
    unit = d / radii
    mag2 = float(unit @ unit)
    multiplier = math.sqrt(max(0.0, 1 - mag2) / mag2)
    if large == forward:
        multiplier = -multiplier
    local_center = multiplier * radii * np.array([unit[1], -unit[0]])
    center = rotate @ local_center + (a + b) / 2
    start_vec = (d - local_center) / radii
    end_vec = (-d - local_center) / radii
    start = math.atan2(start_vec[1], start_vec[0])
    sweep = math.atan2(start_vec[0] * end_vec[1] - start_vec[1] * end_vec[0],
                       float(start_vec @ end_vec))
    if forward and sweep < 0:
        sweep += TAU
    elif not forward and sweep > 0:
        sweep -= TAU
    return _arc(center, *radii, phi, start, sweep, source_id)


def _svg_path(value, source_id):
    scan = _SVGScanner(value)
    paths, current_path = [], []
    current = np.zeros(2)
    first = None
    command = None
    last_op, last_control = None, None
    counter = 0

    def end_path():
        if current_path and first is not None:
            if not np.array_equal(current, first):
                current_path.append(_line(current, first, f"{source_id}:{counter}:close"))
            paths.append(tuple(current_path))
            current_path.clear()

    while scan.peek():
        if scan.peek().isalpha():
            command = scan.pop()
        elif command is None:
            raise AnalyticImportError("SVG path is missing a command")
        op = command.upper()
        relative = command.islower()
        ident = f"{source_id}:{counter}:{op}"
        counter += 1

        def point():
            v = np.asarray(scan.numbers(2))
            return current + v if relative else v

        if op == "M":
            target = point()
            end_path()
            current = target
            first = current.copy()
            command = "l" if relative else "L"
        elif first is None:
            raise AnalyticImportError("SVG path must begin with a moveto")
        elif op == "Z":
            end_path()
            current = first.copy()
            command = None
        elif op in ("L", "H", "V"):
            if op == "L":
                target = point()
            else:
                target = current.copy()
                i = 0 if op == "H" else 1
                target[i] = scan.number() + (current[i] if relative else 0)
            if not np.array_equal(current, target):
                current_path.append(_line(current, target, ident))
            current = target
        elif op in ("C", "S", "Q", "T"):
            if op in ("C", "Q"):
                c1 = point()
            else:
                family = ("C", "S") if op == "S" else ("Q", "T")
                c1 = 2 * current - last_control if last_op in family else current.copy()
            controls = [c1, point()] if op in ("C", "S") else [c1]
            target = point()
            control_points = (current, *controls, target)
            if any(not np.array_equal(current, p) for p in control_points[1:]):
                current_path.append(Primitive("bezier", tuple(map(_xy, control_points)), ident))
            current, last_control = target, controls[-1]
        elif op == "A":
            rx, ry, phi = scan.numbers(3)
            large, forward = scan.flag(), scan.flag()
            target = point()
            primitive = _endpoint_arc(current, target, rx, ry, phi, large, forward, ident)
            if primitive is not None:
                current_path.append(primitive)
            current = target
        else:
            raise AnalyticImportError(f"unsupported SVG path command {command}")
        last_op = op
    end_path()
    return paths


def _svg_number(element, name, default=0.0):
    value = element.attrib.get(name)
    if value is None:
        return default
    value = value.strip()
    if value.endswith("px"):
        value = value[:-2]
    return _finite_scalar(value, f"SVG {name} (absolute user units)")


def _svg_shape(element, tag, source_id):
    num = lambda name, default=0.0: _svg_number(element, name, default)
    if tag in ("circle", "ellipse"):
        rx, ry = (num("r"), num("r")) if tag == "circle" else (num("rx"), num("ry"))
        if min(rx, ry) <= 0:
            raise AnalyticImportError(f"SVG {tag} radii must be positive")
        return [(_arc((num("cx"), num("cy")), rx, ry, 0, 0, TAU, source_id),)]
    if tag == "rect":
        x, y, w, h = (num(name) for name in ("x", "y", "width", "height"))
        if min(w, h) <= 0:
            raise AnalyticImportError("SVG rect must have positive dimensions")
        rx, ry = num("rx", None), num("ry", None)
        if rx is None:
            rx = ry or 0
        if ry is None:
            ry = rx
        if min(rx, ry) < 0:
            raise AnalyticImportError("rounded SVG rect radii must be nonnegative")
        rx, ry = min(rx, w / 2), min(ry, h / 2)
        if rx == 0 or ry == 0:
            return [_vertices([(x, y), (x+w, y), (x+w, y+h), (x, y+h)], source_id)]
        edges = [
            ((x+rx, y), (x+w-rx, y), (x+w-rx, y+ry), -math.pi/2),
            ((x+w, y+ry), (x+w, y+h-ry), (x+w-rx, y+h-ry), 0),
            ((x+w-rx, y+h), (x+rx, y+h), (x+rx, y+h-ry), math.pi/2),
            ((x, y+h-ry), (x, y+ry), (x+rx, y+ry), math.pi),
        ]
        primitives = []
        for i, (a, b, center, start) in enumerate(edges):
            if a != b:
                primitives.append(_line(a, b, f"{source_id}:{i}:line"))
            primitives.append(_arc(center, rx, ry, 0, start, math.pi/2, f"{source_id}:{i}:arc"))
        return [tuple(primitives)]
    if tag in ("polygon", "polyline"):
        values = _SVGScanner(element.attrib.get("points")).until_end()
        if len(values) < 6 or len(values) % 2:
            raise AnalyticImportError(f"SVG {tag} points must contain at least three coordinate pairs")
        return [_vertices(np.asarray(values).reshape(-1, 2), source_id)]
    if tag == "path":
        return _svg_path(element.attrib.get("d"), source_id)
    return []


def _ring_polygon(ring):
    """A high-resolution proxy used only for source component and fill classification."""
    points = []
    for p in ring:
        if p.kind == "polyline_fallback":
            points.extend(p.data[:-1])
        else:
            n = {"line": 1, "bezier": 128, "elliptic_arc": 768, "circular_arc": 768}[p.kind]
            points.extend(np.asarray(p.points(np.linspace(0, 1, n, endpoint=False)), dtype=float))
    points = np.asarray(points)
    if len(points) < 3:
        raise AnalyticImportError("filled contour has fewer than three distinct points")
    area = float(np.sum(points[:, 0] * np.roll(points[:, 1], -1)
                        - points[:, 1] * np.roll(points[:, 0], -1)))
    polygon = Polygon(points)
    if not polygon.is_valid or polygon.is_empty or polygon.area <= 0 or area == 0:
        raise AnalyticImportError("filled contour self-intersects or has zero area")
    return polygon, int(math.copysign(1, area))


def _fill_components(rings, rule):
    entries = [_ring_polygon(ring) for ring in rings]
    polys, signs = zip(*entries)
    parents = []
    for i, polygon in enumerate(polys):
        enclosing = []
        for j, other in enumerate(polys):
            if j == i:
                continue
            if polygon.boundary.intersects(other.boundary):
                raise AnalyticImportError("touching or intersecting source contours need Boolean trimming")
            if other.contains(polygon):
                enclosing.append(j)
        parents.append(min(enclosing, key=lambda j: polys[j].area) if enclosing else None)
    selected = {}
    for i in sorted(range(len(rings)), key=lambda j: -polys[j].area):
        ancestor = parents[i]
        depth, winding = 0, 0
        while ancestor is not None:
            depth += 1
            winding += signs[ancestor]
            ancestor = parents[ancestor]
        before, after = (depth % 2, (depth + 1) % 2) if rule == "evenodd" else (winding, winding + signs[i])
        if not before and after:
            selected[i] = []
        elif before and not after:
            shell = parents[i]
            while shell not in selected:
                if shell is None:
                    raise AnalyticImportError("unmatched hole in filled contour")
                shell = parents[shell]
            selected[shell].append(i)
    result = []
    for shell, holes in selected.items():
        material = Polygon(polys[shell].exterior.coords, [polys[i].exterior.coords for i in holes])
        if not material.is_valid:
            raise AnalyticImportError("source hole structure is not a valid polygon")
        result.append((material, (rings[shell], *(rings[i] for i in holes))))
    return result


def _choose_component(components, component_index):
    if not components:
        raise AnalyticImportError("source has no filled material component")
    # Stable match when areas are equal retains source order.
    ordered = sorted(components, key=lambda x: -x[0].area)
    if len(ordered) > 1 and component_index is None:
        raise AnalyticImportError(f"source has {len(ordered)} separate material components; choose component_index")
    index = 0 if component_index is None else component_index
    if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(ordered):
        raise AnalyticImportError(f"component_index must be in [0, {len(ordered)})")
    return Region(tuple(ordered[index][1])), {
        "material_component_count": len(ordered),
        "component_index": index,
        "component_areas_in_source_units": [float(p.area) for p, _ in ordered],
    }


def _svg_text(element, style, name, inherited):
    return style.get(name, element.attrib.get(name, inherited)).strip().lower()


def _import_svg(raw, component_index):
    if re.search(rb"<!\s*(doctype|entity)", raw, flags=re.IGNORECASE):
        raise AnalyticImportError("SVG DTD and entity declarations are unsupported")
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise AnalyticImportError(f"invalid SVG: {exc}") from exc
    if root.tag.rsplit("}", 1)[-1] != "svg":
        raise AnalyticImportError("SVG root element is missing")
    if root.attrib.get("preserveAspectRatio", "").strip().startswith("none"):
        raise AnalyticImportError("bake nonuniform SVG viewBox mapping into a transform before import")
    filled = []
    rules = set()

    def visit(element, inherited, properties, source_id, root_element=False):
        tag = element.tag.rsplit("}", 1)[-1]
        if tag in ("title", "desc", "metadata", "defs"):
            return
        if tag == "svg" and not root_element:
            raise AnalyticImportError("nested SVG viewports must be flattened before import")
        style = {}
        for entry in element.attrib.get("style", "").split(";"):
            if entry.strip():
                name, colon, value = entry.partition(":")
                if not colon or "!important" in value:
                    raise AnalyticImportError("unsupported SVG inline style declaration")
                style[name.strip()] = value.strip()
        key = lambda name, default: _svg_text(element, style, name, default)
        if key("display", "") == "none" or key("opacity", "") in ("0", "0.0", "0%"):
            return
        updated = {name: value if (declared := key(name, value)) == "inherit" else declared
                   for name, value in properties.items()}
        fill, fill_rule = updated["fill"], updated["fill-rule"]
        if fill_rule not in ("evenodd", "nonzero"):
            raise AnalyticImportError(f"unsupported SVG fill-rule {fill_rule}")
        if any(key(prop, "none") != "none" for prop in ("clip-path", "mask", "filter")):
            raise AnalyticImportError("bake SVG clipping, masking or filters into contours before import")
        if "transform" in style:
            raise AnalyticImportError("SVG CSS transforms must be converted to transform attributes")
        if "class" in element.attrib:
            raise AnalyticImportError("SVG stylesheets must be resolved to inline or presentation attributes")
        matrix = inherited @ _transform(element.attrib.get("transform"))
        if tag not in ("svg", "g", "circle", "ellipse", "rect", "polygon", "polyline", "line", "path"):
            raise AnalyticImportError(f"unsupported SVG element <{tag}>; convert it to filled contours")
        if tag not in ("svg", "g"):
            hidden = updated["visibility"] in ("hidden", "collapse")
            if (not hidden and updated["stroke"] not in ("none", "transparent") and
                    updated["stroke-opacity"] not in ("0", "0.0", "0%")):
                raise AnalyticImportError("convert SVG strokes to filled outlines before import")
            if (not hidden and fill not in ("none", "transparent") and tag != "line" and
                    updated["fill-opacity"] not in ("0", "0.0", "0%")):
                if fill.startswith("url("):
                    raise AnalyticImportError("SVG fill paint servers must be resolved before import")
                source = f"{source_id}:{element.attrib.get('id', tag)}"
                curves = _svg_shape(element, tag, source)
                if curves:
                    rings = [tuple(_apply_transform(p, matrix) for p in ring) for ring in curves]
                    filled.extend(_fill_components(rings, fill_rule))
                    rules.add(fill_rule)
        for i, child in enumerate(element):
            visit(child, matrix, updated, f"{source_id}/{i}")
    defaults = {"fill": "black", "fill-rule": "nonzero", "visibility": "visible",
                "stroke": "none", "stroke-opacity": "1", "fill-opacity": "1"}
    visit(root, _SVG_Y_UP, defaults, "svg", root_element=True)

    # A completely painted-over material component contributes no boundary.
    # For partial overlaps, the resulting boundary would require exact Boolean trimming.
    kept = []
    for i, (polygon, rings) in enumerate(filled):
        redundant = False
        for j, (other, _) in enumerate(filled):
            if j == i:
                continue
            if other.covers(polygon):
                if (not polygon.covers(other)) or j < i:
                    redundant = True
                    break
            elif not polygon.covers(other) and polygon.intersects(other):
                raise AnalyticImportError("overlapping filled SVG elements need Boolean trimming before import")
        if not redundant:
            kept.append((polygon, rings))
    region, report = _choose_component(kept, component_index)
    report["fill_rules"] = sorted(rules)
    return region, report


def _import_font(raw, character, component_index):
    from fontTools.pens.basePen import BasePen
    from fontTools.ttLib import TTFont
    from io import BytesIO

    if not isinstance(character, str) or len(character) != 1:
        raise AnalyticImportError("font import requires one Unicode character")

    class Pens(BasePen):
        def __init__(self, glyph_set):
            super().__init__(glyph_set)
            self.rings, self.path = [], []
            self.previous, self.first = None, None

        def _id(self):
            return f"{glyph_name}:{len(self.rings)}:{len(self.path)}"

        def _moveTo(self, pt):
            self.previous = self.first = pt

        def _lineTo(self, pt):
            if pt != self.previous:
                self.path.append(_line(self.previous, pt, self._id()))
            self.previous = pt

        def _qCurveToOne(self, p1, p2):
            self.path.append(Primitive("bezier", tuple(map(_xy, (self.previous, p1, p2))), self._id()))
            self.previous = p2

        def _curveToOne(self, p1, p2, p3):
            self.path.append(Primitive("bezier", tuple(map(_xy, (self.previous, p1, p2, p3))), self._id()))
            self.previous = p3

        def _closePath(self):
            if self.path:
                self._lineTo(self.first)
                self.rings.append(tuple(self.path))
            self.path = []

        def _endPath(self):
            raise AnalyticImportError("font contains an open material outline")

    with TTFont(BytesIO(raw)) as font:
        glyph_name = font.getBestCmap().get(ord(character))
        if glyph_name is None:
            raise AnalyticImportError(f"font has no glyph for {character!r}")
        glyphs = font.getGlyphSet()
        pen = Pens(glyphs)
        glyphs[glyph_name].draw(pen)
    if not pen.rings:
        raise AnalyticImportError("glyph has no closed material outlines")
    region, report = _choose_component(_fill_components(pen.rings, "nonzero"), component_index)
    report.update(character=character, glyph_name=glyph_name, fill_rules=["nonzero"])
    return region, report


def _circle_fit(points):
    """Recover a complete, well-resolved circle only when all contour pixels are close."""
    if len(points) < 20:
        return None
    center0 = np.mean(points, axis=0)
    shifted = points - center0
    q = np.einsum("ij,ij->i", shifted, shifted)
    params, _, rank, _ = np.linalg.lstsq(np.column_stack([2 * shifted, np.ones(len(points))]), q, rcond=None)
    radius2 = float(params[2] + params[:2] @ params[:2])
    if rank != 3 or radius2 <= 0:
        return None
    radius = math.sqrt(radius2)
    center = center0 + params[:2]
    delta = points - center
    residual = np.abs(np.linalg.norm(delta, axis=1) - radius)
    a = np.unwrap(np.arctan2(delta[:, 1], delta[:, 0]))
    intervals = np.diff(np.r_[a, a[0] + math.copysign(TAU, a[-1] - a[0])])
    sweep = math.copysign(TAU, a[-1] - a[0])
    if (radius < 12 or residual.max() > 1.05 or
            np.sqrt(np.mean(residual**2)) > 0.55 or
            np.any(intervals * sweep <= 0) or np.max(abs(intervals)) > math.pi/7):
        return None
    return center, radius, float(a[0]), sweep, {
        "max_radial_error_px": float(residual.max()),
        "rms_radial_error_px": float(np.sqrt(np.mean(residual**2))),
    }


def _fit_span(points, source_id):
    """Fit a line or endpoint-constrained arc so consecutive fits join exactly."""
    chord = points[-1] - points[0]
    length = np.linalg.norm(chord)
    if length < 1e-6:
        return None
    unit = chord / length
    normal = np.array([-unit[1], unit[0]])
    midpoint = (points[0] + points[-1]) / 2
    offset = points - midpoint
    lateral = offset @ normal
    along = offset @ unit
    if (length >= 6 and np.max(np.abs(lateral)) <= .85
            and np.all(np.diff(along) >= -1e-8)):
        return _line(points[0], points[-1], source_id), float(np.max(np.abs(lateral)))
    if len(points) < 18 or np.max(abs(lateral)) < 2.:
        return None
    # The center lies on the perpendicular bisector. Fit the remaining scalar
    # using all original pixels, then check geometric residual and orientation.
    distance = (lateral @ (np.sum(offset ** 2, axis=1) - length ** 2 / 4)
                / (2 * (lateral @ lateral)))
    center = midpoint + distance * normal
    radius = math.hypot(length / 2, distance)
    delta = points - center
    residual = np.linalg.norm(delta, axis=1) - radius
    angles = np.unwrap(np.arctan2(delta[:, 1], delta[:, 0]))
    sweep = float(angles[-1] - angles[0])
    if (radius < 8 or np.max(abs(residual)) > 1.05 or np.mean(residual**2) > .55**2
            or not math.pi / 6 <= abs(sweep) < TAU
            or np.any(np.diff(angles) * sweep <= 0)):
        return None
    return (_arc(center, radius, radius, 0., angles[0], sweep, source_id),
            float(np.max(np.abs(residual))))


def _fit_raster_spans(points, index):
    """Split at large deviations, merge neighboring fits and retain uncertain spans."""
    if len(points) < 18:
        return None
    # Two approximately diametric points seed the split, including on closed
    # rings with no corner. A cyclic merge removes seams in smooth features.
    pivot = int(np.argmax(np.sum((points - points[0]) ** 2, axis=1)))
    mid = len(points)
    cycle = np.vstack((points, points, points[0]))
    spans = []

    def fit(i, j):
        return _fit_span(cycle[i:j+1], f"raster:{index}:{i % mid}:{j % mid}")

    def split(i, j, depth):
        span = fit(i, j)
        if span is not None or j - i <= 10 or depth >= 20:
            spans.append((i, j, span))
            return
        part = cycle[i:j+1]
        chord = part[-1] - part[0]
        normal = np.array([-chord[1], chord[0]])
        deviation = np.abs((part - part[0]) @ normal)
        k = i + 1 + int(np.argmax(deviation[1:-1]))
        split(i, k, depth + 1)
        split(k, j, depth + 1)

    split(0, pivot, 0)
    split(pivot, mid, 0)
    while len(spans) > 2:
        changed = False
        merged = []
        for i, j, span in spans:
            combined = fit(merged[-1][0], j) if merged else None
            if combined is not None:
                merged[-1] = (merged[-1][0], j, combined)
                changed = True
            else:
                merged.append((i, j, span))
        if len(merged) > 2:
            combined = fit(merged[-1][0], merged[0][1] + mid)
            if combined is not None:
                merged[-1] = (merged[-1][0], merged[0][1] + mid, combined)
                merged.pop(0)
                changed = True
        spans = merged
        if not changed:
            break
    # Only use an inferred segmentation when there is enough evidence.
    if not any(s is not None for _, _, s in spans):
        return None
    segments, stats = [], []
    for i, j, result in spans:
        if result is None:
            primitive = Primitive("polyline_fallback", tuple(map(_xy, cycle[i:j+1])),
                                  f"raster:{index}:{i % mid}:{j % mid}")
            error = None
        else:
            primitive, error = result
        segments.append(primitive)
        stats.append(dict(kind=primitive.kind, start=i % mid, end=j % mid, max_error_px=error))
    return tuple(segments), dict(kind="segmented", ring_contour=index, spans=stats,
                                 curve_semantics_uncertain=True)


def _raster_represent(contours, rings, indexes):
    selected = []
    diagnostics = []
    for index in indexes:
        points = contours[index]
        fit = _circle_fit(points)
        if fit is None:
            recovered = _fit_raster_spans(points, index)
            if recovered is None:
                path = rings[index]
                details = {"ring_contour": index, "kind": "polyline_fallback",
                           "curve_semantics_uncertain": True}
            else:
                path, details = recovered
        else:
            center, radius, start, sweep, details = fit
            path = (_arc(center, radius, radius, 0., start, sweep, f"raster:{index}"),)
            details.update(ring_contour=index, kind="circle_fit", curve_semantics_uncertain=True)
        selected.append(path)
        diagnostics.append(details)
    try:
        fitted = [_ring_polygon(p)[0] for p in selected]
        fitted_region = Polygon(fitted[0].exterior.coords, [p.exterior.coords for p in fitted[1:]])
        ok = fitted_region.is_valid and all(fitted[0].contains_properly(hole) for hole in fitted[1:])
    except AnalyticImportError:
        ok = False
    if not ok:
        # A valid fit may still alter very thin material bridges or hole containment.
        return tuple(rings[i] for i in indexes), [
            {"ring_contour": i, "kind": "polyline_fallback", "curve_semantics_uncertain": True,
             "reason": "recovered primitives would alter topology"} for i in indexes
        ]
    return tuple(selected), diagnostics


def _import_raster(raw, component_index):
    import cv2

    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise AnalyticImportError("image could not be decoded")
    original_dtype = str(image.dtype)
    if image.dtype != np.uint8:
        if image.dtype == np.uint16:
            image = np.rint(image.astype(float) / 257).astype(np.uint8)
        else:
            raise AnalyticImportError("raster bit depth is unsupported")
    if image.ndim == 3 and image.shape[2] == 4 and np.any(image[:, :, 3] < 255):
        alpha = image[:, :, 3]
        threshold = 127.0
        mask = ((alpha > threshold) * 255).astype(np.uint8)
        foreground = "alpha"
    else:
        gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        threshold, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        border = np.concatenate([mask[0, :], mask[-1, :], mask[1:-1, 0], mask[1:-1, -1]])
        if np.count_nonzero(border) > len(border) / 2:
            mask = 255 - mask
            foreground = "dark_otsu"
        else:
            foreground = "bright_otsu"
    contours, tree = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    if tree is None:
        raise AnalyticImportError("image has no filled contour")
    curve_points, fallback, polygons = [], [], []
    for i, contour in enumerate(contours):
        p = contour.reshape(-1, 2).astype(float)
        p[:, 1] = (mask.shape[0] - 1) - p[:, 1]
        if len(p) < 3 or abs(cv2.contourArea(contour)) == 0:
            # No analytic boundary can be assigned to zero-area image fragments.
            raise AnalyticImportError("raster contains a zero-area contour; clean or crop the source")
        curve_points.append(p)
        fallback.append((Primitive("polyline_fallback", tuple(map(_xy, np.vstack((p, p[0])))),
                                   f"raster:{i}"),))
        polygons.append(_ring_polygon(fallback[-1])[0])
    components, details = [], []
    for i, parent in enumerate(tree[0, :, 3]):
        depth = 0
        while parent != -1:
            depth += 1
            parent = tree[0, parent, 3]
        if depth % 2:
            continue
        holes = [j for j, p in enumerate(tree[0, :, 3]) if p == i]
        original = Polygon(polygons[i].exterior.coords, [polygons[j].exterior.coords for j in holes])
        if not original.is_valid:
            raise AnalyticImportError("raster contour topology is invalid")
        selected, diagnostic = _raster_represent(curve_points, fallback, [i, *holes])
        components.append((original, selected))
        details.append(diagnostic)
    region, report = _choose_component(components, component_index)
    details_by_area = [entry for _, entry in sorted(zip(components, details), key=lambda pair: -pair[0][0].area)]
    report.update(
        threshold=float(threshold), foreground_rule=foreground, image_shape=list(image.shape),
        original_dtype=original_dtype, morphology=[],
        contour_fits=details_by_area[report["component_index"]],
        curve_semantics_uncertain=True,
    )
    return region, report


def _tuples(value):
    return tuple(_tuples(v) for v in value) if isinstance(value, (tuple, list)) else value


def _import_json(raw, component_index):
    try:
        content = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AnalyticImportError("invalid geometry JSON") from exc
    if not isinstance(content, dict):
        raise AnalyticImportError("geometry JSON must be an object")
    if component_index not in (None, 0) or isinstance(component_index, bool):
        raise AnalyticImportError("vertex or analytic JSON has one declared component")
    if "rings" in content and "outer" in content:
        raise AnalyticImportError("declare either analytic rings or polygon vertices")
    if "rings" in content:
        try:
            rings = tuple(tuple(Primitive(p["kind"], _tuples(p["data"]),
                                          p.get("source_id", f"json:{ri}:{pi}")) for pi, p in enumerate(ring))
                          for ri, ring in enumerate(content["rings"]))
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise AnalyticImportError("invalid analytic JSON rings") from exc
        return Region(rings), {"source_declares_analytic_geometry": True, "name": content.get("name")}
    if "outer" not in content:
        raise AnalyticImportError("vertex JSON must declare an outer ring")
    rings = tuple(_vertices(path, f"json:{i}") for i, path in
                  enumerate([content["outer"], *content.get("holes", [])]))
    return Region(rings), {"source_declares_analytic_geometry": False, "name": content.get("name")}


def import_source(path, *, character=None, component_index=None):
    """Load a native geometry source, returning a Region and provenance.

    JSON and font coordinates are y-up and retain their source units. SVG and
    raster coordinates are reflected to y-up before normalization. Component
    choices are sorted by descending material area, with source order for ties.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    raw = path.read_bytes()
    if character is not None and suffix not in (".ttf", ".otf"):
        raise AnalyticImportError("character selection applies to fonts only")
    if suffix == ".json":
        region, report = _import_json(raw, component_index)
    elif suffix == ".svg":
        region, report = _import_svg(raw, component_index)
    elif suffix in (".ttf", ".otf"):
        region, report = _import_font(raw, character, component_index)
    elif suffix in (".png", ".jpeg", ".jpg"):
        region, report = _import_raster(raw, component_index)
    else:
        raise AnalyticImportError(f"unsupported analytic geometry input extension {suffix}")
    return region, dict(
        source_format=suffix[1:], source_file=path.name,
        source_sha256=hashlib.sha256(raw).hexdigest(), importer_version=IMPORT_VERSION,
        source_coordinate_convention="y_up", **report,
    )
