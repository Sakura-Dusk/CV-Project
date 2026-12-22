"""Versioned analytic boundaries, contact samples, and an independent Pymunk mesh."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.polynomial import Polynomial
from numpy.polynomial.legendre import leggauss
import shapely
from shapely.geometry import Polygon
from shapely.validation import explain_validity

from .flow_contact_pushany_geometry import _decompose, _pack


SCHEMA_VERSION = 4
SAMPLING_VERSION = "analytic_arclength_corner_v1"
MESH_VERSION = "analytic_chord_partition_v1"
_TAU = 2 * math.pi
_QX, _QW = leggauss(16)
_Q8X, _Q8W = leggauss(8)


def _nested(value):
    return tuple(_nested(v) for v in value) if isinstance(value, (list, tuple, np.ndarray)) else float(value)


def _xy(value):
    point = np.asarray(value, dtype=float)
    if point.shape != (2,) or not np.isfinite(point).all():
        raise ValueError("Expected a finite 2D point")
    return point


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _norm(a):
    return np.linalg.norm(a, axis=-1)


def _rotate(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array(((c, -s), (s, c)))


def _poly_coefficients(points):
    degree = len(points) - 1
    return np.array([math.comb(degree, i) * np.diff(points, n=i, axis=0)[0]
                     for i in range(degree + 1)])


def _spline(coeff, t):
    return np.polynomial.polynomial.polyval(t, coeff).T


def _split_bezier(points, t=0.5):
    levels = [points]
    while len(levels[-1]) > 1:
        levels.append((1 - t) * levels[-1][:-1] + t * levels[-1][1:])
    return np.array([row[0] for row in levels]), np.array([row[-1] for row in levels[::-1]])


@dataclass(frozen=True)
class Primitive:
    kind: str
    data: tuple
    source_id: str = ""

    def __post_init__(self):
        object.__setattr__(self, "data", _nested(self.data))
        if not isinstance(self.source_id, str):
            raise ValueError("source_id must be a string")
        d = self.data
        if self.kind in ("line", "bezier", "polyline_fallback"):
            points = np.asarray(d, dtype=float)
            if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 2
                    or not np.isfinite(points).all()
                    or (self.kind == "line" and len(points) != 2)
                    or (self.kind == "bezier" and len(points) not in (3, 4))):
                raise ValueError(f"Invalid {self.kind} control points")
            steps = _norm(np.diff(points, axis=0))
            if not steps.any() or (self.kind != "bezier" and np.any(steps == 0)):
                raise ValueError(f"Degenerate {self.kind}")
        elif self.kind in ("circular_arc", "elliptic_arc"):
            if len(d) != (4 if self.kind == "circular_arc" else 5):
                raise ValueError(f"Invalid {self.kind} parameter count")
            _xy(d[0])
            distances = (d[1],) if self.kind == "circular_arc" else _xy(d[1])
            if (not np.isfinite(distances).all() or min(distances) <= 0
                    or not np.isfinite(d[2:]).all() or not 0 < abs(d[-1]) <= _TAU + 1e-12):
                raise ValueError(f"Invalid {self.kind} radius or sweep")
        else:
            raise ValueError(f"Unknown analytic primitive {self.kind!r}")

    def _ellipse(self):
        if self.kind == "circular_arc":
            center, radius, start, sweep = self.data
            return np.asarray(center), np.eye(2) * radius, start, sweep
        center, radii, rotation, start, sweep = self.data
        return np.asarray(center), _rotate(rotation) @ np.diag(radii), start, sweep

    def _polyline(self):
        pts = np.asarray(self.data, dtype=float)
        lengths = np.r_[0., _norm(np.diff(pts, axis=0)).cumsum()]
        return pts, lengths / lengths[-1], lengths[-1]

    def points(self, t):
        t = np.asarray(t, dtype=float)
        if self.kind == "line":
            a, b = np.asarray(self.data)
            return a + t[..., None] * (b - a)
        if self.kind == "bezier":
            controls = np.asarray(self.data)
            values = _spline(_poly_coefficients(controls - controls[0]), t.ravel())
            return (controls[0] + values).reshape(t.shape + (2,))
        if self.kind == "polyline_fallback":
            p, knots, _ = self._polyline()
            return np.stack([np.interp(t, knots, p[:, i]) for i in range(2)], axis=-1)
        center, matrix, start, sweep = self._ellipse()
        angle = start + sweep * t
        return center + np.stack((np.cos(angle), np.sin(angle)), axis=-1) @ matrix.T

    def derivative(self, t):
        t = np.asarray(t, dtype=float)
        if self.kind == "line":
            a, b = np.asarray(self.data)
            return np.broadcast_to(b - a, t.shape + (2,))
        if self.kind == "bezier":
            controls = np.asarray(self.data)
            coeff = _poly_coefficients(controls - controls[0])
            values = _spline(np.arange(1, len(coeff))[:, None] * coeff[1:], t.ravel())
            return values.reshape(t.shape + (2,))
        if self.kind == "polyline_fallback":
            p, knots, _ = self._polyline()
            i = np.clip(np.searchsorted(knots, t, side="right") - 1, 0, len(p) - 2)
            return (p[i + 1] - p[i]) / (knots[i + 1] - knots[i])[..., None]
        _, matrix, start, sweep = self._ellipse()
        angle = start + sweep * t
        return sweep * (np.stack((-np.sin(angle), np.cos(angle)), axis=-1) @ matrix.T)

    def second_derivative(self, t):
        t = np.asarray(t, dtype=float)
        if self.kind == "bezier":
            controls = np.asarray(self.data)
            coeff = _poly_coefficients(controls - controls[0])
            n = np.arange(2, len(coeff))
            return _spline((n * (n - 1))[:, None] * coeff[2:], t.ravel()).reshape(t.shape + (2,))
        if self.kind in ("circular_arc", "elliptic_arc"):
            _, matrix, start, sweep = self._ellipse()
            angle = start + sweep * t
            return -(sweep ** 2) * (np.stack((np.cos(angle), np.sin(angle)), axis=-1) @ matrix.T)
        return np.zeros(t.shape + (2,))

    def tangent(self, t):
        deriv = np.array(self.derivative(t))
        magnitude = _norm(deriv)
        control_scale = (max(_norm(np.diff(self.data, axis=0))) if self.kind == "bezier" else 0)
        if t in (0, 1) and self.kind == "bezier" and magnitude <= 1e-12 * control_scale:
            points = np.asarray(self.data)
            differences = points[1:] - points[0] if t == 0 else points[-1] - points[-2::-1]
            deriv = next(v for v in differences if _norm(v) > 0)
            magnitude = _norm(deriv)
        if magnitude == 0 or not np.isfinite(magnitude):
            raise ValueError("Undefined tangent inside a primitive")
        return deriv / magnitude

    def extrema(self):
        t = [0., 1.]
        if self.kind == "polyline_fallback":
            return np.asarray(self.data)
        if self.kind == "bezier":
            controls = np.asarray(self.data)
            for c in _poly_coefficients(controls - controls[0]).T:
                t.extend(float(z.real) for z in Polynomial(c).deriv().roots()
                         if abs(z.imag) < 1e-10 and 0 < z.real < 1)
        elif self.kind in ("circular_arc", "elliptic_arc"):
            _, matrix, start, sweep = self._ellipse()
            start = math.remainder(start, _TAU)
            for row in matrix:
                phase = math.atan2(row[1], row[0])
                t.extend(q for k in range(-5, 6)
                         if 0 < (q := (phase + k * math.pi - start) / sweep) < 1)
        return self.points(np.asarray(t))

    def transformed(self, center, scale):
        center = _xy(center)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Geometry scale must be positive")
        d = self.data
        if self.kind in ("line", "bezier", "polyline_fallback"):
            return Primitive(self.kind, (np.asarray(d) - center) * scale, self.source_id)
        radii = d[1] * scale if self.kind == "circular_arc" else np.asarray(d[1]) * scale
        return Primitive(self.kind, ((np.asarray(d[0]) - center) * scale, radii, *d[2:]), self.source_id)

    def reversed(self):
        if self.kind in ("line", "bezier", "polyline_fallback"):
            return Primitive(self.kind, self.data[::-1], self.source_id)
        d = self.data
        return Primitive(self.kind, (*d[:-2], math.remainder(d[-2] + d[-1], _TAU), -d[-1]), self.source_id)


@dataclass(frozen=True)
class Region:
    rings: tuple[tuple[Primitive, ...], ...]

    def __post_init__(self):
        rings = tuple(tuple(ring) for ring in self.rings)
        if not rings or any(not ring or any(not isinstance(p, Primitive) for p in ring) for ring in rings):
            raise ValueError("A region needs one outer ring and nonempty primitive lists")
        object.__setattr__(self, "rings", rings)

    def transformed(self, center, scale):
        return Region(tuple(tuple(p.transformed(center, scale) for p in ring) for ring in self.rings))


@dataclass(frozen=True)
class AnalyticConfig:
    length_scale: float = 120 * math.sqrt(2)
    mass: float = 1.
    mesh_error: float = .05
    mesh_angle_degrees: float = 8.
    reference_error: float = .004
    corner_degrees: float = 30.
    direction_step_degrees: float = 30.
    n_base: int = 256
    min_ring_samples: int = 4
    min_feature_width: float = .5
    pusher_radius: float = 15.
    precontact_gap: float = 2.
    decomposition_tolerance: float = 1e-8
    max_mesh_vertices: int = 16384

    def __post_init__(self):
        for key, value in asdict(self).items():
            if isinstance(value, bool) or not np.isfinite(value) or value <= 0:
                raise ValueError(f"{key} must be positive and finite")
        for name in ("n_base", "min_ring_samples", "max_mesh_vertices"):
            if type(getattr(self, name)) is not int:
                raise ValueError(f"{name} must be an integer")
        if self.n_base != 256 or not 1 <= self.min_ring_samples <= 256:
            raise ValueError("The v4 sampling contract has 256 base rows")
        if not 0 < self.mesh_angle_degrees <= 45 or not 0 < self.corner_degrees < 180:
            raise ValueError("Invalid mesh or corner angle threshold")
        if not 0 < self.direction_step_degrees < 180:
            raise ValueError("Invalid direction angle step")


GeometryConfig = AnalyticConfig


def _regularize_join_geometry(region):
    for ring in region.rings:
        for previous, p in zip(ring[-1:] + ring[:-1], ring):
            if _norm(previous.points(1) - p.points(0)) > 1e-7:
                raise ValueError(f"Open analytic ring at {p.source_id!r}")
            if p.kind != "bezier":
                continue
            controls = np.asarray(p.data)
            coeff = _poly_coefficients(controls - controls[0])
            axes = [Polynomial(c).deriv() for c in coeff.T]
            roots = max(axes, key=lambda q: np.linalg.norm(q.coef)).roots()
            scale = max(_norm(np.diff(controls, axis=0)))
            if any(abs(z.imag) < 1e-9 and 1e-9 < z.real < 1 - 1e-9
                   and _norm(p.derivative(z.real)) <= 1e-9 * scale for z in roots):
                raise ValueError(f"Interior Bezier derivative vanishes at {p.source_id!r}; split at the singularity")


def _green_ring(ring):
    """Return signed area, two first moments and polar area moment."""
    total = np.zeros(4)
    for p in ring:
        if p.kind == "polyline_fallback":
            fragments = [Primitive("line", (a, b)) for a, b in zip(p.data, p.data[1:])]
            total += _green_ring(fragments)
            continue
        count = max(1, math.ceil(abs(p.data[-1]) / (math.pi / 2))) if "arc" in p.kind else 1
        t = (np.arange(count)[:, None] + (_QX + 1) / 2) / count
        x, y = np.moveaxis(p.points(t), -1, 0)
        dx, dy = np.moveaxis(p.derivative(t), -1, 0)
        rows = np.stack(((x * dy - y * dx) / 2, x*x*dy/2, -y*y*dx/2, (x**3*dy - y**3*dx)/3))
        total += (rows @ _QW).sum(axis=1) / (2 * count)
    return total


def _signed_region(region):
    output = []
    for i, ring in enumerate(region.rings):
        area = _green_ring(ring)[0]
        if not np.isfinite(area) or abs(area) < 1e-12:
            raise ValueError(f"No finite nonzero area in ring {i}")
        output.append(ring if (area > 0) == (i == 0) else tuple(p.reversed() for p in ring[::-1]))
    return Region(tuple(output))


def _beam_distance(controls, a, b):
    chord = b - a
    d2 = float(chord @ chord)
    if d2 <= 1e-28:
        return float(np.max(_norm(controls - a), initial=0.))
    fractions = np.clip((controls - a) @ chord / d2, 0., 1.)
    return float(np.max(_norm(controls - a - fractions[:, None] * chord), initial=0.))


def _accepted_directions(vectors, chord, angle_limit):
    magnitude = _norm(chord)
    if magnitude <= 1e-13:
        return False
    lengths = _norm(vectors)
    nonzero = lengths > max(1e-14, 1e-12 * magnitude)
    if not nonzero.any():
        return False
    vectors, lengths = vectors[nonzero], lengths[nonzero]
    return bool(np.all((vectors @ (chord / magnitude)) / lengths >= math.cos(angle_limit) - 1e-13))


def _segments(p, tol, angle_limit):
    """Yield chord endpoints and their parameter intervals in increasing order."""
    if p.kind == "line":
        yield p.points(0), p.points(1), 0., 1.
        return
    if p.kind == "polyline_fallback":
        points, knots, _ = p._polyline()
        yield from zip(points[:-1], points[1:], knots[:-1], knots[1:])
        return
    controls = np.asarray(p.data) if p.kind == "bezier" else None
    if controls is None:
        _, matrix, _, sweep = p._ellipse()
        radius_bound = float(np.linalg.norm(matrix, ord=2))

    def subdivide(a, b, depth, local_controls):
        u, v = p.points(a), p.points(b)
        chord = v - u
        if local_controls is not None:
            flat = _beam_distance(local_controls[1:-1], local_controls[0], local_controls[-1]) <= tol
            angle_ok = _accepted_directions(np.diff(local_controls, axis=0), chord, angle_limit)
        else:
            angle = abs(sweep) * (b - a)
            flat = angle <= math.pi and 2 * radius_bound * math.sin(angle / 4) ** 2 <= tol
            # For an ellipse over a half period, tangent directions turn monotonically.
            angle_ok = flat and _accepted_directions(p.derivative(np.array((a, b))), chord, angle_limit)
        if flat and angle_ok:
            yield u, v, a, b
            return
        if depth >= 24:
            raise ValueError(f"Mesh subdivision exceeded its precision budget at {p.source_id!r}")
        mid = (a + b) / 2
        left, right = _split_bezier(local_controls) if local_controls is not None else (None, None)
        yield from subdivide(a, mid, depth + 1, left)
        yield from subdivide(mid, b, depth + 1, right)

    yield from subdivide(0., 1., 0, controls)


def _mesh(region, tol, angle, vertex_limit):
    rings, spans = [], []
    n = 0
    for ring in region.rings:
        xy, ids = [], []
        for pid, p in enumerate(ring):
            for u, v, a, b in _segments(p, tol, angle):
                n += 1
                if n > vertex_limit:
                    raise ValueError("Analytic subdivision exceeded the mesh vertex budget")
                if _norm(v - u) <= 1e-12:
                    raise ValueError("Analytic subdivision produced a zero-length chord")
                xy.append(u)
                ids.append((pid, a, b))
        if len(xy) < 3:
            raise ValueError("A tessellated ring must contain at least three vertices")
        rings.append(np.asarray(xy))
        spans.append(np.asarray(ids))
    return tuple(rings), tuple(spans)


def _material_polygon(rings):
    poly = Polygon(rings[0], rings[1:])
    if poly.is_empty or not poly.is_valid or not np.isfinite(poly.area) or poly.area <= 0:
        raise ValueError(f"Invalid material topology: {explain_validity(poly)}")
    shell = Polygon(rings[0])
    holes = []
    for ring in rings[1:]:
        hole = Polygon(ring)
        if not shell.contains(hole) or shell.boundary.intersects(hole.boundary):
            raise ValueError("Hole must be strictly inside the outer material boundary")
        if any(hole.intersects(h) for h in holes):
            raise ValueError("Holes may not touch, overlap or nest")
        holes.append(hole)
    return poly


class _Arclength:
    def __init__(self, p):
        self.p = p
        self.exact = p.kind in ("line", "circular_arc", "polyline_fallback")
        if self.exact:
            self.knots = np.array((0., 1.))
            if p.kind == "line":
                length = float(_norm(p.points(1) - p.points(0)))
            elif p.kind == "circular_arc":
                length = p.data[1] * abs(p.data[-1])
            else:
                length = p._polyline()[2]
            self.cum = np.array((0., length))
        else:
            intervals = []

            def adaptive(a, b, depth):
                fine = float(self.integrate(a, b))
                coarse = float(self.integrate(a, b, _Q8X, _Q8W))
                if abs(fine - coarse) <= 1e-10 * max(1., fine):
                    intervals.append((b, fine))
                elif depth >= 20:
                    raise ValueError("Arclength integration failed to converge")
                else:
                    m = (a + b) / 2
                    adaptive(a, m, depth + 1)
                    adaptive(m, b, depth + 1)

            for a, b in zip(np.arange(8) / 8, np.arange(1, 9) / 8):
                adaptive(a, b, 0)
            self.knots = np.array([0., *(b for b, _ in intervals)])
            self.cum = np.r_[0., np.cumsum([ell for _, ell in intervals])]
        self.length = float(self.cum[-1])
        if not np.isfinite(self.length) or self.length <= 0:
            raise ValueError("A primitive must have finite positive arclength")

    def integrate(self, a, b, nodes=_QX, weights=_QW):
        lo, hi = np.asarray(a), np.asarray(b)
        t = (lo + hi)[..., None] / 2 + (hi - lo)[..., None] * nodes / 2
        return ((_norm(self.p.derivative(t)) @ weights) * (hi - lo)) / 2

    def parameter(self, s):
        s = np.clip(np.asarray(s, dtype=float), 0., self.length)
        if self.exact:
            return s / self.length
        idx = np.clip(np.searchsorted(self.cum, s, side="right") - 1, 0, len(self.cum) - 2)
        a, b = self.knots[idx], self.knots[idx + 1]
        base = a.copy()
        target = s - self.cum[idx]
        for _ in range(39):
            m = (a + b) / 2
            less = self.integrate(base, m) < target
            a, b = np.where(less, m, a), np.where(less, b, m)
        return np.where(s <= 0., 0., np.where(s >= self.length, 1., (a + b) / 2))


@dataclass(frozen=True)
class CandidateSet:
    points_local: np.ndarray
    normals_local: np.ndarray
    ring_id: np.ndarray
    primitive_id: np.ndarray
    arclength: np.ndarray
    parameter: np.ndarray
    parent_index: np.ndarray
    corner_id: np.ndarray
    direction_id: np.ndarray
    corner_type: np.ndarray
    candidate_mask: np.ndarray
    parent_points_local: np.ndarray

    @property
    def n_valid(self):
        return int(self.candidate_mask.sum())


def _signed_turn(a, b):
    return math.atan2(float(_cross(a, b)), float(a @ b))


def _directions_within(p, threshold):
    """Identify concentrated fallback turns if they persist across two scales."""
    if p.kind != "polyline_fallback":
        return
    points, knots, total = p._polyline()
    for j in range(1, len(points) - 1):
        before, after = points[j] - points[j - 1], points[j + 1] - points[j]
        a, b = before / _norm(before), after / _norm(after)
        turn = _signed_turn(a, b)
        if abs(turn) < threshold:
            continue
        step = max(_norm(before), _norm(after)) / total
        near, far = (knots[j] - 2 * step, knots[j] + 2 * step)
        if near < 0 or far > 1:
            continue
        left = points[j] - p.points(near)
        right = p.points(far) - points[j]
        if _norm(left) == 0 or _norm(right) == 0:
            continue
        la, rb = left / _norm(left), right / _norm(right)
        if abs(_signed_turn(a, la)) <= threshold / 4 and abs(_signed_turn(b, rb)) <= threshold / 4:
            yield float(knots[j]), a, b


def _allocate(count, minimum, lengths):
    qty = len(lengths)
    if qty * minimum > count:
        raise ValueError("Too many rings for the minimum per-ring candidate count")
    remaining = count
    active = np.ones(qty, dtype=bool)
    desired = np.zeros(qty)
    while np.any(active):
        ratio = remaining * lengths[active] / lengths[active].sum()
        reserve = ratio < minimum
        if not reserve.any():
            desired[active] = ratio
            break
        fixed = np.flatnonzero(active)[reserve]
        desired[fixed] = minimum
        active[fixed] = False
        remaining -= minimum * len(fixed)
    counts = np.floor(desired + 1e-12).astype(int)
    order = np.argsort(-(desired - counts), kind="stable")
    counts[order[:count - counts.sum()]] += 1
    return counts


def _sample(region, config):
    lens = [[_Arclength(p) for p in ring] for ring in region.rings]
    starts = [np.r_[0., np.cumsum([a.length for a in ring])] for ring in lens]
    counts = _allocate(config.n_base, config.min_ring_samples, np.array([s[-1] for s in starts]))
    threshold = math.radians(config.corner_degrees)
    corners = []
    rows = []
    parent_points = []
    stats = []

    def add(p, d, ring, pid, s, t, parent, corner=-1, direction=-1, kind="base"):
        rows.append((p, d, ring, pid, s, t, parent, corner, direction, kind, True))

    for rid, (ring, length, bounds, count) in enumerate(zip(region.rings, lens, starts, counts)):
        ring_corners = []
        fallback_knots = []
        for pid, (prev, p, arclength) in enumerate(zip(ring[-1:] + ring[:-1], ring, length)):
            a, b = prev.tangent(1.), p.tangent(0.)
            join = _signed_turn(a, b)
            if abs(join) + 1e-12 >= threshold:
                ring_corners.append((pid, bounds[pid], 0., a, join))
            for t, a, b in _directions_within(p, threshold):
                ring_corners.append((pid, bounds[pid] + t * arclength.length, t, a, _signed_turn(a, b)))
            if p.kind == "polyline_fallback":
                fallback_knots.extend(bounds[pid] + p._polyline()[1][1:-1] * arclength.length)
        corners.extend((rid, *c) for c in ring_corners)
        # Every join can have a vanishing derivative or an ambiguous normal,
        # even when its turn is too small to qualify for a direction fan.
        avoid = list(bounds[:-1]) + fallback_knots
        end = float(bounds[-1])
        for attempt in range(128):
            phase = .5 if not attempt else (attempt * .6180339887498949) % 1
            arc = (np.arange(count) + phase) * end / count
            if not avoid:
                break
            separation = np.abs(arc[:, None] - avoid)
            if np.min(np.minimum(separation, end - separation)) > end * 1e-11:
                break
        else:
            raise ValueError("Could not place the arclength grid away from undefined normals")
        pids = np.searchsorted(bounds[1:], arc, side="right")
        for pid in np.unique(pids):
            arcs = arc[pids == pid]
            ts = length[pid].parameter(arcs - bounds[pid])
            ps, ds = ring[pid].points(ts), ring[pid].derivative(ts)
            ds = ds / _norm(ds)[:, None]
            for p, d, s, t in zip(ps, ds, arcs, ts):
                parent = len(parent_points)
                parent_points.append(p)
                add(p, np.array([d[1], -d[0]]), rid, pid, s, t, parent)
        stats.append({"ring_id": rid, "arclength": end, "base_count": int(count),
                      "primitive_start_arclength": bounds[:-1].tolist(),
                      "primitive_end_arclength": bounds[1:].tolist(),
                      "join_signed_turn_degrees": [math.degrees(_signed_turn(prev.tangent(1.), p.tangent(0.)))
                                                   for prev, p in zip(ring[-1:] + ring[:-1], ring)]})
    for corner, (rid, pid, s, t, incoming, turn) in enumerate(corners):
        p = region.rings[rid][pid].points(t)
        parent = len(parent_points)
        parent_points.append(p)
        initial = np.array((incoming[1], -incoming[0]))
        steps = math.ceil(abs(turn) / math.radians(config.direction_step_degrees) - 1e-12)
        for di, angle in enumerate(np.linspace(0, turn, steps + 1)):
            add(p, _rotate(angle) @ initial, rid, pid, s, t, parent, corner, di,
                "convex" if turn > 0 else "concave")
    values = tuple(zip(*rows))
    dtypes = (float, float, np.int32, np.int32, float, float, np.int32, np.int32, np.int32, "U8", bool)
    arrays = [np.asarray(v, dtype=d) for v, d in zip(values, dtypes)]
    for a in (*arrays[:2], arrays[4], arrays[5]):
        if not np.isfinite(a).all():
            raise ValueError("Nonfinite analytic contact candidate")
    return CandidateSet(*arrays, np.asarray(parent_points)), stats, len(corners)


@dataclass(frozen=True)
class AnalyticAsset:
    config: AnalyticConfig
    source: Region
    semantic: Region
    rings: tuple[np.ndarray, ...]
    mesh_spans: tuple[np.ndarray, ...]
    convex_parts: tuple[np.ndarray, ...]
    polygon: Polygon
    reference_polygon: Polygon
    candidates: CandidateSet
    centroid_source: np.ndarray
    source_to_local_scale: float
    area: float
    moment: float
    geometry_hash: str
    mesh_hash: str
    sampling_hash: str
    report: dict

    @property
    def mass(self):
        return self.config.mass

    @property
    def points_local(self):
        return self.candidates.points_local

    @property
    def normals_local(self):
        return self.candidates.normals_local

    @property
    def candidate_mask(self):
        return self.candidates.candidate_mask

    @property
    def n_valid(self):
        return self.candidates.n_valid


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _digest(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _arrays_digest(arrays, info):
    digest = hashlib.sha256(_json(info).encode())
    for name, v in sorted(arrays.items()):
        a = np.asarray(v)
        digest.update(_json((name, a.shape, a.dtype.str)).encode())
        digest.update(np.ascontiguousarray(a).tobytes())
    return digest.hexdigest()


def _region_data(region):
    return {"rings": [[asdict(p) for p in ring] for ring in region.rings]}


def _restore_region(data):
    return Region(tuple(tuple(Primitive(**p) for p in ring) for ring in data["rings"]))


def _mesh_arrays(rings, spans, parts):
    vertices, offsets = _pack(rings)
    convex_vertices, convex_offsets = _pack(parts)
    return dict(vertices=vertices, offsets=offsets, convex_vertices=convex_vertices,
                convex_offsets=convex_offsets, edge_primitive_intervals=np.concatenate(spans))


def _candidate_arrays(candidates):
    return {name: getattr(candidates, name) for name in candidates.__dataclass_fields__}


def build_asset(region, config=None, *, exterior_only=True):
    """Normalize exact source curves, build separate adaptive mesh and Contact rows."""
    if not isinstance(region, Region):
        raise TypeError("region must be a Region")
    config = config or AnalyticConfig()
    anchor = region.rings[0][0].points(0.)
    centered = region.transformed(anchor, 1.)
    # Scale by exact curve extrema before integrating, independent of tessellation settings.
    bounds = np.vstack([p.extrema() for ring in centered.rings for p in ring])
    diagonal = float(_norm(bounds.max(axis=0) - bounds.min(axis=0)))
    if not math.isfinite(diagonal) or diagonal <= 0:
        raise ValueError("No finite nonzero area scale")
    scale = config.length_scale / diagonal
    scaled = centered.transformed((0, 0), scale)
    _regularize_join_geometry(scaled)
    scaled = _signed_region(scaled)
    area, mx, my, polar = sum((_green_ring(ring) for ring in scaled.rings), start=np.zeros(4))
    if area <= 0 or not np.isfinite((area, mx, my, polar)).all():
        raise ValueError("Material area or moments are invalid")
    center = np.array((mx, my)) / area
    local = scaled.transformed(center, 1.)
    inertia = config.mass * (polar / area - float(center @ center))
    if inertia <= 0 or not np.isfinite(inertia):
        raise ValueError("Material moment of inertia is invalid")
    tol_angle = math.radians(config.mesh_angle_degrees)
    rings, spans = _mesh(local, config.mesh_error, tol_angle, config.max_mesh_vertices)
    polygon = _material_polygon(rings)
    ref_angle = math.radians(min(2., config.mesh_angle_degrees))
    reference_tol = min(config.reference_error, config.mesh_error / 4)
    ref_rings, _ = _mesh(local, reference_tol, ref_angle, config.max_mesh_vertices)
    reference = _material_polygon(ref_rings)
    parts, decomposition = _decompose(polygon, config.decomposition_tolerance)
    # The local operator samples the connected exterior, including open recesses.
    # Keep the original full region for mass, inertia, collision and coverage.
    contact = Region(local.rings[:1]) if exterior_only else local
    sampled, ring_stats, corner_count = _sample(contact, config)
    if exterior_only:
        ring_stats.extend({"ring_id": rid, "base_count": 0} for rid in range(1, len(rings)))
    mesh_diff = float(polygon.symmetric_difference(reference).area / area)
    mesh_area_error = abs(float(polygon.area) - area) / area
    hausdorff = float(shapely.hausdorff_distance(polygon.boundary, reference.boundary, densify=.25))
    if hausdorff > config.mesh_error + reference_tol + 1e-7:
        raise ValueError("Mesh exceeded the boundary distance budget against its finer reference")
    # Eroding material or holes by half the feature width detects disappearing components or necks.
    eroded = reference.buffer(-config.min_feature_width / 2)
    feature_flags = []
    if eroded.is_empty or eroded.geom_type != "Polygon":
        feature_flags.append("small_material_width")
    if any(Polygon(h).buffer(-config.min_feature_width / 2).is_empty for h in ref_rings[1:]):
        feature_flags.append("small_hole_width")
    radii = []
    for ring in local.rings:
        for p in ring:
            if p.kind in ("bezier", "circular_arc", "elliptic_arc"):
                ts = np.linspace(0., 1., 65)
                d, d2 = p.derivative(ts), p.second_derivative(ts)
                cross = np.abs(_cross(d, d2))
                radii.extend((_norm(d[cross > 1e-10]) ** 3 / cross[cross > 1e-10]).tolist())
    min_curvature_radius = min(radii, default=None)
    if min_curvature_radius is not None and min_curvature_radius < config.min_feature_width / 2:
        feature_flags.append("small_curvature_radius")
    has_fallback = any(p.kind == "polyline_fallback" for r in local.rings for p in r)
    if has_fallback:
        feature_flags.append("uncertain_source_curve")
    if mesh_area_error > .01 or mesh_diff > .02:
        feature_flags.append("material_mesh_area_error")
    geo_hash = _digest({"schema": SCHEMA_VERSION, "geometry": _region_data(local)})
    mesh_hash = _arrays_digest(_mesh_arrays(rings, spans, parts), dict(
        version=MESH_VERSION, geometry_hash=geo_hash, error=config.mesh_error, angle=config.mesh_angle_degrees))
    sampling_hash = _arrays_digest(_candidate_arrays(sampled), dict(
        version=SAMPLING_VERSION, geometry_hash=geo_hash, corners=config.corner_degrees,
        direction_angle=config.direction_step_degrees, n_base=config.n_base, ring_min=config.min_ring_samples))
    center_source = anchor + center / scale
    report = dict(**decomposition, active_contact_policy="analytic_exterior" if exterior_only else "analytic_full_boundary",
                  ring_count=len(rings), hole_count=len(rings) - 1, corner_count=corner_count,
                  base_count=config.n_base, n_valid=sampled.n_valid,
                  mesh_vertex_count=sum(map(len, rings)), area_relative_error=mesh_area_error,
                  mesh_region_difference=mesh_diff, boundary_hausdorff_error=hausdorff,
                  reference_error=reference_tol, estimated_minimum_curvature_radius=min_curvature_radius,
                  reference_area_relative_error=abs(float(reference.area) - area) / area,
                  quality_flags=feature_flags, not_recommended_for_training=bool(feature_flags),
                  rings=ring_stats)
    for a in (*rings, *spans, *parts, *_candidate_arrays(sampled).values(), center_source):
        a.setflags(write=False)
    return AnalyticAsset(config, region, local, rings, spans, tuple(parts), polygon, reference, sampled,
                         center_source, scale, float(area), float(inertia), geo_hash,
                         mesh_hash, sampling_hash, report)


def _sha_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_asset(asset, directory, *, source_metadata=None, source_path=None):
    """Write a new v4 directory, including a reproducible source and verified arrays."""
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(schema_version=SCHEMA_VERSION, sampling_version=SAMPLING_VERSION, mesh_version=MESH_VERSION,
                config=asdict(asset.config), geometry_hash=asset.geometry_hash, mesh_hash=asset.mesh_hash,
                sampling_hash=asset.sampling_hash, centroid_source=asset.centroid_source.tolist(),
                source_to_local_scale=asset.source_to_local_scale, area=asset.area, moment=asset.moment,
                report=asset.report, source_metadata=source_metadata or {},
                dependencies={"numpy": np.__version__, "shapely": shapely.__version__,
                              "geos": shapely.geos_version_string})
    with TemporaryDirectory(prefix=".analytic-asset-", dir=directory.parent) as temporary:
        staging = Path(temporary) / "asset"
        staging.mkdir()
        geometry = {"source": _region_data(asset.source), "local": _region_data(asset.semantic)}
        (staging / "source_geometry.json").write_text(_json(geometry) + "\n", encoding="utf8")
        np.savez_compressed(staging / "physics_mesh.npz", **_mesh_arrays(asset.rings, asset.mesh_spans, asset.convex_parts))
        np.savez_compressed(staging / "candidates.npz", **_candidate_arrays(asset.candidates))
        if source_path is not None:
            source_path = Path(source_path)
            (staging / ("input" + source_path.suffix.lower())).write_bytes(source_path.read_bytes())
        meta["files_sha256"] = {p.name: _sha_file(p) for p in staging.iterdir()}
        declared = meta["source_metadata"].get("source_sha256")
        if source_path is not None and declared and meta["files_sha256"]["input" + source_path.suffix.lower()] != declared:
            raise ValueError("Original source file does not match the import report")
        (staging / "asset.json").write_text(_json(meta) + "\n", encoding="utf8")
        if directory.exists():
            raise FileExistsError(directory)
        staging.rename(directory)
    return directory


def load_asset(directory):
    """Verify digests and rebuild v4 arrays from the stored analytic source."""
    directory = Path(directory)
    m = json.loads((directory / "asset.json").read_text(encoding="utf8"))
    if (m.get("schema_version"), m.get("sampling_version"), m.get("mesh_version")) != (
            SCHEMA_VERSION, SAMPLING_VERSION, MESH_VERSION):
        raise ValueError("Unsupported analytic asset version")
    if not {"source_geometry.json", "physics_mesh.npz", "candidates.npz"}.issubset(m["files_sha256"]):
        raise ValueError("The v4 asset manifest is incomplete")
    for name, expected in m["files_sha256"].items():
        if Path(name).name != name or _sha_file(directory / name) != expected:
            raise ValueError(f"File digest mismatch for {name}")
        if name.startswith("input."):
            recorded = m.get("source_metadata", {}).get("source_sha256")
            if recorded and recorded != expected:
                raise ValueError("Source digest differs from the import report")
    s = json.loads((directory / "source_geometry.json").read_text(encoding="utf8"))
    asset = build_asset(_restore_region(s["source"]), AnalyticConfig(**m["config"]),
                        exterior_only=m.get("report", {}).get("active_contact_policy") == "analytic_exterior")
    if _json(_region_data(asset.semantic)) != _json(s["local"]):
        raise ValueError("Rebuilt local geometry does not match the asset")
    for key in ("geometry_hash", "mesh_hash", "sampling_hash", "area", "moment", "source_to_local_scale", "report"):
        if _json(getattr(asset, key)) != _json(m[key]):
            raise ValueError(f"Rebuilt {key} does not match the asset")
    if not np.array_equal(asset.centroid_source, m["centroid_source"]):
        raise ValueError("Rebuilt source centroid does not match the asset")
    for name, expected in (("physics_mesh.npz", _mesh_arrays(asset.rings, asset.mesh_spans, asset.convex_parts)),
                           ("candidates.npz", _candidate_arrays(asset.candidates))):
        with np.load(directory / name, allow_pickle=False) as arrays:
            if set(arrays.files) != set(expected) or any(not np.array_equal(arrays[k], v) for k, v in expected.items()):
                raise ValueError(f"Rebuilt arrays do not match {name}")
    return asset
