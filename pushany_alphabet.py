"""Vector glyph catalog, geometry-group splits, and reproducible PushAny collection."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import string

import numpy as np
from fontTools.pens.basePen import BasePen
from fontTools.pens.boundsPen import BoundsPen
from fontTools.ttLib import TTFont
from shapely import affinity
from shapely.geometry import Polygon
from shapely.ops import unary_union

from flow_contact_pushany_geometry import GeometryConfig, build_shape_asset, load_shape_asset, save_shape_asset

CATALOG_VERSION = "dejavu_vector_alphabet_v1"
GROUP_VERSION = "area_hausdorff_pca_reflection_v1"
REPRESENTATIVES = "ILTUC EVSOB".replace(" ", "")


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def default_font():
    return Path(__file__).parent / "pushany" / "fonts" / "DejaVuSans-Bold.ttf"


class FlattenPen(BasePen):
    """Adaptive quadratic/cubic subdivision with a control-hull error bound."""
    def __init__(self, glyph_set, tolerance):
        super().__init__(glyph_set)
        self.tolerance = tolerance
        self.rings = []
        self.current = []

    def _moveTo(self, point):
        if self.current:
            raise ValueError("Unclosed font contour")
        self.current = [np.asarray(point, dtype=float)]

    def _lineTo(self, point):
        self.current.append(np.asarray(point, dtype=float))

    def _curve(self, points, depth=0):
        a, b = points[0], points[-1]
        edge = b - a
        offsets = points[1:-1] - a
        fractions = np.zeros(len(offsets)) if np.linalg.norm(edge) == 0 else np.clip(offsets @ edge / (edge @ edge), 0, 1)
        distance = np.linalg.norm(offsets - fractions[:, None] * edge, axis=1)
        if np.max(distance, initial=0) <= self.tolerance:
            self.current.append(b)
            return
        if depth >= 24:
            raise ValueError("Font curve subdivision exceeded precision budget")
        levels = [points]
        while len(levels[-1]) > 1:
            levels.append((levels[-1][1:] + levels[-1][:-1]) / 2)
        self._curve(np.array([level[0] for level in levels]), depth+1)
        self._curve(np.array([level[-1] for level in levels[::-1]]), depth+1)

    def _qCurveToOne(self, p1, p2):
        self._curve(np.array([self._getCurrentPoint(), p1, p2], dtype=float))

    def _curveToOne(self, p1, p2, p3):
        self._curve(np.array([self._getCurrentPoint(), p1, p2, p3], dtype=float))

    def _closePath(self):
        self.rings.append(np.asarray(self.current)); self.current = []

    def _endPath(self):
        raise ValueError("Open glyph paths are not supported")


def glyph_polygon(font_path, character, *, tolerance_px=.15, length_scale=120 * np.sqrt(2)):
    with TTFont(font_path) as font:
        glyph_name = font.getBestCmap().get(ord(character))
        if glyph_name is None:
            raise ValueError(f"Font has no glyph for {character!r}")
        glyphs = font.getGlyphSet()
        bounds = BoundsPen(glyphs); glyphs[glyph_name].draw(bounds)
        x0, y0, x1, y1 = bounds.bounds
        diagonal = np.hypot(x1-x0, y1-y0)
        pen = FlattenPen(glyphs, tolerance_px * diagonal / length_scale)
        glyphs[glyph_name].draw(pen)
    polygons = [Polygon(ring) for ring in pen.rings]
    if not polygons or any(not p.is_valid or p.area <= 0 for p in polygons):
        raise ValueError("Invalid font contour; no automatic repairs applied")
    # Strict containment of the whole ring; choose the immediate parent.
    parents = []
    for i, poly in enumerate(polygons):
        enclosing = [j for j, other in enumerate(polygons) if i != j and other.contains(poly)]
        parents.append(min(enclosing, key=lambda j: polygons[j].area) if enclosing else -1)
    def depth(i):
        return 0 if parents[i] == -1 else 1 + depth(parents[i])
    shells = []
    for i, poly in enumerate(polygons):
        if depth(i) % 2 == 0:
            holes = [np.asarray(p.exterior.coords)[:-1] for j, p in enumerate(polygons) if parents[j] == i]
            shells.append(Polygon(np.asarray(poly.exterior.coords)[:-1], holes))
    region = unary_union(shells)
    return region, dict(character=character, glyph_name=glyph_name, tolerance_px=tolerance_px,
                        contour_count=len(polygons), components=len(shells), source_bounds=list(bounds.bounds))


def _principal_angle(poly):
    points = np.asarray(poly.exterior.coords)[:-1]
    _, vectors = np.linalg.eigh(np.cov(points.T))
    v = vectors[:, -1]
    return float(np.arctan2(v[1], v[0]))


def geometry_similarity(left, right, length_scale, *, area_tol=.02, distance_tol=.015):
    """Conservative duplicate test: actual material area AND boundary distance."""
    if len(left.interiors) != len(right.interiors):
        return None
    if abs(left.area-right.area) / max(left.area, right.area) > area_tol:
        return None
    for reflected in (False, True):
        candidate = affinity.scale(right, xfact=-1 if reflected else 1, yfact=1, origin=(0, 0))
        align = _principal_angle(left) - _principal_angle(candidate)
        angles = [0., np.pi/2, np.pi, 3*np.pi/2, align, align+np.pi]
        for angle in angles:
            rotated = affinity.rotate(candidate, angle, origin=(0, 0), use_radians=True)
            difference = left.symmetric_difference(rotated).area / max(left.area, right.area)
            if difference <= area_tol:
                distance = left.boundary.hausdorff_distance(rotated.boundary) / length_scale
                if distance <= distance_tol:
                    return dict(area_difference=difference, boundary_distance_over_L=distance,
                                reflected=reflected, angle=float(angle))
    return None


def assign_groups(records, polygons, *, seed=20261211, length_scale=120*np.sqrt(2)):
    keys = sorted(polygons)
    parent = {key: key for key in keys}
    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]; key = parent[key]
        return key
    matches = []
    for i, key in enumerate(keys):
        for other in keys[i+1:]:
            result = geometry_similarity(polygons[key], polygons[other], length_scale)
            if result is not None:
                parent[find(other)] = find(key)
                matches.append(dict(left=key, right=other, **result))
    groups = {}
    for key in keys:
        groups.setdefault(find(key), []).append(key)
    grouped = {}
    for members in groups.values():
        hashes = sorted(records[key]["geometry_hash"] for key in members)
        identity = hashlib.sha256(_json(hashes).encode()).hexdigest()[:16]
        grouped[identity] = members
    rng = np.random.default_rng(seed)
    splits = {}
    # Stratify the released uppercase groups by hole/no-hole, before any collection.
    for holes in (False, True):
        eligible = sorted(key for key, members in grouped.items()
                          if any(records[m]["character"].isupper() for m in members)
                          and any(bool(records[m]["hole_count"]) == holes for m in members if records[m]["character"].isupper()))
        rng.shuffle(eligible)
        holdout = max(1, round(len(eligible) * .2)) if len(eligible) >= 3 else 0
        for i, key in enumerate(eligible):
            splits[key] = "test" if i < holdout else "validation" if i < 2*holdout else "train"
    for group, members in grouped.items():
        for key in members:
            records[key]["shape_group_id"] = group
            records[key]["split"] = splits.get(group, "deferred")
    return dict(version=GROUP_VERSION, seed=seed, area_difference_limit=.02, boundary_distance_over_L_limit=.015,
                transform_search="quarter turns + principal-axis alignment, with and without reflection",
                groups=grouped, near_duplicate_matches=matches)


def build_catalog(output, *, font_path=None, seed=20261211):
    output = Path(output); font_path = Path(font_path or default_font())
    font_hash = _hash(font_path)
    if (output / "catalog.json").exists():
        catalog = json.loads((output / "catalog.json").read_text())
        if catalog["font_sha256"] != font_hash or catalog["grouping"]["seed"] != seed or catalog["version"] != CATALOG_VERSION:
            raise ValueError("Catalog configuration changed; use a new output directory")
        return catalog
    output.mkdir(parents=True, exist_ok=True)
    font_dir = output / "fonts"; font_dir.mkdir(exist_ok=True)
    shutil.copyfile(font_path, font_dir / font_path.name)
    license_path = default_font().with_name("LICENSE.txt")
    if font_path == default_font() and license_path.exists():
        shutil.copyfile(license_path, font_dir / "LICENSE.txt")
    records, polygons = {}, {}
    for character in string.ascii_uppercase + string.ascii_lowercase:
        key = f"{'upper' if character.isupper() else 'lower'}-{character}"
        poly, metadata = glyph_polygon(font_path, character)
        record = dict(shape_id=key, **metadata)
        if poly.geom_type != "Polygon":
            record.update(status="excluded_disconnected", reason="Native glyph has separated components; no dot deletion or hidden connection")
        else:
            # A second, finer flattening checks approximation without changing the stored asset.
            fine, _ = glyph_polygon(font_path, character, tolerance_px=.075)
            scale = GeometryConfig().length_scale / np.hypot(metadata['source_bounds'][2]-metadata['source_bounds'][0], metadata['source_bounds'][3]-metadata['source_bounds'][1])
            error = poly.symmetric_difference(fine).area / fine.area
            boundary_error = poly.boundary.hausdorff_distance(fine.boundary) * scale
            if error > .005 or boundary_error > .2:
                raise ValueError(f"Glyph approximation failed QC: {character}")
            asset = build_shape_asset(np.asarray(poly.exterior.coords)[:-1],
                                      [np.asarray(h.coords)[:-1] for h in poly.interiors])
            destination = output / "assets" / key
            if destination.exists():
                old = load_shape_asset(destination)
                if old.geometry_hash != asset.geometry_hash:
                    raise ValueError("Interrupted catalog contains incompatible geometry")
            else:
                save_shape_asset(asset, destination, source_metadata=dict(**metadata, font_sha256=font_hash,
                    font_file=f"fonts/{font_path.name}", approximation_area_error=error,
                    approximation_boundary_error_px=boundary_error))
            record.update(status="ready" if asset.region_candidate_available_mask[0] else "excluded_candidates",
                          geometry_hash=asset.geometry_hash, sampling_hash=asset.sampling_hash,
                          hole_count=len(asset.rings)-1, asset=f"assets/{key}",
                          approximation_area_error=error, approximation_boundary_error_px=boundary_error)
            polygons[key] = asset.polygon
        records[key] = record
        print(f"glyph {key}: {record['status']}", flush=True)
    grouping = assign_groups(records, polygons, seed=seed)
    catalog = dict(version=CATALOG_VERSION, font_sha256=font_hash, font_file=f"fonts/{font_path.name}",
                   grouping=grouping, shapes=records,
                   released_shapes=[key for key in records if key.startswith("upper-") and records[key]["status"] == "ready"],
                   lowercase_policy="Catalog and geometry only; disconnected i/j excluded; no lowercase responses in v1")
    if len(catalog["released_shapes"]) != 26:
        raise ValueError("First release requires 26 valid uppercase glyphs")
    (output / "catalog.json").write_text(_json(catalog))
    return catalog


def _collect_job(args):
    output, key, record, stage = args
    from pushany_bank import collect_bank
    from pushany_labels import build_dataset
    output = Path(output)
    if stage in ("pilot", "collect"):
        ids = [*range(0, 225, 16), 255] if stage == "pilot" else None
        return key, collect_bank(output / record["asset"], output / "banks" / key,
                                  candidate_ids=ids, seed=0)
    return key, build_dataset(output / "banks" / key, output / "datasets" / key,
                              seed=0, split=record["split"], shape_group_id=record["shape_group_id"])


def run_stage(output, stage, *, workers=4):
    output = Path(output)
    catalog = json.loads((output / "catalog.json").read_text())
    keys = catalog["released_shapes"]
    if stage == "pilot":
        keys = [key for key in keys if catalog["shapes"][key]["character"] in REPRESENTATIVES]
    jobs = [(str(output.resolve()), key, catalog["shapes"][key], stage) for key in keys]
    results = {}
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(_collect_job, job) for job in jobs]
        for future in as_completed(futures):
            key, result = future.result(); results[key] = result
            print(f"{stage} {key}: {result.get('status_counts', result.get('labeled_candidates'))}", flush=True)
    (output / f"report-{stage}.json").write_text(_json(results))
    return results


def make_release(output):
    output = Path(output)
    catalog = json.loads((output / "catalog.json").read_text())
    entries = []
    for key in catalog["released_shapes"]:
        record = catalog["shapes"][key]
        dataset_dir = output / "datasets" / key
        manifest = json.loads((dataset_dir / "manifest.json").read_text())
        summary = manifest["summary"]
        if summary["observed_candidates"] != 256 or summary["max_hold_coverage_error"] > 1e-6:
            raise ValueError("Incomplete collection or failed hold QC")
        if manifest["contract"]["split"] != record["split"]:
            raise ValueError("Dataset split changed after geometry grouping")
        bank_summary = json.loads((output / "banks" / key / "qc" / "summary.json").read_text())
        quality_dir = output / "quality"; quality_dir.mkdir(exist_ok=True)
        (quality_dir / f"{key}.json").write_text(_json(bank_summary))
        entries.append(dict(shape_id=key, character=record["character"], shape_group_id=record["shape_group_id"],
                            split=record["split"], asset=record["asset"], dataset=f"datasets/{key}",
                            geometry_hash=record["geometry_hash"], sampling_hash=record["sampling_hash"],
                            query_count=summary["query_count"], labeled_candidates=summary["labeled_candidates"],
                            rollout_status_counts=bank_summary["status_counts"],
                            strict_equivariance_passed=all(q["comparison"] is not None and q["comparison"]["passed"] for q in bank_summary["qc"])))
    paths = [output / "catalog.json"]
    for folder in ("fonts", "assets", "datasets", "quality"):
        paths.extend(path for path in (output / folder).rglob("*") if path.is_file())
    release = dict(schema_version=1, dataset_version="pushany_uppercase_static_v1", shapes=entries,
                   task="Single contact selection, fixed initial-normal push, exterior only",
                   score="Full-substep peak target-area coverage; final coverage reported separately",
                   grouping=catalog["grouping"],
                   files_sha256={str(path.relative_to(output)): _hash(path) for path in paths})
    (output / "release.json").write_text(_json(release))
    return release


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["catalog", "pilot", "collect", "labels", "release", "all"])
    parser.add_argument("--output", type=Path, default=Path("runs/pushany-alphabet-v1"))
    parser.add_argument("--font", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    if args.stage in ("catalog", "all"):
        build_catalog(args.output, font_path=args.font)
    for stage in ("pilot", "collect", "labels"):
        if args.stage in (stage, "all"):
            run_stage(args.output, stage, workers=args.workers)
    if args.stage in ("release", "all"):
        release = make_release(args.output)
        print(f"release: {len(release['shapes'])} shapes", flush=True)


if __name__ == "__main__":
    main()
