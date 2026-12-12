"""验证 ShapeAsset 的材料几何、解析质量属性、工具可达性与存档合同。"""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pymunk
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flow_contact_pushany_geometry import (
    GeometryConfig, asset_from_vertex_json, build_shape_asset,
    load_shape_asset, render_shape_preview, save_shape_asset,
)


RECTANGLE = [[-60, -40], [60, -40], [60, 40], [-60, 40]]
OUTER = [[-60, -60], [60, -60], [60, 60], [-60, 60]]
HOLE = [[-30, -30], [-30, 30], [30, 30], [30, -30]]
ELL = [[-60, -60], [60, -60], [60, -20], [-20, -20], [-20, 60], [-60, 60]]


class GeometryMassTests(unittest.TestCase):
    def test_rectangle_has_analytic_mass_and_inverse_source_transform(self):
        source = np.array(RECTANGLE, dtype=float) * 3.5 + [1400, -220]
        asset = build_shape_asset(source)
        np.testing.assert_allclose(asset.source_centroid, [1400, -220])
        np.testing.assert_allclose(asset.centroid_local, [0, 0], atol=1e-12)
        self.assertAlmostEqual(np.linalg.norm(np.ptp(asset.rings[0], axis=0)), asset.config.length_scale)
        self.assertAlmostEqual(asset.moment, asset.mass * asset.config.length_scale**2 / 12)
        np.testing.assert_allclose(asset.to_source(asset.to_local(source)), source, atol=1e-12)
        self.assertTrue(asset.report["sample_fit_ok"])

    def test_off_center_hole_subtracts_area_centroid_and_inertia(self):
        outer = [[0, 0], [10, 0], [10, 8], [0, 8]]
        hole = [[1, 1], [3, 1], [3, 3], [1, 3]]
        asset = build_shape_asset(outer, [hole])
        expected_center = (80 * np.array([5, 4]) - 4 * np.array([2, 2])) / 76
        np.testing.assert_allclose(asset.source_centroid, expected_center, atol=1e-12)
        scale = asset.source_to_local_scale
        outer_j = 80 * ((10**2 + 8**2) / 12 + np.sum((np.array([5, 4]) - expected_center)**2))
        hole_j = 4 * ((2**2 + 2**2) / 12 + np.sum((np.array([2, 2]) - expected_center)**2))
        self.assertAlmostEqual(asset.area, 76 * scale**2)
        self.assertAlmostEqual(asset.moment, (outer_j - hole_j) / 76 * scale**2)

    def test_mass_does_not_change_geometric_shape(self):
        first = build_shape_asset(RECTANGLE)
        second = build_shape_asset(RECTANGLE, config=GeometryConfig(mass=2))
        self.assertEqual(first.geometry_hash, second.geometry_hash)
        self.assertAlmostEqual(second.moment, first.moment * 2)

    def test_concave_and_holed_decompositions_preserve_material(self):
        examples = [(ELL, []), (OUTER, [HOLE]),
                    (OUTER, [[[-45, -35], [-15, -35], [-15, 35], [-45, 35]],
                             [[15, -35], [45, -35], [45, 35], [15, 35]]])]
        for outer, holes in examples:
            with self.subTest(holes=len(holes)):
                asset = build_shape_asset(outer, holes)
                pieces = [Polygon(part) for part in asset.convex_parts]
                merged = unary_union(pieces)
                self.assertLess(merged.symmetric_difference(asset.polygon).area, 1e-9)
                self.assertAlmostEqual(sum(p.area for p in pieces), asset.area)
                for p in pieces:
                    self.assertAlmostEqual(p.area, p.convex_hull.area)
                for hole in asset.rings[1:]:
                    self.assertFalse(merged.covers(Polygon(hole).representative_point()))
                self.assertTrue(asset.report["sample_fit_ok"])

    def test_generated_parts_fit_pymunk_without_filling_the_hole(self):
        asset = build_shape_asset(OUTER, [HOLE])
        space = pymunk.Space()
        body = pymunk.Body(asset.mass, asset.moment)
        pieces = [pymunk.Poly(body, part.tolist()) for part in asset.convex_parts]
        space.add(body, *pieces)
        tool_body = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        tool = pymunk.Circle(tool_body, 5)
        space.add(tool_body, tool)
        self.assertEqual(space.shape_query(tool), [])
        tool_body.position = (45, 0)
        space.reindex_shapes_for_body(tool_body)
        self.assertTrue(space.shape_query(tool))
        measured = sum(pymunk.moment_for_poly(Polygon(part).area / asset.area, part.tolist())
                       for part in asset.convex_parts)
        self.assertAlmostEqual(measured, asset.moment)


class SamplingTests(unittest.TestCase):
    def test_material_normals_point_outward_on_outer_and_inner_rings(self):
        asset = build_shape_asset(OUTER, [HOLE])
        self.assertEqual(asset.points_local.shape, (256, 2))
        np.testing.assert_allclose(np.linalg.norm(asset.normals_local, axis=1), 1)
        for p, n in zip(asset.boundary_points_local, asset.boundary_normals_local):
            self.assertTrue(asset.polygon.contains(Point(p - n * 1e-4)))
            self.assertFalse(asset.polygon.covers(Point(p + n * 1e-4)))
        self.assertTrue(asset.geom_valid_mask.all())
        self.assertTrue(np.all(asset.ring_ids == 0))
        self.assertTrue(np.all(asset.boundary_invalid_reason[asset.boundary_ring_ids == 1] == "inner_hole"))
        self.assertGreater(asset.boundary_ring_sample_counts[0], 256)
        self.assertGreaterEqual(asset.boundary_ring_sample_counts[1], 8)
        self.assertEqual(int(asset.boundary_ring_sample_counts.sum()), 512)

    def test_every_valid_contact_has_a_clear_full_tool_approach(self):
        for outer, holes in ((ELL, []), (OUTER, [HOLE])):
            asset = build_shape_asset(outer, holes)
            for i in np.flatnonzero(asset.geom_valid_mask):
                path = LineString([asset.touch_centers[i], asset.precontact_centers[i]])
                self.assertGreaterEqual(asset.polygon.distance(path), 15 - 1e-7)
            self.assertEqual(asset.report["valid_contact_count"], 256)
            self.assertEqual(len(np.unique(asset.points_local, axis=0)), 256)
        ell = build_shape_asset(ELL)
        self.assertTrue(np.any(ell.boundary_invalid_reason == "precontact_overlap"))

    def test_enclosed_cavity_is_not_reachable_even_when_tool_fits_locally(self):
        # C 的开口高 20 < 工具直径 30，内部空腔足够大但不能从外部进入。
        outer = [[0, 0], [120, 0], [120, 50], [90, 50], [90, 30], [30, 30],
                 [30, 90], [90, 90], [90, 70], [120, 70], [120, 120], [0, 120]]
        asset = build_shape_asset(outer)
        enclosed = asset.boundary_invalid_reason == "enclosed_free_space"
        self.assertTrue(enclosed.any())
        self.assertFalse(asset.boundary_geom_valid_mask[enclosed].any())
        for i in np.flatnonzero(enclosed):
            self.assertGreaterEqual(asset.polygon.distance(Point(asset.boundary_precontact_centers[i])), 15 - 1e-7)

    def test_curved_boundary_tessellation_is_not_treated_as_256_sharp_corners(self):
        angles = np.linspace(0, 2 * np.pi, 128, endpoint=False)
        outer = np.column_stack([np.cos(angles), np.sin(angles)]) * 50
        asset = build_shape_asset(outer)
        self.assertEqual(asset.report["valid_contact_count"], 256)
        self.assertFalse(np.any(asset.invalid_reason == "sharp_corner_margin"))

    def test_complexity_quality_does_not_silently_modify_shape(self):
        angles = np.linspace(0, 2 * np.pi, 512, endpoint=False)
        radii = np.where(np.arange(512) % 2 == 0, 60, 40)
        asset = build_shape_asset(np.column_stack([np.cos(angles), np.sin(angles)]) * radii[:, None])
        self.assertEqual(len(asset.rings[0]), 512)
        self.assertFalse(asset.report["sample_fit_ok"])
        self.assertFalse(asset.report["recommended_for_training"])

    def test_grid_and_hash_are_independent_of_winding_start_and_hole_order(self):
        holes = [[[-45, -35], [-15, -35], [-15, 35], [-45, 35]],
                 [[15, -35], [45, -35], [45, 35], [15, 35]]]
        first = build_shape_asset(OUTER, holes)
        outer = np.roll(np.array(OUTER)[::-1], 2, axis=0)
        second = build_shape_asset(outer, [np.roll(np.array(h)[::-1], 1, axis=0) for h in holes[::-1]])
        self.assertEqual(first.geometry_hash, second.geometry_hash)
        self.assertEqual(first.sampling_hash, second.sampling_hash)
        np.testing.assert_array_equal(first.points_local, second.points_local)
        with self.assertRaises(ValueError):
            first.points_local[0] = 0

    def test_contact_configuration_changes_sampling_identity(self):
        first = build_shape_asset(ELL)
        second = build_shape_asset(ELL, config=replace(first.config, pusher_radius=8))
        self.assertEqual(first.geometry_hash, second.geometry_hash)
        self.assertNotEqual(first.sampling_hash, second.sampling_hash)

    def test_candidate_budget_is_independent_of_full_geometry_budget(self):
        first = build_shape_asset(OUTER, [HOLE])
        second = build_shape_asset(OUTER, [HOLE], config=GeometryConfig(boundary_point_count=1024))
        self.assertEqual(first.points_local.shape, (256, 2))
        self.assertEqual(second.points_local.shape, (256, 2))
        self.assertEqual(first.boundary_points_local.shape, (512, 2))
        self.assertEqual(second.boundary_points_local.shape, (1024, 2))
        np.testing.assert_array_equal(first.points_local, second.points_local)

    def test_hole_quota_overflow_is_explicit(self):
        config = GeometryConfig(boundary_point_count=16, outer_min_points=12, hole_min_points=8)
        with self.assertRaisesRegex(ValueError, "配额"):
            build_shape_asset(OUTER, [HOLE], config=config)


class FreeSpaceRegionTests(unittest.TestCase):
    def test_two_holes_have_separate_regions_and_masks(self):
        holes = [[[-45, -35], [-10, -35], [-10, 35], [-45, 35]],
                 [[10, -35], [45, -35], [45, 35], [10, 35]]]
        asset = build_shape_asset(OUTER, holes)
        self.assertEqual(asset.free_region_kinds.tolist(), ["exterior", "hole", "hole"])
        self.assertEqual(set(asset.free_region_source_ring_ids[1:]), {1, 2})
        self.assertTrue(asset.geom_valid_mask.all())
        self.assertTrue(np.all(asset.ring_ids == 0))
        for region_id in (1, 2):
            candidate = asset.candidates_for_region(region_id)
            self.assertEqual(candidate["points_local"].shape, (256, 2))
            self.assertTrue(candidate["valid_mask"].all())
            self.assertTrue(np.all(candidate["ring_ids"] == asset.free_region_source_ring_ids[region_id]))
            for p, n in zip(candidate["points_local"], candidate["normals_local"]):
                pre = p + (asset.config.pusher_radius + asset.config.precontact_gap) * n
                self.assertEqual(asset.classify_pusher_region(pre), region_id)
                touch = p + asset.config.pusher_radius * n
                self.assertGreaterEqual(asset.polygon.distance(LineString([touch, pre])), 15 - 1e-7)
            self.assertEqual(len(np.unique(candidate["points_local"], axis=0)), 256)

    def test_one_material_hole_can_split_into_two_tool_regions(self):
        outer = [[-100, -60], [100, -60], [100, 60], [-100, 60]]
        hole = [[-80, -40], [-20, -40], [-20, -6], [20, -6], [20, -40], [80, -40],
                [80, 40], [20, 40], [20, 6], [-20, 6], [-20, 40], [-80, 40]]
        asset = build_shape_asset(outer, [hole])
        left = asset.classify_pusher_region(asset.to_local([-50, 0]))
        right = asset.classify_pusher_region(asset.to_local([50, 0]))
        self.assertGreater(left, 0)
        self.assertGreater(right, 0)
        self.assertNotEqual(left, right)
        self.assertEqual(asset.free_region_source_ring_ids[left], 1)
        self.assertEqual(asset.free_region_source_ring_ids[right], 1)

    def test_small_hole_has_no_tool_free_region(self):
        hole = [[-5, -5], [5, -5], [5, 5], [-5, 5]]
        asset = build_shape_asset(OUTER, [hole])
        self.assertEqual(asset.free_region_kinds.tolist(), ["exterior"])
        self.assertEqual(asset.classify_pusher_region([0, 0]), -1)
        self.assertFalse(asset.boundary_local_contact_valid_mask[asset.boundary_ring_ids == 1].any())

    def test_tool_center_classification_and_enclosed_exterior_pocket(self):
        outer = [[0, 0], [120, 0], [120, 50], [90, 50], [90, 30], [30, 30],
                 [30, 90], [90, 90], [90, 70], [120, 70], [120, 120], [0, 120]]
        asset = build_shape_asset(outer)
        self.assertIn("enclosed_pocket", asset.free_region_kinds)
        self.assertEqual(asset.classify_pusher_region([500, 500]), 0)
        for i in np.flatnonzero(asset.boundary_local_contact_valid_mask):
            self.assertEqual(asset.classify_pusher_region(asset.boundary_precontact_centers[i]),
                             asset.boundary_precontact_region_ids[i])
        for bad in ([0], [0, 1, 2], [float("nan"), 0]):
            with self.assertRaises(ValueError):
                asset.classify_pusher_region(bad)

    def test_region_metadata_and_masks_survive_serialization(self):
        asset = build_shape_asset(OUTER, [HOLE])
        with tempfile.TemporaryDirectory() as tmp:
            path = save_shape_asset(asset, Path(tmp) / "asset")
            restored = load_shape_asset(path)
            np.testing.assert_array_equal(restored.region_candidate_points_local, asset.region_candidate_points_local)
            np.testing.assert_array_equal(restored.boundary_precontact_region_ids, asset.boundary_precontact_region_ids)
            self.assertEqual(restored.report["active_contact_policy"], "exterior_only")
            self.assertEqual(restored.report["active_pusher_region_id"], 0)
            for first, second in zip(restored.free_region_boundaries, asset.free_region_boundaries):
                np.testing.assert_array_equal(first, second)


class InvalidInputTests(unittest.TestCase):
    def test_invalid_regions_are_rejected_without_repair(self):
        invalid = [([[0, 0], [10, 10], [0, 10], [10, 0]], []),
                   (RECTANGLE, [[[100, 100], [110, 100], [110, 110], [100, 110]]]),
                   (OUTER, [HOLE, [[-10, -10], [10, -10], [10, 10], [-10, 10]]]),
                   ([[0, 0], [1, 0], [2, 0]], []),
                   ([[0, 0], [1, 0], [float("nan"), 1]], []),
                   ([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [])]
        for outer, holes in invalid:
            with self.subTest(outer=outer, holes=holes), self.assertRaises(ValueError):
                build_shape_asset(outer, holes)

    def test_hole_touching_shell_or_another_hole_is_rejected(self):
        for holes in ([[[-60, 0], [-40, -10], [-40, 10]]],
                      [[[-30, -10], [0, -10], [0, 10], [-30, 10]],
                       [[0, 0], [20, -10], [20, 10]]]):
            with self.subTest(holes=holes), self.assertRaises(ValueError):
                build_shape_asset(OUTER, holes)

    def test_invalid_configuration_is_rejected(self):
        for kwargs in (dict(mass=0), dict(pusher_radius=-1), dict(candidate_count=True),
                       dict(boundary_point_count=12), dict(corner_margin=-1),
                       dict(sharp_corner_degrees=180), dict(clearance_tolerance=2)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                GeometryConfig(**kwargs)

    def test_duplicate_closure_and_collinear_vertices_are_cleaned_without_area_change(self):
        outer = [[-60, -40], [-60, -40], [0, -40], [60, -40], [60, 40], [-60, 40], [-60, -40]]
        asset = build_shape_asset(outer)
        self.assertEqual(len(asset.rings[0]), 4)
        self.assertEqual(asset.geometry_hash, build_shape_asset(RECTANGLE).geometry_hash)


class AssetPersistenceTests(unittest.TestCase):
    def test_round_trip_and_output_overwrite_protection(self):
        asset = build_shape_asset(OUTER, [HOLE])
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "shape"
            save_shape_asset(asset, directory, source_metadata={"label": "带孔测试"})
            loaded = load_shape_asset(directory)
            self.assertEqual(loaded.geometry_hash, asset.geometry_hash)
            np.testing.assert_array_equal(loaded.normals_local, asset.normals_local)
            with self.assertRaises(FileExistsError):
                save_shape_asset(asset, directory)
            preview = render_shape_preview(loaded, directory / "preview.png")
            self.assertGreater(preview.stat().st_size, 1000)

    def test_checksum_and_derived_data_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = save_shape_asset(build_shape_asset(RECTANGLE), Path(tmp) / "shape")
            binary = directory / "geometry.npz"
            original = binary.read_bytes()
            binary.write_bytes(original + b"corrupt")
            with self.assertRaisesRegex(ValueError, "校验"):
                load_shape_asset(directory)
            binary.write_bytes(original)
            with np.load(binary, allow_pickle=False) as saved:
                arrays = {key: saved[key] for key in saved.files}
            arrays["region_candidate_normals_local"][0, 0] *= -1
            np.savez_compressed(binary, **arrays)
            meta_path = directory / "asset.json"
            metadata = json.loads(meta_path.read_text())
            metadata["geometry_file_sha256"] = hashlib.sha256(binary.read_bytes()).hexdigest()
            meta_path.write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, "normals_local"):
                load_shape_asset(directory)

    def test_unavailable_region_is_explicit_and_still_serializable(self):
        asset = build_shape_asset(RECTANGLE, config=GeometryConfig(corner_margin=1000))
        self.assertFalse(asset.region_candidate_available_mask[0])
        with self.assertRaisesRegex(ValueError, "无法生成 256"):
            asset.candidates_for_region(0)
        with tempfile.TemporaryDirectory() as tmp:
            restored = load_shape_asset(save_shape_asset(asset, Path(tmp) / "shape"))
            self.assertFalse(restored.region_candidate_available_mask[0])
            self.assertFalse(restored.geom_valid_mask.any())

    def test_schema_and_mass_metadata_are_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = save_shape_asset(build_shape_asset(RECTANGLE), Path(tmp) / "shape")
            path = directory / "asset.json"
            metadata = json.loads(path.read_text())
            metadata["mass"] = 99
            path.write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, "mass"):
                load_shape_asset(directory)
            metadata["schema_version"] = 999
            path.write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, "schema"):
                load_shape_asset(directory)

    def test_vertex_json_entry_point(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "shape.json"
            path.write_text(json.dumps({"outer": OUTER, "holes": [HOLE], "name": "O"}))
            asset = asset_from_vertex_json(path)
            self.assertEqual(asset.report["hole_count"], 1)
            path.write_text(json.dumps({"outer": OUTER, "auto_fill_holes": True}))
            with self.assertRaisesRegex(ValueError, "未知字段"):
                asset_from_vertex_json(path)

    def test_original_vertex_file_is_preserved_and_verified(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "input.json"
            source.write_text(json.dumps({"outer": RECTANGLE, "name": "原始输入"}, ensure_ascii=False))
            directory = save_shape_asset(asset_from_vertex_json(source), Path(tmp) / "asset", source_file=source)
            self.assertEqual(source.read_bytes(), (directory / "source.json").read_bytes())
            load_shape_asset(directory)
            (directory / "source.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "源文件校验"):
                load_shape_asset(directory)


if __name__ == "__main__":
    unittest.main()
