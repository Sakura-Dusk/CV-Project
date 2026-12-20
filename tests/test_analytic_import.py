"""Source fidelity tests for analytic PushAny shapes."""

import hashlib
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from pushany.analytic_import import AnalyticImportError, import_source


ROOT = Path(__file__).resolve().parents[1]
FONT = ROOT / "pushany/fonts/DejaVuSans-Bold.ttf"


class TestAnalyticImport(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def svg(self, contents, **kwargs):
        path = self.root / "input.svg"
        path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg">{contents}</svg>')
        return import_source(path, **kwargs)

    def raster(self, image, extension=".png"):
        path = self.root / f"input{extension}"
        assert cv2.imwrite(str(path), image)
        return import_source(path)

    def test_released_svg_retains_native_bezier_hole(self):
        path = ROOT / "examples/pushany_inputs/ring.svg"
        region, metadata = import_source(path)
        outer, hole = region.rings
        self.assertEqual([p.kind for p in outer], ["line"] * 4)
        self.assertEqual(sorted(p.kind for p in hole), ["bezier", "bezier", "line", "line"])
        self.assertEqual(metadata["source_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(metadata["fill_rules"], ["evenodd"])

    def test_native_arc_and_smooth_commands(self):
        # The arc flags can be adjacent to each other and to the endpoint.
        region, _ = self.svg('<path d="M 10 0 A 10 8 0 0110 16 Q 0 20 -10 16 '
                             't -10 -8 C -20 0 -16 -5 -11 -5 s 4 1 7 1 L 10 0 Z"/>')
        ring, = region.rings
        self.assertCountEqual([p.kind for p in ring], ["elliptic_arc", "bezier", "bezier",
                                                       "bezier", "bezier", "line"])
        for a, b in zip(ring, (*ring[1:], ring[0])):
            np.testing.assert_allclose(a.points(1.0), b.points(0.0), atol=1e-9)
        self.assertTrue(any(len(p.data) == 3 for p in ring if p.kind == "bezier"))
        self.assertTrue(any(len(p.data) == 4 for p in ring if p.kind == "bezier"))

    def test_affine_circle_maps_to_ellipse_exactly(self):
        source, _ = self.svg('<circle cx="2" cy="3" r="4"/>')
        transformed, _ = self.svg('<circle cx="2" cy="3" r="4" transform="matrix(2 .3 .7 1 5 -3)"/>')
        p = source.rings[0][0]
        q = transformed.rings[0][0]
        self.assertEqual((p.kind, q.kind), ("circular_arc", "elliptic_arc"))
        t = np.linspace(0., 1., 25)
        original = np.asarray(p.points(t))
        y_up_matrix = np.array([[2, -.7], [-.3, 1]])
        np.testing.assert_allclose(q.points(t), original @ y_up_matrix.T + [5, 3], atol=1e-10)

    def test_rounded_rect_stores_arcs_and_lines(self):
        region, _ = self.svg('<rect x="4" y="5" width="44" height="40" rx="4" ry="2"/>')
        ring, = region.rings
        self.assertEqual([p.kind for p in ring].count("elliptic_arc"), 4)
        self.assertEqual([p.kind for p in ring].count("line"), 4)
        for a, b in zip(ring, (*ring[1:], ring[0])):
            np.testing.assert_allclose(a.points(1.0), b.points(0.0), atol=1e-9)

    def test_fill_rule_changes_native_hole_semantics(self):
        d = "M0 0 h20 v20 h-20 Z M4 4 h12 v12 h-12 Z"
        no_hole, _ = self.svg(f'<path d="{d}"/>')
        hole, _ = self.svg(f'<g fill-rule="evenodd"><path d="{d}"/></g>')
        self.assertEqual(len(no_hole.rings), 1)
        self.assertEqual(len(hole.rings), 2)
        independent, _ = self.svg('<rect width="20" height="20"/><circle cx="10" cy="10" r="3"/>')
        self.assertEqual(len(independent.rings), 1)

    def test_disconnected_components_require_choice(self):
        contents = '<circle r="8"/><circle cx="24" r="5"/>'
        with self.assertRaisesRegex(AnalyticImportError, "separate material components"):
            self.svg(contents)
        small, report = self.svg(contents, component_index=1)
        self.assertEqual(small.rings[0][0].kind, "circular_arc")
        self.assertAlmostEqual(small.rings[0][0].data[1], 5.)
        self.assertEqual(report["material_component_count"], 2)
        with self.assertRaisesRegex(AnalyticImportError, "Boolean trimming"):
            self.svg('<circle r="8"/><circle cx="12" r="8"/>')

    def test_no_unsupported_svg_geometry_silently_ignored(self):
        with self.assertRaisesRegex(AnalyticImportError, "strokes"):
            self.svg('<line x1="0" y1="0" x2="10" y2="0" stroke="black" stroke-width="4"/>')
        with self.assertRaisesRegex(AnalyticImportError, "strokes"):
            self.svg('<g stroke="red"><circle r="6" fill="none"/></g>')
        with self.assertRaisesRegex(AnalyticImportError, "unsupported SVG element"):
            self.svg('<use href="#shape"/>')

    def test_hidden_and_unpainted_svg_contours_do_not_add_material(self):
        region, _ = self.svg('<g visibility="hidden"><circle visibility="inherit" r="12"/></g>'
                             '<g fill-opacity="0"><circle r="10"/></g>'
                             '<circle r="4"/>')
        self.assertAlmostEqual(region.rings[0][0].data[1], 4.)

    def test_real_polygon_json_keeps_straight_edges(self):
        region, report = import_source(ROOT / "examples/pushany_inputs/c-shape.json")
        self.assertEqual([p.kind for p in region.rings[0]], ["line"] * 8)
        self.assertFalse(report["source_declares_analytic_geometry"])
        analytic, report = import_source(ROOT / "examples/pushany_shapes/analytic-circular-ring.json")
        self.assertTrue(report["source_declares_analytic_geometry"])
        self.assertEqual([ring[0].kind for ring in analytic.rings], ["circular_arc", "circular_arc"])
        self.assertEqual([float(ring[0].data[1]) for ring in analytic.rings], [60., 30.])

    def test_raster_circle_fit_reports_residuals_and_polygon_segments(self):
        image = np.full((126, 126), 255, dtype=np.uint8)
        cv2.circle(image, (64, 62), 43, 0, thickness=-1)
        cv2.circle(image, (64, 62), 20, 255, thickness=-1)
        region, report = self.raster(image)
        self.assertEqual([ring[0].kind for ring in region.rings], ["circular_arc", "circular_arc"])
        self.assertTrue(report["curve_semantics_uncertain"])
        self.assertEqual(report["foreground_rule"], "dark_otsu")
        self.assertEqual(report["morphology"], [])
        self.assertLessEqual(report["contour_fits"][0]["max_radial_error_px"], 1.05)
        image[:] = 255
        cv2.rectangle(image, (20, 15), (105, 83), 0, thickness=-1)
        region, _ = self.raster(image, ".jpg")
        self.assertEqual([p.kind for p in region.rings[0]], ["line"] * 4)
        image[:] = 255
        cv2.rectangle(image, (40, 40), (43, 44), 0, thickness=-1)
        region, _ = self.raster(image)
        primitive, = region.rings[0]
        self.assertEqual(primitive.kind, "polyline_fallback")
        np.testing.assert_allclose(primitive.points(0.0), primitive.points(1.0))

    def test_mixed_raster_boundary_keeps_straight_and_curved_parts(self):
        from pushany.analytic_geometry import build_asset

        image = np.full((150, 220), 255, dtype=np.uint8)
        cv2.rectangle(image, (50, 40), (160, 110), 0, thickness=-1)
        cv2.circle(image, (160, 75), 35, 0, thickness=-1)
        cv2.circle(image, (90, 75), 18, 255, thickness=-1)
        region, report = self.raster(image)
        self.assertEqual(len(region.rings), 2)
        kinds = [p.kind for p in region.rings[0]]
        self.assertIn("line", kinds)
        self.assertIn("circular_arc", kinds)
        self.assertEqual(region.rings[1][0].kind, "circular_arc")
        self.assertEqual(report["contour_fits"][0]["kind"], "segmented")
        asset = build_asset(region)
        self.assertEqual(asset.report["hole_count"], 1)

    def test_all_font_letters_keep_real_curve_semantics(self):
        try:
            import fontTools  # noqa: F401
        except ImportError:
            self.skipTest("fontTools is unavailable in the test environment")
        curves = "BCDGJOPQRSUabcdefghmnopqrstu y".replace(" ", "")
        for char in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghklmnopqrstuvwxyz":
            with self.subTest(char=char):
                region, report = import_source(FONT, character=char)
                segments = [p for ring in region.rings for p in ring]
                self.assertEqual(any(p.kind == "bezier" for p in segments), char in curves)
                self.assertTrue(all(len(p.data) == 3 for p in segments if p.kind == "bezier"))
                self.assertEqual(report["character"], char)
        for char in "ij":
            with self.subTest(char=char):
                with self.assertRaisesRegex(AnalyticImportError, "separate material components"):
                    import_source(FONT, character=char)

    def test_font_byte_hash_retained(self):
        try:
            import fontTools  # noqa: F401
        except ImportError:
            self.skipTest("fontTools is unavailable in the test environment")
        region, report = import_source(FONT, character="O")
        self.assertEqual(report["source_sha256"], hashlib.sha256(FONT.read_bytes()).hexdigest())
        self.assertEqual(len(region.rings), 2)
        self.assertTrue(all(p.kind == "bezier" for ring in region.rings for p in ring))


if __name__ == "__main__":
    unittest.main()
