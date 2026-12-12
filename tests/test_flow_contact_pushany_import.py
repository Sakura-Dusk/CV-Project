"""验证 PNG/JPEG mask 与静态 SVG 的 ShapeAsset 导入合同。"""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flow_contact_pushany_geometry import GeometryConfig, load_shape_asset
from flow_contact_pushany_import import (
    ImportConfig, MultipleComponentsError, ShapeImportError, import_raster,
    import_shape, import_svg, save_imported_shape,
)


def write_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(path)


class RasterImportTests(unittest.TestCase):
    def test_bright_object_on_dark_background_and_hole(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ring.png"
            image = np.zeros((180, 220), dtype=np.uint8)
            cv2.rectangle(image, (25, 20), (195, 160), 255, -1)
            cv2.rectangle(image, (75, 55), (145, 125), 0, -1)
            write_image(path, image)
            imported = import_raster(path)
            self.assertEqual(imported.source_format, "png")
            self.assertEqual(len(imported.asset.rings), 2)
            self.assertEqual(imported.asset.points_local.shape, (256, 2))
            self.assertTrue(imported.asset.geom_valid_mask.all())
            self.assertEqual(imported.report["mask_mode"], "bright")

    def test_dark_object_on_bright_background_auto_inverts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dark.jpg"
            image = np.full((160, 200), 255, dtype=np.uint8)
            cv2.circle(image, (100, 80), 45, 0, -1)
            write_image(path, image)
            imported = import_raster(path)
            self.assertEqual(imported.source_format, "jpeg")
            self.assertEqual(imported.report["mask_mode"], "dark")
            self.assertEqual(imported.asset.points_local.shape, (256, 2))

    def test_alpha_channel_has_priority_when_background_is_transparent(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "alpha.png"
            image = np.zeros((160, 160, 4), dtype=np.uint8)
            image[:, :, :3] = [20, 20, 220]
            cv2.circle(image, (80, 80), 50, (20, 20, 220, 255), -1)
            write_image(path, image)
            imported = import_raster(path)
            self.assertEqual(imported.report["mask_mode"], "alpha")
            self.assertEqual(imported.report["channels"], 4)

    def test_multiple_components_require_explicit_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "two.png"
            image = np.zeros((160, 200), dtype=np.uint8)
            cv2.rectangle(image, (15, 20), (70, 130), 255, -1)
            cv2.circle(image, (150, 80), 35, 255, -1)
            write_image(path, image)
            with self.assertRaises(MultipleComponentsError) as context:
                import_raster(path)
            self.assertEqual(len(context.exception.components), 2)
            imported = import_raster(path, config=ImportConfig(component_index=1))
            self.assertEqual(imported.report["selected_component_index"], 1)

    def test_explicit_morphology_is_recorded_and_source_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mask.png"
            image = np.zeros((128, 128), dtype=np.uint8)
            cv2.rectangle(image, (20, 20), (108, 108), 255, -1)
            image[64, 64] = 0
            write_image(path, image)
            imported = import_raster(path, config=ImportConfig(close_iterations=1))
            target = Path(tmp) / "asset"
            save_imported_shape(imported, target)
            loaded = load_shape_asset(target)
            self.assertEqual(loaded.geometry_hash, imported.asset.geometry_hash)
            self.assertEqual((target / path.name).read_bytes(), path.read_bytes())
            report = json.loads((target / "import_report.json").read_text())
            self.assertEqual(report["import_config"]["close_iterations"], 1)
            self.assertTrue((target / "import_preview.png").exists())

    def test_empty_and_uniform_images_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, image in (("empty.png", np.zeros((20, 20), np.uint8)),
                                ("uniform.png", np.full((20, 20), 128, np.uint8))):
                path = Path(tmp) / name; write_image(path, image)
                with self.subTest(name=name), self.assertRaises(ShapeImportError):
                    import_raster(path)


class SVGImportTests(unittest.TestCase):
    def write_svg(self, directory, text):
        path = Path(directory) / "shape.svg"
        path.write_text(text)
        return path

    def test_rect_transform_and_circle_union(self):
        svg = '''<svg xmlns="http://www.w3.org/2000/svg"><g transform="translate(10,20) scale(2)">
          <rect x="0" y="0" width="40" height="60"/><circle cx="20" cy="30" r="10"/>
        </g></svg>'''
        with tempfile.TemporaryDirectory() as tmp:
            imported = import_svg(self.write_svg(tmp, svg))
            self.assertEqual(imported.source_format, "svg")
            self.assertEqual(len(imported.asset.rings), 1)
            self.assertEqual(imported.asset.points_local.shape, (256, 2))
            self.assertEqual(imported.report["svg_ring_count"], 2)

    def test_path_curves_and_nested_subpath_preserve_hole(self):
        svg = '''<svg xmlns="http://www.w3.org/2000/svg"><path fill-rule="evenodd"
          d="M 0 0 L 100 0 L 100 100 L 0 100 Z
             M 25 25 C 25 10 75 10 75 25 Q 75 75 25 75 Z"/></svg>'''
        with tempfile.TemporaryDirectory() as tmp:
            imported = import_svg(self.write_svg(tmp, svg))
            self.assertEqual(len(imported.asset.rings), 2)
            self.assertEqual(imported.asset.points_local.shape, (256, 2))
            self.assertTrue(imported.asset.geom_valid_mask.all())

    def test_multiple_svg_shapes_require_explicit_single_material_region(self):
        svg = '<svg xmlns="http://www.w3.org/2000/svg"><rect width="20" height="20"/><rect x="80" width="20" height="20"/></svg>'
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(MultipleComponentsError):
                import_svg(self.write_svg(tmp, svg))

    def test_open_lines_arcs_scripts_and_external_entities_are_rejected(self):
        cases = [
            '<svg xmlns="http://www.w3.org/2000/svg"><line x1="0" y1="0" x2="10" y2="10"/></svg>',
            '<svg xmlns="http://www.w3.org/2000/svg"><path d="M0 0 A10 10 0 0 1 20 0 Z"/></svg>',
            '<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>',
            '<!DOCTYPE svg [<!ENTITY x SYSTEM "file:///tmp/x">]><svg>&x;</svg>',
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for index, text in enumerate(cases):
                with self.subTest(index=index), self.assertRaises(ShapeImportError):
                    import_svg(self.write_svg(tmp, text))

    def test_bad_svg_and_unsupported_extension_are_actionable(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ShapeImportError):
                import_svg(self.write_svg(tmp, '<svg><path></svg>'))
            path = Path(tmp) / "shape.txt"; path.write_text("shape")
            with self.assertRaises(ShapeImportError):
                import_shape(path)

    def test_svg_source_round_trip_and_metadata(self):
        svg = '<svg xmlns="http://www.w3.org/2000/svg"><rect x="0" y="0" width="80" height="40"/></svg>'
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_svg(tmp, svg); imported = import_shape(path)
            target = Path(tmp) / "asset"; save_imported_shape(imported, target)
            loaded = load_shape_asset(target)
            self.assertEqual(loaded.geometry_hash, imported.asset.geometry_hash)
            self.assertEqual((target / "shape.svg").read_bytes(), path.read_bytes())
            self.assertEqual(json.loads((target / "asset.json").read_text())["source_file"], "shape.svg")


class ImportConfigTests(unittest.TestCase):
    def test_invalid_import_config(self):
        for kwargs in (dict(threshold=256), dict(foreground="unknown"),
                       dict(component_index=-1), dict(close_iterations=-1),
                       dict(svg_curve_steps=1)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ImportConfig(**kwargs)


if __name__ == "__main__":
    unittest.main()
