import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from pushany.analytic_geometry import AnalyticConfig, Primitive, Region, build_asset, load_asset, save_asset


def lines(points):
    return tuple(Primitive("line", (a, b), str(i)) for i, (a, b) in
                 enumerate(zip(points, points[1:] + points[:1])))


def circle(radius=2., center=(0., 0.), sweep=2 * math.pi):
    return Primitive("circular_arc", (center, radius, 0., sweep), "native-circle")


class AnalyticGeometryTest(unittest.TestCase):
    def test_circle_ring_normals_mass_and_mesh(self):
        a = build_asset(Region(((circle(2, (100, -23)),), (circle(1, (100, -23)),))))
        np.testing.assert_allclose(a.centroid_source, (100, -23), atol=1e-10)
        self.assertEqual(a.report["corner_count"], 0)
        self.assertEqual(a.n_valid, 256)
        radial = a.points_local / np.linalg.norm(a.points_local, axis=1)[:, None]
        np.testing.assert_allclose(a.normals_local, radial * (1 - 2*a.candidates.ring_id[:, None]), atol=1e-12)
        R, r = np.array((2., 1.)) * a.source_to_local_scale
        self.assertAlmostEqual(a.area, math.pi * (R*R - r*r), places=8)
        self.assertAlmostEqual(a.moment, (R*R+r*r)/2, places=8)
        self.assertFalse(a.polygon.covers(Point(0, 0)))
        self.assertLess(unary_union([Polygon(p) for p in a.convex_parts]).symmetric_difference(a.polygon).area, 1e-9)
        self.assertEqual([len(m) for m in a.mesh_spans], [len(ring) for ring in a.rings])
        for rid in range(2):
            arc = a.candidates.arclength[a.candidates.ring_id == rid]
            length = a.report["rings"][rid]["arclength"]
            np.testing.assert_allclose(np.diff(np.r_[arc, arc[0] + length]), length / len(arc), atol=1e-11)

    def test_mesh_refines_without_changing_candidates_or_mass(self):
        region = Region(((circle(),),))
        coarse = build_asset(region)
        fine = build_asset(region, AnalyticConfig(mesh_error=.015, mesh_angle_degrees=5))
        self.assertLess(fine.report["boundary_hausdorff_error"], coarse.report["boundary_hausdorff_error"])
        self.assertNotEqual(coarse.mesh_hash, fine.mesh_hash)
        self.assertEqual(coarse.geometry_hash, fine.geometry_hash)
        self.assertEqual(coarse.sampling_hash, fine.sampling_hash)
        self.assertEqual(coarse.moment, fine.moment)
        np.testing.assert_array_equal(coarse.points_local, fine.points_local)

    def test_true_corners_and_parent_rows(self):
        t = [(-2, -2), (2, -2), (2, -1), (1, -1), (1, 2), (-1, 2), (-1, -1), (-2, -1)]
        asset = build_asset(Region((lines(t),)))
        c = asset.candidates
        self.assertEqual(asset.report["corner_count"], 8)
        self.assertEqual(asset.n_valid, 288)
        self.assertEqual(np.count_nonzero(c.corner_type == "concave"), 8)
        self.assertEqual(np.count_nonzero(c.corner_type == "convex"), 24)
        for cid in range(8):
            mask = c.corner_id == cid
            np.testing.assert_array_equal(c.direction_id[mask], np.arange(4))
            self.assertEqual(len(set(c.parent_index[mask])), 1)
            np.testing.assert_array_equal(c.points_local[mask], c.parent_points_local[c.parent_index[mask]])
            self.assertTrue(np.allclose(np.sum(c.normals_local[mask][1:] * c.normals_local[mask][:-1], axis=1),
                                        math.cos(math.pi/6)))
        hexagon = [(math.cos(k*math.pi/3), math.sin(k*math.pi/3)) for k in range(6)]
        self.assertEqual(build_asset(Region((lines(hexagon),))).n_valid, 274)

    def test_zero_endpoint_derivative_does_not_break_the_grid(self):
        ring = (Primitive("line", ((0, 0), (1, 0))),
                Primitive("bezier", ((1, 0), (1, 0), (128, 0))),
                *lines([(128, 0), (128, 128), (0, 128), (0, 0)])[:-1])
        asset = build_asset(Region((ring,)))
        self.assertEqual(asset.report["corner_count"], 4)
        self.assertTrue(np.isfinite(asset.normals_local).all())

    def test_tangent_bezier_join_and_parameter_ranges(self):
        ring = (
            Primitive("line", ((1, -1), (1, 1)), "right"),
            Primitive("bezier", ((1, 1), (1, 2), (-1, 2), (-1, 1)), "top"),
            Primitive("line", ((-1, 1), (-1, -1)), "left"),
            Primitive("bezier", ((-1, -1), (-1, -2), (1, -2), (1, -1)), "bottom"),
        )
        a = build_asset(Region((ring,)))
        self.assertEqual(a.report["corner_count"], 0)
        ids, params = a.candidates.primitive_id, a.candidates.parameter
        for j, p in enumerate(a.semantic.rings[0]):
            np.testing.assert_allclose(a.points_local[ids == j], p.points(params[ids == j]), atol=1e-12)
        for (pid, t0, t1), u, v in zip(a.mesh_spans[0], a.rings[0], np.roll(a.rings[0], -1, axis=0)):
            p = a.semantic.rings[0][int(pid)]
            np.testing.assert_allclose(p.points([t0, t1]), np.array([u, v]), atol=1e-10)

    def test_full_rotated_ellipse_scale_and_outward_normals(self):
        phi = .71
        p = Primitive("elliptic_arc", ((7., 4.), (2., 1.), phi, 1.234, -2 * math.pi))
        a = build_asset(Region(((p,),)))
        extents = 2 * np.sqrt([4 * np.cos(phi)**2 + np.sin(phi)**2, 4 * np.sin(phi)**2 + np.cos(phi)**2])
        self.assertAlmostEqual(np.linalg.norm(extents) * a.source_to_local_scale, a.config.length_scale)
        self.assertEqual(a.report["corner_count"], 0)
        self.assertTrue(np.all(np.sum(a.points_local * a.normals_local, axis=1) > 0))

    def test_reject_open_ring_invalid_hole_and_cusp(self):
        square = lines([(-2, -2), (2, -2), (2, 2), (-2, 2)])
        with self.assertRaisesRegex(ValueError, "Open"):
            build_asset(Region((square[:-1],)))
        with self.assertRaisesRegex(ValueError, "topology|strictly"):
            build_asset(Region((square, (circle(1, (1.8, 0)),))))
        bad = Primitive("bezier", ((0, 0), (2, 0), (1, 0)), "cusp")
        with self.assertRaisesRegex(ValueError, "derivative vanishes"):
            build_asset(Region(((bad, *lines([(1, 0), (1, 2), (0, 2), (0, 0)])[:-1]),)))

    def test_save_rebuild_and_reject_stale_data(self):
        with TemporaryDirectory() as root:
            target = Path(root, "circle")
            a = build_asset(Region(((circle(),),)))
            save_asset(a, target)
            b = load_asset(target)
            self.assertEqual(a.sampling_hash, b.sampling_hash)
            self.assertEqual(a.mesh_hash, b.mesh_hash)
            with self.assertRaises(FileExistsError):
                save_asset(a, target)
            meta = json.loads((target / "asset.json").read_text())
            meta["moment"] = 0
            (target / "asset.json").write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "Rebuilt moment"):
                load_asset(target)


if __name__ == "__main__":
    unittest.main()
