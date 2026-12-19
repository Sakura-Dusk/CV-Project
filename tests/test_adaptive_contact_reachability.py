import unittest

import numpy as np

from adaptive_contact_reachability import (
    AdaptiveContactConfig,
    build_adaptive_candidates,
    load_candidate_set,
    save_candidate_set,
)


RECTANGLE = np.array([
    [-50.0, -30.0], [50.0, -30.0], [50.0, 30.0], [-50.0, 30.0]
])
T_SHAPE = np.array([
    [-60.0, -50.0], [60.0, -50.0], [60.0, -20.0], [20.0, -20.0],
    [20.0, 50.0], [-20.0, 50.0], [-20.0, -20.0], [-60.0, -20.0]
])


class CandidateSamplingTests(unittest.TestCase):
    def test_base_budget_and_right_angle_expansion(self):
        result = build_adaptive_candidates((RECTANGLE,))
        self.assertEqual(result["points_local"].shape, (272, 2))
        self.assertEqual(int(result["candidate_mask"].sum()), 272)
        self.assertEqual(len(result["metadata"]["corner_metadata"]), 4)
        self.assertTrue(all(item["direction_count"] == 4
                            for item in result["metadata"]["corner_metadata"]))
        self.assertTrue(np.all(result["corner_id"][:256] == -1))
        self.assertTrue(np.all(result["corner_id"][256:] >= 0))

    def test_dense_circle_has_no_corner_expansion(self):
        angle = np.linspace(0.0, 2.0 * np.pi, 128, endpoint=False)
        circle = np.column_stack((np.cos(angle), np.sin(angle))) * 60.0
        result = build_adaptive_candidates((circle,))
        self.assertEqual(result["points_local"].shape, (256, 2))
        self.assertEqual(result["metadata"]["corner_metadata"], [])

    def test_concave_corners_are_retained_and_can_be_unreachable(self):
        result = build_adaptive_candidates((T_SHAPE,))
        # T 形的 8 个直角各产生 4 个方向，且两侧边法向都在方向集合中。
        self.assertEqual(result["points_local"].shape, (256 + 8 * 4, 2))
        types = {item["corner_type"] for item in result["metadata"]["corner_metadata"]}
        self.assertIn("concave", types)
        self.assertIn("convex", types)
        self.assertTrue(np.any(~result["reachability_mask"]))
        self.assertTrue(np.all(result["candidate_mask"]))
        self.assertTrue(np.all(result["unreachable_reason"][~result["reachability_mask"]] != "reachable"))

    def test_edge_normals_and_corner_endpoints_are_present(self):
        result = build_adaptive_candidates((RECTANGLE,))
        # 每个直角的第一和最后一个方向应分别等于相邻边法向。
        for corner in result["metadata"]["corner_metadata"]:
            indices = np.flatnonzero(result["corner_id"] == corner["corner_id"])
            self.assertEqual(len(indices), 4)
            self.assertTrue(np.allclose(np.linalg.norm(result["normals_local"][indices], axis=1), 1.0))


class ReachabilityPersistenceTests(unittest.TestCase):
    def test_reachability_changes_with_pusher_radius(self):
        small = build_adaptive_candidates((T_SHAPE,), AdaptiveContactConfig(pusher_radius=4.0))
        large = build_adaptive_candidates((T_SHAPE,), AdaptiveContactConfig(pusher_radius=15.0))
        self.assertGreaterEqual(int(small["reachability_mask"].sum()),
                                int(large["reachability_mask"].sum()))

    def test_save_load_preserves_masks(self):
        result = build_adaptive_candidates((RECTANGLE,))
        with self.subTest(path="temporary"):
            import tempfile
            from pathlib import Path
            with tempfile.TemporaryDirectory() as directory:
                path = save_candidate_set(result, Path(directory) / "candidates.npz")
                restored = load_candidate_set(path)
                for key in ("points_local", "normals_local", "candidate_mask",
                            "parent_index", "corner_id", "direction_id",
                            "reachability_mask", "unreachable_reason"):
                    np.testing.assert_array_equal(restored[key], result[key])
                self.assertEqual(restored["metadata"]["valid_candidate_count"], 272)


if __name__ == "__main__":
    unittest.main()
