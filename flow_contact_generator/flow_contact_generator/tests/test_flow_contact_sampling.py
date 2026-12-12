"""Regression for table-scale goals independent of the one-step reference."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "clients/flow_contact_data"))
from collect import DISTANCE_BANDS, probe_geometry, sample_scene, scene_fits, transform
from batch import random_scene


class GlobalPoseSamplingTest(unittest.TestCase):
    def test_random_batch_uses_independent_draws_keyed_by_scene_id(self):
        planner = Mock()
        planner.center = np.array([-1.685345, 41.127547])
        planner.short_goal.side_effect = lambda a, b: (np.stack((a, b)), a)
        # Accept every proposal here so the result must equal the first pair,
        # regardless of its distance, yaw change or the order of scene IDs.
        with patch("batch.scene_fits", return_value=True):
            for i in (99, 1, 0, 99):
                seed = 20261210
                start, goal, path, _, count, failures = random_scene(i, seed, planner, None, None)
                rng = np.random.default_rng([seed, i])
                centers = rng.uniform(7, 504, (2, 2))
                angles = rng.uniform(-np.pi, np.pi, 2)
                for pose, center, angle in zip((start, goal), centers, angles):
                    np.testing.assert_allclose(transform(planner.center, pose), center)
                    self.assertEqual(pose[2], angle)
                np.testing.assert_array_equal(path, np.stack((start, goal)))
                self.assertEqual((count, failures), (1, 0))

    def test_distance_quotas_apply_to_final_goal_sent_to_bitstar(self):
        _, _, ready, end, _ = probe_geometry()
        planner = Mock()
        planner.center = np.array([-1.685345, 41.127547])
        planner.short_goal.side_effect = lambda start, goal: (np.stack((start, goal)), start.copy())
        labels = []
        for i in range(6):
            start, goal, path, step, band, failures = sample_scene(i, 41, planner, ready, end)
            distance = np.linalg.norm(transform(planner.center, goal) - transform(planner.center, start))
            low, high = DISTANCE_BANDS[band]
            self.assertGreaterEqual(distance, low)
            if high is not None:
                self.assertLess(distance, high)
            self.assertTrue(scene_fits(start, goal, ready, end))
            np.testing.assert_array_equal(path[-1], goal)
            np.testing.assert_array_equal(step, start)
            self.assertEqual(failures, 0)
            labels.append(band)
        self.assertCountEqual(labels, ["near", "medium", "far", "far", "across", "across"])
        self.assertEqual(planner.short_goal.call_count, 6)


if __name__ == "__main__":
    unittest.main()
