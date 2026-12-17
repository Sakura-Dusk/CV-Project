"""Independent checks of the ideal score and prefix decision in the pilot."""
import itertools
import unittest

import numpy as np

from Project.probes.adaptive_flow_probe import distances, errors, frechet, recommend


class AdaptiveFlowProbeTest(unittest.TestCase):
    def test_rms_uses_material_points_with_offset_mean(self):
        rng = np.random.default_rng(25)
        points = rng.normal(size=(16, 2)) + [17, 2]
        poses = rng.normal(size=(3, 5, 3))
        refs = rng.normal(size=(4, 3))

        def apply(pose):
            x, y, angle = pose
            c, s = np.cos(angle), np.sin(angle)
            return points @ np.array([[c, s], [-s, c]]) + [x, y]

        d = distances(points, poses, refs)
        for i, j, k in np.ndindex(d.shape):
            delta = apply(poses[i, j]) - apply(refs[k])
            self.assertAlmostEqual(d[i, j, k], np.sqrt(np.mean(np.sum(delta**2, axis=1))))

    def test_all_prefixes_against_enumeration(self):
        d = np.random.default_rng(10).uniform(0, 5, (3, 4, 4))
        f = frechet(d)
        for t, k in itertools.product(range(4), repeat=2):
            def visit(a, b, worst):
                worst = np.maximum(worst, d[:, a, b])
                if (a, b) == (t, k):
                    yield worst
                for u, v in ((a+1, b), (a, b+1), (a+1, b+1)):
                    if u <= t and v <= k:
                        yield from visit(u, v, worst)
            np.testing.assert_allclose(f[:, t, k], np.min(list(visit(0, 0, 0)), axis=0))

    def test_joint_stop_and_no_initial_shortcut(self):
        d = np.array([[[0., .5], [1.7, 1.2], [3., 2.5], [.6, .1]]])
        # The early stop misses the endpoint and the late stop misses the path.
        f = frechet(d)
        self.assertAlmostEqual(errors(d, f)[0, 0], 1.2)
        self.assertEqual(recommend(errors(d, f)), (0, None))

    def test_mask_threshold_and_late_feasible_step(self):
        cost = np.array([[.1, 2.], [1.2, 1.3], [.4, 1.]])
        self.assertEqual(recommend(cost), (3, 0))
        self.assertEqual(recommend(cost, [False, True]), (3, 1))
        self.assertEqual(recommend(cost, [False, False]), (0, None))

    def test_identical_endpoints_with_detour(self):
        xy = np.array([[-1., 0.], [1., 0.]])
        straight = np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]])
        bent = straight.copy()
        bent[1, 1] = 4
        d = distances(xy, straight[None], bent)
        self.assertEqual(d[0, -1, -1], 0.)
        self.assertEqual(recommend(errors(d, frechet(d))), (0, None))


if __name__ == "__main__":
    unittest.main()
