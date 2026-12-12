"""Check the text contract between the Python adapter and the C++ BIT* planner."""
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "clients/contact_peers"))
from yuan_rollout import BitstarReference, POINTS, Yuan


class BitstarProtocolTest(unittest.TestCase):
    def test_first_step_follows_intermediate_waypoint_for_a_distant_goal(self):
        start = np.array([110., 120., 3.1])
        waypoint = np.array([110., 200., -2.5])
        final = np.array([401., 120., 2.2])
        planner = SimpleNamespace(center=np.zeros(2), path=lambda s, g: np.array([s, waypoint, g]))
        path, step = BitstarReference.short_goal(planner, start, final)
        np.testing.assert_array_equal(path[-1], final)
        np.testing.assert_allclose(step, [110., 137., 3.31], atol=1e-12, rtol=0)

    def test_count_is_integer_and_all_xy_pairs_round_trip(self):
        planner = SimpleNamespace(center=np.array([1.25, 52.75]), plan_bin="plan")
        start = np.array([160., 205., .25])
        goal = np.array([256., 256., .5])
        reply = subprocess.CompletedProcess(["plan"], 0, "0.5 0.5 0\n0.6 0.6 0.5\n", "")
        with patch("yuan_rollout.subprocess.run", return_value=reply) as run:
            Yuan.path(planner, start, goal)
        fields = run.call_args.kwargs["input"].split()
        self.assertEqual(fields[6], str(len(POINTS)))
        self.assertEqual(len(fields), 7 + 2 * int(fields[6]))
        xy = np.array(fields[7:], dtype=float).reshape(-1, 2)
        np.testing.assert_array_equal(xy, (POINTS - planner.center) / 512)


if __name__ == "__main__":
    unittest.main()
