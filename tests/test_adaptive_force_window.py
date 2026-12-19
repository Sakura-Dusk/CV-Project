"""Exercise the feedback viewer's selection and continuation policy without a checkpoint."""

import os
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

import feedback_pusht_baseline as feedback
import pusht_flow_contact_viz as viz


class AdaptiveForceWindowTests(unittest.TestCase):
    # Candidate 0 wins the first individual query, but 1 wins the window.
    window_scores = [(0.95, 0.4)] + [(0.1, 0.95)] * 3
    points = np.array([[-15, 30], [15, 30]], dtype=np.float32)

    def run_windows(self, scores, windows=1, failure=None):
        with patch.object(sys, "argv", [
            "viz", "--env", "feedback", "--push-backend", "force",
            "--adaptive-policy", "waypoint", "--flow-planner", "linear", "--auto-replan", "--max-replans", str(windows),
        ]):
            args = viz.parse_args()
        model = Mock(side_effect=[
            {"contact_score": torch.tensor([row], dtype=torch.float32)}
            for row in scores
        ])
        pushes = []

        def push(env, contact, target, **kwargs):
            # Deliver a measured pose just inside tolerance, distinct from the waypoint.
            env.block.angle = float(target[2])
            env.block.position = (float(target[0]) + 1, float(target[1]))
            pose = env.current_pose().copy()
            pushes.append((contact, target.copy(), pose))
            return {
                "status": failure or "direct_force_target_reached",
                "pose": pose,
                "steps": 1,
            }

        with (
            patch.dict(os.environ, SDL_VIDEODRIVER="dummy"),
            patch.object(feedback, "run_direct_force_flow_target", side_effect=push),
            patch.object(viz, "predict_single_flow_scores", wraps=viz.predict_single_flow_scores) as rescore,
        ):
            viz.run_feedback_viewer(
                args, model, 0, self.points,
                np.array([[0, 1], [0, 1]], dtype=np.float32),
                np.zeros(2, dtype=np.float32),
                np.array([True, False]),  # Physical pusher mask must not veto point 1.
                self.points, torch.device("cpu"),
            )
        self.assertEqual(model.call_count, len(scores))
        return pushes, rescore.call_args_list

    def test_keep_weighted_winner_for_four_flows_then_reselect(self):
        pushes, queries = self.run_windows(
            self.window_scores + [(0.99, 0.6)] * 3 + [(0.9, 0.1)] * 4 + [(0.2, 0.99)],
            windows=2,
        )
        self.assertEqual(len(pushes), 5)
        self.assertEqual(len(queries), 4)
        np.testing.assert_array_equal(pushes[0][0].point_local, self.points[1])
        for step in range(1, 4):
            self.assertIs(pushes[step][0], pushes[0][0])
            np.testing.assert_array_equal(queries[step - 1].args[1], pushes[step - 1][2])
            np.testing.assert_array_equal(queries[step - 1].args[2], pushes[step][1])
        np.testing.assert_array_equal(pushes[4][0].point_local, self.points[0])

    def test_low_or_equal_score_ends_window_even_with_a_better_candidate(self):
        for score in (0.4703, 0.5):
            with self.subTest(score=score):
                pushes, queries = self.run_windows(self.window_scores + [(0.99, score)])
                self.assertEqual(len(pushes), 1)
                self.assertEqual(len(queries), 1)
                np.testing.assert_array_equal(pushes[0][0].point_local, self.points[1])

    def test_unfinished_flow_never_advances_or_switches(self):
        for status in ("direct_force_timeout", "direct_force_stalled"):
            with self.subTest(status=status):
                pushes, queries = self.run_windows(self.window_scores, failure=status)
                self.assertEqual(len(pushes), 1)
                self.assertFalse(queries)
                np.testing.assert_array_equal(pushes[0][0].point_local, self.points[1])
