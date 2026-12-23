"""Regression tests for the training-free gym-pusht RGB frontend."""

from __future__ import annotations

import unittest

import numpy as np
from gym_pusht.envs import PushTEnv

from rgb_pose_frontend import (
    PushTRGBPoseEstimator,
    TemporalGoalPoseTracker,
    make_flow_contact_inputs,
    render_pusht_rgb_frame,
    rigid_flow,
    wrap_angle,
)
from pusht_adapter import PushTContactEnv
from pusht_flow_contact_viz import rgb_reset_request_state


class RGBPoseFrontendTest(unittest.TestCase):
    def test_pose_errors_on_rendered_resets(self) -> None:
        env = PushTEnv(obs_type="pixels", render_mode="rgb_array")
        estimator = PushTRGBPoseEstimator(
            canvas_size=512.0,
        )
        try:
            for seed in range(5):
                frame, _ = env.reset(seed=seed)
                estimate = estimator.estimate(frame)
                object_truth = np.array([*env.block.position, env.block.angle])
                pusher_truth = np.asarray(env.agent.position)
                self.assertLess(np.linalg.norm(estimate.object_pose[:2] - object_truth[:2]), 8.0)
                self.assertLess(abs(wrap_angle(estimate.object_pose[2] - object_truth[2])), 0.12)
                self.assertLess(np.linalg.norm(estimate.goal_pose - env.goal_pose), 12.0)
                self.assertLess(np.linalg.norm(estimate.pusher_pose - pusher_truth), 8.0)
        finally:
            env.close()

    def test_flow_conversion_matches_rigid_motion(self) -> None:
        points = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]], dtype=np.float32)
        source = np.array([100.0, 120.0, 0.3], dtype=np.float32)
        target = np.array([105.0, 117.0, 0.4], dtype=np.float32)
        source_rotation = np.array(
            [[np.cos(source[2]), -np.sin(source[2])], [np.sin(source[2]), np.cos(source[2])]],
            dtype=np.float32,
        )
        source_world = points @ source_rotation.T + source[:2]
        target_rotation = np.array(
            [[np.cos(target[2]), -np.sin(target[2])], [np.sin(target[2]), np.cos(target[2])]],
            dtype=np.float32,
        )
        target_world = points @ target_rotation.T + target[:2]
        expected = (target_world - source_world) @ source_rotation
        np.testing.assert_allclose(rigid_flow(points, source, target), expected, atol=1e-5)

    def test_flow_contact_input_bundle(self) -> None:
        env = PushTEnv(obs_type="pixels", render_mode="rgb_array")
        try:
            frame, _ = env.reset(seed=0)
            estimator = PushTRGBPoseEstimator()
            estimate = estimator.estimate(frame)
            points = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float32)
            normals = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
            bundle = make_flow_contact_inputs(
                estimate,
                points,
                normals,
                candidate_mask=np.array([True, False]),
                body_frame_shift=np.array([2.0, 3.0], dtype=np.float32),
            )
            self.assertEqual(bundle["flow_ref"].shape, points.shape)
            self.assertEqual(bundle["candidate_mask"].dtype, np.bool_)
            np.testing.assert_allclose(bundle["current_object_pose"], estimate.object_pose)
        finally:
            env.close()

    def test_simulator_rgb_frame_uses_current_physics_state(self) -> None:
        env = PushTEnv(obs_type="state", render_mode=None)
        try:
            env.reset(seed=0)
            frame = render_pusht_rgb_frame(env)
            estimator = PushTRGBPoseEstimator(
                canvas_size=512.0,
            )
            estimate = estimator.estimate(frame)
            actual = np.array([*env.block.position, env.block.angle], dtype=np.float32)
            self.assertLess(np.linalg.norm(estimate.object_pose[:2] - actual[:2]), 8.0)
            self.assertLess(np.linalg.norm(estimate.pusher_pose - np.asarray(env.agent.position)), 8.0)
        finally:
            env.close()

    def test_rgb_initial_reset_preserves_body_pose(self) -> None:
        env = PushTEnv(obs_type="state", render_mode=None)
        try:
            env.reset(seed=0)
            desired = np.array([390.0, 304.0, 240.0, 266.0, -2.9], dtype=np.float32)
            env.reset(options={"reset_to_state": rgb_reset_request_state(env, desired)})
            actual = np.array([*env.block.position, env.block.angle], dtype=np.float32)
            np.testing.assert_allclose(actual, desired[2:], atol=1e-3)
        finally:
            env.close()

    def test_temporal_goal_tracker_rejects_occluded_goal_registration(self) -> None:
        env = PushTEnv(obs_type="state", render_mode=None)
        goal = np.array([256.0, 256.0, np.pi / 4.0], dtype=np.float32)
        estimator = PushTRGBPoseEstimator(canvas_size=512.0)
        tracker = TemporalGoalPoseTracker(estimator)
        try:
            env.reset(seed=0)
            env.goal_pose = goal.copy()
            first_state = np.array([50.0, 50.0, 120.0, 120.0, 0.0], dtype=np.float32)
            env.reset(options={"reset_to_state": rgb_reset_request_state(env, first_state)})
            env.goal_pose = goal.copy()
            first = tracker.estimate(render_pusht_rgb_frame(env, image_size=512))
            locked = first.goal_pose.copy()

            occluded_state = np.array(
                [50.0, 50.0, 250.8, 252.1, 2.12], dtype=np.float32
            )
            env.reset(
                options={
                    "reset_to_state": rgb_reset_request_state(env, occluded_state)
                }
            )
            env.goal_pose = goal.copy()
            second = tracker.estimate(render_pusht_rgb_frame(env, image_size=512))
            np.testing.assert_allclose(second.goal_pose, locked, atol=1e-5)
            self.assertFalse(second.diagnostics["goal_tracker"]["accepted"])
        finally:
            env.close()

    def test_temporal_goal_tracker_global_initial_search_handles_partial_goal(self) -> None:
        """The first partially occluded target should lock to the full T pose."""

        env = PushTContactEnv(
            obs_type="state", render_mode=None, world_size=512.0, remove_walls=True
        )
        goal = np.array([256.0, 256.0, np.pi / 4.0], dtype=np.float32)
        estimator = PushTRGBPoseEstimator(canvas_size=512.0)
        tracker = TemporalGoalPoseTracker(estimator)
        try:
            env.reset(seed=0)
            state = np.array(
                [405.0, 256.0, 295.56546, 307.51846, 2.99517], dtype=np.float32
            )
            env.reset(options={"reset_to_state": rgb_reset_request_state(env, state)})
            env.goal_pose = goal.copy()
            estimate = tracker.estimate(render_pusht_rgb_frame(env, image_size=512))
            self.assertLess(np.linalg.norm(estimate.goal_pose[:2] - goal[:2]), 3.0)
            self.assertLess(abs(wrap_angle(estimate.goal_pose[2] - goal[2])), 0.08)
            self.assertTrue(estimate.diagnostics["goal_tracker"]["locked"])
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
