"""PushAnyContactEnv 的物理、Gymnasium、coverage 和渲染集成测试。"""

import os
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pymunk
from shapely.geometry import Polygon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flow_contact_pushany_geometry import GeometryConfig, build_shape_asset
from flow_contact_pushany_import import import_shape
from pushany_env import PushAnyContactEnv


RECTANGLE = [[-60, -40], [60, -40], [60, 40], [-60, 40]]
RING = [[-60, -60], [60, -60], [60, 60], [-60, 60]]
RING_HOLE = [[-30, -30], [-30, 30], [30, 30], [30, -30]]
ELL = [[-60, -60], [60, -60], [60, -20], [-20, -20], [-20, 60], [-60, 60]]


def make_asset(outer=RECTANGLE, holes=(), config=None):
    return build_shape_asset(outer, holes, config=config)


class EnvironmentConstructionTests(unittest.TestCase):
    def test_shape_asset_creates_one_body_with_all_convex_parts_and_no_walls(self):
        asset = make_asset(RING, [RING_HOLE])
        env = PushAnyContactEnv(asset, render_mode="rgb_array")
        try:
            self.assertEqual(env.block.body_type, pymunk.Body.DYNAMIC)
            self.assertEqual(len(env.block.shapes), len(asset.convex_parts))
            self.assertEqual(len(env.space.static_body.shapes), 0)
            self.assertAlmostEqual(env.block.mass, asset.mass)
            self.assertAlmostEqual(env.block.moment, asset.moment)
            self.assertTrue(all(shape.friction == 0 for shape in env.block.shapes))
            self.assertEqual(env.agent_shape.radius, asset.config.pusher_radius)
            self.assertEqual(env.agent_shape.friction, 0)
        finally:
            env.close()

    def test_constructor_accepts_saved_asset_directory_and_rejects_unavailable_exterior(self):
        imported = import_shape("examples/pushany_inputs/ring.svg")
        with tempfile.TemporaryDirectory() as tmp:
            from flow_contact_pushany_geometry import save_shape_asset
            path = save_shape_asset(imported.asset, Path(tmp) / "asset")
            env = PushAnyContactEnv(path)
            env.close()
        unavailable = make_asset(config=GeometryConfig(corner_margin=1000))
        with self.assertRaisesRegex(ValueError, "256"):
            PushAnyContactEnv(unavailable)


class ResetAndObservationTests(unittest.TestCase):
    def test_reset_has_no_hidden_physics_step_and_is_deterministic(self):
        env = PushAnyContactEnv(make_asset(), render_mode="rgb_array")
        try:
            observation, info = env.reset(seed=17)
            expected = np.array([100, 100, 256, 256, 0], dtype=np.float64)
            np.testing.assert_array_equal(observation, expected)
            np.testing.assert_array_equal(env._full_state()[[3, 4, 5, 9, 10, 11]], 0)
            self.assertEqual(len(env.state_history), 1)
            self.assertEqual(len(env.substep_history), 0)
            self.assertEqual(info["n_contacts"], 0)
            self.assertEqual(info["active_contact_policy"], "exterior_only")
            second, second_info = env.reset(seed=17)
            np.testing.assert_array_equal(second, observation)
            self.assertAlmostEqual(second_info["coverage"], 1.0)
        finally:
            env.close()

    def test_state_and_candidate_observations_have_stable_contracts(self):
        state_env = PushAnyContactEnv(make_asset(), obs_type="state")
        try:
            state, _ = state_env.reset()
            self.assertEqual(state.shape, (5,))
            self.assertTrue(state_env.observation_space.contains(state))
        finally:
            state_env.close()
        candidate_env = PushAnyContactEnv(make_asset(RING, [RING_HOLE]), obs_type="environment_state_agent_pos")
        try:
            observation, _ = candidate_env.reset()
            self.assertEqual(observation["environment_state"].shape, (512,))
            self.assertEqual(observation["agent_pos"].shape, (2,))
            self.assertTrue(candidate_env.observation_space.contains(observation))
            np.testing.assert_allclose(observation["environment_state"].reshape(256, 2),
                                       candidate_env.candidate_points_world())
        finally:
            candidate_env.close()

    def test_pixel_observation_and_rgb_render_are_finite(self):
        env = PushAnyContactEnv(make_asset(), obs_type="pixels", render_mode="rgb_array",
                                observation_width=80, observation_height=64)
        try:
            pixels, _ = env.reset()
            self.assertEqual(pixels.shape, (64, 80, 3))
            self.assertEqual(pixels.dtype, np.uint8)
            rendered = env.render()
            self.assertEqual(rendered.shape, (680, 680, 3))
            self.assertTrue(np.isfinite(rendered).all())
        finally:
            env.close()


class PhysicsAndCoverageTests(unittest.TestCase):
    def test_step_uses_three_physics_substeps_and_returns_gymnasium_five_tuple(self):
        env = PushAnyContactEnv(make_asset())
        try:
            env.reset()
            result = env.step([120, 120])
            self.assertEqual(len(result), 5)
            observation, reward, terminated, truncated, info = result
            self.assertEqual(observation.shape, (5,))
            self.assertTrue(np.isfinite(observation).all())
            self.assertTrue(np.isfinite(reward))
            self.assertIsInstance(terminated, bool)
            self.assertIs(truncated, False)
            self.assertEqual(len(env.substep_history), env.n_substeps)
            self.assertEqual(len(env.state_history), 2)
            self.assertEqual(len(env.action_history), 1)
            self.assertEqual(info["n_contacts"], 0)
        finally:
            env.close()

    def test_outer_candidate_approach_establishes_contact_and_moves_concave_shape(self):
        asset = make_asset(ELL)
        object_pose = np.array([256.0, 256.0, 0.0])
        point, normal = asset.points_local[0], asset.normals_local[0]
        pre_world = object_pose[:2] + point + 17.0 * normal
        env = PushAnyContactEnv(asset, object_pose=object_pose, tool_pose=[*pre_world, 0],
                                goal_pose=object_pose, render_mode="rgb_array")
        try:
            env.reset(options={"tool_pose": [*pre_world, 0]})
            initial = env.current_pose().copy()
            hit = False
            for index in range(25):
                result = env.step(pre_world - normal * ((index + 1) * 0.3))
                hit |= result[4]["n_contacts"] > 0
                if hit:
                    break
            self.assertTrue(hit)
            self.assertGreater(len(env.contact_events), 0)
            self.assertGreater(np.linalg.norm(env.current_pose()[:2] - initial[:2]), 0.01)
            for event in env.contact_events:
                self.assertEqual(event.object_point.shape, (2,))
                self.assertAlmostEqual(np.linalg.norm(event.normal_object_to_tool), 1.0, places=5)
                self.assertTrue(np.isfinite(event.impulse_on_object).all())
        finally:
            env.close()

    def test_coverage_uses_complete_hole_geometry_and_clamps_to_one(self):
        asset = make_asset(RING, [RING_HOLE])
        env = PushAnyContactEnv(asset, object_pose=[256, 256, 0], goal_pose=[256, 256, 0])
        try:
            env.reset()
            self.assertEqual(env.coverage(), 1.0)
            env.goal_pose = np.array([1000.0, 1000.0, 0.0])
            self.assertEqual(env.coverage(), 0.0)
            target = np.array([256.0, 256.0, np.pi / 2])
            env.reset(options={"goal_pose": target})
            expected = env._polygon_at(env.current_pose()).intersection(env._polygon_at(target)).area / env._polygon_at(target).area
            self.assertAlmostEqual(env.coverage(), expected)
            self.assertLessEqual(env.coverage(), 1.0)
        finally:
            env.close()

    def test_reset_options_change_object_tool_and_goal_without_integrating(self):
        env = PushAnyContactEnv(make_asset())
        try:
            options = {"object_pose": [220, 210, .4], "tool_pose": [80, 90, .2], "goal_pose": [250, 260, -.3]}
            observation, info = env.reset(options=options)
            np.testing.assert_allclose(info["object_pose"], options["object_pose"])
            np.testing.assert_allclose(info["tool_pose"], options["tool_pose"])
            np.testing.assert_allclose(info["goal_pose"], options["goal_pose"])
            self.assertEqual(len(env.substep_history), 0)
            np.testing.assert_allclose(observation[:4], [80, 90, 220, 210])
        finally:
            env.close()


class EpisodeTests(unittest.TestCase):
    def test_save_episode_contains_substep_trace_and_contact_columns(self):
        asset = make_asset()
        point, normal = asset.points_local[0], asset.normals_local[0]
        pre = np.array([256, 256]) + point + 17 * normal
        env = PushAnyContactEnv(asset, tool_pose=[*pre, 0])
        try:
            env.reset(options={"tool_pose": [*pre, 0]})
            for i in range(20):
                env.step(pre - normal * ((i + 1) * .3))
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "episode.npz"
                env.save_episode(path)
                with np.load(path, allow_pickle=False) as saved:
                    self.assertEqual(saved["states"].shape[0], len(env.state_history))
                    self.assertEqual(saved["substep_states"].shape[0], len(env.substep_history))
                    self.assertEqual(saved["actions"].shape[0] + 1, saved["states"].shape[0])
                    self.assertEqual(saved["contacts"].shape[1], 10)
                    for key in saved.files:
                        self.assertTrue(np.isfinite(saved[key]).all(), key)
        finally:
            env.close()

    def test_reset_clears_old_contacts_and_trajectory(self):
        env = PushAnyContactEnv(make_asset())
        try:
            env.reset(); env.step([110, 110]); env.contact_events.append(None)
            env.reset()
            self.assertEqual(env.contact_events, [])
            self.assertEqual(len(env.state_history), 1)
            self.assertEqual(len(env.action_history), 0)
            self.assertEqual(len(env.substep_history), 0)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
