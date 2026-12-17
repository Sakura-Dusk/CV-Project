"""Finite-radius Action and continuous Gym tests for analytic assets."""

import math
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import gymnasium as gym
import numpy as np
import pymunk

from pushany.analytic_env import (
    PHASE_TRANSFER, prepare_tool_actions, rollout_tool_action, save_tool_rollout,
)
from pushany.analytic_geometry import AnalyticConfig, Primitive, Region, build_asset, save_asset
from pushany_env import PushAnyContactEvent, _rotation


def _cubic_ellipse(rx, ry):
    k = 4 / 3 * (math.sqrt(2) - 1)
    unit = np.array(((1, 0), (1, k), (k, 1), (0, 1)))
    return tuple(Primitive("bezier", tuple(unit @ _rotation(i * math.pi / 2).T * (rx, ry)))
                 for i in range(4))


def _lines(points):
    return tuple(Primitive("line", (a, b)) for a, b in zip(points, (*points[1:], points[0])))


class AnalyticActionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.region = Region((_cubic_ellipse(60, 64), _cubic_ellipse(25, 38)))
        cls.asset = build_asset(cls.region)
        cls.plan = prepare_tool_actions(cls.asset)
        good = cls.plan.action_mask
        cls.right = int(np.argmin(np.linalg.norm(cls.asset.normals_local - (1, 0), axis=1)
                                  + np.where(good, 0, 10)))
        cls.hole = int(np.flatnonzero(cls.asset.candidates.ring_id == 1)[0])

    def test_raw_gym_reuses_physical_shapes_and_valid_observation(self):
        with TemporaryDirectory() as tmp:
            path = save_asset(self.asset, Path(tmp) / "asset")
            with gym.make("PushAnyAnalyticRaw-v0", shape_asset=path,
                          obs_type="environment_state_agent_pos", show_mesh=True,
                          render_mode="rgb_array") as env:
                obs, info = env.reset(seed=9)
                raw = env.unwrapped
                self.assertTrue(env.observation_space.contains(obs))
                self.assertEqual(info["shape_mesh_hash"], self.asset.mesh_hash)
                self.assertEqual(len(raw.block.shapes), len(self.asset.convex_parts))
                self.assertEqual(raw.block.body_type, pymunk.Body.DYNAMIC)
                self.assertEqual(raw.agent_shape.radius, self.asset.config.pusher_radius)
                self.assertAlmostEqual(raw.block.moment, self.asset.moment)
                self.assertEqual(raw.boundary_points_world().shape, (256, 2))
                env.step(np.array((102, 110), dtype=np.float32))
                again, _ = env.reset(seed=9)
                np.testing.assert_array_equal(obs["agent_pos"], again["agent_pos"])
                pixels = env.render()
                self.assertEqual(pixels.shape, (680, 680, 3))
                self.assertGreater(int(pixels.max()) - int(pixels.min()), 20)

    def test_masks_distinguish_enclosed_candidates_and_padding(self):
        with gym.make("PushAnyAnalyticAction-v0", shape_asset=self.asset, n_max=285,
                      goal_pose=(236., 256., 0.)) as env:
            obs, info = env.reset(seed=9)
            self.assertTrue(env.observation_space.contains(obs))
            self.assertEqual(info["n_valid"], 256)
            self.assertEqual(int(obs["candidate_mask"].sum()), 256)
            self.assertTrue(obs["candidate_mask"][self.hole])
            self.assertFalse(obs["action_mask"][self.hole])
            self.assertTrue(obs["action_mask"][self.right])
            self.assertEqual(info["action_reasons"][self.hole], "enclosed_hole")
            self.assertEqual(env.step(self.hole)[-1]["status"], "enclosed_hole")
            env.reset()
            _, reward, term, trunc, info = env.step(280)
            self.assertTrue(term)
            self.assertFalse(trunc)
            self.assertEqual(reward, 0)
            self.assertEqual(info["status"], "padding")
            env.reset()
            _, reward, _, _, info = env.step(self.right)
            self.assertEqual(info["status"], "ok")
            self.assertEqual(info["coverage_geometry"], "analytic_reference")
            self.assertGreater(reward, info["coverage_initial"])
            self.assertGreater(len(env.unwrapped.last_rollout.arrays["contact_substep"]), 1)

    def test_real_push_is_stable_across_two_different_meshes(self):
        fine = build_asset(self.region, replace(AnalyticConfig(), mesh_error=.02))
        self.assertNotEqual(self.asset.mesh_hash, fine.mesh_hash)
        self.assertEqual(self.asset.sampling_hash, fine.sampling_hash)
        pose = np.array((256., 256., .21))
        a = rollout_tool_action(self.asset, self.right, object_pose=pose, seed=11, plan=self.plan)
        b = rollout_tool_action(fine, self.right, object_pose=pose, seed=11)
        self.assertEqual(a.metadata["status"], "ok")
        self.assertEqual(b.metadata["status"], "ok")
        self.assertLessEqual(abs(a.metadata["first_contact_time"] - b.metadata["first_contact_time"]), .02)
        aa, bb = map(lambda x: x.metadata["first_contacts"][0], (a, b))
        self.assertEqual(aa["ring_id"], 0)
        self.assertEqual(bb["ring_id"], 0)
        self.assertLess(abs(aa["normal_error_deg"] - bb["normal_error_deg"]), 6.)
        self.assertLess(np.linalg.norm(np.subtract(aa["point_local"], bb["point_local"])), 2.)
        np.testing.assert_allclose(a.arrays["states"][-1, 6:8], b.arrays["states"][-1, 6:8], atol=.75)
        self.assertLess(abs(a.arrays["states"][-1, 8] - b.arrays["states"][-1, 8]), .03)
        self.assertGreater(np.linalg.norm(a.arrays["states"][-1, 6:8] - pose[:2]), 10.)
        with TemporaryDirectory() as tmp:
            path = save_tool_rollout(a, Path(tmp) / "response")
            self.assertTrue((path / "rollout.json").exists())
            with np.load(path / "trajectory.npz") as data:
                np.testing.assert_array_equal(data["states"], a.arrays["states"])

    def test_supplied_tool_start_path_is_checked_and_actually_traveled(self):
        point, normal = self.asset.points_local[self.right], self.asset.normals_local[self.right]
        start = point + 40 * normal
        valid = prepare_tool_actions(self.asset, tool_start_local=start)
        no_crossing = prepare_tool_actions(self.asset, tool_start_local=-start)
        self.assertTrue(valid.action_mask[self.right])
        self.assertEqual(no_crossing.reasons[self.right], "transfer_blocked")
        result = rollout_tool_action(self.asset, self.right, plan=valid, tool_start_local=start, seed=18)
        self.assertEqual(result.metadata["status"], "ok")
        expected = np.array((256., 256.)) + start
        np.testing.assert_array_equal(result.arrays["states"][0, :2], expected)
        self.assertIn(PHASE_TRANSFER, result.arrays["phase"])
        self.assertGreater(result.metadata["first_contact_substep"], 50)
        with self.assertRaisesRegex(ValueError, "Action plan differs"):
            rollout_tool_action(self.asset, self.right, plan=valid)
        resized = replace(self.asset, config=replace(self.asset.config, pusher_radius=17))
        with self.assertRaisesRegex(ValueError, "Action plan differs"):
            rollout_tool_action(resized, self.right, plan=self.plan)

    def test_u_corner_face_normals_support_real_tool_deployment(self):
        # An exactly aligned vertex/face trajectory used to cause a false
        # initial overlap even with the configured two-pixel clearance.
        vertices = ((-55., 66.), (-55., -50.), (55., -50.), (55., 66.),
                    (22., 66.), (22., 0.), (-22., 0.), (-22., 66.))
        asset = build_asset(Region((_lines(vertices),)))
        plan = prepare_tool_actions(asset)
        c = asset.candidates
        tips = (c.corner_type == "convex") & (c.points_local[:, 1] == c.points_local[:, 1].max())
        endpoints = np.flatnonzero(tips & np.isin(c.direction_id, (0, 3)))
        self.assertEqual(len(endpoints), 8)
        for i in endpoints:
            self.assertTrue(plan.action_mask[i])
            trace = rollout_tool_action(asset, int(i), plan=plan)
            self.assertTrue(trace.metadata["contact_success"], trace.metadata["status"])
            self.assertLess(trace.metadata["first_contacts"][0]["position_error_px"], .01)

    def test_radius_disk_cannot_reach_small_notch(self):
        # A concave notch stays geometrically real, even when a radius-15 tool cannot enter.
        vertices = ((-70, -65), (70, -65), (70, 65), (10, 65), (10, 0),
                    (-10, 0), (-10, 65), (-70, 65))
        asset = build_asset(Region((_lines(vertices),)))
        plan = prepare_tool_actions(asset)
        points = asset.points_local
        notch_floor = (np.abs(points[:, 0]) < 4.) & (points[:, 1] > -10.) & (points[:, 1] < 10.)
        self.assertTrue(notch_floor.any())
        self.assertTrue(np.any(plan.action_mask))
        self.assertFalse(plan.action_mask[notch_floor].any())
        self.assertTrue(asset.candidate_mask[notch_floor].all())

    def test_seam_grouping_preserves_true_distant_multi_contact(self):
        from pushany.analytic_env import _first_contact_status, _MeshBoundary
        from pushany_bank import PrimitiveConfig
        asset, k = self.asset, self.right
        boundary = _MeshBoundary(asset)
        point, normal = asset.points_local[k], asset.normals_local[k]
        tangent = np.array((-normal[1], normal[0]))
        expected = boundary.project(point, 0)[1]

        def event(loc, n):
            return PushAnyContactEvent(1, loc, loc, n, np.array((0., 0.)), 0.)

        near = boundary.project(expected + tangent * .6, 0)[1]
        far = boundary.project(expected + tangent * 15, 0)[1]
        settings = PrimitiveConfig()
        first, diagnostics = _first_contact_status(
            boundary, [event(expected, normal), event(near, normal)], np.zeros(3),
            point, normal, 0, asset.config, settings)
        self.assertEqual(first, "ok")
        self.assertEqual(len(diagnostics), 2)
        elsewhere, _ = _first_contact_status(
            boundary, [event(far, normal)], np.zeros(3), point, normal, 0, asset.config, settings)
        self.assertEqual(elsewhere, "contact_mismatch")
        multi, _ = _first_contact_status(
            boundary, [event(expected, normal), event(far, normal)], np.zeros(3), point, normal, 0,
            asset.config, settings)
        self.assertEqual(multi, "initial_multi_contact")


if __name__ == "__main__":
    unittest.main()
