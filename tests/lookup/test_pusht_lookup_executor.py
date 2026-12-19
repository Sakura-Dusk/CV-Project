"""真实连续推动器的换边、短推库一致性和停止语义。"""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from archive.lookup.flow_contact_bank import rotation
from archive.lookup.pusht_lookup_executor import BankPrimitiveExecutor, make_bank_env
from pusht_adapter import DryRunFlowBackend, PushTAdapter, PushTPrediction


ROOT = Path(__file__).resolve().parents[2]
BANK = ROOT / "data" / "flow_contact" / "pilot_t_v1"


@unittest.skipUnless((BANK / "response_bank.npz").exists(), "需要实际固定T响应库")
class ContinuousBankExecutorTests(unittest.TestCase):
    def setUp(self):
        self.env = make_bank_env(seed=0)
        self.executor = BankPrimitiveExecutor(self.env)
        self.adapter = PushTAdapter(DryRunFlowBackend(), point_count=128)
        with np.load(BANK / "geometry.npz") as data:
            self.geometry = dict(data)
        with np.load(BANK / "response_bank.npz") as data:
            self.bank = dict(data)

    def tearDown(self):
        self.env.close()

    def prediction(self, candidate, zero_flow=False):
        pose = self.env.current_pose().astype(float)
        normal = rotation(pose[2]) @ self.geometry["candidate_normals_local"][candidate]
        contact = rotation(pose[2]) @ self.geometry["candidates_local"][candidate] + pose[:2]
        target = pose.copy() if zero_flow else pose + [10, 0, 0]
        adapter_input = self.adapter.make_input_from_poses(pose, target)
        # 方向和推距刻意不同；执行器必须只用contact接统一固定原语。
        predicted = PushTPrediction(contact, np.array([1., 0.]), 90., "test_contact_only")
        return adapter_input, predicted

    def test_two_opposite_contacts_follow_real_paths_and_match_measured_bank(self):
        initial_state = self.executor._full_state()
        initial_actions = len(self.env.action_history)
        callback_times = []
        self.executor.frame_callback = lambda inp, pred, executor: callback_times.append(executor.simulation_time)
        completed = []
        for candidate in (8, 40):
            self.assertTrue(self.executor.prepare_for_observation(), self.executor.last_prepare_result)
            adapter_input, prediction = self.prediction(candidate)
            self.assertTrue(self.executor.execute(adapter_input, prediction), self.executor.last_result)
            result = self.executor.last_result
            self.assertEqual(result["n_approach"], 43)
            self.assertEqual(result["n_push"], 90)
            self.assertEqual(result["n_primitive"], 133)
            start, end = np.array(result["primitive_initial_state"]), np.array(result["end_state"])
            points = self.geometry["material_points_local"]
            actual = ((points @ rotation(end[2]).T + end[:2])
                      - (points @ rotation(start[2]).T + start[:2])) @ rotation(start[2])
            rms = np.sqrt(np.mean(np.sum((actual - self.bank["flow_exec"][candidate]) ** 2, axis=1)))
            self.assertLess(rms, .002)
            self.assertLess(result["precontact_position_error_px"], 1.01e-5)
            self.assertLess(result["precontact_tool_speed_px_s"], 1.01e-4)
            completed.append(result)
        self.assertGreater(self.executor.last_prepare_result["n_retract"], 0)
        self.assertGreater(len(completed[1]["last_transit_path"]), 2)
        self.assertGreater(completed[1]["n_transit"], 0)
        samples = np.array([initial_state] + [entry["state"] for entry in self.executor.substep_history])
        # kinematic工具每子步的位置增量必须由其真实速度积分得到；可抓出teleport。
        np.testing.assert_allclose(np.diff(samples[:, 6:8], axis=0), samples[1:, 9:11] * .01,
                                   rtol=0, atol=1e-10)
        self.assertEqual(len(self.env.action_history) - initial_actions, self.executor.total_substeps)
        self.assertEqual(len(self.env.state_history), len(self.env.action_history) + 1)
        self.assertEqual(self.env._active_step, len(self.env.action_history))
        self.assertGreater(len(self.env.contact_events), 0)
        self.assertTrue(callback_times)
        self.assertAlmostEqual(self.executor.simulation_time, self.executor.total_substeps * .01, places=8)

    def test_near_zero_visible_flow_stops_without_physics_or_retraction(self):
        adapter_input, prediction = self.prediction(8, zero_flow=True)
        before = self.executor._full_state().copy()
        self.assertFalse(self.executor.execute(adapter_input, prediction))
        self.assertTrue(self.executor.last_result["stopped"])
        self.assertIsNone(self.executor.last_result["failure"])
        self.assertFalse(self.executor.last_result["requires_reobservation"])
        self.assertEqual(self.executor.last_result["n_total"], 0)
        self.assertEqual(self.executor.last_result["n_push"], 0)
        np.testing.assert_array_equal(self.executor._full_state(), before)

    def test_stale_query_after_true_retreat_requires_new_observation(self):
        adapter_input, prediction = self.prediction(8)
        self.assertTrue(self.executor.execute(adapter_input, prediction))
        stale_input, opposite = self.prediction(40)
        self.assertFalse(self.executor.execute(stale_input, opposite))
        result = self.executor.last_result
        self.assertEqual(result["failure"], "object_moved_during_retract_reobserve")
        self.assertTrue(result["requires_reobservation"])
        self.assertEqual(result["n_push"], 0)
        self.assertGreater(result["n_retract"], 0)

    def test_query_from_before_another_real_push_is_rejected_before_physics(self):
        self.assertTrue(self.executor.prepare_for_observation())
        stale_input, stale_prediction = self.prediction(40)
        current_input, prediction = self.prediction(8)
        self.assertTrue(self.executor.execute(current_input, prediction))
        before = self.executor._full_state().copy()
        self.assertFalse(self.executor.execute(stale_input, stale_prediction))
        self.assertEqual(self.executor.last_result["failure"], "object_moved_since_query_reobserve")
        self.assertTrue(self.executor.last_result["requires_reobservation"])
        self.assertEqual(self.executor.last_result["n_total"], 0)
        np.testing.assert_array_equal(self.executor._full_state(), before)

    def test_zero_command_is_hold_even_with_nonzero_visible_request(self):
        adapter_input, prediction = self.prediction(8)
        prediction.push_distance = 0.
        before = self.executor._full_state().copy()
        self.assertFalse(self.executor.execute(adapter_input, prediction))
        self.assertTrue(self.executor.last_result["stopped"])
        self.assertFalse(self.executor.last_result["first_hit_success"])
        self.assertFalse(self.executor.last_result["primitive_completed"])
        self.assertEqual(self.executor.last_result["n_total"], 0)
        np.testing.assert_array_equal(self.executor._full_state(), before)

    def test_multiscale_distances_match_independent_real_response_executions(self):
        from archive.lookup.flow_contact_multiscale import run_push
        for distance in (2., 5., 10., 20.):
            with self.subTest(distance=distance):
                env = make_bank_env(seed=0)
                try:
                    executor = BankPrimitiveExecutor(env, allowed_push_distances=(2., 5., 10., 20.))
                    self.assertTrue(executor.prepare_for_observation())
                    pose = env.current_pose().astype(float)
                    contact = rotation(pose[2]) @ self.geometry["candidates_local"][8] + pose[:2]
                    adapter_input = self.adapter.make_input_from_poses(pose, pose + [10., 0., 0.])
                    prediction = PushTPrediction(contact, np.array([1., 0.]), distance, "multiscale_test")
                    self.assertTrue(executor.execute(adapter_input, prediction), executor.last_result)
                    result = executor.last_result
                    self.assertTrue(result["primitive_completed"])
                    self.assertTrue(result["response_bank_comparable"])
                    self.assertEqual(result["command_distance_px"], distance)
                    self.assertEqual(result["n_approach"], 43)
                    self.assertEqual(result["n_push"], 90)
                    start, end = np.array(result["primitive_initial_state"]), np.array(result["end_state"])
                    local_points = self.geometry["material_points_local"]
                    actual = ((local_points @ rotation(end[2]).T + end[:2])
                              - (local_points @ rotation(start[2]).T + start[:2])) @ rotation(start[2])
                    if distance == 20.:
                        reference = self.bank["flow_exec"][8]
                    else:
                        recorder, measured = run_push(self.geometry, 8, self.geometry["initial_pose"], distance)
                        try:
                            self.assertTrue(measured["contact_success"])
                            reference = measured["flow_exec"]
                        finally:
                            recorder.env.close()
                    self.assertLess(np.sqrt(np.mean(np.sum((actual - reference)**2, axis=1))), .002)
                finally:
                    env.close()

    def test_multiscale_rejects_an_unmeasured_distance_before_physics(self):
        executor = BankPrimitiveExecutor(self.env, allowed_push_distances=(2., 5., 10., 20.))
        adapter_input, prediction = self.prediction(8)
        prediction.push_distance = 7.
        before = executor._full_state().copy()
        self.assertFalse(executor.execute(adapter_input, prediction))
        self.assertEqual(executor.last_result["failure"], "push_distance_not_in_allowed_set")
        self.assertEqual(executor.last_result["n_total"], 0)
        np.testing.assert_array_equal(executor._full_state(), before)

    def test_online_first_hit_truncates_push_and_physical_stop_probe_is_separate(self):
        # 实测原语第85子步的物体姿态作为近处目标；完整20px会越过该目标。
        with np.load(BANK / "rollouts/001-bank-08.npz", allow_pickle=False) as rollout:
            states = rollout["states"]
        pose = self.env.current_pose().astype(float)
        delta = states[85, :2] - states[0, :2]
        self.env.goal_pose = np.r_[pose[:2] + rotation(pose[2]) @ delta,
                                   pose[2] + states[85, 2] - states[0, 2]]
        self.assertLess(self.env._get_coverage(), self.env.success_threshold)
        callbacks = []
        executor = BankPrimitiveExecutor(
            self.env, frame_callback=lambda inp, pred, instance: callbacks.append(instance.state),
            stop_on_success=True, success_check_substeps=3)
        self.assertTrue(executor.prepare_for_observation())
        adapter_input, prediction = self.prediction(8)
        self.assertTrue(executor.execute(adapter_input, prediction), executor.last_result)
        result = executor.last_result
        self.assertTrue(result["first_hit_success"])
        self.assertTrue(result["interrupted_by_task_success"])
        self.assertFalse(result["primitive_completed"])
        self.assertFalse(result["response_bank_comparable"])
        self.assertGreater(result["n_push"], 0)
        self.assertLess(result["n_push"], 90)
        self.assertEqual(result["n_approach"], 43)
        first_hit = dict(executor.first_hit)
        self.assertEqual(first_hit["phase"], "PUSH")
        self.assertEqual(first_hit["substep"] % 3, 0)
        self.assertGreater(first_hit["coverage"], self.env.success_threshold)
        checks = [sample for sample in executor.substep_history if sample["success_checked"]]
        self.assertTrue(checks)
        self.assertTrue(all(sample["substep"] % 3 == 0 for sample in checks))
        self.assertTrue(all(sample["coverage"] <= self.env.success_threshold for sample in checks[:-1]))
        self.assertEqual(executor.total_substeps, first_hit["substep"])

        before_probe = executor._full_state().copy()
        probe_start = len(executor.substep_history)
        probe = executor.stop_and_verify()
        self.assertEqual(executor.first_hit, first_hit)
        self.assertEqual(probe["first_hit"], first_hit)
        self.assertTrue(probe["first_hit_success"])
        self.assertTrue(probe["stable_success"])
        self.assertFalse(probe["response_bank_comparable"])
        self.assertEqual(probe["phase_counts"]["BRAKE"], 30)
        self.assertGreater(probe["phase_counts"]["RETRACT"], 0)
        self.assertGreaterEqual(probe["phase_counts"]["VERIFY"], 30)
        self.assertGreaterEqual(probe["stable_tail_substeps"], 30)
        self.assertGreater(probe["tail_minimum_coverage"], self.env.success_threshold)
        self.assertGreaterEqual(probe["maximum_coverage"], probe["minimum_coverage"])
        self.assertEqual(result["n_push"], len([sample for sample in executor.substep_history[:probe_start]
                                               if sample["phase"] == "PUSH"]))
        samples = [before_probe] + [np.array(sample["state"])
                                   for sample in executor.substep_history[probe_start:]]
        samples = np.array(samples)
        np.testing.assert_allclose(np.diff(samples[:, 6:8], axis=0),
                                   samples[1:, 9:11] * .01, rtol=0, atol=1e-10)
        # hold只设置目标，首个制动子步的速度按PD真实减速，不直接赋0。
        np.testing.assert_allclose(samples[1, 9:11], before_probe[9:11] * (1 - 14 * .01), atol=1e-10)
        self.assertGreater(np.linalg.norm(samples[1, 9:11]), 0)
        self.assertIn("BRAKE", callbacks)
        self.assertIn("RETRACT", callbacks)
        self.assertIn("VERIFY", callbacks)

    def test_already_successful_initial_pose_is_detected_without_a_push(self):
        self.env.goal_pose = self.env.current_pose().astype(float)
        executor = BankPrimitiveExecutor(self.env, stop_on_success=True)
        adapter_input, prediction = self.prediction(8)
        before = executor._full_state().copy()
        self.assertTrue(executor.execute(adapter_input, prediction))
        self.assertTrue(executor.first_hit_success)
        self.assertEqual(executor.first_hit["substep"], 0)
        self.assertEqual(executor.last_result["n_total"], 0)
        self.assertFalse(executor.last_result["primitive_completed"])
        np.testing.assert_array_equal(executor._full_state(), before)

    def test_stopping_or_hold_is_not_a_task_success(self):
        executor = BankPrimitiveExecutor(self.env, stop_on_success=True)
        adapter_input, prediction = self.prediction(8, zero_flow=True)
        self.assertFalse(executor.execute(adapter_input, prediction))
        self.assertTrue(executor.last_result["stopped"])
        self.assertFalse(executor.first_hit_success)
        probe = executor.verify_stable_success(brake_substeps=3, verify_substeps=30,
                                                stable_substeps=30)
        self.assertFalse(probe["first_hit_success"])
        self.assertFalse(probe["stable_success"])
        self.assertIsNone(probe["first_hit"])


if __name__ == "__main__":
    unittest.main()
