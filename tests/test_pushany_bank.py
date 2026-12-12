"""逐点采集的实际物理、失败码、坐标、文件与中断恢复验收。"""

from dataclasses import replace
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flow_contact_pushany_geometry import build_shape_asset, save_shape_asset
from pushany_bank import (DEFAULT_POSE, PHASE_APPROACH, PHASE_HOLD, PHASE_PUSH,
                          PrimitiveConfig, _rotation, collect_bank, collect_candidate, collect_hold)
from pushany_env import PushAnyContactEnv


class BankTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.asset = build_shape_asset([[-60, -60], [60, -60], [60, 60], [-60, 60]],
                                     [[[-25, -25], [-25, 25], [25, 25], [25, -25]]])
        cls.asset_dir = save_shape_asset(cls.asset, cls.root / "asset")
        cls.rollout = collect_candidate(cls.asset, 0)
        cls.bank = cls.root / "bank"
        cls.report = collect_bank(cls.asset_dir, cls.bank, candidate_ids=[0, 128, 255])

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def copy_bank(self, directory):
        target = Path(directory) / "bank"
        shutil.copytree(self.bank, target)
        return target

    def test_substeps_targets_initial_state_and_material_point_flow(self):
        result = self.rollout
        data, metadata = result.arrays, result.metadata
        self.assertEqual(metadata["status"], "ok")
        self.assertTrue(metadata["numeric_valid"])
        self.assertTrue(metadata["contact_success"])
        n, first = metadata["n_total"], metadata["first_contact_substep"]
        self.assertEqual(data["states"].shape, (n + 1, 12))
        self.assertEqual(data["candidate_flow_trajectory"].shape, (n + 1, 256, 2))
        np.testing.assert_allclose(data["time"], np.arange(n + 1) * .01)
        np.testing.assert_array_equal(data["states"][0, 6:9], DEFAULT_POSE)
        np.testing.assert_array_equal(data["states"][0, [3, 4, 5, 9, 10, 11]], 0)
        np.testing.assert_array_equal(data["candidate_flow_trajectory"][0], 0)
        np.testing.assert_array_equal(data["phase"][:first], PHASE_APPROACH)
        np.testing.assert_array_equal(data["phase"][first:], PHASE_PUSH)
        self.assertEqual(metadata["n_push"], 90)
        normal = self.asset.normals_local[0]
        target_steps = data["pd_targets"][first:].reshape(30, 3, 2)
        expected = np.asarray(metadata["first_contact_center"]) - np.arange(1, 31)[:, None] / 30 * 20 * normal
        np.testing.assert_allclose(target_steps[:, 0], expected)
        np.testing.assert_allclose(target_steps[:, 0], target_steps[:, 1])
        for k in (0, first, n):
            pose = data["states"][k, 6:9]
            expected_flow = self.asset.points_local @ _rotation(pose[2]).T + pose[:2] - data["initial_candidate_points_world"]
            np.testing.assert_allclose(data["candidate_flow_trajectory"][k], expected_flow)
        self.assertGreater(np.linalg.norm(data["candidate_flow_trajectory"][-1]), 1)

    def test_contact_log_keeps_boundary_identity_and_arbiter_groups(self):
        data = self.rollout.arrays
        self.assertGreater(len(data["contact_substep"]), 0)
        self.assertGreaterEqual(data["contact_substep"].min(), 1)
        self.assertLessEqual(data["contact_substep"].max(), self.rollout.metadata["n_total"])
        self.assertTrue(np.all(data["contact_object_shape_id"] >= 0))
        self.assertTrue(np.all(data["contact_event_id"] >= 0))
        self.assertTrue(np.all(data["contact_boundary_ring_ids"] == 0))
        self.assertLess(data["contact_boundary_distance"].max(), 1)
        np.testing.assert_allclose(np.linalg.norm(data["contact_normals"], axis=1), 1)
        np.testing.assert_array_equal(data["contact_event_id"], np.arange(len(data["contact_event_id"])))

    def test_hold_is_stationary_even_at_rotated_translated_pose(self):
        hold = collect_hold(self.asset, object_pose=[-30, 12, .8])
        self.assertEqual(hold.metadata["status"], "ok")
        self.assertEqual(hold.metadata["n_total"], 150)
        self.assertEqual(hold.metadata["event_count"], 0)
        self.assertEqual(hold.metadata["max_object_pose_drift"], 0)
        np.testing.assert_array_equal(hold.arrays["phase"], PHASE_HOLD)
        np.testing.assert_array_equal(hold.arrays["candidate_flow_trajectory"], 0)

    def test_no_contact_is_measured_failure_and_full_timeout(self):
        result = collect_candidate(self.asset, 0, primitive=PrimitiveConfig(approach_speed=.001))
        self.assertEqual(result.metadata["status"], "no_contact_timeout")
        self.assertEqual(result.metadata["n_total"], 60)
        self.assertEqual(result.metadata["n_push"], 0)
        self.assertTrue(result.metadata["observed"])
        self.assertTrue(result.metadata["numeric_valid"])
        self.assertFalse(result.metadata["contact_success"])

    def test_initial_multi_contact_stops_before_pushing(self):
        original = PushAnyContactEnv._step_substep

        def duplicate_first(env, target):
            before = len(env.contact_events)
            original(env, target)
            if len(env.contact_events) > before:
                env.contact_events.append(env.contact_events[-1])

        with patch.object(PushAnyContactEnv, "_step_substep", duplicate_first):
            result = collect_candidate(self.asset, 0)
        self.assertEqual(result.metadata["status"], "initial_multi_contact")
        self.assertEqual(result.metadata["n_push"], 0)
        self.assertEqual(len(result.arrays["contact_substep"]), 2)

    def test_initial_overlap_is_retained_without_integrating(self):
        original = PushAnyContactEnv.reset

        def overlapping(env, **kwargs):
            original(env, **kwargs)
            raise ValueError("工具初始位置与物体重叠")

        with patch.object(PushAnyContactEnv, "reset", overlapping):
            result = collect_candidate(self.asset, 0)
        self.assertEqual(result.metadata["status"], "initial_overlap")
        self.assertEqual(result.metadata["n_total"], 0)
        self.assertEqual(result.arrays["states"].shape, (1, 12))
        self.assertFalse(result.metadata["contact_success"])

    def test_early_detach_still_records_full_push_window(self):
        original = PushAnyContactEnv._handle_collision

        def first_contact_only(env, *args):
            if not env.contact_events:
                original(env, *args)

        with patch.object(PushAnyContactEnv, "_handle_collision", first_contact_only):
            result = collect_candidate(self.asset, 0)
        self.assertEqual(result.metadata["status"], "early_detach")
        self.assertEqual(result.metadata["n_push"], 90)
        self.assertTrue(result.metadata["numeric_valid"])
        self.assertTrue(result.metadata["contact_success"])

    def test_contact_mismatch_stops_and_keeps_log(self):
        original = PushAnyContactEnv._step_substep

        def wrong_point(env, target):
            before = len(env.contact_events)
            original(env, target)
            if len(env.contact_events) > before:
                event = env.contact_events[-1]
                env.contact_events[-1] = replace(event, object_point=event.object_point + [10, 10])

        with patch.object(PushAnyContactEnv, "_step_substep", wrong_point):
            result = collect_candidate(self.asset, 0)
        self.assertEqual(result.metadata["status"], "contact_mismatch")
        self.assertEqual(result.metadata["n_push"], 0)
        self.assertGreater(result.metadata["first_contact_local_error_px"], 2)

    def test_nonfinite_response_is_saved_as_invalid_without_another_step(self):
        original = PushAnyContactEnv._full_state

        def bad_state(env):
            state = original(env)
            if env._substep > 0:
                state[6] = np.nan
            return state

        with patch.object(PushAnyContactEnv, "_full_state", bad_state):
            result = collect_candidate(self.asset, 0)
        self.assertEqual(result.metadata["status"], "nonfinite_state")
        self.assertEqual(result.metadata["n_total"], 1)
        self.assertFalse(result.metadata["numeric_valid"])

    def test_penetration_is_numeric_failure(self):
        original = PushAnyContactEnv._step_substep

        def penetrating(env, target):
            before = len(env.contact_events)
            original(env, target)
            if len(env.contact_events) > before:
                env.contact_events[-1] = replace(env.contact_events[-1], distance=-3.0)

        with patch.object(PushAnyContactEnv, "_step_substep", penetrating):
            result = collect_candidate(self.asset, 0)
        self.assertEqual(result.metadata["status"], "excessive_penetration")
        self.assertFalse(result.metadata["numeric_valid"])

    def test_missing_points_remain_unknown_and_qc_passes(self):
        with np.load(self.bank / "bank.npz", allow_pickle=False) as index:
            self.assertEqual(index["observed_mask"].sum(), 3)
            self.assertFalse(index["observed_mask"][1])
            self.assertEqual(index["status"][1], "unknown")
            self.assertTrue(np.isnan(index["duration"][1]))
            self.assertEqual(index["n_substeps"][1], -1)
        self.assertEqual(self.report["unknown_count"], 253)
        self.assertEqual(self.report["execution_attempts"], 7)
        self.assertTrue(all(qc["comparison"]["passed"] for qc in self.report["qc"]))
        with np.load(self.bank / "geometry.npz", allow_pickle=False) as geometry:
            self.assertEqual(geometry["candidate_points_local"].shape, (256, 2))
            self.assertEqual(geometry["boundary_points_local"].shape, (512, 2))
            self.assertEqual(len(geometry["ring_offsets"]), 3)

    def test_resume_skips_committed_and_collects_only_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            bank = self.copy_bank(tmp)
            path = bank / "rollouts/candidate-0000.npz"
            before = (path.read_bytes(), path.stat().st_mtime_ns)
            with patch("pushany_bank.collect_candidate", side_effect=AssertionError("重复采集")):
                result = collect_bank(self.asset_dir, bank, candidate_ids=[0, 128, 255])
            self.assertEqual(result["collected_this_run"], 0)
            self.assertEqual(result["skipped_this_run"], 3)
            self.assertEqual((path.read_bytes(), path.stat().st_mtime_ns), before)
            result = collect_bank(self.asset_dir, bank, candidate_ids=[0, 1], run_qc=False)
            self.assertEqual(result["collected_this_run"], 1)
            self.assertEqual(result["skipped_this_run"], 1)
            self.assertEqual(result["observed_count"], 4)

    def test_interruption_leaves_committed_point_and_resumes(self):
        with tempfile.TemporaryDirectory() as tmp:
            bank = Path(tmp) / "bank"

            def interrupted(asset, candidate, **kwargs):
                if candidate == 1:
                    raise KeyboardInterrupt()
                return collect_candidate(asset, candidate, **kwargs)

            with patch("pushany_bank.collect_candidate", interrupted):
                with self.assertRaises(KeyboardInterrupt):
                    collect_bank(self.asset_dir, bank, candidate_end=2, run_qc=False)
            self.assertTrue((bank / "rollouts/candidate-0000.json").exists())
            result = collect_bank(self.asset_dir, bank, candidate_end=2, run_qc=False)
            self.assertEqual(result["collected_this_run"], 1)
            self.assertEqual(result["skipped_this_run"], 1)
            self.assertEqual(result["execution_attempts"], 4)  # hold, 0, interrupted 1, resumed 1

    def test_uncommitted_npz_is_recollected(self):
        with tempfile.TemporaryDirectory() as tmp:
            bank = self.copy_bank(tmp)
            (bank / "rollouts/candidate-0001.npz").write_bytes(b"interrupted write")
            result = collect_bank(self.asset_dir, bank, candidate_ids=[1], run_qc=False)
            self.assertEqual(result["collected_this_run"], 1)

    def test_resume_rejects_changed_contract_and_corrupt_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            bank = self.copy_bank(tmp)
            for kwargs in ({"seed": 1}, {"object_pose": [1, 2, .3]},
                           {"primitive": PrimitiveConfig(push_distance=10)}):
                with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, "合同不匹配"):
                    collect_bank(self.asset_dir, bank, candidate_ids=[], **kwargs)
            path = bank / "rollouts/candidate-0000.npz"
            with path.open("ab") as stream:
                stream.write(b"corrupt")
            with self.assertRaisesRegex(ValueError, "校验失败"):
                collect_bank(self.asset_dir, bank, candidate_ids=[])

    def test_bad_ids_and_overwrite_are_rejected(self):
        for candidate in (-1, 256, True, 1.5):
            with self.subTest(candidate=candidate), self.assertRaises(ValueError):
                collect_candidate(self.asset, candidate)
        with self.assertRaises(FileExistsError):
            collect_bank(self.asset_dir, self.bank, resume=False)


if __name__ == "__main__":
    unittest.main()
