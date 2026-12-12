"""完整多边形覆盖率、查询语义、未知掩码及离线导出验收。"""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from shapely import affinity

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flow_contact_pushany_geometry import build_shape_asset, save_shape_asset
from pushany_bank import collect_bank
from pushany_labels import (CoverageCache, LabelConfig, QueryConfig, ResponseBank, _peak,
                            build_dataset, generate_queries, load_response_bank, load_training_sample,
                            rigid_flow, score_queries, target_poses)


def synthetic_bank(asset):
    initial = np.array([113., 79., .7])
    motions = [np.array([[0, 0, 0], [4, 0, .05], [10, 2, .1], [22, 0, .15]]),
               np.array([[0, 0, 0], [0, 3, -.03], [0, 7, -.1], [0, 15, -.15]]),
               np.zeros((3, 3)), np.zeros((2, 3))]
    traces = {}
    for candidate, motion in enumerate(motions):
        states = np.zeros((len(motion), 12))
        states[:, 6:9] = target_poses(initial, motion)
        traces[candidate] = dict(states=states, time=np.arange(len(motion)) * .01,
                                 phase=np.ones(len(motion) - 1, dtype=np.int8))
    observed = np.arange(256) < 4
    numeric = observed.copy()
    numeric[3] = False
    contact = np.arange(256) < 2
    status = np.full(256, "unknown", dtype="<U32")
    status[:4] = ["ok", "early_detach", "no_contact_timeout", "nonfinite_state"]
    hold_states = np.zeros((151, 12))
    hold_states[:, 6:9] = initial
    return ResponseBank(asset, initial, traces, observed, numeric, contact, status,
                        dict(states=hold_states), {}, {})


class CoverageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.asset = build_shape_asset([[-60, -60], [60, -60], [60, 60], [-60, 60]],
                                     [[[-23, -21], [-23, 29], [27, 29], [27, -21]]])
        cls.bank = synthetic_bank(cls.asset)

    def test_rigid_flow_rotates_about_asset_origin_not_sample_mean(self):
        points = np.array([[1, 2], [8, 2], [1, 5]], dtype=float)
        flow = rigid_flow(points, np.array([[3, 4, np.pi / 2]]))[0]
        expected = np.column_stack((-points[:, 1], points[:, 0])) + [3, 4] - points
        np.testing.assert_allclose(flow, expected)
        moved = points + flow
        np.testing.assert_allclose(np.linalg.norm(moved[0] - moved[1]), np.linalg.norm(points[0] - points[1]))

    def test_target_pose_matches_local_flow_in_rotated_world(self):
        motion = np.array([[4, -2, .3]])
        initial = self.bank.initial_pose
        pose = target_poses(initial, motion)[0]
        def rotation(angle):
            return np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        old = self.asset.points_local @ rotation(initial[2]).T + initial[:2]
        new = self.asset.points_local @ rotation(pose[2]).T + pose[:2]
        np.testing.assert_allclose((new - old) @ rotation(initial[2]), rigid_flow(self.asset.points_local, motion)[0])

    def test_complete_hole_polygon_matches_independent_area_oracle(self):
        motions = np.array([[10, 2, .1], [0, 0, 0], [600, 0, 0]])
        result = score_queries(self.bank, {"motion_local": motions}, LabelConfig(geometry_chunk_size=2))
        for q, target_motion in enumerate(motions):
            target = affinity.translate(affinity.rotate(self.asset.polygon, target_motion[2], origin=(0, 0), use_radians=True),
                                        *target_motion[:2])
            for candidate in range(3):
                world = self.bank.traces[candidate]["states"][:, 6:9]
                initial = self.bank.initial_pose
                angle = initial[2]
                rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
                local_xy = (world[:, :2] - initial[:2]) @ rotation
                local_angles = world[:, 2] - initial[2]
                curve = []
                for xy, phi in zip(local_xy, local_angles):
                    current = affinity.translate(affinity.rotate(self.asset.polygon, phi, origin=(0, 0), use_radians=True), *xy)
                    curve.append(current.intersection(target).area / target.area)
                self.assertAlmostEqual(result["coverage_max"][q, candidate], max(curve), places=12)
                self.assertAlmostEqual(result["coverage_end"][q, candidate], curve[-1], places=12)
        self.assertAlmostEqual(result["coverage_max"][0, 0], 1)
        self.assertEqual(result["peak_substep"][0, 0], 2)
        self.assertAlmostEqual(result["peak_time"][0, 0], .02)
        self.assertLess(result["coverage_end"][0, 0], 1)
        np.testing.assert_allclose(result["coverage_max"][2, :3], 0)
        np.testing.assert_allclose(result["hold_max_abs_error"], 0, atol=1e-14)

    def test_earliest_tie_keeps_unrounded_maximum(self):
        maximum, step = _peak(np.array([.8, .9 - 5e-11, .9, .85]), 1e-10)
        self.assertEqual(maximum, .9)
        self.assertEqual(step, 1)

    def test_unknown_invalid_and_ordinary_failures_have_distinct_masks(self):
        result = score_queries(self.bank, {"motion_local": np.array([[2., 0, 0]])})
        np.testing.assert_array_equal(result["label_mask"][0, :5], [True, True, True, False, False])
        self.assertTrue(result["observed_mask"][3])
        self.assertFalse(result["observed_mask"][4])
        self.assertTrue(np.isnan(result["contact_score"][0, 3:]).all())
        np.testing.assert_array_equal(result["peak_substep"][0, 3:], -1)
        self.assertAlmostEqual(result["contact_score"][0, 2], result["coverage_initial"][0])

    def test_gain_temperature_and_zero_query_do_not_change_raw_score(self):
        queries = {"motion_local": np.array([[0., 0, 0], [10, 2, .1]])}
        labels = score_queries(self.bank, queries, LabelConfig(temperature=.1))
        np.testing.assert_equal(labels["contact_score"], labels["coverage_max"])
        np.testing.assert_allclose(labels["gain"][:, :3], labels["coverage_max"][:, :3] - labels["coverage_initial"][:, None])
        self.assertTrue(labels["near_complete"][0])
        self.assertFalse(labels["ranking_mask"][0])
        np.testing.assert_array_equal(labels["selection_probability"][0, :3], 0)
        self.assertTrue(labels["ranking_mask"][1])
        self.assertAlmostEqual(np.nansum(labels["selection_probability"][1]), 1)
        self.assertTrue(np.isnan(labels["selection_probability"][:, 3:]).all())

    def test_deduplication_preserves_all_substep_positions(self):
        cache = CoverageCache(self.bank)
        self.assertLess(len(cache.unique_poses), len(cache.inverse))
        self.assertEqual(len(cache.inverse), 4 + 4 + 3 + 151)
        result = score_queries(self.bank, {"motion_local": np.zeros((1, 3))}, cache=cache)
        np.testing.assert_array_equal(result["peak_substep"][0, :3], 0)


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        asset = build_shape_asset([[-60, -40], [60, -40], [60, 40], [-60, 40]])
        cls.asset_dir = save_shape_asset(asset, cls.root / "asset")
        cls.bank_dir = cls.root / "bank"
        collect_bank(cls.asset_dir, cls.bank_dir, candidate_ids=[0, 128, 255], run_qc=False)
        cls.bank = load_response_bank(cls.bank_dir)
        cls.small = QueryConfig(response_neighborhood=2, random_se2=4, difficult_combination=1,
                                near_zero=2, out_of_range=1, calibration_count=2)
        cls.dataset = cls.root / "dataset"
        cls.summary = build_dataset(cls.bank_dir, cls.dataset, seed=41, query_config=cls.small,
                                    label_config=LabelConfig(temperature=.1))

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_default_queries_have_frozen_quotas_unique_zero_and_shape_split(self):
        first, anchors = generate_queries(self.bank, seed=12, split="test")
        second, _ = generate_queries(self.bank, seed=12, split="test")
        for key in first:
            np.testing.assert_array_equal(first[key], second[key])
        self.assertEqual(first["flow_ref"].shape, (128, 256, 2))
        self.assertEqual(anchors["flow_ref"].shape, (8, 256, 2))
        self.assertEqual(dict(zip(*np.unique(first["source"], return_counts=True))),
                         dict(response_neighborhood=48, random_se2=48, difficult_combination=16, near_zero=8, out_of_range=8))
        self.assertEqual(np.sum(np.all(first["motion_local"] == 0, axis=1)), 1)
        self.assertTrue(np.all(first["split"] == "test"))
        self.assertTrue(np.all(anchors["split"] == "test"))
        random_types = first["motion_kind"][first["source"] == "random_se2"]
        self.assertEqual(dict(zip(*np.unique(random_types, return_counts=True))), dict(translation=12, rotation=12, coupled=24))
        flows = np.concatenate([first["flow_ref"], anchors["flow_ref"]])
        for i in range(len(flows)):
            distance = np.sqrt(np.mean(np.sum((flows[i+1:] - flows[i])**2, axis=-1), axis=-1))
            self.assertTrue(np.all(distance >= 1e-5 * self.bank.asset.config.length_scale))

    def test_response_queries_retain_source_and_calibration_is_exact(self):
        references, anchors = generate_queries(self.bank, self.small, seed=41)
        for row, candidate in enumerate(anchors["source_candidate"]):
            step = anchors["source_substep"][row]
            np.testing.assert_allclose(anchors["target_pose_world"][row], self.bank.traces[int(candidate)]["states"][step, 6:9])
        self.assertTrue(np.all(references["source_candidate"][references["source"] == "response_neighborhood"] >= 0))
        with np.load(self.dataset / "calibration_labels.npz") as labels:
            scores = labels["contact_score"][np.arange(2), anchors["source_candidate"]]
            np.testing.assert_allclose(scores, 1, atol=1e-12)

    def test_export_has_finite_masked_sample_and_no_calibration_in_training(self):
        sample = load_training_sample(self.dataset, 0)
        self.assertEqual(sample["points_local"].shape, (256, 2))
        self.assertEqual(sample["flow_ref"].shape, (256, 2))
        self.assertEqual(sample["contact_score"].shape, (256,))
        self.assertEqual(sample["label_mask"].sum(), 3)
        self.assertTrue(all(np.isfinite(value).all() for value in sample.values()))
        with np.load(self.dataset / "training.npz") as training:
            self.assertEqual(len(training["flow_ref"]), 10)
            self.assertTrue(np.isnan(training["contact_score"][:, 1]).all())
            np.testing.assert_allclose(training["points_local"], self.bank.asset.points_local / self.bank.asset.config.length_scale, rtol=1e-6)
        self.assertEqual(self.summary["physics_executions_added"], 0)

    def test_generation_reads_only_and_reuses_completed_dataset(self):
        def hashes():
            return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in self.bank_dir.rglob("*") if p.is_file()}
        before = hashes()
        with patch("pushany_env.PushAnyContactEnv._step_substep", side_effect=AssertionError("不应调用模拟器")):
            with tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / "labels"
                build_dataset(self.bank_dir, output, query_config=self.small)
                second = build_dataset(self.bank_dir, output, query_config=self.small)
                self.assertTrue(second["reused"])
                with self.assertRaisesRegex(ValueError, "合同不匹配"):
                    build_dataset(self.bank_dir, output, seed=23, query_config=self.small)
        self.assertEqual(before, hashes())

    def test_corrupt_bank_and_derived_files_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            bank = Path(tmp) / "bank"
            shutil.copytree(self.bank_dir, bank)
            with (bank / "rollouts/candidate-0000.npz").open("ab") as stream:
                stream.write(b"corrupt")
            with self.assertRaisesRegex(ValueError, "校验失败"):
                load_response_bank(bank)
            output = Path(tmp) / "labels"
            shutil.copytree(self.dataset, output)
            with (output / "labels.npz").open("ab") as stream:
                stream.write(b"corrupt")
            with self.assertRaisesRegex(ValueError, "校验失败"):
                build_dataset(self.bank_dir, output, seed=41, query_config=self.small,
                              label_config=LabelConfig(temperature=.1))

    def test_rehashed_wrong_initial_state_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            bank = Path(tmp) / "bank"
            shutil.copytree(self.bank_dir, bank)
            path = bank / "rollouts/candidate-0000.npz"
            with np.load(path) as saved:
                data = dict(saved)
            data["states"][0, 6] += 1
            np.savez_compressed(path, **data)
            meta_path = path.with_suffix(".json")
            meta = json.loads(meta_path.read_text())
            meta["npz_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            meta_path.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "静止初态"):
                load_response_bank(bank)

    def test_unindexed_response_does_not_become_a_negative(self):
        with tempfile.TemporaryDirectory() as tmp:
            bank = Path(tmp) / "bank"
            shutil.copytree(self.bank_dir, bank)
            (bank / "rollouts/candidate-0001.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "尚未纳入索引"):
                load_response_bank(bank)


if __name__ == "__main__":
    unittest.main()
