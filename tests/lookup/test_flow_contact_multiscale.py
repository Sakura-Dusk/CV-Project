"""验证多尺度目标时钟与真实采集产物；测试不新增物理执行。"""

from pathlib import Path
import json
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from archive.lookup import flow_contact_multiscale as multi
from archive.lookup.flow_contact_bank import rotation, sha256
from archive.lookup.flow_contact_paths import resolve_base_bank_directory, verify_provenance_inputs


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/flow_contact/pilot_t_multiscale_v1"


class DistanceTargetTests(unittest.TestCase):
    def test_distance_changes_only_target_amplitude_and_keeps_thirty_targets(self):
        center = np.array([37.2, -11.8])
        normal = np.array([.6, .8])
        for distance in (2., 5., 10., 20.):
            targets = multi.push_targets(center, normal, distance)
            self.assertEqual(targets.shape, (30, 2))
            np.testing.assert_allclose(targets[-1], center + distance * normal, atol=1e-14)
            np.testing.assert_allclose(np.diff(np.vstack((center, targets)), axis=0),
                                       np.tile(distance / 30 * normal, (30, 1)), atol=1e-14)

    def test_invalid_distance_or_nonunit_direction_is_rejected(self):
        for distance in (0., -1., np.nan, np.inf):
            with self.assertRaises(ValueError):
                multi.push_targets(np.zeros(2), np.array([1., 0.]), distance)
        with self.assertRaises(ValueError):
            multi.push_targets(np.zeros(2), np.array([2., 0.]), 2.)


@unittest.skipUnless((DATA / "manifest-multiscale.json").exists(), "需要真实多尺度响应库")
class MultiscaleArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads((DATA / "manifest-multiscale.json").read_text())
        cls.bank = multi.load_npz(DATA / "multiscale_bank.npz")
        cls.geometry = multi.load_npz(DATA / "geometry.npz")
        cls.base_dir = resolve_base_bank_directory(cls.manifest["base_bank_directory"], DATA)
        cls.base_bank = multi.load_npz(cls.base_dir / "response_bank.npz")
        cls.report = json.loads((DATA / "qc/multiscale_report.json").read_text())

    def test_manifest_schema_hashes_and_base_inputs_unchanged(self):
        self.assertTrue(self.manifest["passed"])
        self.assertEqual(self.manifest["schema_version"], 1)
        self.assertEqual(self.manifest["environment_id"], multi.ENVIRONMENT_ID)
        self.assertEqual(self.manifest["primitive_id"], multi.PRIMITIVE_ID)
        for name, digest in self.manifest["files"].items():
            self.assertEqual(sha256(DATA / name), digest, name)
        resolved = verify_provenance_inputs(self.manifest, DATA)
        for name, digest in self.manifest["source_input_sha256"].items():
            self.assertEqual(sha256(resolved[name]), digest, name)
        self.assertEqual(sha256(DATA / "geometry.npz"), sha256(self.base_dir / "geometry.npz"))

    def test_contract_axis_order_masks_hold_and_exact_twenty_px_reuse(self):
        self.assertEqual(self.bank["flow_exec"].shape, (64, 4, 128, 2))
        np.testing.assert_array_equal(self.bank["distances_px"], [2, 5, 10, 20])
        for key in ("observed_mask", "numeric_valid_mask", "valid_mask", "contact_success"):
            self.assertEqual(self.bank[key].shape, (64, 4))
            self.assertTrue(self.bank[key].all(), key)
        for key in self.report["twenty_px_reused_fields_exact"]:
            np.testing.assert_array_equal(self.bank[key][:, 3], self.base_bank[key], err_msg=key)
        self.assertEqual(self.bank["flow_hold"].shape, (128, 2))
        np.testing.assert_array_equal(self.bank["flow_hold"], self.base_bank["hold_flow_trajectory"][133])
        np.testing.assert_array_equal(self.bank["flow_hold_by_window"],
                                      self.base_bank["hold_flow_trajectory"][self.bank["n_total"]])
        self.assertTrue(np.all(self.bank["n_total"] == 133))
        self.assertTrue(np.all(self.bank["n_push"] == 90))
        self.assertTrue(np.all(self.bank["n_approach"] == 43))
        self.assertTrue(np.all(self.bank["provenance"][:, 3] == "reused_base_20px"))

    def test_all_new_rollouts_have_true_substeps_and_match_stored_flow(self):
        paths = sorted((DATA / "rollouts").glob("*.npz"))
        self.assertEqual(len(paths), 202)
        roles = {}
        event_count = 0
        for path in paths:
            raw = multi.load_npz(path)
            metadata = json.loads(path.with_suffix(".json").read_text())
            roles[metadata["role"]] = roles.get(metadata["role"], 0) + 1
            states, targets = raw["states"], raw["pd_targets"]
            self.assertEqual(states.shape, (134, 12))
            self.assertEqual(targets.shape, (133, 2))
            self.assertEqual(metadata["first_contact_substep"], 43)
            self.assertEqual(metadata["n_push"], 90)
            np.testing.assert_array_equal(raw["time"], np.arange(134) * .01)
            np.testing.assert_array_equal(states[0, [3, 4, 5, 9, 10, 11]], np.zeros(6))
            np.testing.assert_allclose(np.diff(states[:, 6:8], axis=0), states[1:, 9:11] * .01,
                                       rtol=0, atol=1e-10)
            candidate = metadata["candidate_id"]
            distance = metadata["distance_px"]
            normal = rotation(states[0, 2]) @ self.geometry["candidate_normals_local"][candidate]
            expected = np.repeat(multi.push_targets(states[43, 6:8], -normal, distance), 3, axis=0)
            np.testing.assert_allclose(targets[43:], expected, rtol=0, atol=1e-10)
            points = self.geometry["material_points_local"]
            flow = ((points @ rotation(states[-1, 2]).T + states[-1, :2])
                    - (points @ rotation(states[0, 2]).T + states[0, :2])) @ rotation(states[0, 2])
            scale = int(np.flatnonzero(self.bank["distances_px"] == distance)[0])
            rms = np.sqrt(np.mean(np.sum((flow - self.bank["flow_exec"][candidate, scale]) ** 2, axis=1)))
            self.assertLess(rms, 1e-8, path.name)
            for event, step in enumerate(raw["contact_step"]):
                event_count += 1
                mask = raw["contact_point_event_id"] == event
                point = raw["point_object_points"][mask].mean(axis=0)
                outward = states[int(step), 6:8] - point
                outward /= np.linalg.norm(outward)
                self.assertGreater(float(outward @ raw["contact_outward_normal"][event]), .999999)
        self.assertEqual(roles, {"bank": 192, "repeat": 6, "equivariance": 4})
        self.assertGreater(event_count, 0)

    def test_execution_accounting_qc_and_measured_nonlinearity(self):
        journal = [json.loads(line) for line in (DATA / "execution-journal.jsonl").read_text().splitlines()]
        self.assertEqual(len(journal), 404)
        self.assertEqual(sum(row["status"] == "started" for row in journal), 202)
        self.assertEqual(sum(row["status"] == "finished" for row in journal), 202)
        self.assertEqual(self.report["counts"]["new_response_executions"], 192)
        self.assertEqual(self.report["counts"]["reused_20px_responses"], 64)
        self.assertEqual(self.report["counts"]["debug_pushes"], 0)
        self.assertEqual(len(self.report["qc"]), 10)
        self.assertTrue(all(row["passed"] for row in self.report["qc"]))
        # 非线性是实际观察，不要求固定大小，只排除缩放旧flow充当新测量。
        for scale in range(3):
            scaled = self.base_bank["flow_exec"] * self.bank["distances_px"][scale] / 20
            difference = np.sqrt(np.mean(np.sum((self.bank["flow_exec"][:, scale] - scaled) ** 2, axis=-1), axis=-1))
            self.assertGreater(float(difference.min()), 1e-5)


if __name__ == "__main__":
    unittest.main()
