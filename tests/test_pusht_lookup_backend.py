"""Pose/geometry checks for lookup using explicitly synthetic bank responses."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pusht_lookup_backend import (  # noqa: E402
    DEFAULT_BANK_DIR,
    ENVIRONMENT_ID,
    PRIMITIVE_ID,
    LookupContactBackend,
    LookupRHPAdapter,
    RHPProjectedAdapter,
)
from pusht_rhp_adapter import RHP2DAdapter, tee_boundary_local  # noqa: E402


def rotation(angle):
    return np.array([[np.cos(angle), -np.sin(angle)],
                     [np.sin(angle), np.cos(angle)]])


def make_synthetic_bank(directory):
    """Build a signed test fixture; these rigid responses are not measurements."""
    directory.mkdir(parents=True)
    local_points, _ = tee_boundary_local(128)
    candidates, normals = tee_boundary_local(64)
    initial_pose = np.array([73.0, -12.0, .37])
    initial_points = local_points @ rotation(initial_pose[2]).T + initial_pose[:2]
    phase = 2 * np.pi * (np.arange(64) + .25) / 64
    end_poses = initial_pose[None] + np.column_stack(
        [8 * np.cos(phase), 6 * np.sin(phase), .12 * np.sin(2 * phase)])
    endpoint = np.array([local_points @ rotation(p[2]).T + p[:2] for p in end_poses])
    valid = np.ones(64, dtype=bool)
    valid[0] = False
    np.savez_compressed(
        directory / "geometry.npz", material_points_local=local_points,
        initial_points=initial_points, initial_pose=initial_pose,
        candidates_local=candidates, candidate_normals_local=normals,
        candidate_valid_mask=valid, length_scale=np.sqrt(120**2 + 120**2),
        outline_local=np.array([[-60, 0], [60, 0], [60, 30], [15, 30],
                                [15, 120], [-15, 120], [-15, 30], [-60, 30]]),
    )
    np.savez_compressed(
        directory / "response_bank.npz", flow_exec=endpoint - initial_points,
        flow_hold=np.zeros((64, 128, 2)), end_poses=end_poses,
        observed_mask=np.ones(64, dtype=bool),
        numeric_valid_mask=np.ones(64, dtype=bool),
    )
    context = {
        "environment_id": ENVIRONMENT_ID, "primitive_id": PRIMITIVE_ID,
        "units": {"length": "px", "time": "s", "angle": "rad"},
        "physical_parameters": {
            "mass": 1., "moment": 3000., "pusher_radius": 15., "damping": 0.,
            "walls": 0, "pusher_body_type": "KINEMATIC",
            "center_of_gravity_local": [0., 45.], "gravity": [0., 0.],
            "shape_frictions": [0., 0., 0.], "shape_elasticities": [0., 0., 0.],
            "iterations": 10, "collision_slop": .1, "collision_bias": .001797,
            "collision_persistence": 3,
        },
        "primitive": {
            "dt": .01, "kp": 50., "kv": 14., "target_substeps": 3,
            "post_contact_targets": 30, "post_contact_substeps": 90,
            "post_contact_target_distance_px": 20., "clip_targets": False,
            "preserve_velocities_at_contact": True,
        },
    }
    (directory / "context.json").write_text(json.dumps(context), encoding="utf-8")
    manifest = {
        "environment_id": ENVIRONMENT_ID, "primitive_id": PRIMITIVE_ID,
        "passed": True,
        "files": {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
                  for name in ("context.json", "geometry.npz", "response_bank.npz")},
    }
    (directory / "manifest-bank.json").write_text(json.dumps(manifest), encoding="utf-8")
    return initial_pose, end_poses


class LookupAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="synthetic_lookup_backend_test_")
        cls.root = Path(cls.temporary.name)
        cls.bank_dir = cls.root / "bank"
        cls.initial_pose, cls.end_poses = make_synthetic_bank(cls.bank_dir)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def setUp(self):
        self.backend = LookupContactBackend(self.bank_dir)

    def test_direct_pose_query_retrieves_response_and_normal_at_current_pose(self):
        result = self.backend.predict_poses(self.initial_pose, self.end_poses[17])
        self.assertEqual(self.backend.last_diagnostics["candidate_index"], 17)
        self.assertLess(self.backend.last_diagnostics["rms_error_px"], 1e-10)
        expected = (self.backend.candidate_points_local[17] @ rotation(self.initial_pose[2]).T
                    + self.initial_pose[:2])
        normal = self.backend.candidate_normals_local[17] @ rotation(self.initial_pose[2]).T
        np.testing.assert_allclose(result["contact_point"], expected)
        np.testing.assert_allclose(result["orientation"], -normal)
        self.assertEqual(result["push_distance"], 20.)
        self.assertEqual(result["score_points"].shape, (64, 2))
        self.assertEqual(result["contact_scores"].shape, (64,))

    def test_lookup_is_equivariant_under_global_se2_transform(self):
        first = self.backend.predict_poses(self.initial_pose, self.end_poses[17])
        first_error = self.backend.last_diagnostics["normalized_error"]
        transform, displacement = rotation(1.12), np.array([-111., 207.])
        def move(pose):
            return np.r_[transform @ pose[:2] + displacement, pose[2] + 1.12]
        second = self.backend.predict_poses(move(self.initial_pose), move(self.end_poses[17]))
        self.assertEqual(self.backend.last_diagnostics["candidate_index"], 17)
        self.assertAlmostEqual(self.backend.last_diagnostics["normalized_error"], first_error, places=12)
        np.testing.assert_allclose(second["contact_point"], transform @ first["contact_point"] + displacement)
        np.testing.assert_allclose(second["orientation"], transform @ first["orientation"])
        np.testing.assert_allclose(second["contact_scores"], first["contact_scores"], atol=1e-12)

    def test_adapter_render_sampling_count_does_not_change_lookup(self):
        results = []
        for count in (64, 128):
            adapter = LookupRHPAdapter(self.backend, point_count=count)
            original, predicted = adapter.predict_poses(self.initial_pose, self.end_poses[17])
            self.assertEqual(len(original.current_points_2d), count)
            self.assertEqual(len(predicted.score_points), 64)
            self.assertEqual(predicted.backend_name, "ResponseBankLookup64")
            self.assertEqual(adapter.last_diagnostics["material_point_count"], 128)
            results.append(predicted)
        self.assertEqual(self.backend.prediction_calls, 2)
        np.testing.assert_array_equal(results[0].contact_point, results[1].contact_point)
        np.testing.assert_array_equal(results[0].orientation, results[1].orientation)

    def test_legacy_backend_entry_fits_64_and_128_point_clouds(self):
        contacts = []
        for count in (64, 128):
            adapter = RHP2DAdapter(self.backend, point_count=count)
            _, prediction = adapter.predict_poses(self.initial_pose, self.end_poses[17])
            self.assertEqual(self.backend.last_diagnostics["candidate_index"], 17)
            contacts.append(prediction.contact_point)
        np.testing.assert_allclose(contacts[0], contacts[1], atol=3e-5)
        self.assertEqual(self.backend.prediction_calls, 2)

    def test_stationary_request_stops_but_unimprovable_nonzero_request_does_not(self):
        stopped = self.backend.predict_poses(self.initial_pose, self.initial_pose)
        self.assertTrue(self.backend.last_diagnostics["stop"])
        self.assertEqual(stopped["push_distance"], 0.)
        # Find a >0.5px request where the best finite candidate is worse than hold.
        for displacement in ([.6, 0.], [-.6, 0.], [0., .6], [0., -.6]):
            target = self.initial_pose.copy()
            target[:2] += displacement
            result = self.backend.predict_poses(self.initial_pose, target)
            if self.backend.last_diagnostics["gap_over_hold"] > 0:
                self.assertFalse(self.backend.last_diagnostics["stop"])
                self.assertEqual(result["push_distance"], 20.)
                break
        else:
            self.fail("Synthetic fixture should include an unimprovable small request")

    def test_projected_rhp_calls_backend_once_and_uses_only_nearest_legal_geometry(self):
        class FakeOfficialBackend:
            def __init__(self, point):
                self.point, self.calls = point, 0

            def predict(self, points, pose7):
                self.calls += 1
                return {"contact_point": self.point, "orientation": [99., 87., 0.],
                        "push_distance": 987.}

        # Original point is off the boundary and closest to an invalid candidate.
        raw = (self.backend.candidate_points_local[0] @ rotation(self.initial_pose[2]).T
               + self.initial_pose[:2] + [.2, -.3])
        official = FakeOfficialBackend(raw)
        adapter = RHPProjectedAdapter(official, self.backend, point_count=64)
        _, prediction = adapter.predict_poses(self.initial_pose, self.end_poses[17])
        candidates = (self.backend.candidate_points_local @ rotation(self.initial_pose[2]).T
                      + self.initial_pose[:2])
        legal = np.flatnonzero(self.backend.valid_mask)
        expected = legal[np.argmin(np.linalg.norm(candidates[legal] - raw, axis=1))]
        self.assertNotEqual(expected, 0)
        self.assertEqual(adapter.last_diagnostics["candidate_index"], expected)
        self.assertTrue(adapter.last_diagnostics["raw_contact_invalid"])
        np.testing.assert_allclose(prediction.contact_point, candidates[expected], atol=2e-5)
        normal = self.backend.candidate_normals_local[expected] @ rotation(self.initial_pose[2]).T
        np.testing.assert_allclose(prediction.orientation, -normal, atol=1e-6)
        self.assertEqual(prediction.push_distance, 20.)
        self.assertEqual(official.calls, 1)
        self.assertEqual(adapter.prediction_calls, 1)
        self.assertEqual(self.backend.prediction_calls, 0)

    def test_bad_bank_hash_and_unsupported_manifest_are_rejected(self):
        for kind in ("tampered", "unsupported"):
            destination = self.root / kind
            shutil.copytree(self.bank_dir, destination)
            if kind == "tampered":
                (destination / "context.json").write_text("{}")
            else:
                path = destination / "manifest-bank.json"
                manifest = json.loads(path.read_text())
                manifest["environment_id"] = "different_physics"
                path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                LookupContactBackend(destination)

    def test_legacy_backend_rejects_nonrigid_or_nonplanar_inputs(self):
        adapter = LookupRHPAdapter(self.backend)
        original = adapter.make_input_from_poses(self.initial_pose, self.end_poses[17])
        points = original.current_points_3d.copy()
        points[3, 0] += 4.
        with self.assertRaises(ValueError):
            self.backend.predict(points, original.pose7)
        points = original.current_points_3d.copy()
        points[:, 2] = 1.
        with self.assertRaises(ValueError):
            self.backend.predict(points, original.pose7)


class StoredBankTests(unittest.TestCase):
    @unittest.skipUnless((DEFAULT_BANK_DIR / "clean_queries_v1/references_clean.npz").exists(),
                         "Optional collected bank is not available")
    def test_stored_test_query_matches_direct_frozen_response_error(self):
        backend = LookupContactBackend(DEFAULT_BANK_DIR)
        with np.load(DEFAULT_BANK_DIR / "clean_queries_v1/references_clean.npz", allow_pickle=False) as data:
            row = np.flatnonzero((data["split"] == "test") & (data["source"] == "random_se2"))[0]
            flow, target = data["flow_input"][row], data["target_pose"][row]
        direct = np.mean(np.sum((backend.responses - flow)**2, axis=2), axis=1) / backend.length_scale**2
        direct[~backend.valid_mask] = np.inf
        result = backend.predict_poses(backend.initial_pose, target)
        self.assertEqual(backend.last_diagnostics["candidate_index"], int(np.argmin(direct)))
        np.testing.assert_allclose(result["contact_scores"][backend.valid_mask],
                                   -direct[backend.valid_mask], atol=1e-12)

    def test_import_does_not_load_torch(self):
        result = subprocess.run(
            [sys.executable, "-c", "import sys; import pusht_lookup_backend; "
             "assert 'torch' not in sys.modules"], cwd=ROOT,
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
