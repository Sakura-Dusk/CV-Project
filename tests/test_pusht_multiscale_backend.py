"""Joint action selection checks using an explicitly synthetic response bank."""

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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from flow_contact_queries import rigid_flow, target_poses  # noqa: E402
from pusht_lookup_backend import DEFAULT_BANK_DIR  # noqa: E402
from pusht_multiscale_backend import (  # noqa: E402
    DEFAULT_MULTISCALE_BANK_DIR, DISTANCES_PX, MULTISCALE_PRIMITIVE_ID,
    MultiscaleLookupAdapter, MultiscaleLookupBackend,
)
from pusht_rhp_adapter import RHP2DAdapter  # noqa: E402
from test_pusht_lookup_backend import make_synthetic_bank, rotation  # noqa: E402


def signed_manifest(directory, manifest):
    manifest["files"] = {
        name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
        for name in ("geometry.npz", "context.json", "multiscale_bank.npz")
    }
    (directory / "manifest-multiscale.json").write_text(json.dumps(manifest), encoding="utf-8")


def synthetic_multiscale_bank(root):
    base = root / "base"
    initial_pose, end_poses = make_synthetic_bank(base)
    directory = root / "multiscale"
    directory.mkdir()
    shutil.copyfile(base / "geometry.npz", directory / "geometry.npz")
    context = json.loads((base / "context.json").read_text())
    context["primitive_id"] = MULTISCALE_PRIMITIVE_ID
    context["base_bank_directory"] = str(base)
    context["primitive"]["distances_px"] = DISTANCES_PX.tolist()
    (directory / "context.json").write_text(json.dumps(context), encoding="utf-8")
    with np.load(base / "geometry.npz", allow_pickle=False) as data:
        points = data["initial_points"].copy()
    with np.load(base / "response_bank.npz", allow_pickle=False) as data:
        original = data["flow_exec"].copy()
    translations = original.mean(axis=1)
    angles = end_poses[:, 2] - initial_pose[2]
    responses = np.stack([rigid_flow(points, translations * distance / 20,
                                    angles * distance / 20) for distance in DISTANCES_PX], axis=1)
    responses[:, 3] = original  # preserve the original measured-slot contract exactly
    np.savez_compressed(
        directory / "multiscale_bank.npz", flow_exec=responses, distances_px=DISTANCES_PX,
        observed_mask=np.ones((64, 4), dtype=bool),
        numeric_valid_mask=np.ones((64, 4), dtype=bool),
        valid_mask=np.ones((64, 4), dtype=bool), flow_hold=np.zeros((128, 2)),
    )
    manifest = {"schema_version": 1, "passed": True,
                "environment_id": context["environment_id"],
                "primitive_id": MULTISCALE_PRIMITIVE_ID, "base_bank_directory": str(base)}
    signed_manifest(directory, manifest)
    return directory, initial_pose, points, responses, translations, angles


class MultiscaleBackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="synthetic_multiscale_lookup_test_")
        cls.root = Path(cls.temporary.name)
        (cls.directory, cls.pose, cls.points, cls.responses,
         cls.translations, cls.angles) = synthetic_multiscale_bank(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def setUp(self):
        self.backend = MultiscaleLookupBackend(self.directory)

    def target(self, displacement, angle):
        return target_poses(self.pose, self.points.mean(axis=0),
                            np.asarray(displacement)[None], np.array([angle]))[0]

    def test_joint_lookup_matches_direct_256_action_errors_and_hold(self):
        # A measured 5px-slot response determines contact and distance jointly.
        candidate, distance_index = 17, 1
        target = self.target(self.translations[candidate] * .25,
                             self.angles[candidate] * .25)
        result = self.backend.predict_poses(self.pose, target)
        flow = self.responses[candidate, distance_index]
        errors = np.mean(np.sum((self.responses - flow)**2, axis=-1), axis=-1)
        errors[~self.backend.multiscale_valid_mask] = np.inf
        # This fixture's initial pose is rotated, so direct flow is in that
        # original frame, exactly like the backend's canonical query.
        expected_candidate, expected_distance = np.unravel_index(np.argmin(errors), errors.shape)
        diagnostic = self.backend.last_diagnostics
        self.assertFalse(diagnostic["hold_selected"])
        self.assertEqual((diagnostic["candidate_index"], diagnostic["distance_index"]),
                         (int(expected_candidate), int(expected_distance)))
        self.assertEqual(diagnostic["action_index"], candidate * 4 + distance_index)
        self.assertEqual(result["push_distance"], 5.)
        self.assertLess(diagnostic["rms_error_px"], 1e-10)
        np.testing.assert_allclose(result["contact_scores"][self.backend.valid_mask],
                                   -errors.min(axis=1)[self.backend.valid_mask] / self.backend.length_scale**2,
                                   atol=1e-12)

    def test_nonzero_request_can_select_hold_without_declaring_task_success(self):
        self.backend.multiscale_responses[:] = [10., 0.]
        result = self.backend.predict_poses(self.pose, self.target([1., 0.], 0.))
        diagnostic = self.backend.last_diagnostics
        self.assertTrue(diagnostic["hold_selected"])
        self.assertFalse(diagnostic["input_stop_rule"])
        self.assertIsNone(diagnostic["candidate_index"])
        self.assertIsNone(diagnostic["distance_index"])
        self.assertEqual(diagnostic["action_index"], -1)
        self.assertEqual(diagnostic["hold_reason"], "hold_error_no_worse")
        self.assertIsNone(diagnostic["task_success"])
        self.assertEqual(result["push_distance"], 0.)
        np.testing.assert_array_equal(result["orientation"], [0., 0.])

    def test_hold_wins_exact_ties_and_push_ties_prefer_short_distance_then_contact(self):
        # Each response is a rigid pure translation; no goal coverage is used.
        self.backend.multiscale_responses[:] = [2., 0.]
        self.backend.predict_poses(self.pose, self.target([1., 0.], 0.))
        self.assertTrue(self.backend.last_diagnostics["hold_selected"])
        self.backend.multiscale_responses[:] = [10., 0.]
        for candidate, distance in ((7, 1), (9, 0), (5, 0)):
            self.backend.multiscale_responses[candidate, distance] = [3., 0.]
        self.backend.predict_poses(self.pose, self.target([3., 0.], 0.))
        self.assertEqual(self.backend.last_diagnostics["candidate_index"], 5)
        self.assertEqual(self.backend.last_diagnostics["distance_index"], 0)
        self.assertEqual(self.backend.last_diagnostics["action_index"], 20)

    def test_nearzero_rule_can_hold_even_if_a_push_fits_better(self):
        self.backend.multiscale_responses[1, 0] = [.4, 0.]
        self.backend.predict_poses(self.pose, self.target([.4, 0.], 0.))
        self.assertTrue(self.backend.last_diagnostics["input_stop_rule"])
        self.assertEqual(self.backend.last_diagnostics["hold_reason"], "input_near_zero")

    def test_invalid_action_and_invalid_contact_never_win(self):
        self.backend.multiscale_responses[:] = [10., 0.]
        self.backend.multiscale_responses[2, 0] = [3., 0.]
        self.backend.multiscale_responses[0, :] = [3., 0.]
        self.backend.multiscale_valid_mask[2, 0] = False
        self.backend.multiscale_responses[5, 1] = [2.9, 0.]
        result = self.backend.predict_poses(self.pose, self.target([3., 0.], 0.))
        self.assertEqual(self.backend.last_diagnostics["candidate_index"], 5)
        self.assertEqual(self.backend.last_diagnostics["distance_index"], 1)
        self.assertEqual(len(result["contact_scores"]), 64)

    def test_adapter_preserves_64_scores_equivariance_and_64_128_sampling(self):
        target = self.target(self.translations[17] * .25, self.angles[17] * .25)
        results = []
        for count in (64, 128):
            adapter = MultiscaleLookupAdapter(self.backend, point_count=count)
            data, prediction = adapter.predict_poses(self.pose, target)
            self.assertEqual(len(data.current_points_2d), count)
            self.assertEqual(len(prediction.contact_scores), 64)
            self.assertEqual(prediction.backend_name, "ResponseBankMultiscale64x4")
            results.append(prediction)
        np.testing.assert_array_equal(results[0].contact_point, results[1].contact_point)
        transform, offset, angle = rotation(1.12), np.array([-30., 41.]), 1.12
        def move(pose):
            return np.r_[transform @ pose[:2] + offset, pose[2] + angle]
        result = self.backend.predict_poses(move(self.pose), move(target))
        np.testing.assert_allclose(result["contact_point"], transform @ results[0].contact_point + offset, atol=3e-5)
        np.testing.assert_allclose(result["orientation"], transform @ results[0].orientation, atol=1e-6)
        self.assertEqual(result["push_distance"], 5.)
        # Even a plain legacy adapter routes its point-cloud fit to joint lookup.
        _, legacy = RHP2DAdapter(self.backend, point_count=64).predict_poses(self.pose, target)
        np.testing.assert_allclose(legacy.contact_point, results[0].contact_point, atol=3e-5)

    def test_tampered_files_and_changed_original20_slot_are_rejected(self):
        for change in ("hash", "original_slot"):
            destination = self.root / change
            shutil.copytree(self.directory, destination)
            path = destination / "multiscale_bank.npz"
            with np.load(path, allow_pickle=False) as stored:
                data = {key: stored[key].copy() for key in stored.files}
            data["flow_exec"][1, 3, 0, 0] += .1
            np.savez_compressed(path, **data)
            if change == "original_slot":
                manifest = json.loads((destination / "manifest-multiscale.json").read_text())
                signed_manifest(destination, manifest)
            with self.assertRaises(ValueError):
                MultiscaleLookupBackend(destination)

    def test_missing_base_bank_and_changed_distance_set_are_rejected(self):
        for change in ("base", "distance"):
            destination = self.root / f"invalid_{change}"
            shutil.copytree(self.directory, destination)
            manifest = json.loads((destination / "manifest-multiscale.json").read_text())
            if change == "base":
                manifest["base_bank_directory"] = str(self.root / "missing")
            else:
                path = destination / "multiscale_bank.npz"
                with np.load(path, allow_pickle=False) as stored:
                    data = {key: stored[key].copy() for key in stored.files}
                data["distances_px"][0] = 1.
                np.savez_compressed(path, **data)
            signed_manifest(destination, manifest)
            with self.assertRaises((ValueError, FileNotFoundError)):
                MultiscaleLookupBackend(destination)

    def test_import_does_not_load_torch(self):
        process = subprocess.run([sys.executable, "-c", "import sys; import pusht_multiscale_backend; "
                                  "assert 'torch' not in sys.modules"],
                                 cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(process.returncode, 0, process.stderr)

    def test_relocated_fallback_does_not_accept_a_different_signed_base_response(self):
        relocated = self.root / "wrong_pair_clone"
        base = relocated / "base"
        destination = relocated / "multiscale"
        shutil.copytree(self.directory, destination)
        shutil.copytree(self.root / "base", base)
        # The fallback has internally valid hashes and matching geometry, but
        # its original-20px response differs from the one this multi-bank used.
        path = base / "response_bank.npz"
        with np.load(path, allow_pickle=False) as stored:
            data = {key: stored[key].copy() for key in stored.files}
        data["flow_exec"][:, :, 0] += .1
        data["end_poses"][:, 0] += .1
        np.savez_compressed(path, **data)
        path = base / "manifest-bank.json"
        base_manifest = json.loads(path.read_text())
        base_manifest["files"]["response_bank.npz"] = hashlib.sha256(
            (base / "response_bank.npz").read_bytes()).hexdigest()
        path.write_text(json.dumps(base_manifest), encoding="utf-8")
        path = destination / "manifest-multiscale.json"
        manifest = json.loads(path.read_text())
        missing_recorded = self.root / "removed_original_host" / "base"
        self.assertFalse(missing_recorded.exists())
        manifest["base_bank_directory"] = str(missing_recorded)
        path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "20px responses must be preserved"):
            MultiscaleLookupBackend(destination)


@unittest.skipUnless((DEFAULT_MULTISCALE_BANK_DIR / "manifest-multiscale.json").exists(),
                     "Optional measured multiscale bank is unavailable")
class MeasuredMultiscaleBankTests(unittest.TestCase):
    def test_real_response_query_matches_direct_256_actions_plus_hold(self):
        backend = MultiscaleLookupBackend()
        candidate, distance = 40, 1
        flow = backend.multiscale_responses[candidate, distance]
        end_pose = backend.multiscale_bank["end_poses"][candidate, distance]
        backend.predict_poses(backend.initial_pose, end_pose)
        direct = np.mean(np.sum((backend.multiscale_responses - flow)**2, axis=-1), axis=-1)
        direct[~backend.multiscale_valid_mask] = np.inf
        hold = float(np.mean(np.sum((backend.multiscale_hold - flow)**2, axis=1)))
        self.assertAlmostEqual(backend.last_diagnostics["normalized_error"],
                               min(float(direct.min()), hold) / backend.length_scale**2, places=12)

    def test_copied_real_banks_load_when_the_recorded_original_host_path_is_missing(self):
        # Use complete real files and manifests, while forcing the recorded base
        # location to a nonexistent host directory. The test therefore cannot
        # accidentally succeed by reading this workspace's original base bank.
        original_manifest_path = DEFAULT_MULTISCALE_BANK_DIR / "manifest-multiscale.json"
        original_manifest_hash = hashlib.sha256(original_manifest_path.read_bytes()).hexdigest()
        with tempfile.TemporaryDirectory(prefix="relocated_real_multiscale_clone_") as temporary:
            root = Path(temporary)
            base = root / "clone/data/flow_contact/pilot_t_v1"
            multiscale = root / "clone/data/flow_contact/pilot_t_multiscale_v1"
            shutil.copytree(DEFAULT_BANK_DIR, base)
            shutil.copytree(DEFAULT_MULTISCALE_BANK_DIR, multiscale)
            path = multiscale / "manifest-multiscale.json"
            manifest = json.loads(path.read_text())
            unavailable = root / "retired_host/home/research/data/flow_contact/pilot_t_v1"
            self.assertFalse(unavailable.exists())
            manifest["base_bank_directory"] = str(unavailable)
            path.write_text(json.dumps(manifest), encoding="utf-8")
            backend = MultiscaleLookupBackend(multiscale)
            self.assertEqual(backend.base_bank_directory, base.resolve())
            self.assertEqual(backend.multiscale_manifest["base_bank_directory"], str(unavailable))
            np.testing.assert_array_equal(backend.multiscale_responses[:, 3], backend.responses)
            target = backend.multiscale_bank["end_poses"][40, 1]
            result = backend.predict_poses(backend.initial_pose, target)
            self.assertEqual(backend.last_diagnostics["candidate_index"], 40)
            self.assertEqual(result["push_distance"], 5.)
            self.assertLess(backend.last_diagnostics["rms_error_px"], 1e-9)
        self.assertEqual(hashlib.sha256(original_manifest_path.read_bytes()).hexdigest(),
                         original_manifest_hash)


if __name__ == "__main__":
    unittest.main()
