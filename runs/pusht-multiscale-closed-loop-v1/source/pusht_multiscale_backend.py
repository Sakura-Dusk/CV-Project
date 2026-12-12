"""Joint lookup over measured contact/distance responses and an explicit hold.

This backend changes the action set to 64 contacts x four distances plus hold.
It scores only the visible reference flow, without using task-goal coverage.
The original fixed-20px backend and response bank remain unchanged.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from flow_contact_queries import score_flows
from pusht_lookup_backend import (
    ENVIRONMENT_ID, LookupContactBackend, LookupRHPAdapter, _mask, _npz,
)


MULTISCALE_PRIMITIVE_ID = "normal_approach_then_distance_90substeps_v1"
DEFAULT_MULTISCALE_BANK_DIR = (Path(__file__).resolve().parent
                               / "data/flow_contact/pilot_t_multiscale_v1")
DISTANCES_PX = np.array([2., 5., 10., 20.])


def _verify_manifest(directory):
    path = directory / "manifest-multiscale.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if (manifest.get("passed") is not True or manifest.get("schema_version") != 1
            or manifest.get("environment_id") != ENVIRONMENT_ID
            or manifest.get("primitive_id") != MULTISCALE_PRIMITIVE_ID):
        raise ValueError("Unsupported or unverified multiscale response-bank manifest")
    files = manifest.get("files", {})
    if not isinstance(files, dict) or not all(
        name in files for name in ("geometry.npz", "context.json", "multiscale_bank.npz")
    ):
        raise ValueError("Multiscale manifest lacks required file hashes")
    for name, expected in files.items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory):
            raise ValueError("Multiscale manifest path escapes its bank directory")
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Multiscale response-bank integrity check failed: {name}")
    if not isinstance(manifest.get("base_bank_directory"), str):
        raise ValueError("Multiscale manifest must identify its original fixed-distance bank")
    return manifest


class MultiscaleLookupBackend(LookupContactBackend):
    """Score 256 measured pushes plus hold on the fixed 128 material points.

    Exact ties prefer hold, then the shorter command distance, then the lowest
    contact index. Input RMS <=0.5 px always requests hold, matching the shared
    near-zero rule. Other holds minimize measured flow error; they do not mean
    the task succeeded. No goal-coverage field participates in selection.

    Action indices are ``candidate_index*4+distance_index``; hold has index -1.
    The 64 displayed contact scores marginalize distance by taking its minimum
    error. The corresponding per-contact distance indices are also recorded.
    """

    backend_name = "ResponseBankMultiscale64x4"

    def __init__(self, bank_dir=DEFAULT_MULTISCALE_BANK_DIR):
        directory = Path(bank_dir).expanduser().resolve()
        manifest = _verify_manifest(directory)
        base_directory = Path(manifest["base_bank_directory"]).expanduser()
        if not base_directory.is_absolute():
            base_directory = directory / base_directory
        # Parent validates the immutable original geometry, physics and hashes.
        super().__init__(base_directory)
        self.base_bank_directory = self.bank_dir
        base_geometry_hash = hashlib.sha256((self.base_bank_directory / "geometry.npz").read_bytes()).hexdigest()
        if manifest["files"]["geometry.npz"] != base_geometry_hash:
            raise ValueError("Multiscale geometry must exactly preserve the original candidate/material identities")
        self.bank_dir = directory
        self.multiscale_manifest = manifest
        self.multiscale_context = json.loads((directory / "context.json").read_text(encoding="utf-8"))
        self._validate_multiscale_context()
        self.multiscale_bank = _npz(directory / "multiscale_bank.npz")
        bank = self.multiscale_bank
        self.distances_px = np.asarray(bank["distances_px"], dtype=np.float64)
        if self.distances_px.shape != (4,) or not np.array_equal(self.distances_px, DISTANCES_PX):
            raise ValueError("The multiscale action set must use measured distances [2,5,10,20] px")
        self.multiscale_responses = np.asarray(bank["flow_exec"], dtype=np.float64)
        if self.multiscale_responses.shape != (64, 4, 128, 2):
            raise ValueError("Multiscale flow_exec must have shape [64,4,128,2]")
        observed = _mask(np.asarray(bank["observed_mask"]).reshape(-1), 256, "observed_mask")
        numeric = _mask(np.asarray(bank["numeric_valid_mask"]).reshape(-1), 256, "numeric_valid_mask")
        if np.asarray(bank["observed_mask"]).shape != (64, 4) or np.asarray(bank["numeric_valid_mask"]).shape != (64, 4):
            raise ValueError("Multiscale observed/numeric masks must have shape [64,4]")
        geometry_valid = _mask(self.geometry["candidate_valid_mask"], 64, "candidate_valid_mask")
        self.multiscale_valid_mask = (observed & numeric).reshape(64, 4) & geometry_valid[:, None]
        if "valid_mask" in bank:
            declared = np.asarray(bank["valid_mask"])
            if (declared.shape != (64, 4)
                    or not np.array_equal(_mask(declared.reshape(-1), 256, "valid_mask"), observed & numeric)):
                raise ValueError("Declared multiscale valid_mask disagrees with observed/numeric masks")
        if (not self.multiscale_valid_mask.any()
                or not np.isfinite(self.multiscale_responses[self.multiscale_valid_mask]).all()):
            raise ValueError("Multiscale bank has no finite observed push response")
        self.multiscale_hold = np.asarray(bank["flow_hold"], dtype=np.float64)
        if self.multiscale_hold.shape != (128, 2) or not np.isfinite(self.multiscale_hold).all():
            raise ValueError("Independent hold response must be finite [128,2]")
        if np.max(np.abs(self.multiscale_hold)) > 1e-6 * self.length_scale:
            raise ValueError("This stationary context requires an independently measured near-zero hold")
        if not np.array_equal(self.multiscale_responses[:, 3], self.responses, equal_nan=True):
            raise ValueError("The original 20px responses must be preserved exactly")
        self.valid_mask = self.multiscale_valid_mask.any(axis=1)
        self.prediction_calls = 0
        self.last_diagnostics = {}

    def _validate_multiscale_context(self):
        context = self.multiscale_context
        if (context.get("environment_id") != ENVIRONMENT_ID
                or context.get("primitive_id") != MULTISCALE_PRIMITIVE_ID
                or context.get("units") != self.context["units"]):
            raise ValueError("Multiscale context environment, primitive or units mismatch")
        physical = context.get("physical_parameters", {})
        for name, expected in self.context["physical_parameters"].items():
            if name not in physical:
                raise ValueError(f"Multiscale context lacks physical parameter {name}")
            actual = physical[name]
            if isinstance(expected, str):
                same = actual == expected
            else:
                same = np.asarray(actual).shape == np.asarray(expected).shape and np.allclose(actual, expected, rtol=0, atol=1e-10)
            if not same:
                raise ValueError(f"Multiscale context changes original physical parameter {name}")
        primitive = context.get("primitive", {})
        for name in ("dt", "kp", "kv", "target_substeps", "post_contact_targets",
                     "post_contact_substeps", "clip_targets", "preserve_velocities_at_contact"):
            if primitive.get(name) != self.context["primitive"][name]:
                raise ValueError(f"Multiscale primitive changes original controller parameter {name}")

    def validate_environment(self, env, **kwargs):
        result = super().validate_environment(env, **kwargs)
        result["primitive_id"] = MULTISCALE_PRIMITIVE_ID
        result["distances_px"] = self.distances_px.tolist()
        return result

    def predict_poses(self, current_pose, target_pose):
        current, _, flow, candidates, normals, rms = self.query_data(current_pose, target_pose)
        valid = self.multiscale_valid_mask.reshape(-1)
        errors = score_flows(flow[None], self.multiscale_responses.reshape(256, 128, 2),
                            self.length_scale, valid_mask=valid)[0].reshape(64, 4)
        hold_error = float(np.mean(np.sum((self.multiscale_hold - flow)**2, axis=1)) / self.length_scale**2)
        ordered_errors = np.where(self.multiscale_valid_mask, errors, np.inf).T
        # Transpose makes exact push ties distance-major, then contact-major.
        position = int(np.argmin(ordered_errors))
        distance_index, candidate_index = np.unravel_index(position, (4, 64))
        minimum_push_error = float(errors[candidate_index, distance_index])
        hold_selected = bool(rms <= .5 or hold_error <= minimum_push_error)
        hold_reason = "input_near_zero" if rms <= .5 else ("hold_error_no_worse" if hold_selected else None)
        selected_error = hold_error if hold_selected else minimum_push_error
        per_contact = np.min(np.where(self.multiscale_valid_mask, errors, np.inf), axis=1)
        per_contact_distance = np.argmin(np.where(self.multiscale_valid_mask, errors, np.inf), axis=1)
        per_contact_distance[~self.valid_mask] = -1
        scores = -per_contact
        scores[~self.valid_mask] = float(np.min(scores[self.valid_mask]) - 1.)
        self.prediction_calls += 1
        self.last_diagnostics = {
            "backend": self.backend_name,
            "candidate_index": None if hold_selected else int(candidate_index),
            "distance_index": None if hold_selected else int(distance_index),
            "command_distance_px": 0. if hold_selected else float(self.distances_px[distance_index]),
            "action_index": -1 if hold_selected else int(candidate_index * 4 + distance_index),
            "hold_selected": hold_selected, "hold_reason": hold_reason,
            "stop": hold_selected, "input_stop_rule": bool(rms <= .5),
            "stop_threshold_px": .5, "task_success": None,
            "candidate_count": 64, "push_action_count": 256, "hold_action_count": 1,
            "material_point_count": 128, "distances_px": self.distances_px.tolist(),
            "normalized_error": selected_error,
            "rms_error_px": float(np.sqrt(selected_error) * self.length_scale),
            "effective_normalized_error": selected_error,
            "effective_rms_error_px": float(np.sqrt(selected_error) * self.length_scale),
            "hold_normalized_error": hold_error,
            "minimum_push_normalized_error": minimum_push_error,
            "gap_over_hold": selected_error - hold_error,
            "improvement_over_hold": hold_error - selected_error,
            "best_push_improvement_over_hold": hold_error - minimum_push_error,
            "desired_flow_rms_px": rms,
            "per_contact_best_distance_index": per_contact_distance.tolist(),
            "tie_rule": "hold, then shorter measured distance, then lower candidate index; exact error ties",
            "primitive_id": MULTISCALE_PRIMITIVE_ID,
            "prediction_calls": self.prediction_calls,
            "bank_directory": str(self.bank_dir),
            "base_bank_directory": str(self.base_bank_directory),
        }
        return {
            "contact_point": current[:2].copy() if hold_selected else candidates[candidate_index],
            "orientation": np.zeros(2) if hold_selected else -normals[candidate_index],
            "push_distance": 0. if hold_selected else float(self.distances_px[distance_index]),
            "contact_scores": scores, "score_points": candidates,
            "hold_selected": hold_selected,
        }


class MultiscaleLookupAdapter(LookupRHPAdapter):
    """The existing RHP adapter interface with joint contact/distance lookup."""

    def __init__(self, bank_dir=DEFAULT_MULTISCALE_BANK_DIR, point_count=64):
        backend = bank_dir if isinstance(bank_dir, MultiscaleLookupBackend) else MultiscaleLookupBackend(bank_dir)
        super().__init__(backend, point_count=point_count)
