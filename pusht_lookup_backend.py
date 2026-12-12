"""Use the fixed T response bank through the existing PushT prediction interface.

The upstream planner still constructs the reference SE(2) motion and flow.
Lookup selects a contact from measured responses; it does not generate flow.
Neither lookup nor the projected adapter imports or loads an RHP checkpoint.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from flow_contact_queries import score_flows
from pusht_rhp_adapter import RHP2DAdapter, RHP2DPrediction, tee_boundary_local


ENVIRONMENT_ID = "pusht_legacy_no_wall_v1"
PRIMITIVE_ID = "normal_approach_then_20px_90substeps_v1"
DEFAULT_BANK_DIR = Path(__file__).resolve().parent / "data/flow_contact/pilot_t_v1"
LEGACY_OUTLINE = np.array(
    [[-60., 0.], [60., 0.], [60., 30.], [15., 30.],
     [15., 120.], [-15., 120.], [-15., 30.], [-60., 30.]], dtype=np.float64)


def _rotation(angle):
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.array([[cosine, -sine], [sine, cosine]], dtype=np.float64)


def _pose(value, name):
    value = np.asarray(value, dtype=np.float64)
    if value.shape != (3,) or not np.isfinite(value).all():
        raise ValueError(f"{name} must be a finite SE(2) pose [x,y,angle]")
    return value


def _npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name].copy() for name in data.files}


def _mask(values, count, name):
    values = np.asarray(values)
    if (values.shape != (count,) or values.dtype.kind not in "biuf"
            or not np.isfinite(values).all()
            or not np.all((values == 0) | (values == 1))):
        raise ValueError(f"{name} must be a boolean mask [{count}]")
    return values.astype(bool)


def _finite_array(values, shape, name):
    values = np.asarray(values, dtype=np.float64)
    if values.shape != shape or not np.isfinite(values).all():
        raise ValueError(f"{name} must be finite with shape {shape}")
    return values


def _prediction(result, name):
    return RHP2DPrediction(
        contact_point=np.asarray(result["contact_point"], dtype=np.float32)[:2],
        orientation=np.asarray(result["orientation"], dtype=np.float32)[:2],
        push_distance=float(result["push_distance"]),
        backend_name=name,
        contact_scores=np.asarray(result["contact_scores"], dtype=np.float32),
        score_points=np.asarray(result["score_points"], dtype=np.float32),
    )


class LookupContactBackend:
    """Select among 64 contacts using the bank's fixed 128 material points.

    ``predict_poses`` is preferred because the physical poses are already known.
    The legacy ``predict(points3d, pose7)`` additionally supports ordered samples
    produced by ``tee_boundary_local`` at any count >= 8, including 64 and 128.
    It fits that known T geometry, not the response bank's sampling identities.
    """

    backend_name = "ResponseBankLookup64"

    def __init__(self, bank_dir=DEFAULT_BANK_DIR):
        self.bank_dir = Path(bank_dir).expanduser().resolve()
        self.manifest = json.loads((self.bank_dir / "manifest-bank.json").read_text())
        if self.manifest.get("passed") is not True:
            raise ValueError("Response bank has not passed its collection checks")
        if (self.manifest.get("environment_id") != ENVIRONMENT_ID
                or self.manifest.get("primitive_id") != PRIMITIVE_ID):
            raise ValueError("Unsupported response-bank environment or primitive")
        recorded = self.manifest.get("files", {})
        required = ("geometry.npz", "response_bank.npz", "context.json")
        if not isinstance(recorded, dict) or not all(name in recorded for name in required):
            raise ValueError("Response-bank manifest lacks required file hashes")
        for name, expected in recorded.items():
            path = (self.bank_dir / name).resolve()
            if not path.is_relative_to(self.bank_dir):
                raise ValueError("Manifest path escapes the response-bank directory")
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Response-bank integrity check failed: {name}")
        self.context = json.loads((self.bank_dir / "context.json").read_text())
        self.geometry = _npz(self.bank_dir / "geometry.npz")
        self.bank = _npz(self.bank_dir / "response_bank.npz")
        self._validate_context()
        self.outline_local = _finite_array(self.geometry["outline_local"], (8, 2), "outline_local")
        if not np.allclose(self.outline_local, LEGACY_OUTLINE, rtol=0, atol=1e-6):
            raise ValueError("Response-bank outline differs from the supported legacy T")
        self.initial_pose = _pose(self.geometry["initial_pose"], "bank initial_pose")
        self.local_points = _finite_array(
            self.geometry["material_points_local"], (128, 2), "material_points_local")
        self.initial_points = _finite_array(
            self.geometry["initial_points"], (128, 2), "initial_points")
        expected = self.local_points @ _rotation(self.initial_pose[2]).T + self.initial_pose[:2]
        if not np.allclose(expected, self.initial_points, rtol=0, atol=1e-6):
            raise ValueError("Bank material points do not match its initial pose")
        self.candidate_points_local = _finite_array(
            self.geometry["candidates_local"], (64, 2), "candidates_local")
        self.candidate_normals_local = _finite_array(
            self.geometry["candidate_normals_local"], (64, 2), "candidate_normals_local")
        if not np.allclose(np.linalg.norm(self.candidate_normals_local, axis=1), 1, atol=1e-6):
            raise ValueError("Bank contact normals must be unit outward vectors")
        self.valid_mask = (
            _mask(self.geometry["candidate_valid_mask"], 64, "candidate_valid_mask")
            & _mask(self.bank["observed_mask"], 64, "observed_mask")
            & _mask(self.bank["numeric_valid_mask"], 64, "numeric_valid_mask")
        )
        if not self.valid_mask.any():
            raise ValueError("Response bank has no observed, valid contact")
        self.responses = np.asarray(self.bank["flow_exec"], dtype=np.float64)
        if (self.responses.shape != (64, 128, 2)
                or not np.isfinite(self.responses[self.valid_mask]).all()):
            raise ValueError("Bank responses must be finite [64,128,2] on valid candidates")
        self.hold = np.asarray(self.bank["flow_hold"], dtype=np.float64)
        if self.hold.shape == (128, 2):
            self.hold = np.broadcast_to(self.hold, self.responses.shape)
        if (self.hold.shape != self.responses.shape
                or not np.isfinite(self.hold[self.valid_mask]).all()):
            raise ValueError("Bank hold responses do not match its material points")
        self.length_scale = float(self.geometry["length_scale"])
        if not np.isfinite(self.length_scale) or self.length_scale <= 0:
            raise ValueError("Bank length scale must be positive")
        self.prediction_calls = 0
        self.last_diagnostics = {}

    def _validate_context(self):
        context = self.context
        if (context.get("environment_id") != ENVIRONMENT_ID
                or context.get("primitive_id") != PRIMITIVE_ID
                or context.get("units") != {"length": "px", "time": "s", "angle": "rad"}):
            raise ValueError("Unsupported context or units")
        physical, primitive = context["physical_parameters"], context["primitive"]
        scalars = {"mass": 1.0, "moment": 3000.0, "pusher_radius": 15.0,
                   "damping": 0.0, "walls": 0}
        if any(not np.isclose(physical.get(key, np.nan), value) for key, value in scalars.items()):
            raise ValueError("Lookup supports only the fixed legacy no-wall physics")
        if (physical.get("pusher_body_type") != "KINEMATIC"
                or not np.allclose(physical["center_of_gravity_local"], [0, 45])
                or not np.allclose(physical["gravity"], [0, 0])
                or not np.allclose(physical["shape_frictions"], 0)
                or not np.allclose(physical["shape_elasticities"], 0)):
            raise ValueError("Response-bank contact or body physics are unsupported")
        expected = {"dt": .01, "kp": 50., "kv": 14., "target_substeps": 3,
                    "post_contact_targets": 30, "post_contact_substeps": 90,
                    "post_contact_target_distance_px": 20.}
        if (any(not np.isclose(primitive.get(key, np.nan), value) for key, value in expected.items())
                or primitive.get("clip_targets") is not False
                or primitive.get("preserve_velocities_at_contact") is not True):
            raise ValueError("Response-bank controller primitive is unsupported")

    def validate_environment(self, env, *, require_static=False):
        """Check physical compatibility; transient velocity is reported separately.

        The caller must execute the recorded contact primitive. This check does
        not silently change the demo's action clipping, approach or time window.
        """
        import pymunk

        physical = self.context["physical_parameters"]
        block, agent, space = env.block, env.agent, env.space
        agent_shapes, block_shapes = list(agent.shapes), list(block.shapes)
        unexpected = [shape for shape in space.shapes
                      if shape not in agent_shapes and shape not in block_shapes]
        if unexpected:
            raise ValueError("Lookup response bank requires a physical environment without walls")
        if len(agent_shapes) != 1 or not isinstance(agent_shapes[0], pymunk.Circle):
            raise ValueError("Lookup requires the circular pusher from its response bank")
        checks = {
            "mass": (block.mass, physical["mass"]),
            "moment": (block.moment, physical["moment"]),
            "pusher_radius": (agent_shapes[0].radius, physical["pusher_radius"]),
            "damping": (space.damping, physical["damping"]),
            "iterations": (space.iterations, physical["iterations"]),
            "collision_slop": (space.collision_slop, physical["collision_slop"]),
            "collision_bias": (space.collision_bias, physical["collision_bias"]),
            "collision_persistence": (space.collision_persistence, physical["collision_persistence"]),
        }
        if any(not np.isclose(actual, expected) for actual, expected in checks.values()):
            raise ValueError("Demo physics differ from the response-bank context")
        if (agent.body_type != pymunk.Body.KINEMATIC
                or not np.allclose(block.center_of_gravity, physical["center_of_gravity_local"])
                or not np.allclose(space.gravity, physical["gravity"])
                or any(shape.friction != 0 or shape.elasticity != 0
                       for shape in [*agent_shapes, *block_shapes])):
            raise ValueError("Demo body/contact parameters differ from the response-bank context")
        # Verify that the two collision polygons describe the same legacy T.
        expected_vertices = np.array(
            [[-60, 0], [60, 0], [60, 30], [-60, 30],
             [-15, 30], [15, 30], [15, 120], [-15, 120]], dtype=float)
        try:
            vertices = np.array([tuple(v) for shape in block_shapes for v in shape.get_vertices()])
        except AttributeError as error:
            raise ValueError("Lookup only supports the legacy polygonal T") from error
        if (vertices.shape != expected_vertices.shape
                or not np.allclose(vertices[np.lexsort(vertices.T[::-1])],
                                   expected_vertices[np.lexsort(expected_vertices.T[::-1])])):
            raise ValueError("Demo object geometry differs from the bank's fixed T")
        speeds = {"object_speed_px_s": float(np.linalg.norm(block.velocity)),
                  "object_angular_speed_rad_s": float(abs(block.angular_velocity))}
        if require_static and (speeds["object_speed_px_s"] > 1e-8
                               or speeds["object_angular_speed_rad_s"] > 1e-8):
            raise ValueError("Static response lookup requires a stationary object")
        return {"environment_id": ENVIRONMENT_ID, "primitive_id": PRIMITIVE_ID,
                "physical_compatibility_passed": True, **speeds}

    def query_data(self, current_pose, target_pose):
        current = _pose(current_pose, "current_pose")
        target = _pose(target_pose, "target_pose")
        rotation = _rotation(current[2])
        current_points = self.local_points @ rotation.T + current[:2]
        future_points = self.local_points @ _rotation(target[2]).T + target[:2]
        # Both points and flow are expressed in the bank's original frame.
        canonical_flow = ((future_points - current_points) @ rotation
                          @ _rotation(self.initial_pose[2]).T)
        candidates = self.candidate_points_local @ rotation.T + current[:2]
        normals = self.candidate_normals_local @ rotation.T
        rms = float(np.sqrt(np.mean(np.sum(canonical_flow**2, axis=1))))
        return current, target, canonical_flow, candidates, normals, rms

    def predict_poses(self, current_pose, target_pose):
        _, _, flow, candidates, normals, rms = self.query_data(current_pose, target_pose)
        errors = score_flows(flow[None], self.responses, self.length_scale, self.valid_mask)[0]
        valid_indices = np.flatnonzero(self.valid_mask)
        index = int(valid_indices[np.argmin(errors[self.valid_mask])])
        hold_error = float(np.mean(np.sum((self.hold[index] - flow)**2, axis=1)) / self.length_scale**2)
        stop = rms <= .5
        scores = -errors
        scores[~self.valid_mask] = float(np.min(scores[self.valid_mask]) - 1.)
        self.prediction_calls += 1
        self.last_diagnostics = {
            "backend": self.backend_name, "candidate_index": index,
            "candidate_count": 64, "material_point_count": 128,
            "normalized_error": float(errors[index]),
            "rms_error_px": float(np.sqrt(errors[index]) * self.length_scale),
            "hold_normalized_error": hold_error,
            "effective_normalized_error": hold_error if stop else float(errors[index]),
            "effective_rms_error_px": float(np.sqrt(hold_error if stop else errors[index]) * self.length_scale),
            "gap_over_hold": float(errors[index] - hold_error),
            "improvement_over_hold": float(hold_error - errors[index]),
            "desired_flow_rms_px": rms, "stop": stop,
            "stop_threshold_px": .5, "primitive_id": PRIMITIVE_ID,
            "prediction_calls": self.prediction_calls,
            "bank_directory": str(self.bank_dir),
        }
        return {"contact_point": candidates[index], "orientation": -normals[index],
                "push_distance": 0. if stop else 20.,
                "contact_scores": scores, "score_points": candidates}

    def predict(self, current_points_3d, pose7):
        points = np.asarray(current_points_3d, dtype=np.float64)
        relative = np.asarray(pose7, dtype=np.float64)
        if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 8
                or not np.isfinite(points).all() or not np.allclose(points[:, 2], 0, atol=1e-5)):
            raise ValueError("Legacy lookup input must be ordered planar T samples [N,3], N>=8")
        if (relative.shape != (7,) or not np.isfinite(relative).all()
                or not np.allclose(relative[[2, 4, 5]], 0, atol=1e-5)
                or not np.isclose(np.linalg.norm(relative[3:]), 1, atol=1e-4)):
            raise ValueError("pose7 must describe a finite planar rigid transform")
        local, _ = tee_boundary_local(len(points))
        local, world = np.asarray(local, dtype=float), points[:, :2]
        u, _, vt = np.linalg.svd((local - local.mean(axis=0)).T @ (world - world.mean(axis=0)))
        rotation = vt.T @ u.T
        if np.linalg.det(rotation) < 0:
            vt[-1] *= -1
            rotation = vt.T @ u.T
        origin = world.mean(axis=0) - rotation @ local.mean(axis=0)
        fitted = local @ rotation.T + origin
        if np.max(np.linalg.norm(fitted - world, axis=1)) > 1e-3:
            raise ValueError("Legacy point cloud is not the supported ordered rigid T; use predict_poses")
        angle = float(np.arctan2(rotation[1, 0], rotation[0, 0]))
        current = np.r_[origin, angle]
        target = np.r_[origin + rotation @ relative[:2],
                       angle + 2 * np.arctan2(relative[6], relative[3])]
        return self.predict_poses(current, target)


class LookupRHPAdapter(RHP2DAdapter):
    """Preserve demo input/flow rendering while scoring fixed bank materials."""

    def __init__(self, bank_dir=DEFAULT_BANK_DIR, point_count=64):
        backend = bank_dir if isinstance(bank_dir, LookupContactBackend) else LookupContactBackend(bank_dir)
        super().__init__(backend, point_count=point_count)

    @property
    def last_diagnostics(self):
        return self.predictor.last_diagnostics

    def validate_environment(self, env, **kwargs):
        return self.predictor.validate_environment(env, **kwargs)

    def _predict_input(self, rhp_input):
        result = self.predictor.predict_poses(rhp_input.current_pose, rhp_input.target_pose)
        return rhp_input, _prediction(result, self.predictor.backend_name)


class RHPProjectedAdapter(RHP2DAdapter):
    """Project one official RHP contact onto common legal contacts geometrically.

    Native RHP orientation and distance are deliberately replaced by the shared
    inward normal and fixed 20 px primitive. Native RHP remains a separate demo
    backend. No actual response is used to choose the projection candidate.
    """

    backend_name = "RHP+LegalProjection64"

    def __init__(self, predictor, bank_dir=DEFAULT_BANK_DIR, point_count=64):
        super().__init__(predictor, point_count=point_count)
        self.bank_backend = bank_dir if isinstance(bank_dir, LookupContactBackend) else LookupContactBackend(bank_dir)
        self.last_diagnostics = {}
        self.prediction_calls = 0

    def validate_environment(self, env, **kwargs):
        return self.bank_backend.validate_environment(env, **kwargs)

    def _predict_input(self, rhp_input):
        result = self.predictor.predict(rhp_input.current_points_3d, rhp_input.pose7)
        raw = result["contact_point"] if isinstance(result, dict) else result[0]
        raw = np.asarray(raw, dtype=np.float64).reshape(-1)
        if len(raw) < 2 or not np.isfinite(raw[:2]).all():
            raise ValueError("RHP returned a non-finite contact")
        raw = raw[:2]
        bank = self.bank_backend
        current, _, _, candidates, normals, rms = bank.query_data(
            rhp_input.current_pose, rhp_input.target_pose)
        distances = np.linalg.norm(candidates - raw, axis=1)
        valid_indices = np.flatnonzero(bank.valid_mask)
        index = int(valid_indices[np.argmin(distances[bank.valid_mask])])
        # Boundary distance measures an invalid original point separately from
        # the finite-grid projection distance; neither uses physical responses.
        outline = bank.outline_local
        local_raw = (raw - current[:2]) @ _rotation(current[2])
        edges = np.roll(outline, -1, axis=0) - outline
        fraction = np.clip(np.sum((local_raw - outline) * edges, axis=1)
                           / np.sum(edges**2, axis=1), 0, 1)
        boundary_distance = float(np.linalg.norm(
            local_raw - (outline + fraction[:, None] * edges), axis=1).min())
        self.prediction_calls += 1
        self.last_diagnostics = {
            "backend": self.backend_name, "candidate_index": index,
            "raw_contact_point": raw.tolist(),
            "raw_to_boundary_distance_px": boundary_distance,
            "raw_to_candidate_distance_px": float(distances[index]),
            "raw_contact_invalid": boundary_distance > 1e-3,
            "raw_off_boundary": boundary_distance > 1e-3,
            "raw_contact_invalid_definition": "off the supported T boundary by >0.001 px",
            "projection_rule": "nearest common legal candidate; geometry only",
            "desired_flow_rms_px": rms, "stop": rms <= .5,
            "primitive_id": PRIMITIVE_ID, "prediction_calls": self.prediction_calls,
        }
        scores = -distances / bank.length_scale
        scores[~bank.valid_mask] = float(scores[bank.valid_mask].min() - 1.)
        projected = {"contact_point": candidates[index], "orientation": -normals[index],
                     "push_distance": 0. if rms <= .5 else 20.,
                     "contact_scores": scores, "score_points": candidates}
        return rhp_input, _prediction(projected, self.backend_name)
