"""Compare analytic PushAny geometry, point force and real tool responses."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path

import gymnasium as gym
import numpy as np

from pushany.analytic_contact import (
    PointForceConfig, collect_point_bank, generate_queries, make_contact_model, score_point_bank, select_contact,
)
from pushany.analytic_env import prepare_tool_actions, rollout_tool_action, save_tool_rollout
from pushany.analytic_geometry import build_asset, load_asset
from pushany_bank import PrimitiveConfig


PILOT_SHAPES = ("upper-O", "upper-B", "upper-U", "analytic-circular-ring")
POSE = np.array((256., 256., 0.))


def _response(rollout):
    first = rollout.metadata["first_contacts"]
    states = rollout.arrays["states"]
    return dict(status=rollout.metadata["status"], success=rollout.metadata["contact_success"],
                first_contact_time=rollout.metadata.get("first_contact_time"),
                contact_position_error=max((event["position_error_px"] for event in first), default=None),
                contact_normal_error_degrees=max((event["normal_error_deg"] for event in first), default=None),
                end_poses=states[-1, 6:9].tolist(),
                displacement_px=float(np.linalg.norm(states[-1, 6:8] - states[0, 6:8])),
                rotation_degrees=float(np.degrees(states[-1, 8] - states[0, 8])))


def _evaluate_asset(library, output, shape_id):
    asset = load_asset(library / "assets" / shape_id)
    fine = build_asset(asset.source, replace(asset.config, mesh_error=.02, mesh_angle_degrees=5))
    if not (asset.geometry_hash == fine.geometry_hash and asset.sampling_hash == fine.sampling_hash
            and asset.report["boundary_hausdorff_error"] >= fine.report["boundary_hausdorff_error"] - 1e-10):
        raise RuntimeError(f"{shape_id}: mesh refinement changed semantic geometry or failed to converge")
    plans = [prepare_tool_actions(a) for a in (asset, fine)]
    candidate_ids = np.flatnonzero(plans[0].action_mask & plans[1].action_mask & (asset.candidates.corner_id == -1))
    # Choose a right-facing smooth candidate close to the material horizontal axis.
    score = asset.normals_local[candidate_ids, 0] - np.abs(asset.points_local[candidate_ids, 1]) * .0008
    candidate = int(candidate_ids[np.argmax(score)])
    traces = [rollout_tool_action(a, candidate, object_pose=POSE, plan=plan) for a, plan in zip((asset, fine), plans)]
    actions = [_response(trace) for trace in traces]
    if not all(r["success"] for r in actions):
        raise RuntimeError(f"{shape_id}: the selected Gym regression failed {actions}")
    save_tool_rollout(traces[0], output / "action" / shape_id / "standard")
    save_tool_rollout(traces[1], output / "action" / shape_id / "fine")
    primitive = PrimitiveConfig()
    half_step = replace(primitive, dt=primitive.dt / 2, target_substeps=primitive.target_substeps * 2,
                        approach_max_substeps=primitive.approach_max_substeps * 2,
                        detach_substeps=primitive.detach_substeps * 2, hold_substeps=primitive.hold_substeps * 2)
    smaller_timestep = _response(rollout_tool_action(asset, candidate, object_pose=POSE, primitive=half_step))
    rotated = _response(rollout_tool_action(asset, candidate, object_pose=(256., 256., .41), plan=plans[0]))
    translation_sensitivity = float(np.linalg.norm(np.asarray(actions[0]["end_poses"][:2]) - actions[1]["end_poses"][:2]))
    if translation_sensitivity > .75 or not smaller_timestep["success"] or not rotated["success"]:
        raise RuntimeError(f"{shape_id}: unstable matching short push")
    holes = np.flatnonzero(asset.candidates.ring_id != 0)
    if len(holes) and (np.any(plans[0].action_mask[holes]) or np.any(plans[0].reasons[holes] != "enclosed_hole")):
        raise RuntimeError(f"{shape_id}: a closed hole was predicted externally reachable")

    sample = sorted(set([candidate, *np.linspace(0, asset.n_valid - 1, 7).astype(int),
                         *([int(holes[0])] if len(holes) else [])]))
    initial = (26., -32., .43)
    force = PointForceConfig(steps=24)
    banks = [collect_point_bank(a, force, initial_pose=initial, candidate_ids=sample) for a in (asset, fine)]
    half = collect_point_bank(asset, replace(force, dt=force.dt / 2, steps=force.steps * 2),
                              initial_pose=initial, candidate_ids=sample)
    queries = generate_queries(banks[0], 3, seed=19)
    score = score_point_bank(banks[0], queries)["max_coverage"][:, sample]
    comparison = score_point_bank(banks[0], queries, coverage_geometry="mesh")["max_coverage"][:, sample]
    half_score = score_point_bank(half, queries)["max_coverage"][:, sample]
    if not banks[0].label_mask[sample].all() or not np.array_equal(banks[0].poses, banks[1].poses, equal_nan=True):
        raise RuntimeError(f"{shape_id}: point-force rollouts changed with mesh or returned invalid samples")

    dataset = library / "validation-labels" / shape_id / "dataset.npz"
    if len(holes) and dataset.exists():
        with np.load(dataset, allow_pickle=False) as archive:
            if not archive["label_mask"][:, holes].all():
                raise RuntimeError(f"{shape_id}: some ideal point labels in a closed hole are missing")

    return dict(shape_id=shape_id, candidate_id=candidate, n_valid=asset.n_valid, corners=asset.report["corner_count"],
                holes=asset.report["hole_count"], action_reasons={str(k): int(v) for k, v in Counter(plans[0].reasons).items()},
                mesh_error=[asset.config.mesh_error, fine.config.mesh_error],
                mesh_hausdorff_error=[asset.report["boundary_hausdorff_error"], fine.report["boundary_hausdorff_error"]],
                mesh_ring_vertices=[list(map(len, a.rings)) for a in (asset, fine)], candidate_hash_equal=True,
                action_standard=actions[0], action_fine=actions[1],
                action_half_timestep=smaller_timestep, action_rotated=rotated,
                final_position_difference_px=translation_sensitivity,
                point_force_sample_count=len(sample), point_force_pose_equal_after_refinement=True,
                max_coverage_difference_mesh_to_reference=float(np.max(np.abs(score - comparison))),
                max_coverage_difference_half_point_timestep=float(np.max(np.abs(score - half_score))))


def _model_to_gym(library, checkpoint):
    import torch

    torch.set_num_threads(2)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = make_contact_model(state["hidden_width"])
    model.load_state_dict(state["model_state"])
    model.eval()
    tests = []
    for shape in ("upper-O", "upper-U"):
        asset = load_asset(library / "assets" / shape)
        dataset = library / "point-data" / shape / "dataset.npz"
        with np.load(dataset, allow_pickle=False) as arrays:
            motions = arrays["query_motion_local"][[0, -1]]
        env = gym.make("PushAnyAnalyticAction-v0", shape_asset=asset)
        try:
            for motion in motions:
                obs, info = env.reset(seed=0, options={"goal_pose": POSE + motion})
                tensors = {k: torch.from_numpy(v[None]) for k, v in obs.items()}
                mask = tensors["candidate_mask"].bool()
                with torch.inference_mode():
                    scores = model(tensors["points_local"], tensors["normals_local"], tensors["flow_ref"], mask)
                    choice = int(select_contact(scores, mask, tensors["action_mask"].bool()).item())
                if choice < 0 or not info["n_reachable"] or not obs["action_mask"][choice]:
                    raise RuntimeError("The trained model selected an unavailable physical action")
                _, reward, terminal, truncated, hit = env.step(choice)
                if not terminal or truncated:
                    raise RuntimeError("Unexpected selected-candidate Gym step result")
                tests.append(dict(shape_id=shape, goal_motion=motion.tolist(), candidate_id=choice,
                                  real_tool_status=hit["status"], actual_peak_coverage=reward,
                                  coverage_initial=hit.get("coverage_initial"), n_valid=info["n_valid"],
                                  n_reachable=info["n_reachable"]))
        finally:
            env.close()
    return tests


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("library", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--model", type=Path)
    options = p.parse_args(argv)
    options.output.mkdir(parents=True, exist_ok=False)
    checks = []
    for shape in PILOT_SHAPES:
        record = _evaluate_asset(options.library, options.output, shape)
        print(shape, record["candidate_id"], record["action_standard"]["status"],
              f'mesh final-position delta {record["final_position_difference_px"]:.4f} px', flush=True)
        checks.append(record)
    result = {"pilot_shapes": checks}
    if options.model:
        result["model_to_gym"] = _model_to_gym(options.library, options.model)
    path = options.output / "report.json"
    path.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf8")
    print(path)


if __name__ == "__main__":
    main()
