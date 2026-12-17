"""Offline ablation for weighted selection over single-step Flow queries.

This file evaluates the Adaptive Flow selector. It does not generate geometry,
simulate Action, or train a multi-step model. The current implementation is a
legacy T-shape experiment. It loads one training NPZ through
``load_geometry_template`` and describes one model query with

```text
points_local   [256, 2]
normals_local  [256, 2]
flow_ref       [256, 2]
contact_score  [256]
```

These are the semantic shapes for one sample. ``flow_ref`` is one incremental
point-wise Flow from a source pose to the next desired waypoint. The source
pose is used upstream to express that displacement in the source body frame.
The absolute source and target poses are not passed to the single-step model.

The geometry protocol in ``2d-geometry-generation.md`` uses an analytic
boundary, a physics mesh, 256 base arc-length candidates, optional corner
direction candidates, and ``candidate_mask`` after padding to ``N_max``. This
script does not yet load those assets. Its current results therefore describe
the weighted selection rule on the legacy fixed-candidate model.

For the protocol-compliant version, one model query should use

```text
points_local    [N_max, 2]
normals_local   [N_max, 2]
flow_ref        [N_max, 2]
candidate_mask  [N_max]
contact_score   [N_max]
```

The evaluator may stack independent queries internally. Its stored score array
then has shape ``[sequence_count, horizon, N_max]`` and a corresponding mask
can have shape ``[sequence_count, N_max]``. These leading dimensions are
implementation-level organization, not additional model inputs. Invalid rows
must be removed before both the instantaneous argmax and the weighted argmax.
``parent_index``, ``corner_id`` and ``direction_id`` are retained for
visualization and result interpretation.

The experiment synthesizes short SE(2) waypoint trajectories in the
object-local frame. For waypoints ``q0, q1, ..., qH``, where ``q0`` is the
current pose, query ``r`` represents the single segment ``q[r] -> q[r+1]``.
The model is called independently for every segment, and the evaluator compares
instantaneous selection with an exponentially weighted score over at most four
future segments. Only the first segment is conceptually executed by the
Adaptive Flow controller. After execution, the real pose would be used to
recompute the next segment. This script does not execute that Action or verify
physical tracking.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from pusht_flow_contact_viz import load_geometry_template, load_model, choose_device


def rotation(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]], dtype=np.float32)


def make_sequences(
    points: np.ndarray,
    count: int,
    horizon: int,
    seed: int,
) -> tuple[np.ndarray, list[str]]:
    """Generate incremental local Flow fields for synthetic waypoints.

    ``flows[n, step]`` represents the segment from the previous waypoint
    ``q_step`` to the next waypoint ``q_{step+1}``. The returned array stores
    several independent single-step queries for later batched inference.
    """
    rng = np.random.default_rng(seed)
    flows = np.zeros((count, horizon, len(points), 2), dtype=np.float32)
    kinds: list[str] = []
    for n in range(count):
        kind = ("translation", "rotation", "coupled")[n % 3]
        kinds.append(kind)
        translation = np.zeros(2, dtype=np.float32)
        angle = 0.0
        for step in range(horizon):
            previous_translation = translation.copy()
            previous_angle = angle
            direction = rng.uniform(-np.pi, np.pi)
            distance = rng.uniform(10.0, 17.0)
            delta_translation = np.array(
                [distance * np.cos(direction), distance * np.sin(direction)],
                dtype=np.float32,
            )
            delta_angle = float(rng.uniform(-0.21, 0.21))
            if kind == "translation":
                delta_angle = 0.0
            elif kind == "rotation":
                delta_translation[:] = 0.0
            translation = previous_translation + rotation(previous_angle) @ delta_translation
            angle = previous_angle + delta_angle
            previous_world = points @ rotation(previous_angle).T + previous_translation
            current_world = points @ rotation(angle).T + translation
            # Row-vector equivalent of R(previous)^T * displacement.
            flows[n, step] = (current_world - previous_world) @ rotation(previous_angle)
    return flows, kinds


def batched_scores(model, points, normals, flows, device, batch_size=64):
    """Run independent single-step queries in implementation batches.

    The model receives one ``points_local``, ``normals_local`` and
    ``flow_ref`` triplet per query. The leading dimension created here only
    improves throughput and does not turn the model into a multi-step model.
    """
    scores = []
    point_batch = torch.from_numpy(points[None]).float()
    normal_batch = torch.from_numpy(normals[None]).float()
    with torch.no_grad():
        for start in range(0, len(flows), batch_size):
            end = min(len(flows), start + batch_size)
            flat_flows = flows[start:end].reshape(-1, flows.shape[2], 2)
            repeated_points = point_batch.expand(len(flat_flows), -1, -1).to(device)
            repeated_normals = normal_batch.expand(len(flat_flows), -1, -1).to(device)
            output = model(
                repeated_points,
                repeated_normals,
                torch.from_numpy(flat_flows).float().to(device),
            )
            scores.append(output["contact_score"].cpu().numpy())
    return np.concatenate(scores, axis=0).reshape(len(flows), flows.shape[1], flows.shape[2])


def evaluate(scores: np.ndarray, gamma: float, current_top_fraction: float | None = None) -> dict[str, float]:
    """Compare immediate and weighted choices from stored single-step scores.

    ``scores`` has evaluator shape ``[sequence_count, horizon, point_count]``.
    Each horizon entry came from an independent model call for one consecutive
    waypoint segment.
    """
    window = min(4, scores.shape[1])
    weights = gamma ** np.arange(window, dtype=np.float32)
    weighted = (scores[:, :window] * weights[None, :, None]).sum(axis=1) / weights.sum()
    first_choice = scores[:, 0].argmax(axis=1)
    if current_top_fraction is None:
        weighted_choice = weighted.argmax(axis=1)
    else:
        keep = max(1, int(round(scores.shape[2] * current_top_fraction)))
        current_order = np.argsort(-scores[:, 0], axis=1)
        allowed = np.zeros_like(scores[:, 0], dtype=bool)
        rows = np.arange(len(scores))[:, None]
        allowed[rows, current_order[:, :keep]] = True
        weighted_choice = np.where(allowed, weighted, -np.inf).argmax(axis=1)
    future = scores[:, 1:window].mean(axis=1)
    if future.shape[1] == 0:
        future = scores[:, :1]
    future_best = future.max(axis=1)
    first_future = future[np.arange(len(scores)), first_choice]
    weighted_future = future[np.arange(len(scores)), weighted_choice]
    row_ids = np.arange(len(scores))
    first_current = scores[row_ids, 0, first_choice]
    weighted_current = scores[row_ids, 0, weighted_choice]
    future_rank = np.argsort(np.argsort(-future, axis=1), axis=1)
    # Rolling decisions show whether a four-step window produces a more
    # persistent contact index than selecting the instantaneous maximum.
    rolling_count = scores.shape[1] - window + 1
    rolling_weights = weights[None, :, None]
    rolling_scores = np.stack(
        [
            (scores[:, start : start + window] * rolling_weights).sum(axis=1)
            / weights.sum()
            for start in range(rolling_count)
        ],
        axis=1,
    )
    rolling_weighted_choices = rolling_scores.argmax(axis=2)
    rolling_first_choices = scores[:, :rolling_count].argmax(axis=2)
    weighted_switches = np.sum(rolling_weighted_choices[:, 1:] != rolling_weighted_choices[:, :-1], axis=1)
    first_switches = np.sum(rolling_first_choices[:, 1:] != rolling_first_choices[:, :-1], axis=1)
    return {
        "gamma": float(gamma),
        "current_top_fraction": current_top_fraction,
        "selection_changed_rate": float(np.mean(first_choice != weighted_choice)),
        "mean_future_score_first": float(first_future.mean()),
        "mean_future_score_weighted": float(weighted_future.mean()),
        "mean_future_score_gain": float((weighted_future - first_future).mean()),
        "weighted_better_future_rate": float(np.mean(weighted_future > first_future + 1e-6)),
        "mean_future_regret_first": float((future_best - first_future).mean()),
        "mean_future_regret_weighted": float((future_best - weighted_future).mean()),
        "mean_future_rank_first": float(future_rank[np.arange(len(scores)), first_choice].mean()),
        "mean_future_rank_weighted": float(future_rank[np.arange(len(scores)), weighted_choice].mean()),
        "mean_current_score_change": float((weighted_current - first_current).mean()),
        "mean_rolling_switches_first": float(first_switches.mean()),
        "mean_rolling_switches_weighted": float(weighted_switches.mean()),
        "rolling_switch_reduction": float((first_switches - weighted_switches).mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/flow_contact/best.pt"))
    parser.add_argument(
        "--geometry-template",
        type=Path,
        default=Path("train/sample_000.npz"),
        help=(
            "legacy fixed-256 training NPZ. This ablation does not yet read "
            "the analytic geometry and candidate_mask protocol."
        ),
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--sequences", type=int, default=512)
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output", type=Path, default=Path("runs/adaptive-flow-weighted/eval.json"))
    args = parser.parse_args()
    device = choose_device(args.device)
    model, _, epoch = load_model(args.checkpoint, device)
    points, normals, _ = load_geometry_template(args.geometry_template, model.config.point_count)
    flows, kinds = make_sequences(points, args.sequences, args.horizon, args.seed)
    scores = batched_scores(model, points, normals, flows, device, batch_size=args.batch_size)
    results = [evaluate(scores, gamma) for gamma in (0.5, 0.7, 0.9)]
    gated_results = [evaluate(scores, 0.7, fraction) for fraction in (0.1, 0.25, 0.5)]
    output = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": int(epoch),
        "sequences": int(args.sequences),
        "horizon": int(args.horizon),
        "flow_step_range_px": [10.0, 17.0],
        "flow_rotation_range_rad": [-0.21, 0.21],
        "trajectory_types": {kind: kinds.count(kind) for kind in sorted(set(kinds))},
        "results": results,
        "gated_results_gamma_0.7": gated_results,
        "geometry_protocol": {
            "document": "2d-geometry-generation.md",
            "implementation": "legacy_fixed_256_template",
            "candidate_mask_used": False,
            "corner_direction_candidates_used": False,
            "analytic_boundary_used": False,
            "physics_action_simulated": False,
        },
        "caveat": (
            "Future suitability is measured by the same single-step model on "
            "later synthetic incremental Flow segments. The model is called "
            "independently for each consecutive waypoint segment, while the "
            "leading dimensions used by this evaluator only batch those calls. "
            "No new multi-step physical labels or Action simulation are used. "
            "The current experiment does not evaluate variable candidate counts "
            "or corner direction candidates."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
