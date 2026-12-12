"""Evaluate a score-producing policy; aggregate queries within shapes first."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .dataset import ContactDataset


def _aggregate(rows):
    keys = ("coverage_max", "coverage_end", "gain", "regret", "invalid_selection", "contact_failure")
    return {key: float(np.mean([row[key] for row in rows if row[key] is not None]))
            if any(row[key] is not None for row in rows) else None for key in keys}


def evaluate(dataset: ContactDataset, policy, *, mode="offline", limit=None, oracle=False):
    if mode not in ("offline", "physics") or (oracle and mode != "offline"):
        raise ValueError("oracle is an offline reference; mode must be offline or physics")
    indices = list(range(len(dataset)))
    if limit is not None:
        indices = indices[:limit]
    if not indices:
        raise ValueError("No queries to evaluate")
    env = None
    if mode == "physics":
        from .env import ContactTaskEnv
        env = ContactTaskEnv(dataset.root, "all", verify=False)
        global_indices = {(s["shape_id"], qi): i for i, (si, qi) in enumerate(env.dataset.indices)
                          for s in [env.dataset.shapes[si]]}
    rows = []
    try:
        for index in indices:
            shape, qi, arrays = dataset._item(index)
            labels = arrays["labels"]
            valid = labels["label_mask"][qi]
            teacher = labels["coverage_max"][qi]
            if oracle:
                action = int(np.argmax(np.where(valid, teacher, -np.inf)))
            else:
                values = np.asarray(policy(dataset.observation(index)))
                if values.shape != (256,) or not np.isfinite(values).all():
                    raise ValueError("Policy must return 256 finite scores")
                action = int(values.argmax())
            row = dict(shape_id=shape["shape_id"], query_id=str(arrays["refs"]["query_id"][qi]),
                       source=str(arrays["refs"]["source"][qi]), action=action,
                       invalid_selection=0.0, coverage_max=None, coverage_end=None, gain=None, regret=None,
                       contact_failure=None, status=str(labels["status"][action]))
            if mode == "offline":
                if valid[action]:
                    row.update(coverage_max=float(teacher[action]), coverage_end=float(labels["coverage_end"][qi, action]),
                               gain=float(labels["gain"][qi, action]),
                               contact_failure=float(not labels["contact_success_mask"][action]))
                else:
                    row["invalid_selection"] = 1.0
            else:
                env.reset(options={"query_index": global_indices[(shape["shape_id"], qi)]})
                _, _, _, _, info = env.step(action)
                row.update(coverage_max=info["coverage_max"], coverage_end=info["coverage_end"], gain=info["gain"],
                           invalid_selection=float(not info["numeric_valid"]), status=info["status"],
                           contact_failure=float(not info["contact_success"]))
            if row["coverage_max"] is not None and valid.any():
                row["regret"] = float(np.max(teacher[valid]) - row["coverage_max"])
            rows.append(row)
    finally:
        if env is not None:
            env.close()
    per_shape = {key: _aggregate([row for row in rows if row["shape_id"] == key])
                 for key in sorted(set(row["shape_id"] for row in rows))}
    macro = {key: float(np.mean([row[key] for row in per_shape.values() if row[key] is not None]))
             if any(row[key] is not None for row in per_shape.values()) else None for key in next(iter(per_shape.values()))}
    return dict(mode=mode, query_count=len(rows), shape_count=len(per_shape), shape_macro=macro,
                dataset_version=dataset.release["dataset_version"], per_shape=per_shape, rows=rows,
                note="Regret compares to finite labeled candidates; peak and full-push end are separate. Invalid selections counted explicitly.")


def baseline(name, seed=0):
    rng = np.random.default_rng(seed)
    if name == "random":
        return lambda obs: rng.random(256)
    if name == "geometry":
        return lambda obs: -(obs["flow_ref"] * obs["normals_local"]).sum(axis=1)
    raise ValueError(name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--split", default="test", choices=["train", "validation", "test"])
    parser.add_argument("--policy", choices=["random", "geometry", "oracle"], default="geometry")
    parser.add_argument("--mode", choices=["offline", "physics"], default="offline")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = ContactDataset(args.data, args.split)
    result = evaluate(data, None if args.policy == "oracle" else baseline(args.policy, args.seed),
                      mode=args.mode, limit=args.limit, oracle=args.policy == "oracle")
    result.update(policy=args.policy, seed=args.seed, split=args.split)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("rows", "per_shape")}, indent=2))


if __name__ == "__main__":
    main()
