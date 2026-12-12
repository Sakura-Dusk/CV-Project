"""Check a received release and compare real Gym rewards with stored labels."""
import argparse
import json
from pathlib import Path

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np

import pushany
from pushany import ContactDataset
from pushany.verify import audit_release


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = audit_release(args.data)
    data = ContactDataset(args.data, "all", verify=False)
    env = gym.make("PushAnyContact-v0", data_root=args.data, split="all",
                   render_mode="rgb_array", verify=False)
    rows = []
    try:
        check_env(env.unwrapped, skip_render_check=True)
        offset = 0
        for shape in data.shapes:
            for index, action in ((offset, 0), (offset + shape["query_count"] - 1, 128)):
                sample = data[index]
                obs, _ = env.reset(seed=0, options={"query_index": index})
                for key in ("points_local", "normals_local", "flow_ref"):
                    np.testing.assert_array_equal(obs[key], sample[key])
                _, reward, terminated, truncated, info = env.step(action)
                if not terminated or truncated or not sample["label_mask"][action]:
                    raise AssertionError("Expected a complete, numerically valid one-step task")
                error = abs(reward - float(sample["contact_score"][action]))
                # Training targets use float32; simulation coverage uses float64.
                if error > 2e-7:
                    raise AssertionError(f"Reward differs from stored score: {shape['shape_id']}, {error}")
                frame = env.render()
                if frame.dtype != np.uint8 or frame.shape != (680, 680, 3):
                    raise AssertionError("Unexpected rgb_array frame")
                rows.append(dict(shape_id=shape["shape_id"], query_index=index, action=action,
                                 status=info["status"], reward=reward, score_error=error))
            offset += shape["query_count"]
    finally:
        env.close()
    report.update(gym_checker_passed=True, physical_executions=len(rows),
                  max_reward_score_error=max(row["score_error"] for row in rows),
                  render_passed=True, rows=rows)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
