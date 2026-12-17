"""Small paired sensitivity check for the pilot's fixed endpoint command."""
import argparse
from contextlib import closing
import json
from pathlib import Path

import numpy as np
from collect import GAP, N, RADIUS, STROKE, PushTEnv, measure_point, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.data / "manifest.json").read_text())
    results = []
    with closing(PushTEnv(obs_type="state")) as env:
        for case in manifest["samples"]:
            with np.load(args.data / case["id"] / "physics.npz") as t:
                travel = np.linalg.norm(t["tip_xy"] - t["tip_xy"][:, :1], axis=2)
                q48 = np.where(travel <= 48 + GAP, t["coverage"], 0.).max(axis=1)
                ids = np.unique(np.r_[np.arange(0, N, 16), t["raw_q"].argmax(), (t["raw_q"] - q48).argmax()])
                for i in ids:
                    begin = t["tip_xy"][i, 0]
                    direction = (t["target_tip"][i] - begin) / (STROKE + GAP)
                    qs = {str(int(STROKE)): float(t["raw_q"][i])}
                    for stroke in (80, 104):
                        end = begin + direction * (stroke + GAP)
                        if np.any(end <= 7 + RADIUS) or np.any(end >= 504 - RADIUS):
                            continue
                        trace = measure_point(env, t["start"], t["short_goal"], begin, end, t["aim_xy"][i], case["seed"])
                        qs[str(stroke)] = float(max(trace["coverage"]))
                    results.append(dict(sample=case["id"], point=int(i), q=qs))
    write_json(args.data / "stroke_check.json", dict(
        selection="every 16th material ID, best q, and largest gain past 48 units in each scene",
        protocol="same initial states, rays, constant PD endpoint and duration; larger targets also change the speed profile",
        results=results))
    print(f"Compared {len(results)} point/scene pairs", flush=True)


if __name__ == "__main__":
    main()
