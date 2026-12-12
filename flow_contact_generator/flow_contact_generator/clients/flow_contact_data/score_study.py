"""Compare and optionally export fixed score transforms using existing physical traces."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scores import SCORE_CONFIGS, score_transform, uniformity


def evaluate(raw, cfg):
    y = np.sort(score_transform(raw, cfg).astype("f4"))
    return dict(config=cfg, **uniformity(y), minimum=float(y[0]), maximum=float(y[-1]),
                fraction_ge_099=float((y >= .99).mean()))


def export(data, manifest, scenes):
    # Existing files must agree. Publish the updated manifest after all new
    # variants are in place so interruptions never advertise missing samples.
    for case, q in zip(manifest["samples"], scenes):
        folder = data / case["id"]
        with np.load(folder / "identity.npz") as base:
            inputs = {k: base[k] for k in ("points_local", "normals_local", "flow_ref")}
        for name, cfg in SCORE_CONFIGS.items():
            fields = dict(**inputs, contact_score=score_transform(q, cfg).astype("f4"))
            path = folder / f"{name}.npz"
            if path.exists():
                with np.load(path) as existing:
                    for k, v in fields.items():
                        np.testing.assert_array_equal(existing[k], v)
                continue
            with NamedTemporaryFile(dir=folder, delete=False) as tmp:
                np.savez_compressed(tmp, **fields)
            Path(tmp.name).chmod(0o644)
            Path(tmp.name).replace(path)
    manifest["score_configs"].update(SCORE_CONFIGS)
    with NamedTemporaryFile("w", dir=data, delete=False) as tmp:
        json.dump(manifest, tmp, ensure_ascii=False, indent=2, allow_nan=False)
        tmp.write("\n")
    Path(tmp.name).chmod(0o644)
    Path(tmp.name).replace(data / "manifest.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--export", action="store_true", help="Add the fixed demo shortlist to the dataset")
    args = parser.parse_args()
    manifest = json.loads((args.data / "manifest.json").read_text())
    scenes = []
    for row in manifest["samples"]:
        with np.load(args.data / row["id"] / "physics.npz") as trace:
            raw = trace["raw_q"]
            np.testing.assert_allclose(raw, np.clip(trace["coverage"].max(axis=1), 0, 1), rtol=0, atol=1e-12)
            scenes.append(raw)
    pooled = np.concatenate(scenes)
    results = {name: evaluate(pooled, cfg) for name, cfg in SCORE_CONFIGS.items()}
    by_scene = {row["id"]: {name: evaluate(q, cfg) for name, cfg in SCORE_CONFIGS.items()}
                for row, q in zip(manifest["samples"], scenes)}
    # Apply the same fixed transform to every subset. These are sensitivity
    # checks on the mix of scenes, with no per-scene parameter fitting.
    leave_one_out = {}
    if len(scenes) > 1:
        for i, row in enumerate(manifest["samples"]):
            subset = np.concatenate(scenes[:i] + scenes[i+1:])
            leave_one_out[row["id"]] = {name: evaluate(subset, cfg) for name, cfg in SCORE_CONFIGS.items()}
    with (args.data / "score_grid.csv").open("w", newline="") as f:
        fields = ["name", "kind", "gamma", "T", "c", "w2", "tv10", "occupied", "minimum", "maximum"]
        fields += [f"bin_{i}" for i in range(10)]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for name, stats in sorted(results.items(), key=lambda kv: (kv[1]["tv10"], kv[1]["w2"])):
            metrics = {k: stats[k] for k in ("w2", "tv10", "occupied", "minimum", "maximum")}
            bins = {f"bin_{i}": count for i, count in enumerate(stats["bins"])}
            writer.writerow(dict(name=name, **stats["config"], **metrics, **bins))
    summary = dict(design="fixed parameter table", candidate_count=len(results), scene_count=len(scenes),
                   point_count=len(pooled), results=results, by_scene=by_scene, leave_one_scene_out=leave_one_out)
    (args.data / "score_study.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    if args.export:
        export(args.data, manifest, scenes)
    print(f"Evaluated {len(results)} fixed transforms across {len(scenes)} scenes and {len(pooled)} points.")


if __name__ == "__main__":
    main()
