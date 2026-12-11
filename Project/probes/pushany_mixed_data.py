"""Build the repository dataset: frozen alphabet splits plus geometric training shapes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from shapely.geometry import Polygon

from flow_contact_pushany_geometry import asset_from_vertex_json, save_shape_asset
from flow_contact_pushany_import import import_shape, save_imported_shape
from pushany_alphabet import geometry_similarity
from pushany.dataset import validate_release

NAMES = ("ring", "c-shape", "star", "arrow")


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def material(directory):
    with np.load(directory / "geometry.npz", allow_pickle=False) as arrays:
        vertices, offsets = arrays["ring_vertices"], arrays["ring_offsets"]
        rings = [vertices[a:b] for a, b in zip(offsets[:-1], offsets[1:])]
    return Polygon(rings[0], rings[1:])


def plan(alphabet, work):
    """Check all ready letter geometries before assigning supplemental shapes to train."""
    catalog = json.loads((alphabet / "catalog.json").read_text())
    known = [(key, record, material(alphabet / record["asset"]))
             for key, record in catalog["shapes"].items() if record["status"] == "ready"]
    records = []
    for name in NAMES:
        directory = work / "assets" / name
        if not directory.exists():
            source = ROOT / "examples" / "pushany_inputs" / (name + (".svg" if name == "ring" else ".json"))
            if name == "ring":
                save_imported_shape(import_shape(source), directory)
            else:
                save_shape_asset(asset_from_vertex_json(source), directory, source_file=source)
        metadata = json.loads((directory / "asset.json").read_text())
        polygon = material(directory)
        matches = []
        for key, record, other in known:
            similarity = geometry_similarity(polygon, other, metadata["config"]["length_scale"])
            if similarity is not None:
                matches.append(dict(shape_id=key, split=record["split"],
                                    shape_group_id=record["shape_group_id"], **similarity))
        if any(match["split"] != "train" for match in matches):
            raise ValueError(f"Supplemental training shape {name} matches a frozen validation/test group")
        groups = {match["shape_group_id"] for match in matches}
        if len(groups) > 1:
            raise ValueError(f"Supplemental shape {name} bridges existing geometry groups")
        group = next(iter(groups)) if groups else "geometric-" + metadata["geometry_hash"][:16]
        record = dict(name=name, shape_id="geo-" + name, family="geometric", split="train",
                      shape_group_id=group, geometry_hash=metadata["geometry_hash"],
                      sampling_hash=metadata["sampling_hash"], near_duplicate_matches=matches)
        records.append(record)
        known.append((record["shape_id"], record, polygon))
    write_json(work / "plan.json", dict(alphabet_version=catalog["version"], shapes=records,
                                        policy="Preserve all alphabet splits; supplemental geometries are train-only"))
    return records


def job(task):
    work, record, stage = task
    work = Path(work)
    name = record["name"]
    if stage == "collect":
        from pushany_bank import collect_bank
        result = collect_bank(work / "assets" / name, work / "banks" / name)
    else:
        from pushany_labels import build_dataset
        result = build_dataset(work / "banks" / name, work / "datasets" / name,
                               seed=0, split=record["split"], shape_group_id=record["shape_group_id"])
    print(f"{stage} {name}: complete", flush=True)
    return name, result


def publish(alphabet, work, output, records):
    original = validate_release(alphabet)
    output.mkdir(parents=True, exist_ok=True)

    def copy(source, relative):
        destination = output / relative
        if destination.exists() and destination.read_bytes() != source.read_bytes():
            raise ValueError(f"Existing output differs: {relative}; use a new dataset directory")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            shutil.copyfile(source, destination)

    for relative in original["files_sha256"]:
        copy(alphabet / relative, relative)
    shapes = [dict(shape, family="letter") for shape in original["shapes"]]
    for record in records:
        name, key = record["name"], record["shape_id"]
        for folder in ("assets", "datasets"):
            for source in (work / folder / name).rglob("*"):
                if source.is_file():
                    relative = Path(folder) / key / source.relative_to(work / folder / name)
                    copy(source, relative)
        manifest = json.loads((work / "datasets" / name / "manifest.json").read_text())
        summary = manifest["summary"]
        if (manifest["contract"]["split"] != record["split"]
                or manifest["contract"]["shape_group_id"] != record["shape_group_id"]):
            raise ValueError(f"Dataset split/group changed after planning: {name}")
        if summary["observed_candidates"] != 256 or summary["max_hold_coverage_error"] > 1e-6:
            raise ValueError(f"Incomplete collection or hold QC: {name}")
        qc_path = work / "banks" / name / "qc" / "summary.json"
        qc = json.loads(qc_path.read_text())
        copy(qc_path, Path("quality") / (key + ".json"))
        shapes.append(dict(shape_id=key, family="geometric", split=record["split"],
                           shape_group_id=record["shape_group_id"], geometry_hash=record["geometry_hash"],
                           sampling_hash=record["sampling_hash"], asset=f"assets/{key}", dataset=f"datasets/{key}",
                           query_count=summary["query_count"], labeled_candidates=summary["labeled_candidates"],
                           rollout_status_counts=qc["status_counts"],
                           strict_equivariance_passed=all(q["comparison"] is not None and q["comparison"]["passed"]
                                                        for q in qc["qc"])))
    copy(work / "plan.json", "geometric-plan.json")
    files = [path for folder in ("assets", "datasets", "fonts", "quality")
             for path in (output / folder).rglob("*") if path.is_file()]
    files += [output / "catalog.json", output / "geometric-plan.json"]
    release = dict(original, dataset_version="pushany_mixed_static_v1", shapes=shapes,
                   grouping=dict(original["grouping"], supplemental_geometries=records),
                   files_sha256={str(path.relative_to(output)): hashlib.sha256(path.read_bytes()).hexdigest()
                                 for path in files})
    write_json(output / "release.json", release)
    validate_release(output)
    print(f"Published {len(shapes)} fully collected shapes to {output}", flush=True)
    return release


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "collect", "labels", "publish", "all"))
    parser.add_argument("--alphabet", type=Path, default=ROOT / "runs/pushany-alphabet-v1")
    parser.add_argument("--work", type=Path, default=ROOT / "runs/pushany-geometric-v1")
    parser.add_argument("--output", type=Path, default=ROOT / "data/pushany/mixed-v1")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    records = plan(args.alphabet, args.work)
    for stage in ("collect", "labels"):
        if args.stage in (stage, "all"):
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                results = dict(pool.map(job, [(str(args.work), record, stage) for record in records]))
            write_json(args.work / ("report-" + stage + ".json"), results)
    if args.stage in ("publish", "all"):
        publish(args.alphabet, args.work, args.output, records)


if __name__ == "__main__":
    main()
