"""Import, verify, and build the analytic PushAny library beside the legacy data."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import tempfile

from .analytic_geometry import AnalyticConfig, build_asset, load_asset, save_asset
from .analytic_import import IMPORT_VERSION, import_source


def _write_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", dir=path.parent, delete=False) as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True)
        stream.write("\n")
        temporary = Path(stream.name)
    temporary.replace(path)


def _run_parallel(fn, jobs, workers):
    if not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    if workers == 1:
        yield from map(fn, jobs)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            yield from pool.map(fn, jobs)


def library_sources(repo):
    legacy = repo / "data/pushany/mixed-v1"
    release = json.loads((legacy / "release.json").read_text(encoding="utf8"))
    catalog = json.loads((legacy / "catalog.json").read_text(encoding="utf8"))
    groups = catalog["shapes"]
    font = legacy / catalog["font_file"]
    sources = []
    for item in release["shapes"]:
        sid = item["shape_id"]
        character = item.get("character")
        name = sid.removeprefix("geo-")
        path = font if character else repo / "examples/pushany_inputs" / (name + (".svg" if name == "ring" else ".json"))
        sources.append(dict(sid=sid, path=path, character=character, split=item["split"],
                            shape_group_id=item["shape_group_id"], scope="released"))
    for sid, item in groups.items():
        char = item["character"]
        if char.islower() and item["status"] == "ready":
            sources.append(dict(sid=sid, path=font, character=char, split="deferred",
                                shape_group_id=item.get("shape_group_id"), scope="geometry_only"))
    for name in ("analytic-circle", "analytic-circular-ring", "rectangle", "square-ring", "double-hole", "concave-l"):
        sources.append(dict(sid=name, path=repo / f"examples/pushany_shapes/{name}.json", character=None,
                            split="regression", shape_group_id=None, scope="regression"))
    excluded = [dict(shape_id=sid, reason=item["reason"]) for sid, item in sorted(groups.items())
                if item["status"] == "excluded_disconnected"]
    return sources, excluded


def _build_one(job):
    item, target, config, repo = job
    path, char, sid = item["path"], item["character"], item["sid"]
    if target.exists():
        asset = load_asset(target)
        current = json.loads((target / "asset.json").read_text(encoding="utf8"))
        source_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if (asset.config != config or current["source_metadata"].get("source_sha256") != source_sha
                or current["source_metadata"].get("importer_version") != IMPORT_VERSION
                or current["source_metadata"].get("character") != char):
            raise ValueError(f"{sid} exists with a different source or build configuration")
    else:
        region, meta = import_source(path, character=char)
        meta = dict(meta, repo_source=path.relative_to(repo).as_posix(), character=char)
        asset = build_asset(region, config)
        save_asset(asset, target, source_metadata=meta, source_path=None if char else path)
    return dict(shape_id=sid, asset=f"assets/{sid}", character=char, source=path.relative_to(repo).as_posix(),
                scope=item["scope"], split=item["split"], shape_group_id=item["shape_group_id"],
                geometry_hash=asset.geometry_hash, mesh_hash=asset.mesh_hash, sampling_hash=asset.sampling_hash,
                base=asset.report["base_count"], corners=asset.report["corner_count"], n_valid=asset.n_valid,
                holes=asset.report["hole_count"], mesh_vertices=asset.report["mesh_vertex_count"],
                mesh_hausdorff_error=asset.report["boundary_hausdorff_error"], quality_flags=asset.report["quality_flags"],
                primitive_kinds=sorted({p.kind for ring in asset.semantic.rings for p in ring}))


def build_library(repo, output, *, config=None, workers=1):
    repo, output = Path(repo).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    sources, excluded = library_sources(repo)
    config = config or AnalyticConfig()
    results = list(_run_parallel(_build_one,
                                 [(item, output / "assets" / item["sid"], config, repo) for item in sources],
                                 workers))
    source_digests = {path: hashlib.sha256((repo / path).read_bytes()).hexdigest()
                      for path in sorted({r["source"] for r in results})}
    report = dict(version="analytic_library_v1", config=asdict(config), shapes=results,
                  sources_sha256=source_digests, excluded=excluded)
    _write_json(output / "catalog.json", report)
    with (output / "geometry-qc.csv").open("w", encoding="utf8", newline="") as stream:
        cols = ("shape_id", "scope", "split", "base", "corners", "n_valid", "holes",
                "mesh_vertices", "mesh_hausdorff_error", "primitive_kinds", "quality_flags")
        writer = csv.DictWriter(stream, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    return report


def _collect_one(job):
    from .analytic_contact import build_pilot_dataset, simulation_contract

    library, item, output, config, queries, seed = job
    asset = load_asset(library / item["asset"])
    key = item["shape_id"]
    if any(item[field] != getattr(asset, field) for field in ("geometry_hash", "mesh_hash", "sampling_hash")):
        raise ValueError(f"{key} does not match the library catalog")
    directory = output / key
    if directory.exists():
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf8"))
        expected = dict(simulation_contract(asset, config), initial_pose=[0., 0., 0.],
                        query_source="seeded_rollout_endpoints_and_rigid_offsets", seed=seed, query_count=queries,
                        n_valid=asset.n_valid, observed_count=asset.n_valid)
        if (any(manifest.get(field) != value for field, value in expected.items())
                or set(manifest.get("files_sha256", {})) != {"dataset.npz", "point_force_trace.npz"}):
            raise ValueError(f"{key} exists with a different simulation or shape configuration")
        for name, digest in manifest["files_sha256"].items():
            if hashlib.sha256((directory / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"{key} contains a changed dataset file")
    else:
        manifest = build_pilot_dataset(asset, directory, config=config, query_count=queries, seed=seed)
    return dict(name=key, directory=key, split=item["split"], shape_group_id=item["shape_group_id"],
                n_valid=manifest["n_valid"], simulation_count=manifest["simulation_count"],
                query_count=manifest["query_count"], label_count=manifest["label_count"],
                quality_flags=item["quality_flags"])


def collect_library(library, output, *, shape_ids=None, config=None, queries=4, seed=0, workers=1):
    from .analytic_contact import PointForceConfig

    library, output = Path(library).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    catalog = json.loads((library / "catalog.json").read_text(encoding="utf8"))
    shapes = catalog["shapes"]
    by_id = {r["shape_id"]: r for r in shapes}
    if shape_ids is None:
        selected = [r for r in shapes if r["scope"] == "released"]
    else:
        selected = [by_id[s] for s in dict.fromkeys(shape_ids)]
    if not selected:
        raise ValueError("The collection selection is empty")
    config = config or PointForceConfig()
    results = []
    jobs = [(library, item, output, config, queries, seed + i) for i, item in enumerate(selected)]
    for record in _run_parallel(_collect_one, jobs, workers):
        results.append(record)
        print(f"{record['name']}  {record['simulation_count']}/{record['n_valid']} candidates  "
              f"{record['label_count']} labels", flush=True)
    report = dict(version="analytic_contact_library_pilot_v1", source_catalog="catalog.json",
                  source_catalog_sha256=hashlib.sha256((library / "catalog.json").read_bytes()).hexdigest(),
                  physics=asdict(config), shapes=results)
    _write_json(output / "catalog.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True, dest="command")
    one = sub.add_parser("import", help="build one v4 asset")
    one.add_argument("input", type=Path)
    one.add_argument("output", type=Path)
    one.add_argument("--character")
    one.add_argument("--component-index", type=int)
    library = sub.add_parser("library", help="rebuild the PushAny geometry catalog")
    library.add_argument("--repo", type=Path, default=Path.cwd())
    library.add_argument("output", type=Path)
    library.add_argument("--workers", type=int, default=1)
    for p in (one, library):
        p.add_argument("--mesh-error", type=float, default=AnalyticConfig.mesh_error)
        p.add_argument("--mesh-angle", type=float, default=AnalyticConfig.mesh_angle_degrees)
    verify = sub.add_parser("verify", help="rebuild and verify one saved asset")
    verify.add_argument("input", type=Path)
    labels = sub.add_parser("collect", help="generate point-force labels for the released set or named shapes")
    labels.add_argument("library", type=Path)
    labels.add_argument("output", type=Path)
    labels.add_argument("--shape", action="append", dest="shapes")
    labels.add_argument("--workers", type=int, default=1)
    labels.add_argument("--queries", type=int, default=4)
    labels.add_argument("--steps", type=int, default=50)
    labels.add_argument("--dt", type=float, default=.01)
    labels.add_argument("--force", type=float, default=80.)
    labels.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.command == "verify":
        asset = load_asset(args.input)
    elif args.command == "import":
        region, metadata = import_source(args.input, character=args.character, component_index=args.component_index)
        asset = build_asset(region, AnalyticConfig(mesh_error=args.mesh_error, mesh_angle_degrees=args.mesh_angle))
        save_asset(asset, args.output, source_metadata=metadata, source_path=args.input)
    elif args.command == "library":
        report = build_library(args.repo, args.output, workers=args.workers,
                               config=AnalyticConfig(mesh_error=args.mesh_error, mesh_angle_degrees=args.mesh_angle))
        print(f"{len(report['shapes'])} analytic assets in {args.output}")
        return
    else:
        from .analytic_contact import PointForceConfig

        report = collect_library(args.library, args.output, shape_ids=args.shapes, workers=args.workers,
                                 config=PointForceConfig(args.force, args.dt, args.steps),
                                 queries=args.queries, seed=args.seed)
        print(f"{len(report['shapes'])} point-force datasets in {args.output}")
        return
    print(json.dumps({"geometry_hash": asset.geometry_hash, "mesh_hash": asset.mesh_hash,
                      "sampling_hash": asset.sampling_hash, **asset.report}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
