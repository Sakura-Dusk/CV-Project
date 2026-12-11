"""Independent sample checks for a received dataset, without running physics."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from shapely import affinity
from shapely.geometry import Polygon

from .dataset import _inside, _load, validate_release


def audit_release(root):
    root = Path(root)
    release = validate_release(root)
    checks, max_error, label_count = 0, 0., 0
    split_counts = Counter()
    relaxed = []
    for shape in release["shapes"]:
        directory = _inside(root, shape["dataset"])
        geometry = _load(directory / "geometry.npz")
        references = _load(directory / "references.npz")
        labels = _load(directory / "labels.npz")
        calibration = _load(directory / "calibration_references.npz")
        calibration_labels = _load(directory / "calibration_labels.npz")
        vertices, offsets = geometry["ring_vertices"], geometry["ring_offsets"]
        rings = [vertices[a:b] for a, b in zip(offsets[:-1], offsets[1:])]
        material = Polygon(rings[0], rings[1:])
        def at(pose):
            return affinity.translate(affinity.rotate(material, pose[2], origin=(0, 0), use_radians=True), *pose[:2])
        mask = labels["label_mask"]
        if not np.array_equal(labels["contact_score"], labels["coverage_max"], equal_nan=True):
            raise ValueError("contact_score differs from raw peak coverage")
        if np.any(~np.isfinite(labels["contact_score"][mask])) or not np.isnan(labels["contact_score"][~mask]).all():
            raise ValueError("Invalid label-mask semantics")
        initial = np.broadcast_to(labels["coverage_initial"][:, None], mask.shape)
        if (np.any(labels["coverage_max"][mask] < initial[mask] - 1e-10)
                or np.any(labels["coverage_max"][mask] < labels["coverage_end"][mask] - 1e-10)):
            raise ValueError("Peak coverage is below initial or end coverage")
        for q in np.unique(np.linspace(0, len(mask)-1, min(5, len(mask))).astype(int)):
            ids = np.flatnonzero(mask[q])
            for c in ids[np.unique(np.linspace(0, len(ids)-1, min(8, len(ids))).astype(int))] if len(ids) else []:
                target = at(references["target_pose_world"][q])
                actual = at(labels["peak_pose_world"][q, c])
                value = actual.intersection(target).area / target.area
                error = abs(value - labels["coverage_at_peak"][q, c])
                if error > 1e-8:
                    raise ValueError("Independent peak geometry check failed")
                max_error = max(max_error, error); checks += 1
        source_scores = calibration_labels["contact_score"][np.arange(len(calibration["source_candidate"])), calibration["source_candidate"]]
        if np.any(source_scores < 1 - 1e-6) or np.max(labels["hold_max_abs_error"], initial=0) > 1e-6:
            raise ValueError("Calibration or hold check failed")
        split_counts[shape["split"]] += 1
        label_count += int(mask.sum())
        if not shape.get("strict_equivariance_passed", True):
            relaxed.append(shape["shape_id"])
    return dict(dataset_version=release["dataset_version"], shape_count=len(release["shapes"]),
                split_shape_counts=dict(split_counts), ordinary_query_count=sum(s["query_count"] for s in release["shapes"]),
                valid_score_count=label_count, independent_peak_checks=checks,
                max_peak_area_error=float(max_error), strict_equivariance_failed_shapes=relaxed,
                label_consistency_checks_passed=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit_release(args.data)
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True); args.output.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
