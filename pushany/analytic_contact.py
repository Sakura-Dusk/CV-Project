"""Tool-free point-force rollouts and variable-size Flow to Contact pilot data."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import tempfile

import numpy as np
import pymunk
import shapely
from shapely.errors import GEOSException


DATASET_VERSION = "analytic_contact_point_force_v1"
SIMULATION_VERSION = "pymunk_body_frame_force_v1"
SCORE_VERSION = "full_substep_peak_material_coverage_v1"


@dataclass(frozen=True)
class PointForceConfig:
    """Pilot defaults in local length units and seconds."""

    force: float = 80.0
    dt: float = 0.01
    steps: int = 50
    damping: float = 1.0

    def __post_init__(self):
        if any(isinstance(v, (bool, np.bool_)) or not np.isfinite(v)
               for v in (self.force, self.dt, self.damping)):
            raise ValueError("Force, dt and damping must be finite numbers")
        if self.force < 0 or self.dt <= 0 or not 0 <= self.damping <= 1:
            raise ValueError("Force must be nonnegative, dt positive and damping in [0, 1]")
        if isinstance(self.steps, (bool, np.bool_)) or not isinstance(self.steps, (int, np.integer)) or self.steps < 1:
            raise ValueError("steps must be a positive integer")


@dataclass
class PointBank:
    asset: object
    config: PointForceConfig
    initial_pose: np.ndarray
    time: np.ndarray
    poses: np.ndarray
    point_world: np.ndarray
    force_world: np.ndarray
    label_mask: np.ndarray
    status: np.ndarray
    hold_poses: np.ndarray

    @property
    def observed_mask(self):
        return (self.status != "unobserved") & (self.status != "padding")


def _new_body(asset, initial_pose, config):
    space = pymunk.Space()
    space.gravity = (0.0, 0.0)
    space.damping = float(config.damping)
    body = pymunk.Body(float(asset.mass), float(asset.moment))
    body.position = tuple(initial_pose[:2])
    body.angle = float(initial_pose[2])
    pieces = [pymunk.Poly(body, [tuple(v) for v in vertices]) for vertices in asset.convex_parts]
    space.add(body, *pieces)
    return space, body


def _run_point(asset, config, initial_pose, point, normal):
    steps = config.steps
    poses = np.full((steps + 1, 3), np.nan)
    positions = np.full((steps + 1, 2), np.nan)
    forces = np.full((steps, 2), np.nan)
    poses[0] = initial_pose
    space, body = _new_body(asset, initial_pose, config)
    positions[0] = body.local_to_world(tuple(point))
    for step in range(steps):
        current_point = body.local_to_world(tuple(point))
        cosine, sine = np.cos(body.angle), np.sin(body.angle)
        nx, ny = normal
        force_world = -config.force * np.array((cosine * nx - sine * ny, sine * nx + cosine * ny))
        if not np.isfinite((*current_point, *force_world)).all():
            return poses, positions, forces, False
        body.apply_force_at_world_point(tuple(force_world), current_point)
        space.step(config.dt)
        poses[step + 1] = (*body.position, body.angle)
        positions[step + 1] = body.local_to_world(tuple(point))
        forces[step] = force_world
        if not np.isfinite((*poses[step + 1], *positions[step + 1], *body.velocity, body.angular_velocity)).all():
            return poses, positions, forces, False
    valid = bool(np.isfinite(poses).all() and np.isfinite(positions).all() and np.isfinite(forces).all())
    return poses, positions, forces, valid


def _candidate_geometry(asset):
    points = np.asarray(asset.points_local, dtype=float)
    normals = np.asarray(asset.normals_local, dtype=float)
    mask = np.asarray(asset.candidate_mask)
    if (points.ndim != 2 or points.shape[1] != 2 or not len(points)
            or normals.shape != points.shape or mask.shape != (len(points),)
            or mask.dtype != np.bool_ or not np.any(mask)):
        raise ValueError("Invalid point-force candidate arrays")
    return points, normals, mask


def collect_point_bank(asset, config=None, *, initial_pose=(0.0, 0.0, 0.0), candidate_ids=None):
    """Rebuild one force-free Space per selected candidate, plus a fresh hold control."""
    config = PointForceConfig() if config is None else config
    initial_pose = np.asarray(initial_pose, dtype=float)
    if initial_pose.shape != (3,) or not np.isfinite(initial_pose).all():
        raise ValueError("initial_pose must be finite (x, y, angle_rad)")
    initial_pose = initial_pose.copy()
    points, normals, candidates = _candidate_geometry(asset)
    pose_count = config.steps + 1
    n = len(candidates)
    poses = np.full((n, pose_count, 3), np.nan)
    position = np.full((n, pose_count, 2), np.nan)
    force = np.full((n, config.steps, 2), np.nan)
    label_mask = np.zeros(n, dtype=bool)
    status = np.where(candidates, "unobserved", "padding").astype("<U20")
    ids = np.flatnonzero(candidates) if candidate_ids is None else list(candidate_ids)
    if (any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer))
            or i < 0 or i >= n or not candidates[i] for i in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("candidate_ids must be unique valid candidate indices")
    for i in ids:
        if (not np.isfinite(points[i]).all() or not np.isfinite(normals[i]).all()
                or not np.isclose(np.linalg.norm(normals[i]), 1.0, rtol=0, atol=1e-8)):
            status[i] = "invalid_geometry"
            continue
        try:
            poses[i], position[i], force[i], label_mask[i] = _run_point(
                asset, config, initial_pose, points[i], normals[i]
            )
        except (RuntimeError, ArithmeticError):
            status[i] = "simulation_failed"
            continue
        status[i] = "ok" if label_mask[i] else "nonfinite"
    hold_config = PointForceConfig(0.0, config.dt, config.steps, config.damping)
    hold, _, _, hold_ok = _run_point(asset, hold_config, initial_pose, np.zeros(2), np.array((1.0, 0.0)))
    if not hold_ok:
        raise RuntimeError("The force-free hold control failed")
    return PointBank(
        asset, config, initial_pose, np.arange(pose_count) * config.dt,
        poses, position, force, label_mask, status, hold
    )


def _relative_poses(poses, initial_pose):
    phi = initial_pose[2]
    cosine, sine = np.cos(phi), np.sin(phi)
    matrices = np.array([[cosine, -sine], [sine, cosine]])
    result = poses.copy()
    result[..., :2] = (result[..., :2] - initial_pose[:2]) @ matrices
    result[..., 2] -= initial_pose[2]
    return result


def generate_queries(bank, count=4, *, seed=0):
    """Mix reachable terminal poses with seeded rigid offsets, one motion per query."""
    if isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)) or count < 1:
        raise ValueError("Query count must be a positive integer")
    rng = np.random.default_rng(seed)
    available = np.flatnonzero(bank.label_mask)
    anchor_count = min((count + 1) // 2, len(available))
    choose = rng.choice(available, size=anchor_count, replace=False)
    from_rollout = _relative_poses(bank.poses[choose, -1], bank.initial_pose)
    angles = rng.uniform(-np.pi, np.pi, size=count - anchor_count)
    radius = rng.uniform(0.015, 0.065, size=len(angles)) * bank.asset.config.length_scale
    random_motions = np.column_stack(
        (np.cos(angles) * radius, np.sin(angles) * radius, rng.uniform(-0.12, 0.12, size=len(angles)))
    )
    return np.concatenate((from_rollout, random_motions))


def _rings_at(ring, motions):
    cos = np.cos(motions[:, 2, None])
    sin = np.sin(motions[:, 2, None])
    x = cos * ring[:, 0] - sin * ring[:, 1] + motions[:, 0, None]
    y = sin * ring[:, 0] + cos * ring[:, 1] + motions[:, 1, None]
    return shapely.linearrings(np.stack((x, y), axis=-1))


def _polygons_at(rings, motions):
    shell = _rings_at(rings[0], motions)
    if len(rings) == 1:
        return shapely.polygons(shell)
    holes = np.stack([_rings_at(ring, motions) for ring in rings[1:]], axis=1)
    return shapely.polygons(shell, holes=holes)


def rigid_flow(points, motions):
    """Return target minus source material point in the initial local frame."""
    points = np.asarray(points, dtype=float)
    motions = np.asarray(motions, dtype=float)
    cos, sin = np.cos(motions[:, 2, None]), np.sin(motions[:, 2, None])
    return np.stack((
        (cos - 1) * points[:, 0] - sin * points[:, 1] + motions[:, 0, None],
        sin * points[:, 0] + (cos - 1) * points[:, 1] + motions[:, 1, None],
    ), axis=-1)


def score_point_bank(bank, queries, *, coverage_geometry="reference", chunk_size=128):
    """Score peak target-area coverage at every pose including the initial pose."""
    queries = np.asarray(queries, dtype=float)
    if (queries.ndim != 2 or not len(queries) or queries.shape[1] != 3 or not np.isfinite(queries).all()
            or isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1):
        raise ValueError("Expected finite, nonempty [Q,3] queries and a positive chunk_size")
    if coverage_geometry not in ("reference", "mesh"):
        raise ValueError("coverage_geometry must be 'reference' or 'mesh'")
    polygon = bank.asset.reference_polygon if coverage_geometry == "reference" else bank.asset.polygon
    rings = [np.asarray(polygon.exterior.coords)]
    rings.extend(np.asarray(hole.coords) for hole in polygon.interiors)
    if not polygon.is_valid or not np.isfinite(polygon.area) or polygon.area <= 0:
        raise ValueError("Coverage requires a finite, valid material polygon")
    targets = _polygons_at(rings, queries)
    denom = shapely.area(targets)
    if not np.isfinite(denom).all() or np.any(denom <= 0):
        raise ValueError("Query motion generated nonfinite or collapsed coverage geometry")
    valid = np.flatnonzero(bank.label_mask)
    local = _relative_poses(bank.poses[valid], bank.initial_pose)
    q, n, ticks = len(queries), len(bank.label_mask), len(bank.time)
    coverage = np.full((q, n, ticks), np.nan)
    flat = local.reshape(-1, 3)
    # A transformed pose mesh is shared by all query targets.
    for begin in range(0, len(flat), chunk_size):
        end = min(begin + chunk_size, len(flat))
        shapes = _polygons_at(rings, flat[begin:end])
        rows, ticks_in_rows = np.divmod(np.arange(begin, end), ticks)
        try:
            area = shapely.area(shapely.intersection(targets[:, None], shapes[None, :]))
        except GEOSException:
            area = np.full((q, len(shapes)), np.nan)
            for target_idx, target in enumerate(targets):
                for pose_idx, shape in enumerate(shapes):
                    try:
                        area[target_idx, pose_idx] = shapely.area(shapely.intersection(target, shape))
                    except GEOSException:
                        continue
        fractions = area / denom[:, None]
        coverage[:, valid[rows], ticks_in_rows] = np.where(
            np.isfinite(fractions), np.clip(fractions, 0.0, 1.0), np.nan
        )
    label_mask = np.isfinite(coverage).all(axis=-1)
    peak_step = np.full((q, n), -1, dtype=np.int32)
    peak = np.full((q, n), np.nan)
    if label_mask.any():
        known_coverage = coverage[label_mask]
        peak_step[label_mask] = np.argmax(known_coverage, axis=-1)
        peak[label_mask] = np.max(known_coverage, axis=-1)
    hold_shapes = _polygons_at(rings, _relative_poses(bank.hold_poses, bank.initial_pose))
    hold_coverage = np.clip(
        shapely.area(shapely.intersection(targets[:, None], hold_shapes[None, :])) / denom[:, None], 0.0, 1.0
    )
    return {
        "contact_score": peak.copy(),
        "max_coverage": peak,
        "peak_step": peak_step,
        "coverage_per_step": coverage,
        "hold_coverage_per_step": hold_coverage,
        "label_mask": label_mask,
    }


def _sha(path):
    digest = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def simulation_contract(asset, config, coverage_geometry="reference"):
    """Record all physical inputs that can change a point-force response or label."""
    polygon = asset.reference_polygon if coverage_geometry == "reference" else asset.polygon
    return {
        "dataset_version": DATASET_VERSION,
        "simulation_version": SIMULATION_VERSION,
        "score_version": SCORE_VERSION,
        "score_transform": "identity",
        "coverage_geometry": coverage_geometry,
        "coverage_geometry_sha256": sha256(polygon.wkb).hexdigest(),
        "coverage_window": "initial_through_last_step_inclusive",
        "physics": {k: int(v) if k == "steps" else float(v) for k, v in asdict(config).items()},
        "body_mass": float(asset.mass),
        "body_moment": float(asset.moment),
        "dependencies": {
            "pymunk": pymunk.version, "chipmunk": pymunk.chipmunk_version,
            "shapely": shapely.__version__, "geos": shapely.geos_version_string,
            "numpy": np.__version__,
        },
        "geometry_hash": asset.geometry_hash,
        "mesh_hash": asset.mesh_hash,
        "sampling_hash": asset.sampling_hash,
        "generator_sha256": _sha(Path(__file__)),
    }


def build_pilot_dataset(asset, output, *, config=None, queries=None, query_count=4, seed=0,
                        candidate_ids=None, initial_pose=(0.0, 0.0, 0.0), coverage_geometry="reference"):
    """Save one self-contained unpadded shape dataset and its simulation diagnostics."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    bank = collect_point_bank(asset, config, initial_pose=initial_pose, candidate_ids=candidate_ids)
    query_source = "seeded_rollout_endpoints_and_rigid_offsets" if queries is None else "explicit"
    queries = generate_queries(bank, query_count, seed=seed) if queries is None else np.asarray(queries, dtype=float)
    scores = score_point_bank(bank, queries, coverage_geometry=coverage_geometry)
    points, normals, candidates = _candidate_geometry(asset)
    if not np.all(candidates) or not np.isfinite(points).all() or not np.isfinite(normals).all():
        raise ValueError("A pilot dataset requires unpadded finite geometry")
    length = float(asset.config.length_scale)
    if not np.isfinite(length) or length <= 0:
        raise ValueError("Asset length scale must be positive and finite")
    flow = rigid_flow(points, queries)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}.", dir=output.parent) as working:
        root = Path(working) / "dataset"
        root.mkdir()
        np.savez_compressed(
            root / "dataset.npz", points_local=(points / length).astype(np.float32),
            normals_local=normals.astype(np.float32), flow_ref=(flow / length).astype(np.float32),
            candidate_mask=candidates, candidate_id=np.arange(len(candidates), dtype=np.int32),
            query_motion_local=queries, contact_score=scores["contact_score"].astype(np.float32),
            max_coverage=scores["max_coverage"], peak_step=scores["peak_step"], label_mask=scores["label_mask"],
        )
        np.savez_compressed(
            root / "point_force_trace.npz", time=bank.time, initial_pose=bank.initial_pose,
            poses=bank.poses, point_world=bank.point_world, force_world=bank.force_world,
            observed_mask=bank.observed_mask, simulation_mask=bank.label_mask, status=bank.status,
            hold_poses=bank.hold_poses,
            coverage_per_step=scores["coverage_per_step"], hold_coverage_per_step=scores["hold_coverage_per_step"],
        )
        manifest = {
            **simulation_contract(asset, bank.config, coverage_geometry),
            "initial_pose": bank.initial_pose.tolist(),
            "force_duration": float(bank.time[-1]),
            "query_source": query_source,
            "query_count": len(queries),
            "seed": int(seed),
            "length_scale": length,
            "n_valid": int(candidates.sum()),
            "observed_count": int(bank.observed_mask.sum()),
            "simulation_count": int(bank.label_mask.sum()),
            "label_count": int(scores["label_mask"].sum()),
            "status_counts": {str(k): int(v) for k, v in zip(*np.unique(bank.status, return_counts=True))},
            "files_sha256": {name: _sha(root / name) for name in ("dataset.npz", "point_force_trace.npz")},
        }
        (root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
        root.rename(output)
    return manifest


class AnalyticContactDataset:
    """Read one or more per-shape pilot datasets as variable-length supervised samples."""

    def __init__(self, directories, *, verify=True):
        if isinstance(directories, (str, Path)):
            directories = (directories,)
        self.manifests = []
        self._chunks = []
        self._index = []
        for directory in map(Path, directories):
            manifest = json.loads((directory / "manifest.json").read_text())
            if manifest.get("dataset_version") != DATASET_VERSION:
                raise ValueError(f"Unrecognized analytic dataset version in {directory}")
            if verify:
                for name in ("dataset.npz", "point_force_trace.npz"):
                    if _sha(directory / name) != manifest["files_sha256"][name]:
                        raise ValueError(f"File integrity check failed for {directory / name}")
            with np.load(directory / "dataset.npz", allow_pickle=False) as archive:
                arrays = {key: archive[key] for key in archive.files}
            n, q = manifest["n_valid"], manifest["query_count"]
            if (arrays["points_local"].shape != (n, 2) or arrays["normals_local"].shape != (n, 2)
                    or arrays["flow_ref"].shape != (q, n, 2) or arrays["label_mask"].shape != (q, n)
                    or arrays["contact_score"].shape != (q, n) or arrays["candidate_mask"].shape != (n,)
                    or arrays["label_mask"].dtype != np.bool_ or arrays["candidate_mask"].dtype != np.bool_
                    or not arrays["candidate_mask"].all() or not np.array_equal(arrays["candidate_id"], np.arange(n))
                    or not np.array_equal(np.isfinite(arrays["contact_score"]), arrays["label_mask"])):
                raise ValueError(f"Invalid analytic dataset arrays in {directory}")
            self._index.extend((len(self._chunks), i) for i in range(q))
            self._chunks.append(arrays)
            self.manifests.append(manifest)

    def __len__(self):
        return len(self._index)

    def __getitem__(self, item):
        chunk, index = self._index[item]
        arrays = self._chunks[chunk]
        sample = {key: arrays[key].copy() for key in ("points_local", "normals_local", "candidate_mask", "candidate_id")}
        sample.update({key: arrays[key][index].copy() for key in
                       ("flow_ref", "label_mask", "contact_score", "max_coverage", "query_motion_local")})
        sample["geometry_hash"] = self.manifests[chunk]["geometry_hash"]
        return sample


def collate_contact_samples(samples, *, max_candidates=None):
    """Pad only at the batch boundary; preserve NaN and label_mask for unknown scores."""
    samples = list(samples)
    lengths = [len(s["candidate_mask"]) for s in samples]
    if not lengths or min(lengths) < 1:
        raise ValueError("At least one nonempty sample is required")
    size = max(lengths) if max_candidates is None else max_candidates
    if isinstance(size, bool) or not isinstance(size, int) or size < max(lengths):
        raise ValueError("max_candidates must accommodate every sample")
    b = len(samples)
    batch = {key: np.zeros((b, size, 2), dtype=np.float32) for key in ("points_local", "normals_local", "flow_ref")}
    batch.update(candidate_mask=np.zeros((b, size), dtype=bool), label_mask=np.zeros((b, size), dtype=bool),
                 contact_score=np.full((b, size), np.nan, dtype=np.float32),
                 candidate_id=np.full((b, size), -1, dtype=np.int32))
    for i, (sample, n) in enumerate(zip(samples, lengths)):
        for key in batch:
            batch[key][i, :n] = sample[key]
    for key in ("points_local", "normals_local", "flow_ref"):
        batch[key][~batch["candidate_mask"]] = 0
    batch["label_mask"] &= batch["candidate_mask"]
    batch["contact_score"][~batch["label_mask"]] = np.nan
    batch["candidate_id"][~batch["candidate_mask"]] = -1
    return batch


def make_contact_model(hidden_width=64):
    """Construct the optional PyTorch baseline with masked global max pooling."""
    import torch
    from torch import nn

    class MaskedContactNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.local = nn.Sequential(nn.Linear(6, hidden_width), nn.ReLU(), nn.Linear(hidden_width, hidden_width))
            self.head = nn.Sequential(nn.Linear(2 * hidden_width, hidden_width), nn.ReLU(), nn.Linear(hidden_width, 1))

        def forward(self, points_local, normals_local, flow_ref, candidate_mask):
            inp = torch.cat((points_local, normals_local, flow_ref), dim=-1)
            local = self.local(torch.where(candidate_mask[..., None], inp, 0.0))
            pooled = local.masked_fill(~candidate_mask[..., None], -torch.inf).amax(dim=1, keepdim=True)
            pooled = torch.where(candidate_mask.any(dim=1)[:, None, None], pooled, 0.0)
            logits = self.head(torch.cat((local, pooled.expand_as(local)), dim=-1)).squeeze(-1)
            return torch.where(candidate_mask, logits.sigmoid(), 0.0)

    return MaskedContactNet()


def masked_contact_loss(prediction, scores, candidate_mask, label_mask):
    """Return mean squared error on known real rows or None for an unsupervised batch."""
    known = candidate_mask & label_mask
    if not bool(known.any()):
        return None
    return (prediction[known] - scores[known]).square().mean()


def select_contact(prediction, candidate_mask, eligible_mask=None):
    """Return the highest scoring real row, optionally constrained by Action eligibility."""
    import torch

    valid = candidate_mask if eligible_mask is None else candidate_mask & eligible_mask
    valid = valid & torch.isfinite(prediction)
    selected = prediction.masked_fill(~valid, -torch.inf).argmax(dim=-1)
    return torch.where(valid.any(dim=-1), selected, -1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--force", type=float, default=PointForceConfig.force)
    parser.add_argument("--dt", type=float, default=PointForceConfig.dt)
    parser.add_argument("--steps", type=int, default=PointForceConfig.steps)
    parser.add_argument("--queries", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--coverage-geometry", choices=("reference", "mesh"), default="reference")
    args = parser.parse_args(argv)
    from .analytic_geometry import load_asset

    manifest = build_pilot_dataset(
        load_asset(args.asset), args.output, config=PointForceConfig(args.force, args.dt, args.steps),
        query_count=args.queries, seed=args.seed, coverage_geometry=args.coverage_geometry,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
