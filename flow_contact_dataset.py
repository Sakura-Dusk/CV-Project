"""Dataset and batching utilities for the seven-field Flow -> Contact data.

The release under ``training/`` stores query-dependent candidate arrays in
``samples/<asset_id>`` and geometry-dependent arrays in ``assets``.  This
module joins those two records without copying the static geometry into every
sample.  It intentionally has no model or training-loop dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


N_CANDIDATES = 400
N_GEOMETRY = 400
REQUIRED_SAMPLE_FIELDS = (
    "points_local",
    "normals_local",
    "flow_ref",
    "candidate_mask",
    "contact_score",
)
REQUIRED_ASSET_FIELDS = (
    "geometry_points",
    "ring_offset",
    "moment_per_mass",
)


DEFAULT_GEOMETRY_SPLIT: dict[str, tuple[str, ...]] = {
    "train": (
        "pusht",
        "geo-star",
        "lower-a",
        "lower-s",
        "upper-F",
        "upper-G",
        "upper-O",
        "upper-U",
        "upper-W",
    ),
    "validation": ("lower-r", "upper-Q"),
    "test": ("square-ring", "upper-X"),
}


def _inside(root: Path, relative: str | Path) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes the dataset root: {relative}")
    return path


def _read_npz(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as archive:
        return {key: np.asarray(archive[key]) for key in archive.files}


def _require_fields(
    arrays: Mapping[str, np.ndarray], fields: Sequence[str], path: Path
) -> None:
    missing = [field for field in fields if field not in arrays]
    if missing:
        raise ValueError(f"{path} is missing fields {missing}")


def _validate_sample(arrays: Mapping[str, np.ndarray], path: Path) -> None:
    _require_fields(arrays, REQUIRED_SAMPLE_FIELDS, path)
    if arrays["points_local"].shape != (N_CANDIDATES, 2):
        raise ValueError(f"{path}: points_local must have shape [400, 2]")
    for field in ("normals_local", "flow_ref"):
        if arrays[field].shape != (N_CANDIDATES, 2):
            raise ValueError(f"{path}: {field} must have shape [400, 2]")
    for field in ("candidate_mask", "contact_score"):
        if arrays[field].shape != (N_CANDIDATES,):
            raise ValueError(f"{path}: {field} must have shape [400]")
    raw_mask = arrays["candidate_mask"]
    if raw_mask.dtype != np.bool_ and (
        not np.issubdtype(raw_mask.dtype, np.number)
        or not np.all(np.isin(raw_mask, [0, 1]))
    ):
        raise ValueError(f"{path}: candidate_mask must contain only boolean or 0/1 values")
    mask = raw_mask.astype(bool, copy=False)
    for field in ("points_local", "normals_local", "flow_ref", "contact_score"):
        if not np.issubdtype(arrays[field].dtype, np.number):
            raise TypeError(f"{path}: {field} must be numeric")
        if not np.isfinite(arrays[field]).all():
            raise ValueError(f"{path}: {field} contains NaN or infinity")
    normal_lengths = np.linalg.norm(arrays["normals_local"].astype(np.float64), axis=1)
    if mask.any() and not np.allclose(normal_lengths[mask], 1.0, atol=2e-3, rtol=2e-3):
        raise ValueError(f"{path}: valid normals must be unit vectors")
    scores = arrays["contact_score"].astype(np.float64, copy=False)
    if np.any(scores[mask] < -1e-6) or np.any(scores[mask] > 1.0 + 1e-6):
        raise ValueError(f"{path}: contact_score must lie in [0, 1]")
    if np.any(~mask[:-1] & mask[1:]):
        raise ValueError(f"{path}: candidate_mask must be an effective prefix")
    if np.any(np.abs(arrays["flow_ref"][~mask]) > 1e-5):
        raise ValueError(f"{path}: padded flow_ref rows must be zero")
    if np.any(np.abs(scores[~mask]) > 1e-5):
        raise ValueError(f"{path}: padded contact_score rows must be zero")


def _validate_asset(arrays: Mapping[str, np.ndarray], path: Path) -> None:
    _require_fields(arrays, REQUIRED_ASSET_FIELDS, path)
    geometry = arrays["geometry_points"]
    offsets = arrays["ring_offset"]
    moment = arrays["moment_per_mass"]
    if geometry.shape != (N_GEOMETRY, 2):
        raise ValueError(f"{path}: geometry_points must have shape [400, 2]")
    if offsets.ndim != 1 or offsets.size < 2:
        raise ValueError(f"{path}: ring_offset must be one-dimensional with two values")
    if offsets.dtype.kind not in "iu":
        raise TypeError(f"{path}: ring_offset must be integral")
    offsets = offsets.astype(np.int64, copy=False)
    if offsets[0] != 0 or offsets[-1] != N_GEOMETRY:
        raise ValueError(f"{path}: ring_offset must start at 0 and end at 400")
    if np.any(np.diff(offsets) <= 0):
        raise ValueError(f"{path}: disk ring_offset must be strictly increasing")
    if moment.shape != (1,) or float(moment[0]) <= 0:
        raise ValueError(f"{path}: moment_per_mass must be one positive value")
    for field in ("geometry_points", "moment_per_mass"):
        if not np.isfinite(arrays[field]).all():
            raise ValueError(f"{path}: {field} contains NaN or infinity")


@dataclass(frozen=True)
class QueryRecord:
    sample_id: str
    asset_id: str
    sample_path: str
    source: str
    strategy: str | None
    task_id: str | None
    raw: dict[str, Any]


def load_geometry_splits(path: str | Path | None) -> dict[str, tuple[str, ...]]:
    """Load a split file or return the reproducible cross-geometry default.

    The optional JSON file accepts either ``{"train": [...], ...}`` or
    ``{"geometry_splits": {"train": [...], ...}}``.  ``test`` may be
    omitted when final evaluation is performed by a complete pushing task.
    Any provided split names remain geometry-disjoint.
    """

    if path is None:
        return dict(DEFAULT_GEOMETRY_SPLIT)
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if "geometry_splits" in payload:
        payload = payload["geometry_splits"]
    result = {
        name: tuple(str(value) for value in payload.get(name, []))
        for name in ("train", "validation", "test")
    }
    if not result["train"] or not result["validation"]:
        raise ValueError("A geometry split file must define non-empty train and validation lists")
    return result


class FlowContactDataset:
    """Seven-field dataset joined from query samples and static geometry assets."""

    def __init__(
        self,
        root: str | Path,
        split: str,
        *,
        split_file: str | Path | None = None,
        geometry_splits: Mapping[str, Sequence[str]] | None = None,
        exclude_near_wall: bool = False,
        verify_manifest: bool = True,
        cache_samples: bool = True,
    ) -> None:
        if split not in ("train", "validation", "test"):
            raise ValueError("split must be train, validation, or test")
        self.root = Path(root).expanduser().resolve()
        manifest_path = self.root / "manifest.json"
        queries_path = self.root / "queries.jsonl"
        if not manifest_path.is_file() or not queries_path.is_file():
            raise FileNotFoundError("The data root must contain manifest.json and queries.jsonl")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if verify_manifest and int(self.manifest.get("schema_version", -1)) != 2:
            raise ValueError(f"Unsupported training manifest schema: {self.manifest.get('schema_version')}")
        self.assets = self.manifest.get("assets", {})
        if not self.assets:
            raise ValueError("manifest.json contains no assets")
        self.geometry_splits = {
            name: tuple(values)
            for name, values in (geometry_splits or load_geometry_splits(split_file)).items()
        }
        self._validate_splits()
        self.records: list[QueryRecord] = []
        for line_number, line in enumerate(queries_path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            record = json.loads(line)
            asset_id = str(record["asset_id"])
            if asset_id not in self.assets:
                raise ValueError(f"queries.jsonl line {line_number} references unknown asset {asset_id}")
            if asset_id not in self.geometry_splits[split]:
                continue
            if exclude_near_wall and record.get("strategy") == "near_wall":
                continue
            sample_path = str(record["sample"])
            _inside(self.root, sample_path)
            self.records.append(
                QueryRecord(
                    sample_id=str(record["sample_id"]),
                    asset_id=asset_id,
                    sample_path=sample_path,
                    source=str(record.get("source", "unknown")),
                    strategy=record.get("strategy"),
                    task_id=record.get("task_id"),
                    raw=record,
                )
            )
        if not self.records:
            raise ValueError(f"No records remain for split {split}")
        self.split = split
        self.exclude_near_wall = bool(exclude_near_wall)
        self.cache_samples = bool(cache_samples)
        self._asset_cache: dict[str, dict[str, np.ndarray]] = {}
        self._sample_cache: dict[int, dict[str, np.ndarray]] = {}

    def _validate_splits(self) -> None:
        names = ("train", "validation", "test")
        all_assets = set(self.assets)
        assigned: list[str] = []
        for name in names:
            values = list(self.geometry_splits.get(name, ()))
            if len(values) != len(set(values)):
                raise ValueError(f"Geometry split {name} contains duplicates")
            unknown = set(values) - all_assets
            if unknown:
                raise ValueError(f"Geometry split {name} contains unknown assets {sorted(unknown)}")
            assigned.extend(values)
        if set(assigned) != all_assets or len(assigned) != len(all_assets):
            missing = sorted(all_assets - set(assigned))
            duplicate = sorted({x for x in assigned if assigned.count(x) > 1})
            raise ValueError(f"Every geometry must occur exactly once. Missing={missing}, duplicate={duplicate}")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        if self.cache_samples and index in self._sample_cache:
            sample = self._sample_cache[index]
        else:
            sample_path = _inside(self.root, record.sample_path)
            sample = _read_npz(sample_path)
            _validate_sample(sample, sample_path)
            if self.cache_samples:
                self._sample_cache[index] = sample
        if record.asset_id not in self._asset_cache:
            asset_file = self.assets[record.asset_id].get("file")
            if not asset_file:
                raise ValueError(f"Asset {record.asset_id} has no file in manifest.json")
            asset_path = _inside(self.root, asset_file)
            asset = _read_npz(asset_path)
            _validate_asset(asset, asset_path)
            self._asset_cache[record.asset_id] = asset
        asset = self._asset_cache[record.asset_id]
        return {
            "points_local": sample["points_local"].astype(np.float32, copy=False),
            "normals_local": sample["normals_local"].astype(np.float32, copy=False),
            "flow_ref": sample["flow_ref"].astype(np.float32, copy=False),
            "candidate_mask": sample["candidate_mask"].astype(bool, copy=False),
            "geometry_points": asset["geometry_points"].astype(np.float32, copy=False),
            "ring_offset": asset["ring_offset"].astype(np.int64, copy=False),
            "moment_per_mass": asset["moment_per_mass"].astype(np.float32, copy=False),
            "contact_score": sample["contact_score"].astype(np.float32, copy=False),
            "sample_id": record.sample_id,
            "asset_id": record.asset_id,
            "source": record.source,
        }

    def asset_ids(self) -> tuple[str, ...]:
        return tuple(sorted({record.asset_id for record in self.records}))

    def sample_ids(self) -> list[str]:
        return [record.sample_id for record in self.records]


def collate_flow_contact(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Collate samples and right-pad only the variable-length ring offsets."""

    if not samples:
        raise ValueError("Cannot collate an empty batch")
    try:
        import torch
        from torch.nn.utils.rnn import pad_sequence
    except ImportError as error:  # pragma: no cover - exercised without torch
        raise RuntimeError("PyTorch is required for collate_flow_contact") from error

    fixed_float = (
        "points_local",
        "normals_local",
        "flow_ref",
        "geometry_points",
        "moment_per_mass",
        "contact_score",
    )
    batch: dict[str, Any] = {
        key: torch.stack([torch.as_tensor(row[key]) for row in samples], dim=0)
        for key in fixed_float
    }
    batch["candidate_mask"] = torch.stack(
        [torch.as_tensor(row["candidate_mask"], dtype=torch.bool) for row in samples],
        dim=0,
    )
    offsets = [torch.as_tensor(row["ring_offset"], dtype=torch.long) for row in samples]
    batch["ring_offset"] = pad_sequence(
        offsets, batch_first=True, padding_value=N_GEOMETRY
    )
    for key in ("sample_id", "asset_id", "source"):
        batch[key] = [str(row[key]) for row in samples]
    return batch


__all__ = [
    "DEFAULT_GEOMETRY_SPLIT",
    "FlowContactDataset",
    "N_CANDIDATES",
    "N_GEOMETRY",
    "collate_flow_contact",
    "load_geometry_splits",
]
