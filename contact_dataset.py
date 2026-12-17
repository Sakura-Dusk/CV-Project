"""Reader for the masked NPZ samples described in ``data_format.md``.

The reader deliberately keeps preprocessing out of the data interface. It
returns the candidate arrays and ``candidate_mask`` and leaves normalization,
feature construction, and augmentation to the model pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Sequence

import numpy as np


REQUIRED_FIELDS = (
    "points_local",
    "normals_local",
    "flow_ref",
    "candidate_mask",
    "contact_score",
)
# Current Adaptive Flow training data uses exactly 400 rows.
POINT_COUNT = 400

_TRAILING_NUMBER = re.compile(r"^(.*?)(\d+)$")


def _numeric_filename_key(path: Path) -> tuple[str, int, int, str]:
    """Sort names such as ``sample_2`` before ``sample_10``.

    The number of digits in the identifier is intentionally irrelevant. Files
    without a trailing numeric identifier remain supported and sort after the
    numbered files sharing the same prefix.
    """

    match = _TRAILING_NUMBER.match(path.stem)
    if match is None:
        return path.stem, 1, 0, path.name
    prefix, number = match.groups()
    return prefix, 0, int(number), path.name


def discover_sample_paths(
    root: str | Path,
    pattern: str = "*.npz",
) -> list[Path]:
    """Return sample files from ``root`` in numeric identifier order."""

    root = Path(root).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"Sample directory does not exist: {root}")

    paths = sorted(
        (path for path in root.glob(pattern) if path.is_file()),
        key=_numeric_filename_key,
    )
    if not paths:
        raise FileNotFoundError(f"No sample files matching {pattern!r} in {root}")
    return paths


def _load_array(
    data: Any,
    field: str,
    expected_shape: tuple[int, ...],
    path: Path,
) -> np.ndarray:
    if field not in data.files:
        available = ", ".join(data.files)
        raise ValueError(
            f"{path.name} is missing {field!r}. Available fields: {available}"
        )

    array = np.asarray(data[field])
    if array.shape != expected_shape:
        raise ValueError(
            f"{path.name}:{field} has shape {array.shape}, "
            f"expected {expected_shape}"
        )
    if not np.issubdtype(array.dtype, np.number):
        raise TypeError(f"{path.name}:{field} must contain numeric values")

    array = array.astype(np.float32, copy=False)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{path.name}:{field} contains NaN or infinite values")
    return array


def _load_candidate_mask(
    data: Any,
    field: str,
    expected_shape: tuple[int, ...],
    path: Path,
) -> np.ndarray:
    """Load a boolean candidate mask while accepting 0/1 numeric storage."""

    if field not in data.files:
        available = ", ".join(data.files)
        raise ValueError(
            f"{path.name} is missing {field!r}. Available fields: {available}"
        )
    array = np.asarray(data[field])
    if array.shape != expected_shape:
        raise ValueError(
            f"{path.name}:{field} has shape {array.shape}, "
            f"expected {expected_shape}"
        )
    if not np.issubdtype(array.dtype, np.number) and array.dtype != np.bool_:
        raise TypeError(f"{path.name}:{field} must contain boolean or numeric values")
    if np.issubdtype(array.dtype, np.number):
        if not np.all(np.isin(array, [0, 1])):
            raise ValueError(f"{path.name}:{field} must contain only 0/1 values")
    return array.astype(bool, copy=False)


@dataclass(frozen=True)
class ContactSample:
    """One sample in the masked contact data format."""

    sample_id: str
    path: Path
    points_local: np.ndarray
    normals_local: np.ndarray
    flow_ref: np.ndarray
    candidate_mask: np.ndarray
    contact_score: np.ndarray

    def as_dict(self) -> dict[str, Any]:
        """Return arrays in a form accepted by a training collate function."""

        return {
            "sample_id": self.sample_id,
            "points_local": self.points_local,
            "normals_local": self.normals_local,
            "flow_ref": self.flow_ref,
            "candidate_mask": self.candidate_mask,
            "contact_score": self.contact_score,
        }


def load_contact_sample(
    path: str | Path,
    *,
    point_count: int = POINT_COUNT,
    validate_normals: bool = True,
) -> ContactSample:
    """Load and validate one NPZ contact sample.

    Numeric arrays are converted to ``float32`` so a future provider using
    another floating-point dtype still reaches the same model interface.
    Required fields and shapes remain strict.
    """

    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Sample file does not exist: {path}")

    with np.load(path, allow_pickle=False) as data:
        expected_point_shape = (int(point_count), 2)
        expected_score_shape = (int(point_count),)
        points_local = _load_array(
            data, "points_local", expected_point_shape, path
        )
        normals_local = _load_array(
            data, "normals_local", expected_point_shape, path
        )
        flow_ref = _load_array(data, "flow_ref", expected_point_shape, path)
        candidate_mask = _load_candidate_mask(
            data,
            "candidate_mask",
            expected_score_shape,
            path,
        )
        contact_score = _load_array(
            data, "contact_score", expected_score_shape, path
        )

    if validate_normals:
        normal_lengths = np.linalg.norm(normals_local, axis=1)
        valid_lengths = normal_lengths[candidate_mask]
        if valid_lengths.size and not np.allclose(
            valid_lengths,
            1.0,
            atol=1e-3,
            rtol=1e-3,
        ):
            maximum_error = float(np.max(np.abs(valid_lengths - 1.0)))
            raise ValueError(
                f"{path.name}: normals_local must be unit vectors, "
                f"maximum norm error is {maximum_error:.6g}"
            )

    score_tolerance = 1e-6
    if np.any(contact_score < -score_tolerance) or np.any(
        contact_score > 1.0 + score_tolerance
    ):
        raise ValueError(
            f"{path.name}: contact_score must lie in [0, 1]"
        )

    return ContactSample(
        sample_id=path.stem,
        path=path,
        points_local=points_local,
        normals_local=normals_local,
        flow_ref=flow_ref,
        candidate_mask=candidate_mask,
        contact_score=contact_score,
    )


class ContactNPZDataset:
    """Lazy dataset over a directory of numbered or unnumbered NPZ files."""

    def __init__(
        self,
        root: str | Path,
        *,
        pattern: str = "*.npz",
        point_count: int = POINT_COUNT,
        validate_normals: bool = True,
    ) -> None:
        self.paths = discover_sample_paths(root, pattern=pattern)
        self.point_count = int(point_count)
        self.validate_normals = bool(validate_normals)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> dict[str, Any]:
        path = self.paths[index]
        return load_contact_sample(
            path,
            point_count=self.point_count,
            validate_normals=self.validate_normals,
        ).as_dict()

    def sample_ids(self) -> list[str]:
        return [path.stem for path in self.paths]


def collate_contact_samples(
    samples: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Stack samples for a training batch without importing PyTorch.

    The returned NumPy arrays can be converted with ``torch.from_numpy`` in a
    training script. Keeping this function framework-independent also allows
    data validation before the training environment is installed.
    """

    if not samples:
        raise ValueError("Cannot collate an empty sample list")

    fields = REQUIRED_FIELDS
    batch: dict[str, Any] = {
        field: np.stack([sample[field] for sample in samples], axis=0)
        for field in fields
    }
    batch["sample_id"] = [str(sample["sample_id"]) for sample in samples]
    return batch


def collate_contact_samples_torch(
    samples: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Collate a batch and convert stored arrays to CPU PyTorch tensors."""

    try:
        import torch
    except ImportError as error:
        raise RuntimeError(
            "PyTorch is required for collate_contact_samples_torch"
        ) from error

    batch = collate_contact_samples(samples)
    for field in REQUIRED_FIELDS:
        batch[field] = torch.from_numpy(batch[field])
    return batch


def inspect_dataset(root: str | Path) -> None:
    """Print a compact validation summary for manual data checks."""

    dataset = ContactNPZDataset(root)
    first = dataset[0]
    print(f"samples: {len(dataset)}")
    print(f"first: {first['sample_id']}")
    for field in REQUIRED_FIELDS:
        value = first[field]
        print(f"{field}: shape={value.shape}, dtype={value.dtype}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    inspect_dataset(args.root)
