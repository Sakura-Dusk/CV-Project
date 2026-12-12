"""Relocatable, shape-disjoint data loading without simulation or PyTorch imports."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def _load(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def _inside(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Release paths must remain inside the data directory")
    return path


def validate_release(root):
    root = Path(root)
    release = json.loads((root / "release.json").read_text())
    if release.get("schema_version") != 1:
        raise ValueError("Unsupported release schema")
    for relative, expected in release["files_sha256"].items():
        if hashlib.sha256(_inside(root, relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Release checksum failed: {relative}")
    groups, identities = {}, {}
    for shape in release["shapes"]:
        for table, key in ((groups, shape["shape_group_id"]), (identities, shape["geometry_hash"])):
            if key in table and table[key] != shape["split"]:
                raise ValueError("Shape group/geometry leaks across splits")
            table[key] = shape["split"]
    return release


class ContactDataset:
    """One item = three [256,2] inputs plus separate score and label mask.

    Public observations never contain a target score or a best-action index.
    Items contain labels for supervised learning; use observation() for policies.
    """
    def __init__(self, root, split="train", *, verify=True):
        self.root = Path(root).resolve()
        self.release = validate_release(self.root) if verify else json.loads((self.root / "release.json").read_text())
        if split not in ("train", "validation", "test", "all"):
            raise ValueError("split must be train, validation, test, or all")
        self.shapes = [s for s in self.release["shapes"] if split == "all" or s["split"] == split]
        self.indices = [(si, qi) for si, shape in enumerate(self.shapes) for qi in range(shape["query_count"])]
        self._cache = {}

    def __len__(self):
        return len(self.indices)

    def _item(self, index):
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)) or not 0 <= index < len(self):
            raise IndexError(index)
        si, qi = self.indices[index]
        if si not in self._cache:
            shape = self.shapes[si]
            directory = _inside(self.root, shape["dataset"])
            self._cache[si] = dict(training=_load(directory / "training.npz"),
                                   refs=_load(directory / "references.npz"),
                                   labels=_load(directory / "labels.npz"))
            if str(self._cache[si]["training"]["shape_group_id"]) != shape["shape_group_id"]:
                raise ValueError("Dataset group differs from release")
            if not np.all(self._cache[si]["training"]["split"] == shape["split"]):
                raise ValueError("Dataset split differs from release")
        return self.shapes[si], qi, self._cache[si]

    def observation(self, index):
        _, qi, arrays = self._item(index)
        data = arrays["training"]
        return dict(points_local=data["points_local"].copy(), normals_local=data["normals_local"].copy(),
                    flow_ref=data["flow_ref"][qi].copy())

    def __getitem__(self, index):
        shape, qi, arrays = self._item(index)
        mask = arrays["training"]["label_mask"][qi].copy()
        return dict(**self.observation(index),
                    contact_score=np.where(mask, arrays["training"]["contact_score"][qi], 0).astype(np.float32),
                    label_mask=mask, shape_id=shape["shape_id"], query_id=str(arrays["refs"]["query_id"][qi]),
                    source=str(arrays["refs"]["source"][qi]), split=shape["split"])

    def geometry(self, index):
        """Optional complete material geometry, for models that explicitly consume holes."""
        shape, _, _ = self._item(index)
        return _load(_inside(self.root, shape["dataset"]) / "geometry.npz")

    def task(self, index):
        shape, qi, arrays = self._item(index)
        manifest = json.loads((_inside(self.root, shape["dataset"]) / "manifest.json").read_text())
        contract = manifest["contract"]["bank_contract"]
        return dict(shape=shape, query_index=qi, asset_path=_inside(self.root, shape["asset"]),
                    initial_pose=contract["object_pose"], primitive=contract["primitive"],
                    target_pose_world=arrays["refs"]["target_pose_world"][qi].copy())
