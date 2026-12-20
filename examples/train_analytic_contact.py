"""Train or smoke-test the analytic Flow to Contact model on one or more pilot datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from pushany.analytic_contact import (
    AnalyticContactDataset,
    collate_contact_samples,
    make_contact_model,
    masked_contact_loss,
    select_contact,
)


def _to_tensors(batch):
    return {key: torch.from_numpy(value) for key, value in batch.items()}


def _epoch(model, loader, optimizer):
    model.train(optimizer is not None)
    sse, scored, selectable, selected_known, regret_total = 0.0, 0, 0, 0, 0.0
    steps = 0
    for batch in loader:
        batch = _to_tensors(batch)
        candidates = batch["candidate_mask"]
        scores = batch["contact_score"]
        known = candidates & batch["label_mask"]
        with torch.set_grad_enabled(optimizer is not None):
            prediction = model(batch["points_local"], batch["normals_local"], batch["flow_ref"], candidates)
            loss = masked_contact_loss(prediction, scores, candidates, known)
            if loss is not None and optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        if loss is not None:
            q = int(known.sum())
            sse += loss.item() * q
            scored += q
            steps += 1
        row = torch.arange(len(prediction))
        chosen = select_contact(prediction.detach(), candidates)
        valid_trials = chosen >= 0
        selected_label = valid_trials & known[row, chosen.clamp(min=0)]
        selectable += int(valid_trials.sum())
        selected_known += int(selected_label.sum())
        best = scores.masked_fill(~known, -torch.inf).amax(dim=1)
        regret_total += float((best[selected_label] - scores[row[selected_label], chosen[selected_label]]).sum())
    return {
        "masked_mse": sse / scored if scored else None,
        "label_count": scored,
        "selected_labeled": selected_known,
        "selected_unlabeled": selectable - selected_known,
        "mean_regret_on_labeled_selections": regret_total / selected_known if selected_known else None,
        "batches_with_labels": steps,
    }


def train_model(train, *, validation=None, epochs=1, batch_size=4, hidden_width=64, seed=0):
    if not len(train) or min(epochs, batch_size, hidden_width) < 1:
        raise ValueError("Training requires samples and positive epochs, batch_size and hidden_width")
    if validation is not None:
        train_ids = {m["geometry_hash"] for m in train.manifests}
        val_ids = {m["geometry_hash"] for m in validation.manifests}
        if train_ids & val_ids:
            raise ValueError("Training and validation overlap by geometry hash")
    torch.manual_seed(seed)
    model = make_contact_model(hidden_width)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loader = DataLoader(train, batch_size=batch_size, shuffle=True, collate_fn=collate_contact_samples)
    val_loader = (None if validation is None else
                  DataLoader(validation, batch_size=batch_size, collate_fn=collate_contact_samples))
    history = []
    for epoch in range(epochs):
        result = {"epoch": epoch + 1, "train": _epoch(model, loader, optimizer)}
        if val_loader is not None:
            result["validation"] = _epoch(model, val_loader, None)
        history.append(result)
    if not any(row["train"]["batches_with_labels"] for row in history):
        raise ValueError("Training had no known contact labels")
    return model, history


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--data", type=Path, nargs="+")
    sources.add_argument("--catalog", type=Path, help="Point-data catalog with frozen shape splits")
    parser.add_argument("--validation", type=Path, nargs="+")
    parser.add_argument("--test", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--hidden-width", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(2)
    if args.catalog:
        if args.validation or args.test:
            parser.error("A catalog supplies the validation and test splits")
        catalog = json.loads(args.catalog.read_text(encoding="utf8"))
        split_dirs = {"train": [], "validation": [], "test": []}
        groups = {}
        for shape in catalog["shapes"]:
            split = shape["split"]
            if split not in split_dirs:
                continue
            key = shape["shape_group_id"] or shape["name"]
            if groups.setdefault(key, split) != split:
                raise ValueError(f"Geometry group {key!r} crosses data splits")
            relative = Path(shape["directory"])
            if relative.name != str(relative):
                raise ValueError("Catalog dataset directory is not a single relative path component")
            split_dirs[split].append(args.catalog.parent / relative)
        args.data, args.validation, args.test = (split_dirs[key] for key in split_dirs)
    train = AnalyticContactDataset(args.data)
    validation = None if not args.validation else AnalyticContactDataset(args.validation)
    test = None if not args.test else AnalyticContactDataset(args.test)
    if test is not None:
        held_out = {m["geometry_hash"] for m in test.manifests}
        seen = {m["geometry_hash"] for d in (train, validation) if d for m in d.manifests}
        if held_out & seen:
            raise ValueError("Test geometries overlap the other splits")
    model, history = train_model(
        train, validation=validation, epochs=args.epochs, batch_size=args.batch_size,
        hidden_width=args.hidden_width, seed=args.seed,
    )
    args.output.mkdir(parents=True)
    torch.save({
        "model_state": model.state_dict(),
        "hidden_width": args.hidden_width,
        "seed": args.seed,
        "dataset_version": train.manifests[0]["dataset_version"],
        "training_geometry_hashes": sorted({m["geometry_hash"] for m in train.manifests}),
        "training_sampling_hashes": sorted({m["sampling_hash"] for m in train.manifests}),
        "features": ["points_local", "normals_local", "flow_ref", "candidate_mask"],
    }, args.output / "model.pt")
    summary = {"history": history, "epochs": args.epochs, "batch_size": args.batch_size, "seed": args.seed,
               "shapes_per_split": {key: len(dataset.manifests) if dataset else 0
                                    for key, dataset in (("train", train), ("validation", validation), ("test", test))}}
    if test is not None:
        summary["test"] = _epoch(model, DataLoader(test, batch_size=args.batch_size,
                                                  collate_fn=collate_contact_samples), None)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
