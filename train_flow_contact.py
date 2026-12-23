"""Train the seven-field geometry-aware Flow -> Contact model.

The default split is geometry-disjoint and uses the release in ``training/``.
This script only starts training when executed explicitly.  Importing it or
running ``--help`` does not load the data or construct a training loop.

Example after the data and model smoke checks have passed::

    python train_flow_contact.py \
        --data-dir training \
        --output-dir experiments/flow-contact/cross-geometry-seed0 \
        --device cuda --amp --epochs 200 --batch-size 16
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
import os
from pathlib import Path
import pickle
import random
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.distributed as distributed
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from flow_contact_dataset import (
    FlowContactDataset,
    collate_flow_contact,
    load_geometry_splits,
)
from models.flow_contact_model_final import (
    FlowContactModelFinal,
    FlowContactModelFinalConfig,
    count_trainable_parameters_final,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("training"))
    parser.add_argument(
        "--validation-data-dir",
        type=Path,
        default=None,
        help="separate validation root containing manifest.json and queries.jsonl",
    )
    parser.add_argument(
        "--test-data-dir",
        type=Path,
        default=None,
        help="optional contact-score test root. Omit when final evaluation is closed-loop pushing",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/flow-contact"))
    parser.add_argument("--split-file", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rank-weight", type=float, default=0.2)
    parser.add_argument("--rank-margin", type=float, default=0.05)
    parser.add_argument("--rank-pairs", type=int, default=256)
    parser.add_argument("--point-loss", choices=("smooth_l1", "mse"), default="smooth_l1")
    parser.add_argument("--smooth-l1-beta", type=float, default=0.05)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--exclude-near-wall", action="store_true")
    parser.add_argument("--no-sample-cache", action="store_true")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--local-width", type=int, default=96)
    parser.add_argument("--hidden-width", type=int, default=192)
    parser.add_argument("--transformer-layers", type=int, default=4)
    parser.add_argument("--attention-heads", type=int, default=6)
    parser.add_argument("--feed-forward-width", type=int, default=384)
    parser.add_argument("--knn-neighbors", type=int, default=12)
    parser.add_argument("--dropout", type=float, default=0.1)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested but CUDA is unavailable")
    return torch.device(name)


def initialize_distributed(
    requested: str,
) -> tuple[torch.device, int, int, int, bool]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return choose_device(requested), 0, 0, 1, False
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("DDP requested CUDA, but CUDA is unavailable")
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        backend = "nccl"
    else:
        device = torch.device("cpu")
        backend = "gloo"
    distributed.init_process_group(backend=backend, rank=rank, world_size=world_size)
    return device, rank, local_rank, world_size, True


def cleanup_distributed(distributed_run: bool) -> None:
    if distributed_run and distributed.is_initialized():
        distributed.destroy_process_group()


def distributed_barrier(device: torch.device, local_rank: int) -> None:
    if device.type == "cuda":
        distributed.barrier(device_ids=[local_rank])
    else:
        distributed.barrier()


def autocast_context(device: torch.device, enabled: bool):
    if not enabled or device.type != "cuda":
        return nullcontext()
    if hasattr(torch, "amp"):
        return torch.amp.autocast(device_type="cuda", enabled=True)
    return torch.cuda.amp.autocast(enabled=True)


def make_scaler(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def masked_point_loss(
    prediction: Tensor,
    target: Tensor,
    mask: Tensor,
    *,
    loss_name: str,
    smooth_l1_beta: float,
) -> Tensor:
    if loss_name == "mse":
        values = F.mse_loss(prediction, target, reduction="none")
    else:
        values = F.smooth_l1_loss(
            prediction, target, reduction="none", beta=smooth_l1_beta
        )
    valid = values[mask]
    return valid.mean() if valid.numel() else values.new_zeros(())


def pairwise_ranking_loss(
    logits: Tensor,
    targets: Tensor,
    mask: Tensor,
    *,
    pair_count: int,
    target_margin: float,
) -> Tensor:
    """Rank higher-quality candidates above lower-quality candidates per query."""

    if pair_count <= 0:
        return logits.new_zeros(())
    losses: list[Tensor] = []
    for row in range(targets.shape[0]):
        valid = torch.where(mask[row])[0]
        if valid.numel() < 2:
            continue
        left = valid[torch.randint(valid.numel(), (pair_count,), device=valid.device)]
        right = valid[torch.randint(valid.numel(), (pair_count,), device=valid.device)]
        target_difference = targets[row, left] - targets[row, right]
        keep = target_difference.abs() > target_margin
        if not bool(keep.any()):
            continue
        prediction_difference = logits[row, left] - logits[row, right]
        direction = target_difference.sign()
        losses.append(F.softplus(-direction[keep] * prediction_difference[keep]).mean())
    return torch.stack(losses).mean() if losses else logits.new_zeros(())


def contact_loss(
    outputs: Mapping[str, Tensor],
    target: Tensor,
    mask: Tensor,
    *,
    point_loss_name: str,
    smooth_l1_beta: float,
    rank_weight: float,
    rank_margin: float,
    rank_pairs: int,
) -> tuple[Tensor, dict[str, float]]:
    point = masked_point_loss(
        outputs["contact_score"],
        target,
        mask,
        loss_name=point_loss_name,
        smooth_l1_beta=smooth_l1_beta,
    )
    ranking = pairwise_ranking_loss(
        outputs["contact_logits"],
        target,
        mask,
        pair_count=rank_pairs,
        target_margin=rank_margin,
    )
    total = point + rank_weight * ranking
    return total, {
        "point_loss": float(point.detach().cpu()),
        "ranking_loss": float(ranking.detach().cpu()),
        "loss": float(total.detach().cpu()),
    }


def _group_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    *,
    ks: Sequence[int] = (1, 5, 10),
) -> dict[str, float]:
    errors = prediction - target
    valid_errors = errors[mask]
    result: dict[str, float] = {
        "score_mae": float(np.abs(valid_errors).mean()) if valid_errors.size else 0.0,
        "score_rmse": float(np.sqrt(np.square(valid_errors).mean()))
        if valid_errors.size
        else 0.0,
    }
    spearman: list[float] = []
    regrets: list[float] = []
    for row in range(prediction.shape[0]):
        indices = np.flatnonzero(mask[row])
        if indices.size == 0:
            continue
        row_prediction = prediction[row, indices]
        row_target = target[row, indices]
        for k in ks:
            row_k = min(int(k), indices.size)
            predicted_order = indices[np.argsort(-row_prediction)[:row_k]]
            target_order = indices[np.argsort(-row_target)[:row_k]]
            selected = target[row, predicted_order]
            oracle = target[row, target_order]
            result.setdefault(f"top{k}_overlap_values", []).append(
                len(set(predicted_order) & set(target_order)) / row_k
            )
            result.setdefault(f"top{k}_score_values", []).append(float(selected.mean()))
            result.setdefault(f"top{k}_oracle_values", []).append(float(oracle.mean()))
        prediction_rank = np.argsort(np.argsort(-row_prediction)).astype(np.float64)
        target_rank = np.argsort(np.argsort(-row_target)).astype(np.float64)
        prediction_rank -= prediction_rank.mean()
        target_rank -= target_rank.mean()
        denominator = np.sqrt(np.square(prediction_rank).sum() * np.square(target_rank).sum())
        if denominator > 1e-12:
            spearman.append(float((prediction_rank * target_rank).sum() / denominator))
        best = int(np.argmax(row_prediction))
        regrets.append(float(row_target.max() - row_target[best]))
    for k in ks:
        for suffix in ("overlap_values", "score_values", "oracle_values"):
            key = f"top{k}_{suffix}"
            values = result.pop(key, [])
            metric_name = key.removesuffix("_values")
            result[metric_name] = float(np.mean(values)) if values else 0.0
    result["spearman"] = float(np.mean(spearman)) if spearman else 0.0
    result["top1_regret"] = float(np.mean(regrets)) if regrets else 0.0
    return result


def ranking_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    asset_ids: Sequence[str],
    sources: Sequence[str],
) -> dict[str, Any]:
    result: dict[str, Any] = _group_metrics(prediction, target, mask)
    for name, values in (("asset", asset_ids), ("source", sources)):
        groups: dict[str, list[int]] = {}
        for index, value in enumerate(values):
            groups.setdefault(str(value), []).append(index)
        result[name] = {
            key: _group_metrics(prediction[indices], target[indices], mask[indices])
            for key, indices in sorted(groups.items())
        }
    return result


def move_batch(batch: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    tensor_keys = (
        "points_local",
        "normals_local",
        "flow_ref",
        "candidate_mask",
        "geometry_points",
        "ring_offset",
        "moment_per_mass",
        "contact_score",
    )
    return {
        key: batch[key].to(device, non_blocking=True) if key in tensor_keys else batch[key]
        for key in batch
    }


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    optimizer: torch.optim.Optimizer | None,
    scaler: Any,
    amp: bool,
    point_loss_name: str,
    smooth_l1_beta: float,
    rank_weight: float,
    rank_margin: float,
    rank_pairs: int,
) -> dict[str, Any]:
    training = optimizer is not None
    model.train(training)
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    assets: list[str] = []
    sources: list[str] = []
    losses: list[dict[str, float]] = []
    for raw_batch in loader:
        batch = move_batch(raw_batch, device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with autocast_context(device, amp):
            outputs = model(
                points_local=batch["points_local"],
                normals_local=batch["normals_local"],
                flow_ref=batch["flow_ref"],
                candidate_mask=batch["candidate_mask"],
                geometry_points=batch["geometry_points"],
                ring_offset=batch["ring_offset"],
                moment_per_mass=batch["moment_per_mass"],
            )
            loss, loss_parts = contact_loss(
                outputs,
                batch["contact_score"],
                batch["candidate_mask"],
                point_loss_name=point_loss_name,
                smooth_l1_beta=smooth_l1_beta,
                rank_weight=rank_weight,
                rank_margin=rank_margin,
                rank_pairs=rank_pairs,
            )
        if training:
            if amp and device.type == "cuda":
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        losses.append(loss_parts)
        predictions.append(outputs["contact_score"].detach().float().cpu().numpy())
        targets.append(batch["contact_score"].detach().float().cpu().numpy())
        masks.append(batch["candidate_mask"].detach().cpu().numpy().astype(bool))
        assets.extend(batch["asset_id"])
        sources.extend(batch["source"])
    prediction = np.concatenate(predictions, axis=0)
    target = np.concatenate(targets, axis=0)
    mask = np.concatenate(masks, axis=0)
    metrics = ranking_metrics(prediction, target, mask, assets, sources)
    for key in ("loss", "point_loss", "ranking_loss"):
        metrics[key] = float(np.mean([item[key] for item in losses]))
    return metrics


def build_model(args: argparse.Namespace) -> FlowContactModelFinal:
    config = FlowContactModelFinalConfig(
        local_width=args.local_width,
        hidden_width=args.hidden_width,
        transformer_layers=args.transformer_layers,
        attention_heads=args.attention_heads,
        feed_forward_width=args.feed_forward_width,
        knn_neighbors=args.knn_neighbors,
        dropout=args.dropout,
    )
    return FlowContactModelFinal(config)


def _save_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n")


def _load_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except (TypeError, RuntimeError, pickle.UnpicklingError):
        return torch.load(path, map_location=device)


def _serializable_args(args: argparse.Namespace) -> dict[str, Any]:
    return {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }


def _manifest_asset_ids(root: Path) -> tuple[str, ...]:
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Dataset root has no manifest.json: {root}")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    assets = payload.get("assets", {})
    if not isinstance(assets, dict) or not assets:
        raise ValueError(f"Dataset manifest has no assets: {manifest_path}")
    return tuple(sorted(str(asset_id) for asset_id in assets))


def _local_geometry_splits(root: Path, split: str) -> dict[str, tuple[str, ...]]:
    """Assign every asset in one physical root to one logical split.

    This is used when train and validation are stored as separate roots such
    as ``training/train`` and ``training/dev``. The dataset validator still
    sees a complete, disjoint assignment for each root.
    """

    if split not in ("train", "validation", "test"):
        raise ValueError(f"unsupported split: {split}")
    asset_ids = _manifest_asset_ids(root)
    return {
        name: asset_ids if name == split else ()
        for name in ("train", "validation", "test")
    }


def _resolve_data_roots(args: argparse.Namespace) -> tuple[Path, Path, Path | None, bool]:
    """Resolve legacy single-root or new train/dev directory layouts."""

    data_root = args.data_dir
    nested_train = data_root / "train"
    nested_dev = data_root / "dev"
    separate_layout = (
        args.validation_data_dir is not None
        or (nested_train.is_dir() and nested_dev.is_dir())
    )
    if separate_layout:
        train_root = nested_train if nested_train.is_dir() else data_root
        validation_root = args.validation_data_dir or nested_dev
        if not validation_root.is_dir():
            raise FileNotFoundError(
                f"Validation dataset root does not exist: {validation_root}"
            )
        return train_root, validation_root, args.test_data_dir, True
    return data_root, data_root, args.test_data_dir or data_root, False


def main() -> None:
    args = parse_args()
    if args.epochs <= 0 or args.batch_size <= 0:
        raise ValueError("epochs and batch-size must be positive")
    device, rank, local_rank, world_size, distributed_run = initialize_distributed(
        args.device
    )
    main_process = rank == 0
    try:
        # DDP synchronizes parameters from rank 0, and using one base seed
        # keeps model initialization and stochastic regularization reproducible
        # across workers. DistributedSampler still partitions the data by rank.
        set_seed(args.seed)
        if main_process:
            args.output_dir.mkdir(parents=True, exist_ok=True)
        if distributed_run:
            distributed_barrier(device, local_rank)
            if args.checkpoint is not None:
                raise ValueError("--checkpoint evaluation must run without torchrun")

        train_root, validation_root, test_root, separate_layout = _resolve_data_roots(args)
        if separate_layout:
            if args.split_file is not None:
                raise ValueError(
                    "--split-file is only for the legacy single-root layout. "
                    "Separate train and validation roots define their own geometry sets."
                )
            train_splits = _local_geometry_splits(train_root, "train")
            validation_splits = _local_geometry_splits(validation_root, "validation")
            geometry_splits = {
                "train": train_splits["train"],
                "validation": validation_splits["validation"],
                "test": (),
            }
            train_dataset = FlowContactDataset(
                train_root,
                "train",
                geometry_splits=train_splits,
                exclude_near_wall=args.exclude_near_wall,
                cache_samples=not args.no_sample_cache,
            )
            validation_dataset = FlowContactDataset(
                validation_root,
                "validation",
                geometry_splits=validation_splits,
                exclude_near_wall=args.exclude_near_wall,
                cache_samples=not args.no_sample_cache,
            )
            test_dataset = None
            if test_root is not None:
                test_dataset = FlowContactDataset(
                    test_root,
                    "test",
                    geometry_splits=_local_geometry_splits(test_root, "test"),
                    exclude_near_wall=args.exclude_near_wall,
                    cache_samples=not args.no_sample_cache,
                )
        else:
            geometry_splits = load_geometry_splits(args.split_file)
            train_dataset = FlowContactDataset(
                train_root,
                "train",
                split_file=args.split_file,
                geometry_splits=geometry_splits,
                exclude_near_wall=args.exclude_near_wall,
                cache_samples=not args.no_sample_cache,
            )
            validation_dataset = FlowContactDataset(
                validation_root,
                "validation",
                split_file=args.split_file,
                geometry_splits=geometry_splits,
                exclude_near_wall=args.exclude_near_wall,
                cache_samples=not args.no_sample_cache,
            )
            test_dataset = FlowContactDataset(
                test_root,
                "test",
                split_file=args.split_file,
                geometry_splits=geometry_splits,
                exclude_near_wall=args.exclude_near_wall,
                cache_samples=not args.no_sample_cache,
            )
        common_loader_args = {
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "collate_fn": collate_flow_contact,
            "pin_memory": device.type == "cuda",
            "persistent_workers": args.num_workers > 0,
        }
        train_sampler = (
            DistributedSampler(
                train_dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=True,
                seed=args.seed,
            )
            if distributed_run
            else None
        )
        train_loader = DataLoader(
            train_dataset,
            shuffle=train_sampler is None,
            sampler=train_sampler,
            **common_loader_args,
        )
        validation_loader = DataLoader(
            validation_dataset, shuffle=False, **common_loader_args
        )
        test_loader = (
            DataLoader(test_dataset, shuffle=False, **common_loader_args)
            if test_dataset is not None
            else None
        )

        checkpoint_payload = None
        if args.checkpoint is not None:
            checkpoint_payload = _load_checkpoint(args.checkpoint, device)
            saved_config = checkpoint_payload.get("model_config")
            if saved_config is not None:
                model = FlowContactModelFinal(
                    FlowContactModelFinalConfig(**saved_config)
                ).to(device)
            else:
                model = build_model(args).to(device)
        else:
            model = build_model(args).to(device)
        model_for_io = model
        if distributed_run:
            model = DistributedDataParallel(
                model,
                device_ids=[local_rank] if device.type == "cuda" else None,
                output_device=local_rank if device.type == "cuda" else None,
            )
            model_for_io = model.module
        scaler = make_scaler(bool(args.amp and device.type == "cuda"))
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=10, min_lr=1e-6
        )
        if main_process:
            _save_json(args.output_dir / "args.json", _serializable_args(args))
            _save_json(
                args.output_dir / "model_config.json",
                {
                    "config": asdict(model_for_io.config),
                    "parameters": count_trainable_parameters_final(model_for_io),
                },
            )
            _save_json(
                args.output_dir / "split.json",
                {
                    "geometry_splits": geometry_splits,
                    "train_samples": train_dataset.sample_ids(),
                    "validation_samples": validation_dataset.sample_ids(),
                    "test_samples": [] if test_dataset is None else test_dataset.sample_ids(),
                    "data_roots": {
                        "train": str(train_root),
                        "validation": str(validation_root),
                        "test": None if test_root is None else str(test_root),
                    },
                    "exclude_near_wall": args.exclude_near_wall,
                    "world_size": world_size,
                },
            )

        if args.checkpoint is not None:
            checkpoint = checkpoint_payload or _load_checkpoint(args.checkpoint, device)
            model_for_io.load_state_dict(checkpoint["model_state_dict"])
            evaluation_loader = test_loader or validation_loader
            evaluation_name = "test" if test_loader is not None else "validation"
            with torch.no_grad():
                metrics = run_epoch(
                    model_for_io,
                    evaluation_loader,
                    device,
                    optimizer=None,
                    scaler=scaler,
                    amp=False,
                    point_loss_name=args.point_loss,
                    smooth_l1_beta=args.smooth_l1_beta,
                    rank_weight=args.rank_weight,
                    rank_margin=args.rank_margin,
                    rank_pairs=args.rank_pairs,
                )
            if main_process:
                _save_json(args.output_dir / f"{evaluation_name}_metrics.json", metrics)
                print(json.dumps({evaluation_name: metrics}, ensure_ascii=False, indent=2))
            return

        best_value = float("inf")
        best_epoch = -1
        stale_epochs = 0
        history: list[dict[str, Any]] = []
        for epoch in range(1, args.epochs + 1):
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)
            train_metrics = run_epoch(
                model,
                train_loader,
                device,
                optimizer=optimizer,
                scaler=scaler,
                amp=bool(args.amp and device.type == "cuda"),
                point_loss_name=args.point_loss,
                smooth_l1_beta=args.smooth_l1_beta,
                rank_weight=args.rank_weight,
                rank_margin=args.rank_margin,
                rank_pairs=args.rank_pairs,
            )
            if distributed_run:
                distributed_barrier(device, local_rank)
            if main_process:
                with torch.no_grad():
                    validation_metrics = run_epoch(
                        model_for_io,
                        validation_loader,
                        device,
                        optimizer=None,
                        scaler=scaler,
                        amp=False,
                        point_loss_name=args.point_loss,
                        smooth_l1_beta=args.smooth_l1_beta,
                        rank_weight=args.rank_weight,
                        rank_margin=args.rank_margin,
                        rank_pairs=args.rank_pairs,
                    )
                validation_loss = float(validation_metrics["loss"])
            else:
                validation_metrics = None
                validation_loss = 0.0
            if distributed_run:
                loss_tensor = torch.tensor(
                    [validation_loss], dtype=torch.float64, device=device
                )
                distributed.broadcast(loss_tensor, src=0)
                validation_loss = float(loss_tensor.item())
            scheduler.step(validation_loss)
            stop_training = False
            if main_process:
                assert validation_metrics is not None
                record = {
                    "epoch": epoch,
                    "learning_rate": optimizer.param_groups[0]["lr"],
                    "train": train_metrics,
                    "validation": validation_metrics,
                }
                history.append(record)
                print(json.dumps(record, ensure_ascii=False), flush=True)
                if validation_loss < best_value:
                    best_value = validation_loss
                    best_epoch = epoch
                    stale_epochs = 0
                    torch.save(
                        {
                            "epoch": epoch,
                            "model_state_dict": model_for_io.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "validation_metrics": validation_metrics,
                            "model_config": asdict(model_for_io.config),
                            "args": _serializable_args(args),
                        },
                        args.output_dir / "best.pt",
                    )
                else:
                    stale_epochs += 1
                stop_training = stale_epochs >= args.patience
                if stop_training:
                    print(f"early stopping at epoch {epoch}, best epoch {best_epoch}")
            if distributed_run:
                stop_tensor = torch.tensor(
                    [int(stop_training)], dtype=torch.int64, device=device
                )
                distributed.broadcast(stop_tensor, src=0)
                stop_training = bool(stop_tensor.item())
                distributed_barrier(device, local_rank)
            if stop_training:
                break

        if distributed_run:
            distributed_barrier(device, local_rank)
        if main_process and test_loader is not None:
            checkpoint = _load_checkpoint(args.output_dir / "best.pt", device)
            model_for_io.load_state_dict(checkpoint["model_state_dict"])
            with torch.no_grad():
                test_metrics = run_epoch(
                    model_for_io,
                    test_loader,
                    device,
                    optimizer=None,
                    scaler=scaler,
                    amp=False,
                    point_loss_name=args.point_loss,
                    smooth_l1_beta=args.smooth_l1_beta,
                    rank_weight=args.rank_weight,
                    rank_margin=args.rank_margin,
                    rank_pairs=args.rank_pairs,
                )
            _save_json(args.output_dir / "history.json", history)
            _save_json(args.output_dir / "test_metrics.json", test_metrics)
            print(
                json.dumps(
                    {"best_epoch": best_epoch, "test": test_metrics},
                    ensure_ascii=False,
                    indent=2,
                )
            )
        elif main_process:
            _save_json(args.output_dir / "history.json", history)
            print(
                json.dumps(
                    {
                        "best_epoch": best_epoch,
                        "validation": "saved in history.json",
                        "closed_loop_test": "run separately on complete pushing tasks",
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
    finally:
        cleanup_distributed(distributed_run)


if __name__ == "__main__":
    main()
