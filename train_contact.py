"""Train and evaluate the masked Flow → Contact model on NPZ samples.

Example:

    python train_contact.py \
        --data-dir train \
        --output-dir checkpoints/flow_contact \
        --epochs 200 \
        --batch-size 32 \
        --device cuda

Multi-GPU example, where ``--batch-size`` is per GPU:

    CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun \
        --standalone --nproc_per_node=4 train_contact.py \
        --data-dir train \
        --output-dir checkpoints/flow_contact_ddp \
        --epochs 200 \
        --batch-size 8 \
        --device cuda \
        --amp

The data reader and model are intentionally independent of the downstream
Action generator. This script only learns the per-candidate Contact score
defined by ``data_format.md``. Padding candidates are excluded with
``candidate_mask``. ``torchrun`` automatically enables DistributedDataParallel
when ``WORLD_SIZE`` is greater than one.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import random
from contextlib import nullcontext
from typing import Any, Iterable

import numpy as np
import torch
import torch.distributed as distributed
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler

from contact_dataset import ContactNPZDataset, collate_contact_samples_torch
from models import FlowContactModel, FlowContactModelConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("train"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("checkpoints/flow_contact"),
    )
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--base-point-count", type=int, default=256)
    parser.add_argument("--local-width", type=int, default=96)
    parser.add_argument("--hidden-width", type=int, default=192)
    parser.add_argument("--transformer-layers", type=int, default=4)
    parser.add_argument("--attention-heads", type=int, default=6)
    parser.add_argument("--feed-forward-width", type=int, default=384)
    parser.add_argument("--knn-neighbors", type=int, default=12)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    parser.add_argument("--amp", action="store_true")
    parser.add_argument(
        "--loss",
        choices=("smooth_l1", "mse", "bce"),
        default="smooth_l1",
        help="pointwise score loss applied to contact_score",
    )
    parser.add_argument(
        "--smooth-l1-beta",
        type=float,
        default=0.05,
    )
    parser.add_argument(
        "--rank-weight",
        type=float,
        default=0.0,
        help="optional pairwise ranking loss weight",
    )
    parser.add_argument(
        "--rank-margin",
        type=float,
        default=0.05,
    )
    parser.add_argument(
        "--rank-pairs",
        type=int,
        default=1024,
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="evaluate a checkpoint instead of training",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested but CUDA is unavailable")
    return torch.device(requested)


def initialize_distributed(
    requested: str,
) -> tuple[torch.device, int, int, int, bool]:
    """Initialize optional torchrun state and return device metadata."""

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed_run = world_size > 1
    if not distributed_run:
        return choose_device(requested), 0, 0, 1, False

    if not distributed.is_available():
        raise RuntimeError("DDP was requested but torch.distributed is unavailable")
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


def make_grad_scaler(enabled: bool) -> Any:
    """Create a CUDA GradScaler across supported PyTorch API versions."""

    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def autocast_context(device: torch.device, enabled: bool) -> Any:
    if not enabled or device.type != "cuda":
        return nullcontext()
    if hasattr(torch, "amp"):
        return torch.amp.autocast(device_type="cuda", enabled=True)
    return torch.cuda.amp.autocast(enabled=True)


def load_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    """Load a checkpoint saved by this script."""

    try:
        return torch.load(path, map_location=device, weights_only=True)
    except (TypeError, RuntimeError):
        return torch.load(path, map_location=device)


def split_indices(
    sample_count: int,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> tuple[list[int], list[int], list[int]]:
    if sample_count < 3:
        raise ValueError("At least three samples are required for a split")
    if val_ratio < 0 or test_ratio < 0 or val_ratio + test_ratio >= 1:
        raise ValueError("val_ratio and test_ratio must sum to less than one")

    indices = np.arange(sample_count)
    np.random.default_rng(seed).shuffle(indices)
    test_count = max(1, int(round(sample_count * test_ratio)))
    val_count = max(1, int(round(sample_count * val_ratio)))
    test_indices = indices[:test_count]
    val_indices = indices[test_count : test_count + val_count]
    train_indices = indices[test_count + val_count :]
    return (
        train_indices.tolist(),
        val_indices.tolist(),
        test_indices.tolist(),
    )


def build_loaders(
    dataset: ContactNPZDataset,
    train_indices: list[int],
    val_indices: list[int],
    test_indices: list[int],
    *,
    batch_size: int,
    num_workers: int,
    distributed_run: bool = False,
    rank: int = 0,
    world_size: int = 1,
    seed: int = 0,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    common = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "collate_fn": collate_contact_samples_torch,
        "pin_memory": torch.cuda.is_available(),
    }
    if num_workers > 0:
        common["persistent_workers"] = True
    train_subset = Subset(dataset, train_indices)
    train_sampler = (
        DistributedSampler(
            train_subset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=seed,
        )
        if distributed_run
        else None
    )
    train_loader = DataLoader(
        train_subset,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        **common,
    )
    val_loader = DataLoader(
        Subset(dataset, val_indices),
        shuffle=False,
        **common,
    )
    test_loader = DataLoader(
        Subset(dataset, test_indices),
        shuffle=False,
        **common,
    )
    return train_loader, val_loader, test_loader


def pairwise_ranking_loss(
    predictions: Tensor,
    targets: Tensor,
    valid_mask: Tensor,
    *,
    pair_count: int,
    margin: float,
) -> Tensor:
    """Compare point pairs within each sample.

    Pairs with nearly equal target scores are ignored. The loss uses raw model
    logits or scores because only their relative order is relevant here.
    """

    batch_size, _ = targets.shape
    if pair_count <= 0:
        return predictions.new_zeros(())

    losses: list[Tensor] = []
    weights: list[Tensor] = []
    for batch_index in range(batch_size):
        valid_indices = torch.where(valid_mask[batch_index])[0]
        if valid_indices.numel() < 2:
            continue
        left = valid_indices[
            torch.randint(
                valid_indices.numel(),
                (pair_count,),
                device=targets.device,
            )
        ]
        right = valid_indices[
            torch.randint(
                valid_indices.numel(),
                (pair_count,),
                device=targets.device,
            )
        ]
        target_difference = targets[batch_index, left] - targets[batch_index, right]
        valid_pair = target_difference.abs() > margin
        if not bool(valid_pair.any()):
            continue
        prediction_difference = (
            predictions[batch_index, left]
            - predictions[batch_index, right]
        )
        direction = target_difference.sign()
        pair_loss = torch.nn.functional.softplus(
            -direction * prediction_difference
        )
        pair_weights = target_difference.abs().detach()
        losses.append(pair_loss[valid_pair])
        weights.append(pair_weights[valid_pair])

    if not losses:
        return predictions.new_zeros(())
    loss_values = torch.cat(losses)
    weight_values = torch.cat(weights)
    return (loss_values * weight_values).sum() / weight_values.sum().clamp_min(1e-6)


def score_loss(
    outputs: dict[str, Tensor],
    targets: Tensor,
    valid_mask: Tensor,
    *,
    loss_name: str,
    smooth_l1_beta: float,
    rank_weight: float,
    rank_margin: float,
    rank_pairs: int,
) -> tuple[Tensor, dict[str, float]]:
    predicted_scores = outputs["contact_score"]
    logits = outputs["contact_logits"]
    valid_mask = valid_mask.bool()
    if loss_name == "smooth_l1":
        point_losses = torch.nn.functional.smooth_l1_loss(
            predicted_scores,
            targets,
            beta=smooth_l1_beta,
            reduction="none",
        )
    elif loss_name == "mse":
        point_losses = torch.nn.functional.mse_loss(
            predicted_scores,
            targets,
            reduction="none",
        )
    elif loss_name == "bce":
        point_losses = torch.nn.functional.binary_cross_entropy_with_logits(
            logits,
            targets,
            reduction="none",
        )
    else:
        raise ValueError(f"Unknown loss {loss_name}")

    if bool(valid_mask.any()):
        point_loss = point_losses[valid_mask].mean()
    else:
        point_loss = point_losses.new_zeros(())

    ranking_loss = pairwise_ranking_loss(
        logits,
        targets,
        valid_mask,
        pair_count=rank_pairs,
        margin=rank_margin,
    )
    total = point_loss + rank_weight * ranking_loss
    return total, {
        "point_loss": float(point_loss.detach()),
        "ranking_loss": float(ranking_loss.detach()),
    }


def _rank_rows(values: np.ndarray) -> np.ndarray:
    """Return simple ranks for metric computation."""

    return np.argsort(np.argsort(values, axis=1), axis=1).astype(np.float64)


def ranking_metrics(
    predictions: np.ndarray,
    targets: np.ndarray,
    valid_mask: np.ndarray,
    ks: Iterable[int] = (1, 5, 10),
) -> dict[str, float]:
    predictions = np.asarray(predictions, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    valid_mask = np.asarray(valid_mask, dtype=bool)
    if predictions.shape != targets.shape or predictions.shape != valid_mask.shape:
        raise ValueError("predictions, targets, and valid_mask must have the same shape")
    valid_errors = np.abs(predictions - targets)[valid_mask]
    valid_squared_errors = np.square(predictions - targets)[valid_mask]
    metrics: dict[str, float] = {
        "score_mae": float(valid_errors.mean()) if valid_errors.size else 0.0,
        "score_rmse": float(np.sqrt(valid_squared_errors.mean()))
        if valid_squared_errors.size
        else 0.0,
    }

    for k in ks:
        requested_k = int(k)
        overlap_values: list[float] = []
        selected_values: list[float] = []
        oracle_values: list[float] = []
        for row in range(predictions.shape[0]):
            indices = np.flatnonzero(valid_mask[row])
            if indices.size == 0:
                continue
            row_k = min(requested_k, indices.size)
            predicted_order = indices[np.argsort(-predictions[row, indices])]
            target_order = indices[np.argsort(-targets[row, indices])]
            predicted_top = predicted_order[:row_k]
            target_top = target_order[:row_k]
            overlap_values.append(
                len(set(predicted_top) & set(target_top)) / row_k
            )
            selected_values.append(float(targets[row, predicted_top].mean()))
            oracle_values.append(float(targets[row, target_top].mean()))
        metrics[f"top{requested_k}_overlap"] = (
            float(np.mean(overlap_values)) if overlap_values else 0.0
        )
        metrics[f"top{requested_k}_score"] = (
            float(np.mean(selected_values)) if selected_values else 0.0
        )
        metrics[f"top{requested_k}_oracle_score"] = (
            float(np.mean(oracle_values)) if oracle_values else 0.0
        )

    spearman_values: list[float] = []
    regrets: list[float] = []
    for row in range(predictions.shape[0]):
        indices = np.flatnonzero(valid_mask[row])
        if indices.size == 0:
            continue
        row_predictions = predictions[row, indices]
        row_targets = targets[row, indices]
        prediction_ranks = np.argsort(np.argsort(-row_predictions)).astype(np.float64)
        target_ranks = np.argsort(np.argsort(-row_targets)).astype(np.float64)
        centered_prediction = prediction_ranks - prediction_ranks.mean()
        centered_target = target_ranks - target_ranks.mean()
        denominator = np.sqrt(
            np.square(centered_prediction).sum()
            * np.square(centered_target).sum()
        )
        if denominator > 1e-12:
            spearman_values.append(
                float((centered_prediction * centered_target).sum() / denominator)
            )
        predicted_best = int(np.argmax(row_predictions))
        regrets.append(float(row_targets.max() - row_targets[predicted_best]))
    metrics["spearman"] = float(np.mean(spearman_values)) if spearman_values else 0.0
    metrics["top1_regret"] = float(np.mean(regrets)) if regrets else 0.0
    return metrics


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    scaler: torch.cuda.amp.GradScaler,
    args: argparse.Namespace,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    valid_masks: list[np.ndarray] = []
    point_losses: list[float] = []
    ranking_losses: list[float] = []
    total_losses: list[float] = []

    for batch in loader:
        points = batch["points_local"].to(device, non_blocking=True)
        normals = batch["normals_local"].to(device, non_blocking=True)
        flow = batch["flow_ref"].to(device, non_blocking=True)
        target = batch["contact_score"].to(device, non_blocking=True)
        candidate_mask = batch["candidate_mask"].to(device, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        autocast_enabled = bool(args.amp and device.type == "cuda")
        with autocast_context(device, autocast_enabled):
            outputs = model(
                points,
                normals,
                flow,
                point_mask=candidate_mask,
            )
            loss, loss_parts = score_loss(
                outputs,
                target,
                candidate_mask,
                loss_name=args.loss,
                smooth_l1_beta=args.smooth_l1_beta,
                rank_weight=args.rank_weight,
                rank_margin=args.rank_margin,
                rank_pairs=args.rank_pairs,
            )

        if training:
            if autocast_enabled:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

        total_losses.append(float(loss.detach().cpu()))
        point_losses.append(loss_parts["point_loss"])
        ranking_losses.append(loss_parts["ranking_loss"])
        predictions.append(outputs["contact_score"].detach().cpu().numpy())
        targets.append(target.detach().cpu().numpy())
        valid_masks.append(candidate_mask.detach().cpu().numpy())

    prediction_array = np.concatenate(predictions, axis=0)
    target_array = np.concatenate(targets, axis=0)
    valid_mask_array = np.concatenate(valid_masks, axis=0)
    metrics = ranking_metrics(
        prediction_array,
        target_array,
        valid_mask_array,
    )
    metrics.update(
        {
            "loss": float(np.mean(total_losses)),
            "point_loss": float(np.mean(point_losses)),
            "ranking_loss": float(np.mean(ranking_losses)),
        }
    )
    return metrics


def aggregate_distributed_metrics(
    metrics: dict[str, float],
    world_size: int,
    rank: int,
) -> dict[str, float]:
    """Average scalar epoch metrics across DDP workers on rank 0."""

    if world_size <= 1:
        return metrics
    gathered: list[dict[str, float] | None] = [None] * world_size
    distributed.all_gather_object(gathered, metrics)
    if rank != 0:
        return metrics
    keys = metrics.keys()
    return {
        key: float(np.mean([float(item[key]) for item in gathered if item is not None]))
        for key in keys
    }


def broadcast_float(value: float, device: torch.device, src: int = 0) -> float:
    tensor = torch.tensor([value], dtype=torch.float64, device=device)
    distributed.broadcast(tensor, src=src)
    return float(tensor.item())


def save_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n"
    )


def serializable_args(args: argparse.Namespace) -> dict[str, Any]:
    return {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }


def make_model(
    point_count: int,
    args: argparse.Namespace,
) -> FlowContactModel:
    config = FlowContactModelConfig(
        point_count=point_count,
        base_point_count=args.base_point_count,
        local_width=args.local_width,
        hidden_width=args.hidden_width,
        transformer_layers=args.transformer_layers,
        attention_heads=args.attention_heads,
        feed_forward_width=args.feed_forward_width,
        knn_neighbors=args.knn_neighbors,
        dropout=args.dropout,
    )
    return FlowContactModel(config)


def main() -> None:
    args = parse_args()
    if args.epochs <= 0 or args.batch_size <= 0:
        raise ValueError("epochs and batch_size must be positive")
    device, rank, local_rank, world_size, distributed_run = initialize_distributed(
        args.device
    )
    main_process = rank == 0
    try:
        set_seed(args.seed)
        args.output_dir.mkdir(parents=True, exist_ok=True)

        dataset = ContactNPZDataset(args.data_dir)
        train_indices, val_indices, test_indices = split_indices(
            len(dataset),
            args.val_ratio,
            args.test_ratio,
            args.seed,
        )
        train_loader, val_loader, test_loader = build_loaders(
            dataset,
            train_indices,
            val_indices,
            test_indices,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            distributed_run=distributed_run,
            rank=rank,
            world_size=world_size,
            seed=args.seed,
        )

        model = make_model(dataset.point_count, args).to(device)
        if distributed_run:
            model = DistributedDataParallel(
                model,
                device_ids=[local_rank] if device.type == "cuda" else None,
                output_device=local_rank if device.type == "cuda" else None,
            )
        model_for_io = model.module if distributed_run else model
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=10,
            min_lr=1e-6,
        )
        scaler = make_grad_scaler(bool(args.amp and device.type == "cuda"))

        split_info = {
            "train": train_indices,
            "validation": val_indices,
            "test": test_indices,
            "sample_ids": dataset.sample_ids(),
        }
        saved_args = serializable_args(args)
        if main_process:
            save_json(args.output_dir / "split.json", split_info)
            save_json(args.output_dir / "args.json", saved_args)
            save_json(
                args.output_dir / "model_config.json",
                asdict(model_for_io.config),
            )

        if args.checkpoint is not None:
            if distributed_run:
                raise ValueError(
                    "--checkpoint evaluation should be run without torchrun"
                )
            checkpoint = load_checkpoint(args.checkpoint, device)
            model_for_io.load_state_dict(checkpoint["model_state_dict"])
            with torch.no_grad():
                test_metrics = run_epoch(
                    model_for_io,
                    test_loader,
                    device,
                    optimizer=None,
                    scaler=scaler,
                    args=args,
                )
            print(json.dumps({"test": test_metrics}, indent=2))
            save_json(args.output_dir / "test_metrics.json", test_metrics)
            return

        best_value = float("inf")
        best_epoch = -1
        epochs_without_improvement = 0
        history: list[dict[str, Any]] = []

        for epoch in range(1, args.epochs + 1):
            if isinstance(train_loader.sampler, DistributedSampler):
                train_loader.sampler.set_epoch(epoch)
            train_metrics_local = run_epoch(
                model,
                train_loader,
                device,
                optimizer=optimizer,
                scaler=scaler,
                args=args,
            )
            train_metrics = aggregate_distributed_metrics(
                train_metrics_local,
                world_size,
                rank,
            )
            if distributed_run:
                distributed.barrier()

            if main_process:
                with torch.no_grad():
                    val_metrics = run_epoch(
                        model_for_io,
                        val_loader,
                        device,
                        optimizer=None,
                        scaler=scaler,
                        args=args,
                    )
                val_loss = val_metrics["loss"]
            else:
                val_metrics = None
                val_loss = 0.0

            if distributed_run:
                val_loss = broadcast_float(val_loss, device)
            scheduler.step(val_loss)

            stop_training = False
            if main_process:
                assert val_metrics is not None
                record = {
                    "epoch": epoch,
                    "learning_rate": optimizer.param_groups[0]["lr"],
                    "train": train_metrics,
                    "validation": val_metrics,
                }
                history.append(record)
                print(json.dumps(record, ensure_ascii=False), flush=True)

                if val_loss < best_value:
                    best_value = val_loss
                    best_epoch = epoch
                    epochs_without_improvement = 0
                    torch.save(
                        {
                            "epoch": epoch,
                            "model_state_dict": model_for_io.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "validation_metrics": val_metrics,
                            "model_config": asdict(model_for_io.config),
                            "args": saved_args,
                        },
                        args.output_dir / "best.pt",
                    )
                else:
                    epochs_without_improvement += 1
                stop_training = epochs_without_improvement >= args.patience
                if stop_training:
                    print(
                        f"early stopping at epoch {epoch}, "
                        f"best epoch {best_epoch}",
                        flush=True,
                    )

            if distributed_run:
                stop_tensor = torch.tensor(
                    [int(stop_training)],
                    dtype=torch.int64,
                    device=device,
                )
                distributed.broadcast(stop_tensor, src=0)
                stop_training = bool(stop_tensor.item())
                distributed.barrier()
            if stop_training:
                break

        if distributed_run:
            distributed.barrier()
        if main_process:
            checkpoint = load_checkpoint(args.output_dir / "best.pt", device)
            model_for_io.load_state_dict(checkpoint["model_state_dict"])
            with torch.no_grad():
                test_metrics = run_epoch(
                    model_for_io,
                    test_loader,
                    device,
                    optimizer=None,
                    scaler=scaler,
                    args=args,
                )
            save_json(args.output_dir / "history.json", history)
            save_json(args.output_dir / "test_metrics.json", test_metrics)
            print(
                json.dumps(
                    {"best_epoch": best_epoch, "test": test_metrics},
                    indent=2,
                )
            )
        if distributed_run:
            distributed.barrier()
    finally:
        cleanup_distributed(distributed_run)


if __name__ == "__main__":
    main()
