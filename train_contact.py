"""Train and evaluate the Flow → Contact model on NPZ samples.

Example:

    python train_contact.py \
        --data-dir train \
        --output-dir checkpoints/flow_contact \
        --epochs 200 \
        --batch-size 32 \
        --device cuda

The data reader and model are intentionally independent of the downstream
Action generator. This script only learns the per-boundary-point Contact
score defined by ``data_format.md``.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random
from contextlib import nullcontext
from typing import Any, Iterable

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Subset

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
) -> tuple[DataLoader, DataLoader, DataLoader]:
    common = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "collate_fn": collate_contact_samples_torch,
        "pin_memory": torch.cuda.is_available(),
    }
    if num_workers > 0:
        common["persistent_workers"] = True
    train_loader = DataLoader(
        Subset(dataset, train_indices),
        shuffle=True,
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
    *,
    pair_count: int,
    margin: float,
) -> Tensor:
    """Compare point pairs within each sample.

    Pairs with nearly equal target scores are ignored. The loss uses raw model
    logits or scores because only their relative order is relevant here.
    """

    batch_size, point_count = targets.shape
    if pair_count <= 0:
        return predictions.new_zeros(())

    left = torch.randint(
        point_count,
        (batch_size, pair_count),
        device=targets.device,
    )
    right = torch.randint(
        point_count,
        (batch_size, pair_count),
        device=targets.device,
    )
    batch_indices = torch.arange(batch_size, device=targets.device).unsqueeze(1)
    target_difference = (
        targets[batch_indices, left] - targets[batch_indices, right]
    )
    valid = target_difference.abs() > margin
    if not bool(valid.any()):
        return predictions.new_zeros(())

    prediction_difference = (
        predictions[batch_indices, left]
        - predictions[batch_indices, right]
    )
    direction = target_difference.sign()
    pair_loss = torch.nn.functional.softplus(
        -direction * prediction_difference
    )
    weights = target_difference.abs().detach()
    return (pair_loss[valid] * weights[valid]).sum() / weights[valid].sum().clamp_min(1e-6)


def score_loss(
    outputs: dict[str, Tensor],
    targets: Tensor,
    *,
    loss_name: str,
    smooth_l1_beta: float,
    rank_weight: float,
    rank_margin: float,
    rank_pairs: int,
) -> tuple[Tensor, dict[str, float]]:
    predicted_scores = outputs["contact_score"]
    logits = outputs["contact_logits"]
    if loss_name == "smooth_l1":
        point_loss = torch.nn.functional.smooth_l1_loss(
            predicted_scores,
            targets,
            beta=smooth_l1_beta,
        )
    elif loss_name == "mse":
        point_loss = torch.nn.functional.mse_loss(predicted_scores, targets)
    elif loss_name == "bce":
        point_loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits,
            targets,
        )
    else:
        raise ValueError(f"Unknown loss {loss_name}")

    ranking_loss = pairwise_ranking_loss(
        logits,
        targets,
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
    ks: Iterable[int] = (1, 5, 10),
) -> dict[str, float]:
    predictions = np.asarray(predictions, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    metrics: dict[str, float] = {
        "score_mae": float(np.abs(predictions - targets).mean()),
        "score_rmse": float(np.sqrt(np.square(predictions - targets).mean())),
    }

    prediction_order = np.argsort(-predictions, axis=1)
    target_order = np.argsort(-targets, axis=1)
    for k in ks:
        k = min(int(k), predictions.shape[1])
        predicted_top = prediction_order[:, :k]
        target_top = target_order[:, :k]
        overlap = np.array(
            [
                len(set(predicted_top[row]) & set(target_top[row])) / k
                for row in range(predictions.shape[0])
            ]
        )
        selected_values = np.take_along_axis(
            targets,
            predicted_top,
            axis=1,
        ).mean(axis=1)
        oracle_values = np.take_along_axis(
            targets,
            target_top,
            axis=1,
        ).mean(axis=1)
        metrics[f"top{k}_overlap"] = float(overlap.mean())
        metrics[f"top{k}_score"] = float(selected_values.mean())
        metrics[f"top{k}_oracle_score"] = float(oracle_values.mean())

    prediction_ranks = _rank_rows(predictions)
    target_ranks = _rank_rows(targets)
    rank_centered_prediction = prediction_ranks - prediction_ranks.mean(axis=1, keepdims=True)
    rank_centered_target = target_ranks - target_ranks.mean(axis=1, keepdims=True)
    numerator = (rank_centered_prediction * rank_centered_target).sum(axis=1)
    denominator = np.sqrt(
        np.square(rank_centered_prediction).sum(axis=1)
        * np.square(rank_centered_target).sum(axis=1)
    )
    valid = denominator > 1e-12
    spearman = np.zeros_like(numerator)
    spearman[valid] = numerator[valid] / denominator[valid]
    metrics["spearman"] = float(spearman[valid].mean()) if valid.any() else 0.0

    top1 = prediction_order[:, :1]
    top1_values = np.take_along_axis(targets, top1, axis=1).squeeze(1)
    metrics["top1_regret"] = float(targets.max(axis=1).mean() - top1_values.mean())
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
    point_losses: list[float] = []
    ranking_losses: list[float] = []
    total_losses: list[float] = []

    for batch in loader:
        points = batch["points_local"].to(device, non_blocking=True)
        normals = batch["normals_local"].to(device, non_blocking=True)
        flow = batch["flow_ref"].to(device, non_blocking=True)
        target = batch["contact_score"].to(device, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        autocast_enabled = bool(args.amp and device.type == "cuda")
        with autocast_context(device, autocast_enabled):
            outputs = model(points, normals, flow)
            loss, loss_parts = score_loss(
                outputs,
                target,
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

    prediction_array = np.concatenate(predictions, axis=0)
    target_array = np.concatenate(targets, axis=0)
    metrics = ranking_metrics(prediction_array, target_array)
    metrics.update(
        {
            "loss": float(np.mean(total_losses)),
            "point_loss": float(np.mean(point_losses)),
            "ranking_loss": float(np.mean(ranking_losses)),
        }
    )
    return metrics


def save_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n"
    )


def serializable_args(args: argparse.Namespace) -> dict[str, Any]:
    return {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }


def make_model() -> FlowContactModel:
    return FlowContactModel(FlowContactModelConfig())


def main() -> None:
    args = parse_args()
    if args.epochs <= 0 or args.batch_size <= 0:
        raise ValueError("epochs and batch_size must be positive")
    set_seed(args.seed)
    device = choose_device(args.device)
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
    )

    model = make_model().to(device)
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
    save_json(args.output_dir / "split.json", split_info)
    saved_args = serializable_args(args)
    save_json(args.output_dir / "args.json", saved_args)
    save_json(
        args.output_dir / "model_config.json",
        asdict(model.config),
    )

    if args.checkpoint is not None:
        checkpoint = load_checkpoint(args.checkpoint, device)
        model.load_state_dict(checkpoint["model_state_dict"])
        with torch.no_grad():
            test_metrics = run_epoch(
                model,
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
        train_metrics = run_epoch(
            model,
            train_loader,
            device,
            optimizer=optimizer,
            scaler=scaler,
            args=args,
        )
        with torch.no_grad():
            val_metrics = run_epoch(
                model,
                val_loader,
                device,
                optimizer=None,
                scaler=scaler,
                args=args,
            )
        scheduler.step(val_metrics["loss"])
        record = {
            "epoch": epoch,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "train": train_metrics,
            "validation": val_metrics,
        }
        history.append(record)
        print(json.dumps(record, ensure_ascii=False))

        if val_metrics["loss"] < best_value:
            best_value = val_metrics["loss"]
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "validation_metrics": val_metrics,
                    "model_config": asdict(model.config),
                    "args": saved_args,
                },
                args.output_dir / "best.pt",
            )
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= args.patience:
            print(f"early stopping at epoch {epoch}, best epoch {best_epoch}")
            break

    checkpoint = load_checkpoint(args.output_dir / "best.pt", device)
    model.load_state_dict(checkpoint["model_state_dict"])
    with torch.no_grad():
        test_metrics = run_epoch(
            model,
            test_loader,
            device,
            optimizer=None,
            scaler=scaler,
            args=args,
        )
    save_json(args.output_dir / "history.json", history)
    save_json(args.output_dir / "test_metrics.json", test_metrics)
    print(json.dumps({"best_epoch": best_epoch, "test": test_metrics}, indent=2))


if __name__ == "__main__":
    main()
