"""Training Script for ST-GCN Skeleton Action Recognition Model.

Trains Spatial-Temporal Graph Convolutional Network on CCTV skeleton sequences with:
- Spatial graph convolution on normalized COCO-17 skeletal topology.
- Temporal convolution with residual connections.
- Class-weighted CrossEntropyLoss with Label Smoothing (0.1).
- CosineAnnealingWarmRestarts learning rate schedule.
- Video-level train/validation split (no window leakage).
- Reusable train_model() used by train_stgcn_cv.py for cross-validation.
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

# Ensure project root is in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.action.stgcn_recognizer import (
    STGCNModelPyTorch,
    _COCO_EDGES,
)
from src.action.base_recognizer import DEFAULT_ACTION_TAXONOMY as ACTION_TAXONOMY
from train.dataset import SkeletonActionDataset


def build_normalized_adjacency(num_joints: int = 17) -> torch.Tensor:
    """Build symmetrically normalized adjacency matrix D^(-0.5) (A + I) D^(-0.5)."""
    adj_np = np.eye(num_joints, dtype=np.float32)
    for i, j in _COCO_EDGES:
        if i < num_joints and j < num_joints:
            adj_np[i, j] = 1.0
            adj_np[j, i] = 1.0

    deg = np.sum(adj_np, axis=1)
    deg_inv = np.power(deg, -0.5, where=deg > 0)
    deg_inv[deg == 0] = 0.0
    norm_adj = np.diag(deg_inv) @ adj_np @ np.diag(deg_inv)
    return torch.tensor(norm_adj, dtype=torch.float32)


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    adj: torch.Tensor,
    device: torch.device,
) -> tuple[float, float]:
    """Execute one training epoch."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()
        logits = model(x_batch, adj)
        loss = criterion(logits, y_batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * len(y_batch)
        preds = torch.argmax(logits, dim=1)
        correct += (preds == y_batch).sum().item()
        total += len(y_batch)

    avg_loss = total_loss / max(1, total)
    acc = correct / max(1, total)
    return avg_loss, acc


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    adj: torch.Tensor,
    device: torch.device,
) -> tuple[float, float, dict[int, float]]:
    """Evaluate model performance on validation split."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    class_correct: dict[int, int] = {}
    class_total: dict[int, int] = {}

    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            logits = model(x_batch, adj)
            loss = criterion(logits, y_batch)

            total_loss += loss.item() * len(y_batch)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == y_batch).sum().item()
            total += len(y_batch)

            for p, y in zip(preds.cpu().numpy(), y_batch.cpu().numpy()):
                class_correct[y] = class_correct.get(y, 0) + int(p == y)
                class_total[y] = class_total.get(y, 0) + 1

    avg_loss = total_loss / max(1, total)
    acc = correct / max(1, total)
    per_class_acc = {c: class_correct.get(c, 0) / max(1, class_total.get(c, 1)) for c in class_total}
    return avg_loss, acc, per_class_acc


def train_model(
    data_path: str,
    train_indices: list[int],
    val_indices: list[int],
    output: str,
    epochs: int = 120,
    batch_size: int = 32,
    lr: float = 2e-3,
    seed: int = 42,
    verbose: bool = True,
) -> dict:
    """Train one ST-GCN on ``train_indices``, select the best epoch on ``val_indices``.

    Returns a summary dict (best epoch, best validation accuracy, sample counts).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    os.makedirs(os.path.dirname(output) if os.path.dirname(output) else ".", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw = np.load(data_path, allow_pickle=True)

    train_ds = SkeletonActionDataset(data_path, augment=True, indices=train_indices)
    val_ds = SkeletonActionDataset(data_path, augment=False, indices=val_indices)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    # Smoothed class weights (square-root inverse frequency) from TRAINING samples only
    y_train = raw["y"][train_indices]
    counts = np.bincount(y_train, minlength=len(ACTION_TAXONOMY))
    weights = np.where(counts > 0, 1.0 / np.power(np.maximum(counts, 1), 0.5), 0.0)
    weights = weights / (np.sum(weights) + 1e-6) * len(ACTION_TAXONOMY)
    class_weights_t = torch.tensor(weights, dtype=torch.float32).to(device)

    model = STGCNModelPyTorch(in_channels=4, num_classes=len(ACTION_TAXONOMY), num_joints=17).to(device)
    adj = build_normalized_adjacency(num_joints=17).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=30, T_mult=2, eta_min=1e-5)
    criterion = nn.CrossEntropyLoss(weight=class_weights_t, label_smoothing=0.10)

    best_val_acc, best_epoch = -1.0, 0
    start_time = time.time()
    if verbose:
        print(f" Train samples: {len(train_ds)} | Val samples: {len(val_ds)} | Device: {device}")
        print(f"{'Epoch':<8} | {'Train Loss':<11} | {'Train Acc':<10} | {'Val Loss':<10} | {'Val Acc':<10} | {'Status'}")
        print("-" * 70)

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_epoch(model, train_loader, optimizer, criterion, adj, device)
        val_loss, val_acc, _ = evaluate(model, val_loader, criterion, adj, device) if len(val_ds) else (0.0, 0.0, {})
        scheduler.step()

        is_best = val_acc > best_val_acc
        if is_best:
            best_val_acc, best_epoch = val_acc, epoch
            torch.save({
                "model_state_dict": model.state_dict(),
                "taxonomy": ACTION_TAXONOMY,
                "epoch": epoch,
                "val_acc": val_acc,
                "in_channels": 4,
                "num_joints": 17,
            }, output)
        if verbose and (epoch % 10 == 0 or epoch == 1 or is_best):
            print(f"{epoch:03d}/{epochs:03d}  | {tr_loss:<11.4f} | {tr_acc * 100:<9.1f}% | {val_loss:<10.4f} | {val_acc * 100:<9.1f}% | {'[BEST]' if is_best else ''}")

    elapsed = time.time() - start_time
    if verbose:
        print(f" Finished in {elapsed / 60:.1f} min. Best val acc {best_val_acc * 100:.2f}% (epoch {best_epoch}) -> {output}")
    return {
        "output": output,
        "best_epoch": best_epoch,
        "best_val_acc": round(float(best_val_acc), 4),
        "n_train": len(train_ds),
        "n_val": len(val_ds),
        "seconds": round(elapsed, 1),
    }


def video_level_split(videos: np.ndarray, labels_by_video: dict[str, int], val_fraction: float, seed: int) -> tuple[list[int], list[int]]:
    """Split sample indices so that each VIDEO is entirely in train or in val.

    A window-level random split puts overlapping windows of the same person
    in both sets, which makes validation accuracy meaningless.
    """
    rng = random.Random(seed)
    val_videos: set[str] = set()
    for cls in (1, 0):
        group = sorted(v for v, c in labels_by_video.items() if c == cls)
        rng.shuffle(group)
        n_val = max(1, round(len(group) * val_fraction)) if len(group) > 1 else 0
        val_videos.update(group[:n_val])
    train_idx = [i for i, v in enumerate(videos) if v not in val_videos]
    val_idx = [i for i, v in enumerate(videos) if v in val_videos]
    return train_idx, val_idx


def main():
    parser = argparse.ArgumentParser(description="Train a single ST-GCN Skeleton Action Model (video-level split)")
    parser.add_argument("--data", type=str, default="data/skeleton_dataset.npz", help="Dataset path")
    parser.add_argument("--output", type=str, default="models/stgcn_coco17.pth", help="Checkpoint output path")
    parser.add_argument("--epochs", type=int, default=120, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=2e-3, help="Initial learning rate")
    parser.add_argument("--val-fraction", type=float, default=0.2, help="Fraction of VIDEOS held out for validation")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not os.path.exists(args.data):
        print(f"Error: Dataset file not found at {args.data}. Run train/extract_skeleton_dataset.py first.")
        return
    raw = np.load(args.data, allow_pickle=True)
    if "video" not in raw.files:
        print("Error: dataset has no per-sample 'video' field, so it cannot be split by video. "
              "Re-run train/extract_skeleton_dataset.py.")
        return

    print("NOTE: this single model is trained on (most of) the dataset. Do NOT use it to evaluate "
          "detection on these videos; use train/train_stgcn_cv.py fold models instead.\n")
    videos = raw["video"]
    labels_by_video = {str(v): int(s) for v, s in zip(videos, raw["is_snatch"])}
    train_idx, val_idx = video_level_split(videos, labels_by_video, args.val_fraction, args.seed)
    train_model(args.data, train_idx, val_idx, args.output, args.epochs, args.batch_size, args.lr, args.seed)


if __name__ == "__main__":
    main()
