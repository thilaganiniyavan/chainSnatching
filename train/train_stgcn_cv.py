"""Video-level k-fold cross-validation training for the ST-GCN action model.

For each fold i, trains an ST-GCN only on skeleton windows from videos OUTSIDE
fold i (model selection uses a further video-level validation split of those
training videos). During evaluation, every video is scored only by the model
of its own fold, which never saw it. This removes the train/test leakage of the
single checkpoint that was trained on every evaluated video.

Usage:
    python train/extract_skeleton_dataset.py          # must store per-sample 'video'
    python train/train_stgcn_cv.py --folds 5

Writes models/stgcn_cv/fold{i}.pth and models/stgcn_cv/folds.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.evaluation.dataset_labels import is_incident_video
from src.evaluation.research_live_evaluator import discover_snatch_videos
from src.evaluation.stgcn_folds import make_folds
from train.train_stgcn import train_model, video_level_split


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def main() -> None:
    parser = argparse.ArgumentParser(description="Video-level k-fold ST-GCN training")
    parser.add_argument("--data", default="data/skeleton_dataset.npz")
    parser.add_argument("--out-dir", default=os.path.join("models", "stgcn_cv"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--val-fraction", type=float, default=0.2, help="Fraction of TRAINING videos used for model selection")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw = np.load(args.data, allow_pickle=True)
    if "video" not in raw.files:
        sys.exit("Dataset has no per-sample 'video' field. Re-run train/extract_skeleton_dataset.py first.")
    sample_videos = np.array([str(v) for v in raw["video"]])

    # Folds are built over ALL labelled dataset videos (not just those that
    # yielded skeleton windows), so every evaluated video has a fold model.
    videos = discover_snatch_videos()
    folds = make_folds(videos, k=args.folds, seed=args.seed)
    labels = {os.path.basename(v): int(is_incident_video(v)) for v in videos}

    unknown = sorted(set(sample_videos) - set(folds))
    if unknown:
        sys.exit(f"Dataset contains windows from videos not in the current dataset: {unknown}. Re-extract skeletons.")

    os.makedirs(args.out_dir, exist_ok=True)
    print("=" * 80)
    print(f" ST-GCN {args.folds}-FOLD VIDEO-LEVEL CROSS-VALIDATION ({len(folds)} videos, {len(sample_videos)} windows)")
    print("=" * 80)

    checkpoints: dict[str, str] = {}
    summaries = []
    t0 = time.time()
    for k in range(args.folds):
        test_videos = {v for v, f in folds.items() if f == k}
        train_videos = {v: labels[v] for v, f in folds.items() if f != k}
        n_pos = sum(labels[v] for v in test_videos)
        print(f"\n--- Fold {k}: held out {len(test_videos)} videos ({n_pos} snatch / {len(test_videos) - n_pos} normal) ---")

        # Restrict to training videos, then split those by video for model selection.
        in_train = np.array([v in train_videos for v in sample_videos])
        sub_videos = sample_videos[in_train]
        sub_index = np.flatnonzero(in_train)
        tr_local, va_local = video_level_split(sub_videos, train_videos, args.val_fraction, args.seed + k)
        train_idx = sub_index[tr_local].tolist()
        val_idx = sub_index[va_local].tolist()

        leaked = set(sample_videos[train_idx + val_idx]) & test_videos
        assert not leaked, f"fold {k} leaks test videos into training: {leaked}"

        ckpt = os.path.join(args.out_dir, f"fold{k}.pth")
        summary = train_model(args.data, train_idx, val_idx, ckpt, args.epochs, args.batch_size, args.lr, args.seed + k)
        summary.update({"fold": k, "test_videos": sorted(test_videos)})
        summaries.append(summary)
        checkpoints[str(k)] = ckpt.replace("\\", "/")

    fold_map = {
        "k": args.folds,
        "seed": args.seed,
        "dataset": args.data.replace("\\", "/"),
        "dataset_sha256": file_sha256(args.data),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "folds": folds,
        "checkpoints": checkpoints,
        "training_summaries": summaries,
    }
    with open(os.path.join(args.out_dir, "folds.json"), "w", encoding="utf-8") as f:
        json.dump(fold_map, f, indent=2)

    print("\n" + "=" * 80)
    print(f" Done in {(time.time() - t0) / 60:.1f} min. Fold map: {os.path.join(args.out_dir, 'folds.json')}")
    for s in summaries:
        print(f"   fold {s['fold']}: best val acc {s['best_val_acc'] * 100:.1f}% (epoch {s['best_epoch']}, {s['n_train']} train / {s['n_val']} val windows)")
    print("=" * 80)


if __name__ == "__main__":
    main()
