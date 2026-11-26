"""Video-level cross-validation folds for the ST-GCN action model.

The ST-GCN is trained on skeleton windows extracted from the dataset videos,
with labels that depend on each video's snatch/normal folder. Evaluating a video
with a model that saw that video during training leaks the answer. This module
assigns every labelled video to exactly one of ``k`` folds; the fold-``i``
model is trained only on videos outside fold ``i`` and is the only model used
to score fold-``i`` videos.

The fold map file (``models/stgcn_cv/folds.json``) looks like::

    {"k": 5, "seed": 42, "dataset": "data/skeleton_dataset.npz",
     "folds": {"1.mp4": 0, "s_11.avi": 3, ...},
     "checkpoints": {"0": "models/stgcn_cv/fold0.pth", ...}}
"""

from __future__ import annotations

import json
import os
import random
from typing import Iterable

from src.evaluation.dataset_labels import is_incident_video

DEFAULT_FOLD_MAP = os.path.join("models", "stgcn_cv", "folds.json")


def make_folds(video_paths: Iterable[str], k: int = 5, seed: int = 42) -> dict[str, int]:
    """Assign each labelled video to one of ``k`` folds, stratified by class.

    Positives and negatives are shuffled separately (seeded) and dealt
    round-robin, so every fold gets a share of both classes. Keys are video
    basenames, which must be unique across the dataset.
    """
    paths = sorted(video_paths)
    names = [os.path.basename(p) for p in paths]
    if len(set(names)) != len(names):
        raise ValueError("Video basenames must be unique to build folds by name.")
    rng = random.Random(seed)
    folds: dict[str, int] = {}
    offset = 0
    for cls in (1, 0):
        group = [os.path.basename(p) for p in paths if int(is_incident_video(p)) == cls]
        rng.shuffle(group)
        for i, name in enumerate(group):
            folds[name] = (i + offset) % k
        offset += len(group)  # continue dealing so small classes don't all start at fold 0
    return folds


class FoldMap:
    """Load a fold map and resolve the leak-free checkpoint for a video."""

    def __init__(self, path: str = DEFAULT_FOLD_MAP) -> None:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.path = path
        self.k = int(data["k"])
        self.seed = data.get("seed")
        self.folds: dict[str, int] = {name: int(fold) for name, fold in data["folds"].items()}
        base = os.path.dirname(os.path.abspath(path))
        self.checkpoints: dict[int, str] = {}
        for fold, ckpt in data["checkpoints"].items():
            # Checkpoint paths are stored relative to the project root or absolute.
            resolved = ckpt if os.path.isabs(ckpt) else os.path.abspath(ckpt)
            if not os.path.exists(resolved):
                resolved = os.path.join(base, os.path.basename(ckpt))
            self.checkpoints[int(fold)] = resolved

    def checkpoint_for(self, video_name: str) -> str:
        """Checkpoint of the model that was trained WITHOUT ``video_name``."""
        name = os.path.basename(video_name)
        if name not in self.folds:
            raise KeyError(
                f"'{name}' is not in the ST-GCN fold map {self.path}; no leak-free model exists for it. "
                "Re-run train/train_stgcn_cv.py after changing the dataset."
            )
        return self.checkpoints[self.folds[name]]
