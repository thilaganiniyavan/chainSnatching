"""Tests for leak-free ST-GCN cross-validation plumbing."""

import json
import os

import numpy as np
import pytest

from src.evaluation.stgcn_folds import FoldMap, make_folds
from train.train_stgcn import video_level_split

ROOT = "Snatch 1.0/Chain Snatching Videos"
VIDEOS = [f"{ROOT}/Snatch Theft/{i}.mp4" for i in range(34)] + [f"{ROOT}/Normal/s_{i}.avi" for i in range(7)]


def test_every_video_in_exactly_one_fold_and_folds_are_stratified():
    folds = make_folds(VIDEOS, k=5, seed=42)
    assert set(folds) == {os.path.basename(v) for v in VIDEOS}
    for k in range(5):
        members = [n for n, f in folds.items() if f == k]
        assert any(n.startswith("s_") for n in members), f"fold {k} has no normal video"
        assert any(n.endswith(".mp4") for n in members), f"fold {k} has no snatch video"
    assert make_folds(VIDEOS, k=5, seed=42) == folds  # seeded / reproducible


def test_video_level_split_never_shares_a_video():
    videos = np.array(["a.mp4"] * 5 + ["b.mp4"] * 5 + ["s_1.avi"] * 5 + ["s_2.avi"] * 5)
    labels = {"a.mp4": 1, "b.mp4": 1, "s_1.avi": 0, "s_2.avi": 0}
    tr, va = video_level_split(videos, labels, val_fraction=0.5, seed=0)
    assert set(videos[tr]).isdisjoint(set(videos[va]))
    assert len(tr) + len(va) == len(videos)


def test_fold_map_returns_checkpoint_trained_without_the_video(tmp_path):
    folds = {"1.mp4": 0, "s_11.avi": 1}
    ckpts = {}
    for k in (0, 1):
        p = tmp_path / f"fold{k}.pth"
        p.write_bytes(b"x")
        ckpts[str(k)] = str(p)
    path = tmp_path / "folds.json"
    path.write_text(json.dumps({"k": 2, "seed": 1, "folds": folds, "checkpoints": ckpts}))

    fm = FoldMap(str(path))
    assert fm.checkpoint_for(f"{ROOT}/Snatch Theft/1.mp4") == ckpts["0"]
    assert fm.checkpoint_for("s_11.avi") == ckpts["1"]
    with pytest.raises(KeyError):
        fm.checkpoint_for("new_video.mp4")  # no leak-free model -> must not guess


def test_explicit_missing_checkpoint_raises_instead_of_falling_back():
    from src.action.stgcn_recognizer import STGCNRecognizer
    with pytest.raises(FileNotFoundError):
        STGCNRecognizer(weights_path="models/stgcn_cv/does_not_exist.pth")


def test_research_engine_refuses_leaked_stgcn(tmp_path):
    from src.evaluation.research_ablation_engine import ResearchAblationEngine
    engine = ResearchAblationEngine(output_dir=str(tmp_path / "out"))
    vids = [f"{ROOT}/Snatch Theft/1.mp4", f"{ROOT}/Normal/s_11.avi"]
    with pytest.raises(RuntimeError, match="fold map"):
        engine.run_live_experiments(video_paths=vids, stgcn_fold_map=str(tmp_path / "missing.json"), run_ablations=False)
