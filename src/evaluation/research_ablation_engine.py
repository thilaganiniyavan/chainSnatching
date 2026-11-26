"""Research Comparison & Ablation Engine — live benchmarking on Snatch 1.0.

Executes, on real videos only:
1. Configuration A (Baseline: YOLO + Tracking + spatial proximity)
2. Configuration B (+ Motion Triage)
3. Configuration C (+ Behaviour Graph)
4. Configuration D (Proposed full pipeline)
5. Single-component ablation variants of Config D

Every number in the exported CSVs, figures and report is computed from the
per-video pipeline decisions recorded in this run (or a cache produced by an
identical run). Nothing is simulated or hardcoded: if no video was evaluated,
:meth:`ResearchAblationEngine.export_all` raises instead of inventing results.

Statistics:
- Dataset-level precision / recall / F1 / accuracy / ROC-AUC with Wilson 95% CIs
- Exact McNemar test (paired, per-video correctness) of each configuration vs Config D
- Ablations are compared against Config D *on the same video subset*

Outputs:
- comparison_results.csv, ablation_results.csv, statistical_analysis.csv
- pipeline_comparison.csv, performance_summary.csv
- figures/*.png (all derived from measured data)
- reproducibility_config.json, research_results.md
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import time
from collections import defaultdict
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.evaluation.dataset_labels import filter_labelled, is_incident_video
from src.evaluation.research_live_evaluator import (
    ABLATION_SPECS,
    CONFIG_SPECS,
    POSITIVE_THRESHOLD,
    LiveResearchEvaluator,
    classification_metrics,
    discover_snatch_videos,
)
from src.evaluation.stgcn_folds import DEFAULT_FOLD_MAP


CONFIG_NAMES = [spec.name for spec in CONFIG_SPECS]
ABLATION_VARIANTS = [spec.name for spec in ABLATION_SPECS]
PROPOSED = "Config D (Proposed Framework)"
CACHE_VERSION = 2

# Per-video fields recorded for every configuration / ablation run.
ROW_FIELDS = [
    "run_name",
    "video_name",
    "ground_truth_positive",
    "predicted_positive",
    "decision_score",
    "correct",
    "evidence_completeness",
    "latency_ms",
    "fps",
    "frame_reduction_pct",
    "processed_frames",
    "total_frames",
    "elapsed_seconds",
    "ram_mb",
    "cpu_pct",
    "gpu_mb",
    "stgcn_checkpoint",
    "error",
]


# ==============================================================================
# Statistics helpers
# ==============================================================================

def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score 95% CI for a binomial proportion (robust for small n)."""
    if n <= 0:
        return 0.0, 1.0
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)


def mcnemar_exact(correct_a: list[int], correct_b: list[int]) -> dict[str, Any]:
    """Exact (binomial) McNemar test on paired per-video correctness.

    ``b`` = videos A got right and B got wrong; ``c`` = the reverse.
    Two-sided p-value = 2 * P(X <= min(b, c)), X ~ Binomial(b + c, 0.5).
    """
    b = sum(1 for x, y in zip(correct_a, correct_b) if x == 1 and y == 0)
    c = sum(1 for x, y in zip(correct_a, correct_b) if x == 0 and y == 1)
    n = b + c
    if n == 0:
        p_value = 1.0
    else:
        k = min(b, c)
        tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
        p_value = min(1.0, 2.0 * tail)
    return {"b_only_first_correct": b, "c_only_second_correct": c, "p_value": round(p_value, 6)}


def roc_points(y_true: list[int], y_score: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """Empirical ROC curve (FPR, TPR) from per-video decision scores."""
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(y_score, dtype=float)
    thresholds = np.unique(s)[::-1]
    n_pos, n_neg = max(1.0, y.sum()), max(1.0, (1 - y).sum())
    fpr, tpr = [0.0], [0.0]
    for t in thresholds:
        pred = s >= t
        tpr.append(float((pred & (y == 1)).sum() / n_pos))
        fpr.append(float((pred & (y == 0)).sum() / n_neg))
    fpr.append(1.0)
    tpr.append(1.0)
    return np.asarray(fpr), np.asarray(tpr)


def pr_points(y_true: list[int], y_score: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """Empirical precision-recall curve (recall, precision) from decision scores."""
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(y_score, dtype=float)
    n_pos = max(1.0, y.sum())
    recall, precision = [], []
    for t in np.unique(s)[::-1]:
        pred = s >= t
        tp = float((pred & (y == 1)).sum())
        recall.append(tp / n_pos)
        precision.append(tp / max(1.0, float(pred.sum())))
    return np.asarray(recall), np.asarray(precision)


def stratified_sample(videos: list[str], n: int, seed: int) -> list[str]:
    """Seeded random sample of ``n`` videos preserving the positive/negative ratio.

    Each class present gets at least one video. Selection is random (seeded),
    never by filename, so no subset can be hand-picked.
    """
    if n <= 0 or n >= len(videos):
        return list(videos)
    rng = random.Random(seed)
    pos = sorted(v for v in videos if is_incident_video(v))
    neg = sorted(v for v in videos if not is_incident_video(v))
    n_neg = round(n * len(neg) / len(videos))
    if neg:
        n_neg = min(len(neg), max(1, n_neg))
    if pos:
        n_neg = min(n_neg, n - 1)
    n_pos = min(len(pos), n - n_neg)
    return sorted(rng.sample(pos, n_pos) + rng.sample(neg, n_neg))


def _git_commit() -> str:
    """Current git commit (with '-dirty' if uncommitted changes), or 'unknown'."""
    try:
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True, text=True, timeout=10
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, timeout=10
        ).stdout.strip()
        return f"{commit}-dirty" if (commit and dirty) else (commit or "unknown")
    except Exception:
        return "unknown"


# ==============================================================================
# Engine
# ==============================================================================

class ResearchAblationEngine:
    """Run Configs A–D and ablations live, then export measured results only.

    Args:
        output_dir: Output directory path.
        seed: Random seed (used only for stratified video sub-sampling).
    """

    def __init__(self, output_dir: str = "outputs/research_experiments", seed: int = 42) -> None:
        self.output_dir = output_dir
        self.seed = seed
        self.config_results: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.ablation_results: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.dataset_metrics: dict[str, dict[str, Any]] = {}
        self.evaluated_videos: list[str] = []
        self.ablation_videos: list[str] = []
        self.run_settings: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    @staticmethod
    def _row_from_live(run_name: str, live: dict[str, Any]) -> dict[str, Any]:
        row = {field: live.get(field, "") for field in ROW_FIELDS}
        row["run_name"] = run_name
        row["error"] = live.get("error", "")
        return row

    def record_run(self, run_name: str, live_row: dict[str, Any], ablation: bool = False) -> dict[str, Any]:
        """Record one per-video live result under a configuration or ablation."""
        row = self._row_from_live(run_name, live_row)
        (self.ablation_results if ablation else self.config_results)[run_name].append(row)
        return row

    # ------------------------------------------------------------------
    # Cache (only reused when the run settings are identical)
    # ------------------------------------------------------------------

    @staticmethod
    def _fingerprint(videos: list[str], settings: dict[str, Any]) -> str:
        video_ids = []
        for v in sorted(videos):
            size = os.path.getsize(v) if os.path.exists(v) else -1
            video_ids.append(f"{os.path.basename(v)}:{size}:{int(is_incident_video(v))}")
        payload = json.dumps({"videos": video_ids, "settings": settings, "v": CACHE_VERSION}, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def _load_cache(self, cache_path: str, fingerprint: str) -> bool:
        if not os.path.exists(cache_path):
            return False
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
        except Exception:
            return False
        if cached.get("fingerprint") != fingerprint:
            print(
                "Ignoring config cache: it was produced with different videos/settings "
                "(or by an older version of this engine). Re-running Configs A–D.\n"
            )
            return False
        self.config_results = defaultdict(list, cached["config_results"])
        for name, metrics in cached["dataset_metrics"].items():
            self.dataset_metrics[name] = metrics
        print(f"Loaded Configs A–D from cache (fingerprint {fingerprint}, git {cached.get('git_commit', '?')}).\n")
        return True

    def _save_cache(self, cache_path: str, fingerprint: str) -> None:
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "fingerprint": fingerprint,
                    "git_commit": self.run_settings.get("git_commit"),
                    "settings": self.run_settings,
                    "config_results": dict(self.config_results),
                    "dataset_metrics": {k: self.dataset_metrics[k] for k in CONFIG_NAMES if k in self.dataset_metrics},
                },
                f,
                indent=2,
            )

    # ------------------------------------------------------------------
    # Live execution
    # ------------------------------------------------------------------

    def _run_spec(self, evaluator: LiveResearchEvaluator, spec, videos: list[str], max_frames, ablation: bool) -> None:
        print(f"=== {spec.name} ===")
        rows, metrics = evaluator.evaluate_spec_on_videos(
            spec,
            videos,
            progress_callback=lambda i, n, p, name=spec.name: print(f"  [{name}] {i}/{n} {os.path.basename(p)}"),
            max_frames=max_frames,
        )
        self.dataset_metrics[spec.name] = metrics
        for row in rows:
            self.record_run(spec.name, row, ablation=ablation)
        failed = metrics.get("n_failed", 0)
        print(
            f"  F1={metrics['f1_score']:.3f}  P={metrics['precision']:.3f}  R={metrics['recall']:.3f}  "
            f"Acc={metrics['accuracy']:.3f}  AUC={metrics['roc_auc']:.3f}  "
            f"(TP={metrics['tp']} FP={metrics['fp']} FN={metrics['fn']} TN={metrics['tn']}"
            f"{f', FAILED={failed}' if failed else ''})\n"
        )

    def run_live_experiments(
        self,
        video_paths: list[str] | None = None,
        dataset_paths: list[str] | None = None,
        run_ablations: bool = True,
        max_videos: int | None = None,
        max_frames: int | None = None,
        max_ablation_videos: int | None = 10,
        only_ablations: bool = False,
        pose_backend: str = "mediapipe",
        action_backend: str = "stgcn",
        fusion_strategy: str = "weighted_confidence",
        use_cache: bool = True,
        normal_max_seconds: float | None = 30.0,
        stgcn_fold_map: str | None = DEFAULT_FOLD_MAP,
        allow_leaked_stgcn: bool = False,
    ) -> bool:
        """Process labelled Snatch 1.0 videos through Configs A–D (and ablations).

        Ground truth comes only from dataset folders (Snatch Theft vs Normal).
        Sub-sampling (``max_videos`` / ``max_ablation_videos``) is a seeded,
        stratified random sample. Returns True if at least one video was evaluated.
        """
        videos = filter_labelled(video_paths) if video_paths else discover_snatch_videos(dataset_paths)
        if not videos:
            return False

        if max_videos and len(videos) > max_videos:
            videos = stratified_sample(videos, max_videos, self.seed)
            print(f"Evaluating a seeded stratified random sample of {len(videos)} video(s) (seed={self.seed}).")

        self.config_results.clear()
        self.ablation_results.clear()
        self.dataset_metrics.clear()
        self.evaluated_videos = [os.path.basename(v) for v in videos]

        # The ST-GCN must be scored with cross-validation fold models; the default
        # checkpoint was trained on every evaluated video (train/test leakage).
        uses_stgcn = action_backend.lower() == "stgcn" and any(s.use_action for s in CONFIG_SPECS + ABLATION_SPECS)
        fold_map_sha = None
        if uses_stgcn:
            if stgcn_fold_map and os.path.exists(stgcn_fold_map):
                with open(stgcn_fold_map, "rb") as f:
                    fold_map_sha = hashlib.sha256(f.read()).hexdigest()[:16]
            elif not allow_leaked_stgcn:
                raise RuntimeError(
                    f"ST-GCN fold map not found at '{stgcn_fold_map}'. The default ST-GCN checkpoint was trained on "
                    "the evaluated videos, so Config D results would be leaked. Run "
                    "train/extract_skeleton_dataset.py and train/train_stgcn_cv.py first "
                    "(or pass allow_leaked_stgcn=True to run anyway, NOT valid for reporting)."
                )
            else:
                stgcn_fold_map = None
        else:
            stgcn_fold_map = None

        self.run_settings = {
            "stgcn_fold_map": stgcn_fold_map,
            "stgcn_fold_map_sha256": fold_map_sha,
            "stgcn_leaked_checkpoint": bool(uses_stgcn and not stgcn_fold_map),
            "max_frames": max_frames,
            "normal_max_seconds": normal_max_seconds,
            "pose_backend": pose_backend,
            "action_backend": action_backend,
            "fusion_strategy": fusion_strategy,
            "decision_threshold": POSITIVE_THRESHOLD,
            "configs": CONFIG_NAMES,
            "seed": self.seed,
        }
        fingerprint = self._fingerprint(videos, self.run_settings)
        self.run_settings["git_commit"] = _git_commit()
        self.run_settings["fingerprint"] = fingerprint

        os.makedirs(self.output_dir, exist_ok=True)
        cache_path = os.path.join(self.output_dir, "config_cache.json")

        evaluator = LiveResearchEvaluator(
            pose_backend=pose_backend,
            action_backend=action_backend,
            fusion_strategy=fusion_strategy,
            max_frames=max_frames,
            normal_max_seconds=normal_max_seconds,
            stgcn_fold_map=stgcn_fold_map,
        )

        loaded =use_cache and self._load_cache(cache_path, fingerprint)
        if only_ablations and not loaded:
            raise RuntimeError(
                "--only-ablations needs a Config A–D cache from an identical run, and none matches. "
                "Run without --only-ablations first."
            )

        if not loaded:
            n_pos = sum(1 for v in videos if is_incident_video(v))
            frame_note = f", capped at {max_frames} frames/video" if max_frames else ""
            normal_note = f", Normal videos limited to the first {normal_max_seconds:g} s" if normal_max_seconds else ""
            print(f"Live evaluation on {len(videos)} video(s): {n_pos} incident / {len(videos) - n_pos} normal{frame_note}{normal_note}.\n")
            for spec in CONFIG_SPECS:
                self._run_spec(evaluator, spec, videos, max_frames, ablation=False)
            self._save_cache(cache_path, fingerprint)

        if run_ablations:
            n_ab = max_ablation_videos if (max_ablation_videos and max_ablation_videos > 0) else len(videos)
            ablation_videos = stratified_sample(videos, n_ab, self.seed)
            self.ablation_videos = [os.path.basename(v) for v in ablation_videos]
            n_pos = sum(1 for v in ablation_videos if is_incident_video(v))
            print(
                f"Running {len(ABLATION_SPECS)} ablations on a seeded stratified random sample of "
                f"{len(ablation_videos)} video(s) ({n_pos} incident / {len(ablation_videos) - n_pos} normal):"
            )
            print(f"  {', '.join(self.ablation_videos)}\n")
            for spec in ABLATION_SPECS:
                self._run_spec(evaluator, spec, ablation_videos, max_frames, ablation=True)

        return True

    # ------------------------------------------------------------------
    # Derived metrics
    # ------------------------------------------------------------------

    @staticmethod
    def _ok_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [r for r in rows if not r.get("error")]

    @staticmethod
    def _mean(rows: list[dict[str, Any]], key: str) -> float:
        vals = [float(r[key]) for r in rows if r.get(key) not in ("", None)]
        return float(np.mean(vals)) if vals else 0.0

    def _metrics_on_subset(self, run_name: str, video_names: list[str]) -> dict[str, Any]:
        """Recompute a config's dataset metrics restricted to ``video_names``."""
        keep = set(video_names)
        rows = [r for r in self._ok_rows(self.config_results.get(run_name, [])) if r["video_name"] in keep]
        return classification_metrics(
            [int(r["ground_truth_positive"]) for r in rows],
            [int(r["predicted_positive"]) for r in rows],
            [float(r["decision_score"]) for r in rows],
        )

    def _paired_correctness(self, name_a: str, rows_b: list[dict[str, Any]]) -> tuple[list[int], list[int]]:
        by_video_a = {r["video_name"]: r for r in self._ok_rows(self.config_results.get(name_a, []))}
        a, b = [], []
        for r in self._ok_rows(rows_b):
            if r["video_name"] in by_video_a:
                a.append(int(by_video_a[r["video_name"]]["correct"]))
                b.append(int(r["correct"]))
        return a, b

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def export_all(self) -> None:
        """Export CSVs, figures, reproducibility config and report from measured results."""
        if not self.config_results or PROPOSED not in self.config_results:
            raise RuntimeError(
                "No live evaluation results to export. Run run_live_experiments() on labelled "
                "Snatch 1.0 videos first; results are never simulated."
            )

        os.makedirs(self.output_dir, exist_ok=True)
        figures_dir = os.path.join(self.output_dir, "figures")
        os.makedirs(figures_dir, exist_ok=True)

        self._export_csv_datasets()
        self._export_reproducibility_config()
        self._generate_figures(figures_dir)
        self._generate_research_discussion_report()

    def _summary_row(self, name: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
        m = self.dataset_metrics.get(name, {})
        ok = self._ok_rows(rows)
        return {
            "config_name": name,
            "n_videos": m.get("n_videos", len(ok)),
            "n_failed": m.get("n_failed", 0),
            "dataset_f1_score": m.get("f1_score", 0.0),
            "precision": m.get("precision", 0.0),
            "recall": m.get("recall", 0.0),
            "accuracy": m.get("accuracy", 0.0),
            "roc_auc": m.get("roc_auc", 0.0),
            "tp": m.get("tp", 0),
            "fp": m.get("fp", 0),
            "fn": m.get("fn", 0),
            "tn": m.get("tn", 0),
            "avg_fps": round(self._mean(ok, "fps"), 1),
            "frame_reduction_pct": round(self._mean(ok, "frame_reduction_pct"), 1),
            "avg_ram_mb": round(self._mean(ok, "ram_mb"), 1),
        }

    def _export_csv_datasets(self) -> None:
        def write(path: str, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
            with open(path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(rows)

        out = self.output_dir
        write(os.path.join(out, "comparison_results.csv"), ROW_FIELDS,
              [r for recs in self.config_results.values() for r in recs])
        write(os.path.join(out, "ablation_results.csv"), ROW_FIELDS,
              [r for recs in self.ablation_results.values() for r in recs])

        summary = [self._summary_row(n, recs) for n, recs in self.config_results.items()]
        summary_fields = list(summary[0].keys())
        write(os.path.join(out, "pipeline_comparison.csv"), summary_fields, summary)
        write(os.path.join(out, "performance_summary.csv"), summary_fields, summary)

        write(os.path.join(out, "statistical_analysis.csv"),
              ["comparison", "n_paired_videos", "only_config_d_correct", "only_other_correct", "mcnemar_exact_p"],
              self._statistical_rows())

    def _statistical_rows(self) -> list[dict[str, Any]]:
        rows = []
        for name, recs in list(self.config_results.items()) + list(self.ablation_results.items()):
            if name == PROPOSED:
                continue
            a, b = self._paired_correctness(PROPOSED, recs)
            test = mcnemar_exact(a, b)
            rows.append({
                "comparison": f"{PROPOSED} vs {name}",
                "n_paired_videos": len(a),
                "only_config_d_correct": test["b_only_first_correct"],
                "only_other_correct": test["c_only_second_correct"],
                "mcnemar_exact_p": test["p_value"],
            })
        return rows

    def _export_reproducibility_config(self) -> None:
        payload = {
            "experiment_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "random_seed": self.seed,
            "python_version": platform.python_version(),
            "os_platform": platform.platform(),
            "processor": platform.processor(),
            "run_settings": self.run_settings,
            "evaluated_configurations": list(self.config_results.keys()),
            "evaluated_ablations": list(self.ablation_results.keys()),
            "evaluated_videos": self.evaluated_videos,
            "ablation_videos": self.ablation_videos,
        }
        with open(os.path.join(self.output_dir, "reproducibility_config.json"), "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    # ------------------------------------------------------------------
    # Figures — every value plotted is measured in this run
    # ------------------------------------------------------------------

    def _generate_figures(self, fig_dir: str) -> None:
        plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
        names = list(self.config_results.keys())
        short = [n.split(" (")[0] for n in names]
        summaries = [self._summary_row(n, self.config_results[n]) for n in names]
        oks = [self._ok_rows(self.config_results[n]) for n in names]

        def bar(filename: str, values: list[float], title: str, ylabel: str, color: str, ylim: tuple | None = None) -> None:
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.bar(short, values, color=color, edgecolor="black")
            for i, v in enumerate(values):
                ax.text(i, v, f"{v:.3g}", ha="center", va="bottom", fontsize=9)
            ax.set_title(title, fontweight="bold")
            ax.set_ylabel(ylabel)
            if ylim:
                ax.set_ylim(*ylim)
            plt.tight_layout()
            plt.savefig(os.path.join(fig_dir, filename), dpi=200)
            plt.close(fig)

        bar("pipeline_comparison_diagram.png", [s["dataset_f1_score"] for s in summaries], "Dataset F1-Score by Configuration", "F1", "#2b5c8f", (0, 1.05))
        bar("f1_comparison.png", [s["dataset_f1_score"] for s in summaries], "Dataset F1-Score by Configuration", "F1", "#e7298a", (0, 1.05))
        bar("precision_comparison.png", [s["precision"] for s in summaries], "Precision by Configuration", "Precision", "#1b9e77", (0, 1.05))
        bar("recall_comparison.png", [s["recall"] for s in summaries], "Recall by Configuration", "Recall", "#7570b3", (0, 1.05))
        bar("frame_reduction_waterfall.png", [s["frame_reduction_pct"] for s in summaries], "Mean Frame Reduction per Video", "% frames skipped", "#d95f02", (0, 100))
        bar("runtime_comparison.png", [s["avg_fps"] for s in summaries], "Mean Processing Throughput", "FPS (processed frames)", "#66a61e")
        bar("latency_comparison.png", [self._mean(o, "latency_ms") for o in oks], "Mean Latency per Processed Frame", "ms", "#d95f02")
        bar("memory_comparison.png", [s["avg_ram_mb"] for s in summaries], "Mean RAM Usage", "MB", "#1b9e77")
        bar("cpu_comparison.png", [self._mean(o, "cpu_pct") for o in oks], "Mean CPU Usage", "%", "#2b5c8f")
        bar("gpu_comparison.png", [self._mean(o, "gpu_mb") for o in oks], "Mean GPU Memory", "MB", "#e7298a")

        # ROC and PR curves from real per-video decision scores
        fig_roc, ax_roc = plt.subplots(figsize=(7, 5))
        fig_pr, ax_pr = plt.subplots(figsize=(7, 5))
        for name, ok in zip(names, oks):
            y = [int(r["ground_truth_positive"]) for r in ok]
            s = [float(r["decision_score"]) for r in ok]
            if len(set(y)) < 2:
                continue
            fpr, tpr = roc_points(y, s)
            auc = self.dataset_metrics.get(name, {}).get("roc_auc", float(np.trapz(tpr, fpr)))
            ax_roc.plot(fpr, tpr, marker="o", ms=3, label=f"{name.split(' (')[0]} (AUC={auc:.3f})")
            rec, prec = pr_points(y, s)
            ax_pr.plot(rec, prec, marker="o", ms=3, label=name.split(" (")[0])
        ax_roc.plot([0, 1], [0, 1], "k--", label="Chance")
        ax_roc.set_xlabel("False positive rate")
        ax_roc.set_ylabel("True positive rate")
        ax_roc.set_title("ROC Curves (video-level decision scores)", fontweight="bold")
        ax_roc.legend(fontsize=8)
        fig_roc.tight_layout()
        fig_roc.savefig(os.path.join(fig_dir, "roc_curves.png"), dpi=200)
        plt.close(fig_roc)
        ax_pr.set_xlabel("Recall")
        ax_pr.set_ylabel("Precision")
        ax_pr.set_ylim(0, 1.05)
        ax_pr.set_title("Precision-Recall Curves (video-level)", fontweight="bold")
        ax_pr.legend(fontsize=8)
        fig_pr.tight_layout()
        fig_pr.savefig(os.path.join(fig_dir, "pr_curves.png"), dpi=200)
        plt.close(fig_pr)

        # Radar chart of measured Config D metrics
        d = self._summary_row(PROPOSED, self.config_results[PROPOSED])
        labels = ["Precision", "Recall", "F1", "Accuracy", "ROC-AUC"]
        vals = [d["precision"], d["recall"], d["dataset_f1_score"], d["accuracy"], d["roc_auc"]]
        angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
        fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
        ax.plot(angles + angles[:1], vals + vals[:1], color="#1b9e77", linewidth=2)
        ax.fill(angles + angles[:1], vals + vals[:1], color="#1b9e77", alpha=0.25)
        ax.set_xticks(angles)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 1)
        ax.set_title("Measured Metrics (Config D)", fontweight="bold")
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, "radar_chart.png"), dpi=200)
        plt.close(fig)

        # Decision-score distributions, split by ground truth
        ok_d = self._ok_rows(self.config_results[PROPOSED])
        fig, ax = plt.subplots(figsize=(8, 5))
        bins = np.linspace(0, 1, 21)
        ax.hist([float(r["decision_score"]) for r in ok_d if int(r["ground_truth_positive"]) == 1], bins=bins, alpha=0.6, label="Snatch Theft videos", color="#d95f02", edgecolor="black")
        ax.hist([float(r["decision_score"]) for r in ok_d if int(r["ground_truth_positive"]) == 0], bins=bins, alpha=0.6, label="Normal videos", color="#1b9e77", edgecolor="black")
        ax.axvline(POSITIVE_THRESHOLD, color="k", linestyle="--", label=f"Decision threshold ({POSITIVE_THRESHOLD})")
        ax.set_xlabel("Config D decision score")
        ax.set_ylabel("Videos")
        ax.set_title("Config D Decision-Score Distribution by Ground Truth", fontweight="bold")
        ax.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, "confidence_distributions.png"), dpi=200)
        plt.close(fig)

        # Ablation: F1 change vs Config D on the same videos
        if self.ablation_results:
            ab_names, deltas = [], []
            for name, recs in self.ablation_results.items():
                vids = [r["video_name"] for r in self._ok_rows(recs)]
                base = self._metrics_on_subset(PROPOSED, vids)["f1_score"]
                ab_names.append(name.replace("Ablation: ", ""))
                deltas.append(self.dataset_metrics.get(name, {}).get("f1_score", 0.0) - base)
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.barh(ab_names, deltas, color=["#d95f02" if x < 0 else "#1b9e77" for x in deltas], edgecolor="black")
            ax.axvline(0, color="k", lw=1)
            ax.set_xlabel("Δ F1 vs Config D on the same videos (negative = component helps)")
            ax.set_title("Ablation Study: F1 Change When Removing a Component", fontweight="bold")
            plt.tight_layout()
            plt.savefig(os.path.join(fig_dir, "component_contribution_chart.png"), dpi=200)
            plt.close(fig)

    # ------------------------------------------------------------------
    # Report — generated entirely from measured data
    # ------------------------------------------------------------------

    def _generate_research_discussion_report(self) -> None:
        d_rows = self.config_results[PROPOSED]
        d = self.dataset_metrics.get(PROPOSED, {})
        n_pos = d.get("n_positives", 0)
        n_neg = d.get("n_negatives", 0)
        tp, fp, fn, tn = d.get("tp", 0), d.get("fp", 0), d.get("fn", 0), d.get("tn", 0)
        s = self.run_settings
        L: list[str] = []

        L.append("# Live Evaluation Results: Snatch 1.0\n")
        L.append(
            "All numbers below are computed from per-video pipeline decisions in this run. "
            "Ground truth is the dataset folder (`Snatch Theft` = incident, `Normal` = control). "
            "A video is predicted positive when its decision score is "
            f">= {s.get('decision_threshold', POSITIVE_THRESHOLD)}.\n"
        )

        L.append("## Setup\n")
        L.append(f"- Videos: **{n_pos + n_neg}** ({n_pos} incident, {n_neg} normal)")
        L.append(f"- Frame cap per video: {s.get('max_frames') or 'none (full video)'}")
        if s.get("normal_max_seconds"):
            L.append(f"- Normal (control) videos: only the first {s['normal_max_seconds']:g} s of each are processed")
        L.append(f"- Pose / action / fusion: {s.get('pose_backend')} / {s.get('action_backend')} / {s.get('fusion_strategy')}")
        if s.get("stgcn_fold_map"):
            L.append(
                f"- ST-GCN: video-level cross-validation; each video is scored by the fold model trained without it "
                f"(fold map `{s['stgcn_fold_map']}`, sha `{s.get('stgcn_fold_map_sha256')}`)"
            )
        elif s.get("stgcn_leaked_checkpoint"):
            L.append(
                "- **WARNING: ST-GCN used the default checkpoint, which was trained on the evaluated videos. "
                "Config D results are leaked and NOT valid for reporting.**"
            )
        L.append(f"- Code version: git `{s.get('git_commit', 'unknown')}`, run fingerprint `{s.get('fingerprint', '-')}`")
        failed = {n: [r["video_name"] for r in recs if r.get("error")] for n, recs in self.config_results.items()}
        if any(failed.values()):
            L.append("- **Failed videos (excluded from metrics):** " + "; ".join(f"{n}: {', '.join(v)}" for n, v in failed.items() if v))
        L.append("")

        L.append("## Configuration comparison (all evaluated videos)\n")
        L.append("| Configuration | F1 | Precision | Recall | Accuracy | ROC-AUC | TP | FP | FN | TN | FPS | Frame reduction |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for name, recs in self.config_results.items():
            r = self._summary_row(name, recs)
            L.append(
                f"| {name} | {r['dataset_f1_score']:.3f} | {r['precision']:.3f} | {r['recall']:.3f} | "
                f"{r['accuracy']:.3f} | {r['roc_auc']:.3f} | {r['tp']} | {r['fp']} | {r['fn']} | {r['tn']} | "
                f"{r['avg_fps']:.1f} | {r['frame_reduction_pct']:.1f}% |"
            )
        L.append("")

        L.append("## Config D with 95% confidence intervals (Wilson)\n")
        L.append("| Metric | Value | 95% CI | Based on |")
        L.append("|---|---|---|---|")
        for label, k, n in [
            ("Precision", tp, tp + fp),
            ("Recall (sensitivity)", tp, tp + fn),
            ("Specificity", tn, tn + fp),
            ("Accuracy", tp + tn, tp + tn + fp + fn),
        ]:
            lo, hi = wilson_interval(k, n)
            val = k / n if n else 0.0
            L.append(f"| {label} | {val:.3f} ({k}/{n}) | [{lo:.3f}, {hi:.3f}] | {n} videos |")
        L.append("")
        if n_neg < 20:
            L.append(
                f"> With only {n_neg} normal videos, precision and specificity are very uncertain: "
                "see the width of the intervals above.\n"
            )

        L.append("## Statistical comparison vs Config D (exact McNemar test)\n")
        L.append("Paired per video: does each configuration get the same videos right?\n")
        L.append("| Comparison | Paired videos | Only D correct | Only other correct | p-value |")
        L.append("|---|---|---|---|---|")
        for row in self._statistical_rows():
            L.append(
                f"| {row['comparison']} | {row['n_paired_videos']} | {row['only_config_d_correct']} | "
                f"{row['only_other_correct']} | {row['mcnemar_exact_p']:.4f} |"
            )
        L.append("")

        if self.ablation_results:
            L.append("## Ablations (compared with Config D on the same videos)\n")
            L.append(f"Ablation videos (seeded stratified random sample): {', '.join(self.ablation_videos)}\n")
            L.append("| Variant | F1 | Config D F1 (same videos) | Δ F1 | TP | FP | FN | TN |")
            L.append("|---|---|---|---|---|---|---|---|")
            for name, recs in self.ablation_results.items():
                m = self.dataset_metrics.get(name, {})
                vids = [r["video_name"] for r in self._ok_rows(recs)]
                base = self._metrics_on_subset(PROPOSED, vids)["f1_score"]
                L.append(
                    f"| {name} | {m.get('f1_score', 0.0):.3f} | {base:.3f} | {m.get('f1_score', 0.0) - base:+.3f} | "
                    f"{m.get('tp', 0)} | {m.get('fp', 0)} | {m.get('fn', 0)} | {m.get('tn', 0)} |"
                )
            L.append("")

        L.append("## Per-video Config D decisions\n")
        L.append("| Video | Ground truth | Predicted | Decision score |")
        L.append("|---|---|---|---|")
        for r in d_rows:
            gt = "Snatch" if int(r["ground_truth_positive"]) else "Normal"
            pred = "ERROR" if r.get("error") else ("Snatch" if int(r["predicted_positive"]) else "Normal")
            L.append(f"| {r['video_name']} | {gt} | {pred} | {float(r['decision_score'] or 0):.3f} |")
        L.append("")

        L.append("## Limitations\n")
        L.append("- Labels are video-level only; the evaluation does not check *when* in the video an event was flagged.")
        L.append("- The decision threshold and stage parameters were developed on this same dataset; there is no held-out test split, so these results are optimistic.")
        if s.get("max_frames"):
            L.append(f"- Only the first {s['max_frames']} frames of each video were processed; incidents later in a video can be missed.")
        if s.get("normal_max_seconds"):
            L.append(
                f"- Normal videos are long recordings, but only their first {s['normal_max_seconds']:g} s were processed, "
                "so false alarms elsewhere in that footage are not measured."
            )
        L.append("")

        with open(os.path.join(self.output_dir, "research_results.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(L))
