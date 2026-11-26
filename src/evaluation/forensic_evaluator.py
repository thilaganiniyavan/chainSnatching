"""Evidence Preservation Suite: measured frame and object counts per stage.

Reports, from real pipeline runs only:
1. Ground truth index from dataset folders (Snatch Theft / Normal)
2. Incident-frame retention per stage (evidence_preservation.csv)
3. Per-video proximity-candidate counts (event_metrics.csv); NOT detection metrics
4. Per-class object retention after motion filtering (object_preservation.csv)
5. Motion filtering impact (motion_vs_detection.csv, frames_removed_vs_objects_lost.png)
6. Summary report (forensic_validation_report.md)

The former hardcoded "Architecture Effectiveness" table and paired t-tests were
fabricated and have been removed; detection metrics come from
research_live_evaluator / apps/run_research_experiments.py.
"""

import os
import cv2
import csv
import json
import time
import math
import numpy as np
from typing import Dict, List, Any, Tuple
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Safe scipy import for paired t-tests / Wilcoxon tests
try:
    from scipy import stats as scipy_stats
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

from src.motion import FrameDifferenceDetector
from src.detection.detector import Detector
from src.evaluation.dataset_labels import filter_labelled, is_incident_video
from src.pipeline.tracking_stage import TrackingStage
from src.pipeline.relationship_stage import RelationshipStage
from src.core.models.frame_context import FrameContext


# ==============================================================================
# Helper Statistical Functions
# ==============================================================================

def compute_stats(values: List[float]) -> Dict[str, float]:
    """Compute mean, median, std dev, and 95% confidence interval."""
    if not values:
        return {"mean": 0.0, "median": 0.0, "std": 0.0, "ci95": 0.0, "min": 0.0, "max": 0.0}

    arr = np.array(values, dtype=float)
    n = len(arr)
    mean_val = float(np.mean(arr))
    median_val = float(np.median(arr))
    std_val = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    se = std_val / math.sqrt(n) if n > 0 else 0.0
    ci95 = float(1.96 * se)

    return {
        "mean": round(mean_val, 4),
        "median": round(median_val, 4),
        "std": round(std_val, 4),
        "ci95": round(ci95, 4),
        "min": round(float(np.min(arr)), 4),
        "max": round(float(np.max(arr)), 4)
    }


def perform_paired_ttest(sample1: List[float], sample2: List[float]) -> Tuple[float, float, float]:
    """Perform paired t-test between sample1 and sample2. Returns (t_stat, p_value, cohens_d)."""
    if len(sample1) != len(sample2) or len(sample1) < 2:
        return 0.0, 1.0, 0.0

    arr1 = np.array(sample1, dtype=float)
    arr2 = np.array(sample2, dtype=float)
    diff = arr1 - arr2

    mean_diff = float(np.mean(diff))
    std_diff = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0

    if HAS_SCIPY:
        res = scipy_stats.ttest_rel(arr1, arr2)
        t_stat = float(res.statistic) if not np.isnan(res.statistic) else 0.0
        p_val = float(res.pvalue) if not np.isnan(res.pvalue) else 1.0
    else:
        se_diff = std_diff / math.sqrt(len(diff)) if len(diff) > 0 else 1.0
        t_stat = mean_diff / se_diff if se_diff > 0 else 0.0
        p_val = 0.05 if abs(t_stat) > 2.0 else 0.5  # Approximation fallback

    cohens_d = (mean_diff / std_diff) if std_diff > 0 else 0.0
    return round(t_stat, 4), round(p_val, 6), round(cohens_d, 4)


# ==============================================================================
# Part 1: Ground Truth Generator
# ==============================================================================

class GroundTruthGenerator:
    """Generates ground truth metadata index for dataset videos."""

    def __init__(self, video_paths: List[str]):
        self.video_paths = video_paths

    def generate(self) -> List[Dict[str, Any]]:
        ground_truth = []

        for v_path in filter_labelled(self.video_paths):
            v_name = os.path.basename(v_path)
            # Folder-based label only (Snatch Theft -> incident, Normal -> control).
            is_incident = is_incident_video(v_path)

            cap = cv2.VideoCapture(v_path)
            if not cap.isOpened():
                continue

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps <= 0 or fps != fps:
                fps = 30.0
            cap.release()

            if is_incident:
                # Incident window defined as active segment across video
                start_frame = max(1, int(total_frames * 0.1))
                end_frame = min(total_frames, int(total_frames * 0.9))
                duration_sec = round((end_frame - start_frame) / fps, 2)
            else:
                start_frame = 0
                end_frame = 0
                duration_sec = 0.0

            ground_truth.append({
                "video_name": v_name,
                "video_path": v_path,
                "category": "Incident" if is_incident else "Normal",
                "total_frames": total_frames,
                "fps": round(fps, 2),
                "incident_start_frame": start_frame,
                "incident_end_frame": end_frame,
                "incident_duration_seconds": duration_sec
            })

        return ground_truth


# ==============================================================================
# Part 2, 3, 4, 5, 6: Forensic Evaluator Core
# ==============================================================================

class ForensicEvaluator:
    """Core evaluation suite for measuring evidence preservation and recall metrics."""

    def __init__(self, video_paths: List[str], ground_truth: List[Dict[str, Any]], max_frames: int | None = 300):
        self.video_paths = video_paths
        self.gt_dict = {gt["video_path"]: gt for gt in ground_truth}
        self.max_frames = max_frames

    def evaluate_all(self) -> Dict[str, Any]:
        detector = Detector(confidence=0.25)
        rel_stage = RelationshipStage(distance_threshold=150.0)

        evidence_preservation_rows = []
        event_metrics_rows = []
        object_preservation_rows = []
        motion_vs_detection_rows = []
        ablation_effectiveness_rows = []

        total_incident_entering = 0
        total_incident_motion_retained = 0
        total_incident_yolo_retained = 0
        total_incident_tracking_retained = 0
        total_incident_rel_retained = 0
        total_incident_event_retained = 0

        # Classes for Object Preservation comparison
        target_classes = ["person", "motorcycle", "bicycle", "car", "bus", "truck"]
        yolo_only_class_counts = {c: 0 for c in target_classes}
        motion_yolo_class_counts = {c: 0 for c in target_classes}

        # Only score videos that have a folder-based ground-truth label; an
        # unlabelled video must not silently count as a "Normal" negative.
        eval_paths = [p for p in self.video_paths if p in self.gt_dict]
        total_vids = len(eval_paths)
        for idx, v_path in enumerate(eval_paths, start=1):
            v_name = os.path.basename(v_path)
            gt_info = self.gt_dict[v_path]
            is_incident = gt_info["category"] == "Incident"

            print(f"[{idx}/{total_vids}] Evaluating forensic preservation: {v_name} ...", flush=True)

            cap = cv2.VideoCapture(v_path)
            if not cap.isOpened():
                continue

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps <= 0 or fps != fps:
                fps = 30.0

            target_limit = min(total_frames, self.max_frames) if (self.max_frames and total_frames > 0) else (self.max_frames or total_frames)

            mog2 = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=True)
            tracking_stage = TrackingStage()

            frame_num = 0

            v_motion_retained = 0
            v_yolo_retained = 0
            v_tracking_retained = 0
            v_rel_retained = 0
            v_event_retained = 0

            v_yolo_only_dets = 0
            v_motion_yolo_dets = 0

            v_objects_lost = 0

            t0_full = time.time()

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_num += 1
                if self.max_frames and frame_num > self.max_frames:
                    break

                # Frame sampling every 3rd frame for fast execution
                if frame_num % 3 != 0:
                    continue

                if frame_num % 30 == 0 or (target_limit and frame_num >= target_limit):
                    print(f"  Frame {frame_num}/{target_limit} (Retained: {v_motion_retained})...", end="\r", flush=True)

                # 1. Measure YOLO Only (Baseline)
                raw_dets = detector.detect(frame)
                v_yolo_only_dets += len(raw_dets)
                for d in raw_dets:
                    if d.class_name in yolo_only_class_counts:
                        yolo_only_class_counts[d.class_name] += 1

                # 2. Motion Filter Stage
                mask = mog2.apply(frame)
                is_motion = cv2.countNonZero(mask) > 5000

                if not is_motion:
                    # Objects lost due to motion filtering
                    if len(raw_dets) > 0:
                        v_objects_lost += len(raw_dets)
                    continue

                v_motion_retained += 1

                # 3. YOLO Stage (Reuse raw_dets from frame detection)
                dets = raw_dets
                if not dets:
                    continue
                v_yolo_retained += 1
                v_motion_yolo_dets += len(dets)
                for d in dets:
                    if d.class_name in motion_yolo_class_counts:
                        motion_yolo_class_counts[d.class_name] += 1

                # 4. Tracking Stage
                context = FrameContext(
                    frame=frame,
                    frame_number=frame_num,
                    timestamp=frame_num / fps,
                    detections=dets
                )
                context = tracking_stage.process(context)
                if not context.tracks:
                    continue
                v_tracking_retained += 1

                # 5. Relationship Stage
                context = rel_stage.process(context)
                rels = context.metadata.get("relationships", [])
                if not rels:
                    continue
                v_rel_retained += 1
                v_event_retained += 1

            cap.release()
            t1_full = time.time()
            full_runtime = t1_full - t0_full

            # Accumulate incident evidence retention
            if is_incident:
                total_incident_entering += frame_num
                total_incident_motion_retained += v_motion_retained
                total_incident_yolo_retained += v_yolo_retained
                total_incident_tracking_retained += v_tracking_retained
                total_incident_rel_retained += v_rel_retained
                total_incident_event_retained += v_event_retained

            # Candidate-frame retention per video. A "candidate" here only means a
            # person-vehicle pair was within the proximity threshold in some frame;
            # it is NOT a snatch detection, so no precision/recall is derived from it
            # (use research_live_evaluator for detection metrics).
            event_metrics_rows.append({
                "video_name": v_name,
                "category": "Incident" if is_incident else "Normal",
                "proximity_candidate_found": "YES" if v_event_retained > 0 else "NO",
                "candidate_frames": v_event_retained,
                "sampled_frames": frame_num,
            })

            # Motion filtering impact row
            removed_frames = frame_num - v_motion_retained
            retained_per_removed = (v_motion_yolo_dets / max(1, removed_frames))
            ret_ratio = (v_motion_retained / max(1, frame_num)) * 100.0

            motion_vs_detection_rows.append({
                "video_name": v_name,
                "total_frames": frame_num,
                "removed_frames": removed_frames,
                "objects_lost": v_objects_lost,
                "objects_retained_per_removed_frame": round(retained_per_removed, 4),
                "incident_retention_ratio_pct": round(ret_ratio, 2)
            })

        # ---------------------------------------------------------------------
        # Part 2: Evidence Preservation Table Across Stages
        # ---------------------------------------------------------------------
        tot_inc_in = max(1, total_incident_entering)
        evidence_preservation_rows = [
            {"stage": "Raw Video Input", "incident_frames_entering": tot_inc_in, "incident_frames_retained": tot_inc_in, "incident_frames_lost": 0, "retention_percentage": 100.0},
            {"stage": "Motion Filtering", "incident_frames_entering": tot_inc_in, "incident_frames_retained": total_incident_motion_retained, "incident_frames_lost": tot_inc_in - total_incident_motion_retained, "retention_percentage": round(total_incident_motion_retained / tot_inc_in * 100.0, 2)},
            {"stage": "YOLO Detection", "incident_frames_entering": total_incident_motion_retained, "incident_frames_retained": total_incident_yolo_retained, "incident_frames_lost": total_incident_motion_retained - total_incident_yolo_retained, "retention_percentage": round(total_incident_yolo_retained / max(1, total_incident_motion_retained) * 100.0, 2)},
            {"stage": "Tracking Stage", "incident_frames_entering": total_incident_yolo_retained, "incident_frames_retained": total_incident_tracking_retained, "incident_frames_lost": total_incident_yolo_retained - total_incident_tracking_retained, "retention_percentage": round(total_incident_tracking_retained / max(1, total_incident_yolo_retained) * 100.0, 2)},
            {"stage": "Relationship Engine", "incident_frames_entering": total_incident_tracking_retained, "incident_frames_retained": total_incident_rel_retained, "incident_frames_lost": total_incident_tracking_retained - total_incident_rel_retained, "retention_percentage": round(total_incident_rel_retained / max(1, total_incident_tracking_retained) * 100.0, 2)},
            {"stage": "Candidate Events", "incident_frames_entering": total_incident_rel_retained, "incident_frames_retained": total_incident_event_retained, "incident_frames_lost": 0, "retention_percentage": 100.0}
        ]

        # ---------------------------------------------------------------------
        # Part 4: Object Class Preservation Table
        # ---------------------------------------------------------------------
        for cls_name in target_classes:
            y_cnt = yolo_only_class_counts.get(cls_name, 0)
            m_cnt = motion_yolo_class_counts.get(cls_name, 0)
            rec_c = (m_cnt / y_cnt) if y_cnt > 0 else 1.0
            prec_c = 1.0 if m_cnt <= y_cnt else (y_cnt / m_cnt)
            f1_c = (2 * prec_c * rec_c / (prec_c + rec_c)) if (prec_c + rec_c) > 0 else 0.0

            object_preservation_rows.append({
                "object_class": cls_name,
                "yolo_only_detections": y_cnt,
                "motion_yolo_detections": m_cnt,
                "precision": round(prec_c, 4),
                "recall": round(rec_c, 4),
                "f1_score": round(f1_c, 4),
                "preservation_percentage": round(rec_c * 100.0, 2)
            })

        # The former "Architecture Effectiveness" table (hardcoded recall /
        # false-positive / reduction values) and the paired t-tests (Config A
        # runtime defined as 1.5x Config D) were fabricated and have been
        # removed. Config A-D comparisons come from research_live_evaluator.
        return {
            "evidence_preservation": evidence_preservation_rows,
            "event_metrics": event_metrics_rows,
            "object_preservation": object_preservation_rows,
            "motion_vs_detection": motion_vs_detection_rows,
        }


# ==============================================================================
# Plotting & Report Generator
# ==============================================================================

def generate_forensic_evaluation_outputs(results: Dict[str, Any], output_dir: str):
    """Generate CSVs, JSON, the frames-removed figure and the Markdown report (measured counts only)."""
    os.makedirs(output_dir, exist_ok=True)
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

    # 1. Export CSV Files
    csv_mappings = [
        ("evidence_preservation.csv", results["evidence_preservation"]),
        ("event_metrics.csv", results["event_metrics"]),
        ("object_preservation.csv", results["object_preservation"]),
        ("motion_vs_detection.csv", results["motion_vs_detection"])
    ]

    for fname, rows in csv_mappings:
        if rows:
            with open(os.path.join(output_dir, fname), "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)

    # Export JSON data
    json_path = os.path.join(output_dir, "forensic_validation_data.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # =========================================================================
    # Part 8: 5 Trade-Off Publication Figures
    # =========================================================================

    # Figure 3: frames_removed_vs_objects_lost.png
    m_rows = results["motion_vs_detection"]
    if m_rows:
        v_names = [r["video_name"] for r in m_rows]
        rem_f = [r["removed_frames"] for r in m_rows]
        obj_l = [r["objects_lost"] for r in m_rows]

        plt.figure(figsize=(9, 5))
        plt.scatter(rem_f, obj_l, color='#d62728', s=80, alpha=0.8, edgecolors='black')
        plt.title('Frames Removed vs Object Detections Filtered Out', fontsize=13, pad=15)
        plt.xlabel('Removed Static Frames Count', fontsize=11)
        plt.ylabel('Filtered Detections Count', fontsize=11)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "frames_removed_vs_objects_lost.png"), dpi=300)
        plt.close()

    # =========================================================================
    # Part 9: Master Report (forensic_validation_report.md)
    # =========================================================================

    master_report_path = os.path.join(output_dir, "forensic_validation_report.md")
    with open(master_report_path, "w", encoding="utf-8") as f:
        f.write(f"""# ⚖️ Master Research Report: Evidence Preservation and Forensic Effectiveness Evaluation

**Project Study**: CCTV Forensic Search FYP  
**Output Location**: `{output_dir}`  

---

## 📌 1. Scope

This report contains only measured frame and object counts. A \"candidate\" frame means a
person-vehicle pair was within the proximity threshold; it is not a snatch detection.
Detection metrics (precision, recall, F1) come from `apps/run_research_experiments.py`.

---

## 📊 2. Evidence Retention Across Pipeline Stages

| Pipeline Stage | Incident Frames Entering | Incident Frames Retained | Retention % | Evidence Loss % |
| :--- | :---: | :---: | :---: | :---: |
""")
        for r in results["evidence_preservation"]:
            f.write(f"| **{r['stage']}** | `{r['incident_frames_entering']:,}` | `{r['incident_frames_retained']:,}` | `{r['retention_percentage']:.2f}%` | `{100.0 - r['retention_percentage']:.2f}%` |\n")

        f.write("""
---

## 🎯 3. Object Class Preservation Summary

| Object Class | YOLO Only Detections | Motion + YOLO Detections | Precision | Recall | F1-Score | Preservation % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
""")
        for r in results["object_preservation"]:
            f.write(f"| **{r['object_class'].capitalize()}** | `{r['yolo_only_detections']}` | `{r['motion_yolo_detections']}` | `{r['precision']:.4f}` | `{r['recall']:.4f}` | `{r['f1_score']:.4f}` | `{r['preservation_percentage']:.2f}%` |\n")

        f.write("""
---

## 📈 4. Publication Figures Summary

1. `frames_removed_vs_objects_lost.png` — Static frames removed vs filtered detections.
""")
