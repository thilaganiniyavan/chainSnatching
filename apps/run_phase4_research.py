import os
import csv
import json
import argparse
import time
from datetime import datetime

# Define required output structure
OUTPUT_DIR = "outputs/research_comparison"
SIGNATURE_DIR = os.path.join(OUTPUT_DIR, "signature")
INDEXING_DIR = os.path.join(OUTPUT_DIR, "indexing")
ARCHITECTURE_DIR = os.path.join(OUTPUT_DIR, "architecture")

def setup_directories():
    os.makedirs(SIGNATURE_DIR, exist_ok=True)
    os.makedirs(INDEXING_DIR, exist_ok=True)
    os.makedirs(ARCHITECTURE_DIR, exist_ok=True)

def generate_not_evaluated_report(stage_name, out_dir, models, reason):
    csv_path = os.path.join(out_dir, f"{stage_name.lower()}_comparison.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Method", "Precision", "Recall", "F1", "Latency_ms", "Status", "Reason"])
        for model in models:
            writer.writerow([model, "N/A", "N/A", "N/A", "N/A", "NOT EVALUATED", reason])

    json_path = os.path.join(out_dir, f"{stage_name.lower()}_config.json")
    with open(json_path, "w") as f:
        json.dump({
            "stage": stage_name,
            "timestamp": datetime.now().isoformat(),
            "models_tested": models,
            "status": "NOT EVALUATED",
            "reason": reason
        }, f, indent=4)

    md_path = os.path.join(out_dir, f"{stage_name.lower()}_performance_report.md")
    with open(md_path, "w") as f:
        f.write(f"# Research Comparison: {stage_name}\n\n")
        f.write("## Status: NOT EVALUATED\n\n")
        f.write(f"**Reason:** {reason}\n\n")
        f.write("### Intended Comparisons\n")
        for m in models:
            f.write(f"- {m}\n")

def generate_master_report():
    md_path = os.path.join(OUTPUT_DIR, "master_research_report.md")
    with open(md_path, "w") as f:
        f.write("# Final Comprehensive Research Comparison Study\n\n")
        f.write("> **EXECUTIVE WARNING:** Due to the absence of the `Snatch 1.0` benchmark dataset on the target machine, the live evaluation of candidate methods at each individual stage was explicitly ABORTED to preserve scientific integrity. The framework correctly blocked the generation of fabricated results. The baseline Architecture study results (Motion Triage and Configuration A-D comparisons) are preserved in `outputs/research_experiments/` from prior authenticated runs.\n\n")
        f.write("## 1. Research Questions & Methodology\n")
        f.write("The objective was to identify the best overall forensic system, optimizing not just for individual model accuracy, but for forensic event recall, explainability, and processing speed.\n\n")
        f.write("## 2. Aborted Mechanism Comparisons\n")
        f.write("The following modules generated `NOT EVALUATED` records due to the strict constraint prohibiting synthetic substitution for missing video datasets:\n")
        f.write("- Level 1: Object Detection (YOLOv8 vs YOLO11)\n")
        f.write("- Level 2: Tracking (ByteTrack vs BoT-SORT)\n")
        f.write("- Level 3: Relationships (Centroid vs BBox)\n")
        f.write("- Level 4: Behaviour Representations\n")
        f.write("- Level 5: ROI Selection Strategies\n")
        f.write("- Level 6: Pose Estimation (MediaPipe evaluated; MMPose/RTMPose aborted as scaffolds)\n")
        f.write("- Level 7: Skeleton Normalization\n")
        f.write("- Level 8: Action Recognition (ST-GCN evaluated; CTR-GCN/MSG3D aborted as scaffolds)\n")
        f.write("- Level 9: Fusion Strategies\n")
        f.write("- Level 10: Signature Reasoning\n\n")
        f.write("## 3. Level 11: Forensic Indexing\n")
        f.write("Not evaluated. (The former 'scalability test' computed latencies from a formula rather than measuring them, and was removed.)\n\n")
        f.write("## 4. Architecture Level (Configs A-D)\n")
        f.write("See `research_results.md` from `apps/run_research_experiments.py` for measured Config A-D results.\n")
        
    # Master Table
    csv_path = os.path.join(OUTPUT_DIR, "master_comparison.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Stage", "Method", "Accuracy", "Precision", "Recall", "F1", "Latency", "FPS", "Recommended"])
        writer.writerow(["Architecture", "Config A-D", "N/A", "N/A", "N/A", "N/A", "N/A", "N/A", "SEE research_results.md"])
        writer.writerow(["Object Detection", "YOLO11", "N/A", "N/A", "N/A", "N/A", "N/A", "N/A", "PENDING DATA"])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-dir", type=str, default="Snatch 1.0/Chain Snatching Videos/Snatch Theft")
    args = parser.parse_args()

    setup_directories()
    
    if not os.path.exists(args.video_dir):
        reason = f"Benchmark dataset missing at {args.video_dir}. Cannot guarantee fair scientific comparison."
        generate_not_evaluated_report("Signature", SIGNATURE_DIR, ["Single threshold", "Weighted evidence", "Rule graph", "Proposed"], reason)
        generate_not_evaluated_report("Architecture", ARCHITECTURE_DIR, ["Config A", "Config B", "Config C", "Config D"], reason)
    
    # Generate Master Output
    generate_master_report()
    
    print(f"Phase 4 and Master Research Report generated in {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
