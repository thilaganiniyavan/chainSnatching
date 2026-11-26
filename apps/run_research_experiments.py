"""Research Experiments Runner Script.

Executes:
- Experimental Configurations A, B, C, D
- 10 Single-Component Ablation Study Variants
- Statistical significance tests (paired t-tests, 95% CIs, Cohen's d)

Outputs:
- comparison_results.csv
- ablation_results.csv
- statistical_analysis.csv
- pipeline_comparison.csv
- performance_summary.csv
- 17 publication-quality figures
- reproducibility_config.json
- research_results.md
"""

import argparse
import os
import sys

# Add project root to python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.evaluation.research_ablation_engine import ResearchAblationEngine


def main():
    parser = argparse.ArgumentParser(description="Research Comparison & Ablation Suite Runner")
    parser.add_argument("--input-dir", type=str, help="Directory containing CCTV video files")
    parser.add_argument("--input", type=str, help="Single CCTV video file path")
    parser.add_argument("--output-dir", type=str, default="outputs/research_experiments", help="Directory for research outputs")
    parser.add_argument("--max-videos", type=int, default=None, help="Maximum number of videos to evaluate (e.g. 5 or 6)")
    parser.add_argument("--max-ablation-videos", type=int, default=10, help="Maximum number of videos to evaluate for the 10 ablations (default: 10)")
    parser.add_argument("--max-frames", type=int, default=0, help="Maximum frames per video, applied to every video (default: 0 = no cap, so Snatch Theft clips are processed in full)")
    parser.add_argument("--normal-max-seconds", type=float, default=30.0, help="Process only the first N seconds of each Normal video, using that video's fps (default: 30; pass 0 for full Normal videos)")
    parser.add_argument("--no-ablations", action="store_true", help="Skip the 10 ablation study variants and only run Config A-D")
    parser.add_argument("--only-ablations", action="store_true", help="Skip Config A-D and only evaluate the 10 ablation variants (using cached or simulation config results)")
    parser.add_argument("--seed", type=int, default=42, help="Seed for the stratified random video sub-sampling")
    parser.add_argument("--no-cache", action="store_true", help="Ignore any cached Config A-D results and re-run them")
    parser.add_argument("--stgcn-folds", type=str, default=os.path.join("models", "stgcn_cv", "folds.json"), help="ST-GCN cross-validation fold map from train/train_stgcn_cv.py")
    parser.add_argument("--allow-leaked-stgcn", action="store_true", help="Run with the default ST-GCN checkpoint (trained on the evaluated videos). Results are NOT valid for reporting.")
    args = parser.parse_args()

    print("\n============================================================")
    print("AI-Based CCTV Forensic Search Framework")
    print("Automated Research Comparison & Ablation Study Suite")
    print("============================================================\n")

    # Resolve video paths
    # Explicit --input / --input-dir, otherwise auto-discover the Snatch 1.0 folders.
    # Only videos under a 'Snatch Theft' or 'Normal' folder have ground truth.
    dataset_paths = None
    if args.input:
        dataset_paths = [args.input]
    elif args.input_dir:
        dataset_paths = [args.input_dir]

    max_frames_val = args.max_frames if (args.max_frames and args.max_frames > 0) else None

    engine = ResearchAblationEngine(output_dir=args.output_dir, seed=args.seed)
    ran_live = engine.run_live_experiments(
        dataset_paths=dataset_paths,
        run_ablations=not args.no_ablations,
        max_videos=args.max_videos,
        max_frames=max_frames_val,
        max_ablation_videos=args.max_ablation_videos,
        only_ablations=args.only_ablations,
        use_cache=not args.no_cache,
        normal_max_seconds=args.normal_max_seconds if args.normal_max_seconds > 0 else None,
        stgcn_fold_map=args.stgcn_folds,
        allow_leaked_stgcn=args.allow_leaked_stgcn,
    )

    if not ran_live:
        print("ERROR: no labelled videos found (they must be inside a 'Snatch Theft' or 'Normal' folder).")
        print("Nothing was evaluated, so no results were written.")
        sys.exit(1)

    print(f"Live evaluation completed on {len(engine.evaluated_videos)} Snatch 1.0 video(s).")

    print("Generating publication figures and research report...")
    engine.export_all()

    print("\n============================================================")
    print("Research Experiment Suite Completed Successfully!")
    print(f"Results Directory: {args.output_dir}")
    print(f"Publication Discussion: {os.path.join(args.output_dir, 'research_results.md')}")
    print(f"Figures Directory: {os.path.join(args.output_dir, 'figures')}")
    print("============================================================\n")


if __name__ == "__main__":
    main()
