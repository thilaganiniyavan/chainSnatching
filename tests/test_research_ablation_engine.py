"""Unit tests for the StatisticalAnalyzer and ResearchAblationEngine modules.

Tests cover:
- Statistical summary calculation (mean, median, std dev, 95% CIs)
- Paired t-test and Cohen's d effect size calculation
- Recording configuration and ablation runs
- Exporting CSVs, figures and research_results.md from recorded live results only
- ROC-AUC tie handling, McNemar test, Wilson CIs, stratified sampling
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pytest

from src.evaluation.statistical_analyzer import StatisticalAnalyzer
from src.evaluation.research_ablation_engine import ResearchAblationEngine, CONFIG_NAMES, ABLATION_VARIANTS


# ======================================================================
# StatisticalAnalyzer Tests
# ======================================================================

class TestStatisticalAnalyzer:

    def test_compute_summary_statistics(self):
        vals = [0.90, 0.92, 0.94, 0.91, 0.93]
        stats = StatisticalAnalyzer.compute_summary_statistics(vals)

        assert stats["mean"] == 0.92
        assert stats["median"] == 0.92
        assert stats["std_dev"] > 0.0
        assert stats["ci_lower"] < stats["mean"] < stats["ci_upper"]

    def test_compute_paired_comparison(self):
        proposed = [0.94, 0.92, 0.96]
        baseline = [0.65, 0.67, 0.70]

        comp = StatisticalAnalyzer.compute_paired_comparison(proposed, baseline)
        assert comp["is_significant"] is True
        assert comp["cohens_d"] > 1.0
        assert comp["effect_size_label"] in ("Large", "Medium")


# ======================================================================
# ResearchAblationEngine Tests
# ======================================================================

class TestResearchAblationEngine:

    ROOT = "Snatch 1.0/Chain Snatching Videos"

    def _live_row(self, name, gt, pred, score):
        return {
            "video_name": name, "ground_truth_positive": gt, "predicted_positive": pred,
            "decision_score": score, "correct": int(gt == pred), "evidence_completeness": score,
            "latency_ms": 10.0, "fps": 20.0, "frame_reduction_pct": 30.0, "processed_frames": 70,
            "total_frames": 100, "elapsed_seconds": 3.5, "ram_mb": 500.0, "cpu_pct": 40.0, "gpu_mb": 0.0,
        }

    def test_export_without_live_results_raises(self, tmp_path):
        # Regression: export_all used to silently fabricate simulated results.
        engine = ResearchAblationEngine(output_dir=str(tmp_path / "out"), seed=42)
        with pytest.raises(RuntimeError):
            engine.export_all()
        assert not os.path.exists(tmp_path / "out" / "research_results.md")

    def test_export_reports_only_recorded_data(self, tmp_path):
        from src.evaluation.research_live_evaluator import classification_metrics

        out_dir = str(tmp_path / "research_output")
        engine = ResearchAblationEngine(output_dir=out_dir, seed=42)
        data = [("1.mp4", 1, 1, 0.9), ("2.mp4", 1, 0, 0.4), ("s_11.avi", 0, 0, 0.2), ("s_12.avi", 0, 1, 0.8)]
        for name in CONFIG_NAMES:
            for v, gt, pred, sc in data:
                engine.record_run(name, self._live_row(v, gt, pred, sc))
            engine.dataset_metrics[name] = classification_metrics(
                [d[1] for d in data], [d[2] for d in data], [d[3] for d in data])
        engine.export_all()

        for f in ("comparison_results.csv", "ablation_results.csv", "statistical_analysis.csv",
                  "pipeline_comparison.csv", "performance_summary.csv", "reproducibility_config.json",
                  "research_results.md"):
            assert os.path.exists(os.path.join(out_dir, f))
        for fig in ("pipeline_comparison_diagram.png", "radar_chart.png", "roc_curves.png"):
            assert os.path.exists(os.path.join(out_dir, "figures", fig))

        report = open(os.path.join(out_dir, "research_results.md"), encoding="utf-8").read()
        assert "| 0.500 (1/2) |" in report          # precision 1/2 from the recorded rows
        assert "0.885" not in report and "0.96" not in report  # no leftover hardcoded numbers

    def test_failed_video_is_not_counted_as_true_negative(self):
        from src.evaluation.research_live_evaluator import LiveResearchEvaluator, full_spec

        ev = LiveResearchEvaluator.__new__(LiveResearchEvaluator)
        def boom(spec, path, max_frames=None):
            raise RuntimeError("decode failed")
        ev.evaluate_video = boom
        rows, metrics = ev.evaluate_spec_on_videos(full_spec("D"), [f"{self.ROOT}/Normal/s_11.avi"])
        assert rows[0]["error"].startswith("RuntimeError")
        assert metrics["n_failed"] == 1 and metrics["tn"] == 0 and metrics["n_videos"] == 0


class TestStatisticsHelpers:

    def test_roc_auc_is_independent_of_tie_order(self):
        from src.evaluation.research_live_evaluator import binary_roc_auc
        # All scores tied -> AUC must be exactly 0.5 whatever the video order.
        assert binary_roc_auc([1, 1, 0, 0], [0.8] * 4) == 0.5
        assert binary_roc_auc([0, 0, 1, 1], [0.8] * 4) == 0.5
        assert binary_roc_auc([1, 0], [0.9, 0.1]) == 1.0
        assert binary_roc_auc([1, 1, 0], [0.8, 0.4, 0.8]) == 0.25

    def test_mcnemar_exact(self):
        from src.evaluation.research_ablation_engine import mcnemar_exact
        assert mcnemar_exact([1, 1, 0], [1, 1, 0])["p_value"] == 1.0
        res = mcnemar_exact([1] * 10, [0] * 10)  # b=10, c=0
        assert res["b_only_first_correct"] == 10 and res["p_value"] == pytest.approx(2 / 1024, abs=1e-6)

    def test_wilson_interval_contains_estimate(self):
        from src.evaluation.research_ablation_engine import wilson_interval
        lo, hi = wilson_interval(4, 7)
        assert lo < 4 / 7 < hi and 0.0 <= lo and hi <= 1.0

    def test_stratified_sample_is_seeded_and_keeps_both_classes(self):
        from src.evaluation.research_ablation_engine import stratified_sample
        root = "Snatch 1.0/Chain Snatching Videos"
        vids = [f"{root}/Snatch Theft/{i}.mp4" for i in range(35)] + [f"{root}/Normal/s_{i}.avi" for i in range(7)]
        a = stratified_sample(vids, 10, seed=42)
        assert a == stratified_sample(vids, 10, seed=42)
        assert len(a) == 10
        assert 1 <= sum("/Normal/" in v for v in a) <= 3
        assert stratified_sample(vids, 0, seed=1) == vids


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


class TestNormalVideoTimeCap:

    @staticmethod
    def _write_video(path, n_frames=100, fps=25.0):
        import cv2
        import numpy as np
        os.makedirs(os.path.dirname(path), exist_ok=True)
        w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), fps, (64, 48))
        for i in range(n_frames):
            w.write(np.full((48, 64, 3), i % 255, dtype=np.uint8))
        w.release()

    def _evaluate(self, path, normal_max_seconds):
        from src.evaluation.research_live_evaluator import LiveResearchEvaluator, PipelineSpec

        class NoDetections:
            def detect(self, frame):
                return []

        ev = LiveResearchEvaluator(detector=NoDetections(), normal_max_seconds=normal_max_seconds)
        spec = PipelineSpec(name="bare", use_motion=False, use_semantic_filter=False, use_tracking=False)
        return ev.evaluate_video(spec, path)

    def test_normal_video_is_capped_by_seconds(self, tmp_path):
        path = str(tmp_path / "Normal" / "n.avi")
        self._write_video(path, n_frames=100, fps=25.0)
        row = self._evaluate(path, normal_max_seconds=2.0)  # 2 s * 25 fps = 50 frames
        assert row["processed_frames"] == 50

    def test_snatch_video_is_not_capped(self, tmp_path):
        path = str(tmp_path / "Snatch Theft" / "s.avi")
        self._write_video(path, n_frames=100, fps=25.0)
        row = self._evaluate(path, normal_max_seconds=2.0)
        assert row["processed_frames"] == 100
