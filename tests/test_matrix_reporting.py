from __future__ import annotations

import json
from pathlib import Path

from mems_ai_calibration.matrix_reporting import (
    aggregate_matrix_report,
    write_matrix_report_artifacts,
)


def _write_cv_report(path: Path, mean_final: float, mean_improve: float) -> None:
    mean_baseline = 10.0
    payload = {
        "mean_baseline_final_deg": mean_baseline,
        "mean_final_error_deg": mean_final,
        "global_improvement_pct": (mean_baseline - mean_final) / mean_baseline * 100.0,
        "mean_improvement_pct": mean_improve,
        "std_final_error_deg": 0.1,
        "ci_95_lower": mean_final - 0.05,
        "ci_95_upper": mean_final + 0.05,
        "n_folds": 5,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_aggregate_and_write_matrix_reports(tmp_path: Path) -> None:
    matrix_dir = tmp_path / "runs" / "mx1"
    e1_dir = matrix_dir / "exp_base"
    e2_dir = matrix_dir / "exp_pinn"
    e3_dir = matrix_dir / "exp_ood0"
    e4_dir = matrix_dir / "exp_ood1"
    for d in (e1_dir, e2_dir, e3_dir, e4_dir):
        d.mkdir(parents=True, exist_ok=True)

    _write_cv_report(e1_dir / "cv_report.json", mean_final=2.0, mean_improve=70.0)
    _write_cv_report(e2_dir / "cv_report.json", mean_final=1.5, mean_improve=75.0)
    _write_cv_report(e3_dir / "cv_report.json", mean_final=2.2, mean_improve=65.0)
    _write_cv_report(e4_dir / "cv_report.json", mean_final=2.1, mean_improve=66.0)

    manifest = {
        "matrix_id": "mx1",
        "n_experiments": 4,
        "experiments": [
            {
                "exp_id": "exp_base",
                "dataset": "euroc",
                "model_type": "lstm",
                "loss_fn": "mse",
                "physics_mode": "none",
                "ood_enabled": False,
                "seed": 42,
                "sequence_subset": ["V1_02", "V1_03"],
                "room_subset": None,
                "run_outdir": str(e1_dir),
            },
            {
                "exp_id": "exp_pinn",
                "dataset": "euroc",
                "model_type": "lstm",
                "loss_fn": "mse",
                "physics_mode": "pinn",
                "ood_enabled": False,
                "seed": 42,
                "sequence_subset": ["V1_02", "V1_03"],
                "room_subset": None,
                "run_outdir": str(e2_dir),
            },
            {
                "exp_id": "exp_ood0",
                "dataset": "tumvi",
                "model_type": "mlp",
                "loss_fn": "huber",
                "physics_mode": "none",
                "ood_enabled": False,
                "seed": 42,
                "sequence_subset": None,
                "room_subset": ["room2", "room3"],
                "run_outdir": str(e3_dir),
            },
            {
                "exp_id": "exp_ood1",
                "dataset": "tumvi",
                "model_type": "mlp",
                "loss_fn": "huber",
                "physics_mode": "none",
                "ood_enabled": True,
                "seed": 42,
                "sequence_subset": None,
                "room_subset": ["room2", "room3"],
                "run_outdir": str(e4_dir),
            },
        ],
    }

    report = aggregate_matrix_report(manifest, matrix_dir)
    assert report["matrix_id"] == "mx1"
    assert report["n_completed_experiments"] == 4
    assert "euroc" in report["best_by_dataset"]
    assert "tumvi" in report["best_by_dataset"]
    assert len(report["hypothesis_tests"]["pinn_vs_base"]) >= 1
    assert len(report["hypothesis_tests"]["ood_vs_noood"]) >= 1
    assert "p_value_holm" in report["hypothesis_tests"]["pinn_vs_base"][0]
    assert "significant_0_05_holm" in report["hypothesis_tests"]["ood_vs_noood"][0]

    write_matrix_report_artifacts(report, matrix_dir)
    assert (matrix_dir / "matrix_stats_full.json").exists()
    assert (matrix_dir / "matrix_metrics.csv").exists()
    assert (matrix_dir / "matrix_report.md").exists()
    csv_text = (matrix_dir / "matrix_metrics.csv").read_text(encoding="utf-8")
    assert "global_improvement_pct" in csv_text
    md_text = (matrix_dir / "matrix_report.md").read_text(encoding="utf-8")
    assert "global_improvement_pct" in md_text
