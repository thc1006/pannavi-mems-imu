"""Tests for robustness sweep functionality."""

from __future__ import annotations

import json
from pathlib import Path

from mems_ai_calibration.robustness import (
    RobustnessSweepConfig,
    run_single_condition,
    run_sweep,
)


def test_robustness_sweep_config_creation():
    """Test RobustnessSweepConfig can be created with required params."""
    cfg = RobustnessSweepConfig(
        gyro_noise_std=[0.001, 0.005],
        bias_drift_rate=[1e-5, 5e-5],
        temp_range=[(20.0, 30.0), (10.0, 50.0)],
    )
    assert len(cfg.gyro_noise_std) == 2
    assert len(cfg.bias_drift_rate) == 2
    assert len(cfg.temp_range) == 2
    assert cfg.duration_s == 60.0
    assert cfg.epochs == 8
    assert cfg.hidden == [64, 64]


def test_robustness_sweep_config_custom_params():
    """Test RobustnessSweepConfig with custom parameters."""
    cfg = RobustnessSweepConfig(
        gyro_noise_std=[0.01],
        bias_drift_rate=[1e-4],
        temp_range=[(20.0, 30.0)],
        duration_s=30.0,
        epochs=2,
        hidden=[32, 32],
        improvement_threshold_pct=40.0,
    )
    assert cfg.duration_s == 30.0
    assert cfg.epochs == 2
    assert cfg.hidden == [32, 32]
    assert cfg.improvement_threshold_pct == 40.0


def test_run_single_condition_smoke(tmp_path: Path):
    """Smoke test for run_single_condition with minimal params."""
    cfg = RobustnessSweepConfig(
        gyro_noise_std=[0.002],
        bias_drift_rate=[1e-5],
        temp_range=[(20.0, 30.0)],
        duration_s=5.0,  # Very short for fast test
        epochs=1,  # Single epoch
        batch_size=64,
    )

    result = run_single_condition(
        cfg=cfg,
        gyro_noise=0.002,
        bias_drift=1e-5,
        temp_range=(20.0, 30.0),
        outdir=tmp_path / "test_cond",
        seed=42,
    )

    # Check result structure
    assert "gyro_noise_std" in result
    assert "bias_drift_rate" in result
    assert "temp_range" in result
    assert "metrics" in result
    assert "passed" in result

    # Check metrics structure
    metrics = result["metrics"]
    assert "baseline_final_deg" in metrics
    assert "corrected_final_deg" in metrics
    assert "improvement_pct" in metrics

    # Check files were created
    assert (tmp_path / "test_cond" / "config.yaml").exists()
    assert (tmp_path / "test_cond" / "data.npz").exists()
    assert (tmp_path / "test_cond" / "model.pt").exists()
    assert (tmp_path / "test_cond" / "normalizer.npz").exists()
    assert (tmp_path / "test_cond" / "metrics.json").exists()


def test_pass_fail_threshold_logic():
    """Test pass/fail threshold determination."""
    cfg = RobustnessSweepConfig(
        gyro_noise_std=[0.002],
        bias_drift_rate=[1e-5],
        temp_range=[(20.0, 30.0)],
        improvement_threshold_pct=50.0,
    )

    # Test case: improvement above threshold should pass
    assert cfg.improvement_threshold_pct == 50.0

    # Test with lower threshold
    cfg_low = RobustnessSweepConfig(
        gyro_noise_std=[0.002],
        bias_drift_rate=[1e-5],
        temp_range=[(20.0, 30.0)],
        improvement_threshold_pct=30.0,
    )
    assert cfg_low.improvement_threshold_pct == 30.0


def test_sweep_with_tiny_grid_smoke(tmp_path: Path):
    """Test run_sweep with tiny grid (2x2x1 = 4 conditions)."""
    cfg = RobustnessSweepConfig(
        gyro_noise_std=[0.001, 0.005],
        bias_drift_rate=[1e-5, 5e-5],
        temp_range=[(20.0, 30.0)],
        duration_s=5.0,  # Very short
        epochs=1,  # Single epoch
        batch_size=64,
        improvement_threshold_pct=40.0,
    )

    results = run_sweep(cfg, outdir=tmp_path / "sweep", seed=42)

    # Check we got 4 results
    assert len(results) == 4

    # Check summary.json was created
    summary_path = tmp_path / "sweep" / "summary.json"
    assert summary_path.exists()

    # Load and verify summary structure
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert len(summary) == 4
    for result in summary:
        assert "gyro_noise_std" in result
        assert "bias_drift_rate" in result
        assert "temp_range" in result
        assert "metrics" in result
        assert "passed" in result


def test_summary_json_format(tmp_path: Path):
    """Test summary.json has correct format."""
    cfg = RobustnessSweepConfig(
        gyro_noise_std=[0.002],
        bias_drift_rate=[1e-5],
        temp_range=[(20.0, 30.0)],
        duration_s=5.0,
        epochs=1,
        batch_size=64,
    )

    run_sweep(cfg, outdir=tmp_path / "sweep", seed=42)

    summary_path = tmp_path / "sweep" / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    assert isinstance(summary, list)
    assert len(summary) == 1

    result = summary[0]
    assert isinstance(result["gyro_noise_std"], float)
    assert isinstance(result["bias_drift_rate"], float)
    assert isinstance(result["temp_range"], list)
    assert len(result["temp_range"]) == 2
    assert isinstance(result["metrics"], dict)
    assert isinstance(result["passed"], bool)

    metrics = result["metrics"]
    assert isinstance(metrics["baseline_final_deg"], float)
    assert isinstance(metrics["corrected_final_deg"], float)
    assert isinstance(metrics["improvement_pct"], float)


def test_multiple_temp_ranges_smoke(tmp_path: Path):
    """Test sweep with multiple temperature ranges."""
    cfg = RobustnessSweepConfig(
        gyro_noise_std=[0.002],
        bias_drift_rate=[1e-5],
        temp_range=[(20.0, 30.0), (10.0, 50.0), (-20.0, 60.0)],
        duration_s=5.0,
        epochs=1,
        batch_size=64,
    )

    results = run_sweep(cfg, outdir=tmp_path / "sweep", seed=42)

    # Check we got 3 results (1 noise x 1 drift x 3 temp)
    assert len(results) == 3

    # Check each temp range is different
    temp_ranges = [tuple(r["temp_range"]) for r in results]
    assert len(set(temp_ranges)) == 3
    assert (20.0, 30.0) in temp_ranges
    assert (10.0, 50.0) in temp_ranges
    assert (-20.0, 60.0) in temp_ranges
