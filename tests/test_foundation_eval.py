"""TDD tests for foundation model drift evaluation.

These tests exercise evaluate_foundation_drift() which evaluates
pretrained foundation models on drift reduction tasks. Tests follow
red-green-refactor discipline and should FAIL until implementation.

Test Coverage:
- Small dataset construction and validation
- Foundation model checkpoint creation and saving
- Evaluation execution and metrics generation
- Metrics JSON output verification
- Finite metrics validation
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from mems_ai_calibration.dataset import NpzDataset
from mems_ai_calibration.models.foundation import FoundationConfig, build_foundation


DEVICE_STR = "cuda" if torch.cuda.is_available() else "cpu"


def _small_foundation_dataset(n: int = 500, seq_len: int = 50) -> NpzDataset:
    """Build a small synthetic dataset for foundation model evaluation.

    Args:
        n: Total number of timesteps.
        seq_len: Sequence length (must be < n for windowing).

    Returns:
        NpzDataset with synthetic gyro bias and motion.
    """
    rng = np.random.default_rng(42)

    # Synthetic bias: constant + slow drift + noise
    t = np.arange(n, dtype=np.float64) * 0.01  # 100 Hz
    bias_base = 0.02  # 2 deg/s baseline
    bias_drift = 0.01 * np.sin(2 * np.pi * t / (n * 0.01))  # slow sinusoidal drift
    bias = np.zeros((n, 3), dtype=np.float64)
    bias[:, 0] = bias_base + bias_drift + rng.standard_normal(n) * 0.001
    bias[:, 1] = 0.015 + rng.standard_normal(n) * 0.001
    bias[:, 2] = 0.01 + rng.standard_normal(n) * 0.001

    # True angular velocity: sinusoidal rotation
    omega_true = np.zeros((n, 3), dtype=np.float64)
    omega_true[:, 2] = 0.5 * np.sin(2 * np.pi * t / 2.0)  # 2s period

    # Measured = true + bias + measurement noise
    omega_meas = omega_true + bias + rng.standard_normal((n, 3)) * 0.002

    # Accelerometer: gravity + small noise
    acc_true = np.tile([0.0, 0.0, -9.81], (n, 1))
    acc_true += rng.standard_normal((n, 3)) * 0.05

    # Temperature: 25°C + slow drift
    temp = 25.0 + 2.0 * np.sin(2 * np.pi * t / (n * 0.01) * 0.5) + rng.standard_normal(n) * 0.5

    # Quaternion: identity (can be integrated from omega_true if needed)
    quat_true = np.tile([1.0, 0, 0, 0], (n, 1)).astype(np.float64)

    return NpzDataset(
        t=t,
        omega_true=omega_true,
        omega_meas=omega_meas,
        acc_true=acc_true,
        temp=temp,
        quat_true=quat_true,
        bias_true=bias,
    )


def _save_small_foundation_checkpoint(tmp_path: Path, seq_len: int = 50) -> tuple[Path, Path]:
    """Create and save a small foundation model checkpoint.

    This creates a minimal foundation model with realistic architecture
    but small dimensions for fast testing.

    Args:
        tmp_path: Directory to save checkpoint.
        seq_len: Sequence length for the model.

    Returns:
        Tuple of (model_checkpoint_path, normalizer_path).
    """
    # Ensure directory exists
    tmp_path.mkdir(parents=True, exist_ok=True)

    cfg = FoundationConfig(
        input_dim=6,
        d_model=32,
        n_heads=2,
        n_layers=2,
        dropout=0.1,
        max_seq_len=seq_len + 10,  # Extra buffer
        output_dim=3,
        use_cls_token=True,
    )

    model = build_foundation(cfg)

    # Save model checkpoint
    ckpt_path = tmp_path / "foundation_model.pt"
    torch.save(model.state_dict(), ckpt_path)

    # Create a dummy normalizer (foundation models use raw sequences, but
    # evaluation pipeline may still expect normalizer for feature preprocessing)
    normalizer_path = tmp_path / "normalizer.npz"
    rng = np.random.default_rng(42)
    mu = rng.standard_normal(6) * 0.1  # Small offset
    sigma = np.ones(6) + rng.standard_normal(6) * 0.1  # Near 1.0
    np.savez(normalizer_path, mu=mu, sigma=sigma)

    return ckpt_path, normalizer_path


class TestFoundationEvalDatasetConstruction:
    """Test dataset construction for foundation evaluation."""

    def test_small_dataset_has_correct_length(self):
        """Dataset should have exactly n timesteps."""
        ds = _small_foundation_dataset(n=500)
        assert len(ds.t) == 500
        assert ds.omega_meas.shape[0] == 500
        assert ds.bias_true.shape[0] == 500

    def test_small_dataset_has_bias_variation(self):
        """Bias should vary over time (not constant)."""
        ds = _small_foundation_dataset(n=500)
        bias_x = ds.bias_true[:, 0]
        # Should have meaningful variation (std > 1e-4)
        assert np.std(bias_x) > 1e-4

    def test_small_dataset_has_nonzero_motion(self):
        """True angular velocity should be non-zero."""
        ds = _small_foundation_dataset(n=500)
        omega_norm = np.linalg.norm(ds.omega_true, axis=1)
        # At least some timesteps should have motion
        assert np.sum(omega_norm > 0.01) > 100


class TestFoundationCheckpointConstruction:
    """Test foundation model checkpoint creation."""

    def test_checkpoint_is_created(self, tmp_path):
        """Checkpoint file should be created."""
        ckpt_path, _ = _save_small_foundation_checkpoint(tmp_path)
        assert ckpt_path.exists()

    def test_normalizer_is_created(self, tmp_path):
        """Normalizer file should be created."""
        _, norm_path = _save_small_foundation_checkpoint(tmp_path)
        assert norm_path.exists()

    def test_checkpoint_can_be_loaded(self, tmp_path):
        """Checkpoint should be loadable with torch.load."""
        ckpt_path, _ = _save_small_foundation_checkpoint(tmp_path)
        state_dict = torch.load(ckpt_path, map_location="cpu")
        assert isinstance(state_dict, dict)
        assert len(state_dict) > 0

    def test_normalizer_has_required_keys(self, tmp_path):
        """Normalizer should contain mu and sigma."""
        _, norm_path = _save_small_foundation_checkpoint(tmp_path)
        norm = np.load(norm_path)
        assert "mu" in norm
        assert "sigma" in norm


class TestEvaluateFoundationDrift:
    """Test evaluate_foundation_drift() function with EvalConfig interface.

    These tests define a desired API: evaluate_foundation_drift() should accept
    an EvalConfig object and normalizer path to match the interface of 
    evaluate_drift(). Tests WILL FAIL until this interface is implemented.
    
    This is intentional TDD practice: write tests first, then implement.
    
    Current signature: evaluate_foundation_drift(ds, seq_len, ckpt, outdir, ...)
    Desired signature: evaluate_foundation_drift(ds, cfg, ckpt, normalizer, outdir)
    """

    def test_function_exists(self):
        """evaluate_foundation_drift should be importable."""
        # This test will pass (function exists)
        from mems_ai_calibration.evaluation import evaluate_foundation_drift  # noqa: F401

    def test_produces_all_metric_keys(self, tmp_path):
        """Evaluation should return all expected metrics."""
        from mems_ai_calibration.evaluation import (
            EvalConfig,
            evaluate_foundation_drift,
        )

        ds = _small_foundation_dataset(n=500)
        ckpt_path, norm_path = _save_small_foundation_checkpoint(tmp_path / "model")

        cfg = EvalConfig(
            window=50,  # Used as seq_len for foundation model
            hidden=[32],  # Not used for foundation, but required by EvalConfig
            dropout=0.1,
            device=DEVICE_STR,
            plot=False,
            model_type="foundation",
        )

        metrics = evaluate_foundation_drift(
            ds, cfg, ckpt_path, norm_path, outdir=tmp_path / "eval"
        )

        expected_keys = {
            "baseline_final_deg",
            "corrected_final_deg",
            "baseline_rms_deg",
            "corrected_rms_deg",
            "improvement_pct",
        }
        assert set(metrics.keys()) == expected_keys

    def test_metrics_are_finite(self, tmp_path):
        """All metrics should be finite (not NaN or inf)."""
        from mems_ai_calibration.evaluation import (
            EvalConfig,
            evaluate_foundation_drift,
        )

        ds = _small_foundation_dataset(n=500)
        ckpt_path, norm_path = _save_small_foundation_checkpoint(tmp_path / "model")

        cfg = EvalConfig(
            window=50,
            hidden=[32],
            dropout=0.1,
            device=DEVICE_STR,
            plot=False,
            model_type="foundation",
        )

        metrics = evaluate_foundation_drift(
            ds, cfg, ckpt_path, norm_path, outdir=tmp_path / "eval"
        )

        for key, val in metrics.items():
            assert np.isfinite(val), f"{key} is not finite: {val}"

    def test_metrics_json_is_written(self, tmp_path):
        """Metrics should be written to metrics.json."""
        from mems_ai_calibration.evaluation import (
            EvalConfig,
            evaluate_foundation_drift,
        )

        ds = _small_foundation_dataset(n=500)
        ckpt_path, norm_path = _save_small_foundation_checkpoint(tmp_path / "model")

        cfg = EvalConfig(
            window=50,
            hidden=[32],
            dropout=0.1,
            device=DEVICE_STR,
            plot=False,
            model_type="foundation",
        )

        evaluate_foundation_drift(
            ds, cfg, ckpt_path, norm_path, outdir=tmp_path / "eval"
        )

        metrics_path = tmp_path / "eval" / "metrics.json"
        assert metrics_path.exists(), "metrics.json not written"

        # Verify JSON is valid
        loaded = json.loads(metrics_path.read_text())
        assert isinstance(loaded, dict)
        assert "improvement_pct" in loaded

    def test_baseline_has_positive_error(self, tmp_path):
        """Baseline drift should have positive error (uncorrected)."""
        from mems_ai_calibration.evaluation import (
            EvalConfig,
            evaluate_foundation_drift,
        )

        ds = _small_foundation_dataset(n=500)
        ckpt_path, norm_path = _save_small_foundation_checkpoint(tmp_path / "model")

        cfg = EvalConfig(
            window=50,
            hidden=[32],
            dropout=0.1,
            device=DEVICE_STR,
            plot=False,
            model_type="foundation",
        )

        metrics = evaluate_foundation_drift(
            ds, cfg, ckpt_path, norm_path, outdir=tmp_path / "eval"
        )

        assert metrics["baseline_final_deg"] > 0

    def test_corrected_error_is_nonnegative(self, tmp_path):
        """Corrected error should be non-negative (can't be negative error)."""
        from mems_ai_calibration.evaluation import (
            EvalConfig,
            evaluate_foundation_drift,
        )

        ds = _small_foundation_dataset(n=500)
        ckpt_path, norm_path = _save_small_foundation_checkpoint(tmp_path / "model")

        cfg = EvalConfig(
            window=50,
            hidden=[32],
            dropout=0.1,
            device=DEVICE_STR,
            plot=False,
            model_type="foundation",
        )

        metrics = evaluate_foundation_drift(
            ds, cfg, ckpt_path, norm_path, outdir=tmp_path / "eval"
        )

        assert metrics["corrected_final_deg"] >= 0

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_evaluation_on_gpu(self, tmp_path):
        """Foundation evaluation should work on GPU."""
        from mems_ai_calibration.evaluation import (
            EvalConfig,
            evaluate_foundation_drift,
        )

        ds = _small_foundation_dataset(n=500)
        ckpt_path, norm_path = _save_small_foundation_checkpoint(tmp_path / "model")

        cfg = EvalConfig(
            window=50,
            hidden=[32],
            dropout=0.1,
            device="cuda",
            plot=False,
            model_type="foundation",
        )

        metrics = evaluate_foundation_drift(
            ds, cfg, ckpt_path, norm_path, outdir=tmp_path / "eval"
        )

        assert np.isfinite(metrics["improvement_pct"])

    def test_handles_variable_sequence_length(self, tmp_path):
        """Should handle different sequence lengths."""
        from mems_ai_calibration.evaluation import (
            EvalConfig,
            evaluate_foundation_drift,
        )

        # Test with longer dataset and different seq_len
        ds = _small_foundation_dataset(n=1000, seq_len=100)
        ckpt_path, norm_path = _save_small_foundation_checkpoint(tmp_path / "model", seq_len=100)

        cfg = EvalConfig(
            window=100,  # seq_len
            hidden=[32],
            dropout=0.1,
            device=DEVICE_STR,
            plot=False,
            model_type="foundation",
        )

        metrics = evaluate_foundation_drift(
            ds, cfg, ckpt_path, norm_path, outdir=tmp_path / "eval"
        )

        assert np.isfinite(metrics["improvement_pct"])


class TestFoundationEvalEdgeCases:
    """Test edge cases and error handling."""

    def test_missing_checkpoint_raises_error(self, tmp_path):
        """Should raise error if checkpoint doesn't exist."""
        from mems_ai_calibration.evaluation import (
            EvalConfig,
            evaluate_foundation_drift,
        )

        ds = _small_foundation_dataset(n=200)
        _, norm_path = _save_small_foundation_checkpoint(tmp_path / "model")

        cfg = EvalConfig(
            window=50,
            hidden=[32],
            dropout=0.1,
            device=DEVICE_STR,
            plot=False,
            model_type="foundation",
        )

        with pytest.raises(FileNotFoundError):
            evaluate_foundation_drift(
                ds, cfg, tmp_path / "nonexistent.pt", norm_path, outdir=tmp_path / "eval"
            )

    def test_missing_normalizer_raises_error(self, tmp_path):
        """Should raise error if normalizer doesn't exist."""
        from mems_ai_calibration.evaluation import (
            EvalConfig,
            evaluate_foundation_drift,
        )

        ds = _small_foundation_dataset(n=200)
        ckpt_path, _ = _save_small_foundation_checkpoint(tmp_path / "model")

        cfg = EvalConfig(
            window=50,
            hidden=[32],
            dropout=0.1,
            device=DEVICE_STR,
            plot=False,
            model_type="foundation",
        )

        with pytest.raises(FileNotFoundError):
            evaluate_foundation_drift(
                ds, cfg, ckpt_path, tmp_path / "nonexistent.npz", outdir=tmp_path / "eval"
            )

    def test_very_short_dataset_handles_gracefully(self, tmp_path):
        """Should handle very short datasets without crashing."""
        from mems_ai_calibration.evaluation import (
            EvalConfig,
            evaluate_foundation_drift,
        )

        # Very short dataset (barely enough for one window)
        ds = _small_foundation_dataset(n=60, seq_len=50)
        ckpt_path, norm_path = _save_small_foundation_checkpoint(tmp_path / "model", seq_len=50)

        cfg = EvalConfig(
            window=50,
            hidden=[32],
            dropout=0.1,
            device=DEVICE_STR,
            plot=False,
            model_type="foundation",
        )

        # Should either succeed or raise a clear error (not crash)
        try:
            metrics = evaluate_foundation_drift(
                ds, cfg, ckpt_path, norm_path, outdir=tmp_path / "eval"
            )
            assert np.isfinite(metrics["improvement_pct"])
        except ValueError as e:
            # Acceptable to raise ValueError for too-short dataset
            assert "short" in str(e).lower() or "length" in str(e).lower()
