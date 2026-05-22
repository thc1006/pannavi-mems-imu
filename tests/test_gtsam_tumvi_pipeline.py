"""TDD RED tests: GTSAM-smoothed TUM-VI end-to-end pipeline.

These tests define the success criteria for the GTSAM smoothing approach
to fix the TUM-VI supervised learning failure (bias_true noise too high).

Tests in this file require:
- data/tumvi_room1.npz (raw converted)
- data/tumvi_room1_gtsam.npz (GTSAM smoothed) — created in GREEN phase
- configs/tumvi_mlp_gtsam.yaml — created in GREEN phase
- configs/tumvi_lstm_gtsam.yaml — created in GREEN phase
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mems_ai_calibration.dataset import NpzDataset

DATA_DIR = Path("data")
CONFIG_DIR = Path("configs")

RAW_ROOM1 = DATA_DIR / "tumvi_room1.npz"
GTSAM_ROOM1 = DATA_DIR / "tumvi_room1_gtsam.npz"
MLP_GTSAM_CONFIG = CONFIG_DIR / "tumvi_mlp_gtsam.yaml"
LSTM_GTSAM_CONFIG = CONFIG_DIR / "tumvi_lstm_gtsam.yaml"


# ---------------------------------------------------------------------------
# Prerequisite checks
# ---------------------------------------------------------------------------

needs_raw = pytest.mark.skipif(
    not RAW_ROOM1.exists(), reason="data/tumvi_room1.npz not found"
)
needs_gtsam = pytest.mark.skipif(
    not GTSAM_ROOM1.exists(), reason="data/tumvi_room1_gtsam.npz not found (run smooth_tumvi.py)"
)


# ---------------------------------------------------------------------------
# Test 1: GTSAM smoothed file exists and has correct contract
# ---------------------------------------------------------------------------

@needs_gtsam
class TestGtsamOutputContract:
    def test_gtsam_file_exists(self):
        """GTSAM smoothed NPZ file must exist."""
        assert GTSAM_ROOM1.exists()

    def test_gtsam_loads_as_npz_dataset(self):
        """Smoothed file must conform to NpzDataset contract."""
        ds = NpzDataset.load(GTSAM_ROOM1)
        assert ds.t.ndim == 1
        assert ds.omega_true.shape[1] == 3
        assert ds.omega_meas.shape[1] == 3
        assert ds.acc_true.shape[1] == 3
        assert ds.temp.ndim == 1
        assert ds.quat_true.shape[1] == 4
        assert ds.bias_true.shape[1] == 3

    def test_gtsam_same_sample_count_as_raw(self):
        """Smoothed dataset must have same number of samples as raw."""
        ds_raw = NpzDataset.load(RAW_ROOM1)
        ds_gtsam = NpzDataset.load(GTSAM_ROOM1)
        assert len(ds_gtsam.t) == len(ds_raw.t)

    def test_gtsam_timestamps_unchanged(self):
        """Timestamps must be identical (smoothing doesn't change time)."""
        ds_raw = NpzDataset.load(RAW_ROOM1)
        ds_gtsam = NpzDataset.load(GTSAM_ROOM1)
        np.testing.assert_array_equal(ds_gtsam.t, ds_raw.t)

    def test_gtsam_omega_meas_unchanged(self):
        """Raw gyro measurements must not be modified by smoothing."""
        ds_raw = NpzDataset.load(RAW_ROOM1)
        ds_gtsam = NpzDataset.load(GTSAM_ROOM1)
        np.testing.assert_array_equal(ds_gtsam.omega_meas, ds_raw.omega_meas)

    def test_gtsam_quaternions_unit_norm(self):
        """Smoothed quaternions must be unit norm."""
        ds = NpzDataset.load(GTSAM_ROOM1)
        norms = np.linalg.norm(ds.quat_true, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-5)


# ---------------------------------------------------------------------------
# Test 2: GTSAM noise reduction (the key hypothesis)
# ---------------------------------------------------------------------------

@needs_gtsam
@needs_raw
class TestGtsamNoiseReduction:
    def test_bias_std_reduced_at_least_3x(self):
        """GTSAM smoothing must reduce bias_true std by at least 3x.

        Raw bias_true std ≈ 2.46 rad/s. After GTSAM, we expect < 0.82 rad/s.
        A 3x reduction is a conservative target.
        """
        ds_raw = NpzDataset.load(RAW_ROOM1)
        ds_gtsam = NpzDataset.load(GTSAM_ROOM1)

        raw_std = np.std(ds_raw.bias_true)
        gtsam_std = np.std(ds_gtsam.bias_true)

        reduction = raw_std / max(gtsam_std, 1e-10)
        assert reduction >= 3.0, (
            f"Noise reduction {reduction:.1f}x < 3x "
            f"(raw={raw_std:.4f}, gtsam={gtsam_std:.4f})"
        )

    def test_bias_mean_preserved(self):
        """Mean bias should be roughly preserved (not shifted by smoothing).

        The true bias is small (~0.01 rad/s), so the smoothed mean should
        be closer to zero than the raw mean, or at least not much larger.
        """
        ds_gtsam = NpzDataset.load(GTSAM_ROOM1)
        bias_mean = np.abs(np.mean(ds_gtsam.bias_true, axis=0))
        # Each axis mean should be < 0.5 rad/s (generous bound)
        assert np.all(bias_mean < 0.5), f"Bias mean too large: {bias_mean}"

    def test_omega_true_smoother(self):
        """GTSAM omega_true should have less high-freq noise than raw."""
        ds_raw = NpzDataset.load(RAW_ROOM1)
        ds_gtsam = NpzDataset.load(GTSAM_ROOM1)

        # Compare std of first-differences (proxy for high-freq noise)
        raw_diff_std = np.std(np.diff(ds_raw.omega_true, axis=0))
        gtsam_diff_std = np.std(np.diff(ds_gtsam.omega_true, axis=0))

        assert gtsam_diff_std < raw_diff_std, (
            f"GTSAM omega_true not smoother: diff_std {gtsam_diff_std:.4f} >= {raw_diff_std:.4f}"
        )


# ---------------------------------------------------------------------------
# Test 3: GTSAM-specific configs exist
# ---------------------------------------------------------------------------

class TestGtsamConfigs:
    def test_mlp_gtsam_config_exists(self):
        """MLP config for GTSAM-smoothed data must exist."""
        assert MLP_GTSAM_CONFIG.exists(), f"{MLP_GTSAM_CONFIG} not found"

    def test_lstm_gtsam_config_exists(self):
        """LSTM config for GTSAM-smoothed data must exist."""
        assert LSTM_GTSAM_CONFIG.exists(), f"{LSTM_GTSAM_CONFIG} not found"

    def test_mlp_config_has_smooth_param(self):
        """GTSAM config must have a smooth parameter."""
        import yaml

        cfg = yaml.safe_load(MLP_GTSAM_CONFIG.read_text())
        smooth = cfg["mlp"]["smooth"]
        assert 0.0 < smooth <= 1.0, f"smooth={smooth} out of range"


# ---------------------------------------------------------------------------
# Test 4: Training on GTSAM-smoothed data produces positive improvement
# ---------------------------------------------------------------------------

@needs_gtsam
class TestGtsamTrainingImprovement:
    """Training MLP on GTSAM-smoothed TUM-VI must achieve positive improvement.

    The original pipeline on raw TUM-VI produced -981% (MLP) and -1052% (LSTM).
    After GTSAM smoothing, we require improvement > 0% (corrected < baseline).
    """

    def test_mlp_positive_improvement(self):
        """MLP trained on GTSAM-smoothed data must produce improvement > 0%."""
        results_path = Path("runs/gtsam_tumvi_room1/mlp/metrics.json")
        if not results_path.exists():
            pytest.skip("MLP GTSAM results not yet computed (run compare_models.py)")

        import json
        metrics = json.loads(results_path.read_text())
        improvement = metrics["improvement_pct"]
        assert improvement > 0.0, (
            f"MLP improvement {improvement:.1f}% not positive "
            f"(baseline={metrics['baseline_final_deg']:.1f}°, "
            f"corrected={metrics['corrected_final_deg']:.1f}°)"
        )

    def test_lstm_positive_improvement(self):
        """LSTM trained on GTSAM-smoothed data must produce improvement > 0%."""
        results_path = Path("runs/gtsam_tumvi_room1/lstm/metrics.json")
        if not results_path.exists():
            pytest.skip("LSTM GTSAM results not yet computed (run compare_models.py)")

        import json
        metrics = json.loads(results_path.read_text())
        improvement = metrics["improvement_pct"]
        assert improvement > 0.0, (
            f"LSTM improvement {improvement:.1f}% not positive "
            f"(baseline={metrics['baseline_final_deg']:.1f}°, "
            f"corrected={metrics['corrected_final_deg']:.1f}°)"
        )

    def test_corrected_error_less_than_50_deg(self):
        """Corrected final error should be reasonable (< 50°).

        Raw baseline is ~7°. Even a modest improvement should keep us < 50°.
        This catches catastrophic failures where the model diverges.
        """
        results_path = Path("runs/gtsam_tumvi_room1/mlp/metrics.json")
        if not results_path.exists():
            pytest.skip("MLP GTSAM results not yet computed")

        import json
        metrics = json.loads(results_path.read_text())
        assert metrics["corrected_final_deg"] < 50.0, (
            f"Corrected error {metrics['corrected_final_deg']:.1f}° too large"
        )
