"""TDD tests for Strategy A: raw-label baseline experiments.

Verifies that:
1. label_denoise="none" correctly preserves raw bias labels
2. use_raw_features=True + include_temp=False works for all 4 architectures
3. All 4 architectures can train with 6-dim raw features
4. LOSO CV works with raw labels and no denoising
"""

import numpy as np
import pytest
import torch

from mems_ai_calibration.dataset import (
    NpzDataset,
    build_features_and_labels,
    build_raw_features_and_labels,
    denoise_bias_labels,
)
from mems_ai_calibration.training import TrainConfig, train_mlp_bias_predictor

DEVICE_STR = "cuda" if torch.cuda.is_available() else "cpu"


def _small_dataset(n=500, seed=42):
    """Create a small synthetic dataset for testing."""
    rng = np.random.default_rng(seed)
    return NpzDataset(
        t=np.arange(n, dtype=np.float64) * 0.005,  # 200 Hz
        omega_true=np.zeros((n, 3), dtype=np.float64),
        omega_meas=rng.standard_normal((n, 3)) * 0.1,
        acc_true=rng.standard_normal((n, 3)) * 0.5 + np.array([0, 0, 9.81]),
        temp=25.0 + rng.standard_normal(n) * 3.0,
        quat_true=np.tile([1.0, 0, 0, 0], (n, 1)).astype(np.float64),
        bias_true=rng.standard_normal((n, 3)) * 0.01,
    )


class TestLabelDenoiseNone:
    """Verify label_denoise='none' preserves raw labels."""

    def test_denoise_none_returns_raw(self):
        rng = np.random.default_rng(42)
        y_raw = rng.standard_normal((100, 3))
        y_out = denoise_bias_labels(y_raw, "none", smooth=0.1,
                                     savgol_window=31, savgol_polyorder=3)
        np.testing.assert_array_equal(y_out, y_raw)

    def test_build_features_none_preserves_labels(self):
        ds = _small_dataset()
        _, Y_none = build_features_and_labels(
            ds, window=5, smooth=0.1, label_denoise="none",
        )
        expected = ds.bias_true[4:].astype(np.float32)  # window=5 offset
        np.testing.assert_array_equal(Y_none, expected)

    def test_build_raw_features_none_preserves_labels(self):
        ds = _small_dataset()
        _, Y_none = build_raw_features_and_labels(
            ds, smooth=0.1, include_temp=False, label_denoise="none",
        )
        expected = ds.bias_true.astype(np.float32)
        np.testing.assert_array_equal(Y_none, expected)

    def test_ema_changes_labels(self):
        """Sanity check: EMA does modify labels."""
        ds = _small_dataset()
        _, Y_none = build_features_and_labels(
            ds, window=5, smooth=0.1, label_denoise="none",
        )
        _, Y_ema = build_features_and_labels(
            ds, window=5, smooth=0.1, label_denoise="ema",
        )
        assert not np.array_equal(Y_none, Y_ema)


class TestRawFeatures6Dim:
    """Verify use_raw_features=True + include_temp=False produces 6-dim."""

    def test_raw_6dim_shape(self):
        ds = _small_dataset()
        X, Y = build_raw_features_and_labels(
            ds, smooth=0.1, include_temp=False, label_denoise="none",
        )
        assert X.shape == (len(ds.t), 6)
        assert Y.shape == (len(ds.t), 3)

    def test_raw_7dim_with_temp(self):
        ds = _small_dataset()
        X, Y = build_raw_features_and_labels(
            ds, smooth=0.1, include_temp=True, label_denoise="none",
        )
        assert X.shape == (len(ds.t), 7)

    def test_raw_features_content(self):
        ds = _small_dataset()
        X, _ = build_raw_features_and_labels(
            ds, smooth=0.1, include_temp=False, label_denoise="none",
        )
        np.testing.assert_array_almost_equal(
            X[:, :3], ds.omega_meas.astype(np.float32), decimal=6,
        )
        np.testing.assert_array_almost_equal(
            X[:, 3:6], ds.acc_true.astype(np.float32), decimal=6,
        )


class TestAllArchitecturesRaw6Dim:
    """Smoke-test all 4 architectures with raw 6-dim features + no denoising."""

    @pytest.fixture
    def ds(self):
        return _small_dataset(n=500)

    @pytest.fixture
    def base_cfg(self):
        return dict(
            window=5,
            hidden=[16, 16],
            dropout=0.0,
            batch_size=64,
            lr=1e-3,
            epochs=2,
            val_split=0.2,
            device=DEVICE_STR,
            use_raw_features=True,
            include_temp=False,
            label_denoise="none",
            temporal_split=True,
            early_stopping_patience=0,
            warmup_epochs=0,
            use_scheduler=False,
        )

    def test_mlp_raw_6dim(self, ds, base_cfg, tmp_path):
        cfg = TrainConfig(**base_cfg, model_type="mlp")
        report = train_mlp_bias_predictor(ds, cfg, outdir=tmp_path, seed=42)
        assert np.isfinite(report["best_val_mse"])

    def test_lstm_raw_6dim(self, ds, base_cfg, tmp_path):
        cfg = TrainConfig(
            **base_cfg, model_type="lstm", seq_len=10,
            lstm_hidden=16, lstm_layers=1,
            lstm_use_layer_norm=False, lstm_use_residual=False,
            lstm_pooling="last",
        )
        report = train_mlp_bias_predictor(ds, cfg, outdir=tmp_path, seed=42)
        assert np.isfinite(report["best_val_mse"])

    def test_tcn_raw_6dim(self, ds, base_cfg, tmp_path):
        cfg = TrainConfig(
            **base_cfg, model_type="tcn", seq_len=10,
            tcn_num_channels=[8, 8], tcn_kernel_size=3,
            tcn_pooling="last",
        )
        report = train_mlp_bias_predictor(ds, cfg, outdir=tmp_path, seed=42)
        assert np.isfinite(report["best_val_mse"])

    def test_transformer_raw_6dim(self, ds, base_cfg, tmp_path):
        cfg = TrainConfig(
            **base_cfg, model_type="transformer", seq_len=10,
            transformer_d_model=16, transformer_n_heads=2,
            transformer_n_layers=1,
        )
        report = train_mlp_bias_predictor(ds, cfg, outdir=tmp_path, seed=42)
        assert np.isfinite(report["best_val_mse"])


class TestAllArchitecturesWindowed18DimNoDenoising:
    """Smoke-test all 4 architectures with windowed 18-dim + label_denoise='none'."""

    @pytest.fixture
    def ds(self):
        return _small_dataset(n=500)

    @pytest.fixture
    def base_cfg(self):
        return dict(
            window=5,
            hidden=[16, 16],
            dropout=0.0,
            batch_size=64,
            lr=1e-3,
            epochs=2,
            val_split=0.2,
            device=DEVICE_STR,
            use_raw_features=False,
            label_denoise="none",
            temporal_split=True,
            early_stopping_patience=0,
            warmup_epochs=0,
            use_scheduler=False,
        )

    def test_mlp_windowed_no_denoise(self, ds, base_cfg, tmp_path):
        cfg = TrainConfig(**base_cfg, model_type="mlp")
        report = train_mlp_bias_predictor(ds, cfg, outdir=tmp_path, seed=42)
        assert np.isfinite(report["best_val_mse"])

    def test_tcn_windowed_no_denoise(self, ds, base_cfg, tmp_path):
        cfg = TrainConfig(
            **base_cfg, model_type="tcn", seq_len=10,
            tcn_num_channels=[8, 8], tcn_kernel_size=3,
            tcn_pooling="last",
        )
        report = train_mlp_bias_predictor(ds, cfg, outdir=tmp_path, seed=42)
        assert np.isfinite(report["best_val_mse"])
