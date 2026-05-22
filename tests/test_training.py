"""TDD tests for training.py — training loop and normalizer on GPU."""


import numpy as np
import pytest
import torch

from mems_ai_calibration.dataset import NpzDataset
from mems_ai_calibration.training import (
    TrainConfig,
    fit_feature_normalizer,
    train_mlp_bias_predictor,
)

DEVICE_STR = "cuda" if torch.cuda.is_available() else "cpu"


def _small_dataset(n=300):
    rng = np.random.default_rng(42)
    return NpzDataset(
        t=np.arange(n, dtype=np.float64) * 0.01,
        omega_true=np.zeros((n, 3), dtype=np.float64),
        omega_meas=rng.standard_normal((n, 3)) * 0.1,
        acc_true=rng.standard_normal((n, 3)) * 0.5,
        temp=25.0 + rng.standard_normal(n) * 3.0,
        quat_true=np.tile([1.0, 0, 0, 0], (n, 1)).astype(np.float64),
        bias_true=rng.standard_normal((n, 3)) * 0.01,
    )


class TestFitFeatureNormalizer:
    def test_zero_std_replaced(self):
        X = np.ones((100, 5), dtype=np.float32)  # all constant → std=0
        mu, sigma = fit_feature_normalizer(X)
        assert (sigma >= 1e-8).all()  # should be replaced with 1.0

    def test_correct_mean_and_std(self):
        rng = np.random.default_rng(0)
        X = rng.standard_normal((10000, 3)).astype(np.float32)
        mu, sigma = fit_feature_normalizer(X)
        np.testing.assert_allclose(mu, 0.0, atol=0.05)
        np.testing.assert_allclose(sigma, 1.0, atol=0.05)


class TestTrainMlpBiasPredictor:
    def test_smoke_returns_metrics(self, tmp_path):
        ds = _small_dataset()
        cfg = TrainConfig(
            window=5,
            hidden=[16, 16],
            dropout=0.0,
            batch_size=64,
            lr=0.01,
            epochs=2,
            val_split=0.2,
            device=DEVICE_STR,
        )
        report = train_mlp_bias_predictor(ds, cfg, outdir=tmp_path, seed=42)
        assert "best_val_mse" in report
        assert np.isfinite(report["best_val_mse"])
        assert report["train_size"] > 0
        assert report["val_size"] > 0

    def test_produces_checkpoint(self, tmp_path):
        ds = _small_dataset()
        cfg = TrainConfig(
            window=5, hidden=[16, 16], dropout=0.0,
            batch_size=64, lr=0.01, epochs=2, val_split=0.2,
            device=DEVICE_STR,
        )
        train_mlp_bias_predictor(ds, cfg, outdir=tmp_path, seed=42)
        assert (tmp_path / "model.pt").exists()
        assert (tmp_path / "normalizer.npz").exists()
        assert (tmp_path / "history.npy").exists()

    def test_deterministic_with_same_seed(self, tmp_path):
        ds = _small_dataset()
        # Use CPU for determinism test — GPU has inherent non-determinism
        cfg = TrainConfig(
            window=5, hidden=[16, 16], dropout=0.0,
            batch_size=64, lr=0.01, epochs=2, val_split=0.2,
            device="cpu",
        )
        r1 = train_mlp_bias_predictor(ds, cfg, outdir=tmp_path / "r1", seed=99)
        r2 = train_mlp_bias_predictor(ds, cfg, outdir=tmp_path / "r2", seed=99)
        np.testing.assert_allclose(r1["best_val_mse"], r2["best_val_mse"], rtol=1e-5)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_trains_on_gpu(self, tmp_path):
        ds = _small_dataset()
        cfg = TrainConfig(
            window=5, hidden=[16, 16], dropout=0.0,
            batch_size=64, lr=0.01, epochs=2, val_split=0.2,
            device="cuda",
        )
        report = train_mlp_bias_predictor(ds, cfg, outdir=tmp_path, seed=42)
        assert np.isfinite(report["best_val_mse"])


class TestTrainV2Enhancements:
    """Tests for v2 training pipeline: AdamW, grad clip, scheduler, early stopping."""

    def test_adamw_training_completes(self, tmp_path):
        """AdamW optimizer trains successfully."""
        ds = _small_dataset()
        cfg = TrainConfig(
            window=5, hidden=[16, 16], dropout=0.0,
            batch_size=64, lr=0.01, epochs=3, val_split=0.2,
            device=DEVICE_STR,
            optimizer_type="adamw",
            weight_decay=1e-4,
            use_scheduler=False,
            early_stopping_patience=0,
        )
        report = train_mlp_bias_predictor(ds, cfg, outdir=tmp_path, seed=42)
        assert np.isfinite(report["best_val_mse"])

    def test_gradient_clipping_finite(self, tmp_path):
        """Gradient clipping prevents NaN with high learning rate."""
        ds = _small_dataset()
        cfg = TrainConfig(
            window=5, hidden=[16, 16], dropout=0.0,
            batch_size=64, lr=0.1, epochs=3, val_split=0.2,
            device=DEVICE_STR,
            optimizer_type="adam",
            gradient_clip=0.5,
            use_scheduler=False,
            early_stopping_patience=0,
        )
        report = train_mlp_bias_predictor(ds, cfg, outdir=tmp_path, seed=42)
        assert np.isfinite(report["best_val_mse"])

    def test_early_stopping_triggers(self, tmp_path):
        """Early stopping stops training before max epochs."""
        ds = _small_dataset()
        cfg = TrainConfig(
            window=5, hidden=[16, 16], dropout=0.0,
            batch_size=64, lr=0.01, epochs=100, val_split=0.2,
            device=DEVICE_STR,
            optimizer_type="adam",
            use_scheduler=False,
            early_stopping_patience=3,
        )
        train_mlp_bias_predictor(ds, cfg, outdir=tmp_path, seed=42)
        # Check that training stopped early by examining history
        history = np.load(tmp_path / "history.npy", allow_pickle=True)
        # With patience=3 and 100 max epochs, should stop well before 100
        assert len(history) < 100

    def test_cosine_scheduler_lr_decays(self, tmp_path):
        """Cosine scheduler with warmup completes and produces finite loss."""
        ds = _small_dataset()
        cfg = TrainConfig(
            window=5, hidden=[16, 16], dropout=0.0,
            batch_size=64, lr=0.01, epochs=10, val_split=0.2,
            device=DEVICE_STR,
            optimizer_type="adamw",
            use_scheduler=True,
            warmup_epochs=3,
            scheduler_eta_min=1e-5,
            early_stopping_patience=0,
        )
        report = train_mlp_bias_predictor(ds, cfg, outdir=tmp_path, seed=42)
        assert np.isfinite(report["best_val_mse"])
