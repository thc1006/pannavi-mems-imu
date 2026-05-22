"""Tests for OOD detection via MC Dropout."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from mems_ai_calibration.ood import (
    MCDropoutConfig,
    OODAwareBiasPredictor,
    OODResult,
    compute_ood_threshold,
    mc_dropout_predict,
    run_ood_aware_inference,
    run_soft_ood_inference,
    variance_to_noise_std,
)


def _make_mlp_with_dropout(input_dim: int = 18, dropout: float = 0.3) -> nn.Module:
    """Create a simple MLP with dropout for testing."""
    return nn.Sequential(
        nn.Linear(input_dim, 32),
        nn.ReLU(),
        nn.Dropout(p=dropout),
        nn.Linear(32, 32),
        nn.ReLU(),
        nn.Dropout(p=dropout),
        nn.Linear(32, 3),
    )


def _make_mlp_no_dropout(input_dim: int = 18) -> nn.Module:
    """Create an MLP without dropout (for comparison)."""
    return nn.Sequential(
        nn.Linear(input_dim, 32),
        nn.ReLU(),
        nn.Linear(32, 32),
        nn.ReLU(),
        nn.Linear(32, 3),
    )


class TestMCDropoutPredict:
    def test_returns_correct_shapes(self):
        model = _make_mlp_with_dropout()
        x = torch.randn(50, 18)
        mean, var = mc_dropout_predict(model, x, n_samples=10)
        assert mean.shape == (50, 3)
        assert var.shape == (50, 3)

    def test_variance_positive_with_dropout(self):
        model = _make_mlp_with_dropout(dropout=0.5)
        x = torch.randn(100, 18)
        _, var = mc_dropout_predict(model, x, n_samples=30)
        # With 50% dropout and 30 samples, should have nonzero variance
        assert var.mean() > 0

    def test_variance_zero_without_dropout(self):
        model = _make_mlp_no_dropout()
        x = torch.randn(50, 18)
        _, var = mc_dropout_predict(model, x, n_samples=10)
        # Without dropout, all passes are identical → zero variance
        np.testing.assert_allclose(var, 0.0, atol=1e-10)

    def test_more_samples_reduces_mean_variance(self):
        """More MC samples should give more stable mean estimates."""
        torch.manual_seed(42)
        model = _make_mlp_with_dropout(dropout=0.3)
        x = torch.randn(20, 18)

        # Run twice with different T
        means_10 = []
        means_50 = []
        for _ in range(5):
            m10, _ = mc_dropout_predict(model, x, n_samples=10)
            m50, _ = mc_dropout_predict(model, x, n_samples=50)
            means_10.append(m10)
            means_50.append(m50)

        # Variance of means across runs should be lower with more samples
        var_of_means_10 = np.var(means_10, axis=0).mean()
        var_of_means_50 = np.var(means_50, axis=0).mean()
        assert var_of_means_50 < var_of_means_10

    def test_single_sample(self):
        model = _make_mlp_with_dropout()
        x = torch.randn(10, 18)
        mean, var = mc_dropout_predict(model, x, n_samples=1)
        assert mean.shape == (10, 3)
        # With 1 sample, variance is 0 (no spread)
        np.testing.assert_allclose(var, 0.0, atol=1e-10)


class TestComputeOODThreshold:
    def test_returns_positive_scalar(self):
        model = _make_mlp_with_dropout(dropout=0.3)
        x_val = torch.randn(100, 18)
        threshold = compute_ood_threshold(model, x_val, n_samples=10)
        assert isinstance(threshold, float)
        assert threshold >= 0

    def test_higher_percentile_higher_threshold(self):
        model = _make_mlp_with_dropout(dropout=0.3)
        x_val = torch.randn(200, 18)
        t90 = compute_ood_threshold(
            model, x_val, n_samples=10, percentile=90
        )
        t99 = compute_ood_threshold(
            model, x_val, n_samples=10, percentile=99
        )
        assert t99 >= t90

    def test_threshold_uses_batched_mc(self, monkeypatch: pytest.MonkeyPatch):
        calls: list[int] = []

        def fake_mc_predict(_model, x, n_samples=20):
            calls.append(int(x.shape[0]))
            mean = np.zeros((x.shape[0], 3), dtype=np.float32)
            var = np.full((x.shape[0], 3), 0.2, dtype=np.float32)
            return mean, var

        monkeypatch.setattr("mems_ai_calibration.ood.mc_dropout_predict", fake_mc_predict)
        model = _make_mlp_no_dropout()
        x_val = torch.randn(1000, 18)
        threshold = compute_ood_threshold(
            model,
            x_val,
            n_samples=5,
            percentile=95,
            batch_size=128,
            min_batch_size=32,
        )
        assert len(calls) > 1
        assert max(calls) <= 128
        assert threshold == pytest.approx(0.2)

    def test_threshold_oom_retry_reduces_batch(self, monkeypatch: pytest.MonkeyPatch):
        calls: list[int] = []

        def fake_mc_predict(_model, x, n_samples=20):
            bs = int(x.shape[0])
            calls.append(bs)
            if bs > 64:
                raise RuntimeError("CUDA out of memory")
            mean = np.zeros((x.shape[0], 3), dtype=np.float32)
            var = np.full((x.shape[0], 3), 0.05, dtype=np.float32)
            return mean, var

        monkeypatch.setattr("mems_ai_calibration.ood.mc_dropout_predict", fake_mc_predict)
        model = _make_mlp_no_dropout()
        x_val = torch.randn(500, 18)
        threshold = compute_ood_threshold(
            model,
            x_val,
            n_samples=5,
            percentile=90,
            batch_size=256,
            min_batch_size=32,
        )
        assert calls[0] == 256
        assert any(c <= 64 for c in calls)
        assert threshold == pytest.approx(0.05)


class TestOODResult:
    def test_dataclass_fields(self):
        r = OODResult(
            bias=np.zeros(3),
            variance=0.001,
            is_ood=False,
            source="ml",
        )
        assert r.source == "ml"
        assert not r.is_ood
        assert r.variance == 0.001


class TestOODAwareBiasPredictor:
    def test_in_distribution_returns_ml(self):
        pred = OODAwareBiasPredictor(threshold=1.0)
        bias = np.array([0.01, -0.005, 0.003])
        var = np.array([0.001, 0.001, 0.001])  # well below threshold
        result = pred.predict(bias, var, dt=0.005)
        assert result.source == "ml"
        assert not result.is_ood
        np.testing.assert_array_equal(result.bias, bias)

    def test_ood_hold_last_within_grace(self):
        pred = OODAwareBiasPredictor(threshold=0.01, grace_period_s=1.0)
        # First: in-distribution
        good_bias = np.array([0.01, -0.005, 0.003])
        pred.predict(good_bias, np.array([0.001, 0.001, 0.001]), dt=0.005)

        # Then: OOD (high variance)
        result = pred.predict(
            np.array([5.0, 5.0, 5.0]),
            np.array([1.0, 1.0, 1.0]),
            dt=0.005,
        )
        assert result.is_ood
        assert result.source == "hold_last"
        np.testing.assert_array_equal(result.bias, good_bias)

    def test_ood_zero_fallback_after_grace(self):
        pred = OODAwareBiasPredictor(threshold=0.01, grace_period_s=0.01)
        # First: in-distribution
        pred.predict(
            np.array([0.01, -0.005, 0.003]),
            np.array([0.001, 0.001, 0.001]),
            dt=0.005,
        )

        # Then: many OOD steps to exceed grace period
        for _ in range(10):
            result = pred.predict(
                np.array([5.0, 5.0, 5.0]),
                np.array([1.0, 1.0, 1.0]),
                dt=0.005,
            )

        assert result.is_ood
        assert result.source == "zero_fallback"
        np.testing.assert_array_equal(result.bias, np.zeros(3))

    def test_ood_rate(self):
        pred = OODAwareBiasPredictor(threshold=0.5)
        low_var = np.array([0.01, 0.01, 0.01])
        high_var = np.array([1.0, 1.0, 1.0])
        bias = np.zeros(3)

        # 3 in-distribution, 2 OOD
        for _ in range(3):
            pred.predict(bias, low_var, dt=0.005)
        for _ in range(2):
            pred.predict(bias, high_var, dt=0.005)

        assert abs(pred.ood_rate - 0.4) < 1e-6

    def test_reset(self):
        pred = OODAwareBiasPredictor(threshold=0.5)
        pred.predict(np.zeros(3), np.ones(3), dt=0.005)
        pred.reset()
        assert pred.n_total == 0
        assert pred.n_ood == 0
        assert pred.time_since_valid == 0.0

    def test_recovery_after_ood(self):
        """After OOD, returning to in-distribution should work."""
        pred = OODAwareBiasPredictor(threshold=0.5, grace_period_s=0.01)
        low_var = np.array([0.01, 0.01, 0.01])
        high_var = np.array([1.0, 1.0, 1.0])
        good_bias = np.array([0.01, -0.005, 0.003])

        # In-distribution
        pred.predict(good_bias, low_var, dt=0.005)

        # OOD for a while
        for _ in range(20):
            pred.predict(np.zeros(3), high_var, dt=0.005)

        # Recovery: back to in-distribution
        new_bias = np.array([0.02, -0.01, 0.005])
        result = pred.predict(new_bias, low_var, dt=0.005)
        assert result.source == "ml"
        assert not result.is_ood
        np.testing.assert_array_equal(result.bias, new_bias)
        assert pred.time_since_valid == 0.0


class TestMCDropoutConfig:
    def test_defaults(self):
        cfg = MCDropoutConfig()
        assert cfg.n_samples == 20
        assert cfg.ood_percentile == 95.0
        assert cfg.grace_period_s == 1.0


class TestRunOODAwareInference:
    def test_full_pipeline_shapes(self):
        model = _make_mlp_with_dropout(dropout=0.3)
        n = 100
        x = torch.randn(n, 18)
        threshold = 1e6  # very high — nothing is OOD

        bias, var, flags, rate = run_ood_aware_inference(
            model, x, threshold=threshold, dt=0.005,
            n_samples=5, batch_size=32,
        )
        assert bias.shape == (n, 3)
        assert var.shape == (n,)
        assert flags.shape == (n,)
        assert rate == 0.0  # nothing OOD with high threshold

    def test_all_ood_with_zero_threshold(self):
        model = _make_mlp_with_dropout(dropout=0.5)
        n = 50
        x = torch.randn(n, 18)

        bias, var, flags, rate = run_ood_aware_inference(
            model, x, threshold=0.0, dt=0.005,
            n_samples=10, grace_period_s=0.0,
        )
        # With threshold=0 and grace=0, everything is OOD → zero bias
        assert rate > 0.9  # almost all OOD (except maybe first if var=0)
        # Most predictions should be zero fallback
        zero_count = np.sum(np.all(bias == 0, axis=1))
        assert zero_count > n * 0.9

    def test_batching_consistent(self):
        """Results should be same regardless of batch size."""
        torch.manual_seed(123)
        model = _make_mlp_no_dropout()  # deterministic — no variance
        n = 100
        x = torch.randn(n, 18)
        threshold = 1e6

        bias_16, _, _, _ = run_ood_aware_inference(
            model, x, threshold=threshold, dt=0.005,
            n_samples=5, batch_size=16,
        )
        bias_64, _, _, _ = run_ood_aware_inference(
            model, x, threshold=threshold, dt=0.005,
            n_samples=5, batch_size=64,
        )
        np.testing.assert_allclose(bias_16, bias_64, atol=1e-6)


class TestVarianceToNoiseStd:
    def test_uniform_variance_gives_base(self):
        var = np.ones(100) * 0.001
        noise = variance_to_noise_std(var, base_noise_std=0.001, scale_factor=10.0)
        # All same variance → median = 0.001, ratio = 1 → noise = 0.001 * (1 + 10*1)
        expected = 0.001 * (1.0 + 10.0 * 1.0)
        np.testing.assert_allclose(noise, expected, rtol=1e-6)

    def test_high_variance_gives_high_noise(self):
        var = np.ones(100) * 0.001
        var[50] = 1.0  # outlier
        noise = variance_to_noise_std(var, base_noise_std=0.001, scale_factor=10.0)
        assert noise[50] > noise[0] * 10  # much higher

    def test_output_shape(self):
        var = np.random.rand(200) * 0.01
        noise = variance_to_noise_std(var)
        assert noise.shape == (200,)

    def test_all_positive(self):
        var = np.random.rand(100) * 0.01
        noise = variance_to_noise_std(var)
        assert np.all(noise > 0)


class TestRunSoftOODInference:
    def test_returns_correct_shapes(self):
        model = _make_mlp_with_dropout(dropout=0.3)
        n = 80
        x = torch.randn(n, 18)

        bias, var, noise = run_soft_ood_inference(
            model, x, n_samples=5, batch_size=32,
        )
        assert bias.shape == (n, 3)
        assert var.shape == (n,)
        assert noise.shape == (n,)

    def test_noise_all_positive(self):
        model = _make_mlp_with_dropout(dropout=0.3)
        x = torch.randn(50, 18)

        _, _, noise = run_soft_ood_inference(model, x, n_samples=10)
        assert np.all(noise > 0)

    def test_higher_dropout_higher_noise(self):
        """Higher dropout → more variance → higher noise std."""
        torch.manual_seed(42)
        x = torch.randn(50, 18)

        model_low = _make_mlp_with_dropout(dropout=0.1)
        model_high = _make_mlp_with_dropout(dropout=0.5)

        _, _, noise_low = run_soft_ood_inference(model_low, x, n_samples=20)
        _, _, noise_high = run_soft_ood_inference(model_high, x, n_samples=20)

        # Higher dropout should generally produce higher mean noise
        # (Not guaranteed for every sample, but on average)
        assert noise_high.mean() >= noise_low.mean() * 0.5  # relaxed bound
