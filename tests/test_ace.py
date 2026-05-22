"""Tests for ACE (Adaptive Calibration Engine) components."""

from __future__ import annotations

import numpy as np
import pytest

from mems_ai_calibration.ace import (
    ACEConfig,
    ACEEngine,
    APSConfig,
    DAAConfig,
    adaptive_physics_weight,
    apply_daa,
    compute_difficulty,
    estimate_label_quality,
    select_loss,
)
from mems_ai_calibration.dataset import NpzDataset

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_synthetic_ds(
    n: int = 2000,
    dt: float = 0.005,
    bias_mag: float = 0.01,
    seed: int = 42,
) -> NpzDataset:
    """Create a simple synthetic NpzDataset for testing."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) * dt
    omega_true = rng.standard_normal((n, 3)).astype(np.float64) * 0.1
    bias = np.ones((n, 3), dtype=np.float64) * bias_mag
    omega_meas = omega_true + bias
    acc_true = np.zeros((n, 3), dtype=np.float64)
    acc_true[:, 2] = 9.81
    temp = np.full(n, 25.0, dtype=np.float64)
    # Simple quaternion: identity for all timesteps (approximate)
    quat_true = np.zeros((n, 4), dtype=np.float64)
    quat_true[:, 0] = 1.0  # w=1, (x,y,z)=0
    bias_true = bias
    return NpzDataset(
        t=t,
        omega_true=omega_true,
        omega_meas=omega_meas,
        acc_true=acc_true,
        temp=temp,
        quat_true=quat_true,
        bias_true=bias_true,
    )


def _make_high_drift_ds(seed: int = 42) -> NpzDataset:
    """Dataset with high drift (large bias → high quality)."""
    return _make_synthetic_ds(n=2000, dt=0.005, bias_mag=0.05, seed=seed)


def _make_low_drift_ds(seed: int = 43) -> NpzDataset:
    """Dataset with low drift (tiny bias → low quality)."""
    return _make_synthetic_ds(n=2000, dt=0.005, bias_mag=0.0001, seed=seed)


# ===================================================================
# 1. Label Quality Estimator (LQE)
# ===================================================================

class TestLQE:
    def test_quality_returns_float(self):
        ds = _make_synthetic_ds()
        dt = float(ds.t[1] - ds.t[0])
        q = estimate_label_quality(ds.omega_meas, ds.quat_true, dt)
        assert isinstance(q, float)

    def test_quality_in_range(self):
        ds = _make_synthetic_ds()
        dt = float(ds.t[1] - ds.t[0])
        q = estimate_label_quality(ds.omega_meas, ds.quat_true, dt)
        assert 0.0 <= q <= 1.0

    def test_high_bias_gives_higher_quality(self):
        ds_high = _make_high_drift_ds()
        ds_low = _make_low_drift_ds()
        dt = float(ds_high.t[1] - ds_high.t[0])
        q_high = estimate_label_quality(ds_high.omega_meas, ds_high.quat_true, dt)
        q_low = estimate_label_quality(ds_low.omega_meas, ds_low.quat_true, dt)
        assert q_high > q_low

    def test_quality_cap(self):
        """Very large drift should be capped at 1.0."""
        ds = _make_synthetic_ds(bias_mag=1.0)
        dt = float(ds.t[1] - ds.t[0])
        q = estimate_label_quality(ds.omega_meas, ds.quat_true, dt, cap=10.0)
        assert q == pytest.approx(1.0)

    def test_quality_zero_bias(self):
        """Near-zero bias should give near-zero quality."""
        ds = _make_synthetic_ds(bias_mag=0.0, seed=99)
        dt = float(ds.t[1] - ds.t[0])
        q = estimate_label_quality(ds.omega_meas, ds.quat_true, dt)
        # With random walk, drift won't be exactly 0 but should be small
        assert q < 0.5

    def test_custom_cap(self):
        ds = _make_synthetic_ds(bias_mag=0.01)
        dt = float(ds.t[1] - ds.t[0])
        q1 = estimate_label_quality(ds.omega_meas, ds.quat_true, dt, cap=100.0)
        q2 = estimate_label_quality(ds.omega_meas, ds.quat_true, dt, cap=10.0)
        # Smaller cap → higher quality for same drift
        assert q2 >= q1

    def test_from_dataset_convenience(self):
        from mems_ai_calibration.ace import estimate_label_quality_from_dataset
        ds = _make_synthetic_ds()
        q = estimate_label_quality_from_dataset(ds)
        assert 0.0 <= q <= 1.0


# ===================================================================
# 2. Adaptive Physics Scheduler (APS)
# ===================================================================

class TestAPS:
    def test_clean_labels_zero_weight(self):
        """quality=1.0 (clean) → physics weight should be 0."""
        cfg = APSConfig(lambda_max=0.1, quality_high=0.7, total_epochs=100)
        w = adaptive_physics_weight(50, quality=1.0, cfg=cfg)
        assert w == 0.0

    def test_noisy_labels_nonzero_weight(self):
        """quality=0.1 (noisy) → physics weight should be > 0."""
        cfg = APSConfig(lambda_max=0.1, quality_high=0.7, quality_low=0.3,
                        warmup_epochs=5, total_epochs=100)
        w = adaptive_physics_weight(20, quality=0.1, cfg=cfg)
        assert w > 0.0

    def test_warmup_ramp(self):
        """During warmup, weight should increase monotonically."""
        cfg = APSConfig(lambda_max=0.1, warmup_epochs=10, total_epochs=100)
        quality = 0.1  # noisy
        weights = [adaptive_physics_weight(e, quality, cfg) for e in range(10)]
        for i in range(1, len(weights)):
            assert weights[i] >= weights[i - 1]

    def test_cosine_decay(self):
        """After warmup, weight should decrease."""
        cfg = APSConfig(lambda_max=0.1, warmup_epochs=10, total_epochs=100,
                        quality_high=0.7, quality_low=0.3)
        quality = 0.0  # fully noisy
        w_start = adaptive_physics_weight(10, quality, cfg)
        w_end = adaptive_physics_weight(99, quality, cfg)
        assert w_start > w_end

    def test_max_weight_at_warmup_end(self):
        """At warmup boundary, weight should be close to lambda_max * noise_gate."""
        cfg = APSConfig(lambda_max=0.1, warmup_epochs=10, total_epochs=100,
                        quality_high=0.7, quality_low=0.3)
        quality = 0.0  # noise_gate = 1.0
        w = adaptive_physics_weight(10, quality, cfg)
        # At epoch=10 (first post-warmup), cosine decay = 1.0
        assert w == pytest.approx(0.1, abs=0.01)

    def test_mid_quality_interpolation(self):
        """quality=0.5 (between low=0.3, high=0.7) → noise_gate=0.5."""
        cfg = APSConfig(lambda_max=0.1, warmup_epochs=0, total_epochs=100,
                        quality_high=0.7, quality_low=0.3)
        w = adaptive_physics_weight(0, quality=0.5, cfg=cfg)
        # noise_gate = (0.7 - 0.5) / 0.4 = 0.5
        # epoch 0, no warmup, cosine decay = 0.5*(1+cos(0)) = 1.0
        expected = 0.1 * 0.5 * 1.0
        assert w == pytest.approx(expected, abs=0.001)

    def test_epoch_zero_warmup(self):
        """Epoch 0 during warmup should give small weight."""
        cfg = APSConfig(lambda_max=0.1, warmup_epochs=10, total_epochs=100)
        w = adaptive_physics_weight(0, quality=0.0, cfg=cfg)
        assert w == pytest.approx(0.01, abs=0.005)

    def test_quality_exactly_at_threshold(self):
        """quality == quality_high → noise_gate = 0."""
        cfg = APSConfig(lambda_max=0.1, quality_high=0.7, quality_low=0.3)
        w = adaptive_physics_weight(50, quality=0.7, cfg=cfg)
        assert w == 0.0

    def test_zero_total_epochs(self):
        """Edge case: total_epochs == warmup_epochs."""
        cfg = APSConfig(lambda_max=0.1, warmup_epochs=10, total_epochs=10)
        w = adaptive_physics_weight(9, quality=0.0, cfg=cfg)
        assert w > 0.0  # Should still work


# ===================================================================
# 3. Architecture-Aware Loss Selector (AALS)
# ===================================================================

class TestAALS:
    def test_mlp_clean_selects_huber(self):
        loss, delta = select_loss("mlp", quality=0.8)
        assert loss == "huber"
        assert delta == pytest.approx(0.003)

    def test_mlp_noisy_selects_mse(self):
        loss, delta = select_loss("mlp", quality=0.2)
        assert loss == "mse"

    def test_lstm_always_mse(self):
        loss, _ = select_loss("lstm", quality=0.8)
        assert loss == "mse"
        loss, _ = select_loss("lstm", quality=0.2)
        assert loss == "mse"

    def test_tcn_always_mse(self):
        loss, _ = select_loss("tcn", quality=0.8)
        assert loss == "mse"

    def test_custom_threshold(self):
        loss, _ = select_loss("mlp", quality=0.3, quality_threshold=0.2)
        assert loss == "huber"
        loss, _ = select_loss("mlp", quality=0.3, quality_threshold=0.5)
        assert loss == "mse"

    def test_boundary_quality(self):
        """quality == threshold → should select MSE (not strictly greater)."""
        loss, _ = select_loss("mlp", quality=0.5, quality_threshold=0.5)
        assert loss == "mse"


# ===================================================================
# 4. Difficulty-Aware Abstention (DAA)
# ===================================================================

class TestDAA:
    def test_difficulty_returns_float(self):
        omega = np.random.randn(1000, 3) * 0.1
        d = compute_difficulty(omega)
        assert isinstance(d, float)
        assert 0.0 <= d <= 1.0

    def test_high_motion_high_difficulty(self):
        omega_high = np.random.randn(1000, 3) * 1.0
        omega_low = np.random.randn(1000, 3) * 0.001
        d_high = compute_difficulty(omega_high)
        d_low = compute_difficulty(omega_low)
        assert d_high > d_low

    def test_static_gives_low_difficulty(self):
        omega = np.zeros((1000, 3))
        cfg = DAAConfig(center=0.05, scale=0.01)
        d = compute_difficulty(omega, cfg)
        assert d < 0.5

    def test_apply_daa_no_abstention(self):
        bias = np.ones((100, 3)) * 0.01
        out, abstained = apply_daa(bias, difficulty=0.8)
        assert not abstained
        np.testing.assert_array_almost_equal(out, bias)

    def test_apply_daa_hard_abstention(self):
        bias = np.ones((100, 3)) * 0.01
        cfg = DAAConfig(threshold=0.5, soft=False)
        out, abstained = apply_daa(bias, difficulty=0.2, cfg=cfg)
        assert abstained
        np.testing.assert_array_equal(out, 0.0)

    def test_apply_daa_soft_abstention(self):
        bias = np.ones((100, 3)) * 0.01
        cfg = DAAConfig(threshold=0.5, soft=True)
        out, abstained = apply_daa(bias, difficulty=0.25, cfg=cfg)
        assert abstained
        # gate = 0.25 / 0.5 = 0.5 → output = bias * 0.5
        expected = bias * 0.5
        np.testing.assert_array_almost_equal(out, expected)

    def test_apply_daa_at_threshold(self):
        """difficulty == threshold → no abstention."""
        bias = np.ones((100, 3)) * 0.01
        cfg = DAAConfig(threshold=0.3)
        out, abstained = apply_daa(bias, difficulty=0.3, cfg=cfg)
        assert not abstained

    def test_apply_daa_preserves_shape(self):
        bias = np.random.randn(50, 3)
        out, _ = apply_daa(bias, difficulty=0.1)
        assert out.shape == (50, 3)

    def test_compute_difficulty_from_dataset(self):
        from mems_ai_calibration.ace import compute_difficulty_from_dataset
        ds = _make_synthetic_ds()
        d = compute_difficulty_from_dataset(ds)
        assert 0.0 <= d <= 1.0


# ===================================================================
# ACE Engine (integration)
# ===================================================================

class TestACEEngine:
    def test_engine_single_dataset(self):
        ds = _make_synthetic_ds()
        ace = ACEEngine(ACEConfig(), total_epochs=100)
        q = ace.estimate_quality(ds)
        assert 0.0 <= q <= 1.0

    def test_engine_dict_datasets(self):
        ds1 = _make_high_drift_ds()
        ds2 = _make_low_drift_ds()
        ace = ACEEngine(ACEConfig(), total_epochs=100)
        q = ace.estimate_quality({"room1": ds1, "room2": ds2})
        assert 0.0 <= q <= 1.0

    def test_engine_list_datasets(self):
        ds1 = _make_high_drift_ds()
        ds2 = _make_low_drift_ds()
        ace = ACEEngine(ACEConfig(), total_epochs=100)
        q = ace.estimate_quality([ds1, ds2])
        assert 0.0 <= q <= 1.0

    def test_engine_quality_before_estimate_raises(self):
        ace = ACEEngine(ACEConfig())
        with pytest.raises(RuntimeError, match="estimate_quality"):
            _ = ace.quality

    def test_engine_select_loss(self):
        ds = _make_high_drift_ds()
        ace = ACEEngine(ACEConfig(), total_epochs=100)
        ace.estimate_quality(ds)
        loss_name, delta = ace.select_loss("mlp")
        assert loss_name in ("mse", "huber")

    def test_engine_physics_weight(self):
        ds = _make_low_drift_ds()
        ace = ACEEngine(ACEConfig(), total_epochs=100)
        ace.estimate_quality(ds)
        w = ace.get_physics_weight(50)
        assert isinstance(w, float)
        assert w >= 0.0

    def test_engine_maybe_abstain(self):
        ds = _make_synthetic_ds()
        ace = ACEEngine(ACEConfig(), total_epochs=100)
        ace.estimate_quality(ds)
        bias = np.ones((100, 3)) * 0.01
        out, abstained = ace.maybe_abstain(bias, ds)
        assert out.shape == (100, 3)
        assert isinstance(abstained, bool)

    def test_engine_full_pipeline(self):
        """Full ACE pipeline: estimate quality → select loss → get physics weight → abstain."""
        ds = _make_synthetic_ds(bias_mag=0.05)
        ace = ACEEngine(ACEConfig(), total_epochs=100)

        q = ace.estimate_quality(ds)
        assert 0.0 <= q <= 1.0

        loss_name, delta = ace.select_loss("lstm")
        assert loss_name in ("mse", "huber")

        weights = [ace.get_physics_weight(e) for e in range(100)]
        assert all(w >= 0 for w in weights)

        bias = np.random.randn(100, 3) * 0.01
        out, abstained = ace.maybe_abstain(bias, ds)
        assert out.shape == bias.shape

    def test_engine_unsupported_type_raises(self):
        ace = ACEEngine(ACEConfig())
        with pytest.raises(TypeError):
            ace.estimate_quality("not a dataset")
