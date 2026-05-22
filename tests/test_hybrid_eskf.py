"""Tests for Hybrid ML+ESKF filter."""

from __future__ import annotations

import numpy as np

from mems_ai_calibration.filters.hybrid_eskf import (
    HybridESKF,
    HybridESKFConfig,
    _skew,
)
from mems_ai_calibration.kinematics import quat_normalize


def test_skew_matrix():
    """Test skew-symmetric matrix construction."""
    v = np.array([1.0, 2.0, 3.0])
    S = _skew(v)
    expected = np.array([[0, -3, 2], [3, 0, -1], [-2, 1, 0]])
    np.testing.assert_allclose(S, expected)
    # Skew matrix should be antisymmetric
    np.testing.assert_allclose(S, -S.T)


def test_initialization_defaults():
    """Test hybrid filter initializes with correct defaults."""
    f = HybridESKF()
    assert isinstance(f.cfg, HybridESKFConfig)
    np.testing.assert_allclose(f.q, [1, 0, 0, 0])
    np.testing.assert_allclose(f.b_g, [0, 0, 0])
    assert f.P.shape == (6, 6)
    # Initial covariance should be small
    assert np.all(np.diag(f.P) < 1e-3)


def test_initialization_custom_config():
    """Test hybrid filter with custom configuration."""
    cfg = HybridESKFConfig(
        gyro_noise_std=0.003,
        gyro_bias_rw_std=0.001,
        accel_noise_std=0.1,
        gravity=9.81,
        ml_bias_noise_std=0.0005,
    )
    f = HybridESKF(cfg)
    assert f.cfg.gyro_noise_std == 0.003
    assert f.cfg.ml_bias_noise_std == 0.0005


def test_predict_propagates_quaternion():
    """Test predict step propagates quaternion."""
    f = HybridESKF()
    omega = np.array([0.1, 0.0, 0.0])  # rotation around x-axis
    dt = 0.01
    f.predict(omega, dt)
    # Quaternion should have changed
    assert not np.allclose(f.q, [1, 0, 0, 0])
    # Quaternion should remain normalized
    np.testing.assert_allclose(np.linalg.norm(f.q), 1.0)


def test_predict_bias_compensation():
    """Test predict compensates for estimated bias."""
    f = HybridESKF()
    f.b_g = np.array([0.1, 0.0, 0.0])  # known bias
    omega_meas = np.array([0.1, 0.0, 0.0])  # measurement equals bias
    dt = 0.01
    q_before = f.q.copy()
    f.predict(omega_meas, dt)
    # Since omega_meas = b_g, corrected omega is zero -> no rotation
    np.testing.assert_allclose(f.q, q_before, atol=1e-6)


def test_update_accel_corrects_attitude():
    """Test accelerometer update corrects attitude."""
    f = HybridESKF()
    # Introduce attitude error by rotating quaternion
    f.q = quat_normalize(np.array([0.9, 0.1, 0.0, 0.0]))  # small rotation
    # Perfect gravity measurement in body frame
    acc = np.array([0.0, 0.0, f.cfg.gravity])
    f.update_accel(acc)
    # Should correct toward identity (gravity aligned with world z)
    # After correction, q should be closer to [1,0,0,0]
    assert f.q[0] > 0.9  # w component should increase


def test_update_ml_bias_corrects_bias():
    """Test ML bias update corrects bias estimate."""
    f = HybridESKF()
    f.b_g = np.array([0.05, 0.0, 0.0])  # wrong initial bias
    ml_pred = np.array([0.1, 0.0, 0.0])  # ML predicts true bias
    f.update_ml_bias(ml_pred)
    # Bias should move toward ML prediction
    assert f.b_g[0] > 0.05
    # Should not equal ML prediction exactly due to measurement noise
    assert f.b_g[0] < 0.1


def test_update_ml_bias_reduces_covariance():
    """Test ML bias update reduces bias covariance."""
    f = HybridESKF()
    # Inflate bias covariance
    f.P[3:6, 3:6] = np.eye(3) * 0.1
    P_before = f.P[3:6, 3:6].copy()
    ml_pred = np.array([0.05, 0.01, 0.02])
    f.update_ml_bias(ml_pred)
    P_after = f.P[3:6, 3:6]
    # Bias covariance should decrease after measurement update
    assert np.trace(P_after) < np.trace(P_before)


def test_ml_bias_disabled_with_infinite_noise():
    """Test ML updates are disabled when ml_bias_noise_std is infinite."""
    cfg = HybridESKFConfig(ml_bias_noise_std=np.inf)
    f = HybridESKF(cfg)
    f.b_g = np.array([0.05, 0.0, 0.0])
    b_before = f.b_g.copy()
    ml_pred = np.array([0.1, 0.0, 0.0])
    f.update_ml_bias(ml_pred)
    # Bias should not change when ML is disabled
    np.testing.assert_allclose(f.b_g, b_before)


def test_ml_bias_full_trust_with_zero_noise():
    """Test ML updates are fully trusted when ml_bias_noise_std is very small."""
    cfg = HybridESKFConfig(ml_bias_noise_std=1e-9)  # near-zero noise
    f = HybridESKF(cfg)
    f.b_g = np.array([0.05, 0.0, 0.0])
    ml_pred = np.array([0.1, 0.0, 0.0])
    f.update_ml_bias(ml_pred)
    # With very low noise, should almost exactly match ML prediction
    np.testing.assert_allclose(f.b_g, ml_pred, atol=1e-6)


def test_run_returns_correct_shape():
    """Test run method returns correct quaternion trajectory shape."""
    f = HybridESKF()
    n = 100
    omega = np.random.randn(n, 3) * 0.1
    acc = np.random.randn(n, 3) * 0.1 + np.array([0, 0, 9.81])
    ml_bias = np.random.randn(n, 3) * 0.01
    dt = 0.01
    q_traj = f.run(omega, acc, ml_bias, dt)
    assert q_traj.shape == (n, 4)
    # All quaternions should be normalized
    norms = np.linalg.norm(q_traj, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-6)


def test_quaternion_stays_normalized():
    """Test quaternion remains normalized throughout filter operation."""
    f = HybridESKF()
    n = 50
    np.random.seed(42)
    omega = np.random.randn(n, 3) * 0.2
    acc = np.random.randn(n, 3) * 0.2 + np.array([0, 0, 9.81])
    ml_bias = np.random.randn(n, 3) * 0.05
    dt = 0.01

    for k in range(n):
        f.predict(omega[k], dt)
        f.update_accel(acc[k])
        f.update_ml_bias(ml_bias[k])
        q = f.get_quaternion()
        np.testing.assert_allclose(np.linalg.norm(q), 1.0, atol=1e-6)


def test_hybrid_outperforms_pure_eskf_on_synthetic():
    """Test hybrid filter outperforms pure ESKF on synthetic data with known bias."""
    # Create simple synthetic data with constant bias
    n = 200
    dt = 0.01
    bias_true = np.array([0.05, 0.02, 0.03])  # constant bias

    # Simple rotation
    omega_true = np.tile([0.2, 0.1, 0.15], (n, 1))
    omega_meas = omega_true + bias_true

    # Constant gravity
    acc_true = np.tile([0.0, 0.0, 9.81], (n, 1))

    # Perfect ML predictions (simulate perfect model)
    ml_bias_perfect = np.tile(bias_true, (n, 1))

    # Pure ESKF (no ML)
    cfg_eskf = HybridESKFConfig(ml_bias_noise_std=np.inf)  # disable ML
    eskf = HybridESKF(cfg_eskf)
    _ = eskf.run(omega_meas, acc_true, ml_bias_perfect, dt)
    bias_eskf_final = eskf.get_bias()

    # Hybrid ESKF (with ML)
    cfg_hybrid = HybridESKFConfig(ml_bias_noise_std=0.001)
    hybrid = HybridESKF(cfg_hybrid)
    _ = hybrid.run(omega_meas, acc_true, ml_bias_perfect, dt)
    bias_hybrid_final = hybrid.get_bias()

    # Hybrid should estimate bias more accurately
    eskf_bias_error = np.linalg.norm(bias_eskf_final - bias_true)
    hybrid_bias_error = np.linalg.norm(bias_hybrid_final - bias_true)

    # Hybrid should be significantly better (at least 50% improvement)
    assert hybrid_bias_error < 0.5 * eskf_bias_error


def test_ml_noise_std_affects_trust():
    """Test that ml_bias_noise_std parameter affects trust in ML predictions."""
    n = 100
    dt = 0.01
    omega = np.random.randn(n, 3) * 0.1
    acc = np.tile([0.0, 0.0, 9.81], (n, 1))
    ml_bias = np.tile([0.1, 0.05, 0.03], (n, 1))  # constant ML prediction

    # High trust (low noise)
    cfg_high_trust = HybridESKFConfig(ml_bias_noise_std=0.0001)
    f_high = HybridESKF(cfg_high_trust)
    _ = f_high.run(omega, acc, ml_bias, dt)
    bias_high = f_high.get_bias()

    # Low trust (high noise)
    cfg_low_trust = HybridESKFConfig(ml_bias_noise_std=0.1)
    f_low = HybridESKF(cfg_low_trust)
    _ = f_low.run(omega, acc, ml_bias, dt)
    bias_low = f_low.get_bias()

    # High trust should converge closer to ML prediction
    dist_high = np.linalg.norm(bias_high - ml_bias[0])
    dist_low = np.linalg.norm(bias_low - ml_bias[0])
    assert dist_high < dist_low


def test_get_methods_return_copies():
    """Test that get_quaternion and get_bias return copies, not references."""
    f = HybridESKF()
    q1 = f.get_quaternion()
    q2 = f.get_quaternion()
    assert q1 is not q2
    q1[0] = 999  # modify copy
    assert f.q[0] != 999  # original should be unchanged

    b1 = f.get_bias()
    b2 = f.get_bias()
    assert b1 is not b2
    b1[0] = 999
    assert f.b_g[0] != 999


def test_covariance_stays_positive_definite():
    """Test covariance matrix stays positive definite throughout operation."""
    f = HybridESKF()
    n = 100
    np.random.seed(123)
    omega = np.random.randn(n, 3) * 0.2
    acc = np.random.randn(n, 3) * 0.2 + np.array([0, 0, 9.81])
    ml_bias = np.random.randn(n, 3) * 0.05
    dt = 0.01

    for k in range(n):
        f.predict(omega[k], dt)
        f.update_accel(acc[k])
        f.update_ml_bias(ml_bias[k])
        # Check eigenvalues are positive
        eigvals = np.linalg.eigvals(f.P)
        assert np.all(eigvals > 0), f"Covariance not positive definite at step {k}"
