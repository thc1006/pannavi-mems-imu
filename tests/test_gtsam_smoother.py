"""Tests for GTSAM rotation smoother."""

from __future__ import annotations

import numpy as np

from mems_ai_calibration.kinematics import integrate_quat, quat_angle_error
from mems_ai_calibration.smoothing.gtsam_smoother import (
    SmootherConfig,
    _gyro_delta_rot3,
    _rot3_to_wxyz,
    _wxyz_to_rot3,
    smooth_rotations,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_constant_rotation_data(
    omega_true: np.ndarray,
    N: int = 500,
    dt: float = 0.005,
    gyro_noise_std: float = 0.01,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate synthetic data: constant rotation + noisy gyro."""
    rng = np.random.default_rng(seed)
    t = np.arange(N) * dt

    omega_true_arr = np.tile(omega_true, (N, 1))
    omega_meas = omega_true_arr + rng.normal(0, gyro_noise_std, (N, 3))

    quat_true = integrate_quat(omega_true_arr, dt)
    return t, quat_true, omega_meas


# ---------------------------------------------------------------------------
# Unit tests: helper functions
# ---------------------------------------------------------------------------

class TestHelpers:
    def test_wxyz_roundtrip(self):
        """Rot3 <-> quaternion roundtrip preserves orientation."""
        # Use exact unit quaternion for 45° about x
        angle = np.pi / 4
        q = np.array([np.cos(angle / 2), np.sin(angle / 2), 0.0, 0.0])
        R = _wxyz_to_rot3(q)
        q_back = _rot3_to_wxyz(R)
        # May differ by sign
        if np.dot(q, q_back) < 0:
            q_back = -q_back
        np.testing.assert_allclose(q, q_back, atol=1e-10)

    def test_gyro_delta_rot3_identity(self):
        """Zero angular velocity gives identity rotation."""
        R = _gyro_delta_rot3(np.zeros(3), 0.005)
        np.testing.assert_allclose(R.matrix(), np.eye(3), atol=1e-10)

    def test_gyro_delta_rot3_z_rotation(self):
        """Rotation about z-axis is consistent."""
        omega = np.array([0.0, 0.0, 1.0])  # 1 rad/s about z
        dt = 0.1
        R = _gyro_delta_rot3(omega, dt)
        # Expected: 0.1 rad about z
        angle = 0.1
        expected = np.array([
            [np.cos(angle), -np.sin(angle), 0],
            [np.sin(angle),  np.cos(angle), 0],
            [0, 0, 1],
        ])
        np.testing.assert_allclose(R.matrix(), expected, atol=1e-10)


# ---------------------------------------------------------------------------
# Integration tests: smooth_rotations
# ---------------------------------------------------------------------------

class TestSmoothRotations:
    def test_output_shape(self):
        """Output arrays have correct shapes."""
        t, q, omega = _make_constant_rotation_data(np.array([0.1, 0.0, 0.0]), N=200)
        result = smooth_rotations(t, q, omega)

        assert result["quat_smooth"].shape == (200, 4)
        assert result["omega_smooth"].shape == (200, 3)
        assert result["bias_estimate"].shape == (200, 3)

    def test_unit_quaternions(self):
        """Smoothed quaternions are unit norm."""
        t, q, omega = _make_constant_rotation_data(np.array([0.1, 0.0, 0.0]), N=200)
        result = smooth_rotations(t, q, omega)

        norms = np.linalg.norm(result["quat_smooth"], axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-6)

    def test_constant_rotation_recovery(self):
        """Smoother recovers constant rotation from noisy gyro + clean MoCap."""
        omega_true = np.array([0.5, 0.0, 0.0])
        t, q, omega_meas = _make_constant_rotation_data(
            omega_true, N=400, gyro_noise_std=0.02
        )

        result = smooth_rotations(t, q, omega_meas)

        # Smoothed quaternions should be close to true quaternions
        errors = quat_angle_error(result["quat_smooth"], q)
        assert np.mean(errors) < 0.01, f"Mean quat error {np.mean(errors):.4f} rad too large"

    def test_omega_recovery(self):
        """Recovered omega close to true value for constant rotation."""
        omega_true = np.array([0.0, 0.3, 0.0])
        t, q, omega_meas = _make_constant_rotation_data(
            omega_true, N=400, gyro_noise_std=0.02
        )

        result = smooth_rotations(t, q, omega_meas)

        # Interior points (skip edges where differentiation is less accurate)
        omega_mid = result["omega_smooth"][50:-50]
        for ax in range(3):
            np.testing.assert_allclose(
                np.mean(omega_mid[:, ax]), omega_true[ax], atol=0.05,
                err_msg=f"Axis {ax} omega recovery failed"
            )

    def test_bias_estimate_smoother_than_raw(self):
        """GTSAM bias estimate has lower noise than raw pseudo-bias."""
        omega_true = np.array([0.2, -0.1, 0.05])
        t, q, omega_meas = _make_constant_rotation_data(
            omega_true, N=500, gyro_noise_std=0.05
        )

        result = smooth_rotations(t, q, omega_meas)

        raw_bias = omega_meas - np.tile(omega_true, (len(t), 1))
        smooth_bias = result["bias_estimate"]

        # Smooth bias should have lower std than raw
        raw_std = np.std(raw_bias)
        smooth_std = np.std(smooth_bias)
        assert smooth_std < raw_std, (
            f"Smooth bias std ({smooth_std:.4f}) not less than raw ({raw_std:.4f})"
        )

    def test_stationary_case(self):
        """Stationary IMU gives near-zero omega and bias."""
        N = 300
        dt = 0.005
        t = np.arange(N) * dt
        quat = np.tile([1.0, 0.0, 0.0, 0.0], (N, 1))
        # Small noise on gyro (simulating real bias + white noise)
        rng = np.random.default_rng(99)
        omega_gyro = rng.normal(0, 0.001, (N, 3))

        result = smooth_rotations(t, quat, omega_gyro)

        # Omega should be near zero
        assert np.max(np.abs(result["omega_smooth"])) < 0.05

    def test_custom_config(self):
        """Custom config parameters are respected."""
        t, q, omega = _make_constant_rotation_data(np.array([0.1, 0.0, 0.0]), N=200)

        config = SmootherConfig(
            mocap_sigma_rad=1.0 * np.pi / 180,
            gyro_noise_density=0.01,
            mocap_prior_every=5,
            savgol_window=11,
        )
        result = smooth_rotations(t, q, omega, config)

        # Should still produce valid output
        assert result["quat_smooth"].shape == (200, 4)
        norms = np.linalg.norm(result["quat_smooth"], axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-6)

    def test_short_sequence(self):
        """Works with minimal sequence length."""
        t, q, omega = _make_constant_rotation_data(np.array([0.0, 0.0, 0.1]), N=20)
        config = SmootherConfig(savgol_window=5)
        result = smooth_rotations(t, q, omega, config)
        assert result["quat_smooth"].shape == (20, 4)
