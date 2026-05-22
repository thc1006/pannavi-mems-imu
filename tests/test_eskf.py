from __future__ import annotations

import numpy as np

from mems_ai_calibration.filters import ESKF, ESKFConfig
from mems_ai_calibration.kinematics import quat_angle_error


class TestESKFInitialization:
    def test_initial_state_is_identity(self):
        eskf = ESKF()
        q = eskf.get_quaternion()
        b_g = eskf.get_bias()
        np.testing.assert_allclose(q, [1, 0, 0, 0], atol=1e-10)
        np.testing.assert_allclose(b_g, [0, 0, 0], atol=1e-10)

    def test_initial_covariance_is_small(self):
        eskf = ESKF()
        assert eskf.P.shape == (6, 6)
        assert np.all(np.diag(eskf.P) > 0)


class TestESKFPredict:
    def test_predict_zero_gyro_no_change(self):
        eskf = ESKF()
        q_before = eskf.get_quaternion().copy()
        eskf.predict(omega_meas=np.zeros(3), dt=0.01)
        q_after = eskf.get_quaternion()
        np.testing.assert_allclose(q_after, q_before, atol=1e-10)

    def test_predict_constant_rotation(self):
        eskf = ESKF()
        omega = np.array([0, 0, 0.1])  # 0.1 rad/s around z
        dt = 0.01
        for _ in range(100):
            eskf.predict(omega_meas=omega, dt=dt)
        q = eskf.get_quaternion()
        # After 100 steps * 0.01s * 0.1 rad/s = 0.1 rad total
        angle = 0.1
        expected_q = np.array([np.cos(angle / 2), 0, 0, np.sin(angle / 2)])
        np.testing.assert_allclose(q, expected_q, atol=1e-6)

    def test_predict_bias_correction(self):
        cfg = ESKFConfig()
        eskf = ESKF(cfg)
        # Set known bias
        eskf.b_g = np.array([0.01, 0, 0])
        # Measure omega with bias
        omega_meas = np.array([0.01, 0, 0.1])  # bias in x, rotation in z
        dt = 0.01
        for _ in range(100):
            eskf.predict(omega_meas=omega_meas, dt=dt)
        q = eskf.get_quaternion()
        # Should only rotate around z (bias subtracted)
        angle = 0.1
        expected_q = np.array([np.cos(angle / 2), 0, 0, np.sin(angle / 2)])
        np.testing.assert_allclose(q, expected_q, atol=1e-6)

    def test_covariance_grows_in_predict(self):
        eskf = ESKF()
        p_before = np.trace(eskf.P)
        omega = np.array([0.1, 0.1, 0.1])
        eskf.predict(omega_meas=omega, dt=0.01)
        p_after = np.trace(eskf.P)
        assert p_after > p_before


class TestESKFUpdate:
    def test_update_with_gravity_aligned(self):
        eskf = ESKF()
        # Identity quaternion, gravity points down in body frame
        acc_meas = np.array([0, 0, -9.81])
        eskf.update(acc_meas=acc_meas)
        q_after = eskf.get_quaternion()
        # Should stay identity (no correction needed)
        np.testing.assert_allclose(q_after, [1, 0, 0, 0], atol=1e-3)

    def test_update_corrects_tilt(self):
        eskf = ESKF()
        # Inject small tilt error in quaternion
        small_angle = 0.1  # rad
        eskf.q = np.array([np.cos(small_angle / 2), np.sin(small_angle / 2), 0, 0])
        eskf.q = eskf.q / np.linalg.norm(eskf.q)
        # Gravity measurement (stationary)
        acc_meas = np.array([0, 0, -9.81])
        error_before = quat_angle_error(eskf.q, np.array([1, 0, 0, 0]))
        eskf.update(acc_meas=acc_meas)
        error_after = quat_angle_error(eskf.q, np.array([1, 0, 0, 0]))
        # Error should reduce
        assert error_after < error_before

    def test_covariance_shrinks_in_update(self):
        eskf = ESKF()
        # Add some uncertainty
        eskf.P *= 10.0
        p_before = np.trace(eskf.P)
        acc_meas = np.array([0, 0, -9.81])
        eskf.update(acc_meas=acc_meas)
        p_after = np.trace(eskf.P)
        assert p_after < p_before


class TestESKFRun:
    def test_run_returns_correct_shape(self):
        eskf = ESKF()
        n = 100
        omega_meas = np.random.randn(n, 3) * 0.1
        acc_meas = np.tile([0, 0, -9.81], (n, 1))
        dt = 0.01
        q_traj = eskf.run(omega_meas=omega_meas, acc_meas=acc_meas, dt=dt)
        assert q_traj.shape == (n, 4)

    def test_run_stationary_converges_to_identity(self):
        cfg = ESKFConfig(gyro_noise_std=0.001, accel_noise_std=0.01)
        eskf = ESKF(cfg)
        # Start with small tilt error
        eskf.q = np.array([0.99, 0.1, 0, 0])
        eskf.q = eskf.q / np.linalg.norm(eskf.q)
        # Stationary IMU
        n = 500
        omega_meas = np.random.randn(n, 3) * 0.001  # small noise
        acc_meas = np.tile([0, 0, -9.81], (n, 1)) + np.random.randn(n, 3) * 0.01
        dt = 0.01
        q_traj = eskf.run(omega_meas=omega_meas, acc_meas=acc_meas, dt=dt)
        # Final attitude should be close to identity
        error_final = quat_angle_error(q_traj[-1], np.array([1, 0, 0, 0]))
        assert error_final < 0.05  # 0.05 rad ≈ 3 deg

    def test_bias_estimation(self):
        cfg = ESKFConfig(gyro_bias_rw_std=0.001)
        eskf = ESKF(cfg)
        # Inject known bias in measurements
        true_bias = np.array([0.02, -0.01, 0.015])
        n = 1000
        omega_true = np.tile([0, 0, 0.1], (n, 1))  # constant rotation
        omega_meas = omega_true + true_bias
        acc_meas = np.tile([0, 0, -9.81], (n, 1))
        dt = 0.01
        eskf.run(omega_meas=omega_meas, acc_meas=acc_meas, dt=dt)
        b_g_est = eskf.get_bias()
        # Bias estimate should converge (within 50% of true bias)
        np.testing.assert_allclose(b_g_est, true_bias, rtol=0.5, atol=0.01)


class TestESKFQuaternionProperties:
    def test_get_quaternion_is_unit(self):
        eskf = ESKF()
        omega = np.random.randn(100, 3) * 0.5
        acc = np.tile([0, 0, -9.81], (100, 1))
        q_traj = eskf.run(omega_meas=omega, acc_meas=acc, dt=0.01)
        norms = np.linalg.norm(q_traj, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-6)

    def test_quaternion_stays_normalized_after_multiple_updates(self):
        eskf = ESKF()
        for _ in range(100):
            eskf.predict(omega_meas=np.random.randn(3) * 0.1, dt=0.01)
            eskf.update(acc_meas=np.array([0, 0, -9.81]))
            q = eskf.get_quaternion()
            np.testing.assert_allclose(np.linalg.norm(q), 1.0, atol=1e-10)
