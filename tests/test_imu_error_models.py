"""TDD tests for imu_error_models.py — IMU simulation and error injection."""

import numpy as np

from mems_ai_calibration.imu_error_models import (
    AccelErrorParams,
    GyroErrorParams,
    quat_rotate,
    simulate_imu,
)


def _zero_gyro_params():
    return GyroErrorParams(
        bias0_rad_s=np.zeros(3),
        bias_rw_std_rad_s_sqrtHz=np.zeros(3),
        scale_ppm=np.zeros(3),
        misalign_mrad=np.zeros(3),
        g_sens_rad_s_per_g=np.zeros(3),
        temp_coeff_rad_s_per_c=np.zeros(3),
        white_noise_std_rad_s=0.0,
    )


def _zero_accel_params():
    return AccelErrorParams(noise_std_m_s2=0.0)


def _make_simple_inputs(n=500, dt=0.01):
    omega_true = np.zeros((n, 3), dtype=np.float64)
    omega_true[:, 2] = 0.5  # constant yaw rate
    temp = np.full(n, 25.0, dtype=np.float64)
    return omega_true, dt, temp


class TestSimulateImuOutputContract:
    def test_output_keys(self):
        omega, dt, temp = _make_simple_inputs()
        out = simulate_imu(omega, dt, temp, _zero_gyro_params(), _zero_accel_params())
        assert set(out.keys()) == {"quat_true", "acc_true", "omega_meas", "bias_true"}

    def test_output_shapes(self):
        n = 500
        omega, dt, temp = _make_simple_inputs(n=n)
        out = simulate_imu(omega, dt, temp, _zero_gyro_params(), _zero_accel_params())
        assert out["quat_true"].shape == (n, 4)
        assert out["acc_true"].shape == (n, 3)
        assert out["omega_meas"].shape == (n, 3)
        assert out["bias_true"].shape == (n, 3)


class TestSimulateImuZeroError:
    def test_zero_error_omega_meas_close_to_true(self):
        omega, dt, temp = _make_simple_inputs()
        out = simulate_imu(omega, dt, temp, _zero_gyro_params(), _zero_accel_params())
        # With zero errors, omega_meas should equal omega_true
        np.testing.assert_allclose(out["omega_meas"], omega, atol=1e-10)

    def test_zero_error_bias_is_zero(self):
        omega, dt, temp = _make_simple_inputs()
        out = simulate_imu(omega, dt, temp, _zero_gyro_params(), _zero_accel_params())
        np.testing.assert_allclose(out["bias_true"], 0.0, atol=1e-10)


class TestSimulateImuBiasMagnitude:
    def test_bias_reflects_initial_bias(self):
        omega, dt, temp = _make_simple_inputs()
        gyro = _zero_gyro_params()
        gyro.bias0_rad_s = np.array([0.01, -0.01, 0.005])
        gyro.white_noise_std_rad_s = 0.0
        out = simulate_imu(omega, dt, temp, gyro, _zero_accel_params())
        # bias_true = omega_meas - omega_true; should have magnitude near initial bias
        mean_bias = np.mean(out["bias_true"], axis=0)
        np.testing.assert_allclose(mean_bias, gyro.bias0_rad_s, atol=0.005)


class TestSimulateImuDeterminism:
    def test_same_seed_same_result(self):
        omega, dt, temp = _make_simple_inputs()
        gyro = GyroErrorParams(
            bias0_rad_s=np.array([0.01, -0.01, 0.005]),
            bias_rw_std_rad_s_sqrtHz=np.array([0.001, 0.001, 0.001]),
            scale_ppm=np.array([100.0, -100.0, 50.0]),
            misalign_mrad=np.array([0.5, -0.3, 0.2]),
            g_sens_rad_s_per_g=np.array([0.002, 0.002, 0.002]),
            temp_coeff_rad_s_per_c=np.array([0.0003, -0.0002, 0.0001]),
            white_noise_std_rad_s=0.001,
        )
        accel = AccelErrorParams(noise_std_m_s2=0.03)
        out1 = simulate_imu(omega, dt, temp, gyro, accel, seed=42)
        out2 = simulate_imu(omega, dt, temp, gyro, accel, seed=42)
        np.testing.assert_array_equal(out1["omega_meas"], out2["omega_meas"])
        np.testing.assert_array_equal(out1["bias_true"], out2["bias_true"])

    def test_different_seed_different_result(self):
        omega, dt, temp = _make_simple_inputs()
        gyro = GyroErrorParams(
            bias0_rad_s=np.array([0.01, -0.01, 0.005]),
            bias_rw_std_rad_s_sqrtHz=np.array([0.001, 0.001, 0.001]),
            scale_ppm=np.zeros(3),
            misalign_mrad=np.zeros(3),
            g_sens_rad_s_per_g=np.zeros(3),
            temp_coeff_rad_s_per_c=np.zeros(3),
            white_noise_std_rad_s=0.001,
        )
        accel = AccelErrorParams(noise_std_m_s2=0.03)
        out1 = simulate_imu(omega, dt, temp, gyro, accel, seed=1)
        out2 = simulate_imu(omega, dt, temp, gyro, accel, seed=2)
        assert not np.array_equal(out1["omega_meas"], out2["omega_meas"])


class TestQuatRotate:
    def test_identity_rotation(self):
        q = np.array([1.0, 0.0, 0.0, 0.0])
        v = np.array([1.0, 2.0, 3.0])
        result = quat_rotate(q, v)
        np.testing.assert_allclose(result, v, atol=1e-12)

    def test_90deg_z_rotation(self):
        # 90 deg around z: x-axis → y-axis
        angle = np.pi / 2
        q = np.array([np.cos(angle / 2), 0.0, 0.0, np.sin(angle / 2)])
        v = np.array([1.0, 0.0, 0.0])
        result = quat_rotate(q, v)
        np.testing.assert_allclose(result, [0.0, 1.0, 0.0], atol=1e-10)
