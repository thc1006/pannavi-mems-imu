from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .kinematics import integrate_quat, quat_conj, quat_mul, quat_normalize

G0 = 9.80665  # m/s^2


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vector v by quaternion q.

    q: (..., 4) (w,x,y,z)
    v: (..., 3)
    returns: (..., 3)
    """
    q = quat_normalize(q)
    vq = np.concatenate([np.zeros((*v.shape[:-1], 1)), v], axis=-1)
    return quat_mul(quat_mul(q, vq), quat_conj(q))[..., 1:]


@dataclass
class GyroErrorParams:
    bias0_rad_s: np.ndarray  # (3,)
    bias_rw_std_rad_s_sqrtHz: np.ndarray  # (3,)
    scale_ppm: np.ndarray  # (3,)
    misalign_mrad: np.ndarray  # (3,)
    g_sens_rad_s_per_g: np.ndarray  # (3,)
    temp_coeff_rad_s_per_c: np.ndarray  # (3,)
    white_noise_std_rad_s: float


@dataclass
class AccelErrorParams:
    noise_std_m_s2: float


def _skew(v: np.ndarray) -> np.ndarray:
    vx, vy, vz = v
    return np.array([[0.0, -vz, vy], [vz, 0.0, -vx], [-vy, vx, 0.0]], dtype=np.float64)


def simulate_imu(
    omega_true: np.ndarray,
    dt: float,
    temp: np.ndarray,
    gyro: GyroErrorParams,
    accel: AccelErrorParams,
    seed: int = 123,
) -> dict[str, np.ndarray]:
    """Simulate IMU measurement given true body angular rates.

    Output arrays are aligned by time index.

    Returns keys:
      - quat_true (N,4)
      - acc_true (N,3) body-frame gravity (no linear accel)
      - omega_meas (N,3)
      - bias_true (N,3)
    """
    rng = np.random.default_rng(seed)

    n = omega_true.shape[0]
    quat_true = integrate_quat(omega_true, dt)

    # gravity in world frame
    g_w = np.array([0.0, 0.0, -G0], dtype=np.float64)
    g_w_rep = np.repeat(g_w[None, :], n, axis=0)
    # body-frame gravity (accelerometer reads +g upward depending convention; we keep vector form)
    acc_true = quat_rotate(quat_conj(quat_true), g_w_rep)

    # bias random walk
    bias_true = np.zeros((n, 3), dtype=np.float64)
    bias_true[0] = np.asarray(gyro.bias0_rad_s, dtype=np.float64)
    rw = np.asarray(gyro.bias_rw_std_rad_s_sqrtHz, dtype=np.float64)
    for k in range(1, n):
        bias_true[k] = bias_true[k - 1] + rw * np.sqrt(dt) * rng.standard_normal(3)

    # temperature-dependent bias
    temp0 = float(np.mean(temp))
    temp_coeff = np.asarray(gyro.temp_coeff_rad_s_per_c, dtype=np.float64)
    bias_temp = (temp - temp0)[:, None] * temp_coeff[None, :]

    # g-sensitive bias component
    g_sens = np.asarray(gyro.g_sens_rad_s_per_g, dtype=np.float64)
    bias_g = (acc_true / G0) * g_sens[None, :]

    # scale + misalignment matrix
    scale = 1.0 + np.asarray(gyro.scale_ppm, dtype=np.float64) * 1e-6
    S = np.diag(scale)
    mis = np.asarray(gyro.misalign_mrad, dtype=np.float64) * 1e-3
    M = np.eye(3) + _skew(mis)
    A = M @ S

    omega_sys = (omega_true @ A.T) + bias_true + bias_temp + bias_g
    noise = float(gyro.white_noise_std_rad_s) * rng.standard_normal((n, 3))
    omega_meas = omega_sys + noise

    # accel noisy (not used in baseline integration, but used for features)
    acc_meas = acc_true + float(accel.noise_std_m_s2) * rng.standard_normal((n, 3))

    return {
        "quat_true": quat_true,
        "acc_true": acc_meas,
        "omega_meas": omega_meas,
        "bias_true": (omega_meas - omega_true),
    }