from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..imu_error_models import quat_rotate
from ..kinematics import quat_conj, quat_from_omega, quat_mul, quat_normalize


@dataclass
class ESKFConfig:
    gyro_noise_std: float = 0.002
    gyro_bias_rw_std: float = 0.0008
    accel_noise_std: float = 0.05
    gravity: float = 9.81


def _skew(v: np.ndarray) -> np.ndarray:
    """Skew-symmetric matrix from 3-vector."""
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], dtype=np.float64)


class ESKF:
    def __init__(self, cfg: ESKFConfig | None = None):
        self.cfg = cfg if cfg is not None else ESKFConfig()
        self.q = np.array([1.0, 0.0, 0.0, 0.0])
        self.b_g = np.zeros(3)
        self.P = np.eye(6) * 1e-4

    def predict(self, omega_meas: np.ndarray, dt: float) -> None:
        """Propagate nominal state and covariance using gyro measurement."""
        # 1. Correct gyro measurement with bias estimate
        omega = omega_meas - self.b_g

        # 2. Propagate nominal quaternion
        dq = quat_from_omega(omega, dt)
        self.q = quat_mul(self.q, dq)
        self.q = quat_normalize(self.q)

        # 3. Bias stays constant (random walk model)

        # 4. Propagate error-state covariance
        # F = | I - [ω×]dt    -I·dt |
        #     | 0              I     |
        omega_skew = _skew(omega)
        F = np.eye(6)
        F[0:3, 0:3] = np.eye(3) - omega_skew * dt
        F[0:3, 3:6] = -np.eye(3) * dt

        # Process noise covariance Q
        # Q = | σ_gyro²·dt²·I    0              |
        #     | 0                σ_bias²·dt·I   |
        Q = np.zeros((6, 6))
        Q[0:3, 0:3] = (self.cfg.gyro_noise_std**2) * (dt**2) * np.eye(3)
        Q[3:6, 3:6] = (self.cfg.gyro_bias_rw_std**2) * dt * np.eye(3)

        self.P = F @ self.P @ F.T + Q

    def update(self, acc_meas: np.ndarray) -> None:
        """Update using accelerometer measurement (gravity observation)."""
        # 1. Predicted gravity in body frame
        # Note: acc measures specific force (upward), so gravity direction is negative
        g_world = np.array([0.0, 0.0, -self.cfg.gravity])
        g_pred = quat_rotate(quat_conj(self.q), g_world)

        # 2. Measurement residual (normalize both to avoid scale issues)
        acc_norm = acc_meas / np.linalg.norm(acc_meas)
        g_pred_norm = g_pred / np.linalg.norm(g_pred)
        z = acc_norm - g_pred_norm

        # 3. Measurement Jacobian H (3×6)
        # H = | [g_b×]    0₃ₓ₃ |
        H = np.zeros((3, 6))
        H[0:3, 0:3] = _skew(g_pred_norm)

        # 4. Measurement noise covariance R
        # Normalize to unitless
        R = (self.cfg.accel_noise_std / self.cfg.gravity) ** 2 * np.eye(3)

        # 5. Kalman gain
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)

        # 6. Error state correction
        dx = K @ z
        d_theta = dx[0:3]
        d_b_g = dx[3:6]

        # 7. Inject error into nominal state
        # Small-angle quaternion from error rotation
        angle = np.linalg.norm(d_theta)
        if angle > 1e-8:
            axis = d_theta / angle
            dq = np.array([np.cos(angle / 2), *(axis * np.sin(angle / 2))])
        else:
            dq = np.array([1.0, 0.5 * d_theta[0], 0.5 * d_theta[1], 0.5 * d_theta[2]])
        dq = quat_normalize(dq)

        self.q = quat_mul(self.q, dq)
        self.q = quat_normalize(self.q)
        self.b_g = self.b_g + d_b_g

        # 8. Reset covariance (ESKF reset step)
        # P = (I - K H) P (I - K H)^T + K R K^T (Joseph form for numerical stability)
        I_KH = np.eye(6) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T

    def get_quaternion(self) -> np.ndarray:
        """Return current attitude quaternion (w,x,y,z)."""
        return self.q.copy()

    def get_bias(self) -> np.ndarray:
        """Return current gyro bias estimate (3,)."""
        return self.b_g.copy()

    def run(
        self,
        omega_meas: np.ndarray,
        acc_meas: np.ndarray,
        dt: float,
        q0: np.ndarray | None = None,
    ) -> np.ndarray:
        """Run filter on full sequences. Returns (N, 4) quaternion trajectory.

        Args:
            omega_meas: Gyro measurements (N, 3) in rad/s
            acc_meas: Accel measurements (N, 3) in m/s^2
            dt: Time step in seconds
            q0: Initial quaternion (w,x,y,z). If None, uses identity.
        """
        if q0 is not None:
            self.q = quat_normalize(np.asarray(q0, dtype=np.float64))

        n = omega_meas.shape[0]
        q_traj = np.zeros((n, 4))

        for k in range(n):
            self.predict(omega_meas=omega_meas[k], dt=dt)
            self.update(acc_meas=acc_meas[k])
            q_traj[k] = self.get_quaternion()

        return q_traj
