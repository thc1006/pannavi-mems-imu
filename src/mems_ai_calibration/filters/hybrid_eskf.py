"""Hybrid ML+ESKF filter that combines ML-predicted bias corrections with ESKF.

The hybrid filter uses three sources of information:
1. Gyroscope measurements for quaternion propagation (via ESKF predict)
2. Accelerometer measurements for gravity-based attitude correction (via ESKF update)
3. ML model predictions as direct observations of gyro bias (new update step)

The ML predictions are treated as measurements with configurable noise covariance,
allowing the filter to balance trust between the traditional ESKF and ML corrections.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..imu_error_models import quat_rotate
from ..kinematics import quat_conj, quat_from_omega, quat_mul, quat_normalize


@dataclass
class HybridESKFConfig:
    """Configuration for Hybrid ML+ESKF filter.

    Attributes:
        gyro_noise_std: Standard deviation of gyroscope noise (rad/s)
        gyro_bias_rw_std: Standard deviation of gyro bias random walk (rad/s/sqrt(s))
        accel_noise_std: Standard deviation of accelerometer noise (m/s^2)
        gravity: Gravity magnitude (m/s^2)
        ml_bias_noise_std: Standard deviation of ML bias prediction noise (rad/s).
                          Lower values mean more trust in ML predictions.
                          Use inf to effectively disable ML updates.
    """

    gyro_noise_std: float = 0.002
    gyro_bias_rw_std: float = 0.0008
    accel_noise_std: float = 0.05
    gravity: float = 9.81
    ml_bias_noise_std: float = 0.001  # trust ML by default


def _skew(v: np.ndarray) -> np.ndarray:
    """Skew-symmetric matrix from 3-vector."""
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], dtype=np.float64)


class HybridESKF:
    """Hybrid ML+ESKF filter with three update sources.

    State: [q (4), b_g (3)]
    Error state: [δθ (3), δb_g (3)]
    Covariance: P (6×6)

    The filter maintains the same state representation as ESKF, but adds
    an additional measurement update that treats ML bias predictions as
    direct observations of the gyro bias state.
    """

    def __init__(self, cfg: HybridESKFConfig | None = None):
        """Initialize hybrid filter with given configuration.

        Args:
            cfg: Configuration object. Uses defaults if None.
        """
        self.cfg = cfg if cfg is not None else HybridESKFConfig()
        self.q = np.array([1.0, 0.0, 0.0, 0.0])
        self.b_g = np.zeros(3)
        self.P = np.eye(6) * 1e-4

    def predict(self, omega_meas: np.ndarray, dt: float) -> None:
        """Propagate nominal state and covariance using gyro measurement.

        This is identical to ESKF.predict().

        Args:
            omega_meas: Raw gyro measurement (3,) in rad/s
            dt: Time step in seconds
        """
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

    def update_accel(self, acc_meas: np.ndarray) -> None:
        """Update using accelerometer measurement (gravity observation).

        This is identical to ESKF.update().

        Args:
            acc_meas: Accelerometer measurement (3,) in m/s^2
        """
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

    def update_ml_bias(
        self,
        ml_bias_prediction: np.ndarray,
        noise_std_override: float | None = None,
    ) -> None:
        """Update bias estimate using ML prediction as measurement.

        Measurement model: z_ml = b_g + v_ml, where v_ml ~ N(0, R_ml)
        H_ml = [0₃ₓ₃  I₃ₓ₃] (observes bias directly)

        Args:
            ml_bias_prediction: ML-predicted gyro bias (3,) in rad/s
            noise_std_override: If provided, use this instead of cfg value.
                Enables per-timestep trust from soft OOD detection.
        """
        noise_std = (
            noise_std_override if noise_std_override is not None
            else self.cfg.ml_bias_noise_std
        )

        # Don't update if ML noise is infinite (ML disabled)
        if not np.isfinite(noise_std):
            return

        # 1. Measurement residual
        z = ml_bias_prediction - self.b_g

        # 2. Measurement Jacobian H (3×6)
        # ML directly observes bias state, not attitude
        H = np.zeros((3, 6))
        H[0:3, 3:6] = np.eye(3)

        # 3. Measurement noise covariance R
        R = (noise_std**2) * np.eye(3)

        # 4. Kalman gain
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)

        # 5. Error state correction
        dx = K @ z
        d_theta = dx[0:3]
        d_b_g = dx[3:6]

        # 6. Inject error into nominal state
        # Bias correction is direct
        self.b_g = self.b_g + d_b_g

        # Attitude correction (should be small since ML doesn't directly observe attitude)
        angle = np.linalg.norm(d_theta)
        if angle > 1e-8:
            axis = d_theta / angle
            dq = np.array([np.cos(angle / 2), *(axis * np.sin(angle / 2))])
        else:
            dq = np.array([1.0, 0.5 * d_theta[0], 0.5 * d_theta[1], 0.5 * d_theta[2]])
        dq = quat_normalize(dq)

        self.q = quat_mul(self.q, dq)
        self.q = quat_normalize(self.q)

        # 7. Reset covariance (ESKF reset step)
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
        ml_bias_seq: np.ndarray,
        dt: float,
        q0: np.ndarray | None = None,
        ml_noise_std_seq: np.ndarray | None = None,
    ) -> np.ndarray:
        """Run hybrid filter on full sequences with all three sources.

        Args:
            omega_meas: Gyro measurements (N, 3) in rad/s
            acc_meas: Accel measurements (N, 3) in m/s^2
            ml_bias_seq: ML bias predictions (N, 3) in rad/s
            dt: Time step in seconds
            q0: Initial quaternion (w,x,y,z). If None, uses identity.
            ml_noise_std_seq: Optional (N,) per-timestep ML noise std.
                If provided, overrides cfg.ml_bias_noise_std per step.
                Used by soft OOD detection to modulate trust.

        Returns:
            q_traj: Quaternion trajectory (N, 4) as (w,x,y,z)
        """
        if q0 is not None:
            self.q = quat_normalize(np.asarray(q0, dtype=np.float64))

        n = omega_meas.shape[0]
        q_traj = np.zeros((n, 4))

        for k in range(n):
            # 1. Predict with gyro
            self.predict(omega_meas=omega_meas[k], dt=dt)

            # 2. Update with accel (gravity constraint)
            self.update_accel(acc_meas=acc_meas[k])

            # 3. Update with ML bias prediction
            noise_override = (
                float(ml_noise_std_seq[k])
                if ml_noise_std_seq is not None
                else None
            )
            self.update_ml_bias(
                ml_bias_prediction=ml_bias_seq[k],
                noise_std_override=noise_override,
            )

            q_traj[k] = self.get_quaternion()

        return q_traj
