"""GTSAM factor-graph batch smoother for rotation trajectories.

Fuses MoCap quaternion priors with IMU gyro between-factors to produce
smooth rotation estimates.  The smoothed quaternions are then differentiated
to yield cleaner ``omega_true`` labels for supervised learning.

Factor graph structure
----------------------
For each timestep *k*:

1. **PriorFactor<Rot3>** — MoCap quaternion (σ_orient ≈ 0.5°)
2. **BetweenFactor<Rot3>** — relative rotation from gyro integration
   (σ_gyro scaled by ``dt`` and ``gyro_noise_density``)

The graph is solved with Levenberg–Marquardt.

Usage
-----
>>> from mems_ai_calibration.smoothing import smooth_rotations
>>> result = smooth_rotations(t, quat_mocap, omega_gyro, config)
>>> quat_smooth = result["quat_smooth"]
>>> omega_smooth = result["omega_smooth"]
"""

from __future__ import annotations

from dataclasses import dataclass

import gtsam
import numpy as np

from mems_ai_calibration.kinematics import quat_normalize


@dataclass
class SmootherConfig:
    """Configuration for the GTSAM rotation smoother."""

    # MoCap prior noise (rad, isotropic per axis)
    mocap_sigma_rad: float = 0.5 * np.pi / 180  # 0.5 deg

    # Gyro noise density (rad/s/√Hz) — typical MEMS value
    gyro_noise_density: float = 0.004

    # Gyro bias random walk (rad/s²/√Hz)
    gyro_bias_rw: float = 0.0008

    # Down-sample factor for MoCap priors (1 = every sample, 10 = every 10th)
    mocap_prior_every: int = 1

    # LM optimizer parameters
    lm_max_iterations: int = 100
    lm_rel_error_tol: float = 1e-5
    lm_abs_error_tol: float = 1e-5

    # Savitzky-Golay for final omega extraction
    savgol_window: int = 15
    savgol_order: int = 3


def _wxyz_to_rot3(q_wxyz: np.ndarray) -> gtsam.Rot3:
    """Convert (w,x,y,z) quaternion to GTSAM Rot3."""
    w, x, y, z = q_wxyz
    return gtsam.Rot3.Quaternion(float(w), float(x), float(y), float(z))


def _rot3_to_wxyz(R: gtsam.Rot3) -> np.ndarray:
    """Convert GTSAM Rot3 to (w,x,y,z) quaternion."""
    q = R.toQuaternion()
    return np.array([q.w(), q.x(), q.y(), q.z()])


def _gyro_delta_rot3(omega: np.ndarray, dt: float) -> gtsam.Rot3:
    """Compute relative rotation from angular velocity over dt.

    Uses Rodrigues' formula (axis-angle → rotation matrix).
    """
    angle_vec = omega * dt  # (3,)
    angle = np.linalg.norm(angle_vec)
    if angle < 1e-10:
        return gtsam.Rot3.Identity()
    return gtsam.Rot3.Rodrigues(angle_vec)


def smooth_rotations(
    t: np.ndarray,
    quat_mocap: np.ndarray,
    omega_gyro: np.ndarray,
    config: SmootherConfig | None = None,
) -> dict[str, np.ndarray]:
    """Run GTSAM batch smoother on rotation trajectory.

    Parameters
    ----------
    t : (N,) timestamps in seconds
    quat_mocap : (N,4) MoCap quaternions (w,x,y,z), already interpolated to IMU rate
    omega_gyro : (N,3) raw gyro measurements (rad/s)
    config : smoother configuration (uses defaults if None)

    Returns
    -------
    dict with keys:
        quat_smooth : (N,4) smoothed quaternions (w,x,y,z)
        omega_smooth : (N,3) angular velocity from smoothed quaternions (rad/s)
        bias_estimate : (N,3) estimated gyro bias (omega_gyro - omega_smooth)
    """
    if config is None:
        config = SmootherConfig()

    N = len(t)
    assert quat_mocap.shape == (N, 4), f"Expected ({N},4), got {quat_mocap.shape}"
    assert omega_gyro.shape == (N, 3), f"Expected ({N},3), got {omega_gyro.shape}"

    graph = gtsam.NonlinearFactorGraph()
    initial = gtsam.Values()

    # Noise models
    mocap_noise = gtsam.noiseModel.Isotropic.Sigma(3, config.mocap_sigma_rad)

    # Build the factor graph
    for k in range(N):
        key_k = gtsam.symbol("r", k)

        # Initialize with MoCap quaternion
        R_mocap = _wxyz_to_rot3(quat_mocap[k])
        initial.insert(key_k, R_mocap)

        # MoCap prior factor (every mocap_prior_every steps)
        if k % config.mocap_prior_every == 0:
            graph.addPriorRot3(key_k, R_mocap, mocap_noise)

        # Between factor from gyro
        if k > 0:
            dt = t[k] - t[k - 1]
            if dt <= 0:
                dt = 1e-6  # guard against non-monotonic timestamps

            # Gyro noise: σ = noise_density * sqrt(1/dt)
            # (discrete-time noise from continuous-time spectral density)
            gyro_sigma = config.gyro_noise_density * np.sqrt(1.0 / dt)
            between_noise = gtsam.noiseModel.Isotropic.Sigma(3, gyro_sigma)

            # Relative rotation from gyro
            omega_mid = 0.5 * (omega_gyro[k - 1] + omega_gyro[k])
            delta_R = _gyro_delta_rot3(omega_mid, dt)

            key_prev = gtsam.symbol("r", k - 1)
            graph.add(gtsam.BetweenFactorRot3(key_prev, key_k, delta_R, between_noise))

    # Optimize with Levenberg-Marquardt
    params = gtsam.LevenbergMarquardtParams()
    params.setMaxIterations(config.lm_max_iterations)
    params.setRelativeErrorTol(config.lm_rel_error_tol)
    params.setAbsoluteErrorTol(config.lm_abs_error_tol)

    optimizer = gtsam.LevenbergMarquardtOptimizer(graph, initial, params)
    result = optimizer.optimize()

    # Extract smoothed quaternions
    quat_smooth = np.zeros((N, 4))
    for k in range(N):
        R_k = result.atRot3(gtsam.symbol("r", k))
        quat_smooth[k] = _rot3_to_wxyz(R_k)

    # Ensure consistent quaternion sign (avoid sign flips)
    for k in range(1, N):
        if np.dot(quat_smooth[k], quat_smooth[k - 1]) < 0:
            quat_smooth[k] = -quat_smooth[k]

    quat_smooth = quat_normalize(quat_smooth)

    # Compute omega from smoothed rotations using SO(3) log map
    # (more accurate than quaternion differentiation)
    omega_smooth = _logmap_omega(t, result, N)

    # Bias estimate: difference between measured and smoothed
    bias_estimate = omega_gyro - omega_smooth

    return {
        "quat_smooth": quat_smooth,
        "omega_smooth": omega_smooth,
        "bias_estimate": bias_estimate,
    }


def _logmap_omega(
    t: np.ndarray,
    result: gtsam.Values,
    N: int,
) -> np.ndarray:
    """Compute angular velocity using SO(3) log map on consecutive Rot3.

    For each pair R[k-1], R[k]:
        ω[k] = Logmap(R[k-1]^T · R[k]) / dt

    This is the proper discrete-time formula for angular velocity from
    rotation matrices, avoiding the noise amplification of quaternion
    finite differences.
    """
    omega = np.zeros((N, 3))

    for k in range(1, N):
        dt = t[k] - t[k - 1]
        if dt <= 0:
            dt = 1e-6

        R_prev = result.atRot3(gtsam.symbol("r", k - 1))
        R_curr = result.atRot3(gtsam.symbol("r", k))

        # Relative rotation: R_prev^T * R_curr
        dR = R_prev.between(R_curr)
        # Log map: Rot3 -> rotation vector (3,)
        omega[k] = gtsam.Rot3.Logmap(dR) / dt

    # First sample: copy from second
    omega[0] = omega[1]

    return omega


def _differentiate_quaternions(
    t: np.ndarray,
    q: np.ndarray,
    config: SmootherConfig,
) -> np.ndarray:
    """Compute angular velocity from quaternion series using ω = 2·q̇·q*.

    Uses Savitzky-Golay smoothing on quaternion components before differentiation.
    """
    from scipy.signal import savgol_filter

    from mems_ai_calibration.kinematics import quat_conj, quat_mul

    N = len(t)
    window = config.savgol_window
    if window % 2 == 0:
        window += 1
    if window > N:
        window = N if N % 2 == 1 else N - 1

    # Smooth quaternion components
    q_smooth = np.zeros_like(q)
    for i in range(4):
        q_smooth[:, i] = savgol_filter(q[:, i], window, config.savgol_order)
    q_smooth = quat_normalize(q_smooth)

    # Central differences for q̇
    q_dot = np.zeros_like(q_smooth)
    dt = np.diff(t)

    # Forward difference for first point
    q_dot[0] = (q_smooth[1] - q_smooth[0]) / dt[0]

    # Central differences for interior points
    for i in range(1, N - 1):
        dt_total = t[i + 1] - t[i - 1]
        q_dot[i] = (q_smooth[i + 1] - q_smooth[i - 1]) / dt_total

    # Backward difference for last point
    q_dot[-1] = (q_smooth[-1] - q_smooth[-2]) / dt[-1]

    # ω = 2·q̇·q*
    q_c = quat_conj(q_smooth)
    omega_quat = 2.0 * quat_mul(q_dot, q_c)

    return omega_quat[:, 1:4]  # vector part
