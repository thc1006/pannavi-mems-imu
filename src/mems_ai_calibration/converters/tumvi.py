"""TUM-VI dataset converter.

Converts TUM-VI Visual-Inertial Dataset sequences to NpzDataset format.

TUM-VI Dataset:
- URL: https://cvg.cit.tum.de/data/datasets/visual-inertial-dataset
- IMU: 200 Hz (gyroscope + accelerometer)
- MoCap: 120 Hz (position + orientation quaternion)
- 28 sequences total; "room" sequences have best MoCap coverage

Key challenge: omega_true must be computed from MoCap quaternion time series
using Savitzky-Golay smoothing + quaternion kinematics to avoid noise amplification.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation, Slerp

from mems_ai_calibration.dataset import NpzDataset
from mems_ai_calibration.kinematics import quat_conj, quat_mul, quat_normalize


def load_tumvi_imu(imu_csv_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load TUM-VI IMU CSV.

    CSV format:
        #timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],
        a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]

    Args:
        imu_csv_path: Path to IMU data.csv file

    Returns:
        timestamps_s: (N,) timestamps in seconds
        gyro_rad_s: (N,3) angular velocity in rad/s
        accel_m_s2: (N,3) acceleration in m/s²
    """
    data = np.loadtxt(imu_csv_path, delimiter=",", comments="#")
    timestamps_ns = data[:, 0]
    timestamps_s = timestamps_ns * 1e-9  # Convert nanoseconds to seconds
    gyro_rad_s = data[:, 1:4]
    accel_m_s2 = data[:, 4:7]
    return timestamps_s, gyro_rad_s, accel_m_s2


def load_tumvi_mocap(mocap_csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load TUM-VI MoCap CSV.

    CSV format:
        #timestamp [ns],p_RS_R_x [m],p_RS_R_y [m],p_RS_R_z [m],
        q_RS_w [],q_RS_x [],q_RS_y [],q_RS_z []

    Args:
        mocap_csv_path: Path to MoCap data.csv file

    Returns:
        timestamps_s: (M,) timestamps in seconds
        quats_wxyz: (M,4) quaternions in (w,x,y,z) format
    """
    data = np.loadtxt(mocap_csv_path, delimiter=",", comments="#")
    timestamps_ns = data[:, 0]
    timestamps_s = timestamps_ns * 1e-9
    # TUM-VI quaternion columns: [w, x, y, z] starting at column 4
    quats_wxyz = data[:, 4:8]
    # Normalize quaternions
    quats_wxyz = quat_normalize(quats_wxyz)
    return timestamps_s, quats_wxyz


def slerp_quaternions(
    t_target: np.ndarray, t_source: np.ndarray, q_source: np.ndarray
) -> np.ndarray:
    """Interpolate quaternions to target timestamps using scipy SLERP.

    Args:
        t_target: (N,) target timestamps
        t_source: (M,) source timestamps
        q_source: (M,4) source quaternions in (w,x,y,z) format

    Returns:
        q_target: (N,4) interpolated quaternions
    """
    # scipy Rotation expects (x,y,z,w) format
    q_source_xyzw = q_source[:, [1, 2, 3, 0]]
    rotations = Rotation.from_quat(q_source_xyzw)
    slerp = Slerp(t_source, rotations)
    q_interp_xyzw = slerp(t_target).as_quat()
    # Convert back to (w,x,y,z)
    q_target = q_interp_xyzw[:, [3, 0, 1, 2]]
    return quat_normalize(q_target)


def compute_omega_from_quaternions(
    t: np.ndarray,
    q: np.ndarray,
    savgol_window: int = 31,
    savgol_order: int = 3,
) -> np.ndarray:
    """Compute angular velocity from quaternion time series.

    Uses Savitzky-Golay smoothing + quaternion kinematics to avoid noise amplification.

    The quaternion kinematics formula:
        ω = 2 · q̇ · q*

    where q̇ is the time derivative and q* is the conjugate.

    Args:
        t: (N,) timestamps in seconds
        q: (N,4) quaternions in (w,x,y,z) format
        savgol_window: Savitzky-Golay filter window length (must be odd)
        savgol_order: Savitzky-Golay polynomial order

    Returns:
        omega: (N,3) angular velocity in rad/s (body frame)
    """
    n = len(t)
    if savgol_window % 2 == 0:
        savgol_window += 1  # Must be odd
    if savgol_window > n:
        savgol_window = n if n % 2 == 1 else n - 1

    # Step 1: Apply Savitzky-Golay smoothing to each quaternion component
    q_smooth = np.zeros_like(q)
    for i in range(4):
        q_smooth[:, i] = savgol_filter(q[:, i], savgol_window, savgol_order)

    # Renormalize after smoothing
    q_smooth = quat_normalize(q_smooth)

    # Step 2: Compute q̇ using central differences
    q_dot = np.zeros_like(q_smooth)
    dt = np.diff(t)

    # Forward difference for first point
    q_dot[0] = (q_smooth[1] - q_smooth[0]) / dt[0]

    # Central differences for middle points
    for i in range(1, n - 1):
        dt_forward = t[i + 1] - t[i]
        dt_backward = t[i] - t[i - 1]
        # Weighted central difference
        q_dot[i] = (q_smooth[i + 1] - q_smooth[i - 1]) / (dt_forward + dt_backward)

    # Backward difference for last point
    q_dot[-1] = (q_smooth[-1] - q_smooth[-2]) / dt[-1]

    # Step 3: Compute ω = 2 · q̇ · q*
    # Treat q̇ as a quaternion [dw, dx, dy, dz]
    q_conj = quat_conj(q_smooth)
    omega_quat = 2.0 * quat_mul(q_dot, q_conj)

    # Step 4: Extract vector part [ωx, ωy, ωz] (discard scalar part)
    omega = omega_quat[:, 1:4]

    return omega


def convert_tumvi_sequence(
    imu_csv: Path,
    mocap_csv: Path,
    savgol_window: int = 31,
    savgol_order: int = 3,
) -> NpzDataset:
    """Convert a single TUM-VI sequence to NpzDataset.

    Args:
        imu_csv: Path to IMU data.csv
        mocap_csv: Path to MoCap data.csv
        savgol_window: Savitzky-Golay window for omega computation
        savgol_order: Savitzky-Golay polynomial order

    Returns:
        NpzDataset with converted data
    """
    # Load raw data
    t_imu, gyro_meas, accel_meas = load_tumvi_imu(imu_csv)
    t_mocap, quat_mocap = load_tumvi_mocap(mocap_csv)

    # Clip IMU to MoCap time range (IMU often extends beyond MoCap coverage)
    t_min, t_max = t_mocap[0], t_mocap[-1]
    mask = (t_imu >= t_min) & (t_imu <= t_max)
    t_imu = t_imu[mask]
    gyro_meas = gyro_meas[mask]
    accel_meas = accel_meas[mask]

    # Interpolate MoCap quaternions to IMU timestamps
    quat_interp = slerp_quaternions(t_imu, t_mocap, quat_mocap)

    # Compute omega_true from interpolated quaternions
    omega_true = compute_omega_from_quaternions(
        t_imu, quat_interp, savgol_window, savgol_order
    )

    # TUM-VI has no temperature data — use constant placeholder
    temp = np.full_like(t_imu, 25.0)

    # Pseudo-bias: total systematic error = measurement - truth
    # Captures bias + scale + misalignment + g-sensitivity + temperature effects
    bias_true = gyro_meas - omega_true

    # Negate accelerometer: TUM-VI uses specific force convention [0,0,+g],
    # project convention uses gravity vector [0,0,-g] (matches synthetic data)
    acc_true = -accel_meas

    return NpzDataset(
        t=t_imu,
        omega_true=omega_true,
        omega_meas=gyro_meas,
        acc_true=acc_true,
        temp=temp,
        quat_true=quat_interp,
        bias_true=bias_true,
    )
