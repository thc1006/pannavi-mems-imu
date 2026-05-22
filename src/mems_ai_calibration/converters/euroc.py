"""EuRoC MAV dataset converter.

Converts EuRoC MAV Visual-Inertial Dataset sequences to NpzDataset format.

EuRoC Dataset:
- URL: http://robotics.ethz.ch/~asl-datasets/ijrr_euroc_mav_dataset/
- Reference: Burri et al., IJRR 2016
- IMU: ADIS16448 at 200 Hz (gyro + accel)
- Ground truth: Vicon at ~100 Hz (for V1/V2 sequences)
- Key advantage: Ground truth includes **gyro and accel biases** directly
  (columns 11-16 of state_groundtruth_estimate0/data.csv)

Recommended sequences (Vicon rooms, full 6-DoF GT + biases):
- V1_02_medium, V1_03_difficult
- V2_01_easy, V2_02_medium, V2_03_difficult

NOT recommended:
- V1_01_easy: Known orientation estimation issue
- MH_01..MH_05: Position-only GT from Leica (no orientation/biases)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation, Slerp

from mems_ai_calibration.dataset import NpzDataset
from mems_ai_calibration.kinematics import quat_normalize


def load_euroc_imu(imu_csv: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load EuRoC IMU CSV (200 Hz).

    CSV header:
        #timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],
        a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]

    Returns:
        t_s: (N,) timestamps in seconds
        gyro: (N,3) angular velocity in rad/s
        accel: (N,3) acceleration in m/s^2
    """
    data = np.loadtxt(str(imu_csv), delimiter=",", comments="#")
    t_s = data[:, 0] * 1e-9
    gyro = data[:, 1:4]
    accel = data[:, 4:7]
    return t_s, gyro, accel


def load_euroc_gt(gt_csv: Path) -> dict[str, np.ndarray]:
    """Load EuRoC ground truth state CSV.

    CSV header (17 columns):
        #timestamp [ns],
        p_RS_R_x [m], p_RS_R_y [m], p_RS_R_z [m],
        q_RS_w [], q_RS_x [], q_RS_y [], q_RS_z [],
        v_RS_R_x [m s^-1], v_RS_R_y [m s^-1], v_RS_R_z [m s^-1],
        b_w_RS_S_x [rad s^-1], b_w_RS_S_y [rad s^-1], b_w_RS_S_z [rad s^-1],
        b_a_RS_S_x [m s^-2], b_a_RS_S_y [m s^-2], b_a_RS_S_z [m s^-2]

    Returns:
        dict with keys: t_s, position, quat_wxyz, velocity, gyro_bias, accel_bias
    """
    data = np.loadtxt(str(gt_csv), delimiter=",", comments="#")
    return {
        "t_s": data[:, 0] * 1e-9,
        "position": data[:, 1:4],
        "quat_wxyz": data[:, 4:8],  # w, x, y, z
        "velocity": data[:, 8:11],
        "gyro_bias": data[:, 11:14],  # rad/s
        "accel_bias": data[:, 14:17],  # m/s^2
    }


def interpolate_gt_to_imu(
    t_imu: np.ndarray,
    gt: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Interpolate EuRoC ground truth to IMU timestamps.

    Uses SLERP for quaternions and linear interpolation for scalar fields.

    Args:
        t_imu: (N,) IMU timestamps in seconds
        gt: Ground truth dict from load_euroc_gt

    Returns:
        dict with interpolated fields at IMU timestamps (clipped to GT range)
    """
    t_gt = gt["t_s"]

    # Clip IMU to GT time range
    t_min, t_max = t_gt[0], t_gt[-1]
    mask = (t_imu >= t_min) & (t_imu <= t_max)
    t_clipped = t_imu[mask]

    if len(t_clipped) == 0:
        raise ValueError(f"No IMU times in GT range [{t_min:.2f}, {t_max:.2f}]")

    # SLERP for quaternions
    q_wxyz = gt["quat_wxyz"]
    q_xyzw = q_wxyz[:, [1, 2, 3, 0]]  # scipy expects (x,y,z,w)
    rotations = Rotation.from_quat(q_xyzw)
    slerp = Slerp(t_gt, rotations)
    q_interp_xyzw = slerp(t_clipped).as_quat()
    q_interp_wxyz = q_interp_xyzw[:, [3, 0, 1, 2]]  # back to (w,x,y,z)

    # Linear interpolation for scalar fields
    result = {"t_s": t_clipped, "quat_wxyz": quat_normalize(q_interp_wxyz), "mask": mask}

    for key in ["gyro_bias", "accel_bias", "position", "velocity"]:
        interp_fn = interp1d(t_gt, gt[key], axis=0, kind="linear", bounds_error=True)
        result[key] = interp_fn(t_clipped)

    return result


def convert_euroc_sequence(
    sequence_dir: Path,
    use_gt_bias: bool = True,
) -> NpzDataset:
    """Convert a single EuRoC sequence to NpzDataset.

    Args:
        sequence_dir: Path to EuRoC sequence directory (e.g., V1_02_medium/)
        use_gt_bias: If True, use GT gyro bias directly (recommended).
                     If False, use pseudo-bias (omega_meas - omega_true) like TUM-VI.

    Returns:
        NpzDataset with converted data
    """
    mav0 = sequence_dir / "mav0"
    imu_csv = mav0 / "imu0" / "data.csv"
    gt_csv = mav0 / "state_groundtruth_estimate0" / "data.csv"

    if not imu_csv.exists():
        raise FileNotFoundError(f"IMU data not found: {imu_csv}")
    if not gt_csv.exists():
        raise FileNotFoundError(f"GT data not found: {gt_csv}")

    # Load raw data
    t_imu, gyro_meas, accel_meas = load_euroc_imu(imu_csv)
    gt = load_euroc_gt(gt_csv)

    # Interpolate GT to IMU timestamps
    gt_interp = interpolate_gt_to_imu(t_imu, gt)
    mask = gt_interp["mask"]
    t = gt_interp["t_s"]
    gyro = gyro_meas[mask]
    accel = accel_meas[mask]
    q_true = gt_interp["quat_wxyz"]

    # Compute omega_true from GT quaternions using SO(3) log-map
    # (same approach as GTSAM smoother for consistency)
    omega_true = _logmap_omega_from_quats(t, q_true)

    # Bias labels: use GT directly or compute pseudo-bias
    if use_gt_bias:
        bias_true = gt_interp["gyro_bias"]
    else:
        bias_true = gyro - omega_true

    # EuRoC accelerometer: same convention as our project
    # EuRoC measures specific force (gravity + acceleration)
    # acc_true should be the negated measurement (gravity direction)
    acc_true = -accel

    # EuRoC has no temperature data — constant placeholder
    temp = np.full(len(t), 25.0)

    return NpzDataset(
        t=t,
        omega_true=omega_true,
        omega_meas=gyro,
        acc_true=acc_true,
        temp=temp,
        quat_true=q_true,
        bias_true=bias_true,
    )


def _logmap_omega_from_quats(t: np.ndarray, q_wxyz: np.ndarray) -> np.ndarray:
    """Compute angular velocity using SO(3) log-map on consecutive quaternions.

    For each pair q[k-1], q[k]:
        omega[k] = Logmap(R[k-1]^T * R[k]) / dt

    Uses scipy Rotation for log-map computation (no GTSAM dependency).
    """
    n = len(t)
    omega = np.zeros((n, 3))

    # Convert to scipy Rotation objects
    q_xyzw = q_wxyz[:, [1, 2, 3, 0]]
    rots = Rotation.from_quat(q_xyzw)

    for k in range(1, n):
        dt = t[k] - t[k - 1]
        if dt <= 0:
            dt = 1e-6
        # Relative rotation: R_prev^T * R_curr
        dR = rots[k - 1].inv() * rots[k]
        # Log map: Rotation -> rotation vector (3,)
        omega[k] = dR.as_rotvec() / dt

    # First sample: copy from second
    omega[0] = omega[1] if n > 1 else np.zeros(3)

    return omega
