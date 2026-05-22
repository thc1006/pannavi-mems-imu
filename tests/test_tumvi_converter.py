"""Tests for TUM-VI dataset converter.

Uses synthetic data to avoid requiring actual TUM-VI downloads.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from mems_ai_calibration.converters.tumvi import (
    compute_omega_from_quaternions,
    convert_tumvi_sequence,
    slerp_quaternions,
)
from mems_ai_calibration.dataset import NpzDataset
from mems_ai_calibration.kinematics import quat_normalize


def test_slerp_quaternions_identity():
    """Interpolating between identical quaternions gives identity."""
    # Create timestamps
    t_source = np.array([0.0, 1.0, 2.0])
    t_target = np.array([0.5, 1.5])

    # All quaternions are identity (w=1, x=y=z=0)
    q_source = np.array([[1.0, 0.0, 0.0, 0.0]] * 3)

    q_interp = slerp_quaternions(t_target, t_source, q_source)

    # Should still be identity quaternions
    expected = np.array([[1.0, 0.0, 0.0, 0.0]] * 2)
    np.testing.assert_allclose(q_interp, expected, atol=1e-10)


def test_slerp_quaternions_halfway():
    """Midpoint between two quaternions."""
    # Quaternion representing 0° rotation
    q_0 = np.array([1.0, 0.0, 0.0, 0.0])
    # Quaternion representing 90° rotation around z-axis
    q_90 = Rotation.from_euler("z", 90, degrees=True).as_quat()
    q_90 = np.array([q_90[3], q_90[0], q_90[1], q_90[2]])  # Convert to (w,x,y,z)

    t_source = np.array([0.0, 1.0])
    q_source = np.array([q_0, q_90])

    # Interpolate at midpoint
    t_target = np.array([0.5])
    q_interp = slerp_quaternions(t_target, t_source, q_source)

    # Should be approximately 45° rotation around z-axis
    q_45 = Rotation.from_euler("z", 45, degrees=True).as_quat()
    q_45_wxyz = np.array([q_45[3], q_45[0], q_45[1], q_45[2]])

    np.testing.assert_allclose(q_interp[0], q_45_wxyz, atol=1e-6)


def test_compute_omega_constant_rotation():
    """Constant rotation gives constant omega."""
    # Create constant angular velocity: 0.1 rad/s around z-axis
    omega_const = np.array([0.0, 0.0, 0.1])
    dt = 0.005  # 200 Hz
    n = 200
    t = np.arange(n) * dt

    # Integrate to get quaternion trajectory
    q = np.zeros((n, 4))
    q[0] = np.array([1.0, 0.0, 0.0, 0.0])  # Identity

    for i in range(1, n):
        # Create delta quaternion from omega
        theta = np.linalg.norm(omega_const) * dt
        half_theta = 0.5 * theta
        axis = omega_const / np.linalg.norm(omega_const)
        dq = np.array([np.cos(half_theta), *(axis * np.sin(half_theta))])
        # Quaternion multiplication
        q[i] = quat_normalize(
            np.array(
                [
                    q[i - 1, 0] * dq[0]
                    - q[i - 1, 1] * dq[1]
                    - q[i - 1, 2] * dq[2]
                    - q[i - 1, 3] * dq[3],
                    q[i - 1, 0] * dq[1]
                    + q[i - 1, 1] * dq[0]
                    + q[i - 1, 2] * dq[3]
                    - q[i - 1, 3] * dq[2],
                    q[i - 1, 0] * dq[2]
                    - q[i - 1, 1] * dq[3]
                    + q[i - 1, 2] * dq[0]
                    + q[i - 1, 3] * dq[1],
                    q[i - 1, 0] * dq[3]
                    + q[i - 1, 1] * dq[2]
                    - q[i - 1, 2] * dq[1]
                    + q[i - 1, 3] * dq[0],
                ]
            )
        )

    # Compute omega from quaternions
    omega_computed = compute_omega_from_quaternions(t, q, savgol_window=31, savgol_order=3)

    # Should recover constant omega (allowing for boundary effects)
    # Check middle 50% of the signal where boundary effects are minimal
    mid_start = n // 4
    mid_end = 3 * n // 4
    # Check each axis independently
    for i in range(3):
        np.testing.assert_allclose(
            omega_computed[mid_start:mid_end, i], omega_const[i], atol=0.01, rtol=0.1
        )


def test_compute_omega_stationary():
    """Stationary quaternion gives zero omega."""
    n = 100
    dt = 0.005
    t = np.arange(n) * dt

    # All quaternions are identity (no rotation)
    q = np.tile([1.0, 0.0, 0.0, 0.0], (n, 1))

    omega = compute_omega_from_quaternions(t, q, savgol_window=31, savgol_order=3)

    # Should be very close to zero
    np.testing.assert_allclose(omega, 0.0, atol=1e-8)


def test_convert_tumvi_sequence_output_contract(tmp_path):
    """Output has all required NpzDataset fields."""
    # Create synthetic TUM-VI CSV files
    imu_csv = tmp_path / "imu_data.csv"
    mocap_csv = tmp_path / "mocap_data.csv"

    # Generate synthetic IMU data (200 Hz, 5 seconds)
    n_imu = 1000
    t_imu_ns = np.linspace(0, 5e9, n_imu)  # 5 seconds in nanoseconds
    gyro = np.random.randn(n_imu, 3) * 0.01  # Small random gyro readings
    accel = np.random.randn(n_imu, 3) * 0.1 + np.array([0, 0, 9.81])  # Near gravity

    # Write IMU CSV
    imu_header = (
        "#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],"
        "a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]"
    )
    imu_data = np.column_stack([t_imu_ns, gyro, accel])
    np.savetxt(imu_csv, imu_data, delimiter=",", header=imu_header, comments="")

    # Generate synthetic MoCap data (120 Hz, 5 seconds)
    n_mocap = 600
    t_mocap_ns = np.linspace(0, 5e9, n_mocap)
    # Identity quaternions with small random perturbations
    quats = np.tile([1.0, 0.0, 0.0, 0.0], (n_mocap, 1))
    quats[:, 1:] += np.random.randn(n_mocap, 3) * 0.01
    quats = quat_normalize(quats)
    pos = np.random.randn(n_mocap, 3) * 0.1  # Random positions

    # Write MoCap CSV
    mocap_header = (
        "#timestamp [ns],p_RS_R_x [m],p_RS_R_y [m],p_RS_R_z [m],"
        "q_RS_w [],q_RS_x [],q_RS_y [],q_RS_z []"
    )
    mocap_data = np.column_stack([t_mocap_ns, pos, quats])
    np.savetxt(mocap_csv, mocap_data, delimiter=",", header=mocap_header, comments="")

    # Convert
    dataset = convert_tumvi_sequence(imu_csv, mocap_csv)

    # Check all required fields exist
    assert isinstance(dataset, NpzDataset)
    assert hasattr(dataset, "t")
    assert hasattr(dataset, "omega_true")
    assert hasattr(dataset, "omega_meas")
    assert hasattr(dataset, "acc_true")
    assert hasattr(dataset, "temp")
    assert hasattr(dataset, "quat_true")
    assert hasattr(dataset, "bias_true")

    # Check shapes
    n = len(dataset.t)
    assert dataset.omega_true.shape == (n, 3)
    assert dataset.omega_meas.shape == (n, 3)
    assert dataset.acc_true.shape == (n, 3)
    assert dataset.temp.shape == (n,)
    assert dataset.quat_true.shape == (n, 4)
    assert dataset.bias_true.shape == (n, 3)

    # Check temperature is constant 25°C
    assert np.allclose(dataset.temp, 25.0)

    # Check pseudo-bias = omega_meas - omega_true (not zeros)
    expected_bias = dataset.omega_meas - dataset.omega_true
    assert np.allclose(dataset.bias_true, expected_bias)


def test_compute_omega_shape():
    """Output shape matches input length."""
    n = 150
    dt = 0.005
    t = np.arange(n) * dt

    # Create random valid quaternions
    q = np.random.randn(n, 4)
    q = quat_normalize(q)

    omega = compute_omega_from_quaternions(t, q, savgol_window=31, savgol_order=3)

    assert omega.shape == (n, 3)


def test_slerp_quaternions_preserves_unit_norm():
    """Interpolated quaternions remain unit quaternions."""
    t_source = np.linspace(0, 1, 10)
    t_target = np.linspace(0, 1, 50)

    # Create random quaternions and normalize
    q_source = np.random.randn(10, 4)
    q_source = quat_normalize(q_source)

    q_interp = slerp_quaternions(t_target, t_source, q_source)

    # Check all interpolated quaternions have unit norm
    norms = np.linalg.norm(q_interp, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-6)


def test_compute_omega_even_window_adjustment():
    """Even Savitzky-Golay window is adjusted to odd."""
    n = 100
    dt = 0.005
    t = np.arange(n) * dt
    q = np.tile([1.0, 0.0, 0.0, 0.0], (n, 1))

    # Should not raise error with even window (gets adjusted internally)
    omega = compute_omega_from_quaternions(t, q, savgol_window=30, savgol_order=3)

    assert omega.shape == (n, 3)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
