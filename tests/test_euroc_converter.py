"""Tests for EuRoC MAV dataset converter.

Uses synthetic EuRoC-format CSV files to test the converter without
requiring the actual dataset to be downloaded.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

from mems_ai_calibration.converters.euroc import (
    _logmap_omega_from_quats,
    convert_euroc_sequence,
    interpolate_gt_to_imu,
    load_euroc_gt,
    load_euroc_imu,
)


def _create_euroc_fixture(
    n_imu: int = 1000,
    n_gt: int = 500,
    seed: int = 42,
) -> Path:
    """Create a synthetic EuRoC sequence directory for testing."""
    rng = np.random.default_rng(seed)
    tmpdir = Path(tempfile.mkdtemp())

    mav0 = tmpdir / "mav0"
    imu_dir = mav0 / "imu0"
    gt_dir = mav0 / "state_groundtruth_estimate0"
    imu_dir.mkdir(parents=True)
    gt_dir.mkdir(parents=True)

    # IMU data: 200 Hz, starting at 1e18 ns
    dt_imu = 0.005  # 200 Hz
    t0_ns = int(1e18)
    t_imu_ns = t0_ns + (np.arange(n_imu) * dt_imu * 1e9).astype(np.int64)

    # Constant rotation + noise
    omega_true = np.array([0.1, -0.05, 0.02])
    gyro_bias = np.array([0.01, -0.005, 0.003])
    gyro = np.tile(omega_true + gyro_bias, (n_imu, 1))
    gyro += 0.001 * rng.standard_normal((n_imu, 3))

    accel = np.zeros((n_imu, 3))
    accel[:, 2] = 9.81  # specific force (up)
    accel += 0.01 * rng.standard_normal((n_imu, 3))

    # Write IMU CSV
    imu_header = (
        "#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],"
        "w_RS_S_z [rad s^-1],a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],"
        "a_RS_S_z [m s^-2]"
    )
    imu_data = np.column_stack([t_imu_ns, gyro, accel])
    np.savetxt(
        imu_dir / "data.csv", imu_data, delimiter=",",
        header=imu_header[1:], comments="#", fmt="%.0f" + ",%.10f" * 6,
    )

    # GT data: 100 Hz, same time range
    dt_gt = 0.01  # 100 Hz
    t_gt_ns = t0_ns + (np.arange(n_gt) * dt_gt * 1e9).astype(np.int64)
    # Make sure GT covers IMU range
    duration_imu = (n_imu - 1) * dt_imu
    duration_gt = (n_gt - 1) * dt_gt
    assert duration_gt >= duration_imu * 0.8, "GT should cover most of IMU range"

    # Position: constant
    position = np.zeros((n_gt, 3))

    # Quaternion: identity (w=1, x=y=z=0)
    quat = np.zeros((n_gt, 4))
    quat[:, 0] = 1.0  # w

    # Velocity: zero
    velocity = np.zeros((n_gt, 3))

    # Biases: constant
    bias_w = np.tile(gyro_bias, (n_gt, 1))
    bias_a = np.zeros((n_gt, 3))

    # Write GT CSV
    gt_header = (
        "#timestamp [ns],p_RS_R_x [m],p_RS_R_y [m],p_RS_R_z [m],"
        "q_RS_w [],q_RS_x [],q_RS_y [],q_RS_z [],"
        "v_RS_R_x [m s^-1],v_RS_R_y [m s^-1],v_RS_R_z [m s^-1],"
        "b_w_RS_S_x [rad s^-1],b_w_RS_S_y [rad s^-1],"
        "b_w_RS_S_z [rad s^-1],"
        "b_a_RS_S_x [m s^-2],b_a_RS_S_y [m s^-2],b_a_RS_S_z [m s^-2]"
    )
    gt_data = np.column_stack([t_gt_ns, position, quat, velocity, bias_w, bias_a])
    np.savetxt(
        gt_dir / "data.csv", gt_data, delimiter=",",
        header=gt_header[1:], comments="#", fmt="%.0f" + ",%.10f" * 16,
    )

    return tmpdir


class TestLoadEuRoCIMU:
    def test_loads_correct_shapes(self):
        tmpdir = _create_euroc_fixture(n_imu=500)
        t, gyro, accel = load_euroc_imu(tmpdir / "mav0" / "imu0" / "data.csv")
        assert t.shape == (500,)
        assert gyro.shape == (500, 3)
        assert accel.shape == (500, 3)

    def test_timestamps_monotonic(self):
        tmpdir = _create_euroc_fixture(n_imu=500)
        t, _, _ = load_euroc_imu(tmpdir / "mav0" / "imu0" / "data.csv")
        assert np.all(np.diff(t) > 0)

    def test_dt_approximately_5ms(self):
        tmpdir = _create_euroc_fixture(n_imu=500)
        t, _, _ = load_euroc_imu(tmpdir / "mav0" / "imu0" / "data.csv")
        dt = np.diff(t)
        assert abs(np.mean(dt) - 0.005) < 0.001


class TestLoadEuRoCGT:
    def test_loads_all_fields(self):
        tmpdir = _create_euroc_fixture(n_imu=200, n_gt=200)
        gt = load_euroc_gt(tmpdir / "mav0" / "state_groundtruth_estimate0" / "data.csv")
        assert "t_s" in gt
        assert "quat_wxyz" in gt
        assert "gyro_bias" in gt
        assert "accel_bias" in gt
        assert gt["gyro_bias"].shape == (200, 3)

    def test_bias_values_reasonable(self):
        tmpdir = _create_euroc_fixture(n_imu=200, n_gt=200)
        gt = load_euroc_gt(tmpdir / "mav0" / "state_groundtruth_estimate0" / "data.csv")
        # Gyro bias should be small (< 1 rad/s)
        assert np.max(np.abs(gt["gyro_bias"])) < 1.0


class TestInterpolateGT:
    def test_clips_to_gt_range(self):
        tmpdir = _create_euroc_fixture(n_imu=1000, n_gt=500)
        t_imu, _, _ = load_euroc_imu(tmpdir / "mav0" / "imu0" / "data.csv")
        gt = load_euroc_gt(tmpdir / "mav0" / "state_groundtruth_estimate0" / "data.csv")
        result = interpolate_gt_to_imu(t_imu, gt)
        # Result timestamps should be within GT range
        assert result["t_s"][0] >= gt["t_s"][0]
        assert result["t_s"][-1] <= gt["t_s"][-1]

    def test_quaternions_normalized(self):
        tmpdir = _create_euroc_fixture(n_imu=1000, n_gt=500)
        t_imu, _, _ = load_euroc_imu(tmpdir / "mav0" / "imu0" / "data.csv")
        gt = load_euroc_gt(tmpdir / "mav0" / "state_groundtruth_estimate0" / "data.csv")
        result = interpolate_gt_to_imu(t_imu, gt)
        norms = np.linalg.norm(result["quat_wxyz"], axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-6)

    def test_bias_interpolated(self):
        tmpdir = _create_euroc_fixture(n_imu=1000, n_gt=500)
        t_imu, _, _ = load_euroc_imu(tmpdir / "mav0" / "imu0" / "data.csv")
        gt = load_euroc_gt(tmpdir / "mav0" / "state_groundtruth_estimate0" / "data.csv")
        result = interpolate_gt_to_imu(t_imu, gt)
        # Bias should be constant (our fixture has constant bias)
        bias = result["gyro_bias"]
        assert bias.shape[1] == 3
        np.testing.assert_allclose(bias.std(axis=0), 0.0, atol=1e-6)


class TestLogmapOmega:
    def test_identity_gives_zero(self):
        n = 100
        t = np.arange(n) * 0.005
        q = np.zeros((n, 4))
        q[:, 0] = 1.0
        omega = _logmap_omega_from_quats(t, q)
        np.testing.assert_allclose(omega, 0.0, atol=1e-6)

    def test_constant_rotation(self):
        """Constant rotation about z-axis should give constant omega_z."""
        from scipy.spatial.transform import Rotation

        n = 200
        dt = 0.005
        t = np.arange(n) * dt
        omega_z = 1.0  # rad/s

        # Build quaternion trajectory
        angles = omega_z * t
        rots = Rotation.from_rotvec(np.column_stack([np.zeros(n), np.zeros(n), angles]))
        q_xyzw = rots.as_quat()
        q_wxyz = q_xyzw[:, [3, 0, 1, 2]]

        omega = _logmap_omega_from_quats(t, q_wxyz)

        # omega_z should be ~1.0 rad/s, others ~0
        np.testing.assert_allclose(omega[2:-2, 2], omega_z, atol=0.01)
        np.testing.assert_allclose(omega[2:-2, 0], 0.0, atol=0.01)
        np.testing.assert_allclose(omega[2:-2, 1], 0.0, atol=0.01)


class TestConvertEuRoC:
    def test_converts_to_npzdataset(self):
        tmpdir = _create_euroc_fixture(n_imu=1000, n_gt=500)
        ds = convert_euroc_sequence(tmpdir, use_gt_bias=True)
        assert ds.t.shape[0] > 0
        assert ds.omega_meas.shape[1] == 3
        assert ds.bias_true.shape[1] == 3
        assert ds.quat_true.shape[1] == 4

    def test_gt_bias_vs_pseudo_bias(self):
        tmpdir = _create_euroc_fixture(n_imu=1000, n_gt=500)
        ds_gt = convert_euroc_sequence(tmpdir, use_gt_bias=True)
        ds_pseudo = convert_euroc_sequence(tmpdir, use_gt_bias=False)

        # GT bias should be cleaner (lower std) than pseudo-bias
        gt_std = np.std(ds_gt.bias_true)
        pseudo_std = np.std(ds_pseudo.bias_true)
        assert gt_std < pseudo_std

    def test_save_and_reload(self):
        import tempfile as tf

        tmpdir = _create_euroc_fixture(n_imu=1000, n_gt=500)
        ds = convert_euroc_sequence(tmpdir, use_gt_bias=True)

        with tf.TemporaryDirectory() as td:
            path = Path(td) / "test.npz"
            ds.save(path)
            ds_loaded = ds.load(path)
            np.testing.assert_array_equal(ds.t, ds_loaded.t)
            np.testing.assert_array_equal(ds.bias_true, ds_loaded.bias_true)

    def test_missing_imu_raises(self):
        import tempfile as tf

        with tf.TemporaryDirectory() as td:
            tmpdir = Path(td)
            (tmpdir / "mav0" / "imu0").mkdir(parents=True)
            (tmpdir / "mav0" / "state_groundtruth_estimate0").mkdir(parents=True)
            with pytest.raises(FileNotFoundError):
                convert_euroc_sequence(tmpdir)
