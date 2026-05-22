"""TDD tests for dataset.py — feature builder numerical correctness."""

import numpy as np

from mems_ai_calibration.dataset import (
    NpzDataset,
    build_features_and_labels,
    validate_dataset,
)


def _constant_dataset(n=200, omega_val=0.1, temp_val=30.0, bias_val=0.01):
    return NpzDataset(
        t=np.arange(n, dtype=np.float64) * 0.01,
        omega_true=np.zeros((n, 3), dtype=np.float64),
        omega_meas=np.full((n, 3), omega_val, dtype=np.float64),
        acc_true=np.zeros((n, 3), dtype=np.float64),
        temp=np.full(n, temp_val, dtype=np.float64),
        quat_true=np.tile([1.0, 0, 0, 0], (n, 1)).astype(np.float64),
        bias_true=np.full((n, 3), bias_val, dtype=np.float64),
    )


class TestFeatureShape:
    def test_output_length(self):
        ds = _constant_dataset(n=200)
        x, y = build_features_and_labels(ds, window=10)
        assert x.shape[0] == 200 - 9  # n - (window - 1)
        assert y.shape[0] == 200 - 9

    def test_feature_dim_18(self):
        ds = _constant_dataset()
        x, y = build_features_and_labels(ds, window=10)
        assert x.shape[1] == 18
        assert y.shape[1] == 3

    def test_window_2(self):
        ds = _constant_dataset(n=100)
        x, y = build_features_and_labels(ds, window=2)
        assert x.shape[0] == 99


class TestFeatureValuesConstantInput:
    def test_constant_omega_features(self):
        ds = _constant_dataset(n=200, omega_val=0.5)
        x, y = build_features_and_labels(ds, window=10)
        # For constant omega: mean = val, std = 0, d_omega = 0
        row = x[50]
        omega_t = row[0:3]      # omega_meas[k]
        omega_mean = row[3:6]   # mean over window
        omega_std = row[6:9]    # std over window
        d_omega = row[9:12]     # difference

        np.testing.assert_allclose(omega_t, 0.5, atol=1e-6)
        np.testing.assert_allclose(omega_mean, 0.5, atol=1e-6)
        np.testing.assert_allclose(omega_std, 0.0, atol=1e-6)
        np.testing.assert_allclose(d_omega, 0.0, atol=1e-6)

    def test_constant_temp_features(self):
        ds = _constant_dataset(n=200, temp_val=35.0)
        x, y = build_features_and_labels(ds, window=10)
        row = x[50]
        temp_t = row[15]       # temp[k]
        temp_mean = row[16]    # mean temp over window
        d_temp = row[17]       # temp difference

        np.testing.assert_allclose(temp_t, 35.0, atol=1e-6)
        np.testing.assert_allclose(temp_mean, 35.0, atol=1e-6)
        np.testing.assert_allclose(d_temp, 0.0, atol=1e-6)


class TestSmoothAlpha:
    def test_smooth_zero_preserves_raw(self):
        ds = _constant_dataset(n=100, bias_val=0.05)
        _, y = build_features_and_labels(ds, window=5, smooth=0.0)
        # smooth=0 means y[k] = y[k-1] always → stays at y[0] = bias_true[0]
        # This is the EMA behavior: alpha=0 means "never update"
        np.testing.assert_allclose(y[:, 0], 0.05, atol=1e-6)

    def test_smooth_one_tracks_input(self):
        ds = _constant_dataset(n=100, bias_val=0.05)
        _, y = build_features_and_labels(ds, window=5, smooth=1.0)
        # smooth=1 means y[k] = y_raw[k] → perfect tracking
        np.testing.assert_allclose(y[:, 0], 0.05, atol=1e-6)

    def test_smooth_reduces_noise(self):
        n = 1000
        rng = np.random.default_rng(42)
        bias_noisy = np.full((n, 3), 0.01) + rng.standard_normal((n, 3)) * 0.005
        ds = NpzDataset(
            t=np.arange(n, dtype=np.float64) * 0.01,
            omega_true=np.zeros((n, 3), dtype=np.float64),
            omega_meas=np.ones((n, 3), dtype=np.float64) * 0.1,
            acc_true=np.zeros((n, 3), dtype=np.float64),
            temp=np.full(n, 25.0, dtype=np.float64),
            quat_true=np.tile([1.0, 0, 0, 0], (n, 1)).astype(np.float64),
            bias_true=bias_noisy,
        )
        _, y_smooth = build_features_and_labels(ds, window=5, smooth=0.05)
        _, y_raw = build_features_and_labels(ds, window=5, smooth=1.0)
        # Smoothed labels should have lower variance
        assert np.std(y_smooth[:, 0]) < np.std(y_raw[:, 0])


class TestNpzDatasetIO:
    def test_save_and_load_roundtrip(self, tmp_path):
        ds = _constant_dataset(n=50)
        path = tmp_path / "test.npz"
        ds.save(path)
        loaded = NpzDataset.load(path)
        np.testing.assert_array_equal(loaded.t, ds.t)
        np.testing.assert_array_equal(loaded.omega_meas, ds.omega_meas)
        np.testing.assert_array_equal(loaded.quat_true, ds.quat_true)
        np.testing.assert_array_equal(loaded.bias_true, ds.bias_true)


class TestDatasetValidation:
    def test_non_monotonic_time_raises(self):
        ds = _constant_dataset(n=10)
        ds.t[5] = ds.t[4] - 0.01
        with np.testing.assert_raises(ValueError):
            validate_dataset(ds)

    def test_length_mismatch_raises(self):
        ds = _constant_dataset(n=10)
        ds.omega_meas = ds.omega_meas[:-1]
        with np.testing.assert_raises(ValueError):
            validate_dataset(ds)

    def test_extra_features_mismatch_raises(self):
        ds = _constant_dataset(n=10)
        extra = np.zeros((9, 2), dtype=np.float32)
        with np.testing.assert_raises(ValueError):
            build_features_and_labels(ds, window=3, extra_features=extra)


class TestExtraFeatures:
    def test_extra_features_appended(self):
        ds = _constant_dataset(n=50)
        extra = np.tile(np.array([1.5, -2.0], dtype=np.float64), (50, 1))
        x, _y = build_features_and_labels(ds, window=5, extra_features=extra)
        assert x.shape[1] == 20
        row = x[10]
        k = 10 + 4  # window - 1
        np.testing.assert_allclose(row[-2:], extra[k], atol=1e-6)


class TestLaplacianFeatures:
    def test_laplacian_feature_dim(self):
        ds = _constant_dataset(n=80)
        x, _y = build_features_and_labels(
            ds, window=5, laplacian_levels=2, laplacian_sigma=1.0
        )
        # base 18 + (levels + 1) * 3
        assert x.shape[1] == 27


class TestLabelDenoise:
    def test_savgol_constant_bias(self):
        ds = _constant_dataset(n=60, bias_val=0.02)
        _x, y = build_features_and_labels(
            ds,
            window=5,
            label_denoise="savgol",
            savgol_window=5,
            savgol_polyorder=2,
        )
        np.testing.assert_allclose(y[:, 0], 0.02, atol=1e-6)

    def test_savgol_invalid_window_raises(self):
        ds = _constant_dataset(n=10)
        with np.testing.assert_raises(ValueError):
            build_features_and_labels(
                ds,
                window=3,
                label_denoise="savgol",
                savgol_window=4,
                savgol_polyorder=2,
            )
