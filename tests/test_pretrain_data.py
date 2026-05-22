"""Tests for IMUSequenceDataset pretrain data loader."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mems_ai_calibration.pretrain_data import IMUSequenceDataset


def _make_tiny_npz(path, n=500, seed=42):
    """Create a minimal NpzDataset .npz file."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) * 0.005
    np.savez_compressed(
        str(path),
        t=t,
        omega_true=rng.standard_normal((n, 3)).astype(np.float32),
        omega_meas=rng.standard_normal((n, 3)).astype(np.float32) * 0.1,
        acc_true=rng.standard_normal((n, 3)).astype(np.float32) + np.array([0, 0, -9.81]),
        temp=np.ones(n, dtype=np.float32) * 25.0,
        quat_true=np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (n, 1)),
        bias_true=rng.standard_normal((n, 3)).astype(np.float32) * 0.01,
    )
    return path


def test_imu_sequence_dataset_shape(tmp_path):
    """Output shape = (seq_len, 6)."""
    p = _make_tiny_npz(tmp_path / "a.npz", n=500)
    ds = IMUSequenceDataset([p], seq_len=100, stride=50, normalize=False)
    assert len(ds) > 0
    item = ds[0]
    assert item.shape == (100, 6)
    assert item.dtype == torch.float32


def test_no_cross_file_leakage(tmp_path):
    """Windows from different NPZ files must not overlap."""
    p1 = _make_tiny_npz(tmp_path / "a.npz", n=200, seed=1)
    p2 = _make_tiny_npz(tmp_path / "b.npz", n=200, seed=2)

    ds_combined = IMUSequenceDataset([p1, p2], seq_len=100, stride=50, normalize=False)
    ds_a = IMUSequenceDataset([p1], seq_len=100, stride=50, normalize=False)
    ds_b = IMUSequenceDataset([p2], seq_len=100, stride=50, normalize=False)

    # Combined count should equal sum of individual counts
    assert len(ds_combined) == len(ds_a) + len(ds_b)

    # First windows should match file a, last should match file b
    np.testing.assert_array_equal(ds_combined[0].numpy(), ds_a[0].numpy())
    np.testing.assert_array_equal(ds_combined[len(ds_a)].numpy(), ds_b[0].numpy())


def test_stride_controls_overlap(tmp_path):
    """stride=seq_len → no overlap; stride=1 → max overlap."""
    p = _make_tiny_npz(tmp_path / "a.npz", n=300)

    ds_no_overlap = IMUSequenceDataset([p], seq_len=100, stride=100, normalize=False)
    ds_max_overlap = IMUSequenceDataset([p], seq_len=100, stride=1, normalize=False)

    # No overlap: floor((300-100)/100) + 1 = 3
    assert len(ds_no_overlap) == 3
    # Max overlap: 300-100+1 = 201
    assert len(ds_max_overlap) == 201


def test_normalization(tmp_path):
    """normalize=True → mean ≈ 0, std ≈ 1 across all data."""
    p = _make_tiny_npz(tmp_path / "a.npz", n=1000)
    ds = IMUSequenceDataset([p], seq_len=50, stride=25, normalize=True)

    all_data = np.stack([ds[i].numpy() for i in range(len(ds))], axis=0)
    flat = all_data.reshape(-1, 6)

    np.testing.assert_allclose(flat.mean(axis=0), 0.0, atol=0.05)
    np.testing.assert_allclose(flat.std(axis=0), 1.0, atol=0.05)


def test_short_file_skipped(tmp_path):
    """Files shorter than seq_len are gracefully skipped."""
    short = _make_tiny_npz(tmp_path / "short.npz", n=30)
    long = _make_tiny_npz(tmp_path / "long.npz", n=200)

    ds = IMUSequenceDataset([short, long], seq_len=100, stride=50, normalize=False)

    # Only long file contributes windows
    ds_long_only = IMUSequenceDataset([long], seq_len=100, stride=50, normalize=False)
    assert len(ds) == len(ds_long_only)


def test_save_load_normalizer(tmp_path):
    """Normalizer round-trip via save/load."""
    p = _make_tiny_npz(tmp_path / "a.npz", n=500)
    ds = IMUSequenceDataset([p], seq_len=100, stride=50, normalize=True)

    norm_path = tmp_path / "norm.npz"
    ds.save_normalizer(norm_path)
    mu, sigma = IMUSequenceDataset.load_normalizer(norm_path)

    np.testing.assert_array_equal(mu, ds.mu)
    np.testing.assert_array_equal(sigma, ds.sigma)


def test_empty_dataset():
    """Empty path list produces empty dataset."""
    ds = IMUSequenceDataset([], seq_len=100, stride=50)
    assert len(ds) == 0
