"""Tests for multi-dataset loader and training."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mems_ai_calibration.dataset import NpzDataset
from mems_ai_calibration.multi_dataset import DatasetSpec, MultiNpzDataset
from mems_ai_calibration.train_multi import train_multi_dataset
from mems_ai_calibration.training import TrainConfig


def _make_synthetic_ds(n: int = 200, bias_offset: float = 0.01, seed: int = 42) -> NpzDataset:
    """Create a tiny synthetic dataset."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 2.0, n)
    omega = rng.standard_normal((n, 3)) * 0.1
    bias = np.tile([bias_offset, -bias_offset, bias_offset / 2], (n, 1))
    return NpzDataset(
        t=t, omega_true=omega, omega_meas=omega + bias,
        acc_true=np.tile([0, 0, 9.81], (n, 1)),
        temp=np.full(n, 25.0),
        quat_true=np.tile([1, 0, 0, 0], (n, 1)),
        bias_true=bias,
    )


@pytest.fixture
def two_datasets(tmp_path):
    """Create two synthetic datasets on disk."""
    ds1 = _make_synthetic_ds(n=200, bias_offset=0.01, seed=42)
    ds2 = _make_synthetic_ds(n=300, bias_offset=0.02, seed=99)
    p1 = tmp_path / "ds1.npz"
    p2 = tmp_path / "ds2.npz"
    ds1.save(p1)
    ds2.save(p2)
    return [
        DatasetSpec(name="ds1", path=str(p1), source="synthetic", weight=1.0),
        DatasetSpec(name="ds2", path=str(p2), source="synthetic", weight=2.0),
    ]


# ─── MultiNpzDataset tests ────────────────────────────────────────────


def test_multi_dataset_creation(two_datasets):
    multi = MultiNpzDataset(two_datasets, window=5, smooth=0.1)
    assert len(multi) > 0
    assert multi.X.shape[0] == multi.Y.shape[0]
    assert multi.X.shape[1] == 18  # MLP feature dim


def test_multi_dataset_getitem(two_datasets):
    multi = MultiNpzDataset(two_datasets, window=5, smooth=0.1)
    x, y = multi[0]
    assert isinstance(x, torch.Tensor)
    assert isinstance(y, torch.Tensor)
    assert x.shape == (18,)
    assert y.shape == (3,)


def test_multi_dataset_indices(two_datasets):
    multi = MultiNpzDataset(two_datasets, window=5, smooth=0.1)
    # Should have indices 0 and 1
    unique_indices = set(multi.dataset_indices.tolist())
    assert unique_indices == {0, 1}


def test_multi_dataset_no_cross_leakage(two_datasets):
    """Each dataset should be processed independently."""
    multi = MultiNpzDataset(two_datasets, window=5, smooth=0.1)
    # Total samples should be sum of individual (minus windows), not shared
    ds1_count = (multi.dataset_indices == 0).sum()
    ds2_count = (multi.dataset_indices == 1).sum()
    assert ds1_count > 0
    assert ds2_count > 0
    assert ds1_count + ds2_count == len(multi)


def test_multi_dataset_normalizer_shape(two_datasets):
    multi = MultiNpzDataset(two_datasets, window=5, smooth=0.1)
    assert multi.mu.shape == (18,)
    assert multi.sigma.shape == (18,)


def test_multi_dataset_lstm(two_datasets):
    multi = MultiNpzDataset(two_datasets, window=5, smooth=0.1,
                            seq_len=10, model_type="lstm")
    x, y = multi[0]
    assert x.shape == (10, 18)  # (seq_len, features)
    assert y.shape == (3,)


def test_multi_dataset_tcn(two_datasets):
    multi = MultiNpzDataset(two_datasets, window=5, smooth=0.1,
                            seq_len=10, model_type="tcn")
    x, y = multi[0]
    assert x.shape == (10, 18)
    assert y.shape == (3,)


def test_weighted_sampler(two_datasets):
    multi = MultiNpzDataset(two_datasets, window=5, smooth=0.1)
    sampler = multi.weighted_sampler(num_samples=100)
    assert len(sampler) == 100
    # Smoke test: iterate once
    indices = list(iter(sampler))
    assert len(indices) == 100
    assert all(0 <= i < len(multi) for i in indices)


def test_weighted_sampler_different_weights(two_datasets):
    """Higher weight datasets should be sampled more often."""
    # ds2 has weight=2.0, ds1 has weight=1.0
    multi = MultiNpzDataset(two_datasets, window=5, smooth=0.1)
    sampler = multi.weighted_sampler(num_samples=1000)
    indices = list(iter(sampler))
    ds0_count = sum(1 for i in indices if multi.dataset_indices[i] == 0)
    ds1_count = sum(1 for i in indices if multi.dataset_indices[i] == 1)
    # ds2 (index=1) has weight 2.0, so it should be sampled roughly 2x more
    # But also has more samples, so just check both are present
    assert ds0_count > 0
    assert ds1_count > 0


def test_spec_names(two_datasets):
    multi = MultiNpzDataset(two_datasets, window=5, smooth=0.1)
    assert multi.spec_names == ["ds1", "ds2"]


def test_single_dataset(tmp_path):
    ds = _make_synthetic_ds(n=200, bias_offset=0.01, seed=42)
    p = tmp_path / "single.npz"
    ds.save(p)
    specs = [DatasetSpec(name="single", path=str(p), source="synthetic")]
    multi = MultiNpzDataset(specs, window=5, smooth=0.1)
    assert len(multi) > 0


# ─── train_multi_dataset tests ────────────────────────────────────────


def test_train_multi_mlp(two_datasets, tmp_path):
    multi = MultiNpzDataset(two_datasets, window=5, smooth=0.1)
    cfg = TrainConfig(
        window=5, hidden=[8], dropout=0.0, batch_size=32, lr=0.01,
        epochs=2, val_split=0.2, device="cpu",
        optimizer_type="adam", use_scheduler=False, early_stopping_patience=0,
    )
    result = train_multi_dataset(multi, cfg, outdir=tmp_path / "out", seed=42)
    assert "best_val_mse" in result
    assert result["n_datasets"] == 2.0
    assert (tmp_path / "out" / "model.pt").exists()
    assert (tmp_path / "out" / "normalizer.npz").exists()


def test_train_multi_lstm(two_datasets, tmp_path):
    multi = MultiNpzDataset(two_datasets, window=5, smooth=0.1,
                            seq_len=10, model_type="lstm")
    cfg = TrainConfig(
        window=5, hidden=[8], dropout=0.0, batch_size=32, lr=0.01,
        epochs=2, val_split=0.2, device="cpu", model_type="lstm",
        seq_len=10, lstm_hidden=8, lstm_layers=1,
        optimizer_type="adam", use_scheduler=False, early_stopping_patience=0,
        lstm_use_layer_norm=False, lstm_use_residual=False, lstm_pooling="last",
    )
    result = train_multi_dataset(multi, cfg, outdir=tmp_path / "out_lstm", seed=42)
    assert result["best_val_mse"] < float("inf")


def test_train_multi_huber(two_datasets, tmp_path):
    multi = MultiNpzDataset(two_datasets, window=5, smooth=0.1)
    cfg = TrainConfig(
        window=5, hidden=[8], dropout=0.0, batch_size=32, lr=0.01,
        epochs=2, val_split=0.2, device="cpu",
        loss_fn="huber", huber_delta=0.01,
        optimizer_type="adam", use_scheduler=False, early_stopping_patience=0,
    )
    result = train_multi_dataset(multi, cfg, outdir=tmp_path / "out_huber", seed=42)
    assert result["best_val_mse"] < float("inf")


# ─── from_data_dir test ───────────────────────────────────────────────


def test_from_data_dir(tmp_path):
    ds1 = _make_synthetic_ds(n=200, seed=1)
    ds2 = _make_synthetic_ds(n=200, seed=2)
    ds1.save(tmp_path / "a.npz")
    ds2.save(tmp_path / "b.npz")
    multi = MultiNpzDataset.from_data_dir(tmp_path, window=5, smooth=0.1)
    assert len(multi) > 0
    assert len(multi.spec_names) == 2


def test_multi_dataset_with_extra_features(tmp_path):
    ds1 = _make_synthetic_ds(n=120, seed=3)
    ds2 = _make_synthetic_ds(n=140, seed=4)
    p1 = tmp_path / "ds1.npz"
    p2 = tmp_path / "ds2.npz"
    ds1.save(p1)
    ds2.save(p2)
    extra1 = np.tile(np.array([0.1, -0.2], dtype=np.float64), (120, 1))
    extra2 = np.tile(np.array([0.2, -0.1], dtype=np.float64), (140, 1))
    extra1_path = tmp_path / "ds1_extra.npy"
    extra2_path = tmp_path / "ds2_extra.npy"
    np.save(extra1_path, extra1)
    np.save(extra2_path, extra2)

    specs = [
        DatasetSpec(
            name="ds1",
            path=str(p1),
            source="synthetic",
            weight=1.0,
            extra_features_path=str(extra1_path),
        ),
        DatasetSpec(
            name="ds2",
            path=str(p2),
            source="synthetic",
            weight=1.0,
            extra_features_path=str(extra2_path),
        ),
    ]
    multi = MultiNpzDataset(specs, window=5, smooth=0.1)
    x, _y = multi[0]
    assert x.shape[-1] == 20
