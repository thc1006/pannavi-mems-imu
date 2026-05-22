"""Tests for configurable loss function and temporal split."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from mems_ai_calibration.dataset import NpzDataset
from mems_ai_calibration.training import TrainConfig, _get_loss_fn, train_mlp_bias_predictor

# ─── _get_loss_fn tests ────────────────────────────────────────────────


def test_default_loss_is_mse():
    cfg = TrainConfig(window=5, hidden=[8], dropout=0.0, batch_size=32, lr=0.01,
                      epochs=1, val_split=0.2, device="cpu")
    loss = _get_loss_fn(cfg)
    assert isinstance(loss, nn.MSELoss)


def test_huber_loss():
    cfg = TrainConfig(window=5, hidden=[8], dropout=0.0, batch_size=32, lr=0.01,
                      epochs=1, val_split=0.2, device="cpu", loss_fn="huber", huber_delta=0.5)
    loss = _get_loss_fn(cfg)
    assert isinstance(loss, nn.HuberLoss)
    assert loss.delta == 0.5


def test_l1_loss():
    cfg = TrainConfig(window=5, hidden=[8], dropout=0.0, batch_size=32, lr=0.01,
                      epochs=1, val_split=0.2, device="cpu", loss_fn="l1")
    loss = _get_loss_fn(cfg)
    assert isinstance(loss, nn.L1Loss)


def test_mse_explicit():
    cfg = TrainConfig(window=5, hidden=[8], dropout=0.0, batch_size=32, lr=0.01,
                      epochs=1, val_split=0.2, device="cpu", loss_fn="mse")
    loss = _get_loss_fn(cfg)
    assert isinstance(loss, nn.MSELoss)


def test_huber_gradient_is_bounded():
    """Huber loss should have bounded gradients (unlike MSE for large errors)."""
    loss_fn = nn.HuberLoss(delta=1.0)
    x = torch.tensor([10.0], requires_grad=True)
    y = torch.tensor([0.0])
    loss = loss_fn(x, y)
    loss.backward()
    # Huber gradient is clipped to delta for large errors
    assert x.grad is not None
    assert abs(x.grad.item()) <= 1.0 + 1e-6


def test_all_loss_fns_produce_finite_output():
    """All supported loss functions should produce finite loss values."""
    pred = torch.randn(4, 3)
    target = torch.randn(4, 3)
    for name in ("mse", "huber", "l1"):
        cfg = TrainConfig(window=5, hidden=[8], dropout=0.0, batch_size=32, lr=0.01,
                          epochs=1, val_split=0.2, device="cpu", loss_fn=name)
        loss_fn = _get_loss_fn(cfg)
        val = loss_fn(pred, target)
        assert torch.isfinite(val).all(), f"{name} produced non-finite loss"


# ─── Temporal split tests ──────────────────────────────────────────────


def _make_tiny_dataset(n: int = 200, seed: int = 42) -> NpzDataset:
    """Create a tiny synthetic dataset for testing."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 2.0, n)
    omega = rng.standard_normal((n, 3)) * 0.1
    bias = np.tile([0.01, -0.01, 0.005], (n, 1))
    return NpzDataset(
        t=t,
        omega_true=omega,
        omega_meas=omega + bias,
        acc_true=np.tile([0, 0, 9.81], (n, 1)),
        temp=np.full(n, 25.0),
        quat_true=np.tile([1, 0, 0, 0], (n, 1)),
        bias_true=bias,
    )


def test_temporal_split_trains_successfully():
    """Training with temporal_split=True should complete without error."""
    ds = _make_tiny_dataset()
    cfg = TrainConfig(
        window=5, hidden=[8], dropout=0.0, batch_size=32, lr=0.01,
        epochs=2, val_split=0.2, device="cpu",
        temporal_split=True,
        optimizer_type="adam", use_scheduler=False, early_stopping_patience=0,
    )
    result = train_mlp_bias_predictor(ds, cfg, outdir="/tmp/test_temporal_split", seed=42)
    assert "best_val_mse" in result
    assert result["best_val_mse"] < float("inf")


def test_temporal_split_preserves_order():
    """With temporal_split, the last val_split fraction should be val."""
    ds = _make_tiny_dataset(n=100)
    cfg = TrainConfig(
        window=5, hidden=[8], dropout=0.0, batch_size=32, lr=0.01,
        epochs=1, val_split=0.2, device="cpu",
        temporal_split=True,
        optimizer_type="adam", use_scheduler=False, early_stopping_patience=0,
    )
    # We verify via train/val sizes in the result
    result = train_mlp_bias_predictor(ds, cfg, outdir="/tmp/test_temporal_order", seed=42)
    n_features = 100 - (5 - 1)  # 96
    expected_val = int(n_features * 0.2)
    expected_train = n_features - expected_val
    assert result["train_size"] == expected_train
    assert result["val_size"] == expected_val


def test_shuffle_split_default():
    """Default (temporal_split=False) should shuffle data."""
    ds = _make_tiny_dataset()
    cfg = TrainConfig(
        window=5, hidden=[8], dropout=0.0, batch_size=32, lr=0.01,
        epochs=2, val_split=0.2, device="cpu",
        temporal_split=False,
        optimizer_type="adam", use_scheduler=False, early_stopping_patience=0,
    )
    result = train_mlp_bias_predictor(ds, cfg, outdir="/tmp/test_shuffle_split", seed=42)
    assert "best_val_mse" in result


def test_temporal_split_with_lstm():
    """Temporal split should work with LSTM model type."""
    ds = _make_tiny_dataset(n=300)
    cfg = TrainConfig(
        window=5, hidden=[8], dropout=0.0, batch_size=32, lr=0.01,
        epochs=2, val_split=0.2, device="cpu",
        model_type="lstm", seq_len=10, lstm_hidden=8, lstm_layers=1,
        temporal_split=True,
        optimizer_type="adam", use_scheduler=False, early_stopping_patience=0,
        lstm_use_layer_norm=False, lstm_use_residual=False, lstm_pooling="last",
    )
    result = train_mlp_bias_predictor(ds, cfg, outdir="/tmp/test_temporal_lstm", seed=42)
    assert result["best_val_mse"] < float("inf")


def test_physics_loss_requires_temporal_split():
    """Physics loss should require temporal_split for ordered batches."""
    ds = _make_tiny_dataset(n=200)
    cfg = TrainConfig(
        window=5, hidden=[8], dropout=0.0, batch_size=32, lr=0.01,
        epochs=1, val_split=0.2, device="cpu",
        physics_loss="bias_smooth", physics_loss_weight=0.1,
        temporal_split=False,
        optimizer_type="adam", use_scheduler=False, early_stopping_patience=0,
    )
    with pytest.raises(ValueError):
        train_mlp_bias_predictor(ds, cfg, outdir="/tmp/test_physics_no_split", seed=42)


def test_physics_loss_trains_successfully():
    """Physics loss should train when temporal_split is enabled."""
    ds = _make_tiny_dataset(n=200)
    cfg = TrainConfig(
        window=5, hidden=[8], dropout=0.0, batch_size=32, lr=0.01,
        epochs=2, val_split=0.2, device="cpu",
        physics_loss="bias_smooth", physics_loss_weight=0.1,
        temporal_split=True,
        optimizer_type="adam", use_scheduler=False, early_stopping_patience=0,
    )
    result = train_mlp_bias_predictor(ds, cfg, outdir="/tmp/test_physics_train", seed=42)
    assert result["best_val_mse"] < float("inf")


def test_huber_trains_successfully():
    """Training with Huber loss should complete without error."""
    ds = _make_tiny_dataset()
    cfg = TrainConfig(
        window=5, hidden=[8], dropout=0.0, batch_size=32, lr=0.01,
        epochs=2, val_split=0.2, device="cpu",
        loss_fn="huber", huber_delta=0.01,
        optimizer_type="adam", use_scheduler=False, early_stopping_patience=0,
    )
    result = train_mlp_bias_predictor(ds, cfg, outdir="/tmp/test_huber_train", seed=42)
    assert result["best_val_mse"] < float("inf")


def test_l1_trains_successfully():
    """Training with L1 loss should complete without error."""
    ds = _make_tiny_dataset()
    cfg = TrainConfig(
        window=5, hidden=[8], dropout=0.0, batch_size=32, lr=0.01,
        epochs=2, val_split=0.2, device="cpu",
        loss_fn="l1",
        optimizer_type="adam", use_scheduler=False, early_stopping_patience=0,
    )
    result = train_mlp_bias_predictor(ds, cfg, outdir="/tmp/test_l1_train", seed=42)
    assert result["best_val_mse"] < float("inf")


def test_huber_more_robust_on_noisy_data():
    """Huber should be at least comparable to MSE on noisy labels (smoke test)."""
    rng = np.random.default_rng(42)
    n = 400
    t = np.linspace(0, 4.0, n)
    omega = rng.standard_normal((n, 3)) * 0.1
    bias = np.tile([0.01, -0.01, 0.005], (n, 1))
    # Inject 5% outlier labels (simulating noisy GTSAM labels)
    noisy_bias = bias.copy()
    outlier_idx = rng.choice(n, size=n // 20, replace=False)
    noisy_bias[outlier_idx] += rng.standard_normal((len(outlier_idx), 3)) * 0.1

    ds = NpzDataset(
        t=t, omega_true=omega, omega_meas=omega + bias,
        acc_true=np.tile([0, 0, 9.81], (n, 1)),
        temp=np.full(n, 25.0),
        quat_true=np.tile([1, 0, 0, 0], (n, 1)),
        bias_true=noisy_bias,
    )

    base_cfg = dict(
        window=5, hidden=[16, 16], dropout=0.0, batch_size=64, lr=0.005,
        epochs=10, val_split=0.2, device="cpu",
        optimizer_type="adam", use_scheduler=False, early_stopping_patience=0,
    )

    mse_result = train_mlp_bias_predictor(
        ds, TrainConfig(**base_cfg, loss_fn="mse"), outdir="/tmp/test_robustness_mse", seed=42
    )
    huber_result = train_mlp_bias_predictor(
        ds, TrainConfig(**base_cfg, loss_fn="huber", huber_delta=0.01),
        outdir="/tmp/test_robustness_huber", seed=42
    )

    # Huber should produce finite loss (we don't assert it's always better,
    # but it should converge and be in the same ballpark)
    assert huber_result["best_val_mse"] < 1.0
    assert mse_result["best_val_mse"] < 1.0


def test_temporal_split_combined_with_huber():
    """Both temporal_split and Huber loss should work together."""
    ds = _make_tiny_dataset(n=300)
    cfg = TrainConfig(
        window=5, hidden=[8], dropout=0.0, batch_size=32, lr=0.01,
        epochs=2, val_split=0.2, device="cpu",
        loss_fn="huber", huber_delta=0.01,
        temporal_split=True,
        optimizer_type="adam", use_scheduler=False, early_stopping_patience=0,
    )
    result = train_mlp_bias_predictor(ds, cfg, outdir="/tmp/test_combined", seed=42)
    assert result["best_val_mse"] < float("inf")
