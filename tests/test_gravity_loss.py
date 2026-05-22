"""Tests for gravity-alignment self-supervised loss."""

from __future__ import annotations

import numpy as np
import torch
import pytest

from mems_ai_calibration.dataset import NpzDataset
from mems_ai_calibration.losses.gravity import compute_gravity_alignment_loss
from mems_ai_calibration.training import TrainConfig, train_mlp_bias_predictor


def _static_imu_data(B=4, T=40, bias=None, dt=0.005, gravity=9.81):
    """Generate static IMU data (no rotation, pure gravity in acc).

    omega_meas = bias (constant), acc_meas = [0, 0, -g] + noise
    """
    if bias is None:
        bias = torch.zeros(B, 3)
    omega = bias.unsqueeze(1).expand(B, T, 3).clone()
    acc = torch.zeros(B, T, 3)
    acc[:, :, 2] = -gravity
    return omega, acc


def test_gravity_loss_zero_bias_static():
    """Static sensor + bias=0 → loss ≈ 0."""
    B, T = 4, 40
    bias_pred = torch.zeros(B, 3, requires_grad=True)
    omega, acc = _static_imu_data(B, T)

    loss, info = compute_gravity_alignment_loss(
        bias_pred, omega, acc, dt=0.005, static_threshold=0.5,
    )
    assert loss.item() < 0.01, f"Expected ~0 loss for zero bias, got {loss.item()}"
    assert info["n_static"] > 0


def test_gravity_loss_nonzero_bias():
    """Known nonzero bias → loss > 0."""
    B, T = 4, 100
    true_bias = torch.tensor([[0.3, -0.2, 0.1]] * B)

    # Measured omega includes true bias; acc is pure gravity
    omega, acc = _static_imu_data(B, T, bias=true_bias)

    # Predict zero bias (wrong) → loss should be positive
    bias_pred = torch.zeros(B, 3, requires_grad=True)
    loss, info = compute_gravity_alignment_loss(
        bias_pred, omega, acc, dt=0.005, static_threshold=0.5,
    )
    assert loss.item() > 1e-4, f"Expected positive loss for wrong bias, got {loss.item()}"


def test_gravity_loss_gradient_flow():
    """Loss has gradient w.r.t. bias_pred."""
    B, T = 4, 60
    # Use controlled static data with known bias so gradients are guaranteed
    true_bias = torch.tensor([[0.2, -0.1, 0.05]] * B)
    omega, acc = _static_imu_data(B, T, bias=true_bias)

    bias_pred = torch.zeros(B, 3, requires_grad=True)
    loss, info = compute_gravity_alignment_loss(
        bias_pred, omega, acc, dt=0.005, static_threshold=0.5,
    )
    assert info["n_static"] > 0
    loss.backward()
    assert bias_pred.grad is not None
    assert bias_pred.grad.abs().sum() > 0, "Gradient should be nonzero"


def test_gravity_loss_static_filter():
    """High angular rate segments should not contribute to loss."""
    B, T = 2, 40
    bias_pred = torch.zeros(B, 3, requires_grad=True)

    # All timesteps have high angular rate → no static samples
    omega = torch.ones(B, T, 3) * 2.0  # 2 rad/s >> 0.5 threshold
    acc = torch.zeros(B, T, 3)
    acc[:, :, 2] = -9.81

    loss, info = compute_gravity_alignment_loss(
        bias_pred, omega, acc, dt=0.005, static_threshold=0.5,
    )
    assert info["n_static"] == 0
    # Loss should still have gradient connection (sum trick)
    loss.backward()
    assert bias_pred.grad is not None


def test_gravity_loss_correcting_true_bias_reduces_loss():
    """Using correct bias for correction should reduce loss vs wrong bias."""
    B, T = 4, 60
    true_bias = torch.tensor([[0.05, -0.03, 0.02]] * B)
    omega, acc = _static_imu_data(B, T, bias=true_bias)

    # Wrong bias
    wrong_bias = torch.zeros(B, 3, requires_grad=True)
    loss_wrong, _ = compute_gravity_alignment_loss(
        wrong_bias, omega, acc, dt=0.005, static_threshold=0.5,
    )

    # Correct bias
    correct_bias = true_bias.clone().requires_grad_(True)
    loss_correct, _ = compute_gravity_alignment_loss(
        correct_bias, omega, acc, dt=0.005, static_threshold=0.5,
    )

    assert loss_correct.item() < loss_wrong.item(), (
        f"Correct bias loss ({loss_correct.item():.6f}) should be less than "
        f"wrong bias loss ({loss_wrong.item():.6f})"
    )


def test_gravity_loss_training_integration(tmp_path):
    """Gravity loss can drive bias prediction toward true bias."""
    torch.manual_seed(42)
    B, T = 8, 60
    true_bias = torch.tensor([[0.05, -0.03, 0.02]] * B)
    omega, acc = _static_imu_data(B, T, bias=true_bias)

    # Learnable bias prediction (start from zero)
    bias_param = torch.nn.Parameter(torch.zeros(B, 3))
    optimizer = torch.optim.Adam([bias_param], lr=0.01)

    initial_loss = None
    for step in range(50):
        loss, _ = compute_gravity_alignment_loss(
            bias_param, omega, acc, dt=0.005,
            static_threshold=0.5, window_len=20,
        )
        if initial_loss is None:
            initial_loss = loss.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    final_loss = loss.item()
    assert final_loss < initial_loss * 0.5, (
        f"Training should reduce loss: {initial_loss:.6f} → {final_loss:.6f}"
    )


def _make_synthetic_ds(n=500, seed=42) -> NpzDataset:
    """Synthetic static IMU dataset with known constant bias."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) * 0.005  # 200 Hz
    bias = np.array([0.01, -0.005, 0.008], dtype=np.float32)
    omega_true = np.zeros((n, 3), dtype=np.float32)
    omega_meas = omega_true + bias + rng.standard_normal((n, 3)).astype(np.float32) * 0.0005
    acc_true = np.zeros((n, 3), dtype=np.float32)
    acc_true[:, 2] = -9.81
    acc_true += rng.standard_normal((n, 3)).astype(np.float32) * 0.01
    return NpzDataset(
        t=t,
        omega_true=omega_true,
        omega_meas=omega_meas,
        acc_true=acc_true,
        temp=np.ones(n, dtype=np.float32) * 25.0,
        quat_true=np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (n, 1)),
        bias_true=np.tile(bias, (n, 1)),
    )


def test_gravity_loss_e2e_training_loop(tmp_path):
    """Gravity loss integrated into train_mlp_bias_predictor via LSTM model."""
    ds = _make_synthetic_ds(n=500)
    cfg = TrainConfig(
        window=5,
        hidden=[32, 32],
        dropout=0.0,
        batch_size=32,
        lr=1e-3,
        epochs=3,
        val_split=0.2,
        device="cpu",
        model_type="lstm",
        seq_len=20,
        lstm_hidden=16,
        lstm_layers=1,
        lstm_use_layer_norm=False,
        lstm_use_residual=False,
        lstm_pooling="last",
        physics_loss="gravity",
        physics_loss_weight=0.1,
        gravity_loss_weight=0.1,
        gravity_static_threshold=0.5,
        gravity_window_len=10,
        temporal_split=True,
        use_scheduler=False,
        early_stopping_patience=0,
    )
    result = train_mlp_bias_predictor(ds, cfg, outdir=tmp_path, seed=42)
    assert "best_val_mse" in result
    assert result["best_val_mse"] < float("inf")
