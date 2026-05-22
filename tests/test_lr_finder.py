"""Tests for LR Range Test (Leslie Smith) module."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from mems_ai_calibration.lr_finder import (
    _find_steepest_descent,
    lr_range_test,
    plot_lr_range_test,
)
from mems_ai_calibration.models.mlp import MLPConfig, build_mlp


def _make_loader(n: int = 200, dim: int = 18, batch_size: int = 32) -> DataLoader:
    """Create a simple train loader for testing."""
    rng = np.random.default_rng(42)
    X = rng.standard_normal((n, dim)).astype(np.float32)
    Y = rng.standard_normal((n, 3)).astype(np.float32) * 0.01
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(Y))
    return DataLoader(ds, batch_size=batch_size, shuffle=True)


# ─── lr_range_test tests ──────────────────────────────────────────────


def test_lr_range_test_returns_expected_keys():
    model = build_mlp(MLPConfig(input_dim=18, hidden=[16], output_dim=3))
    loader = _make_loader()
    result = lr_range_test(model, loader, num_iter=20, device="cpu")
    assert "lrs" in result
    assert "losses" in result
    assert "raw_losses" in result
    assert "suggested_lr" in result
    assert "best_loss" in result


def test_lr_range_test_lrs_increasing():
    model = build_mlp(MLPConfig(input_dim=18, hidden=[16], output_dim=3))
    loader = _make_loader()
    result = lr_range_test(model, loader, num_iter=20, device="cpu")
    lrs = result["lrs"]
    assert len(lrs) > 5
    # LRs should be monotonically increasing
    for i in range(1, len(lrs)):
        assert lrs[i] > lrs[i - 1]


def test_lr_range_test_suggested_lr_positive():
    model = build_mlp(MLPConfig(input_dim=18, hidden=[16], output_dim=3))
    loader = _make_loader()
    result = lr_range_test(model, loader, num_iter=20, device="cpu")
    assert result["suggested_lr"] > 0


def test_lr_range_test_losses_finite():
    model = build_mlp(MLPConfig(input_dim=18, hidden=[16], output_dim=3))
    loader = _make_loader()
    result = lr_range_test(model, loader, num_iter=20, device="cpu")
    assert all(np.isfinite(v) for v in result["losses"])


def test_lr_range_test_does_not_modify_original():
    model = build_mlp(MLPConfig(input_dim=18, hidden=[16], output_dim=3))
    original_state = {k: v.clone() for k, v in model.state_dict().items()}
    loader = _make_loader()
    lr_range_test(model, loader, num_iter=20, device="cpu")
    # Model weights should be unchanged
    for k, v in model.state_dict().items():
        torch.testing.assert_close(v, original_state[k])


def test_lr_range_test_early_stop_on_diverge():
    model = build_mlp(MLPConfig(input_dim=18, hidden=[16], output_dim=3))
    loader = _make_loader()
    result = lr_range_test(
        model, loader, num_iter=200,
        lr_min=1e-7, lr_max=100.0,
        diverge_threshold=2.0, device="cpu",
    )
    # Should stop early due to divergence
    assert len(result["lrs"]) < 200


def test_lr_range_test_with_huber_loss():
    model = build_mlp(MLPConfig(input_dim=18, hidden=[16], output_dim=3))
    loader = _make_loader()
    result = lr_range_test(
        model, loader, loss_fn=nn.HuberLoss(delta=0.01),
        num_iter=20, device="cpu",
    )
    assert result["suggested_lr"] > 0


def test_lr_range_test_with_small_loader():
    """Should cycle through data if loader is smaller than num_iter."""
    model = build_mlp(MLPConfig(input_dim=18, hidden=[16], output_dim=3))
    loader = _make_loader(n=10, batch_size=5)  # Only 2 batches
    result = lr_range_test(model, loader, num_iter=20, device="cpu")
    assert len(result["lrs"]) >= 10  # Should still run multiple iterations


# ─── _find_steepest_descent tests ─────────────────────────────────────


def test_find_steepest_descent_basic():
    lrs = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
    losses = [1.0, 0.8, 0.3, 0.5, 2.0]  # Steepest descent at idx 2
    lr = _find_steepest_descent(lrs, losses)
    assert lr > 0
    assert lr <= 1e-2


def test_find_steepest_descent_short():
    lrs = [1e-3]
    losses = [0.5]
    lr = _find_steepest_descent(lrs, losses)
    assert lr == 1e-3


# ─── plot test ─────────────────────────────────────────────────────────


def test_plot_lr_range_test(tmp_path):
    model = build_mlp(MLPConfig(input_dim=18, hidden=[16], output_dim=3))
    loader = _make_loader()
    result = lr_range_test(model, loader, num_iter=30, device="cpu")
    plot_path = tmp_path / "lr_test.png"
    plot_lr_range_test(result, plot_path, skip_start=2, skip_end=2)
    assert plot_path.exists()


# ─── TensorRT export tests ────────────────────────────────────────────


def test_tensorrt_not_available():
    """export_to_tensorrt should raise if torch_tensorrt not installed."""
    from mems_ai_calibration.export import TENSORRT_AVAILABLE, export_to_tensorrt

    model = build_mlp(MLPConfig(input_dim=18, hidden=[16], output_dim=3))
    if not TENSORRT_AVAILABLE:
        with pytest.raises(RuntimeError, match="torch-tensorrt"):
            export_to_tensorrt(model, (18,), "/tmp/test.ts")
