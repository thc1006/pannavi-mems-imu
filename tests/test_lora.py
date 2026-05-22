"""Tests for LoRA (Low-Rank Adaptation) module."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from mems_ai_calibration.dataset import NpzDataset
from mems_ai_calibration.models.lora import (
    LoRAConfig,
    LoRALinear,
    apply_lora,
    count_lora_params,
    merge_lora,
    unmerge_lora,
)
from mems_ai_calibration.models.lstm import LSTMConfig, build_lstm
from mems_ai_calibration.models.mlp import MLPConfig, build_mlp
from mems_ai_calibration.training import TrainConfig, train_mlp_bias_predictor

# ─── LoRALinear tests ──────────────────────────────────────────────────


def test_lora_linear_output_shape():
    base = nn.Linear(18, 3)
    lora = LoRALinear(base, rank=4, alpha=8.0)
    x = torch.randn(4, 18)
    out = lora(x)
    assert out.shape == (4, 3)


def test_lora_linear_starts_as_identity():
    """LoRA should start as identity (B is zero-init)."""
    base = nn.Linear(18, 3)
    x = torch.randn(4, 18)
    with torch.no_grad():
        base_out = base(x)

    lora = LoRALinear(base, rank=4, alpha=8.0)
    with torch.no_grad():
        lora_out = lora(x)

    # B is zero → LoRA contribution is zero → output = base output
    torch.testing.assert_close(lora_out, base_out)


def test_lora_linear_trainable_params():
    base = nn.Linear(18, 3)
    lora = LoRALinear(base, rank=4)
    # A: 4 × 18 = 72, B: 3 × 4 = 12
    assert lora.trainable_params == 72 + 12


def test_lora_linear_base_frozen():
    base = nn.Linear(18, 3)
    lora = LoRALinear(base, rank=4)
    assert not lora.weight.requires_grad
    assert lora.bias is not None and not lora.bias.requires_grad
    assert lora.lora_A.requires_grad
    assert lora.lora_B.requires_grad


def test_lora_linear_merge():
    base = nn.Linear(18, 3)
    lora = LoRALinear(base, rank=4, alpha=8.0)
    # Set non-zero B to make merge visible
    with torch.no_grad():
        lora.lora_B.fill_(0.1)

    x = torch.randn(4, 18)
    with torch.no_grad():
        pre_merge = lora(x).clone()

    lora.merge()
    with torch.no_grad():
        post_merge = lora(x)

    torch.testing.assert_close(pre_merge, post_merge, atol=1e-5, rtol=1e-5)


def test_lora_linear_unmerge():
    base = nn.Linear(18, 3)
    lora = LoRALinear(base, rank=4, alpha=8.0)
    with torch.no_grad():
        lora.lora_B.fill_(0.1)

    x = torch.randn(4, 18)
    with torch.no_grad():
        original = lora(x).clone()

    lora.merge()
    lora.unmerge()
    with torch.no_grad():
        after_unmerge = lora(x)

    torch.testing.assert_close(original, after_unmerge, atol=1e-5, rtol=1e-5)


def test_lora_linear_no_bias():
    base = nn.Linear(18, 3, bias=False)
    lora = LoRALinear(base, rank=4)
    assert lora.bias is None
    x = torch.randn(4, 18)
    out = lora(x)
    assert out.shape == (4, 3)


# ─── apply_lora tests ─────────────────────────────────────────────────


def test_apply_lora_to_mlp():
    model = build_mlp(MLPConfig(input_dim=18, hidden=[32, 32], output_dim=3))
    config = LoRAConfig(rank=4, target_modules=["2", "5"])  # Linear layers at index 2, 5
    apply_lora(model, config)
    # All base params frozen, only LoRA trainable
    trainable, total = count_lora_params(model)
    assert trainable > 0
    assert trainable < total


def test_apply_lora_freezes_all_base():
    model = build_mlp(MLPConfig(input_dim=18, hidden=[32], output_dim=3))
    apply_lora(model, LoRAConfig(rank=4, target_modules=["2"]))
    for name, param in model.named_parameters():
        if "lora" in name:
            assert param.requires_grad, f"{name} should be trainable"
        else:
            assert not param.requires_grad, f"{name} should be frozen"


def test_apply_lora_to_lstm():
    model = build_lstm(LSTMConfig(input_dim=18, hidden_size=32, output_dim=3))
    apply_lora(model, LoRAConfig(rank=4, target_modules=["fc"]))
    trainable, total = count_lora_params(model)
    # Only fc layer's LoRA params should be trainable
    assert trainable > 0
    assert trainable < total


def test_apply_lora_warning_no_match():
    model = build_mlp(MLPConfig(input_dim=18, hidden=[32], output_dim=3))
    with pytest.warns(UserWarning, match="No Linear layers matched"):
        apply_lora(model, LoRAConfig(target_modules=["nonexistent"]))


# ─── merge_lora / count tests ─────────────────────────────────────────


def test_merge_lora_model():
    model = build_mlp(MLPConfig(input_dim=18, hidden=[32], output_dim=3))
    apply_lora(model, LoRAConfig(rank=4, target_modules=["2"]))

    x = torch.randn(4, 18)
    with torch.no_grad():
        pre = model(x).clone()

    merge_lora(model)
    with torch.no_grad():
        post = model(x)

    torch.testing.assert_close(pre, post, atol=1e-5, rtol=1e-5)


def test_unmerge_lora_model():
    model = build_mlp(MLPConfig(input_dim=18, hidden=[32], output_dim=3))
    apply_lora(model, LoRAConfig(rank=4, target_modules=["2"]))

    x = torch.randn(4, 18)
    with torch.no_grad():
        original = model(x).clone()

    merge_lora(model)
    unmerge_lora(model)
    with torch.no_grad():
        restored = model(x)

    torch.testing.assert_close(original, restored, atol=1e-5, rtol=1e-5)


def test_count_lora_params():
    model = build_mlp(MLPConfig(input_dim=18, hidden=[32], output_dim=3))
    original_total = sum(p.numel() for p in model.parameters())
    apply_lora(model, LoRAConfig(rank=4, target_modules=["2"]))  # output Linear
    trainable, total = count_lora_params(model)
    assert trainable > 0
    # Total should include both base + LoRA params
    assert total > original_total


# ─── Training integration test ────────────────────────────────────────


def test_lora_training_integration(tmp_path):
    """Train with LoRA using pretrained checkpoint."""
    n = 200
    rng = np.random.default_rng(42)
    t = np.linspace(0, 2.0, n)
    omega = rng.standard_normal((n, 3)) * 0.1
    bias = np.tile([0.01, -0.01, 0.005], (n, 1))
    ds = NpzDataset(
        t=t, omega_true=omega, omega_meas=omega + bias,
        acc_true=np.tile([0, 0, 9.81], (n, 1)),
        temp=np.full(n, 25.0),
        quat_true=np.tile([1, 0, 0, 0], (n, 1)),
        bias_true=bias,
    )

    # Phase 1: Train base model
    base_cfg = TrainConfig(
        window=5, hidden=[16, 16], dropout=0.0, batch_size=32, lr=0.01,
        epochs=3, val_split=0.2, device="cpu",
        optimizer_type="adam", use_scheduler=False, early_stopping_patience=0,
    )
    base_dir = tmp_path / "base"
    train_mlp_bias_predictor(ds, base_cfg, outdir=base_dir, seed=42)

    # Phase 2: Fine-tune with LoRA
    lora_cfg = TrainConfig(
        window=5, hidden=[16, 16], dropout=0.0, batch_size=32, lr=0.001,
        epochs=3, val_split=0.2, device="cpu",
        optimizer_type="adam", use_scheduler=False, early_stopping_patience=0,
        use_lora=True, lora_rank=4, lora_alpha=8.0,
        lora_target_modules=["4"],  # output Linear layer index in Sequential
        pretrained_ckpt=str(base_dir / "model.pt"),
    )
    lora_dir = tmp_path / "lora"
    result = train_mlp_bias_predictor(ds, lora_cfg, outdir=lora_dir, seed=42)
    assert result["best_val_mse"] < float("inf")
    assert (lora_dir / "model.pt").exists()
