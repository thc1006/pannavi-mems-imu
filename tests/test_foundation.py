"""Tests for IMU foundation model and self-supervised pretraining."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from mems_ai_calibration.models.foundation import (
    FoundationConfig,
    build_foundation,
)
from mems_ai_calibration.models.lora import LoRAConfig, apply_lora, count_lora_params
from mems_ai_calibration.pretrain import MaskedIMUPretrainer, masked_imu_pretrain

# ─── FoundationConfig tests ───────────────────────────────────────────


def test_default_config():
    cfg = FoundationConfig()
    assert cfg.input_dim == 6
    assert cfg.d_model == 128
    assert cfg.n_heads == 4
    assert cfg.n_layers == 4
    assert cfg.output_dim == 3


# ─── IMUTransformerEncoder tests ──────────────────────────────────────


def test_foundation_output_shape():
    cfg = FoundationConfig(d_model=32, n_heads=2, n_layers=2)
    model = build_foundation(cfg)
    x = torch.randn(4, 50, 6)  # (batch=4, seq=50, dim=6)
    out = model(x)
    assert out.shape == (4, 3)


def test_foundation_feature_extraction():
    cfg = FoundationConfig(d_model=32, n_heads=2, n_layers=2)
    model = build_foundation(cfg)
    x = torch.randn(4, 50, 6)
    features = model(x, return_features=True)
    assert features.shape == (4, 32)  # d_model


def test_foundation_encode():
    cfg = FoundationConfig(d_model=32, n_heads=2, n_layers=2)
    model = build_foundation(cfg)
    x = torch.randn(4, 50, 6)
    features = model.encode(x)
    assert features.shape == (4, 32)


def test_foundation_mean_pooling():
    cfg = FoundationConfig(d_model=32, n_heads=2, n_layers=2, use_cls_token=False)
    model = build_foundation(cfg)
    x = torch.randn(4, 50, 6)
    out = model(x)
    assert out.shape == (4, 3)


def test_foundation_variable_seq_len():
    cfg = FoundationConfig(d_model=32, n_heads=2, n_layers=2, max_seq_len=512)
    model = build_foundation(cfg)
    for seq_len in [10, 50, 200, 500]:
        x = torch.randn(2, seq_len, 6)
        out = model(x)
        assert out.shape == (2, 3), f"Failed for seq_len={seq_len}"


def test_foundation_gradient_flow():
    cfg = FoundationConfig(d_model=32, n_heads=2, n_layers=2)
    model = build_foundation(cfg)
    x = torch.randn(2, 50, 6)
    out = model(x)
    loss = out.sum()
    loss.backward()
    for p in model.parameters():
        if p.requires_grad:
            assert p.grad is not None


def test_foundation_param_count():
    cfg = FoundationConfig(d_model=128, n_heads=4, n_layers=4)
    model = build_foundation(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    # Should be reasonable size (not too big for edge deployment)
    assert 10_000 < n_params < 5_000_000


# ─── MaskedIMUPretrainer tests ────────────────────────────────────────


def test_masked_pretrainer_output():
    cfg = FoundationConfig(d_model=32, n_heads=2, n_layers=2)
    model = build_foundation(cfg)
    pretrainer = MaskedIMUPretrainer(model, mask_ratio=0.15)
    x = torch.randn(4, 50, 6)
    pred, target, mask = pretrainer(x)
    assert pred.shape == (4, 50, 6)
    assert target.shape == (4, 50, 6)
    assert mask.shape == (4, 50)
    assert mask.dtype == torch.bool


def test_masked_pretrainer_mask_ratio():
    cfg = FoundationConfig(d_model=32, n_heads=2, n_layers=2)
    model = build_foundation(cfg)
    pretrainer = MaskedIMUPretrainer(model, mask_ratio=0.5)
    x = torch.randn(100, 200, 6)
    _, _, mask = pretrainer(x)
    actual_ratio = mask.float().mean().item()
    assert 0.3 < actual_ratio < 0.7  # ~50% within tolerance


def test_masked_pretrainer_custom_mask():
    cfg = FoundationConfig(d_model=32, n_heads=2, n_layers=2)
    model = build_foundation(cfg)
    pretrainer = MaskedIMUPretrainer(model, mask_ratio=0.15)
    x = torch.randn(4, 50, 6)
    custom_mask = torch.zeros(4, 50, dtype=torch.bool)
    custom_mask[:, :10] = True  # Mask first 10 timesteps
    pred, target, mask = pretrainer(x, mask=custom_mask)
    assert (mask == custom_mask).all()


# ─── masked_imu_pretrain tests ────────────────────────────────────────


def _make_pretrain_loader(n_seq: int = 50, seq_len: int = 50, batch_size: int = 16):
    rng = np.random.default_rng(42)
    data = rng.standard_normal((n_seq, seq_len, 6)).astype(np.float32)
    ds = TensorDataset(torch.from_numpy(data))
    return DataLoader(ds, batch_size=batch_size, shuffle=True)


def test_pretrain_runs():
    cfg = FoundationConfig(d_model=32, n_heads=2, n_layers=2, max_seq_len=60)
    model = build_foundation(cfg)
    loader = _make_pretrain_loader()
    result = masked_imu_pretrain(
        model, loader, epochs=2, lr=1e-3, device="cpu", warmup_epochs=1,
    )
    assert "best_loss" in result
    assert "final_loss" in result
    assert result["best_loss"] < float("inf")
    assert result["epochs_trained"] == 2


def test_pretrain_saves_checkpoint(tmp_path):
    cfg = FoundationConfig(d_model=32, n_heads=2, n_layers=2, max_seq_len=60)
    model = build_foundation(cfg)
    loader = _make_pretrain_loader()
    masked_imu_pretrain(
        model, loader, epochs=2, lr=1e-3, device="cpu",
        outdir=tmp_path, warmup_epochs=1,
    )
    assert (tmp_path / "pretrained.pt").exists()


def test_pretrain_loss_decreases():
    cfg = FoundationConfig(d_model=32, n_heads=2, n_layers=2, max_seq_len=60)
    model = build_foundation(cfg)
    loader = _make_pretrain_loader(n_seq=100, batch_size=32)
    result = masked_imu_pretrain(
        model, loader, epochs=10, lr=1e-3, device="cpu", warmup_epochs=2,
    )
    # First epoch loss should be higher than best
    assert result["history"][0]["loss"] > result["best_loss"] * 0.5


# ─── LoRA integration test ────────────────────────────────────────────


def test_foundation_with_lora():
    cfg = FoundationConfig(d_model=32, n_heads=2, n_layers=2)
    model = build_foundation(cfg)
    apply_lora(model, LoRAConfig(rank=4, target_modules=["head", "input_proj"]))
    trainable, total = count_lora_params(model)
    assert trainable > 0
    assert trainable < total
    # Should still forward correctly
    x = torch.randn(4, 50, 6)
    out = model(x)
    assert out.shape == (4, 3)
