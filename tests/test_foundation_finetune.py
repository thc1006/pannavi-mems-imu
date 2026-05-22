"""Tests for foundation model fine-tuning paths (raw 6-dim, LoRA, pretrained)."""

from __future__ import annotations

import numpy as np
import torch
import pytest
from torch.utils.data import DataLoader

from mems_ai_calibration.cross_validation import leave_one_room_out
from mems_ai_calibration.dataset import NpzDataset, build_raw_features_and_labels, build_sequences
from mems_ai_calibration.models.foundation import FoundationConfig, build_foundation
from mems_ai_calibration.models.lora import LoRAConfig, apply_lora
from mems_ai_calibration.pretrain import masked_imu_pretrain
from mems_ai_calibration.pretrain_data import IMUSequenceDataset
from mems_ai_calibration.training import TrainConfig, train_mlp_bias_predictor


def _make_synthetic_room(n=400, seed=42) -> NpzDataset:
    """Create a small synthetic NpzDataset."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) * 0.005
    bias = np.outer(np.ones(n), rng.standard_normal(3) * 0.01).astype(np.float32)
    omega_true = np.zeros((n, 3), dtype=np.float32)
    omega_meas = omega_true + bias + rng.standard_normal((n, 3)).astype(np.float32) * 0.001
    return NpzDataset(
        t=t,
        omega_true=omega_true,
        omega_meas=omega_meas,
        acc_true=rng.standard_normal((n, 3)).astype(np.float32) + np.array([0, 0, -9.81]),
        temp=np.ones(n, dtype=np.float32) * 25.0,
        quat_true=np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (n, 1)),
        bias_true=bias,
    )


def test_raw_6dim_feature_path():
    """use_raw_features=True + include_temp=False → 6-dim input."""
    ds = _make_synthetic_room(n=300)
    X, Y = build_raw_features_and_labels(ds, smooth=0.1, include_temp=False)
    assert X.shape == (300, 6)
    assert Y.shape == (300, 3)

    # Build sequences for transformer
    Xs, Ys = build_sequences(X, Y, seq_len=50)
    assert Xs.shape[1] == 50
    assert Xs.shape[2] == 6


def test_pretrained_lora_training(tmp_path):
    """pretrained_ckpt + use_lora=True trains successfully."""
    # 1. Create pretrained checkpoint
    ds = _make_synthetic_room(n=400, seed=1)
    ds.save(tmp_path / "room.npz")

    imu_ds = IMUSequenceDataset([tmp_path / "room.npz"], seq_len=50, stride=25, normalize=True)
    loader = DataLoader(imu_ds, batch_size=16, shuffle=True)

    cfg = FoundationConfig(input_dim=6, d_model=32, n_heads=2, n_layers=2)
    model = build_foundation(cfg)
    masked_imu_pretrain(
        model, loader, epochs=3, lr=1e-3, device="cpu",
        outdir=str(tmp_path / "pt"), seed=42,
    )
    ckpt_path = str(tmp_path / "pt" / "pretrained.pt")

    # 2. Fine-tune with LoRA using raw 6-dim features
    train_cfg = TrainConfig(
        window=1,  # unused for raw features
        hidden=[64, 64],  # unused for transformer
        dropout=0.1,
        batch_size=32,
        lr=1e-3,
        epochs=3,
        val_split=0.2,
        device="cpu",
        model_type="transformer",
        seq_len=50,
        use_raw_features=True,
        include_temp=False,
        pretrained_ckpt=ckpt_path,
        use_lora=True,
        lora_rank=4,
        lora_alpha=8.0,
        lora_target_modules=["head", "input_proj"],
        transformer_d_model=32,
        transformer_n_heads=2,
        transformer_n_layers=2,
        use_scheduler=False,
        early_stopping_patience=0,
    )

    outdir = tmp_path / "finetune"
    result = train_mlp_bias_predictor(ds, train_cfg, outdir, seed=42)
    assert "best_val_mse" in result
    assert (outdir / "model.pt").exists()


def test_lora_cv_tiny(tmp_path):
    """LOSO CV with LoRA on tiny data completes."""
    rooms = {
        f"room{i}": _make_synthetic_room(n=300, seed=i)
        for i in range(3)
    }

    # Create pretrained checkpoint
    npz_paths = []
    for name, ds in rooms.items():
        p = tmp_path / f"{name}.npz"
        ds.save(p)
        npz_paths.append(p)

    imu_ds = IMUSequenceDataset(npz_paths, seq_len=50, stride=25, normalize=True)
    loader = DataLoader(imu_ds, batch_size=16, shuffle=True)

    cfg = FoundationConfig(input_dim=6, d_model=32, n_heads=2, n_layers=2)
    model = build_foundation(cfg)
    masked_imu_pretrain(
        model, loader, epochs=2, lr=1e-3, device="cpu",
        outdir=str(tmp_path / "pt"), seed=42,
    )

    train_cfg = TrainConfig(
        window=1,
        hidden=[64, 64],
        dropout=0.1,
        batch_size=32,
        lr=1e-3,
        epochs=2,
        val_split=0.2,
        device="cpu",
        model_type="transformer",
        seq_len=50,
        use_raw_features=True,
        include_temp=False,
        pretrained_ckpt=str(tmp_path / "pt" / "pretrained.pt"),
        use_lora=True,
        lora_rank=4,
        lora_alpha=8.0,
        lora_target_modules=["head", "input_proj"],
        transformer_d_model=32,
        transformer_n_heads=2,
        transformer_n_layers=2,
        use_scheduler=False,
        early_stopping_patience=0,
    )

    result = leave_one_room_out(rooms, train_cfg, outdir=tmp_path / "cv", seed=42)
    assert len(result.folds) == 3
    assert result.global_improvement_pct is not None


def test_three_way_comparison(tmp_path):
    """scratch vs pretrained+LoRA vs pretrained+full all complete."""
    ds = _make_synthetic_room(n=400, seed=1)
    ds.save(tmp_path / "data.npz")

    # Pretrain
    imu_ds = IMUSequenceDataset([tmp_path / "data.npz"], seq_len=50, stride=25, normalize=True)
    loader = DataLoader(imu_ds, batch_size=16, shuffle=True)
    cfg = FoundationConfig(input_dim=6, d_model=32, n_heads=2, n_layers=2)
    model = build_foundation(cfg)
    masked_imu_pretrain(
        model, loader, epochs=2, lr=1e-3, device="cpu",
        outdir=str(tmp_path / "pt"), seed=42,
    )
    ckpt = str(tmp_path / "pt" / "pretrained.pt")

    base_cfg = dict(
        window=1, hidden=[64, 64], dropout=0.1, batch_size=32, lr=1e-3,
        epochs=2, val_split=0.2, device="cpu", model_type="transformer",
        seq_len=50, use_raw_features=True, include_temp=False,
        transformer_d_model=32, transformer_n_heads=2, transformer_n_layers=2,
        use_scheduler=False, early_stopping_patience=0,
    )

    results = {}

    # (a) From scratch
    cfg_scratch = TrainConfig(**base_cfg)
    r = train_mlp_bias_predictor(ds, cfg_scratch, tmp_path / "scratch", seed=42)
    results["scratch"] = r["best_val_mse"]

    # (b) Pretrained + LoRA
    cfg_lora = TrainConfig(
        **base_cfg,
        pretrained_ckpt=ckpt, use_lora=True, lora_rank=4, lora_alpha=8.0,
        lora_target_modules=["head", "input_proj"],
    )
    r = train_mlp_bias_predictor(ds, cfg_lora, tmp_path / "lora", seed=42)
    results["lora"] = r["best_val_mse"]

    # (c) Pretrained + full finetune
    cfg_full = TrainConfig(**base_cfg, pretrained_ckpt=ckpt)
    r = train_mlp_bias_predictor(ds, cfg_full, tmp_path / "full", seed=42)
    results["full"] = r["best_val_mse"]

    # All should produce valid results
    for name, val in results.items():
        assert val < float("inf"), f"{name} did not converge"
        assert val > 0, f"{name} has zero loss (suspicious)"
