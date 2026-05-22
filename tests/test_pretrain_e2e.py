"""End-to-end tests for foundation model pretraining."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from mems_ai_calibration.models.foundation import FoundationConfig, build_foundation
from mems_ai_calibration.pretrain import masked_imu_pretrain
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


def test_pretrain_e2e_tiny(tmp_path):
    """Pretrain on 2 tiny NPZ files, verify loss decreases."""
    p1 = _make_tiny_npz(tmp_path / "a.npz", n=400, seed=1)
    p2 = _make_tiny_npz(tmp_path / "b.npz", n=400, seed=2)

    ds = IMUSequenceDataset([p1, p2], seq_len=50, stride=25, normalize=True)
    loader = DataLoader(ds, batch_size=16, shuffle=True)

    cfg = FoundationConfig(input_dim=6, d_model=32, n_heads=2, n_layers=2)
    model = build_foundation(cfg)

    outdir = tmp_path / "pretrain"
    result = masked_imu_pretrain(
        model, loader, epochs=5, lr=1e-3, mask_ratio=0.15,
        warmup_epochs=1, device="cpu", outdir=str(outdir), seed=42,
    )

    assert result["epochs_trained"] == 5
    assert result["final_loss"] < result["history"][0]["loss"], "Loss should decrease"
    assert (outdir / "pretrained.pt").exists()


def test_pretrained_checkpoint_loadable(tmp_path):
    """pretrained.pt can load into a fresh IMUTransformerEncoder."""
    p = _make_tiny_npz(tmp_path / "a.npz", n=300, seed=1)
    ds = IMUSequenceDataset([p], seq_len=50, stride=25, normalize=True)
    loader = DataLoader(ds, batch_size=16, shuffle=True)

    cfg = FoundationConfig(input_dim=6, d_model=32, n_heads=2, n_layers=2)
    model = build_foundation(cfg)

    outdir = tmp_path / "pretrain"
    masked_imu_pretrain(
        model, loader, epochs=3, lr=1e-3, device="cpu",
        outdir=str(outdir), seed=42,
    )

    # Load into fresh model
    fresh = build_foundation(cfg)
    state = torch.load(outdir / "pretrained.pt", map_location="cpu", weights_only=True)
    fresh.load_state_dict(state)

    # Verify it runs
    x = torch.randn(2, 50, 6)
    out = fresh(x)
    assert out.shape == (2, 3)


def test_pretrained_features_differ_from_random(tmp_path):
    """Pretrained model encode() output differs from random init."""
    p = _make_tiny_npz(tmp_path / "a.npz", n=400, seed=1)
    ds = IMUSequenceDataset([p], seq_len=50, stride=25, normalize=True)
    loader = DataLoader(ds, batch_size=16, shuffle=True)

    cfg = FoundationConfig(input_dim=6, d_model=32, n_heads=2, n_layers=2)

    # Random model
    torch.manual_seed(0)
    random_model = build_foundation(cfg)
    random_model.eval()

    # Pretrained model
    torch.manual_seed(0)
    pretrained_model = build_foundation(cfg)
    masked_imu_pretrain(
        pretrained_model, loader, epochs=5, lr=1e-3, device="cpu",
        outdir=str(tmp_path / "pt"), seed=42,
    )
    # Reload the best checkpoint
    state = torch.load(tmp_path / "pt" / "pretrained.pt", map_location="cpu", weights_only=True)
    pretrained_model.load_state_dict(state)
    pretrained_model.eval()

    x = torch.randn(4, 50, 6)
    with torch.no_grad():
        feat_random = random_model.encode(x)
        feat_pretrained = pretrained_model.encode(x)

    diff = (feat_random - feat_pretrained).abs().max().item()
    assert diff > 0.01, f"Features should differ after pretraining, max_diff={diff}"
