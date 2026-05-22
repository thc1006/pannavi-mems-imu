"""Tests for label quality ablation."""

from __future__ import annotations

import numpy as np
import pytest

from mems_ai_calibration.cross_validation import leave_one_room_out
from mems_ai_calibration.dataset import NpzDataset
from mems_ai_calibration.training import TrainConfig


def _make_synthetic_room(n=300, seed=42) -> NpzDataset:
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


def test_label_ablation_all_conditions(tmp_path):
    """All label_denoise options ('none', 'ema', 'savgol') work with LOSO CV."""
    rooms = {f"room{i}": _make_synthetic_room(n=300, seed=i) for i in range(3)}

    for denoise in ("none", "ema", "savgol"):
        cfg = TrainConfig(
            window=10,
            hidden=[32, 32],
            dropout=0.0,
            batch_size=64,
            lr=1e-3,
            epochs=2,
            val_split=0.2,
            device="cpu",
            model_type="mlp",
            smooth=0.1,
            label_denoise=denoise,
            use_scheduler=False,
            early_stopping_patience=0,
        )
        result = leave_one_room_out(
            rooms, cfg, outdir=tmp_path / denoise, seed=42,
        )
        assert len(result.folds) == 3, f"Failed for label_denoise={denoise}"
        assert result.global_improvement_pct is not None
