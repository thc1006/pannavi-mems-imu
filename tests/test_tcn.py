"""TDD tests for models/tcn.py — TCN construction, forward pass, and pipeline integration."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from mems_ai_calibration.dataset import NpzDataset
from mems_ai_calibration.evaluation import EvalConfig, evaluate_drift
from mems_ai_calibration.models.tcn import (
    BiasTCN,
    SpatialDropout1d,
    TCNConfig,
    TemporalBlock,
    build_tcn,
)
from mems_ai_calibration.training import TrainConfig, train_mlp_bias_predictor

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class TestBuildTcnShape:
    def test_output_shape_default(self):
        """TCN with (batch=8, seq_len=50, input_dim=18) -> (8, 3)"""
        model = build_tcn(TCNConfig()).to(DEVICE)
        x = torch.randn(8, 50, 18, device=DEVICE)
        y = model(x)
        assert y.shape == (8, 3)

    def test_output_shape_single_sample(self):
        """TCN with (1, 20, 18) -> (1, 3)"""
        model = build_tcn(TCNConfig()).to(DEVICE)
        x = torch.randn(1, 20, 18, device=DEVICE)
        y = model(x)
        assert y.shape == (1, 3)

    def test_output_shape_custom_channels(self):
        """TCN with custom channel widths"""
        cfg = TCNConfig(
            input_dim=18,
            num_channels=[16, 32, 32],
            kernel_size=3,
            output_dim=3,
        )
        model = build_tcn(cfg).to(DEVICE)
        x = torch.randn(4, 30, 18, device=DEVICE)
        y = model(x)
        assert y.shape == (4, 3)

    def test_output_shape_long_sequence(self):
        """TCN handles sequences longer than receptive field"""
        model = build_tcn(TCNConfig()).to(DEVICE)
        x = torch.randn(2, 200, 18, device=DEVICE)
        y = model(x)
        assert y.shape == (2, 3)


class TestTcnGpuForwardPass:
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_gpu_forward_pass(self):
        """Forward pass on CUDA produces finite outputs"""
        model = build_tcn(TCNConfig()).to("cuda")
        x = torch.randn(16, 50, 18, device="cuda")
        y = model(x)
        assert y.device.type == "cuda"
        assert y.shape == (16, 3)
        assert torch.isfinite(y).all()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_gpu_gradient_flow(self):
        """Backward pass produces gradients"""
        model = build_tcn(TCNConfig()).to("cuda")
        x = torch.randn(8, 50, 18, device="cuda", requires_grad=True)
        y = model(x)
        loss = y.sum()
        loss.backward()
        assert x.grad is not None
        assert x.grad.shape == (8, 50, 18)


class TestReceptiveField:
    def test_default_receptive_field(self):
        """Default config: 5 blocks, k=3 -> RF=125"""
        rf = BiasTCN.receptive_field(num_levels=5, kernel_size=3)
        assert rf == 125

    def test_light_receptive_field(self):
        """4 blocks, k=3 -> RF=61"""
        rf = BiasTCN.receptive_field(num_levels=4, kernel_size=3)
        assert rf == 61

    def test_deep_receptive_field(self):
        """6 blocks, k=3 -> RF=253"""
        rf = BiasTCN.receptive_field(num_levels=6, kernel_size=3)
        assert rf == 253

    def test_larger_kernel(self):
        """5 blocks, k=5 -> RF=249"""
        rf = BiasTCN.receptive_field(num_levels=5, kernel_size=5)
        assert rf == 249


class TestPoolingModes:
    @pytest.mark.parametrize("pooling", ["last", "attention", "mean"])
    def test_pooling_modes(self, pooling):
        cfg = TCNConfig(pooling=pooling)
        model = build_tcn(cfg).to(DEVICE)
        x = torch.randn(4, 30, 18, device=DEVICE)
        y = model(x)
        assert y.shape == (4, 3)
        assert torch.isfinite(y).all()

    def test_attention_weights_sum_one(self):
        """Attention pooling softmax weights sum to 1."""
        cfg = TCNConfig(pooling="attention", attention_dim=32)
        model = build_tcn(cfg).to(DEVICE)
        model.eval()
        x = torch.randn(4, 30, 18, device=DEVICE)
        with torch.no_grad():
            _ = model(x)
        weights = model.pool._last_weights  # (batch, seq_len, 1)
        sums = weights.sum(dim=1)  # (batch, 1)
        assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)


class TestCausalVsNonCausal:
    def test_causal_output_shape(self):
        """Causal TCN produces same shape as non-causal."""
        cfg = TCNConfig(causal=True)
        model = build_tcn(cfg).to(DEVICE)
        x = torch.randn(4, 50, 18, device=DEVICE)
        y = model(x)
        assert y.shape == (4, 3)

    def test_causal_preserves_seq_len(self):
        """Causal convolutions preserve sequence length (no length change)."""
        cfg = TCNConfig(causal=True, num_channels=[16, 32])
        model = build_tcn(cfg).to(DEVICE)
        x = torch.randn(2, 40, 18, device=DEVICE)
        # Check intermediate: network output should have same seq_len
        h = x.transpose(1, 2)  # (batch, input_dim, seq_len)
        h = model.network(h)
        assert h.shape[2] == 40  # seq_len preserved


class TestSpatialDropout:
    def test_dropout_in_train_mode(self):
        """SpatialDropout1d zeros entire channels in train mode."""
        drop = SpatialDropout1d(p=0.5)
        drop.train()
        torch.manual_seed(42)
        x = torch.ones(4, 32, 100)
        y = drop(x)
        # Some channels should be all-zero, others scaled
        channel_sums = y.abs().sum(dim=2)  # (4, 32)
        assert (channel_sums == 0).any(), "No channels were dropped"

    def test_no_dropout_in_eval_mode(self):
        """SpatialDropout1d is identity in eval mode."""
        drop = SpatialDropout1d(p=0.5)
        drop.eval()
        x = torch.ones(4, 32, 100)
        y = drop(x)
        assert torch.equal(x, y)


class TestTemporalBlock:
    def test_same_channels_output_shape(self):
        """Block with same in/out channels preserves shape."""
        block = TemporalBlock(32, 32, kernel_size=3, dilation=1, dropout=0.0, causal=False)
        x = torch.randn(2, 32, 50)
        y = block(x)
        assert y.shape == (2, 32, 50)

    def test_different_channels_output_shape(self):
        """Block with different in/out channels uses 1x1 projection."""
        block = TemporalBlock(18, 64, kernel_size=3, dilation=1, dropout=0.0, causal=False)
        x = torch.randn(2, 18, 50)
        y = block(x)
        assert y.shape == (2, 64, 50)
        assert block.downsample is not None

    def test_causal_block_preserves_length(self):
        """Causal block preserves sequence length."""
        block = TemporalBlock(32, 32, kernel_size=3, dilation=4, dropout=0.0, causal=True)
        x = torch.randn(2, 32, 50)
        y = block(x)
        assert y.shape == (2, 32, 50)


class TestParamCount:
    def test_default_param_count(self):
        """Default TCN has reasonable param count (~240K with WeightNorm)."""
        model = build_tcn(TCNConfig())
        n_params = sum(p.numel() for p in model.parameters())
        # WeightNorm doubles conv weight params (weight_g + weight_v)
        assert 100_000 < n_params < 400_000, f"Param count {n_params} outside expected range"

    def test_light_param_count(self):
        """Light TCN has fewer params than standard."""
        light = build_tcn(TCNConfig(num_channels=[16, 32, 32]))
        standard = build_tcn(TCNConfig())
        n_light = sum(p.numel() for p in light.parameters())
        n_std = sum(p.numel() for p in standard.parameters())
        assert n_light < n_std


class TestTrainTcnSmoke:
    def test_train_tcn_smoke(self):
        """train_mlp_bias_predictor with model_type='tcn' returns metrics."""
        n = 1000
        t = np.arange(n) * 0.005  # 200 Hz
        omega_true = np.random.randn(n, 3) * 0.1
        omega_meas = omega_true + np.random.randn(n, 3) * 0.01
        acc_true = np.random.randn(n, 3) * 0.5
        temp = np.ones(n) * 25.0
        quat_true = np.tile([1, 0, 0, 0], (n, 1))
        bias_true = np.random.randn(n, 3) * 0.01
        ds = NpzDataset(
            t=t, omega_true=omega_true, omega_meas=omega_meas,
            acc_true=acc_true, temp=temp, quat_true=quat_true, bias_true=bias_true,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = TrainConfig(
                window=20,
                hidden=[32, 32],
                dropout=0.1,
                batch_size=32,
                lr=0.001,
                epochs=2,
                val_split=0.2,
                device="auto",
                smooth=0.1,
                model_type="tcn",
                seq_len=30,
                # Use light TCN for speed
                tcn_num_channels=[16, 32],
                tcn_kernel_size=3,
                tcn_causal=False,
                tcn_pooling="attention",
                # Disable v2 training for speed
                optimizer_type="adam",
                use_scheduler=False,
                early_stopping_patience=0,
            )
            metrics = train_mlp_bias_predictor(ds, cfg, tmpdir, seed=42)
            assert "best_val_mse" in metrics
            assert metrics["best_val_mse"] >= 0
            assert Path(tmpdir, "model.pt").exists()
            assert Path(tmpdir, "normalizer.npz").exists()


class TestEvalTcnSmoke:
    def test_eval_tcn_smoke(self):
        """evaluate_drift with model_type='tcn' produces metrics."""
        n = 600
        t = np.arange(n) * 0.005
        omega_true = np.random.randn(n, 3) * 0.1
        omega_meas = omega_true + np.random.randn(n, 3) * 0.01
        acc_true = np.random.randn(n, 3) * 0.5
        temp = np.ones(n) * 25.0
        quat_true = np.tile([1, 0, 0, 0], (n, 1))
        bias_true = np.random.randn(n, 3) * 0.01
        ds = NpzDataset(
            t=t, omega_true=omega_true, omega_meas=omega_meas,
            acc_true=acc_true, temp=temp, quat_true=quat_true, bias_true=bias_true,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            # Train first
            train_cfg = TrainConfig(
                window=15,
                hidden=[16],
                dropout=0.0,
                batch_size=32,
                lr=0.001,
                epochs=1,
                val_split=0.2,
                device="auto",
                smooth=0.1,
                model_type="tcn",
                seq_len=20,
                tcn_num_channels=[16, 32],
                tcn_kernel_size=3,
                tcn_causal=False,
                tcn_pooling="last",
                optimizer_type="adam",
                use_scheduler=False,
                early_stopping_patience=0,
            )
            train_mlp_bias_predictor(ds, train_cfg, tmpdir, seed=42)

            # Now evaluate
            eval_cfg = EvalConfig(
                window=15,
                hidden=[16],
                dropout=0.0,
                device="auto",
                plot=False,
                smooth=0.1,
                model_type="tcn",
                seq_len=20,
                tcn_num_channels=[16, 32],
                tcn_kernel_size=3,
                tcn_causal=False,
                tcn_pooling="last",
            )
            metrics = evaluate_drift(
                ds, eval_cfg,
                ckpt=Path(tmpdir, "model.pt"),
                normalizer=Path(tmpdir, "normalizer.npz"),
                outdir=tmpdir,
            )
            assert "baseline_final_deg" in metrics
            assert "corrected_final_deg" in metrics
            assert "improvement_pct" in metrics
