"""TDD tests for models/lstm.py — LSTM construction and forward pass on GPU."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from mems_ai_calibration.dataset import NpzDataset
from mems_ai_calibration.evaluation import EvalConfig, evaluate_drift
from mems_ai_calibration.models.lstm import LSTMConfig, build_lstm
from mems_ai_calibration.training import TrainConfig, train_mlp_bias_predictor

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class TestBuildLstmShape:
    def test_output_shape_default(self):
        """LSTM with (batch=8, seq_len=50, input_dim=18) -> (8, 3)"""
        model = build_lstm(LSTMConfig()).to(DEVICE)
        x = torch.randn(8, 50, 18, device=DEVICE)
        y = model(x)
        assert y.shape == (8, 3)

    def test_output_shape_single_sample(self):
        """LSTM with (1, 10, 18) -> (1, 3)"""
        model = build_lstm(LSTMConfig()).to(DEVICE)
        x = torch.randn(1, 10, 18, device=DEVICE)
        y = model(x)
        assert y.shape == (1, 3)

    def test_output_shape_custom_dims(self):
        """LSTM with custom hidden/layers"""
        cfg = LSTMConfig(input_dim=18, hidden_size=32, num_layers=3, output_dim=3)
        model = build_lstm(cfg).to(DEVICE)
        x = torch.randn(16, 20, 18, device=DEVICE)
        y = model(x)
        assert y.shape == (16, 3)


class TestLstmGpuForwardPass:
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_gpu_forward_pass(self):
        """Forward pass on CUDA produces finite outputs"""
        model = build_lstm(LSTMConfig()).to("cuda")
        x = torch.randn(32, 50, 18, device="cuda")
        y = model(x)
        assert y.device.type == "cuda"
        assert y.shape == (32, 3)
        assert torch.isfinite(y).all()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_gpu_gradient_flow(self):
        """Backward pass produces gradients"""
        model = build_lstm(LSTMConfig()).to("cuda")
        x = torch.randn(16, 50, 18, device="cuda", requires_grad=True)
        y = model(x)
        loss = y.sum()
        loss.backward()
        assert x.grad is not None
        assert x.grad.shape == (16, 50, 18)


class TestBuildSequences:
    def test_build_sequences_shape(self):
        """build_sequences produces correct output shape"""
        from mems_ai_calibration.dataset import build_sequences
        X = np.random.randn(1000, 18).astype(np.float32)
        Y = np.random.randn(1000, 3).astype(np.float32)
        seq_len = 50
        X_seq, Y_seq = build_sequences(X, Y, seq_len)
        expected_n = 1000 - seq_len + 1
        assert X_seq.shape == (expected_n, seq_len, 18)
        assert Y_seq.shape == (expected_n, 3)

    def test_build_sequences_values(self):
        """Last Y in each sequence corresponds to last X in window"""
        from mems_ai_calibration.dataset import build_sequences
        X = np.arange(100 * 18).reshape(100, 18).astype(np.float32)
        Y = np.arange(100 * 3).reshape(100, 3).astype(np.float32)
        seq_len = 10
        X_seq, Y_seq = build_sequences(X, Y, seq_len)
        # First sequence: X[0:10], Y[9]
        assert np.allclose(X_seq[0], X[0:10])
        assert np.allclose(Y_seq[0], Y[9])
        # Second sequence: X[1:11], Y[10]
        assert np.allclose(X_seq[1], X[1:11])
        assert np.allclose(Y_seq[1], Y[10])

    def test_build_sequences_seq_len_1(self):
        """seq_len=1 should be identity (no temporal context)"""
        from mems_ai_calibration.dataset import build_sequences
        X = np.random.randn(100, 18).astype(np.float32)
        Y = np.random.randn(100, 3).astype(np.float32)
        X_seq, Y_seq = build_sequences(X, Y, seq_len=1)
        assert X_seq.shape == (100, 1, 18)
        assert Y_seq.shape == (100, 3)
        # Each sequence should be a single timestep
        for i in range(100):
            assert np.allclose(X_seq[i, 0], X[i])
            assert np.allclose(Y_seq[i], Y[i])


class TestTrainLstmSmoke:
    def test_train_lstm_smoke(self):
        """train_mlp_bias_predictor with model_type='lstm' returns metrics"""
        # Create minimal synthetic dataset
        n = 1000
        t = np.arange(n) * 0.01
        omega_true = np.random.randn(n, 3) * 0.1
        omega_meas = omega_true + np.random.randn(n, 3) * 0.01
        acc_true = np.random.randn(n, 3) * 0.5
        temp = np.ones(n) * 25.0
        quat_true = np.tile([1, 0, 0, 0], (n, 1))
        bias_true = np.random.randn(n, 3) * 0.01
        ds = NpzDataset(
            t=t, omega_true=omega_true, omega_meas=omega_meas,
            acc_true=acc_true, temp=temp, quat_true=quat_true, bias_true=bias_true
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = TrainConfig(
                window=25,
                hidden=[32, 32],
                dropout=0.05,
                batch_size=64,
                lr=0.001,
                epochs=2,
                val_split=0.2,
                device="auto",
                smooth=0.1,
                model_type="lstm",
                seq_len=20,
                lstm_hidden=32,
                lstm_layers=2,
            )
            metrics = train_mlp_bias_predictor(ds, cfg, tmpdir, seed=42)
            assert "best_val_mse" in metrics
            assert metrics["best_val_mse"] >= 0
            assert Path(tmpdir, "model.pt").exists()

    def test_train_lstm_produces_checkpoint(self):
        """LSTM training saves model.pt + normalizer.npz"""
        n = 500
        t = np.arange(n) * 0.01
        omega_true = np.random.randn(n, 3) * 0.1
        omega_meas = omega_true + np.random.randn(n, 3) * 0.01
        acc_true = np.random.randn(n, 3) * 0.5
        temp = np.ones(n) * 25.0
        quat_true = np.tile([1, 0, 0, 0], (n, 1))
        bias_true = np.random.randn(n, 3) * 0.01
        ds = NpzDataset(
            t=t, omega_true=omega_true, omega_meas=omega_meas,
            acc_true=acc_true, temp=temp, quat_true=quat_true, bias_true=bias_true
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = TrainConfig(
                window=20,
                hidden=[32],
                dropout=0.0,
                batch_size=32,
                lr=0.001,
                epochs=1,
                val_split=0.2,
                device="auto",
                smooth=0.1,
                model_type="lstm",
                seq_len=15,
                lstm_hidden=16,
                lstm_layers=1,
            )
            train_mlp_bias_predictor(ds, cfg, tmpdir, seed=42)
            assert Path(tmpdir, "model.pt").exists()
            assert Path(tmpdir, "normalizer.npz").exists()


class TestEvalLstmSmoke:
    def test_eval_lstm_smoke(self):
        """evaluate_drift with model_type='lstm' produces metrics"""
        n = 600
        t = np.arange(n) * 0.01
        omega_true = np.random.randn(n, 3) * 0.1
        omega_meas = omega_true + np.random.randn(n, 3) * 0.01
        acc_true = np.random.randn(n, 3) * 0.5
        temp = np.ones(n) * 25.0
        # For evaluation, we need valid quaternions for drift measurement
        quat_true = np.tile([1, 0, 0, 0], (n, 1))
        bias_true = np.random.randn(n, 3) * 0.01
        ds = NpzDataset(
            t=t, omega_true=omega_true, omega_meas=omega_meas,
            acc_true=acc_true, temp=temp, quat_true=quat_true, bias_true=bias_true
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            # Train first (v1 architecture to match EvalConfig defaults)
            train_cfg = TrainConfig(
                window=20,
                hidden=[32],
                dropout=0.0,
                batch_size=32,
                lr=0.001,
                epochs=1,
                val_split=0.2,
                device="auto",
                smooth=0.1,
                model_type="lstm",
                seq_len=15,
                lstm_hidden=16,
                lstm_layers=1,
                # v1 architecture (must match EvalConfig defaults)
                lstm_use_layer_norm=False,
                lstm_use_residual=False,
                lstm_pooling="last",
                # disable v2 training for speed
                optimizer_type="adam",
                use_scheduler=False,
                early_stopping_patience=0,
            )
            train_mlp_bias_predictor(ds, train_cfg, tmpdir, seed=42)

            # Now evaluate
            eval_cfg = EvalConfig(
                window=20,
                hidden=[32],
                dropout=0.0,
                device="auto",
                plot=False,
                smooth=0.1,
                model_type="lstm",
                seq_len=15,
                lstm_hidden=16,
                lstm_layers=1,
            )
            metrics = evaluate_drift(
                ds, eval_cfg,
                ckpt=Path(tmpdir, "model.pt"),
                normalizer=Path(tmpdir, "normalizer.npz"),
                outdir=tmpdir
            )
            assert "baseline_final_deg" in metrics
            assert "corrected_final_deg" in metrics
            assert "improvement_pct" in metrics


class TestLstmV2Pooling:
    """Test all pooling modes produce correct output shape."""

    @pytest.mark.parametrize("pooling", ["last", "attention", "mean"])
    def test_pooling_modes(self, pooling):
        cfg = LSTMConfig(pooling=pooling)
        model = build_lstm(cfg).to(DEVICE)
        x = torch.randn(4, 20, 18, device=DEVICE)
        y = model(x)
        assert y.shape == (4, 3)
        assert torch.isfinite(y).all()

    def test_attention_weights_sum_one(self):
        """Attention pooling softmax weights sum to 1 along seq_len dim."""
        cfg = LSTMConfig(pooling="attention", attention_dim=32)
        model = build_lstm(cfg).to(DEVICE)
        model.eval()
        x = torch.randn(4, 20, 18, device=DEVICE)
        with torch.no_grad():
            _ = model(x)
        weights = model.pool._last_weights  # (batch, seq_len, 1)
        sums = weights.sum(dim=1)  # (batch, 1)
        assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)


class TestLstmV2LayerNorm:
    def test_layer_norm_output_finite(self):
        """LayerNorm=True produces finite outputs."""
        cfg = LSTMConfig(use_layer_norm=True)
        model = build_lstm(cfg).to(DEVICE)
        x = torch.randn(4, 20, 18, device=DEVICE)
        y = model(x)
        assert torch.isfinite(y).all()

    def test_layer_norm_vs_no_layer_norm(self):
        """LayerNorm model has LayerNorm module (not Identity)."""
        cfg_on = LSTMConfig(use_layer_norm=True)
        cfg_off = LSTMConfig(use_layer_norm=False)
        model_on = build_lstm(cfg_on)
        model_off = build_lstm(cfg_off)
        assert isinstance(model_on.layer_norm, torch.nn.LayerNorm)
        assert isinstance(model_off.layer_norm, torch.nn.Identity)


class TestLstmV2Residual:
    def test_residual_adds_params(self):
        """Residual=True has more parameters than False."""
        cfg_on = LSTMConfig(use_residual=True)
        cfg_off = LSTMConfig(use_residual=False)
        model_on = build_lstm(cfg_on)
        model_off = build_lstm(cfg_off)
        n_on = sum(p.numel() for p in model_on.parameters())
        n_off = sum(p.numel() for p in model_off.parameters())
        # residual_proj adds input_dim * hidden_size + hidden_size params
        assert n_on > n_off
        expected_extra = 18 * 64 + 64  # Linear(18, 64)
        assert n_on - n_off == expected_extra


class TestLstmV2InputDropout:
    def test_input_dropout_in_train_mode(self):
        """Input dropout zeroes some values in train mode."""
        cfg = LSTMConfig(input_dropout=0.5, dropout=0.0)
        model = build_lstm(cfg).to(DEVICE)
        model.train()
        torch.manual_seed(42)
        x = torch.ones(8, 20, 18, device=DEVICE)
        y1 = model(x)
        y2 = model(x)
        # With 50% input dropout, outputs should differ across calls
        assert not torch.allclose(y1, y2, atol=1e-6)


class TestLstmV1Defaults:
    def test_v1_defaults_match_original(self):
        """LSTMConfig() defaults produce v1-compatible model."""
        cfg = LSTMConfig()
        assert cfg.use_layer_norm is False
        assert cfg.use_residual is False
        assert cfg.pooling == "last"
        assert cfg.input_dropout == 0.0

        model = build_lstm(cfg)
        # No residual projection
        assert model.residual_proj is None
        # No attention pooling
        assert model.pool is None
        # Identity layer norm
        assert isinstance(model.layer_norm, torch.nn.Identity)
        # Identity input dropout
        assert isinstance(model.input_drop, torch.nn.Identity)
