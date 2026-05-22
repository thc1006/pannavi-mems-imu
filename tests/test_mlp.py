"""TDD tests for models/mlp.py — MLP construction and forward pass on GPU."""

import pytest
import torch
from torch import nn

from mems_ai_calibration.models.mlp import MLPConfig, build_mlp

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class TestBuildMlpShape:
    def test_default_output_shape(self):
        model = build_mlp(MLPConfig()).to(DEVICE)
        x = torch.randn(32, 18, device=DEVICE)
        y = model(x)
        assert y.shape == (32, 18, 3) or y.shape == (32, 3)
        # The default input_dim=18, output_dim=3
        assert y.shape == (32, 3)

    def test_single_sample(self):
        model = build_mlp(MLPConfig()).to(DEVICE)
        x = torch.randn(1, 18, device=DEVICE)
        y = model(x)
        assert y.shape == (1, 3)

    def test_custom_dims(self):
        cfg = MLPConfig(input_dim=10, hidden=[32, 16], output_dim=5)
        model = build_mlp(cfg).to(DEVICE)
        x = torch.randn(8, 10, device=DEVICE)
        y = model(x)
        assert y.shape == (8, 5)


class TestBuildMlpArchitecture:
    def test_custom_hidden_layers(self):
        cfg = MLPConfig(hidden=[32, 16, 8])
        model = build_mlp(cfg)
        linear_layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
        # 3 hidden + 1 output = 4 linear layers
        assert len(linear_layers) == 4
        assert linear_layers[0].in_features == 18
        assert linear_layers[0].out_features == 32
        assert linear_layers[1].out_features == 16
        assert linear_layers[2].out_features == 8
        assert linear_layers[3].out_features == 3

    def test_dropout_present_when_nonzero(self):
        cfg = MLPConfig(dropout=0.2)
        model = build_mlp(cfg)
        dropout_layers = [m for m in model.modules() if isinstance(m, nn.Dropout)]
        assert len(dropout_layers) == 2  # one per hidden layer

    def test_no_dropout_when_zero(self):
        cfg = MLPConfig(dropout=0.0)
        model = build_mlp(cfg)
        dropout_layers = [m for m in model.modules() if isinstance(m, nn.Dropout)]
        assert len(dropout_layers) == 0


class TestMlpGpuForwardPass:
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_gpu_forward_pass(self):
        model = build_mlp(MLPConfig(dropout=0.05)).to("cuda")
        x = torch.randn(256, 18, device="cuda")
        y = model(x)
        assert y.device.type == "cuda"
        assert y.shape == (256, 3)
        assert torch.isfinite(y).all()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_gpu_gradient_flow(self):
        model = build_mlp(MLPConfig()).to("cuda")
        x = torch.randn(64, 18, device="cuda", requires_grad=True)
        y = model(x)
        loss = y.sum()
        loss.backward()
        assert x.grad is not None
        assert x.grad.shape == (64, 18)
