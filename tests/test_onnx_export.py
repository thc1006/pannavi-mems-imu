"""ONNX export tests for TCN and Foundation+LoRA models."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mems_ai_calibration.export import (
    ONNX_AVAILABLE,
    export_to_onnx,
    verify_export,
)
from mems_ai_calibration.models.foundation import FoundationConfig, build_foundation
from mems_ai_calibration.models.lora import LoRAConfig, apply_lora, merge_lora
from mems_ai_calibration.models.tcn import TCNConfig, build_tcn


@pytest.mark.skipif(not ONNX_AVAILABLE, reason="ONNX not available")
def test_tcn_onnx_roundtrip(tmp_path):
    """TCN export to ONNX, reload, verify max_abs_diff < 1e-5."""
    cfg = TCNConfig(
        input_dim=18, output_dim=3,
        num_channels=[16, 32, 32], kernel_size=3, dropout=0.0,
    )
    model = build_tcn(cfg)
    model.eval()

    input_shape = (50, 18)  # (seq_len, input_dim)
    export_path = tmp_path / "tcn_euroc.onnx"

    export_to_onnx(model, input_shape, export_path)
    assert export_path.exists()

    metrics = verify_export(model, export_path, input_shape, "onnx", atol=1e-5)
    assert metrics["passed"], f"TCN ONNX verify failed: max_diff={metrics['max_abs_diff']}"
    assert metrics["max_abs_diff"] < 1e-5


def test_foundation_lora_merged_torchscript(tmp_path):
    """Foundation + merged LoRA export to TorchScript, verify numerics.

    Note: ONNX export of nn.TransformerEncoder is not supported (fused
    _transformer_encoder_layer_fwd op). Use TorchScript instead.
    """
    from mems_ai_calibration.export import export_to_torchscript

    cfg = FoundationConfig(input_dim=6, d_model=32, n_heads=2, n_layers=2)
    model = build_foundation(cfg)

    # Apply LoRA
    lora_cfg = LoRAConfig(rank=4, alpha=8.0, target_modules=["head", "input_proj"])
    apply_lora(model, lora_cfg)

    # Simulate some training by perturbing LoRA weights
    with torch.no_grad():
        for m in model.modules():
            if hasattr(m, "lora_A"):
                m.lora_A.data += torch.randn_like(m.lora_A) * 0.1
                m.lora_B.data += torch.randn_like(m.lora_B) * 0.1

    # Merge LoRA before export
    merge_lora(model)
    model.eval()

    input_shape = (50, 6)  # (seq_len, input_dim)
    export_path = tmp_path / "foundation_lora.pt"

    export_to_torchscript(model, input_shape, export_path)
    assert export_path.exists()

    metrics = verify_export(model, export_path, input_shape, "torchscript", atol=1e-5)
    assert metrics["passed"], f"Foundation+LoRA verify failed: max_diff={metrics['max_abs_diff']}"
    assert metrics["max_abs_diff"] < 1e-5
