"""Model export utilities for ONNX and TorchScript formats.

Provides functions to export trained PyTorch models (MLP, LSTM) to deployment formats:
- ONNX: for cross-platform inference (ONNX Runtime, TensorRT, etc.)
- TorchScript: for PyTorch-native deployment (LibTorch, mobile, etc.)

Includes verification to ensure exported models produce identical outputs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch import nn

try:
    import onnxruntime as ort

    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False


def _merge_lora_if_present(model: nn.Module) -> None:
    """Auto-merge LoRA weights if any LoRALinear layers are present."""
    try:
        from .models.lora import LoRALinear

        has_lora = any(isinstance(m, LoRALinear) for m in model.modules())
        if has_lora:
            from .models.lora import merge_lora

            merge_lora(model)
    except ImportError:
        pass


def export_to_onnx(
    model: nn.Module,
    input_shape: tuple[int, ...],
    path: str | Path,
    opset: int = 17,
    device: str = "cpu",
) -> None:
    """Export a PyTorch model to ONNX format.

    Args:
        model: PyTorch model to export (should be in eval mode)
        input_shape: Shape of a single input sample (batch dim will be dynamic)
            - For MLP: (input_dim,) e.g. (18,)
            - For LSTM: (seq_len, input_dim) e.g. (60, 18)
        path: Output file path (.onnx)
        opset: ONNX opset version (default: 17)
        device: Device to use for export (default: "cpu")

    Raises:
        RuntimeError: If ONNX is not available
    """
    if not ONNX_AVAILABLE:
        raise RuntimeError(
            "ONNX export requires onnx and onnxruntime. "
            "Install via: uv add onnx onnxruntime"
        )

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    _merge_lora_if_present(model)
    model.eval()
    device_obj = torch.device(device)
    model = model.to(device_obj)

    # Create dummy input with batch dimension
    dummy_input = torch.randn(1, *input_shape, device=device_obj)

    # Export with dynamic batch axis
    torch.onnx.export(
        model,
        dummy_input,
        str(path),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    )


def export_to_torchscript(
    model: nn.Module,
    input_shape: tuple[int, ...],
    path: str | Path,
    device: str = "cpu",
) -> None:
    """Export a PyTorch model to TorchScript format via tracing.

    Args:
        model: PyTorch model to export (should be in eval mode)
        input_shape: Shape of a single input sample (batch dim will be included)
            - For MLP: (input_dim,) e.g. (18,)
            - For LSTM: (seq_len, input_dim) e.g. (60, 18)
        path: Output file path (.pt)
        device: Device to use for export (default: "cpu")
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    _merge_lora_if_present(model)
    model.eval()
    device_obj = torch.device(device)
    model = model.to(device_obj)

    # Create dummy input with batch dimension
    dummy_input = torch.randn(1, *input_shape, device=device_obj)

    # Trace the model
    with torch.no_grad():
        traced = torch.jit.trace(model, dummy_input)

    # Save traced model
    traced.save(str(path))


def verify_export(
    original_model: nn.Module,
    exported_path: str | Path,
    input_shape: tuple[int, ...],
    format: Literal["onnx", "torchscript"],
    atol: float = 1e-5,
    rtol: float = 1e-5,
    device: str = "cpu",
    batch_size: int = 4,
) -> dict[str, float]:
    """Verify that an exported model produces identical outputs to the original.

    Args:
        original_model: Original PyTorch model
        exported_path: Path to exported model file
        input_shape: Shape of a single input sample (without batch dim)
        format: Export format ("onnx" or "torchscript")
        atol: Absolute tolerance for comparison
        rtol: Relative tolerance for comparison
        device: Device for original model inference
        batch_size: Number of samples to test

    Returns:
        Dictionary with verification metrics:
            - max_abs_diff: Maximum absolute difference
            - mean_abs_diff: Mean absolute difference
            - passed: Whether verification passed (within tolerances)

    Raises:
        RuntimeError: If ONNX Runtime is not available (for ONNX format)
    """
    original_model.eval()
    device_obj = torch.device(device)
    original_model = original_model.to(device_obj)

    # Generate test inputs
    test_input = torch.randn(batch_size, *input_shape, device=device_obj)

    # Get original model output
    with torch.no_grad():
        original_output = original_model(test_input).cpu().numpy()

    # Get exported model output
    if format == "onnx":
        if not ONNX_AVAILABLE:
            raise RuntimeError("ONNX verification requires onnxruntime")

        session = ort.InferenceSession(str(exported_path))
        test_input_np = test_input.cpu().numpy()
        exported_output = session.run(None, {"input": test_input_np})[0]

    elif format == "torchscript":
        loaded_model = torch.jit.load(str(exported_path), map_location=device_obj)
        with torch.no_grad():
            exported_output = loaded_model(test_input).cpu().numpy()

    else:
        raise ValueError(f"Unknown format: {format}")

    # Compare outputs
    max_abs_diff = float(np.abs(original_output - exported_output).max())
    mean_abs_diff = float(np.abs(original_output - exported_output).mean())
    passed = np.allclose(original_output, exported_output, atol=atol, rtol=rtol)

    return {
        "max_abs_diff": max_abs_diff,
        "mean_abs_diff": mean_abs_diff,
        "passed": passed,
    }


try:
    import torch_tensorrt  # type: ignore[import-untyped]

    TENSORRT_AVAILABLE = True
except ImportError:
    TENSORRT_AVAILABLE = False


def export_to_tensorrt(
    model: nn.Module,
    input_shape: tuple[int, ...],
    path: str | Path,
    device: str = "cuda",
    precision: Literal["fp32", "fp16"] = "fp16",
) -> None:
    """Export a PyTorch model to TensorRT format via torch_tensorrt.

    Args:
        model: PyTorch model to export (should be in eval mode).
        input_shape: Shape of a single input sample (batch dim will be included).
        path: Output file path (.ts).
        device: Device for compilation (must be "cuda").
        precision: TensorRT precision ("fp32" or "fp16").

    Raises:
        RuntimeError: If torch_tensorrt is not available or CUDA is not available.
    """
    if not TENSORRT_AVAILABLE:
        raise RuntimeError(
            "TensorRT export requires torch-tensorrt. "
            "Install via: uv add torch-tensorrt"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("TensorRT export requires CUDA")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    _merge_lora_if_present(model)
    model.eval()
    device_obj = torch.device(device)
    model = model.to(device_obj)

    dummy_input = torch.randn(1, *input_shape, device=device_obj)

    enabled_precisions = {torch.float32}
    if precision == "fp16":
        enabled_precisions.add(torch.float16)

    trt_model = torch_tensorrt.compile(
        model,
        inputs=[dummy_input],
        enabled_precisions=enabled_precisions,
    )

    torch.jit.save(trt_model, str(path))


def load_metrics(path: str | Path) -> dict[str, float]:
    """Load metrics from a JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))
