#!/usr/bin/env python
"""Export trained model to ONNX format.

Usage:
    python scripts/export_best_model.py \
        --model-type tcn --input-shape 50,18 \
        --ckpt runs/unified_baseline/tcn_euroc_V1_02/model.pt \
        --outdir exports

    python scripts/export_best_model.py \
        --model-type transformer --input-shape 50,6 \
        --ckpt runs/foundation_finetune/lora/model.pt \
        --outdir exports --d-model 128 --n-heads 4 --n-layers 4
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from mems_ai_calibration.export import export_to_onnx, verify_export
from mems_ai_calibration.models.foundation import FoundationConfig, build_foundation
from mems_ai_calibration.models.lstm import LSTMConfig, build_lstm
from mems_ai_calibration.models.mlp import MLPConfig, build_mlp
from mems_ai_calibration.models.tcn import TCNConfig, build_tcn


def _build_model(args) -> torch.nn.Module:
    """Build model matching the checkpoint architecture."""
    input_dim = args.input_dim
    if args.model_type == "mlp":
        return build_mlp(MLPConfig(
            input_dim=input_dim, hidden=[64, 64], dropout=0.0, output_dim=3,
        ))
    elif args.model_type == "lstm":
        return build_lstm(LSTMConfig(
            input_dim=input_dim, hidden_size=64, num_layers=2,
            dropout=0.0, output_dim=3,
        ))
    elif args.model_type == "tcn":
        return build_tcn(TCNConfig(
            input_dim=input_dim, output_dim=3,
            num_channels=[32, 64, 64, 128, 128], kernel_size=3, dropout=0.0,
        ))
    elif args.model_type == "transformer":
        return build_foundation(FoundationConfig(
            input_dim=input_dim, d_model=args.d_model,
            n_heads=args.n_heads, n_layers=args.n_layers,
            dropout=0.0, output_dim=3,
        ))
    else:
        raise ValueError(f"Unknown model_type: {args.model_type}")


def main():
    parser = argparse.ArgumentParser(description="Export model to ONNX")
    parser.add_argument("--model-type", required=True, choices=["mlp", "lstm", "tcn", "transformer"])
    parser.add_argument("--input-shape", required=True, help="Comma-separated, e.g. 50,18 or 18")
    parser.add_argument("--ckpt", required=True, help="Path to model.pt checkpoint")
    parser.add_argument("--outdir", default="exports")
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--n-iters", type=int, default=100, help="Iterations for latency measurement")
    args = parser.parse_args()

    shape = tuple(int(x) for x in args.input_shape.split(","))
    args.input_dim = shape[-1]

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    onnx_path = outdir / f"{args.model_type}.onnx"

    # Build and load model
    model = _build_model(args)
    state = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()

    print(f"Model: {args.model_type}, params: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Input shape: {shape}")

    # Export
    export_to_onnx(model, shape, onnx_path)
    print(f"Exported to {onnx_path} ({onnx_path.stat().st_size / 1024:.1f} KB)")

    # Verify
    metrics = verify_export(model, onnx_path, shape, "onnx", atol=1e-5)
    print(f"Verify: max_abs_diff={metrics['max_abs_diff']:.2e}, passed={metrics['passed']}")

    # Latency measurement
    x = torch.randn(1, *shape)
    with torch.no_grad():
        # Warmup
        for _ in range(10):
            model(x)
        # Measure
        t0 = time.perf_counter()
        for _ in range(args.n_iters):
            model(x)
        elapsed = time.perf_counter() - t0

    latency_ms = (elapsed / args.n_iters) * 1000
    fps = args.n_iters / elapsed
    print(f"Latency: {latency_ms:.2f} ms/sample, {fps:.0f} FPS (CPU, batch=1)")

    # Save report
    report = {
        "model_type": args.model_type,
        "input_shape": list(shape),
        "onnx_path": str(onnx_path),
        "onnx_size_kb": onnx_path.stat().st_size / 1024,
        "max_abs_diff": metrics["max_abs_diff"],
        "mean_abs_diff": metrics["mean_abs_diff"],
        "verify_passed": metrics["passed"],
        "latency_ms": latency_ms,
        "fps": fps,
        "n_params": sum(p.numel() for p in model.parameters()),
    }
    report_path = outdir / f"{args.model_type}_export_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
