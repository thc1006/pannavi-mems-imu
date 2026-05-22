#!/usr/bin/env python3
"""Export trained models to ONNX and/or TorchScript formats.

Usage:
    # Export demo MLP to both formats
    uv run python scripts/export_model.py \
        --ckpt runs/demo/model.pt --config configs/demo.yaml \
        --format both --outdir runs/demo/exported

    # Export EuRoC LSTM to ONNX only
    uv run python scripts/export_model.py \
        --ckpt runs/euroc_V1_02_lstm/model.pt --config configs/euroc_lstm.yaml \
        --format onnx --outdir runs/euroc_V1_02_lstm/exported
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml

from mems_ai_calibration.export import (
    ONNX_AVAILABLE,
    export_to_onnx,
    export_to_torchscript,
    verify_export,
)
from mems_ai_calibration.models.lstm import LSTMConfig, build_lstm
from mems_ai_calibration.models.mlp import MLPConfig, build_mlp


def load_model_from_checkpoint(
    ckpt_path: str | Path, config_path: str | Path
) -> tuple[torch.nn.Module, tuple[int, ...], str]:
    """Load a trained model from checkpoint and config.

    Args:
        ckpt_path: Path to model checkpoint (.pt file with state_dict)
        config_path: Path to config YAML file

    Returns:
        (model, input_shape, model_type):
            - model: Loaded PyTorch model in eval mode
            - input_shape: Input shape (without batch dim)
            - model_type: "mlp" or "lstm"
    """
    ckpt_path = Path(ckpt_path)
    config_path = Path(config_path)

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    # Load config
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    # Determine model type
    model_type = cfg.get("model_type", "mlp")

    # Build model
    if model_type == "lstm":
        seq_len = cfg.get("seq_len", 60)
        lstm_hidden = cfg.get("lstm_hidden", 64)
        lstm_layers = cfg.get("lstm_layers", 2)
        dropout = cfg["mlp"]["dropout"]

        # Input shape: (seq_len, input_dim)
        input_shape = (seq_len, 18)

        model = build_lstm(
            LSTMConfig(
                input_dim=18,
                hidden_size=lstm_hidden,
                num_layers=lstm_layers,
                dropout=dropout,
                output_dim=3,
            )
        )

    else:  # mlp
        hidden = cfg["mlp"]["hidden"]
        dropout = cfg["mlp"]["dropout"]

        # Input shape: (input_dim,)
        input_shape = (18,)

        model = build_mlp(
            MLPConfig(input_dim=18, hidden=hidden, dropout=dropout, output_dim=3)
        )

    # Load weights
    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    return model, input_shape, model_type


def get_file_size_mb(path: Path) -> float:
    """Get file size in MB."""
    return path.stat().st_size / (1024 * 1024)


def main():
    parser = argparse.ArgumentParser(
        description="Export trained models to ONNX and/or TorchScript"
    )
    parser.add_argument(
        "--ckpt", required=True, help="Path to model checkpoint (.pt file)"
    )
    parser.add_argument(
        "--config", required=True, help="Path to config YAML file"
    )
    parser.add_argument(
        "--format",
        choices=["onnx", "torchscript", "both"],
        default="both",
        help="Export format (default: both)",
    )
    parser.add_argument(
        "--outdir", required=True, help="Output directory for exported models"
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        default=True,
        help="Verify exported models (default: True)",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Device for export and verification (default: cpu)",
    )

    args = parser.parse_args()

    # Load model
    print(f"Loading model from {args.ckpt}...")
    model, input_shape, model_type = load_model_from_checkpoint(
        args.ckpt, args.config
    )
    print(f"  Model type: {model_type}")
    print(f"  Input shape: {input_shape}")
    print("  Output shape: (3,)")

    # Create output directory
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    results = {}

    # Export to ONNX
    if args.format in ["onnx", "both"]:
        if not ONNX_AVAILABLE:
            print("\nWARNING: ONNX not available, skipping ONNX export")
            print("Install with: uv add onnx onnxruntime")
        else:
            onnx_path = outdir / "model.onnx"
            print(f"\nExporting to ONNX: {onnx_path}")
            export_to_onnx(model, input_shape, onnx_path, device=args.device)
            size_mb = get_file_size_mb(onnx_path)
            print(f"  File size: {size_mb:.2f} MB")
            results["onnx"] = {"path": onnx_path, "size_mb": size_mb}

            if args.verify:
                print("  Verifying ONNX export...")
                metrics = verify_export(
                    model, onnx_path, input_shape, "onnx", device=args.device
                )
                print(f"    Max abs diff: {metrics['max_abs_diff']:.2e}")
                print(f"    Mean abs diff: {metrics['mean_abs_diff']:.2e}")
                print(f"    Passed: {metrics['passed']}")
                results["onnx"]["verification"] = metrics

    # Export to TorchScript
    if args.format in ["torchscript", "both"]:
        ts_path = outdir / "model.torchscript.pt"
        print(f"\nExporting to TorchScript: {ts_path}")
        export_to_torchscript(model, input_shape, ts_path, device=args.device)
        size_mb = get_file_size_mb(ts_path)
        print(f"  File size: {size_mb:.2f} MB")
        results["torchscript"] = {"path": ts_path, "size_mb": size_mb}

        if args.verify:
            print("  Verifying TorchScript export...")
            metrics = verify_export(
                model, ts_path, input_shape, "torchscript", device=args.device
            )
            print(f"    Max abs diff: {metrics['max_abs_diff']:.2e}")
            print(f"    Mean abs diff: {metrics['mean_abs_diff']:.2e}")
            print(f"    Passed: {metrics['passed']}")
            results["torchscript"]["verification"] = metrics

    print("\n" + "=" * 60)
    print("Export complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
