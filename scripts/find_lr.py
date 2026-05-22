#!/usr/bin/env python3
"""Find optimal learning rate using LR Range Test.

Usage:
    uv run python scripts/find_lr.py \
        --config configs/euroc_mlp.yaml \
        --data data/euroc_V1_02.npz \
        --outdir runs/lr_test
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml
from rich.console import Console
from torch.utils.data import DataLoader, TensorDataset

from mems_ai_calibration.dataset import (
    NpzDataset,
    build_features_and_labels,
    build_sequences,
    load_extra_features,
)
from mems_ai_calibration.lr_finder import lr_range_test, plot_lr_range_test
from mems_ai_calibration.models.lstm import build_lstm
from mems_ai_calibration.models.mlp import MLPConfig, build_mlp
from mems_ai_calibration.models.tcn import build_tcn
from mems_ai_calibration.training import (
    TrainConfig,
    _build_lstm_config,
    _build_tcn_config,
    _get_loss_fn,
    configure_torch_for_device,
    fit_feature_normalizer,
    select_device,
)

console = Console()


def main() -> None:
    parser = argparse.ArgumentParser(description="LR Range Test")
    parser.add_argument("--config", required=True, help="YAML config file")
    parser.add_argument("--data", required=True, help="Path to .npz dataset")
    parser.add_argument("--outdir", required=True, help="Output directory")
    parser.add_argument("--lr-min", type=float, default=1e-7, help="Minimum LR")
    parser.add_argument("--lr-max", type=float, default=1.0, help="Maximum LR")
    parser.add_argument("--num-iter", type=int, default=200, help="Number of iterations")
    args = parser.parse_args()

    cfg_raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    ds = NpzDataset.load(args.data)
    mlp_cfg = cfg_raw.get("mlp", {})
    train_cfg = cfg_raw.get("train", {})
    preprocess_cfg = cfg_raw.get("preprocess", {})
    model_type = str(cfg_raw.get("model_type", "mlp"))
    window = int(mlp_cfg.get("window", 50))
    smooth = float(mlp_cfg.get("smooth", 0.1))
    seq_len = int(cfg_raw.get("seq_len", 50))

    extra_features = None
    if preprocess_cfg.get("extra_features_path"):
        extra_features = load_extra_features(
            preprocess_cfg["extra_features_path"],
            key=str(preprocess_cfg.get("extra_features_key", "extra_features")),
        )
    X, Y = build_features_and_labels(
        ds,
        window=window,
        smooth=smooth,
        label_denoise=str(preprocess_cfg.get("label_denoise", "ema")),
        savgol_window=int(preprocess_cfg.get("savgol_window", 31)),
        savgol_polyorder=int(preprocess_cfg.get("savgol_polyorder", 3)),
        laplacian_levels=int(preprocess_cfg.get("laplacian_levels", 0)),
        laplacian_sigma=float(preprocess_cfg.get("laplacian_sigma", 2.0)),
        extra_features=extra_features,
        validate=bool(preprocess_cfg.get("validate_dataset", True)),
    )
    mu, sigma = fit_feature_normalizer(X)
    Xn = (X - mu) / sigma

    if model_type in ("lstm", "tcn"):
        Xn, Y = build_sequences(Xn, Y, seq_len)

    tc = TrainConfig(
        window=window,
        hidden=[int(x) for x in mlp_cfg.get("hidden", [64, 64])],
        dropout=float(mlp_cfg.get("dropout", 0.0)),
        batch_size=int(train_cfg.get("batch_size", 64)),
        lr=float(train_cfg.get("lr", 0.001)),
        epochs=1, val_split=0.2, device=str(train_cfg.get("device", "auto")),
        smooth=smooth, model_type=model_type, seq_len=seq_len,
        lstm_hidden=int(cfg_raw.get("lstm_hidden", 64)),
        lstm_layers=int(cfg_raw.get("lstm_layers", 2)),
        lstm_use_layer_norm=bool(cfg_raw.get("lstm_use_layer_norm", True)),
        lstm_use_residual=bool(cfg_raw.get("lstm_use_residual", True)),
        lstm_pooling=str(cfg_raw.get("lstm_pooling", "attention")),
        loss_fn=str(train_cfg.get("loss_fn", "mse")),
        huber_delta=float(train_cfg.get("huber_delta", 1.0)),
        label_denoise=str(preprocess_cfg.get("label_denoise", "ema")),
        savgol_window=int(preprocess_cfg.get("savgol_window", 31)),
        savgol_polyorder=int(preprocess_cfg.get("savgol_polyorder", 3)),
        laplacian_levels=int(preprocess_cfg.get("laplacian_levels", 0)),
        laplacian_sigma=float(preprocess_cfg.get("laplacian_sigma", 2.0)),
        validate_dataset=bool(preprocess_cfg.get("validate_dataset", True)),
    )

    device = select_device(tc.device)
    configure_torch_for_device(
        device,
        use_tf32=tc.use_tf32,
        matmul_precision=tc.matmul_precision,
        cudnn_benchmark=tc.cudnn_benchmark,
    )
    if model_type in ("lstm", "tcn"):
        input_dim = Xn.shape[2]
        if model_type == "lstm":
            model = build_lstm(_build_lstm_config(tc, input_dim))
        else:
            model = build_tcn(_build_tcn_config(tc, input_dim))
    else:
        input_dim = Xn.shape[1]
        model = build_mlp(
            MLPConfig(input_dim=input_dim, hidden=tc.hidden, dropout=tc.dropout, output_dim=3)
        )

    train_ds = TensorDataset(torch.from_numpy(Xn).float(), torch.from_numpy(Y).float())
    train_loader = DataLoader(train_ds, batch_size=int(tc.batch_size), shuffle=True)

    loss_fn = _get_loss_fn(tc)

    console.print(f"[cyan]Running LR range test ({model_type.upper()})...[/cyan]")
    result = lr_range_test(
        model, train_loader, loss_fn=loss_fn,
        lr_min=args.lr_min, lr_max=args.lr_max,
        num_iter=args.num_iter, device=str(device),
    )

    console.print(f"[green]Suggested LR: {result['suggested_lr']:.6f}[/green]")
    console.print(f"Best loss: {result['best_loss']:.6f}")

    # Save results
    report = {
        "suggested_lr": result["suggested_lr"],
        "best_loss": result["best_loss"],
        "num_points": len(result["lrs"]),
        "lr_min": args.lr_min,
        "lr_max": args.lr_max,
    }
    (outdir / "lr_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    plot_lr_range_test(result, outdir / "lr_range_test.png")
    console.print(f"[green]Saved to {outdir}[/green]")


if __name__ == "__main__":
    main()
