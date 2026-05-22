#!/usr/bin/env python3
"""Compare MLP vs LSTM on the same dataset.

Usage:
    uv run python scripts/compare_models.py \
        --data data/tumvi_room1.npz \
        --mlp-config configs/tumvi_mlp.yaml \
        --lstm-config configs/tumvi_lstm.yaml \
        --outdir runs/comparison_tumvi_room1
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import yaml
from rich.console import Console
from rich.table import Table

from mems_ai_calibration.dataset import NpzDataset
from mems_ai_calibration.evaluation import EvalConfig, evaluate_drift
from mems_ai_calibration.training import TrainConfig, train_mlp_bias_predictor

console = Console()


def _train_and_eval(
    ds: NpzDataset, cfg: dict, label: str, outdir: Path
) -> dict[str, float]:
    """Train + evaluate a single model configuration."""
    run_dir = outdir / label
    run_dir.mkdir(parents=True, exist_ok=True)

    seed = int(cfg.get("seed", 42))

    train_cfg = cfg.get("train", {})
    preprocess_cfg = cfg.get("preprocess", {})
    tc = TrainConfig(
        window=int(cfg["mlp"]["window"]),
        hidden=[int(x) for x in cfg["mlp"]["hidden"]],
        dropout=float(cfg["mlp"].get("dropout", 0.0)),
        batch_size=int(train_cfg["batch_size"]),
        lr=float(train_cfg["lr"]),
        epochs=int(train_cfg["epochs"]),
        val_split=float(train_cfg["val_split"]),
        device=str(train_cfg.get("device", "auto")),
        smooth=float(cfg["mlp"].get("smooth", 0.1)),
        model_type=str(cfg.get("model_type", "mlp")),
        seq_len=int(cfg.get("seq_len", 50)),
        lstm_hidden=int(cfg.get("lstm_hidden", 64)),
        lstm_layers=int(cfg.get("lstm_layers", 2)),
        # v2 training enhancements
        optimizer_type=str(train_cfg.get("optimizer_type", "adamw")),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
        gradient_clip=float(train_cfg.get("gradient_clip", 1.0)),
        use_scheduler=bool(train_cfg.get("use_scheduler", True)),
        warmup_epochs=int(train_cfg.get("warmup_epochs", 20)),
        scheduler_eta_min=float(train_cfg.get("scheduler_eta_min", 1e-5)),
        early_stopping_patience=int(train_cfg.get("early_stopping_patience", 10)),
        # LSTM v2 architecture
        lstm_use_layer_norm=bool(cfg.get("lstm_use_layer_norm", True)),
        lstm_use_residual=bool(cfg.get("lstm_use_residual", True)),
        lstm_pooling=str(cfg.get("lstm_pooling", "attention")),
        lstm_attention_dim=int(cfg.get("lstm_attention_dim", 64)),
        lstm_input_dropout=float(cfg.get("lstm_input_dropout", 0.0)),
        # Loss function
        loss_fn=str(train_cfg.get("loss_fn", "mse")),
        huber_delta=float(train_cfg.get("huber_delta", 1.0)),
        temporal_split=bool(train_cfg.get("temporal_split", False)),
        label_denoise=str(preprocess_cfg.get("label_denoise", "ema")),
        savgol_window=int(preprocess_cfg.get("savgol_window", 31)),
        savgol_polyorder=int(preprocess_cfg.get("savgol_polyorder", 3)),
        laplacian_levels=int(preprocess_cfg.get("laplacian_levels", 0)),
        laplacian_sigma=float(preprocess_cfg.get("laplacian_sigma", 2.0)),
        extra_features_path=str(preprocess_cfg.get("extra_features_path", "")),
        extra_features_key=str(preprocess_cfg.get("extra_features_key", "extra_features")),
        validate_dataset=bool(preprocess_cfg.get("validate_dataset", True)),
        use_tf32=bool(train_cfg.get("use_tf32", True)),
        matmul_precision=str(train_cfg.get("matmul_precision", "high")),
        cudnn_benchmark=bool(train_cfg.get("cudnn_benchmark", False)),
    )

    report = train_mlp_bias_predictor(ds=ds, cfg=tc, outdir=run_dir, seed=seed)
    console.print(f"[green]{label} training done[/green] val_mse={report['best_val_mse']:.6f}")

    ec = EvalConfig(
        window=tc.window,
        hidden=tc.hidden,
        dropout=tc.dropout,
        device=tc.device,
        plot=bool(cfg["eval"].get("plot", True)),
        smooth=tc.smooth,
        model_type=tc.model_type,
        seq_len=tc.seq_len,
        lstm_hidden=tc.lstm_hidden,
        lstm_layers=tc.lstm_layers,
        lstm_use_layer_norm=tc.lstm_use_layer_norm,
        lstm_use_residual=tc.lstm_use_residual,
        lstm_pooling=tc.lstm_pooling,
        lstm_attention_dim=tc.lstm_attention_dim,
        lstm_input_dropout=tc.lstm_input_dropout,
        label_denoise=tc.label_denoise,
        savgol_window=tc.savgol_window,
        savgol_polyorder=tc.savgol_polyorder,
        laplacian_levels=tc.laplacian_levels,
        laplacian_sigma=tc.laplacian_sigma,
        extra_features_path=tc.extra_features_path,
        extra_features_key=tc.extra_features_key,
        validate_dataset=tc.validate_dataset,
    )

    metrics = evaluate_drift(
        ds=ds, cfg=ec, ckpt=run_dir / "model.pt",
        normalizer=run_dir / "normalizer.npz", outdir=run_dir,
    )
    metrics["best_val_mse"] = report["best_val_mse"]
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare MLP vs LSTM on same dataset")
    parser.add_argument("--data", required=True, help="Path to .npz dataset")
    parser.add_argument("--mlp-config", required=True, help="MLP YAML config")
    parser.add_argument("--lstm-config", required=True, help="LSTM YAML config")
    parser.add_argument("--outdir", required=True, help="Output directory for comparison")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    ds = NpzDataset.load(args.data)
    duration = ds.t[-1] - ds.t[0]
    console.print(f"[cyan]Dataset: {args.data} ({len(ds.t)} samples, {duration:.1f}s)[/cyan]")

    mlp_cfg = yaml.safe_load(Path(args.mlp_config).read_text(encoding="utf-8"))
    lstm_cfg = yaml.safe_load(Path(args.lstm_config).read_text(encoding="utf-8"))

    # Train and evaluate both models
    console.print("\n[bold]Training MLP...[/bold]")
    mlp_metrics = _train_and_eval(ds, mlp_cfg, "mlp", outdir)

    console.print("\n[bold]Training LSTM...[/bold]")
    lstm_metrics = _train_and_eval(ds, lstm_cfg, "lstm", outdir)

    # Comparison table
    table = Table(title="MLP vs LSTM Comparison")
    table.add_column("Metric", style="cyan")
    table.add_column("MLP", justify="right")
    table.add_column("LSTM", justify="right")
    table.add_column("Winner", justify="center")

    rows = [
        ("Final Error (deg)", "corrected_final_deg", "lower"),
        ("RMS Error (deg)", "corrected_rms_deg", "lower"),
        ("Improvement (%)", "improvement_pct", "higher"),
        ("Val MSE", "best_val_mse", "lower"),
    ]

    for label, key, better in rows:
        mv = mlp_metrics[key]
        lv = lstm_metrics[key]
        if better == "lower":
            winner = "LSTM" if lv < mv else "MLP"
        else:
            winner = "LSTM" if lv > mv else "MLP"
        table.add_row(label, f"{mv:.4f}", f"{lv:.4f}", winner)

    console.print()
    console.print(table)

    # Save comparison report
    report = {
        "created_at": datetime.now(tz=timezone.utc).isoformat(),
        "dataset": args.data,
        "n_samples": int(len(ds.t)),
        "duration_s": float(ds.t[-1] - ds.t[0]),
        "baseline_final_deg": mlp_metrics["baseline_final_deg"],
        "models": {
            "mlp": mlp_metrics,
            "lstm": lstm_metrics,
        },
    }
    (outdir / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    console.print(f"\n[green]Report saved to {outdir}/comparison.json[/green]")


if __name__ == "__main__":
    main()
