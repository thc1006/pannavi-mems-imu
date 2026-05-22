#!/usr/bin/env python3
"""Train a model on multiple datasets simultaneously.

Usage:
    uv run python scripts/train_multi_dataset.py \
        --config configs/multi_euroc_tumvi.yaml \
        --outdir runs/multi_euroc_tumvi
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml
from rich.console import Console

from mems_ai_calibration.multi_dataset import DatasetSpec, MultiNpzDataset
from mems_ai_calibration.train_multi import train_multi_dataset
from mems_ai_calibration.training import TrainConfig

console = Console()


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-dataset training")
    parser.add_argument("--config", required=True, help="YAML config file")
    parser.add_argument("--outdir", required=True, help="Output directory")
    args = parser.parse_args()

    cfg_raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    outdir = Path(args.outdir)

    # Build DatasetSpec list
    ds_cfgs = cfg_raw.get("datasets", [])
    if not ds_cfgs:
        console.print("[red]ERROR: No datasets specified in config[/red]")
        return

    specs = []
    for d in ds_cfgs:
        p = Path(d["path"])
        if not p.exists():
            console.print(f"[yellow]WARNING: {p} not found, skipping {d['name']}[/yellow]")
            continue
        specs.append(
            DatasetSpec(
                name=d["name"],
                path=str(p),
                source=d.get("source", "custom"),
                weight=float(d.get("weight", 1.0)),
                extra_features_path=d.get("extra_features_path"),
                extra_features_key=str(d.get("extra_features_key", "extra_features")),
            )
        )

    if not specs:
        console.print("[red]ERROR: No valid datasets found[/red]")
        return

    console.print(f"[cyan]Loading {len(specs)} datasets...[/cyan]")

    mlp_cfg = cfg_raw.get("mlp", {})
    train_cfg = cfg_raw.get("train", {})
    preprocess_cfg = cfg_raw.get("preprocess", {})
    seed = int(cfg_raw.get("seed", 42))
    model_type = str(cfg_raw.get("model_type", "mlp"))
    seq_len = int(cfg_raw.get("seq_len", 50))
    use_cuda = str(train_cfg.get("device", "auto")) in ("auto", "cuda")

    multi_ds = MultiNpzDataset(
        specs=specs,
        window=int(mlp_cfg.get("window", 50)),
        smooth=float(mlp_cfg.get("smooth", 0.1)),
        label_denoise=str(preprocess_cfg.get("label_denoise", "ema")),
        savgol_window=int(preprocess_cfg.get("savgol_window", 31)),
        savgol_polyorder=int(preprocess_cfg.get("savgol_polyorder", 3)),
        laplacian_levels=int(preprocess_cfg.get("laplacian_levels", 0)),
        laplacian_sigma=float(preprocess_cfg.get("laplacian_sigma", 2.0)),
        seq_len=seq_len,
        model_type=model_type,
        validate=bool(preprocess_cfg.get("validate_dataset", True)),
    )

    console.print(f"[cyan]Total samples: {len(multi_ds)}[/cyan]")

    tc = TrainConfig(
        window=int(mlp_cfg.get("window", 50)),
        hidden=[int(x) for x in mlp_cfg.get("hidden", [64, 64])],
        dropout=float(mlp_cfg.get("dropout", 0.0)),
        batch_size=int(train_cfg["batch_size"]),
        lr=float(train_cfg["lr"]),
        epochs=int(train_cfg["epochs"]),
        val_split=float(train_cfg["val_split"]),
        device=str(train_cfg.get("device", "auto")),
        smooth=float(mlp_cfg.get("smooth", 0.1)),
        model_type=model_type,
        seq_len=seq_len,
        lstm_hidden=int(cfg_raw.get("lstm_hidden", 64)),
        lstm_layers=int(cfg_raw.get("lstm_layers", 2)),
        optimizer_type=str(train_cfg.get("optimizer_type", "adamw")),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
        gradient_clip=float(train_cfg.get("gradient_clip", 1.0)),
        use_scheduler=bool(train_cfg.get("use_scheduler", True)),
        warmup_epochs=int(train_cfg.get("warmup_epochs", 20)),
        scheduler_eta_min=float(train_cfg.get("scheduler_eta_min", 1e-5)),
        early_stopping_patience=int(train_cfg.get("early_stopping_patience", 10)),
        lstm_use_layer_norm=bool(cfg_raw.get("lstm_use_layer_norm", True)),
        lstm_use_residual=bool(cfg_raw.get("lstm_use_residual", True)),
        lstm_pooling=str(cfg_raw.get("lstm_pooling", "attention")),
        lstm_attention_dim=int(cfg_raw.get("lstm_attention_dim", 64)),
        lstm_input_dropout=float(cfg_raw.get("lstm_input_dropout", 0.0)),
        loss_fn=str(train_cfg.get("loss_fn", "mse")),
        huber_delta=float(train_cfg.get("huber_delta", 1.0)),
        physics_loss=str(train_cfg.get("physics_loss", "none")),
        physics_loss_weight=float(train_cfg.get("physics_loss_weight", 0.0)),
        pinn_smooth_weight=float(train_cfg.get("pinn_smooth_weight", 0.0)),
        pinn_warmup_epochs=int(train_cfg.get("pinn_warmup_epochs", 0)),
        pinn_dt=float(train_cfg.get("pinn_dt", 0.0)),
        temporal_split=bool(train_cfg.get("temporal_split", False)),
        tcn_num_channels=[int(x) for x in cfg_raw.get("tcn_num_channels", [32, 64, 64, 128, 128])],
        tcn_kernel_size=int(cfg_raw.get("tcn_kernel_size", 3)),
        tcn_causal=bool(cfg_raw.get("tcn_causal", False)),
        tcn_pooling=str(cfg_raw.get("tcn_pooling", "attention")),
        tcn_attention_dim=int(cfg_raw.get("tcn_attention_dim", 64)),
        label_denoise=str(preprocess_cfg.get("label_denoise", "ema")),
        savgol_window=int(preprocess_cfg.get("savgol_window", 31)),
        savgol_polyorder=int(preprocess_cfg.get("savgol_polyorder", 3)),
        laplacian_levels=int(preprocess_cfg.get("laplacian_levels", 0)),
        laplacian_sigma=float(preprocess_cfg.get("laplacian_sigma", 2.0)),
        validate_dataset=bool(preprocess_cfg.get("validate_dataset", True)),
        use_tf32=bool(train_cfg.get("use_tf32", True)),
        matmul_precision=str(train_cfg.get("matmul_precision", "high")),
        cudnn_benchmark=bool(train_cfg.get("cudnn_benchmark", False)),
        num_workers=int(train_cfg.get("num_workers", -1)),
        pin_memory=bool(train_cfg.get("pin_memory", use_cuda)),
        prefetch_factor=int(train_cfg.get("prefetch_factor", 0)),
        persistent_workers=bool(train_cfg.get("persistent_workers", True)),
        enable_tensorboard=bool(train_cfg.get("enable_tensorboard", False)),
        log_every_n_batches=int(train_cfg.get("log_every_n_batches", 50)),
        compile_model=bool(train_cfg.get("compile_model", False)),
        compile_mode=str(train_cfg.get("compile_mode", "reduce-overhead")),
        use_amp=bool(train_cfg.get("use_amp", True)),
        oom_retry=bool(train_cfg.get("oom_retry", True)),
        min_batch_size=int(train_cfg.get("min_batch_size", 64)),
        ood_calibration_batch_size=int(train_cfg.get("ood_calibration_batch_size", 512)),
        ood_inference_batch_size=int(train_cfg.get("ood_inference_batch_size", 512)),
    )

    report = train_multi_dataset(multi_ds, tc, outdir, seed=seed)

    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "train_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    console.print(f"[green]Training done[/green] -> {outdir}/model.pt")
    console.print(report)


if __name__ == "__main__":
    main()
