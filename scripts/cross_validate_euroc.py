#!/usr/bin/env python3
"""Run Leave-One-Sequence-Out cross-validation on EuRoC MAV data.

Usage:
    # MLP cross-validation
    uv run python scripts/cross_validate_euroc.py \
        --config configs/euroc_mlp.yaml \
        --outdir runs/cv_euroc_mlp

    # LSTM cross-validation
    uv run python scripts/cross_validate_euroc.py \
        --config configs/euroc_lstm.yaml \
        --outdir runs/cv_euroc_lstm

    # Custom sequence subset
    uv run python scripts/cross_validate_euroc.py \
        --config configs/euroc_mlp.yaml \
        --sequences V1_02 V1_03 V2_01 \
        --outdir runs/cv_euroc_mlp_3seqs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from mems_ai_calibration.cross_validation import leave_one_room_out
from mems_ai_calibration.dataset import NpzDataset
from mems_ai_calibration.training import TrainConfig

ALL_SEQUENCES = ["V1_02", "V1_03", "V2_01", "V2_02", "V2_03"]


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _as_bool(value: object, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.lower() in {"1", "true", "yes", "on"}
    return bool(value)


def main() -> None:
    parser = argparse.ArgumentParser(description="LOSO cross-validation on EuRoC MAV")
    parser.add_argument("--config", required=True, help="YAML config file")
    parser.add_argument("--outdir", required=True, help="Output directory")
    parser.add_argument(
        "--sequences", nargs="+", default=None,
        help=f"Sequence names to use (default: all {len(ALL_SEQUENCES)})",
    )
    parser.add_argument(
        "--data-dir", default="data",
        help="Directory containing euroc_*.npz files",
    )
    args = parser.parse_args()

    cfg_raw = load_config(args.config)
    sequences = args.sequences or ALL_SEQUENCES
    data_dir = Path(args.data_dir)
    outdir = Path(args.outdir)

    # Load EuRoC datasets
    seq_datasets: dict[str, NpzDataset] = {}
    for seq in sequences:
        path = data_dir / f"euroc_{seq}.npz"
        if not path.exists():
            print(f"WARNING: {path} not found, skipping {seq}")
            continue
        ds = NpzDataset.load(path)
        seq_datasets[seq] = ds
        duration = ds.t[-1] - ds.t[0]
        print(f"Loaded {seq}: {len(ds.t)} samples, {duration:.1f}s")

    if len(seq_datasets) < 2:
        print("ERROR: Need at least 2 sequences for cross-validation")
        return

    # Build TrainConfig from YAML
    mlp_cfg = cfg_raw.get("mlp", {})
    train_cfg = cfg_raw.get("train", {})
    seed = int(cfg_raw.get("seed", 42))
    use_cuda = str(train_cfg.get("device", "auto")) in ("auto", "cuda")

    tc = TrainConfig(
        window=int(mlp_cfg.get("window", 50)),
        hidden=[int(x) for x in mlp_cfg.get("hidden", [64, 64])],
        dropout=float(mlp_cfg.get("dropout", 0.05)),
        batch_size=int(train_cfg.get("batch_size", 512)),
        lr=float(train_cfg.get("lr", 0.001)),
        epochs=int(train_cfg.get("epochs", 20)),
        val_split=float(train_cfg.get("val_split", 0.2)),
        device=str(train_cfg.get("device", "auto")),
        smooth=float(mlp_cfg.get("smooth", 0.1)),
        model_type=str(cfg_raw.get("model_type", "mlp")),
        seq_len=int(cfg_raw.get("seq_len", 50)),
        lstm_hidden=int(cfg_raw.get("lstm_hidden", 64)),
        lstm_layers=int(cfg_raw.get("lstm_layers", 2)),
        # v2 training enhancements
        optimizer_type=str(train_cfg.get("optimizer_type", "adamw")),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
        gradient_clip=float(train_cfg.get("gradient_clip", 1.0)),
        use_scheduler=bool(train_cfg.get("use_scheduler", True)),
        warmup_epochs=int(train_cfg.get("warmup_epochs", 20)),
        scheduler_eta_min=float(train_cfg.get("scheduler_eta_min", 1e-5)),
        early_stopping_patience=int(train_cfg.get("early_stopping_patience", 10)),
        # LSTM v2 architecture
        lstm_use_layer_norm=bool(cfg_raw.get("lstm_use_layer_norm", True)),
        lstm_use_residual=bool(cfg_raw.get("lstm_use_residual", True)),
        lstm_pooling=str(cfg_raw.get("lstm_pooling", "attention")),
        lstm_attention_dim=int(cfg_raw.get("lstm_attention_dim", 64)),
        lstm_input_dropout=float(cfg_raw.get("lstm_input_dropout", 0.0)),
        # Loss function
        loss_fn=str(train_cfg.get("loss_fn", "mse")),
        huber_delta=float(train_cfg.get("huber_delta", 1.0)),
        physics_loss=str(train_cfg.get("physics_loss", "none")),
        physics_loss_weight=float(train_cfg.get("physics_loss_weight", 0.0)),
        pinn_smooth_weight=float(train_cfg.get("pinn_smooth_weight", 0.0)),
        pinn_warmup_epochs=int(train_cfg.get("pinn_warmup_epochs", 0)),
        pinn_dt=float(train_cfg.get("pinn_dt", 0.0)),
        temporal_split=bool(train_cfg.get("temporal_split", False)),
        # TCN architecture
        tcn_num_channels=[int(x) for x in cfg_raw.get("tcn_num_channels", [32, 64, 64, 128, 128])],
        tcn_kernel_size=int(cfg_raw.get("tcn_kernel_size", 3)),
        tcn_causal=bool(cfg_raw.get("tcn_causal", False)),
        tcn_pooling=str(cfg_raw.get("tcn_pooling", "attention")),
        tcn_attention_dim=int(cfg_raw.get("tcn_attention_dim", 64)),
        # DataLoader
        num_workers=int(train_cfg.get("num_workers", -1)),
        pin_memory=_as_bool(train_cfg.get("pin_memory"), default=use_cuda),
        prefetch_factor=int(train_cfg.get("prefetch_factor", 0)),
        persistent_workers=_as_bool(
            train_cfg.get("persistent_workers"),
            default=int(train_cfg.get("num_workers", -1)) != 0,
        ),
        # GPU performance
        use_tf32=_as_bool(train_cfg.get("use_tf32"), default=True),
        matmul_precision=str(train_cfg.get("matmul_precision", "high")),
        cudnn_benchmark=_as_bool(train_cfg.get("cudnn_benchmark"), default=True),
        # OOD safety gating
        enable_ood_gate=_as_bool(train_cfg.get("enable_ood_gate"), default=False),
        enable_low_drift_fallback=_as_bool(
            train_cfg.get("enable_low_drift_fallback"),
            default=_as_bool(train_cfg.get("enable_ood_gate"), default=False),
        ),
        ood_mc_samples=int(train_cfg.get("ood_mc_samples", 20)),
        ood_percentile=float(train_cfg.get("ood_percentile", 95.0)),
        ood_grace_period_s=float(train_cfg.get("ood_grace_period_s", 1.0)),
        ood_calibration_max_samples=int(train_cfg.get("ood_calibration_max_samples", 20000)),
        ood_low_drift_baseline_deg=float(train_cfg.get("ood_low_drift_baseline_deg", 10.0)),
        ood_calibration_batch_size=int(train_cfg.get("ood_calibration_batch_size", 512)),
        ood_inference_batch_size=int(train_cfg.get("ood_inference_batch_size", 512)),
        # Structured logging
        enable_tensorboard=_as_bool(train_cfg.get("enable_tensorboard"), default=False),
        log_every_n_batches=int(train_cfg.get("log_every_n_batches", 50)),
        # Compiler
        compile_model=_as_bool(train_cfg.get("compile_model"), default=False),
        compile_mode=str(train_cfg.get("compile_mode", "reduce-overhead")),
        use_amp=_as_bool(train_cfg.get("use_amp"), default=True),
        oom_retry=_as_bool(train_cfg.get("oom_retry"), default=True),
        min_batch_size=int(train_cfg.get("min_batch_size", 64)),
    )

    print(f"\nModel: {tc.model_type.upper()}")
    print(f"Sequences: {sorted(seq_datasets.keys())}")
    print(f"Folds: {len(seq_datasets)} (LOSO)")

    # Run CV (leave_one_room_out works for any dict[str, NpzDataset])
    result = leave_one_room_out(
        room_datasets=seq_datasets,
        cfg=tc,
        outdir=outdir,
        seed=seed,
    )

    # Save report
    report = result.to_dict()
    report["config"] = cfg_raw
    report_path = outdir / "cv_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nReport saved to {report_path}")


if __name__ == "__main__":
    main()
