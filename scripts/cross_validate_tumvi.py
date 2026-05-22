#!/usr/bin/env python3
"""Run Leave-One-Room-Out cross-validation on TUM-VI GTSAM data.

Usage:
    # MLP cross-validation
    uv run python scripts/cross_validate_tumvi.py \
        --config configs/tumvi_mlp_gtsam.yaml \
        --outdir runs/cv_tumvi_mlp

    # LSTM cross-validation
    uv run python scripts/cross_validate_tumvi.py \
        --config configs/tumvi_lstm_gtsam.yaml \
        --outdir runs/cv_tumvi_lstm

    # Custom room subset
    uv run python scripts/cross_validate_tumvi.py \
        --config configs/tumvi_mlp_gtsam.yaml \
        --rooms room1 room2 room3 \
        --outdir runs/cv_tumvi_mlp_3rooms
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from mems_ai_calibration.cross_validation import leave_one_room_out
from mems_ai_calibration.dataset import NpzDataset
from mems_ai_calibration.reporting import summarize_folds
from mems_ai_calibration.training import TrainConfig

ALL_ROOMS = ["room1", "room2", "room3", "room4", "room5", "room6"]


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
    parser = argparse.ArgumentParser(description="LOSO cross-validation on TUM-VI")
    parser.add_argument("--config", required=True, help="YAML config file")
    parser.add_argument("--outdir", required=True, help="Output directory")
    parser.add_argument(
        "--rooms", nargs="+", default=None,
        help=f"Room names to use (default: all {len(ALL_ROOMS)})",
    )
    parser.add_argument(
        "--data-dir", default="data",
        help="Directory containing tumvi_roomN_gtsam.npz files",
    )
    args = parser.parse_args()

    cfg_raw = load_config(args.config)
    rooms = args.rooms or ALL_ROOMS
    data_dir = Path(args.data_dir)
    outdir = Path(args.outdir)

    # Load GTSAM-smoothed datasets
    room_datasets: dict[str, NpzDataset] = {}
    for room in rooms:
        path = data_dir / f"tumvi_{room}_gtsam.npz"
        if not path.exists():
            print(f"WARNING: {path} not found, skipping {room}")
            continue
        ds = NpzDataset.load(path)
        room_datasets[room] = ds
        duration = ds.t[-1] - ds.t[0]
        print(f"Loaded {room}: {len(ds.t)} samples, {duration:.1f}s")

    if len(room_datasets) < 2:
        print("ERROR: Need at least 2 rooms for cross-validation")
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
        smooth=float(mlp_cfg.get("smooth", 0.01)),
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
        cudnn_benchmark=_as_bool(train_cfg.get("cudnn_benchmark"), default=False),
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
        # Compiler
        compile_model=_as_bool(train_cfg.get("compile_model"), default=False),
        compile_mode=str(train_cfg.get("compile_mode", "reduce-overhead")),
        use_amp=_as_bool(train_cfg.get("use_amp"), default=True),
        oom_retry=_as_bool(train_cfg.get("oom_retry"), default=True),
        min_batch_size=int(train_cfg.get("min_batch_size", 64)),
    )

    print(f"\nModel: {tc.model_type.upper()}")
    print(f"Rooms: {sorted(room_datasets.keys())}")
    print(f"Folds: {len(room_datasets)} (LOSO)")

    # Run CV
    result = leave_one_room_out(
        room_datasets=room_datasets,
        cfg=tc,
        outdir=outdir,
        seed=seed,
    )

    # Save report
    report = result.to_dict()
    report["config"] = cfg_raw
    if "room1" in room_datasets:
        report["room2_6_summary"] = summarize_folds(report["folds"], exclude_rooms=["room1"])
    report_path = outdir / "cv_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nReport saved to {report_path}")


if __name__ == "__main__":
    main()
