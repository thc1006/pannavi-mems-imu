from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import yaml
from rich.console import Console

from mems_ai_calibration.dataset import NpzDataset
from mems_ai_calibration.manifest import build_manifest, write_manifest
from mems_ai_calibration.training import TrainConfig, train_mlp_bias_predictor

console = Console()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    ds = NpzDataset.load(args.data)

    train_cfg = cfg.get("train", {})
    preprocess_cfg = cfg.get("preprocess", {})
    use_cuda = str(train_cfg.get("device", "auto")) in ("auto", "cuda")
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
        physics_loss=str(train_cfg.get("physics_loss", "none")),
        physics_loss_weight=float(train_cfg.get("physics_loss_weight", 0.0)),
        pinn_smooth_weight=float(train_cfg.get("pinn_smooth_weight", 0.0)),
        pinn_warmup_epochs=int(train_cfg.get("pinn_warmup_epochs", 0)),
        pinn_dt=float(train_cfg.get("pinn_dt", 0.0)),
        temporal_split=bool(train_cfg.get("temporal_split", False)),
        # Preprocessing
        label_denoise=str(preprocess_cfg.get("label_denoise", "ema")),
        savgol_window=int(preprocess_cfg.get("savgol_window", 31)),
        savgol_polyorder=int(preprocess_cfg.get("savgol_polyorder", 3)),
        laplacian_levels=int(preprocess_cfg.get("laplacian_levels", 0)),
        laplacian_sigma=float(preprocess_cfg.get("laplacian_sigma", 2.0)),
        extra_features_path=str(preprocess_cfg.get("extra_features_path", "")),
        extra_features_key=str(preprocess_cfg.get("extra_features_key", "extra_features")),
        validate_dataset=bool(preprocess_cfg.get("validate_dataset", True)),
        # TCN architecture
        tcn_num_channels=[int(x) for x in cfg.get("tcn_num_channels", [32, 64, 64, 128, 128])],
        tcn_kernel_size=int(cfg.get("tcn_kernel_size", 3)),
        tcn_causal=bool(cfg.get("tcn_causal", False)),
        tcn_pooling=str(cfg.get("tcn_pooling", "attention")),
        tcn_attention_dim=int(cfg.get("tcn_attention_dim", 64)),
        # GPU performance
        use_tf32=bool(train_cfg.get("use_tf32", True)),
        matmul_precision=str(train_cfg.get("matmul_precision", "high")),
        cudnn_benchmark=bool(train_cfg.get("cudnn_benchmark", False)),
        # DataLoader
        num_workers=int(train_cfg.get("num_workers", -1)),
        pin_memory=bool(train_cfg.get("pin_memory", use_cuda)),
        prefetch_factor=int(train_cfg.get("prefetch_factor", 0)),
        persistent_workers=bool(train_cfg.get("persistent_workers", True)),
        # Structured logging
        enable_tensorboard=bool(train_cfg.get("enable_tensorboard", False)),
        log_every_n_batches=int(train_cfg.get("log_every_n_batches", 50)),
        # Compiler
        compile_model=bool(train_cfg.get("compile_model", False)),
        compile_mode=str(train_cfg.get("compile_mode", "reduce-overhead")),
        use_amp=bool(train_cfg.get("use_amp", True)),
        oom_retry=bool(train_cfg.get("oom_retry", True)),
        min_batch_size=int(train_cfg.get("min_batch_size", 64)),
        ood_calibration_batch_size=int(train_cfg.get("ood_calibration_batch_size", 512)),
        ood_inference_batch_size=int(train_cfg.get("ood_inference_batch_size", 512)),
    )

    seed = int(cfg.get("seed", 123))
    outdir = Path(args.outdir)
    report = train_mlp_bias_predictor(ds=ds, cfg=tc, outdir=outdir, seed=seed)
    outdir.mkdir(parents=True, exist_ok=True)
    report_path = outdir / "train_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Snapshot config + manifest for reproducibility
    shutil.copy2(args.config, outdir / "config.yaml")
    run_id = outdir.name
    manifest = build_manifest(
        run_id=run_id,
        seed=seed,
        config=cfg,
        data_path=args.data,
        train_report=report,
    )
    write_manifest(manifest, outdir)

    console.print(f"[green]Training done[/green] -> {outdir}/model.pt")
    console.print(report)


if __name__ == "__main__":
    main()
