from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml
from rich.console import Console

from mems_ai_calibration.dataset import NpzDataset
from mems_ai_calibration.evaluation import EvalConfig, evaluate_drift
from mems_ai_calibration.manifest import write_manifest

console = Console()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    ds = NpzDataset.load(args.data)

    preprocess_cfg = cfg.get("preprocess", {})
    ec = EvalConfig(
        window=int(cfg["mlp"]["window"]),
        hidden=[int(x) for x in cfg["mlp"]["hidden"]],
        dropout=float(cfg["mlp"].get("dropout", 0.0)),
        device=str(cfg["eval"].get("device", cfg["train"].get("device", "auto"))),
        plot=bool(cfg["eval"].get("plot", True)),
        smooth=float(cfg["mlp"].get("smooth", 0.1)),
        model_type=str(cfg.get("model_type", "mlp")),
        seq_len=int(cfg.get("seq_len", 50)),
        lstm_hidden=int(cfg.get("lstm_hidden", 64)),
        lstm_layers=int(cfg.get("lstm_layers", 2)),
        # LSTM v2 architecture
        lstm_use_layer_norm=bool(cfg.get("lstm_use_layer_norm", False)),
        lstm_use_residual=bool(cfg.get("lstm_use_residual", False)),
        lstm_pooling=str(cfg.get("lstm_pooling", "last")),
        lstm_attention_dim=int(cfg.get("lstm_attention_dim", 64)),
        lstm_input_dropout=float(cfg.get("lstm_input_dropout", 0.0)),
        # TCN architecture
        tcn_num_channels=[int(x) for x in cfg.get("tcn_num_channels", [32, 64, 64, 128, 128])],
        tcn_kernel_size=int(cfg.get("tcn_kernel_size", 3)),
        tcn_causal=bool(cfg.get("tcn_causal", False)),
        tcn_pooling=str(cfg.get("tcn_pooling", "attention")),
        tcn_attention_dim=int(cfg.get("tcn_attention_dim", 64)),
        label_denoise=str(preprocess_cfg.get("label_denoise", "ema")),
        savgol_window=int(preprocess_cfg.get("savgol_window", 31)),
        savgol_polyorder=int(preprocess_cfg.get("savgol_polyorder", 3)),
        laplacian_levels=int(preprocess_cfg.get("laplacian_levels", 0)),
        laplacian_sigma=float(preprocess_cfg.get("laplacian_sigma", 2.0)),
        extra_features_path=str(preprocess_cfg.get("extra_features_path", "")),
        extra_features_key=str(preprocess_cfg.get("extra_features_key", "extra_features")),
        validate_dataset=bool(preprocess_cfg.get("validate_dataset", True)),
    )

    outdir = Path(args.outdir)
    normalizer = outdir / "normalizer.npz"
    if not normalizer.exists():
        normalizer = Path(args.ckpt).resolve().parent / "normalizer.npz"

    metrics = evaluate_drift(
        ds=ds,
        cfg=ec,
        ckpt=args.ckpt,
        normalizer=normalizer,
        outdir=outdir,
    )

    # Update manifest with eval metrics (if manifest exists from training)
    manifest_path = outdir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["results"].update(metrics)
        write_manifest(manifest, outdir)

    console.print(f"[green]Eval done[/green] -> {outdir}/metrics.json")
    console.print(metrics)


if __name__ == "__main__":
    main()
