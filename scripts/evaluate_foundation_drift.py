#!/usr/bin/env python3
"""Evaluate foundation model (LoRA fine-tuned) on drift reduction.

Usage:
    uv run python scripts/evaluate_foundation_drift.py \
        --config config/foundation.yaml \
        --data data/euroc_V1_02.npz \
        --ckpt runs/finetune_euroc/model.pt \
        --outdir runs/eval_foundation_euroc
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from rich.console import Console

from mems_ai_calibration.dataset import NpzDataset
from mems_ai_calibration.evaluation import EvalConfig, evaluate_foundation_drift
from mems_ai_calibration.manifest import write_manifest

console = Console()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/foundation_eval.yaml", help="Foundation model config YAML")
    ap.add_argument("--data", "--dataset", dest="data", required=True, help="Path to .npz dataset")
    ap.add_argument("--ckpt", "--pretrained", dest="ckpt", required=True, help="Path to fine-tuned model.pt")
    ap.add_argument("--outdir", required=True, help="Output directory")
    ap.add_argument("--normalizer", help="Path to normalizer (.npz)")
    ap.add_argument("--device", help="Device override (e.g. cuda:0)")
    # Optional training-style args for sweep compatibility (unused by eval)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--seq-len", type=int)
    ap.add_argument("--d-model", type=int)
    ap.add_argument("--n-heads", type=int)
    ap.add_argument("--n-layers", type=int)
    ap.add_argument("--num-workers", type=int)
    ap.add_argument("--pin-memory", nargs="?", const="true")
    ap.add_argument("--prefetch-factor", type=int)
    ap.add_argument("--persistent-workers", nargs="?", const="true")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    ds = NpzDataset.load(args.data)

    # Extract foundation model config
    foundation_cfg = cfg.get("foundation", {})
    seq_len = int(foundation_cfg.get("seq_len", 200))
    d_model = int(foundation_cfg.get("d_model", 128))
    n_heads = int(foundation_cfg.get("n_heads", 4))
    n_layers = int(foundation_cfg.get("n_layers", 4))
    dropout = float(foundation_cfg.get("dropout", 0.1))

    eval_cfg = cfg.get("eval", {})
    device = str(eval_cfg.get("device", cfg.get("train", {}).get("device", "auto")))
    if args.device:
        device = args.device
    plot = bool(eval_cfg.get("plot", True))

    outdir = Path(args.outdir)
    normalizer = Path(args.normalizer) if args.normalizer else outdir / "normalizer.npz"
    if not normalizer.exists():
        normalizer.parent.mkdir(parents=True, exist_ok=True)
        np.savez(normalizer, mu=np.zeros(6), sigma=np.ones(6))

    eval_config = EvalConfig(
        window=seq_len,
        hidden=[d_model],
        dropout=dropout,
        device=device,
        plot=plot,
        model_type="foundation",
        foundation_d_model=d_model,
        foundation_n_heads=n_heads,
        foundation_n_layers=n_layers,
    )

    console.print(f"[cyan]Evaluating foundation model on {args.data}[/cyan]")
    console.print(f"[cyan]Checkpoint: {args.ckpt}[/cyan]")
    console.print(f"[cyan]seq_len={seq_len}, d_model={d_model}, n_heads={n_heads}, n_layers={n_layers}[/cyan]")

    metrics = evaluate_foundation_drift(
        ds=ds,
        cfg=eval_config,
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
