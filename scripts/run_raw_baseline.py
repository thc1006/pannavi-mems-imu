#!/usr/bin/env python3
"""Strategy A: Raw-label baseline — correct label config for all architectures.

Discovery: All N=17 paper experiments used gtsam_ema config, but label ablation
(WI-6) proved raw_none is +2.7pp better on TUM-VI. This script establishes the
correct baseline using raw labels + no denoising.

Experiment matrix (seed=42, temporal_split=True, 200 epochs):
  Group 1: TUM-VI raw labels + 18-dim windowed features × 4 models = 4
  Group 2: TUM-VI raw labels + 6-dim raw features × 4 models = 4
  Group 3: EuRoC + 18-dim windowed features, label_denoise=none × 4 models = 4
  Group 4: EuRoC + 6-dim raw features, label_denoise=none × 4 models = 4
  Total: 16 LOSO CV experiments

Usage:
    TORCHDYNAMO_DISABLE=1 python scripts/run_raw_baseline.py \
        --outdir runs/raw_baseline --seed 42

GPU: 3090 (local, 24GB)
Estimated: 3-4 hours
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from mems_ai_calibration.cross_validation import leave_one_room_out
from mems_ai_calibration.dataset import NpzDataset
from mems_ai_calibration.training import TrainConfig

# ── Model configs matching N=17 paper (unified baseline) ─────────────

MODEL_CONFIGS = {
    "mlp": {
        "window": 25,
        "hidden": [64, 64],
        "dropout": 0.2,
        "lr": 1e-3,
        "epochs": 200,
        "batch_size": 64,
    },
    "lstm": {
        "window": 25,
        "hidden": [64, 64],
        "dropout": 0.2,
        "lr": 1e-3,
        "epochs": 200,
        "batch_size": 64,
        "seq_len": 50,
        "lstm_hidden": 64,
        "lstm_layers": 2,
    },
    "tcn": {
        "window": 25,
        "hidden": [64, 64],
        "dropout": 0.2,
        "lr": 1e-3,
        "epochs": 200,
        "batch_size": 64,
        "seq_len": 50,
    },
    "transformer": {
        "window": 25,
        "hidden": [64, 64],
        "dropout": 0.2,
        "lr": 5e-4,
        "epochs": 200,
        "batch_size": 64,
        "seq_len": 50,
        "transformer_d_model": 128,
        "transformer_n_heads": 4,
        "transformer_n_layers": 4,
    },
}


def _load_euroc() -> dict[str, NpzDataset]:
    data_dir = Path("data")
    rooms = {}
    for p in sorted(data_dir.glob("euroc_V*.npz")):
        rooms[p.stem] = NpzDataset.load(p)
    return rooms


def _load_tumvi_raw() -> dict[str, NpzDataset]:
    """Load raw TUM-VI labels (NOT gtsam)."""
    data_dir = Path("data")
    rooms = {}
    for p in sorted(data_dir.glob("tumvi_room*.npz")):
        if "_gtsam" not in p.name:
            rooms[p.stem] = NpzDataset.load(p)
    return rooms


def _make_config(
    model_type: str,
    use_raw_features: bool,
    seed: int,
) -> TrainConfig:
    """Build TrainConfig matching paper, but with raw labels + no denoising."""
    base = MODEL_CONFIGS[model_type]

    kwargs = {
        "window": base["window"],
        "hidden": base["hidden"],
        "dropout": base["dropout"],
        "batch_size": base["batch_size"],
        "lr": base["lr"],
        "epochs": base["epochs"],
        "val_split": 0.2,
        "device": "auto",
        "model_type": model_type,
        "optimizer_type": "adamw",
        "weight_decay": 1e-4,
        "gradient_clip": 1.0,
        "use_scheduler": True,
        "warmup_epochs": 20,
        "early_stopping_patience": 20,
        # Strategy A: raw labels, no denoising
        "label_denoise": "none",
        "temporal_split": True,
        # Raw features config
        "use_raw_features": use_raw_features,
        "include_temp": False,  # 6-dim (matches foundation finetune config)
    }

    if model_type in ("lstm", "tcn", "transformer"):
        kwargs["seq_len"] = base.get("seq_len", 50)

    if model_type == "lstm":
        kwargs["lstm_hidden"] = base.get("lstm_hidden", 64)
        kwargs["lstm_layers"] = base.get("lstm_layers", 2)

    if model_type == "transformer":
        kwargs["transformer_d_model"] = base.get("transformer_d_model", 128)
        kwargs["transformer_n_heads"] = base.get("transformer_n_heads", 4)
        kwargs["transformer_n_layers"] = base.get("transformer_n_layers", 4)

    return TrainConfig(**kwargs)


def main():
    parser = argparse.ArgumentParser(description="Strategy A: Raw-label baseline")
    parser.add_argument("--outdir", type=str, default="runs/raw_baseline")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--models", type=str, nargs="+",
                        default=["mlp", "lstm", "tcn", "transformer"],
                        choices=["mlp", "lstm", "tcn", "transformer"])
    parser.add_argument("--datasets", type=str, nargs="+",
                        default=["euroc", "tumvi"],
                        choices=["euroc", "tumvi"])
    parser.add_argument("--features", type=str, nargs="+",
                        default=["windowed", "raw6d"],
                        choices=["windowed", "raw6d"])
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Load datasets
    datasets = {}
    if "euroc" in args.datasets:
        datasets["euroc"] = _load_euroc()
    if "tumvi" in args.datasets:
        datasets["tumvi"] = _load_tumvi_raw()

    all_results = []
    total_experiments = (
        len(args.models) * len(args.datasets) * len(args.features)
    )
    done = 0

    for ds_name, rooms in datasets.items():
        for feat_type in args.features:
            use_raw = feat_type == "raw6d"
            for model_type in args.models:
                cond_name = f"{model_type}_{feat_type}_{ds_name}"
                cond_dir = outdir / cond_name

                # Skip already-completed
                existing = cond_dir / "cv_report.json"
                if existing.exists():
                    with open(existing) as f:
                        d = json.load(f)
                    done += 1
                    print(f"\n[{done}/{total_experiments}] Skipping {cond_name} "
                          f"(done: global_imp={d['global_improvement_pct']:.2f}%)")
                    all_results.append(d)
                    continue

                cfg = _make_config(model_type, use_raw, args.seed)

                done += 1
                print(f"\n{'='*60}")
                print(f"[{done}/{total_experiments}] {cond_name}")
                print(f"  model={model_type} features={feat_type} "
                      f"dataset={ds_name} label_denoise=none")
                print(f"{'='*60}")

                t0 = time.time()
                result = leave_one_room_out(
                    rooms, cfg, outdir=cond_dir, seed=args.seed,
                )
                elapsed = time.time() - t0

                d = result.to_dict()
                d["condition"] = cond_name
                d["dataset"] = ds_name
                d["feature_type"] = feat_type
                d["model_type"] = model_type
                d["label_denoise"] = "none"
                d["label_source"] = "raw" if ds_name == "tumvi" else "euroc"
                d["elapsed_s"] = elapsed

                with open(cond_dir / "cv_report.json", "w") as f:
                    json.dump(d, f, indent=2)

                print(f"  global_improvement: {result.global_improvement_pct:.2f}%")
                print(f"  mean_improvement:   {result.mean_improvement:.2f}%")
                print(f"  elapsed: {elapsed:.1f}s")

                all_results.append(d)

    # Summary
    summary_path = outdir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'='*60}")
    print("SUMMARY — Strategy A: Raw-Label Baseline")
    print(f"{'='*60}")
    print(f"{'Condition':40s} | {'Global Imp':>10s} | {'Mean Imp':>10s}")
    print("-" * 70)
    for r in all_results:
        print(f"  {r['condition']:38s} | "
              f"{r['global_improvement_pct']:8.2f}% | "
              f"{r.get('mean_improvement', 0):8.2f}%")

    # Compare to paper N=17 reference values (gtsam_ema config)
    paper_ref = {
        "mlp_euroc": 92.90,
        "lstm_euroc": 93.96,
        "tcn_euroc": 94.96,
        "transformer_euroc": 92.09,
        "mlp_tumvi": 27.41,
        "lstm_tumvi": 12.44,
        "tcn_tumvi": 17.75,
        "transformer_tumvi": 15.97,
    }

    print(f"\n{'='*60}")
    print("COMPARISON vs Paper N=17 (gtsam_ema)")
    print(f"{'='*60}")
    print(f"{'Condition':40s} | {'Raw None':>10s} | {'Paper':>10s} | {'Delta':>10s}")
    print("-" * 80)
    for r in all_results:
        key = f"{r['model_type']}_{r['dataset']}"
        ref = paper_ref.get(key)
        if ref is not None:
            delta = r['global_improvement_pct'] - ref
            marker = "+" if delta > 0 else ""
            print(f"  {r['condition']:38s} | "
                  f"{r['global_improvement_pct']:8.2f}% | "
                  f"{ref:8.2f}% | {marker}{delta:8.2f}pp")

    print(f"\nResults saved to {summary_path}")


if __name__ == "__main__":
    main()
