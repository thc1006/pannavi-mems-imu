#!/usr/bin/env python
"""P3-B: Evaluate gravity-alignment self-supervised loss on real data.

Sweeps gravity_loss_weight on EuRoC (5-fold LOSO) and TUM-VI GTSAM (6-fold LOSO).
Includes a no-gravity baseline for direct comparison.

Usage:
    TORCHDYNAMO_DISABLE=1 python scripts/run_gravity_eval.py \
        --outdir runs/gravity_eval --seed 42

GPU: 3090 (local, 24GB)
Estimated: 2-4 hours
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from mems_ai_calibration.cross_validation import leave_one_room_out
from mems_ai_calibration.dataset import NpzDataset
from mems_ai_calibration.training import TrainConfig


def _load_euroc() -> dict[str, NpzDataset]:
    data_dir = Path("data")
    rooms = {}
    for p in sorted(data_dir.glob("euroc_V*.npz")):
        rooms[p.stem] = NpzDataset.load(p)
    return rooms


def _load_tumvi_gtsam() -> dict[str, NpzDataset]:
    data_dir = Path("data")
    rooms = {}
    for p in sorted(data_dir.glob("tumvi_room*_gtsam.npz")):
        rooms[p.stem.replace("_gtsam", "")] = NpzDataset.load(p)
    return rooms


def main():
    parser = argparse.ArgumentParser(description="P3-B: Gravity loss evaluation")
    parser.add_argument("--outdir", type=str, default="runs/gravity_eval")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--model-type", type=str, default="tcn",
                        choices=["tcn", "lstm", "transformer"])
    parser.add_argument("--dataset", type=str, default="both",
                        choices=["euroc", "tumvi", "both"])
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Gravity loss weight sweep + baseline (no gravity)
    gravity_weights = [0.0, 0.01, 0.1, 0.5, 1.0]

    # Base config matching paper unified baseline
    base_cfg = dict(
        window=25,
        hidden=[64, 64],
        dropout=0.1,
        batch_size=64,
        lr=1e-3,
        epochs=args.epochs,
        val_split=0.2,
        device="auto",
        model_type=args.model_type,
        seq_len=50,
        temporal_split=True,
        early_stopping_patience=20,
        warmup_epochs=10,
        label_denoise="ema",
    )

    datasets = {}
    if args.dataset in ("euroc", "both"):
        datasets["euroc"] = _load_euroc()
    if args.dataset in ("tumvi", "both"):
        datasets["tumvi"] = _load_tumvi_gtsam()

    all_results = []

    for ds_name, rooms in datasets.items():
        print(f"\nDataset: {ds_name} ({len(rooms)} rooms)")
        for gw in gravity_weights:
            cond_name = f"{args.model_type}_gw{gw}"
            cond_dir = outdir / f"{cond_name}_{ds_name}"

            # Skip already-completed
            existing = cond_dir / "cv_report.json"
            if existing.exists():
                with open(existing) as f:
                    d = json.load(f)
                print(f"\nSkipping {cond_name}_{ds_name} (done: "
                      f"global_imp={d['global_improvement_pct']:.2f}%)")
                all_results.append(d)
                continue

            if gw == 0.0:
                # Baseline: no gravity loss
                cfg = TrainConfig(
                    **base_cfg,
                    physics_loss="none",
                    physics_loss_weight=0.0,
                    gravity_loss_weight=0.0,
                )
            else:
                cfg = TrainConfig(
                    **base_cfg,
                    physics_loss="gravity",
                    physics_loss_weight=1.0,  # pass validation (gravity uses its own weight)
                    gravity_loss_weight=gw,
                    gravity_static_threshold=0.5,
                    gravity_window_len=20,
                    shuffle_train=False,
                )

            print(f"\n{'='*60}")
            print(f"Condition: {cond_name} | Dataset: {ds_name} | gravity_weight={gw}")
            print(f"{'='*60}")

            t0 = time.time()
            result = leave_one_room_out(rooms, cfg, outdir=cond_dir, seed=args.seed)
            elapsed = time.time() - t0

            d = result.to_dict()
            d["condition"] = cond_name
            d["dataset"] = ds_name
            d["gravity_loss_weight"] = gw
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
    print("SUMMARY — Gravity Loss Sweep")
    print(f"{'='*60}")
    print(f"{'Condition':30s} | {'Dataset':8s} | {'GW':6s} | {'Global Imp':>10s}")
    print("-" * 70)
    for r in all_results:
        gw = r.get("gravity_loss_weight", "?")
        print(f"  {r['condition']:28s} | {r['dataset']:8s} | {gw:6} | "
              f"{r['global_improvement_pct']:8.2f}%")
    print(f"\nResults saved to {summary_path}")


if __name__ == "__main__":
    main()
