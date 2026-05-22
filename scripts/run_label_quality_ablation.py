#!/usr/bin/env python
"""TUM-VI label quality ablation study.

Compares different label preparation methods on TUM-VI with MLP + LOSO CV.

Conditions:
    1. raw + no denoise
    2. raw + EMA (smooth=0.1)
    3. raw + Savitzky-Golay
    4. GTSAM + no denoise
    5. GTSAM + EMA (smooth=0.1)

Usage:
    python scripts/run_label_quality_ablation.py \
        --outdir runs/label_ablation --seed 42 --epochs 100
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from mems_ai_calibration.cross_validation import leave_one_room_out
from mems_ai_calibration.dataset import NpzDataset
from mems_ai_calibration.training import TrainConfig


def _load_rooms(pattern: str) -> dict[str, NpzDataset]:
    """Load TUM-VI rooms matching a glob pattern."""
    data_dir = Path("data")
    rooms = {}
    for p in sorted(data_dir.glob(pattern)):
        # Extract room number: tumvi_room3.npz → room3, tumvi_room3_gtsam.npz → room3
        stem = p.stem.replace("tumvi_", "").replace("_gtsam", "")
        rooms[stem] = NpzDataset.load(p)
    return rooms


CONDITIONS = [
    {"name": "raw_none", "pattern": "tumvi_room[0-9].npz", "label_denoise": "none", "smooth": 0.1},
    {"name": "raw_ema", "pattern": "tumvi_room[0-9].npz", "label_denoise": "ema", "smooth": 0.1},
    {"name": "raw_savgol", "pattern": "tumvi_room[0-9].npz", "label_denoise": "savgol", "smooth": 0.1},
    {"name": "gtsam_none", "pattern": "tumvi_room[0-9]_gtsam.npz", "label_denoise": "none", "smooth": 0.1},
    {"name": "gtsam_ema", "pattern": "tumvi_room[0-9]_gtsam.npz", "label_denoise": "ema", "smooth": 0.1},
]


def main():
    parser = argparse.ArgumentParser(description="Label quality ablation")
    parser.add_argument("--outdir", type=str, default="runs/label_ablation")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    all_results = []

    for cond in CONDITIONS:
        rooms = _load_rooms(cond["pattern"])
        if not rooms:
            print(f"Skipping {cond['name']}: no data files matching {cond['pattern']}")
            continue

        print(f"\n{'='*60}")
        print(f"Condition: {cond['name']} ({len(rooms)} rooms)")
        print(f"  pattern: {cond['pattern']}")
        print(f"  label_denoise: {cond['label_denoise']}")
        print(f"{'='*60}")

        cfg = TrainConfig(
            window=25,
            hidden=[64, 64],
            dropout=0.05,
            batch_size=512,
            lr=1e-3,
            epochs=args.epochs,
            val_split=0.2,
            device=args.device,
            model_type="mlp",
            smooth=cond["smooth"],
            label_denoise=cond["label_denoise"],
            early_stopping_patience=20,
            warmup_epochs=10,
        )

        cond_dir = outdir / cond["name"]
        t0 = time.time()
        result = leave_one_room_out(rooms, cfg, outdir=cond_dir, seed=args.seed)
        elapsed = time.time() - t0

        d = result.to_dict()
        d["condition"] = cond["name"]
        d["elapsed_s"] = elapsed

        with open(cond_dir / "cv_report.json", "w") as f:
            json.dump(d, f, indent=2)

        print(f"  global_improvement: {result.global_improvement_pct:.2f}%")
        print(f"  mean_final_error: {result.mean_final_error:.2f}°")
        print(f"  elapsed: {elapsed:.1f}s")

        all_results.append(d)

    # Summary
    summary_path = outdir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"{'Condition':20s} | {'global_imp':>10s} | {'mean_err':>10s} | {'time':>6s}")
    print("-" * 60)
    for r in all_results:
        print(f"{r['condition']:20s} | {r['global_improvement_pct']:9.2f}% | "
              f"{r['mean_final_error_deg']:9.2f}° | {r['elapsed_s']:5.0f}s")
    print(f"\nResults saved to {summary_path}")


if __name__ == "__main__":
    main()
