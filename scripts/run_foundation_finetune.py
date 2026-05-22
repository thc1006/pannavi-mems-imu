#!/usr/bin/env python
"""Three-way comparison: scratch / pretrained+LoRA / pretrained+full finetune.

Evaluates on EuRoC (5-fold LOSO) and TUM-VI GTSAM (6-fold LOSO).

Usage:
    python scripts/run_foundation_finetune.py \
        --pretrained runs/pretrain_foundation/pretrained.pt \
        --outdir runs/foundation_finetune \
        --epochs 100 --seed 42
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
    """Load EuRoC sequences as LOSO rooms."""
    data_dir = Path("data")
    rooms = {}
    for p in sorted(data_dir.glob("euroc_V*.npz")):
        name = p.stem  # e.g. "euroc_V1_02"
        rooms[name] = NpzDataset.load(p)
    return rooms


def _load_tumvi() -> dict[str, NpzDataset]:
    """Load TUM-VI GTSAM sequences as LOSO rooms."""
    data_dir = Path("data")
    rooms = {}
    for p in sorted(data_dir.glob("tumvi_room*_gtsam.npz")):
        name = p.stem.replace("_gtsam", "")  # e.g. "tumvi_room1"
        rooms[name] = NpzDataset.load(p)
    return rooms


def _run_condition(
    name: str,
    rooms: dict[str, NpzDataset],
    dataset_name: str,
    cfg: TrainConfig,
    outdir: Path,
    seed: int,
) -> dict:
    """Run one condition and return CV result dict."""
    cond_dir = outdir / f"{name}_{dataset_name}"
    print(f"\n{'='*60}")
    print(f"Condition: {name} | Dataset: {dataset_name}")
    print(f"{'='*60}")

    t0 = time.time()
    result = leave_one_room_out(rooms, cfg, outdir=cond_dir, seed=seed)
    elapsed = time.time() - t0

    d = result.to_dict()
    d["condition"] = name
    d["dataset"] = dataset_name
    d["elapsed_s"] = elapsed

    # Save per-condition report
    with open(cond_dir / "cv_report.json", "w") as f:
        json.dump(d, f, indent=2)

    print(f"  global_improvement: {result.global_improvement_pct:.2f}%")
    print(f"  elapsed: {elapsed:.1f}s")

    return d


def main():
    parser = argparse.ArgumentParser(description="Foundation model fine-tune comparison")
    parser.add_argument("--pretrained", type=str, required=True,
                        help="Path to pretrained.pt checkpoint")
    parser.add_argument("--outdir", type=str, default="runs/foundation_finetune")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=50)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset", type=str, default="both",
                        choices=["euroc", "tumvi", "both"])
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    base_cfg = dict(
        window=1,
        hidden=[64, 64],
        dropout=0.1,
        batch_size=args.batch_size,
        lr=args.lr,
        epochs=args.epochs,
        val_split=0.2,
        device="auto",
        model_type="transformer",
        seq_len=args.seq_len,
        use_raw_features=True,
        include_temp=False,
        transformer_d_model=args.d_model,
        transformer_n_heads=args.n_heads,
        transformer_n_layers=args.n_layers,
        early_stopping_patience=20,
        warmup_epochs=10,
    )

    conditions = {
        "scratch": TrainConfig(**base_cfg),
        "pretrained_lora": TrainConfig(
            **base_cfg,
            pretrained_ckpt=args.pretrained,
            use_lora=True,
            lora_rank=4,
            lora_alpha=8.0,
            lora_target_modules=["head", "input_proj"],
        ),
        "pretrained_full": TrainConfig(
            **base_cfg,
            pretrained_ckpt=args.pretrained,
        ),
    }

    datasets = {}
    if args.dataset in ("euroc", "both"):
        datasets["euroc"] = _load_euroc()
    if args.dataset in ("tumvi", "both"):
        datasets["tumvi"] = _load_tumvi()

    all_results = []
    for ds_name, rooms in datasets.items():
        print(f"\nDataset: {ds_name} ({len(rooms)} rooms)")
        for cond_name, cfg in conditions.items():
            # Skip already-completed conditions
            existing = outdir / f"{cond_name}_{ds_name}" / "cv_report.json"
            if existing.exists():
                with open(existing) as f:
                    d = json.load(f)
                print(f"\nSkipping {cond_name}_{ds_name} (already done: "
                      f"global_imp={d['global_improvement_pct']:.2f}%)")
                all_results.append(d)
                continue
            d = _run_condition(cond_name, rooms, ds_name, cfg, outdir, args.seed)
            all_results.append(d)

    # Summary
    summary_path = outdir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    for r in all_results:
        print(f"  {r['condition']:20s} | {r['dataset']:8s} | "
              f"global_imp={r['global_improvement_pct']:6.2f}% | "
              f"{r['elapsed_s']:.0f}s")
    print(f"\nResults saved to {summary_path}")


if __name__ == "__main__":
    main()
