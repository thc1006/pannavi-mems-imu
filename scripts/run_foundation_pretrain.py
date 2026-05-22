#!/usr/bin/env python
"""Pretrain IMU foundation model on EuRoC + TUM-VI GTSAM.

Uses Masked IMU Modeling (15% masking) to learn general IMU representations
from raw 6-dim (gyro + accel) sequences.

Usage:
    python scripts/run_foundation_pretrain.py \
        --outdir runs/pretrain_foundation \
        --epochs 50 --seq-len 100 --stride 50 \
        --batch-size 64 --lr 5e-4 --seed 42
"""

from __future__ import annotations

import argparse
import json
import time
from glob import glob
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from mems_ai_calibration.models.foundation import FoundationConfig, build_foundation
from mems_ai_calibration.pretrain import masked_imu_pretrain
from mems_ai_calibration.pretrain_data import IMUSequenceDataset


def main():
    parser = argparse.ArgumentParser(description="Pretrain IMU foundation model")
    parser.add_argument("--outdir", type=str, default="runs/pretrain_foundation")
    parser.add_argument("--data-dir", type=str, default="data",
                        help="Directory containing NPZ files")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--seq-len", type=int, default=100)
    parser.add_argument("--stride", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--mask-ratio", type=float, default=0.15)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    # Collect NPZ files
    data_dir = Path(args.data_dir)
    npz_paths = sorted(
        glob(str(data_dir / "euroc_*.npz"))
        + glob(str(data_dir / "tumvi_*_gtsam.npz"))
    )
    if not npz_paths:
        raise FileNotFoundError(f"No NPZ files found in {data_dir}")
    print(f"Found {len(npz_paths)} NPZ files:")
    for p in npz_paths:
        print(f"  {p}")

    # Build dataset
    dataset = IMUSequenceDataset(
        npz_paths, seq_len=args.seq_len, stride=args.stride, normalize=True,
    )
    print(f"Dataset: {len(dataset)} sequences of shape ({args.seq_len}, 6)")

    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=0, pin_memory=True,
    )

    # Build model
    cfg = FoundationConfig(
        input_dim=6,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        d_ff=0,  # 4 * d_model
        dropout=0.1,
        max_seq_len=1024,
        output_dim=3,
        use_cls_token=True,
    )
    model = build_foundation(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {n_params:,} parameters (d={args.d_model}, h={args.n_heads}, L={args.n_layers})")

    # Resolve device
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    print(f"Device: {device}")

    # Pretrain
    outdir = Path(args.outdir)
    t0 = time.time()
    result = masked_imu_pretrain(
        model, loader,
        epochs=args.epochs,
        lr=args.lr,
        mask_ratio=args.mask_ratio,
        warmup_epochs=args.warmup_epochs,
        gradient_clip=1.0,
        device=device,
        outdir=str(outdir),
        seed=args.seed,
    )
    elapsed = time.time() - t0

    # Save normalizer
    dataset.save_normalizer(outdir / "pretrain_normalizer.npz")

    # Save history
    result_json = {
        "best_loss": result["best_loss"],
        "final_loss": result["final_loss"],
        "epochs_trained": result["epochs_trained"],
        "elapsed_s": elapsed,
        "n_sequences": len(dataset),
        "n_files": len(npz_paths),
        "config": {
            "d_model": args.d_model,
            "n_heads": args.n_heads,
            "n_layers": args.n_layers,
            "seq_len": args.seq_len,
            "stride": args.stride,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "mask_ratio": args.mask_ratio,
            "epochs": args.epochs,
            "seed": args.seed,
        },
        "history": result["history"],
    }
    with open(outdir / "pretrain_history.json", "w") as f:
        json.dump(result_json, f, indent=2)

    print(f"\nPretraining complete in {elapsed:.1f}s")
    print(f"  Best loss: {result['best_loss']:.6f}")
    print(f"  Final loss: {result['final_loss']:.6f}")
    print(f"  Checkpoint: {outdir / 'pretrained.pt'}")
    print(f"  Normalizer: {outdir / 'pretrain_normalizer.npz'}")


if __name__ == "__main__":
    main()
