#!/usr/bin/env python3
"""Pretrain IMU foundation model with Masked IMU Modeling.

Usage:
    uv run python scripts/pretrain_foundation.py \
        --data-dir data \
        --outdir runs/pretrain_foundation \
        --epochs 50
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from rich.console import Console
from torch.utils.data import DataLoader, TensorDataset

from mems_ai_calibration.dataset import NpzDataset
from mems_ai_calibration.dataloaders import build_dataloader
from mems_ai_calibration.models.foundation import FoundationConfig, build_foundation
from mems_ai_calibration.pretrain import masked_imu_pretrain
from mems_ai_calibration.training import configure_torch_for_device, select_device

console = Console()

def _parse_optional_bool(value: str | None) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    lowered = value.lower()
    if lowered in {"1", "true", "yes", "y"}:
        return True
    if lowered in {"0", "false", "no", "n"}:
        return False
    raise ValueError(f"Invalid boolean value: {value}")


def _load_raw_sequences(
    data_dir: Path, seq_len: int = 200, pattern: str = "*.npz",
) -> np.ndarray:
    """Load raw 6-dim IMU sequences from all .npz files."""
    all_seqs: list[np.ndarray] = []
    for path in sorted(data_dir.glob(pattern)):
        try:
            ds = NpzDataset.load(path)
        except (KeyError, ValueError):
            continue
        # Raw 6-dim: [omega_meas(3), acc_true(3)]
        raw = np.concatenate([ds.omega_meas, ds.acc_true], axis=1)  # (N, 6)
        # Create non-overlapping sequences
        n_seqs = len(raw) // seq_len
        if n_seqs == 0:
            continue
        trimmed = raw[: n_seqs * seq_len]
        seqs = trimmed.reshape(n_seqs, seq_len, 6)
        all_seqs.append(seqs)
        console.print(f"  {path.name}: {n_seqs} sequences")

    if not all_seqs:
        raise ValueError(f"No valid .npz files found in {data_dir}")

    return np.concatenate(all_seqs, axis=0).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain IMU foundation model")
    parser.add_argument("--data-dir", required=True, help="Directory with .npz files")
    parser.add_argument("--outdir", required=True, help="Output directory")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=200)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--mask-ratio", type=float, default=0.15)
    parser.add_argument("--device", default="auto")
    # DataLoader arguments
    parser.add_argument("--num-workers", type=int, default=20, help="Number of DataLoader workers")
    parser.add_argument("--pin-memory", nargs="?", const="true", default=None, help="Enable pin_memory for DataLoader")
    parser.add_argument("--prefetch-factor", type=int, default=2, help="DataLoader prefetch factor")
    parser.add_argument("--persistent-workers", nargs="?", const="true", default=None, help="Enable persistent workers")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    data_dir = Path(args.data_dir)

    console.print(f"[cyan]Loading raw IMU sequences from {data_dir}...[/cyan]")
    sequences = _load_raw_sequences(data_dir, seq_len=args.seq_len)
    console.print(f"[cyan]Total: {len(sequences)} sequences of length {args.seq_len}[/cyan]")

    cfg = FoundationConfig(
        input_dim=6, d_model=args.d_model, n_heads=args.n_heads,
        n_layers=args.n_layers, max_seq_len=args.seq_len + 1,
        output_dim=3,
    )
    model = build_foundation(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    console.print(f"[cyan]Model: {n_params:,} parameters[/cyan]")

    ds = TensorDataset(torch.from_numpy(sequences))
    
    # Determine pin_memory default based on device
    device = select_device(args.device)
    pin_memory = _parse_optional_bool(args.pin_memory)
    if pin_memory is None:
        pin_memory = device.type == "cuda"
    
    # Determine persistent_workers default
    persistent_workers = _parse_optional_bool(args.persistent_workers)
    if persistent_workers is None:
        persistent_workers = args.num_workers > 0
    
    loader = build_dataloader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        prefetch_factor=args.prefetch_factor,
        persistent_workers=persistent_workers,
    )

    configure_torch_for_device(device)
    console.print(f"[cyan]Device: {device}[/cyan]")

    result = masked_imu_pretrain(
        model, loader, epochs=args.epochs, lr=args.lr,
        mask_ratio=args.mask_ratio, device=device, outdir=outdir,
    )

    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "pretrain_report.json").write_text(
        json.dumps({k: v for k, v in result.items() if k != "history"}, indent=2),
        encoding="utf-8",
    )
    console.print(f"[green]Pretraining done. Best loss: {result['best_loss']:.6f}[/green]")
    console.print(f"[green]Checkpoint: {outdir}/pretrained.pt[/green]")


if __name__ == "__main__":
    main()
