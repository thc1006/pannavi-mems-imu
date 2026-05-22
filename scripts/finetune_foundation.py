#!/usr/bin/env python3
"""Fine-tune pretrained IMU foundation model with LoRA.

Supports multiple label denoising methods:
- ema: Exponential moving average (default)
- savgol: Savitzky-Golay filter
- none: No denoising

Usage:
    uv run python scripts/finetune_foundation.py \
        --pretrained runs/pretrain_foundation/pretrained.pt \
        --data data/euroc_V1_02.npz \
        --outdir runs/finetune_euroc_V1_02 \
        --lora-rank 4 \
        --label-denoise ema
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from rich.console import Console
from torch import nn
from torch.nn.utils import clip_grad_norm_
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from mems_ai_calibration.dataset import NpzDataset, denoise_bias_labels
from mems_ai_calibration.dataloaders import build_dataloader
from mems_ai_calibration.models.foundation import FoundationConfig, build_foundation
from mems_ai_calibration.models.lora import (
    LoRAConfig,
    apply_lora,
    count_lora_params,
    merge_lora,
    unmerge_lora,
)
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


def _prepare_raw_sequences(
    ds: NpzDataset,
    seq_len: int = 200,
    smooth: float = 0.1,
    label_denoise: str = "ema",
    savgol_window: int = 31,
    savgol_polyorder: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Prepare raw 6-dim sequences with denoised bias labels.
    
    Args:
        ds: NpzDataset with IMU measurements and bias labels.
        seq_len: Sequence length for overlapping windows.
        smooth: EMA smoothing factor (used when label_denoise="ema").
        label_denoise: Denoising method ("ema", "savgol", or "none").
        savgol_window: Savitzky-Golay filter window length (used when label_denoise="savgol").
        savgol_polyorder: Savitzky-Golay polynomial order (used when label_denoise="savgol").
    
    Returns:
        X: (n_seq, seq_len, 6) array of input sequences.
        Y: (n_seq, 3) array of denoised bias labels.
    """
    raw = np.concatenate([ds.omega_meas, ds.acc_true], axis=1)  # (N, 6)

    # Denoise bias labels using selected method
    y_raw = ds.bias_true.astype(np.float64)
    y = denoise_bias_labels(
        y_raw,
        method=label_denoise,
        smooth=smooth,
        savgol_window=savgol_window,
        savgol_polyorder=savgol_polyorder,
    )

    # Create overlapping sequences
    n_seq = len(raw) - seq_len + 1
    X = np.zeros((n_seq, seq_len, 6), dtype=np.float32)
    Y = np.zeros((n_seq, 3), dtype=np.float32)
    for i in range(n_seq):
        X[i] = raw[i : i + seq_len].astype(np.float32)
        Y[i] = y[i + seq_len - 1].astype(np.float32)

    return X, Y


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune foundation model with LoRA")
    parser.add_argument("--pretrained", required=True, help="Path to pretrained.pt")
    parser.add_argument("--data", "--dataset", dest="data", required=True, help="Path to .npz dataset")
    parser.add_argument("--outdir", required=True, help="Output directory")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=200)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--lora-rank", type=int, default=4)
    parser.add_argument("--lora-alpha", type=float, default=8.0)
    parser.add_argument("--smooth", type=float, default=0.1)
    parser.add_argument("--label-denoise", type=str, default="ema", help="Label denoising method: ema, savgol, or none")
    parser.add_argument("--savgol-window", type=int, default=31, help="Savitzky-Golay window length (must be odd)")
    parser.add_argument("--savgol-polyorder", type=int, default=3, help="Savitzky-Golay polynomial order")
    parser.add_argument("--device", default="auto")
    # DataLoader arguments
    parser.add_argument("--num-workers", type=int, default=20, help="Number of DataLoader workers")
    parser.add_argument("--pin-memory", nargs="?", const="true", default=None, help="Enable pin_memory for DataLoader")
    parser.add_argument("--prefetch-factor", type=int, default=2, help="DataLoader prefetch factor")
    parser.add_argument("--persistent-workers", nargs="?", const="true", default=None, help="Enable persistent workers")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    ds = NpzDataset.load(args.data)
    X, Y = _prepare_raw_sequences(
        ds,
        seq_len=args.seq_len,
        smooth=args.smooth,
        label_denoise=args.label_denoise,
        savgol_window=args.savgol_window,
        savgol_polyorder=args.savgol_polyorder,
    )
    console.print(f"[cyan]Data: {len(X)} sequences[/cyan]")

    cfg = FoundationConfig(
        input_dim=6, d_model=args.d_model, n_heads=args.n_heads,
        n_layers=args.n_layers, max_seq_len=args.seq_len + 1,
        output_dim=3,
    )
    model = build_foundation(cfg)

    # Load pretrained weights
    state = torch.load(args.pretrained, map_location="cpu")
    model.load_state_dict(state)
    console.print("[cyan]Loaded pretrained weights[/cyan]")

    # Apply LoRA
    lora_cfg = LoRAConfig(
        rank=args.lora_rank, alpha=args.lora_alpha,
        target_modules=["head", "input_proj"],
    )
    apply_lora(model, lora_cfg)
    trainable, total = count_lora_params(model)
    console.print(f"[cyan]LoRA: {trainable:,} trainable / {total:,} total params[/cyan]")

    device = select_device(args.device)
    configure_torch_for_device(device)
    console.print(f"[cyan]Device: {device}[/cyan]")
    model = model.to(device)

    # Train/val split
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(X))
    n_val = int(len(X) * 0.2)
    X_val, Y_val = X[idx[:n_val]], Y[idx[:n_val]]
    X_tr, Y_tr = X[idx[n_val:]], Y[idx[n_val:]]

    # Determine pin_memory default based on device
    pin_memory = _parse_optional_bool(args.pin_memory)
    if pin_memory is None:
        pin_memory = device.type == "cuda"
    
    # Determine persistent_workers default
    persistent_workers = _parse_optional_bool(args.persistent_workers)
    if persistent_workers is None:
        persistent_workers = args.num_workers > 0

    tr_loader = build_dataloader(
        TensorDataset(torch.from_numpy(X_tr).float(), torch.from_numpy(Y_tr).float()),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        prefetch_factor=args.prefetch_factor,
        persistent_workers=persistent_workers,
    )
    va_loader = build_dataloader(
        TensorDataset(torch.from_numpy(X_val).float(), torch.from_numpy(Y_val).float()),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        prefetch_factor=args.prefetch_factor,
        persistent_workers=persistent_workers,
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    loss_fn = nn.MSELoss()

    best_val = float("inf")
    for epoch in range(args.epochs):
        model.train()
        for xb, yb in tqdm(tr_loader, desc=f"finetune e{epoch+1}/{args.epochs}"):
            xb, yb = xb.to(device), yb.to(device)
            loss = loss_fn(model(xb), yb)
            optimizer.zero_grad()
            loss.backward()
            clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        scheduler.step()

        model.eval()
        va_losses = []
        with torch.no_grad():
            for xb, yb in va_loader:
                xb, yb = xb.to(device), yb.to(device)
                va_losses.append(float(loss_fn(model(xb), yb).item()))

        va_mean = float(np.mean(va_losses))
        if va_mean < best_val:
            best_val = va_mean
            # Merge LoRA before saving for zero-overhead inference
            merge_lora(model)
            torch.save(model.state_dict(), outdir / "model.pt")
            # Restore LoRA path so training can continue
            unmerge_lora(model)

    report = {"best_val_mse": best_val, "epochs": args.epochs, "lora_rank": args.lora_rank}
    (outdir / "finetune_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    console.print(f"[green]Fine-tuning done. Best val MSE: {best_val:.6f}[/green]")


if __name__ == "__main__":
    main()
