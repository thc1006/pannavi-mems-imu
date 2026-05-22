"""Unified training entry point for multi-dataset training.

Reuses model building, optimizer, scheduler, and early stopping from
training.py but operates on a MultiNpzDataset.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from .models.foundation import build_foundation
from .models.lstm import build_lstm
from .models.mlp import MLPConfig, build_mlp
from .models.tcn import build_tcn
from .multi_dataset import MultiNpzDataset
from .training import (
    TrainConfig,
    _build_lstm_config,
    _build_tcn_config,
    _build_transformer_config,
    configure_torch_for_device,
    _get_loss_fn,
    select_device,
)


def train_multi_dataset(
    multi_ds: MultiNpzDataset,
    cfg: TrainConfig,
    outdir: str | Path,
    seed: int = 123,
    use_weighted_sampler: bool = True,
) -> dict[str, float]:
    """Train a model on multiple datasets.

    Args:
        multi_ds: MultiNpzDataset with features and labels ready.
        cfg: Training configuration.
        outdir: Output directory for model checkpoint and normalizer.
        seed: Random seed.
        use_weighted_sampler: Use weighted sampling by dataset weight.

    Returns:
        Dict with training metrics.
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    X = multi_ds.X
    Y = multi_ds.Y
    mu = multi_ds.mu
    sigma = multi_ds.sigma

    # Train/val split
    n_total = len(X)
    if cfg.temporal_split:
        n_val = int(n_total * cfg.val_split)
        X_tr, Y_tr = X[: n_total - n_val], Y[: n_total - n_val]
        X_val, Y_val = X[n_total - n_val :], Y[n_total - n_val :]
    else:
        rng = np.random.default_rng(seed)
        idx = rng.permutation(n_total)
        X_shuffled, Y_shuffled = X[idx], Y[idx]
        n_val = int(n_total * cfg.val_split)
        X_val, Y_val = X_shuffled[:n_val], Y_shuffled[:n_val]
        X_tr, Y_tr = X_shuffled[n_val:], Y_shuffled[n_val:]

    # Build model
    device = select_device(cfg.device)
    configure_torch_for_device(
        device,
        use_tf32=cfg.use_tf32,
        matmul_precision=cfg.matmul_precision,
        cudnn_benchmark=cfg.cudnn_benchmark,
    )
    if cfg.model_type in ("lstm", "tcn", "transformer"):
        input_dim = X.shape[2]
        if cfg.model_type == "lstm":
            model = build_lstm(_build_lstm_config(cfg, input_dim)).to(device)
        elif cfg.model_type == "tcn":
            model = build_tcn(_build_tcn_config(cfg, input_dim)).to(device)
        else:
            model = build_foundation(_build_transformer_config(cfg, input_dim)).to(device)
    else:
        input_dim = X.shape[1]
        model = build_mlp(
            MLPConfig(input_dim=input_dim, hidden=cfg.hidden, dropout=cfg.dropout, output_dim=3)
        ).to(device)

    loss_fn = _get_loss_fn(cfg)

    # Optimizer
    if cfg.optimizer_type == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.lr), weight_decay=cfg.weight_decay)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=float(cfg.lr))

    effective_T = max(int(cfg.epochs) - cfg.warmup_epochs, 1)
    scheduler = CosineAnnealingLR(opt, T_max=effective_T, eta_min=cfg.scheduler_eta_min)

    # DataLoaders
    tr_ds = torch.utils.data.TensorDataset(
        torch.from_numpy(X_tr).float(), torch.from_numpy(Y_tr).float()
    )
    va_ds = torch.utils.data.TensorDataset(
        torch.from_numpy(X_val).float(), torch.from_numpy(Y_val).float()
    )
    tr_loader = DataLoader(tr_ds, batch_size=int(cfg.batch_size), shuffle=True)
    va_loader = DataLoader(va_ds, batch_size=int(cfg.batch_size), shuffle=False)

    best_val = float("inf")
    patience_counter = 0

    for epoch in range(int(cfg.epochs)):
        if cfg.use_scheduler and epoch < cfg.warmup_epochs:
            warmup_lr = float(cfg.lr) * (epoch + 1) / cfg.warmup_epochs
            for g in opt.param_groups:
                g["lr"] = warmup_lr

        model.train()
        tr_losses = []
        for xb, yb in tqdm(tr_loader, desc=f"multi-train e{epoch+1}/{cfg.epochs}"):
            xb, yb = xb.to(device), yb.to(device)
            loss = loss_fn(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            if cfg.gradient_clip > 0:
                clip_grad_norm_(model.parameters(), cfg.gradient_clip)
            opt.step()
            tr_losses.append(float(loss.item()))

        if cfg.use_scheduler and epoch >= cfg.warmup_epochs:
            scheduler.step()

        model.eval()
        va_losses = []
        with torch.no_grad():
            for xb, yb in va_loader:
                xb, yb = xb.to(device), yb.to(device)
                va_losses.append(float(loss_fn(model(xb), yb).item()))

        va_mean = float(np.mean(va_losses)) if va_losses else float("nan")
        if va_mean < best_val:
            best_val = va_mean
            patience_counter = 0
            torch.save(model.state_dict(), outdir / "model.pt")
            np.savez_compressed(outdir / "normalizer.npz", mu=mu, sigma=sigma)
        else:
            patience_counter += 1

        if cfg.early_stopping_patience > 0 and patience_counter >= cfg.early_stopping_patience:
            break

    return {
        "best_val_mse": best_val,
        "train_size": float(len(X_tr)),
        "val_size": float(len(X_val)),
        "n_datasets": float(len(multi_ds.specs)),
    }
