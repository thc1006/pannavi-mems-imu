"""Learning Rate Range Test (Leslie Smith, 2018).

Performs an LR sweep from lr_min to lr_max over a specified number of
iterations, recording loss at each step. The optimal LR is typically
where the loss decreases fastest (steepest negative slope).

Reference: Smith, L.N. "A disciplined approach to neural network
hyper-parameters" (arXiv:1803.09820).

Usage
-----
>>> result = lr_range_test(model, train_loader, lr_min=1e-7, lr_max=1.0)
>>> print(f"Suggested LR: {result['suggested_lr']:.6f}")
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


def lr_range_test(
    model: nn.Module,
    train_loader: DataLoader,
    loss_fn: nn.Module | None = None,
    lr_min: float = 1e-7,
    lr_max: float = 1.0,
    num_iter: int = 100,
    smooth_factor: float = 0.05,
    diverge_threshold: float = 4.0,
    device: str | torch.device = "cpu",
) -> dict:
    """Run learning rate range test.

    Linearly increases LR in log space from lr_min to lr_max while
    recording training loss. Stops early if loss diverges.

    Args:
        model: Model to test (a copy is made internally).
        train_loader: Training data loader.
        loss_fn: Loss function (default: MSELoss).
        lr_min: Starting learning rate.
        lr_max: Ending learning rate.
        num_iter: Number of iterations.
        smooth_factor: EMA smoothing for loss curve.
        diverge_threshold: Stop if loss exceeds this multiple of best loss.
        device: Device for computation.

    Returns:
        Dict with keys:
            - lrs: list of learning rates tested
            - losses: list of smoothed losses
            - raw_losses: list of raw losses
            - suggested_lr: estimated optimal learning rate
            - best_loss: minimum smoothed loss
    """
    if loss_fn is None:
        loss_fn = nn.MSELoss()

    device = torch.device(device)

    # Work on a copy to avoid corrupting the original model
    test_model = copy.deepcopy(model).to(device)
    test_model.train()

    optimizer = torch.optim.SGD(test_model.parameters(), lr=lr_min)

    # Compute LR schedule (log-linear)
    lr_schedule = np.geomspace(lr_min, lr_max, num_iter)

    lrs: list[float] = []
    raw_losses: list[float] = []
    smooth_losses: list[float] = []
    best_loss = float("inf")
    avg_loss = 0.0

    data_iter = iter(train_loader)

    for i, lr in enumerate(lr_schedule):
        # Set LR
        for g in optimizer.param_groups:
            g["lr"] = lr

        # Get next batch (cycle if needed)
        try:
            xb, yb = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            xb, yb = next(data_iter)

        xb, yb = xb.to(device), yb.to(device)

        # Forward + backward
        optimizer.zero_grad()
        pred = test_model(xb)
        loss = loss_fn(pred, yb)
        loss.backward()
        optimizer.step()

        raw_loss = float(loss.item())
        raw_losses.append(raw_loss)

        # Exponential moving average
        avg_loss = smooth_factor * raw_loss + (1 - smooth_factor) * avg_loss if i > 0 else raw_loss
        smooth_losses.append(avg_loss)
        lrs.append(lr)

        if avg_loss < best_loss:
            best_loss = avg_loss

        # Divergence check
        if avg_loss > diverge_threshold * best_loss and i > 10:
            break

    # Find suggested LR: steepest negative slope in smoothed loss
    suggested_lr = _find_steepest_descent(lrs, smooth_losses)

    return {
        "lrs": lrs,
        "losses": smooth_losses,
        "raw_losses": raw_losses,
        "suggested_lr": suggested_lr,
        "best_loss": best_loss,
    }


def _find_steepest_descent(lrs: list[float], losses: list[float]) -> float:
    """Find LR at the point of steepest loss descent."""
    if len(lrs) < 3:
        return lrs[0]

    log_lrs = np.log10(lrs)
    losses_arr = np.array(losses)

    # Compute gradient of loss w.r.t. log(lr)
    gradients = np.gradient(losses_arr, log_lrs)

    # Find the point with most negative gradient (steepest descent)
    min_idx = int(np.argmin(gradients))

    # Return the LR at that point (or one step before for safety)
    safe_idx = max(0, min_idx - 1)
    return float(lrs[safe_idx])


def plot_lr_range_test(
    result: dict,
    path: str | Path,
    skip_start: int = 5,
    skip_end: int = 5,
) -> None:
    """Plot LR range test results.

    Args:
        result: Output from lr_range_test().
        path: Output file path for the plot.
        skip_start: Skip first N points (noisy at start).
        skip_end: Skip last N points (diverged).
    """
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    lrs = result["lrs"]
    losses = result["losses"]

    end = len(lrs) - skip_end if skip_end > 0 else len(lrs)
    lrs = lrs[skip_start:end]
    losses = losses[skip_start:end]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(lrs, losses, linewidth=2)
    ax.set_xscale("log")
    ax.set_xlabel("Learning Rate")
    ax.set_ylabel("Loss")
    ax.set_title("LR Range Test")

    # Mark suggested LR
    suggested = result["suggested_lr"]
    ax.axvline(x=suggested, color="r", linestyle="--", alpha=0.7,
               label=f"Suggested: {suggested:.2e}")
    ax.legend()

    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
