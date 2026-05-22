"""Out-of-Distribution detection via MC Dropout.

Provides uncertainty-aware bias prediction using Monte Carlo Dropout:
- MCDropoutPredictor: wraps any model with dropout for T stochastic forward passes
- OODAwareBiasPredictor: adds fallback strategy when uncertainty exceeds threshold

Key concepts:
- Epistemic uncertainty: model uncertainty from lack of training data coverage
- Predictive variance: Var[f(x)] across T MC passes — primary OOD signal
- Fallback: when OOD detected, revert to zero-bias (safe default)

Reference:
- Gal & Ghahramani, "Dropout as a Bayesian Approximation" (ICML 2016)
- SOL principle: keep output layer deterministic for better calibration
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn


@dataclass
class MCDropoutConfig:
    """Configuration for MC Dropout inference.

    Attributes:
        n_samples: Number of stochastic forward passes (T).
        ood_percentile: Percentile of validation variance to use as threshold.
        grace_period_s: Seconds to hold last valid prediction before fallback.
    """

    n_samples: int = 20
    ood_percentile: float = 95.0
    grace_period_s: float = 1.0


def mc_dropout_predict(
    model: nn.Module,
    x: torch.Tensor,
    n_samples: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Run T stochastic forward passes with dropout enabled.

    Args:
        model: PyTorch model with dropout layers.
        x: Input tensor (batch, ...).
        n_samples: Number of MC samples (T).

    Returns:
        mean: (batch, output_dim) mean prediction across T passes.
        var: (batch, output_dim) variance across T passes (epistemic uncertainty).
    """
    model.train()  # Enable dropout
    device = next(model.parameters()).device

    preds = []
    x_dev = x.to(device)
    with torch.no_grad():
        for _ in range(n_samples):
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                pred = model(x_dev)
            preds.append(pred.cpu())

    stacked = torch.stack(preds, dim=0)  # (T, batch, output_dim)
    mean = stacked.mean(dim=0).numpy()
    # correction=0 avoids NaN when n_samples=1
    var = stacked.var(dim=0, correction=0).numpy()

    return mean, var


def compute_ood_threshold(
    model: nn.Module,
    x_val: torch.Tensor,
    n_samples: int = 20,
    percentile: float = 95.0,
    batch_size: int = 512,
    min_batch_size: int = 32,
) -> float:
    """Compute OOD threshold from validation set variance distribution.

    The threshold is the given percentile of per-sample mean variance.

    Args:
        model: Trained model with dropout.
        x_val: Validation features (N, ...).
        n_samples: MC samples for calibration.
        percentile: Percentile to use as threshold.

    Returns:
        threshold: Scalar variance threshold.
    """
    _, var = _batch_mc_predict_with_retry(
        model,
        x_val,
        n_samples=n_samples,
        batch_size=batch_size,
        min_batch_size=min_batch_size,
    )
    # Per-sample mean variance across output dims
    sample_var = var.mean(axis=1)  # (N,)
    threshold = float(np.percentile(sample_var, percentile))
    return threshold


@dataclass
class OODResult:
    """Result of OOD-aware prediction for a single timestep.

    Attributes:
        bias: Predicted bias (3,).
        variance: Mean predictive variance (scalar).
        is_ood: Whether this sample was flagged OOD.
        source: Source of prediction ("ml", "hold_last", "zero_fallback").
    """

    bias: np.ndarray
    variance: float
    is_ood: bool
    source: str


@dataclass
class OODAwareBiasPredictor:
    """Bias predictor with OOD detection and fallback.

    When predictive variance exceeds the threshold:
    1. Within grace period: hold last in-distribution prediction
    2. After grace period: fall back to zero bias (safest default)

    Attributes:
        threshold: Variance threshold for OOD detection.
        grace_period_s: Seconds to hold last valid prediction.
        last_valid_bias: Last in-distribution bias prediction.
        time_since_valid: Seconds since last in-distribution prediction.
        n_ood: Count of OOD detections.
        n_total: Total prediction count.
    """

    threshold: float = 1e-6
    grace_period_s: float = 1.0
    last_valid_bias: np.ndarray = field(
        default_factory=lambda: np.zeros(3)
    )
    time_since_valid: float = 0.0
    n_ood: int = 0
    n_total: int = 0

    def predict(
        self,
        bias_mean: np.ndarray,
        bias_var: np.ndarray,
        dt: float,
    ) -> OODResult:
        """Make OOD-aware bias prediction for a single timestep.

        Args:
            bias_mean: MC mean prediction (3,).
            bias_var: MC variance (3,).
            dt: Time step in seconds.

        Returns:
            OODResult with bias, variance, OOD flag, and source.
        """
        self.n_total += 1
        mean_var = float(bias_var.mean())

        if mean_var > self.threshold:
            # OOD detected
            self.n_ood += 1
            self.time_since_valid += dt

            if self.time_since_valid <= self.grace_period_s:
                return OODResult(
                    bias=self.last_valid_bias.copy(),
                    variance=mean_var,
                    is_ood=True,
                    source="hold_last",
                )
            else:
                return OODResult(
                    bias=np.zeros(3),
                    variance=mean_var,
                    is_ood=True,
                    source="zero_fallback",
                )
        else:
            # In-distribution — trust ML
            self.last_valid_bias = bias_mean.copy()
            self.time_since_valid = 0.0
            return OODResult(
                bias=bias_mean,
                variance=mean_var,
                is_ood=False,
                source="ml",
            )

    @property
    def ood_rate(self) -> float:
        """Fraction of predictions flagged as OOD."""
        if self.n_total == 0:
            return 0.0
        return self.n_ood / self.n_total

    def reset(self) -> None:
        """Reset state for a new sequence."""
        self.last_valid_bias = np.zeros(3)
        self.time_since_valid = 0.0
        self.n_ood = 0
        self.n_total = 0


def run_ood_aware_inference(
    model: nn.Module,
    x_all: torch.Tensor,
    threshold: float,
    dt: float,
    n_samples: int = 20,
    grace_period_s: float = 1.0,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Run full OOD-aware inference on a sequence (hard fallback).

    Processes features in batches for MC Dropout, then applies
    OOD-aware fallback logic sequentially per timestep.

    Args:
        model: Trained model with dropout.
        x_all: All features (N, ...).
        threshold: Variance threshold for OOD.
        dt: Time step in seconds.
        n_samples: MC samples per batch.
        grace_period_s: Grace period for hold-last strategy.
        batch_size: Batch size for MC inference.

    Returns:
        bias_out: (N, 3) OOD-aware bias predictions.
        var_out: (N,) mean variance per timestep.
        ood_flags: (N,) boolean OOD flags.
        ood_rate: Fraction of OOD detections.
    """
    mean_all, var_all = _batch_mc_predict_with_retry(
        model,
        x_all,
        n_samples=n_samples,
        batch_size=batch_size,
        min_batch_size=max(16, min(128, batch_size)),
    )

    n = x_all.shape[0]
    predictor = OODAwareBiasPredictor(
        threshold=threshold,
        grace_period_s=grace_period_s,
    )

    bias_out = np.zeros((n, 3))
    var_out = np.zeros(n)
    ood_flags = np.zeros(n, dtype=bool)

    for k in range(n):
        result = predictor.predict(mean_all[k], var_all[k], dt)
        bias_out[k] = result.bias
        var_out[k] = result.variance
        ood_flags[k] = result.is_ood

    return bias_out, var_out, ood_flags, predictor.ood_rate


def variance_to_noise_std(
    var: np.ndarray,
    base_noise_std: float = 0.001,
    scale_factor: float = 10.0,
) -> np.ndarray:
    """Convert MC variance to per-timestep noise std for hybrid ESKF.

    Soft OOD strategy: instead of hard fallback, scale the noise
    covariance proportional to predictive variance. When variance is
    low (high confidence), use base_noise_std. When variance is high
    (OOD), noise_std increases → ESKF trusts ML less.

    noise_std[k] = base_noise_std * (1 + scale_factor * var[k] / median_var)

    Args:
        var: (N,) mean variance per timestep.
        base_noise_std: Noise std when fully in-distribution.
        scale_factor: How much to amplify noise for high-variance samples.

    Returns:
        noise_std: (N,) per-timestep ML noise std for hybrid ESKF.
    """
    median_var = max(float(np.median(var)), 1e-12)
    noise_std = base_noise_std * (1.0 + scale_factor * var / median_var)
    return noise_std


def run_soft_ood_inference(
    model: nn.Module,
    x_all: torch.Tensor,
    n_samples: int = 20,
    batch_size: int = 512,
    base_noise_std: float = 0.001,
    scale_factor: float = 10.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run soft OOD inference — always uses MC mean, modulates trust.

    Unlike hard fallback, soft OOD never replaces the ML prediction.
    Instead, it provides per-timestep noise_std that the hybrid ESKF
    can use to reduce trust in high-variance predictions.

    Args:
        model: Trained model with dropout.
        x_all: All features (N, ...).
        n_samples: MC samples per batch.
        batch_size: Batch size for MC inference.
        base_noise_std: Base noise std for in-distribution predictions.
        scale_factor: Variance scaling factor for noise amplification.

    Returns:
        bias_mean: (N, 3) MC mean predictions (always used).
        var_out: (N,) mean variance per timestep.
        noise_std: (N,) per-timestep noise std for hybrid ESKF.
    """
    mean_all, var_all = _batch_mc_predict_with_retry(
        model,
        x_all,
        n_samples=n_samples,
        batch_size=batch_size,
        min_batch_size=max(16, min(128, batch_size)),
    )

    # Per-sample mean variance across output dims
    var_out = var_all.mean(axis=1)  # (N,)

    # Compute adaptive noise std
    noise_std = variance_to_noise_std(
        var_out,
        base_noise_std=base_noise_std,
        scale_factor=scale_factor,
    )

    return mean_all, var_out, noise_std


def _batch_mc_predict(
    model: nn.Module,
    x_all: torch.Tensor,
    n_samples: int,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Batch MC Dropout inference over all samples."""
    all_mean = []
    all_var = []
    n = x_all.shape[0]
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch = x_all[start:end]
        m, v = mc_dropout_predict(model, batch, n_samples=n_samples)
        all_mean.append(m)
        all_var.append(v)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return np.concatenate(all_mean, axis=0), np.concatenate(all_var, axis=0)


def _is_oom_error(err: RuntimeError) -> bool:
    msg = str(err).lower()
    return (
        "out of memory" in msg
        or "cuda out of memory" in msg
        or "cublas_status_alloc_failed" in msg
    )


def _batch_mc_predict_with_retry(
    model: nn.Module,
    x_all: torch.Tensor,
    *,
    n_samples: int,
    batch_size: int,
    min_batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Run batch MC dropout with CUDA OOM-aware batch-size fallback."""
    bs = max(1, int(batch_size))
    min_bs = max(1, int(min_batch_size))
    while True:
        try:
            return _batch_mc_predict(model, x_all, n_samples=n_samples, batch_size=bs)
        except RuntimeError as err:
            if not (_is_oom_error(err) and bs > min_bs):
                raise
            next_bs = max(bs // 2, min_bs)
            if next_bs == bs:
                raise
            print(f"  OOD MC OOM at batch_size={bs}; retry with {next_bs}")
            bs = next_bs
            torch.cuda.empty_cache()
