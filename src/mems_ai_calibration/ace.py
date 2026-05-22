"""ACE: Adaptive Calibration Engine.

Four components that adapt calibration strategy to data characteristics:
1. Label Quality Estimator (LQE) — proxy via baseline drift magnitude
2. Adaptive Physics Scheduler (APS) — quality-gated cosine decay for PINN λ
3. Architecture-Aware Loss Selector (AALS) — meta-learned loss choice
4. Difficulty-Aware Abstention (DAA) — input-space difficulty → abstain

All components are opt-in via ``use_ace=True`` in TrainConfig.
When ``use_ace=False`` (default), existing behaviour is unchanged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------------------
# 1. Label Quality Estimator (LQE)
# ---------------------------------------------------------------------------

def estimate_label_quality(
    omega_meas: np.ndarray,
    quat_true: np.ndarray,
    dt: float,
    *,
    cap: float = 100.0,
) -> float:
    """Estimate label quality from baseline attitude drift.

    High drift (e.g. EuRoC ~100-200°) means large systematic bias that ML
    can learn → high quality.  Low drift (e.g. TUM-VI Room1 ~4°) means the
    sensor is nearly perfect and labels are dominated by noise → low quality.

    Parameters
    ----------
    omega_meas : (N, 3) measured angular velocity in rad/s
    quat_true : (N, 4) ground-truth quaternions (w, x, y, z)
    dt : sample period in seconds
    cap : drift value (in degrees) that maps to quality 1.0

    Returns
    -------
    quality : float in [0, 1]
    """
    from .kinematics import integrate_quat, quat_angle_error

    q0 = quat_true[0]
    q_base = integrate_quat(omega_meas, dt, q0=q0)
    err_rad = quat_angle_error(q_base, quat_true)
    drift_deg = float(np.degrees(err_rad[-1]))
    quality = min(max(drift_deg, 0.0) / cap, 1.0)
    return quality


def estimate_label_quality_from_dataset(ds, *, cap: float = 100.0) -> float:
    """Convenience wrapper that takes an NpzDataset."""
    dt = float(ds.t[1] - ds.t[0]) if len(ds.t) > 1 else 0.005
    return estimate_label_quality(ds.omega_meas, ds.quat_true, dt, cap=cap)


# ---------------------------------------------------------------------------
# 2. Adaptive Physics Scheduler (APS)
# ---------------------------------------------------------------------------

@dataclass
class APSConfig:
    """Configuration for the Adaptive Physics Scheduler."""
    lambda_max: float = 0.1
    quality_high: float = 0.7  # above → physics OFF
    quality_low: float = 0.3   # below → physics FULL
    warmup_epochs: int = 10
    total_epochs: int = 200


def adaptive_physics_weight(
    epoch: int,
    quality: float,
    cfg: APSConfig,
) -> float:
    """Compute physics loss weight for a given epoch and label quality.

    - quality > quality_high → noise_gate = 0 → λ = 0 (clean labels, no PINN)
    - quality < quality_low  → noise_gate = 1 → full λ with cosine decay
    - In between: linear interpolation

    After warmup, cosine decay from λ_max to 0 over remaining epochs.
    """
    # Quality-based gating
    span = cfg.quality_high - cfg.quality_low
    if span <= 0:
        noise_gate = 1.0 if quality < cfg.quality_high else 0.0
    else:
        noise_gate = max(0.0, min(1.0, (cfg.quality_high - quality) / span))

    if noise_gate <= 0.0:
        return 0.0

    # Warmup: ramp linearly
    if epoch < cfg.warmup_epochs:
        warmup_factor = (epoch + 1) / max(cfg.warmup_epochs, 1)
        return cfg.lambda_max * noise_gate * warmup_factor

    # Cosine decay after warmup
    remaining = cfg.total_epochs - cfg.warmup_epochs
    if remaining <= 0:
        return cfg.lambda_max * noise_gate

    progress = (epoch - cfg.warmup_epochs) / remaining
    progress = max(0.0, min(1.0, progress))
    decay = 0.5 * (1.0 + math.cos(math.pi * progress))

    return cfg.lambda_max * noise_gate * decay


# ---------------------------------------------------------------------------
# 3. Architecture-Aware Loss Selector (AALS)
# ---------------------------------------------------------------------------

def select_loss(
    model_type: str,
    quality: float,
    *,
    quality_threshold: float = 0.5,
) -> tuple[str, float]:
    """Select loss function based on architecture and label quality.

    Empirical finding from 1,371 experiments:
    - MLP + clean labels (quality > threshold) → Huber δ=0.003
    - Everything else → MSE

    Returns (loss_name, huber_delta).  huber_delta is only meaningful when
    loss_name == "huber".
    """
    if model_type == "mlp" and quality > quality_threshold:
        return ("huber", 0.003)
    return ("mse", 1.0)


# ---------------------------------------------------------------------------
# 4. Difficulty-Aware Abstention (DAA)
# ---------------------------------------------------------------------------

@dataclass
class DAAConfig:
    """Configuration for Difficulty-Aware Abstention."""
    threshold: float = 0.3     # below this difficulty → full abstention
    scale: float = 0.01        # sigmoid sharpness
    center: float = 0.05       # omega_rms center for sigmoid (rad/s)
    soft: bool = True           # soft gating vs hard threshold


def compute_difficulty(
    omega_meas: np.ndarray,
    cfg: DAAConfig | None = None,
) -> float:
    """Estimate sequence difficulty from angular velocity statistics.

    Low omega_rms → quasi-static → baseline already good → should abstain.
    High omega_rms → dynamic motion → ML correction valuable.

    Returns a difficulty score in [0, 1].
    """
    if cfg is None:
        cfg = DAAConfig()
    omega_rms = float(np.sqrt(np.mean(omega_meas ** 2)))
    # Sigmoid mapping
    z = (omega_rms - cfg.center) / max(cfg.scale, 1e-12)
    difficulty = 1.0 / (1.0 + math.exp(-z))
    return difficulty


def compute_difficulty_from_dataset(ds, cfg: DAAConfig | None = None) -> float:
    """Convenience wrapper that takes an NpzDataset."""
    return compute_difficulty(ds.omega_meas, cfg)


def apply_daa(
    bias_pred: np.ndarray,
    difficulty: float,
    cfg: DAAConfig | None = None,
) -> tuple[np.ndarray, bool]:
    """Apply Difficulty-Aware Abstention to bias predictions.

    Parameters
    ----------
    bias_pred : (N, 3) predicted bias corrections
    difficulty : scalar difficulty score from compute_difficulty
    cfg : DAA configuration

    Returns
    -------
    corrected_bias : (N, 3) — may be zeroed or scaled down
    abstained : bool — True if abstention was applied
    """
    if cfg is None:
        cfg = DAAConfig()

    if difficulty < cfg.threshold:
        if cfg.soft:
            # Soft gating: scale by difficulty / threshold
            gate = difficulty / max(cfg.threshold, 1e-12)
            return bias_pred * gate, True
        else:
            return np.zeros_like(bias_pred), True

    return bias_pred.copy(), False


# ---------------------------------------------------------------------------
# ACE orchestrator
# ---------------------------------------------------------------------------

@dataclass
class ACEConfig:
    """Unified ACE configuration."""
    # LQE
    lqe_cap: float = 100.0

    # APS
    aps_lambda_max: float = 0.1
    aps_quality_high: float = 0.7
    aps_quality_low: float = 0.3
    aps_warmup_epochs: int = 10

    # AALS
    aals_quality_threshold: float = 0.5

    # DAA
    daa_threshold: float = 0.3
    daa_scale: float = 0.01
    daa_center: float = 0.05
    daa_soft: bool = True

    def to_aps_config(self, total_epochs: int) -> APSConfig:
        return APSConfig(
            lambda_max=self.aps_lambda_max,
            quality_high=self.aps_quality_high,
            quality_low=self.aps_quality_low,
            warmup_epochs=self.aps_warmup_epochs,
            total_epochs=total_epochs,
        )

    def to_daa_config(self) -> DAAConfig:
        return DAAConfig(
            threshold=self.daa_threshold,
            scale=self.daa_scale,
            center=self.daa_center,
            soft=self.daa_soft,
        )


class ACEEngine:
    """Stateful ACE engine for a single training/evaluation run.

    Typical usage::

        ace = ACEEngine(ace_cfg)
        quality = ace.estimate_quality(train_datasets)
        loss_name, huber_delta = ace.select_loss(model_type)
        for epoch in range(epochs):
            physics_w = ace.get_physics_weight(epoch)
            ...
        bias_out, abstained = ace.maybe_abstain(bias_pred, test_ds)
    """

    def __init__(self, cfg: ACEConfig, total_epochs: int = 200):
        self.cfg = cfg
        self.total_epochs = total_epochs
        self._quality: float | None = None
        self._aps = cfg.to_aps_config(total_epochs)
        self._daa = cfg.to_daa_config()

    @property
    def quality(self) -> float:
        if self._quality is None:
            raise RuntimeError("Call estimate_quality() first")
        return self._quality

    def estimate_quality(self, datasets) -> float:
        """Estimate label quality from training datasets.

        Parameters
        ----------
        datasets : dict[str, NpzDataset] or list[NpzDataset] or NpzDataset
        """
        if hasattr(datasets, "omega_meas"):
            # Single dataset
            self._quality = estimate_label_quality_from_dataset(
                datasets, cap=self.cfg.lqe_cap
            )
        elif isinstance(datasets, dict):
            # Multiple datasets — weighted average by length
            qualities = []
            weights = []
            for ds in datasets.values():
                q = estimate_label_quality_from_dataset(ds, cap=self.cfg.lqe_cap)
                qualities.append(q)
                weights.append(len(ds.t))
            total = sum(weights)
            if total > 0:
                self._quality = sum(
                    q * w for q, w in zip(qualities, weights, strict=True)
                ) / total
            else:
                self._quality = 0.5
        elif isinstance(datasets, (list, tuple)):
            qualities = []
            weights = []
            for ds in datasets:
                q = estimate_label_quality_from_dataset(ds, cap=self.cfg.lqe_cap)
                qualities.append(q)
                weights.append(len(ds.t))
            total = sum(weights)
            if total > 0:
                self._quality = sum(
                    q * w for q, w in zip(qualities, weights, strict=True)
                ) / total
            else:
                self._quality = 0.5
        else:
            raise TypeError(f"Unsupported datasets type: {type(datasets)}")
        return self._quality

    def select_loss(self, model_type: str) -> tuple[str, float]:
        """Select loss function via AALS."""
        return select_loss(
            model_type,
            self.quality,
            quality_threshold=self.cfg.aals_quality_threshold,
        )

    def get_physics_weight(self, epoch: int) -> float:
        """Get adaptive physics weight for this epoch."""
        return adaptive_physics_weight(epoch, self.quality, self._aps)

    def compute_difficulty(self, ds) -> float:
        """Compute difficulty score for a test dataset."""
        return compute_difficulty_from_dataset(ds, self._daa)

    def maybe_abstain(
        self, bias_pred: np.ndarray, ds
    ) -> tuple[np.ndarray, bool]:
        """Apply DAA to bias predictions."""
        diff = self.compute_difficulty(ds)
        return apply_daa(bias_pred, diff, self._daa)
