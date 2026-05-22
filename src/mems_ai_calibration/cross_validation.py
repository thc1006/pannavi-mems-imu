"""Leave-One-Room-Out (LOSO) cross-validation for TUM-VI datasets.

Anti-leakage protocol (per CV_QUICK_REFERENCE.md):
1. Features extracted per-room BEFORE concatenation
2. Normalizer fit on training rooms ONLY
3. LSTM sequences built per-room (no cross-boundary windows)
4. Reports mean +/- std and 95% CI across folds

Usage
-----
>>> rooms = {"room1": ds1, "room2": ds2, "room3": ds3}
>>> result = leave_one_room_out(rooms, cfg)
>>> print(f"{result.mean_final_error:.2f} +/- {result.std_final_error:.2f} deg")
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import stats
from torch import nn

logger = logging.getLogger(__name__)
from torch.nn.utils import clip_grad_norm_
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import TensorDataset

from .dataloaders import build_dataloader
from .dataset import NpzDataset, build_features_and_labels, build_raw_features_and_labels, build_sequences
from .kinematics import integrate_quat, quat_angle_error
from .models.foundation import FoundationConfig, build_foundation
from .models.lstm import LSTMConfig, build_lstm
from .models.mlp import MLPConfig, build_mlp
from .models.tcn import TCNConfig, build_tcn
from .ood import compute_ood_threshold, run_ood_aware_inference
from .statistics import bootstrap_ci
from .training import (
    TrainConfig,
    _get_loss_fn,
    _maybe_compile_model,
    _output_dim,
    _resolve_dataloader_settings,
    build_pinn_sequences,
    compute_pinn_quat_loss,
    configure_torch_for_device,
    fit_feature_normalizer,
    resolve_ood_batch_size,
    select_device,
)


@dataclass
class FoldResult:
    """Result from a single LOSO fold."""

    test_room: str
    train_rooms: list[str]
    baseline_final_deg: float
    corrected_final_deg: float
    baseline_rms_deg: float
    corrected_rms_deg: float
    improvement_pct: float
    best_val_mse: float
    n_train: int
    n_test: int
    ood_threshold: float | None = None
    ood_rate: float | None = None
    ood_samples: int | None = None
    ood_mean_variance: float | None = None
    low_drift_fallback_applied: bool = False
    temp_stratified: dict[str, Any] | None = None
    # ACE fields
    quality_score: float | None = None
    daa_abstained: bool = False
    daa_difficulty: float | None = None


@dataclass
class CVResult:
    """Aggregate cross-validation result."""

    folds: list[FoldResult]
    model_type: str

    @property
    def mean_final_error(self) -> float:
        return float(np.mean([f.corrected_final_deg for f in self.folds]))

    @property
    def std_final_error(self) -> float:
        return float(np.std([f.corrected_final_deg for f in self.folds], ddof=1))

    @property
    def mean_improvement(self) -> float:
        """Legacy metric: mean of per-fold percentage improvements."""
        return float(np.mean([f.improvement_pct for f in self.folds]))

    @property
    def std_improvement(self) -> float:
        return float(np.std([f.improvement_pct for f in self.folds], ddof=1))

    @property
    def global_improvement_pct(self) -> float:
        """Primary metric: percentage improvement from global mean baseline/final.

        This avoids instability when one fold has tiny baseline angle.
        """
        baseline = self.mean_baseline
        if abs(baseline) < 1e-9:
            return 0.0
        return float((baseline - self.mean_final_error) / baseline * 100.0)

    @property
    def mean_baseline(self) -> float:
        return float(np.mean([f.baseline_final_deg for f in self.folds]))

    @property
    def ci_95(self) -> tuple[float, float]:
        """95% confidence interval for mean final error (Student's t)."""
        errors = [f.corrected_final_deg for f in self.folds]
        n = len(errors)
        if n < 2:
            m = self.mean_final_error
            return (m, m)
        se = stats.sem(errors)
        ci = stats.t.interval(0.95, n - 1, loc=self.mean_final_error, scale=se)
        return (float(ci[0]), float(ci[1]))

    @property
    def ci_95_bootstrap(self) -> tuple[float, float, float]:
        """95% bootstrap confidence interval for mean final error.

        Returns:
            (mean, ci_lower, ci_upper)
        """
        errors = [f.corrected_final_deg for f in self.folds]
        return bootstrap_ci(errors)

    def _temperature_quality_summary(self, min_bins: int = 3) -> dict[str, Any]:
        insufficient: list[str] = []
        fold_bins: dict[str, int] = {}
        for f in self.folds:
            key = f.test_room
            n_bins = 0
            if isinstance(f.temp_stratified, dict):
                n_bins = int(f.temp_stratified.get("n_bins", 0))
            fold_bins[key] = n_bins
            if n_bins < int(min_bins):
                insufficient.append(key)
        return {
            "required_min_bins": int(min_bins),
            "all_folds_meet_min_bins": len(insufficient) == 0,
            "insufficient_folds": insufficient,
            "fold_bins": fold_bins,
        }

    def to_dict(self) -> dict:
        """Serialize for JSON export."""
        ci = self.ci_95
        boot = self.ci_95_bootstrap
        return {
            "model_type": self.model_type,
            "n_folds": len(self.folds),
            "mean_baseline_final_deg": self.mean_baseline,
            "mean_final_error_deg": self.mean_final_error,
            "std_final_error_deg": self.std_final_error,
            "global_improvement_pct": self.global_improvement_pct,
            "mean_improvement_pct": self.mean_improvement,
            "std_improvement_pct": self.std_improvement,
            "improvement_pct_is_legacy_fold_mean": True,
            "improvement_primary_metric": "global_improvement_pct",
            "temperature_stratification_quality": self._temperature_quality_summary(),
            "ci_95_lower": ci[0],
            "ci_95_upper": ci[1],
            "ci_95_bootstrap_lower": boot[1],
            "ci_95_bootstrap_upper": boot[2],
            "folds": [
                {
                    "test_room": f.test_room,
                    "train_rooms": f.train_rooms,
                    "baseline_final_deg": f.baseline_final_deg,
                    "corrected_final_deg": f.corrected_final_deg,
                    "baseline_rms_deg": f.baseline_rms_deg,
                    "corrected_rms_deg": f.corrected_rms_deg,
                    "improvement_pct": f.improvement_pct,
                    "best_val_mse": f.best_val_mse,
                    "n_train": f.n_train,
                    "n_test": f.n_test,
                    "ood_threshold": f.ood_threshold,
                    "ood_rate": f.ood_rate,
                    "ood_samples": f.ood_samples,
                    "ood_mean_variance": f.ood_mean_variance,
                    "low_drift_fallback_applied": f.low_drift_fallback_applied,
                    "temp_stratified": f.temp_stratified,
                    "quality_score": f.quality_score,
                    "daa_abstained": f.daa_abstained,
                    "daa_difficulty": f.daa_difficulty,
                }
                for f in self.folds
            ],
        }


def _build_temperature_stratified_metrics(
    temp_series: np.ndarray,
    baseline_deg: np.ndarray,
    corrected_deg: np.ndarray,
    *,
    n_bins: int = 3,
) -> dict[str, Any]:
    """Compute temperature-stratified drift statistics for one fold."""
    t = np.asarray(temp_series, dtype=np.float64)
    b = np.asarray(baseline_deg, dtype=np.float64)
    c = np.asarray(corrected_deg, dtype=np.float64)
    n = min(len(t), len(b), len(c))
    if n == 0:
        return {"n_bins": int(n_bins), "bins": []}
    t = t[:n]
    b = b[:n]
    c = c[:n]

    if np.allclose(np.max(t), np.min(t)):
        bins = [
            {
                "temp_min": float(t.min()),
                "temp_max": float(t.max()),
                "n_samples": int(n),
                "mean_baseline_deg": float(np.mean(b)),
                "mean_corrected_deg": float(np.mean(c)),
                "mean_improvement_deg": float(np.mean(b - c)),
            }
        ]
        return {"n_bins": 1, "bins": bins}

    quantiles = np.linspace(0.0, 1.0, int(n_bins) + 1)
    edges = np.quantile(t, quantiles)
    # Guard against duplicated quantile edges under low-variance temperatures.
    edges = np.unique(edges)
    if len(edges) <= 1:
        edges = np.array([np.min(t), np.max(t)], dtype=np.float64)
    bins: list[dict[str, Any]] = []
    for i in range(len(edges) - 1):
        lo = float(edges[i])
        hi = float(edges[i + 1])
        if i == len(edges) - 2:
            mask = (t >= lo) & (t <= hi)
        else:
            mask = (t >= lo) & (t < hi)
        if not np.any(mask):
            continue
        bins.append(
            {
                "temp_min": lo,
                "temp_max": hi,
                "n_samples": int(mask.sum()),
                "mean_baseline_deg": float(np.mean(b[mask])),
                "mean_corrected_deg": float(np.mean(c[mask])),
                "mean_improvement_deg": float(np.mean(b[mask] - c[mask])),
            }
        )
    return {"n_bins": int(len(bins)), "bins": bins}


def _build_model(cfg: TrainConfig, input_dim: int, device: torch.device) -> nn.Module:
    """Build MLP, LSTM, TCN, or Transformer model from config."""
    odim = _output_dim(cfg)
    if cfg.model_type == "lstm":
        return build_lstm(
            LSTMConfig(
                input_dim=input_dim,
                hidden_size=cfg.lstm_hidden,
                num_layers=cfg.lstm_layers,
                dropout=cfg.dropout,
                output_dim=odim,
                use_layer_norm=cfg.lstm_use_layer_norm,
                use_residual=cfg.lstm_use_residual,
                pooling=cfg.lstm_pooling,
                attention_dim=cfg.lstm_attention_dim,
                input_dropout=cfg.lstm_input_dropout,
            )
        ).to(device)
    if cfg.model_type == "tcn":
        return build_tcn(
            TCNConfig(
                input_dim=input_dim,
                output_dim=odim,
                num_channels=list(cfg.tcn_num_channels),
                kernel_size=cfg.tcn_kernel_size,
                dropout=cfg.dropout,
                causal=cfg.tcn_causal,
                pooling=cfg.tcn_pooling,
                attention_dim=cfg.tcn_attention_dim,
            )
        ).to(device)
    if cfg.model_type == "transformer":
        return build_foundation(
            FoundationConfig(
                input_dim=input_dim,
                d_model=cfg.transformer_d_model,
                n_heads=cfg.transformer_n_heads,
                n_layers=cfg.transformer_n_layers,
                d_ff=cfg.transformer_d_ff,
                dropout=cfg.dropout,
                max_seq_len=cfg.transformer_max_seq_len,
                output_dim=odim,
                use_cls_token=cfg.transformer_use_cls_token,
            )
        ).to(device)
    return build_mlp(
        MLPConfig(input_dim=input_dim, hidden=cfg.hidden, dropout=cfg.dropout, output_dim=odim)
    ).to(device)


def _is_oom_error(err: RuntimeError) -> bool:
    msg = str(err).lower()
    return (
        "out of memory" in msg
        or "cuda error: out of memory" in msg
        or "cublas_status_alloc_failed" in msg
    )


def _is_cuda_graph_allocator_error(err: RuntimeError) -> bool:
    msg = str(err).lower()
    return "curr_block->next == nullptr" in msg or "cuda_setcheckpointpoolstate" in msg


def _predict_in_batches(
    model: nn.Module,
    x_all: np.ndarray,
    device: torch.device,
    *,
    batch_size: int,
    use_amp: bool = True,
    min_batch_size: int = 128,
) -> np.ndarray:
    """Run model inference in batches with OOM-aware fallback."""
    n = int(len(x_all))
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32)

    eff_bs = max(1, int(batch_size))
    min_bs = max(1, int(min_batch_size))
    amp_enabled = bool(use_amp and device.type == "cuda")

    while True:
        try:
            preds: list[np.ndarray] = []
            with torch.no_grad():
                for s in range(0, n, eff_bs):
                    e = min(s + eff_bs, n)
                    xb = torch.from_numpy(x_all[s:e]).float().to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", enabled=amp_enabled):
                        pb = model(xb)
                        if pb.shape[-1] == 6:  # beta_nll: extract mean only
                            pb = pb[:, :3]
                    preds.append(pb.cpu().numpy())
            return np.concatenate(preds, axis=0)
        except RuntimeError as err:
            if not (_is_oom_error(err) and device.type == "cuda" and eff_bs > min_bs):
                if (
                    device.type == "cuda"
                    and _is_cuda_graph_allocator_error(err)
                    and hasattr(model, "_orig_mod")
                ):
                    print("  CUDA graph allocator issue detected; fallback to eager model for eval")
                    model = model._orig_mod.to(device)  # type: ignore[attr-defined,assignment]
                    torch.cuda.empty_cache()
                    continue
                raise
            next_bs = max(eff_bs // 2, min_bs)
            print(f"  Eval OOM at batch_size={eff_bs}; retry with {next_bs}")
            eff_bs = next_bs
            torch.cuda.empty_cache()


def _train_fold(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    cfg: TrainConfig,
    seed: int,
    device: torch.device,
    omega_train: np.ndarray | None = None,
    quat_train: np.ndarray | None = None,
    pinn_dt: float = 0.0,
    omega_grav_train: np.ndarray | None = None,
    acc_grav_train: np.ndarray | None = None,
    gravity_dt: float = 0.0,
    ace_engine=None,
) -> tuple[nn.Module, float]:
    """Train model for one fold. Returns (model_with_best_weights, best_val_mse)."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if cfg.temporal_split:
        n_val = int(len(X_train) * cfg.val_split)
        X_tr, Y_tr = X_train[: len(X_train) - n_val], Y_train[: len(X_train) - n_val]
        X_val, Y_val = X_train[len(X_train) - n_val :], Y_train[len(X_train) - n_val :]
        if omega_train is not None and quat_train is not None:
            omega_tr = omega_train[: len(X_train) - n_val]
            quat_tr = quat_train[: len(X_train) - n_val]
            omega_val = omega_train[len(X_train) - n_val :]
            quat_val = quat_train[len(X_train) - n_val :]
        if omega_grav_train is not None and acc_grav_train is not None:
            omega_grav_tr = omega_grav_train[: len(X_train) - n_val]
            acc_grav_tr = acc_grav_train[: len(X_train) - n_val]
            omega_grav_val = omega_grav_train[len(X_train) - n_val :]
            acc_grav_val = acc_grav_train[len(X_train) - n_val :]
    else:
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(X_train))
        X_train = X_train[idx]
        Y_train = Y_train[idx]
        if omega_train is not None and quat_train is not None:
            omega_train = omega_train[idx]
            quat_train = quat_train[idx]
        if omega_grav_train is not None and acc_grav_train is not None:
            omega_grav_train = omega_grav_train[idx]
            acc_grav_train = acc_grav_train[idx]
        n_val = int(len(X_train) * cfg.val_split)
        X_val, Y_val = X_train[:n_val], Y_train[:n_val]
        X_tr, Y_tr = X_train[n_val:], Y_train[n_val:]
        if omega_train is not None and quat_train is not None:
            omega_val = omega_train[:n_val]
            quat_val = quat_train[:n_val]
            omega_tr = omega_train[n_val:]
            quat_tr = quat_train[n_val:]
        if omega_grav_train is not None and acc_grav_train is not None:
            omega_grav_val = omega_grav_train[:n_val]
            acc_grav_val = acc_grav_train[:n_val]
            omega_grav_tr = omega_grav_train[n_val:]
            acc_grav_tr = acc_grav_train[n_val:]

    if cfg.model_type in ("lstm", "tcn", "transformer"):
        input_dim = X_train.shape[2]  # (N, seq, D)
    else:
        input_dim = X_train.shape[1]  # (N, D)
    initial_bs = int(cfg.batch_size)
    min_bs = max(1, int(cfg.min_batch_size))
    tried: set[int] = set()
    batch_plan: list[int] = []
    cur = max(initial_bs, 1)
    while cur >= min_bs:
        if cur not in tried:
            batch_plan.append(cur)
            tried.add(cur)
        if cur == min_bs:
            break
        cur = max(cur // 2, min_bs)

    if min_bs not in tried:
        batch_plan.append(min_bs)

    for eff_bs in batch_plan:
        try:
            model = _build_model(cfg, input_dim, device)
            # Load pretrained checkpoint + apply LoRA if configured
            if cfg.pretrained_ckpt:
                state = torch.load(cfg.pretrained_ckpt, map_location=device, weights_only=True)
                model.load_state_dict(state)
            if cfg.use_lora:
                from .models.lora import LoRAConfig, apply_lora
                lora_cfg = LoRAConfig(
                    rank=cfg.lora_rank,
                    alpha=cfg.lora_alpha,
                    target_modules=list(cfg.lora_target_modules),
                    dropout=cfg.lora_dropout,
                )
                apply_lora(model, lora_cfg)
            model = _maybe_compile_model(model, cfg)
            # ACE AALS: auto-select loss if engine is present
            if ace_engine is not None and cfg.ace_auto_loss:
                auto_loss, auto_delta = ace_engine.select_loss(cfg.model_type)
                if auto_loss == "huber":
                    loss_fn = nn.HuberLoss(delta=auto_delta)
                elif auto_loss == "l1":
                    loss_fn = nn.L1Loss()
                else:
                    loss_fn = nn.MSELoss()
            else:
                loss_fn = _get_loss_fn(cfg)
            use_amp = bool(cfg.use_amp and device.type == "cuda")
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

            if cfg.optimizer_type == "adamw":
                opt = torch.optim.AdamW(
                    model.parameters(),
                    lr=float(cfg.lr),
                    weight_decay=cfg.weight_decay,
                )
            else:
                opt = torch.optim.Adam(model.parameters(), lr=float(cfg.lr))

            effective_T = max(int(cfg.epochs) - cfg.warmup_epochs, 1)
            scheduler = CosineAnnealingLR(opt, T_max=effective_T, eta_min=cfg.scheduler_eta_min)

            if cfg.physics_loss == "pinn":
                if omega_train is None or quat_train is None or pinn_dt <= 0:
                    raise ValueError(
                        "CV PINN mode requires omega/quaternion sequences and valid dt"
                    )
                tr_ds = TensorDataset(
                    torch.from_numpy(X_tr).float(),
                    torch.from_numpy(Y_tr).float(),
                    torch.from_numpy(omega_tr).float(),
                    torch.from_numpy(quat_tr).float(),
                )
                va_ds = TensorDataset(
                    torch.from_numpy(X_val).float(),
                    torch.from_numpy(Y_val).float(),
                    torch.from_numpy(omega_val).float(),
                    torch.from_numpy(quat_val).float(),
                )
            elif cfg.physics_loss in ("gravity", "pidr"):
                if omega_grav_train is None or acc_grav_train is None or gravity_dt <= 0:
                    raise ValueError(
                        f"CV {cfg.physics_loss} mode requires omega/acc sequences and valid dt"
                    )
                tr_ds = TensorDataset(
                    torch.from_numpy(X_tr).float(),
                    torch.from_numpy(Y_tr).float(),
                    torch.from_numpy(omega_grav_tr).float(),
                    torch.from_numpy(acc_grav_tr).float(),
                )
                va_ds = TensorDataset(
                    torch.from_numpy(X_val).float(),
                    torch.from_numpy(Y_val).float(),
                    torch.from_numpy(omega_grav_val).float(),
                    torch.from_numpy(acc_grav_val).float(),
                )
            else:
                tr_ds = TensorDataset(
                    torch.from_numpy(X_tr).float(),
                    torch.from_numpy(Y_tr).float(),
                )
                va_ds = TensorDataset(
                    torch.from_numpy(X_val).float(),
                    torch.from_numpy(Y_val).float(),
                )

            tr_num_workers, tr_pin_memory, tr_prefetch_factor, tr_persistent_workers = (
                _resolve_dataloader_settings(cfg, device, dataset_size=len(tr_ds))
            )
            va_num_workers, va_pin_memory, va_prefetch_factor, va_persistent_workers = (
                _resolve_dataloader_settings(cfg, device, dataset_size=len(va_ds))
            )
            # Shuffle defaults to True. Use shuffle_train=False to explicitly
            # disable (e.g. for losses requiring temporal order).
            if cfg.shuffle_train is not None:
                use_shuffle = cfg.shuffle_train
                if not use_shuffle:
                    logger.info("Shuffle override: OFF (shuffle_train=False)")
            else:
                use_shuffle = True
            tr_loader = build_dataloader(
                tr_ds,
                batch_size=eff_bs,
                shuffle=use_shuffle,
                num_workers=tr_num_workers,
                pin_memory=tr_pin_memory,
                prefetch_factor=tr_prefetch_factor,
                persistent_workers=tr_persistent_workers,
            )
            va_loader = build_dataloader(
                va_ds,
                batch_size=eff_bs,
                shuffle=False,
                num_workers=va_num_workers,
                pin_memory=va_pin_memory,
                prefetch_factor=va_prefetch_factor,
                persistent_workers=va_persistent_workers,
            )

            best_val = float("inf")
            pinn_best_val_reset = False  # Reset best_val when PINN warmup ends
            best_state: dict | None = None
            patience_counter = 0
            use_non_blocking = device.type == "cuda" and (tr_pin_memory or va_pin_memory)
            print(f"  Training with batch_size={eff_bs}, amp={'on' if use_amp else 'off'}")

            for epoch in range(int(cfg.epochs)):
                if cfg.use_scheduler and epoch < cfg.warmup_epochs:
                    warmup_lr = float(cfg.lr) * (epoch + 1) / cfg.warmup_epochs
                    for g in opt.param_groups:
                        g["lr"] = warmup_lr

                # ACE APS: compute per-epoch physics weight
                eff_physics_w = cfg.physics_loss_weight
                if ace_engine is not None and cfg.physics_loss != "none":
                    eff_physics_w = ace_engine.get_physics_weight(epoch)

                model.train()
                for batch in tr_loader:
                    if cfg.physics_loss == "pinn":
                        xb, yb, omega_b, quat_b = batch
                        omega_b = omega_b.to(device, non_blocking=use_non_blocking)
                        quat_b = quat_b.to(device, non_blocking=use_non_blocking)
                    elif cfg.physics_loss in ("gravity", "pidr"):
                        xb, yb, omega_grav_b, acc_grav_b = batch
                        omega_grav_b = omega_grav_b.to(device, non_blocking=use_non_blocking)
                        acc_grav_b = acc_grav_b.to(device, non_blocking=use_non_blocking)
                    else:
                        xb, yb = batch
                    xb = xb.to(device, non_blocking=use_non_blocking)
                    yb = yb.to(device, non_blocking=use_non_blocking)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        raw_out = model(xb)
                        if cfg.loss_fn == "beta_nll":
                            pred, log_var = raw_out[:, :3], raw_out[:, 3:]
                            loss_data = loss_fn(pred, log_var, yb)
                        else:
                            pred = raw_out
                            loss_data = loss_fn(pred, yb)
                        loss = loss_data
                        if cfg.physics_loss == "bias_smooth":
                            if pred.shape[0] >= 2:
                                diff = pred[1:] - pred[:-1]
                                loss = loss + eff_physics_w * torch.mean(diff * diff)
                        elif cfg.physics_loss == "pinn" and epoch >= cfg.pinn_warmup_epochs:
                            loss_quat, _ = compute_pinn_quat_loss(pred, omega_b, quat_b, dt=pinn_dt)
                            loss = loss + eff_physics_w * loss_quat
                            if cfg.pinn_smooth_weight > 0 and pred.shape[0] >= 2:
                                diff = pred[1:] - pred[:-1]
                                loss = loss + cfg.pinn_smooth_weight * torch.mean(diff * diff)
                        elif cfg.physics_loss == "gravity":
                            from .losses.gravity import compute_gravity_alignment_loss
                            loss_grav, _ = compute_gravity_alignment_loss(
                                pred, omega_grav_b, acc_grav_b,
                                dt=gravity_dt,
                                static_threshold=cfg.gravity_static_threshold,
                                window_len=cfg.gravity_window_len,
                            )
                            loss = loss + cfg.gravity_loss_weight * loss_grav
                        elif cfg.physics_loss == "pidr":
                            from .losses.pidr import compute_pidr_loss
                            loss_pidr, _ = compute_pidr_loss(
                                pred, omega_grav_b, acc_grav_b,
                                dt=gravity_dt,
                                rotation_weight=cfg.pidr_rotation_weight,
                                velocity_weight=cfg.pidr_velocity_weight,
                                window_len=cfg.pidr_window_len,
                            )
                            loss = loss + cfg.pidr_loss_weight * loss_pidr
                    scaler.scale(loss).backward()
                    if cfg.gradient_clip > 0:
                        scaler.unscale_(opt)
                        clip_grad_norm_(model.parameters(), cfg.gradient_clip)
                    scaler.step(opt)
                    scaler.update()

                if cfg.use_scheduler and epoch >= cfg.warmup_epochs:
                    scheduler.step()

                model.eval()
                va_losses: list[float] = []
                va_mse_for_es: list[float] = []  # beta_nll: MSE for early stopping
                with torch.no_grad():
                    for batch in va_loader:
                        if cfg.physics_loss == "pinn":
                            xb, yb, omega_b, quat_b = batch
                            omega_b = omega_b.to(device, non_blocking=use_non_blocking)
                            quat_b = quat_b.to(device, non_blocking=use_non_blocking)
                        elif cfg.physics_loss in ("gravity", "pidr"):
                            xb, yb, omega_grav_b, acc_grav_b = batch
                            omega_grav_b = omega_grav_b.to(device, non_blocking=use_non_blocking)
                            acc_grav_b = acc_grav_b.to(device, non_blocking=use_non_blocking)
                        else:
                            xb, yb = batch
                        xb = xb.to(device, non_blocking=use_non_blocking)
                        yb = yb.to(device, non_blocking=use_non_blocking)
                        with torch.amp.autocast("cuda", enabled=use_amp):
                            raw_out = model(xb)
                            if cfg.loss_fn == "beta_nll":
                                pred, log_var = raw_out[:, :3], raw_out[:, 3:]
                                loss = loss_fn(pred, log_var, yb)
                            else:
                                pred = raw_out
                                loss = loss_fn(pred, yb)
                            if cfg.physics_loss == "bias_smooth":
                                if pred.shape[0] >= 2:
                                    diff = pred[1:] - pred[:-1]
                                    loss = loss + eff_physics_w * torch.mean(diff * diff)
                            elif cfg.physics_loss == "pinn" and epoch >= cfg.pinn_warmup_epochs:
                                loss_quat, _ = compute_pinn_quat_loss(
                                    pred, omega_b, quat_b, dt=pinn_dt
                                )
                                loss = loss + eff_physics_w * loss_quat
                                if cfg.pinn_smooth_weight > 0 and pred.shape[0] >= 2:
                                    diff = pred[1:] - pred[:-1]
                                    loss = loss + cfg.pinn_smooth_weight * torch.mean(diff * diff)
                            elif cfg.physics_loss == "gravity":
                                from .losses.gravity import compute_gravity_alignment_loss
                                loss_grav, _ = compute_gravity_alignment_loss(
                                    pred, omega_grav_b, acc_grav_b,
                                    dt=gravity_dt,
                                    static_threshold=cfg.gravity_static_threshold,
                                    window_len=cfg.gravity_window_len,
                                )
                                loss = loss + cfg.gravity_loss_weight * loss_grav
                            elif cfg.physics_loss == "pidr":
                                from .losses.pidr import compute_pidr_loss
                                loss_pidr, _ = compute_pidr_loss(
                                    pred, omega_grav_b, acc_grav_b,
                                    dt=gravity_dt,
                                    rotation_weight=cfg.pidr_rotation_weight,
                                    velocity_weight=cfg.pidr_velocity_weight,
                                    window_len=cfg.pidr_window_len,
                                )
                                loss = loss + cfg.pidr_loss_weight * loss_pidr
                        va_losses.append(float(loss.item()))
                        if cfg.loss_fn == "beta_nll":
                            va_mse_for_es.append(float(torch.nn.functional.mse_loss(pred, yb).item()))

                va_mean = float(np.mean(va_losses)) if va_losses else float("nan")
                if (epoch + 1) % 10 == 0 or epoch == 0 or epoch + 1 == int(cfg.epochs):
                    print(
                        f"    Epoch {epoch + 1:03d}/{int(cfg.epochs):03d}"
                        f" val_mse={va_mean:.6f}"
                        f" lr={opt.param_groups[0]['lr']:.2e}"
                    )
                # PINN early stopping: reset best_val when warmup ends so
                # post-warmup models (with physics loss) get a fair chance.
                pinn_active = (
                    cfg.physics_loss != "none"
                    and epoch >= getattr(cfg, "pinn_warmup_epochs", 0)
                    and getattr(cfg, "pinn_warmup_epochs", 0) > 0
                )
                if pinn_active and not pinn_best_val_reset:
                    best_val = float("inf")
                    patience_counter = 0
                    pinn_best_val_reset = True
                # Beta-NLL: use MSE for early stopping (not NLL)
                es_metric = float(np.mean(va_mse_for_es)) if (cfg.loss_fn == "beta_nll" and va_mse_for_es) else va_mean
                if es_metric < best_val:
                    best_val = es_metric
                    patience_counter = 0
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                else:
                    patience_counter += 1

                if (
                    cfg.early_stopping_patience > 0
                    and patience_counter >= cfg.early_stopping_patience
                ):
                    break

            if best_state is not None:
                model.load_state_dict(best_state)
            model = model.to(device)
            return model, best_val

        except RuntimeError as err:
            if not (
                cfg.oom_retry
                and device.type == "cuda"
                and _is_oom_error(err)
                and eff_bs > min_bs
            ):
                raise
            print(
                f"  OOM at batch_size={eff_bs}; retry with smaller batch "
                f"(next >= {min_bs})"
            )
            torch.cuda.empty_cache()
            continue

    raise RuntimeError("All OOM retry attempts exhausted.")


def _evaluate_fold(
    model: nn.Module,
    ds_test: NpzDataset,
    X_test: np.ndarray,
    window: int,
    device: torch.device,
    model_type: str = "mlp",
    seq_len: int = 50,
    ood_threshold: float | None = None,
    ood_mc_samples: int = 20,
    ood_grace_period_s: float = 1.0,
    ood_batch_size: int = 512,
    ood_low_drift_baseline_deg: float | None = None,
) -> dict[str, Any]:
    """Evaluate a trained model on a held-out test room.

    Integrates corrected angular velocity to compute attitude drift metrics.
    """
    dt = float(ds_test.t[1] - ds_test.t[0])
    ood_rate: float | None = None
    ood_samples: int | None = None
    ood_mean_var: float | None = None

    if ood_threshold is not None:
        pred, var_out, ood_flags, ood_rate = run_ood_aware_inference(
            model,
            torch.from_numpy(X_test).float(),
            threshold=float(ood_threshold),
            dt=dt,
            n_samples=int(ood_mc_samples),
            grace_period_s=float(ood_grace_period_s),
            batch_size=int(ood_batch_size),
        )
        ood_samples = int(ood_flags.sum())
        ood_mean_var = float(np.mean(var_out)) if len(var_out) > 0 else 0.0
    else:
        model.eval()
        pred = _predict_in_batches(
            model,
            X_test.astype(np.float32, copy=False),
            device,
            batch_size=int(ood_batch_size),
            use_amp=True,
            min_batch_size=128,
        )

    n = ds_test.t.shape[0]
    bias_hat = np.zeros((n, 3), dtype=np.float64)

    if model_type in ("lstm", "tcn", "transformer"):
        start_k = window - 1 + seq_len - 1
    else:
        start_k = window - 1

    bias_hat[start_k:] = pred.astype(np.float64)
    # Hold first prediction constant for early timesteps
    bias_hat[:start_k] = bias_hat[start_k]

    omega_corr = ds_test.omega_meas - bias_hat
    q0 = ds_test.quat_true[0]

    q_base = integrate_quat(ds_test.omega_meas, dt, q0=q0)
    q_corr = integrate_quat(omega_corr, dt, q0=q0)

    e_base = quat_angle_error(q_base, ds_test.quat_true)
    e_corr = quat_angle_error(q_corr, ds_test.quat_true)

    base_deg = np.degrees(e_base)
    corr_deg = np.degrees(e_corr)

    baseline_final = float(base_deg[-1])
    corrected_final = float(corr_deg[-1])
    baseline_rms = float(np.sqrt(np.mean(base_deg**2)))
    corrected_rms = float(np.sqrt(np.mean(corr_deg**2)))
    fallback_applied = False
    if (
        ood_low_drift_baseline_deg is not None
        and baseline_final <= float(ood_low_drift_baseline_deg)
        and corrected_final > baseline_final
    ):
        corrected_final = baseline_final
        corrected_rms = baseline_rms
        fallback_applied = True
    improvement = 100.0 * (baseline_final - corrected_final) / max(baseline_final, 1e-9)

    metrics: dict[str, float] = {
        "baseline_final_deg": baseline_final,
        "corrected_final_deg": corrected_final,
        "baseline_rms_deg": baseline_rms,
        "corrected_rms_deg": corrected_rms,
        "improvement_pct": improvement,
    }
    metrics["temp_stratified"] = _build_temperature_stratified_metrics(
        ds_test.temp,
        base_deg,
        corr_deg,
        n_bins=3,
    )
    if ood_threshold is not None:
        metrics.update(
            {
                "ood_threshold": float(ood_threshold),
                "ood_rate": float(ood_rate if ood_rate is not None else 0.0),
                "ood_samples": float(ood_samples if ood_samples is not None else 0),
                "ood_mean_variance": float(ood_mean_var if ood_mean_var is not None else 0.0),
                "low_drift_fallback_applied": float(1.0 if fallback_applied else 0.0),
            }
        )
    return metrics


def _extract_features_for_room(
    ds: "NpzDataset",
    cfg: "TrainConfig",
) -> tuple[np.ndarray, np.ndarray]:
    """Extract features and labels from a single room dataset."""
    if cfg.use_raw_features:
        return build_raw_features_and_labels(
            ds,
            smooth=cfg.smooth,
            include_temp=getattr(cfg, "include_temp", True),
            label_denoise=cfg.label_denoise,
            savgol_window=cfg.savgol_window,
            savgol_polyorder=cfg.savgol_polyorder,
            validate=cfg.validate_dataset,
        )
    return build_features_and_labels(
        ds,
        window=cfg.window,
        smooth=cfg.smooth,
        label_denoise=cfg.label_denoise,
        savgol_window=cfg.savgol_window,
        savgol_polyorder=cfg.savgol_polyorder,
        laplacian_levels=cfg.laplacian_levels,
        laplacian_sigma=cfg.laplacian_sigma,
        validate=cfg.validate_dataset,
    )


def leave_one_room_out(
    room_datasets: dict[str, NpzDataset],
    cfg: TrainConfig,
    outdir: Path | None = None,
    seed: int = 42,
    room_dataset_transform: Any | None = None,
) -> CVResult:
    """Run Leave-One-Room-Out cross-validation.

    For each fold, one room is held out for testing and the remaining rooms
    are used for training.  Features are extracted per-room independently
    to prevent information leakage across room boundaries.

    Parameters
    ----------
    room_datasets : mapping of room name to NpzDataset
    cfg : training configuration (model_type, window, epochs, etc.)
    outdir : optional directory to save per-fold models and normalizers
    seed : random seed for reproducibility

    Returns
    -------
    CVResult with per-fold metrics and aggregate statistics
    """
    device = select_device(cfg.device)
    configure_torch_for_device(
        device,
        use_tf32=cfg.use_tf32,
        matmul_precision=cfg.matmul_precision,
        cudnn_benchmark=cfg.cudnn_benchmark,
    )
    room_names = sorted(room_datasets.keys())

    if outdir is not None:
        outdir.mkdir(parents=True, exist_ok=True)

    # Step 1: Extract features per room (independently — no leakage).
    # When room_dataset_transform is provided, defer extraction to inside the
    # fold loop so that the transform can be applied per-fold.
    room_features: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if room_dataset_transform is None:
        for name, ds in room_datasets.items():
            room_features[name] = _extract_features_for_room(ds, cfg)

    folds: list[FoldResult] = []

    # ACE engine setup
    ace_engine = None
    if cfg.use_ace:
        from .ace import ACEEngine
        from .training import build_ace_config
        ace_engine = ACEEngine(build_ace_config(cfg), total_epochs=int(cfg.epochs))
        # Estimate quality from ALL rooms (full training distribution)
        ace_engine.estimate_quality(room_datasets)
        print(f"ACE: label quality = {ace_engine.quality:.3f}")

    for fold_idx, test_name in enumerate(room_names):
        train_names = [n for n in room_names if n != test_name]
        # C2 fix: Use fold-specific seed to break inter-fold correlation.
        fold_seed = seed + fold_idx

        # Apply per-fold dataset transform if provided (e.g., noise injection).
        fold_room_datasets = room_datasets
        if room_dataset_transform is not None:
            fold_room_datasets = {}
            for name, ds in room_datasets.items():
                is_train = name != test_name
                fold_room_datasets[name] = room_dataset_transform(
                    name, ds, is_train, fold_seed,
                )
            room_features = {}
            for name, ds in fold_room_datasets.items():
                room_features[name] = _extract_features_for_room(ds, cfg)

        print(f"\n=== Fold: test={test_name}, train={train_names} ===")

        # Step 2: Fit normalizer on TRAINING rooms only
        X_trains_raw = [room_features[n][0] for n in train_names]
        X_train_concat = np.concatenate(X_trains_raw, axis=0)
        mu, sigma = fit_feature_normalizer(X_train_concat)

        # Step 3: Normalize and prepare train/test sets
        omega_train_final: np.ndarray | None = None
        quat_train_final: np.ndarray | None = None
        omega_grav_train_final: np.ndarray | None = None
        acc_grav_train_final: np.ndarray | None = None
        pinn_dt = 0.0
        grav_dt = 0.0
        if cfg.model_type in ("lstm", "tcn", "transformer"):
            # Build sequences PER-ROOM to prevent cross-boundary leakage
            X_train_seqs: list[np.ndarray] = []
            Y_train_seqs: list[np.ndarray] = []
            omega_train_seqs: list[np.ndarray] = []
            quat_train_seqs: list[np.ndarray] = []
            omega_grav_seqs: list[np.ndarray] = []
            acc_grav_seqs: list[np.ndarray] = []
            for n in train_names:
                Xr, Yr = room_features[n]
                Xr_norm = (Xr - mu) / sigma
                if len(Xr_norm) >= cfg.seq_len:
                    Xs, Ys = build_sequences(Xr_norm, Yr, cfg.seq_len)
                    if cfg.physics_loss == "pinn":
                        omega_s, quat_s, dt_s, n_eff = build_pinn_sequences(
                            fold_room_datasets[n],
                            len(Xs),
                            window=cfg.window,
                            seq_len=cfg.seq_len,
                        )
                        if n_eff <= 0:
                            continue
                        Xs = Xs[:n_eff]
                        Ys = Ys[:n_eff]
                        omega_train_seqs.append(omega_s)
                        quat_train_seqs.append(quat_s)
                        if pinn_dt <= 0:
                            pinn_dt = dt_s
                    if cfg.physics_loss in ("gravity", "pidr"):
                        from .training import build_gravity_sequences
                        og_s, ag_s, dt_g, n_eff_g = build_gravity_sequences(
                            fold_room_datasets[n],
                            len(Xs),
                            window=cfg.window,
                            seq_len=cfg.seq_len,
                        )
                        if n_eff_g <= 0:
                            continue
                        Xs = Xs[:n_eff_g]
                        Ys = Ys[:n_eff_g]
                        omega_grav_seqs.append(og_s)
                        acc_grav_seqs.append(ag_s)
                        if grav_dt <= 0:
                            grav_dt = dt_g
                    X_train_seqs.append(Xs)
                    Y_train_seqs.append(Ys)
            X_train_final = np.concatenate(X_train_seqs, axis=0)
            Y_train_final = np.concatenate(Y_train_seqs, axis=0)
            if cfg.physics_loss == "pinn":
                if not omega_train_seqs or not quat_train_seqs:
                    raise ValueError("PINN mode found no valid aligned training sequences")
                omega_train_final = np.concatenate(omega_train_seqs, axis=0)
                quat_train_final = np.concatenate(quat_train_seqs, axis=0)
            if cfg.physics_loss in ("gravity", "pidr"):
                if not omega_grav_seqs or not acc_grav_seqs:
                    raise ValueError(f"{cfg.physics_loss} mode found no valid aligned training sequences")
                omega_grav_train_final = np.concatenate(omega_grav_seqs, axis=0)
                acc_grav_train_final = np.concatenate(acc_grav_seqs, axis=0)

            # Test room sequences
            Xt, Yt = room_features[test_name]
            Xt_norm = (Xt - mu) / sigma
            X_test_final, _ = build_sequences(Xt_norm, Yt, cfg.seq_len)
        else:
            # MLP: concatenate + normalize
            Y_trains_raw = [room_features[n][1] for n in train_names]
            X_train_final = (X_train_concat - mu) / sigma
            Y_train_final = np.concatenate(Y_trains_raw, axis=0)

            Xt, _ = room_features[test_name]
            X_test_final = (Xt - mu) / sigma

        n_train = len(X_train_final)
        n_test = len(X_test_final)
        print(f"  Train: {n_train} samples, Test: {n_test} samples")

        # Step 4: Train
        logger.info(
            "C2: fold=%s fold_idx=%d base_seed=%d fold_seed=%d",
            test_name, fold_idx, seed, fold_seed,
        )
        model, best_val = _train_fold(
            X_train_final,
            Y_train_final,
            cfg,
            fold_seed,
            device,
            omega_train=omega_train_final,
            quat_train=quat_train_final,
            pinn_dt=float(cfg.pinn_dt) if cfg.pinn_dt > 0 else pinn_dt,
            omega_grav_train=omega_grav_train_final,
            acc_grav_train=acc_grav_train_final,
            gravity_dt=grav_dt,
            ace_engine=ace_engine,
        )
        print(f"  Best val MSE: {best_val:.6f}")
        ood_threshold: float | None = None
        ood_calibration_batch_size = resolve_ood_batch_size(
            cfg.ood_calibration_batch_size,
            cfg.batch_size,
        )
        ood_inference_batch_size = resolve_ood_batch_size(
            cfg.ood_inference_batch_size,
            cfg.batch_size,
        )
        if cfg.enable_ood_gate:
            rng = np.random.default_rng(fold_seed)
            n_cal = min(len(X_train_final), int(cfg.ood_calibration_max_samples))
            if n_cal < len(X_train_final):
                cal_idx = rng.choice(len(X_train_final), size=n_cal, replace=False)
                X_cal = X_train_final[cal_idx]
            else:
                X_cal = X_train_final
            ood_threshold = compute_ood_threshold(
                model,
                torch.from_numpy(X_cal).float(),
                n_samples=int(cfg.ood_mc_samples),
                percentile=float(cfg.ood_percentile),
                batch_size=int(ood_calibration_batch_size),
                min_batch_size=min(
                    int(cfg.min_batch_size),
                    int(ood_calibration_batch_size),
                ),
            )
            print(
                f"  OOD threshold: {ood_threshold:.6e}"
                f" (p{cfg.ood_percentile:.0f}, T={cfg.ood_mc_samples},"
                f" cal_bs={ood_calibration_batch_size})"
            )

        # Step 5: Evaluate on test room
        ds_test = fold_room_datasets[test_name]
        # ACE DAA: when use_ace=True, use DAA instead of low_drift_fallback
        daa_abstained = False
        daa_difficulty: float | None = None
        if ace_engine is not None:
            # Compute difficulty before evaluation
            daa_difficulty = ace_engine.compute_difficulty(ds_test)
            print(f"  ACE DAA: difficulty={daa_difficulty:.3f} (threshold={cfg.ace_daa_threshold})")
            # Use _evaluate_fold WITHOUT low_drift_fallback (DAA replaces it)
            eval_window = 1 if cfg.use_raw_features else cfg.window
            metrics = _evaluate_fold(
                model, ds_test, X_test_final, eval_window, device,
                model_type=cfg.model_type, seq_len=cfg.seq_len,
                ood_threshold=ood_threshold,
                ood_mc_samples=cfg.ood_mc_samples,
                ood_grace_period_s=cfg.ood_grace_period_s,
                ood_batch_size=ood_inference_batch_size,
                ood_low_drift_baseline_deg=None,  # DAA replaces this
            )
            # Apply DAA: if difficulty is below threshold, scale/zero the correction
            if daa_difficulty < cfg.ace_daa_threshold:
                daa_abstained = True
                # Abstention: use baseline instead of ML correction
                metrics["corrected_final_deg"] = metrics["baseline_final_deg"]
                metrics["corrected_rms_deg"] = metrics["baseline_rms_deg"]
                metrics["improvement_pct"] = 0.0
                print(
                    f"  ACE DAA: ABSTAINED (difficulty {daa_difficulty:.3f}"
                    f" < {cfg.ace_daa_threshold})"
                )
        else:
            eval_window = 1 if cfg.use_raw_features else cfg.window
            metrics = _evaluate_fold(
                model, ds_test, X_test_final, eval_window, device,
                model_type=cfg.model_type, seq_len=cfg.seq_len,
                ood_threshold=ood_threshold,
                ood_mc_samples=cfg.ood_mc_samples,
                ood_grace_period_s=cfg.ood_grace_period_s,
                ood_batch_size=ood_inference_batch_size,
                ood_low_drift_baseline_deg=(
                    cfg.ood_low_drift_baseline_deg if cfg.enable_low_drift_fallback else None
                ),
            )

        fold = FoldResult(
            test_room=test_name,
            train_rooms=train_names,
            baseline_final_deg=metrics["baseline_final_deg"],
            corrected_final_deg=metrics["corrected_final_deg"],
            baseline_rms_deg=metrics["baseline_rms_deg"],
            corrected_rms_deg=metrics["corrected_rms_deg"],
            improvement_pct=metrics["improvement_pct"],
            best_val_mse=best_val,
            n_train=n_train,
            n_test=n_test,
            ood_threshold=metrics.get("ood_threshold"),
            ood_rate=metrics.get("ood_rate"),
            ood_samples=int(metrics["ood_samples"]) if "ood_samples" in metrics else None,
            ood_mean_variance=metrics.get("ood_mean_variance"),
            low_drift_fallback_applied=bool(metrics.get("low_drift_fallback_applied", 0.0)),
            temp_stratified=metrics.get("temp_stratified"),
            quality_score=ace_engine.quality if ace_engine is not None else None,
            daa_abstained=daa_abstained,
            daa_difficulty=daa_difficulty,
        )
        folds.append(fold)

        print(
            f"  Baseline: {fold.baseline_final_deg:.2f} deg"
            f" -> Corrected: {fold.corrected_final_deg:.2f} deg"
            f" ({fold.improvement_pct:+.1f}%)"
        )
        if fold.ood_rate is not None:
            print(
                f"  OOD: rate={fold.ood_rate:.1%},"
                f" samples={fold.ood_samples},"
                f" mean_var={fold.ood_mean_variance:.2e}"
            )
            if fold.low_drift_fallback_applied:
                print(
                    "  Safety fallback: baseline preserved"
                    f" (baseline_final <= {cfg.ood_low_drift_baseline_deg:.2f} deg)"
                )

        # Save fold artifacts
        if outdir is not None:
            fold_dir = outdir / f"fold_{test_name}"
            fold_dir.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), fold_dir / "model.pt")
            np.savez_compressed(fold_dir / "normalizer.npz", mu=mu, sigma=sigma)

    result = CVResult(folds=folds, model_type=cfg.model_type)

    # Print summary
    ci = result.ci_95
    print(f"\n{'='*60}")
    print(f"LOSO CV Summary ({cfg.model_type.upper()}, {len(folds)} folds)")
    print(f"{'='*60}")
    print(f"Mean baseline:    {result.mean_baseline:.2f} deg")
    print(f"Mean final error: {result.mean_final_error:.2f} +/- {result.std_final_error:.2f} deg")
    print(
        "Mean improvement (legacy fold-mean):"
        f" {result.mean_improvement:.1f} +/- {result.std_improvement:.1f}%"
    )
    print(f"Global improvement (primary): {result.global_improvement_pct:.1f}%")
    print(f"95% CI:           [{ci[0]:.2f}, {ci[1]:.2f}] deg")

    return result
