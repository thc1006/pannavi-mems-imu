from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils import clip_grad_norm_
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import TensorDataset
from tqdm import tqdm

logger = logging.getLogger(__name__)

from .dataloaders import build_dataloader
from .dataset import (
    NpzDataset,
    build_features_and_labels,
    build_raw_features_and_labels,
    build_sequences,
    load_extra_features,
)
from .models.foundation import FoundationConfig, build_foundation
from .models.lstm import LSTMConfig, build_lstm
from .models.mlp import MLPConfig, build_mlp
from .models.tcn import TCNConfig, build_tcn
from .losses.gravity import compute_gravity_alignment_loss
from .losses.pidr import compute_pidr_loss
from .physics import EpochMetrics, PINNTrainingLogger


@dataclass
class TrainConfig:
    window: int
    hidden: list[int]
    dropout: float
    batch_size: int
    lr: float
    epochs: int
    val_split: float
    device: str  # auto|cpu|cuda
    smooth: float = 0.1  # EMA smoothing alpha for target bias labels
    model_type: str = "mlp"  # "mlp" | "lstm" | "tcn" | "transformer"
    seq_len: int = 50  # for LSTM only
    lstm_hidden: int = 64  # LSTM hidden size
    lstm_layers: int = 2  # LSTM num layers
    # --- v2 training enhancements (defaults = v2 ON) ---
    optimizer_type: str = "adamw"  # "adam" | "adamw"
    weight_decay: float = 1e-4
    gradient_clip: float = 1.0  # max_norm; 0 = disabled
    use_scheduler: bool = True
    warmup_epochs: int = 20
    scheduler_eta_min: float = 1e-5
    early_stopping_patience: int = 10  # 0 = disabled
    # --- LSTM v2 architecture (passed through to LSTMConfig) ---
    lstm_use_layer_norm: bool = True
    lstm_use_residual: bool = True
    lstm_pooling: str = "attention"
    lstm_attention_dim: int = 64
    lstm_input_dropout: float = 0.0
    # --- Loss function ---
    loss_fn: str = "mse"  # "mse" | "huber" | "l1" | "beta_nll"
    huber_delta: float = 1.0
    beta_nll_beta: float = 0.5  # Beta-NLL detachment coeff (0-1, 0.5 recommended)
    # --- Physics-informed regularization ---
    physics_loss: str = "none"  # "none" | "bias_smooth" | "pinn" | "gravity" | "pidr"
    physics_loss_weight: float = 0.0
    pinn_smooth_weight: float = 0.0
    pinn_warmup_epochs: int = 0
    pinn_dt: float = 0.0
    # --- Gravity loss ---
    gravity_loss_weight: float = 0.0
    gravity_static_threshold: float = 0.5
    gravity_window_len: int = 20
    # --- PiDR strapdown INS loss ---
    pidr_loss_weight: float = 0.0
    pidr_window_len: int = 10
    pidr_rotation_weight: float = 1.0
    pidr_velocity_weight: float = 0.1
    # --- Temporal split (anti-leakage for sequential data) ---
    temporal_split: bool = False  # True = chronological train/val split (no shuffle)
    shuffle_train: bool | None = None  # None=auto (always True), True/False=explicit override
    # --- Preprocessing ---
    use_raw_features: bool = False  # True = raw IMU (omega+acc+[temp]), False = 18-dim windowed
    include_temp: bool = True  # only for use_raw_features: True=7-dim, False=6-dim (foundation compat)
    label_denoise: str = "ema"  # "ema" | "savgol" | "none"
    savgol_window: int = 31
    savgol_polyorder: int = 3
    laplacian_levels: int = 0
    laplacian_sigma: float = 2.0
    extra_features_path: str = ""  # optional .npy/.npz external features
    extra_features_key: str = "extra_features"
    validate_dataset: bool = True
    # --- TCN architecture (passed through to TCNConfig) ---
    tcn_num_channels: list[int] = field(
        default_factory=lambda: [32, 64, 64, 128, 128]
    )
    tcn_kernel_size: int = 3
    tcn_causal: bool = False
    tcn_pooling: str = "attention"
    tcn_attention_dim: int = 64
    # --- Transformer architecture (passed through to FoundationConfig) ---
    transformer_d_model: int = 128
    transformer_n_heads: int = 4
    transformer_n_layers: int = 4
    transformer_d_ff: int = 0  # 0 = 4 * d_model
    transformer_max_seq_len: int = 1024
    transformer_use_cls_token: bool = True
    # --- LoRA (parameter-efficient fine-tuning) ---
    use_lora: bool = False
    lora_rank: int = 4
    lora_alpha: float = 8.0
    lora_target_modules: list[str] = field(default_factory=lambda: ["fc"])
    lora_dropout: float = 0.0
    pretrained_ckpt: str = ""  # Path to pretrained checkpoint (empty = train from scratch)
    # --- DataLoader ---
    num_workers: int = 0
    pin_memory: bool = False
    prefetch_factor: int = 2
    persistent_workers: bool = False
    # --- GPU performance ---
    use_tf32: bool = True
    matmul_precision: str = "high"
    cudnn_benchmark: bool = True
    # --- OOD safety gating (inference/CV) ---
    enable_ood_gate: bool = False
    enable_low_drift_fallback: bool = False
    ood_mc_samples: int = 20
    ood_percentile: float = 95.0
    ood_grace_period_s: float = 1.0
    ood_calibration_max_samples: int = 5000
    ood_low_drift_baseline_deg: float = 10.0
    ood_calibration_batch_size: int = 512
    ood_inference_batch_size: int = 512
    # --- Structured logging ---
    enable_tensorboard: bool = False
    log_every_n_batches: int = 50
    # --- Compiler ---
    compile_model: bool = False
    compile_mode: str = "reduce-overhead"
    # --- Mixed precision / OOM safety ---
    use_amp: bool = True
    oom_retry: bool = True
    min_batch_size: int = 64
    # --- ACE (Adaptive Calibration Engine) ---
    use_ace: bool = False  # master switch — all ACE components gated by this
    ace_auto_loss: bool = False  # let AALS pick loss_fn/huber_delta
    ace_physics_weight_max: float = 0.1
    ace_quality_threshold_high: float = 0.7
    ace_quality_threshold_low: float = 0.3
    ace_aals_quality_threshold: float = 0.5
    ace_daa_threshold: float = 0.3
    ace_daa_scale: float = 0.01
    ace_daa_center: float = 0.05
    ace_daa_soft: bool = True
    ace_lqe_cap: float = 100.0


def build_ace_config(cfg: TrainConfig):
    """Build an ACEConfig from TrainConfig ACE fields."""
    from .ace import ACEConfig
    return ACEConfig(
        lqe_cap=cfg.ace_lqe_cap,
        aps_lambda_max=cfg.ace_physics_weight_max,
        aps_quality_high=cfg.ace_quality_threshold_high,
        aps_quality_low=cfg.ace_quality_threshold_low,
        aps_warmup_epochs=cfg.pinn_warmup_epochs,
        aals_quality_threshold=cfg.ace_aals_quality_threshold,
        daa_threshold=cfg.ace_daa_threshold,
        daa_scale=cfg.ace_daa_scale,
        daa_center=cfg.ace_daa_center,
        daa_soft=cfg.ace_daa_soft,
    )


def select_device(device: str) -> torch.device:
    """Resolve device string ('auto'|'cpu'|'cuda') to a torch.device."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def configure_torch_for_device(
    device: torch.device,
    *,
    use_tf32: bool = True,
    matmul_precision: str = "high",
    cudnn_benchmark: bool = True,
) -> None:
    if device.type != "cuda":
        return
    torch.backends.cuda.matmul.allow_tf32 = bool(use_tf32)
    torch.backends.cudnn.allow_tf32 = bool(use_tf32)
    if matmul_precision:
        torch.set_float32_matmul_precision(matmul_precision)
    torch.backends.cudnn.benchmark = bool(cudnn_benchmark)


def fit_feature_normalizer(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = X.mean(axis=0)
    sigma = X.std(axis=0)
    sigma = np.where(sigma < 1e-8, 1.0, sigma)
    return mu, sigma


def _output_dim(cfg: TrainConfig) -> int:
    """Return model output dimension: 6 for beta_nll (mean+log_var), 3 otherwise."""
    return 6 if cfg.loss_fn == "beta_nll" else 3


def _build_lstm_config(cfg: TrainConfig, input_dim: int) -> LSTMConfig:
    """Build LSTMConfig from TrainConfig, forwarding v2 fields."""
    return LSTMConfig(
        input_dim=input_dim,
        hidden_size=cfg.lstm_hidden,
        num_layers=cfg.lstm_layers,
        dropout=cfg.dropout,
        output_dim=_output_dim(cfg),
        use_layer_norm=cfg.lstm_use_layer_norm,
        use_residual=cfg.lstm_use_residual,
        pooling=cfg.lstm_pooling,
        attention_dim=cfg.lstm_attention_dim,
        input_dropout=cfg.lstm_input_dropout,
    )


def _build_tcn_config(cfg: TrainConfig, input_dim: int) -> TCNConfig:
    """Build TCNConfig from TrainConfig, forwarding TCN fields."""
    return TCNConfig(
        input_dim=input_dim,
        output_dim=_output_dim(cfg),
        num_channels=list(cfg.tcn_num_channels),
        kernel_size=cfg.tcn_kernel_size,
        dropout=cfg.dropout,
        causal=cfg.tcn_causal,
        pooling=cfg.tcn_pooling,
        attention_dim=cfg.tcn_attention_dim,
    )


def _build_transformer_config(cfg: TrainConfig, input_dim: int) -> FoundationConfig:
    """Build FoundationConfig from TrainConfig, forwarding Transformer fields."""
    return FoundationConfig(
        input_dim=input_dim,
        d_model=cfg.transformer_d_model,
        n_heads=cfg.transformer_n_heads,
        n_layers=cfg.transformer_n_layers,
        d_ff=cfg.transformer_d_ff,
        dropout=cfg.dropout,
        max_seq_len=cfg.transformer_max_seq_len,
        output_dim=_output_dim(cfg),
        use_cls_token=cfg.transformer_use_cls_token,
    )


def _get_loss_fn(cfg: TrainConfig) -> nn.Module:
    """Build loss function from config."""
    if cfg.loss_fn == "beta_nll":
        from .losses.beta_nll import BetaNLLLoss
        return BetaNLLLoss(beta=cfg.beta_nll_beta)
    if cfg.loss_fn == "huber":
        return nn.HuberLoss(delta=cfg.huber_delta)
    if cfg.loss_fn == "l1":
        return nn.L1Loss()
    return nn.MSELoss()


def _get_physics_loss(cfg: TrainConfig, pred: torch.Tensor) -> torch.Tensor:
    """Compute optional physics-informed regularization loss (bias_smooth only).

    For gravity and pinn losses, see dedicated branches in the training loop.
    """
    if cfg.physics_loss == "none" or cfg.physics_loss_weight <= 0:
        return pred.new_tensor(0.0)
    if cfg.physics_loss == "bias_smooth":
        if pred.shape[0] < 2:
            return pred.new_tensor(0.0)
        diff = pred[1:] - pred[:-1]
        return torch.mean(diff * diff)
    if cfg.physics_loss == "gravity":
        # Gravity loss is handled in the training loop directly (needs extra tensors).
        return pred.new_tensor(0.0)
    if cfg.physics_loss == "pidr":
        # PiDR loss is handled in the training loop directly (needs extra tensors).
        return pred.new_tensor(0.0)
    raise ValueError(f"Unknown physics_loss: {cfg.physics_loss}")


def _quat_mul_torch(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = q1.unbind(dim=-1)
    w2, x2, y2, z2 = q2.unbind(dim=-1)
    return torch.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        dim=-1,
    )


def _quat_conj_torch(q: torch.Tensor) -> torch.Tensor:
    out = q.clone()
    out[..., 1:] = -out[..., 1:]
    return out


def _quat_normalize_torch(q: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return q / torch.clamp(torch.linalg.norm(q, dim=-1, keepdim=True), min=eps)


def _quat_from_omega_torch(omega: torch.Tensor, dt: float) -> torch.Tensor:
    norm = torch.linalg.norm(omega, dim=-1, keepdim=True)
    theta = norm * dt
    half = 0.5 * theta
    safe_half = torch.where(half.abs() < 1e-8, torch.ones_like(half), half)
    sinc_half = torch.where(
        half.abs() < 1e-8,
        torch.ones_like(half),
        torch.sin(safe_half) / safe_half,
    )
    vec = omega * (0.5 * dt) * sinc_half
    w = torch.cos(half)
    return _quat_normalize_torch(torch.cat([w, vec], dim=-1))


def compute_pinn_quat_loss(
    bias_pred: torch.Tensor,  # (B,3)
    omega_meas_seq: torch.Tensor,  # (B,T,3)
    quat_true_seq: torch.Tensor,  # (B,T+1,4)
    dt: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quaternion integration consistency loss (constant-bias mode)."""
    bsz, seq_len, _ = omega_meas_seq.shape
    bias_seq = bias_pred.unsqueeze(1).expand(bsz, seq_len, 3)
    omega_corr = omega_meas_seq - bias_seq

    q = quat_true_seq[:, 0, :]
    q_pred_list = [q]
    for t in range(seq_len):
        dq = _quat_from_omega_torch(omega_corr[:, t, :], dt)
        q = _quat_normalize_torch(_quat_mul_torch(q, dq))
        q_pred_list.append(q)
    q_pred = torch.stack(q_pred_list, dim=1)

    q_err = _quat_mul_torch(q_pred, _quat_conj_torch(quat_true_seq))
    w = q_err[..., 0].abs()
    xyz_norm = torch.linalg.norm(q_err[..., 1:], dim=-1)
    angle = 2.0 * torch.atan2(xyz_norm, torch.clamp(w, min=1e-12))
    loss = torch.mean(angle * angle)
    mean_err_deg = torch.rad2deg(torch.mean(angle))
    return loss, mean_err_deg


def build_pinn_sequences(
    ds: NpzDataset,
    n_seq: int,
    *,
    window: int,
    seq_len: int,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Build raw omega/quaternion sequences aligned with build_sequences output."""
    base = int(window) - 1
    if base < 0:
        raise ValueError("window must be >= 1")
    max_seq_for_quat = len(ds.quat_true) - base - seq_len
    n_eff = min(n_seq, max(0, max_seq_for_quat))
    omega_idx = np.arange(n_eff)[:, None] + np.arange(seq_len)[None, :] + base
    quat_idx = np.arange(n_eff)[:, None] + np.arange(seq_len + 1)[None, :] + base
    omega_seq = ds.omega_meas[omega_idx]
    quat_seq = ds.quat_true[quat_idx]
    dt = float(np.median(np.diff(ds.t)))
    return omega_seq.astype(np.float32), quat_seq.astype(np.float32), dt, n_eff


def build_gravity_sequences(
    ds: NpzDataset,
    n_seq: int,
    *,
    window: int,
    seq_len: int,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Build raw omega/acc sequences aligned with build_sequences output.

    Returns:
        omega_seq: (n_eff, seq_len, 3) measured angular velocity
        acc_seq: (n_eff, seq_len, 3) measured acceleration (includes gravity)
        dt: timestep in seconds
        n_eff: actual number of valid sequences
    """
    base = int(window) - 1
    if base < 0:
        raise ValueError("window must be >= 1")
    max_seq = len(ds.omega_meas) - base - seq_len
    n_eff = min(n_seq, max(0, max_seq))
    idx = np.arange(n_eff)[:, None] + np.arange(seq_len)[None, :] + base
    omega_seq = ds.omega_meas[idx]
    acc_seq = ds.acc_true[idx]  # acc_true contains raw accelerometer (includes gravity)
    dt = float(np.median(np.diff(ds.t)))
    return omega_seq.astype(np.float32), acc_seq.astype(np.float32), dt, n_eff


def _resolve_dataloader_settings(
    cfg: TrainConfig,
    device: torch.device,
    *,
    dataset_size: int,
) -> tuple[int, bool, int | None, bool]:
    """Resolve runtime DataLoader settings.

    Notes:
    - num_workers < 0 enables hardware-aware auto tuning.
    - prefetch_factor <= 0 enables auto prefetch.
    """
    requested_workers = int(cfg.num_workers)
    if requested_workers < 0:
        cpu_count = os.cpu_count() or 8
        # Leave headroom for the main process + BLAS/torch threads.
        tuned_workers = max(2, cpu_count // 3)
        tuned_workers = min(tuned_workers, 12)
        num_workers = min(tuned_workers, max(dataset_size - 1, 0))
    else:
        num_workers = requested_workers

    if device.type != "cuda":
        pin_memory = False
    else:
        pin_memory = bool(cfg.pin_memory)

    if num_workers <= 0:
        return 0, pin_memory, None, False

    requested_prefetch = int(cfg.prefetch_factor)
    if requested_prefetch <= 0:
        prefetch_factor = 4 if device.type == "cuda" else 2
    else:
        prefetch_factor = requested_prefetch

    persistent_workers = bool(cfg.persistent_workers)
    if requested_workers < 0:
        persistent_workers = True

    return num_workers, pin_memory, prefetch_factor, persistent_workers


def resolve_ood_batch_size(
    requested_batch_size: int,
    train_batch_size: int,
    *,
    cap: int = 512,
    floor: int = 32,
) -> int:
    """Resolve OOD MC-dropout batch size.

    OOD calibration/inference is memory-heavier and latency-sensitive than
    standard training forward passes, so defaulting to full train batch size
    often causes large utilization swings and OOM retries.
    """
    req = int(requested_batch_size)
    if req > 0:
        return max(int(floor), req)
    tb = max(1, int(train_batch_size))
    return max(int(floor), min(tb, int(cap)))


def _maybe_compile_model(model: nn.Module, cfg: TrainConfig) -> nn.Module:
    """Compile model when configured and supported by this torch runtime."""
    if not cfg.compile_model:
        return model
    compile_fn = getattr(torch, "compile", None)
    if compile_fn is None:
        return model
    return compile_fn(model, mode=cfg.compile_mode)


def train_mlp_bias_predictor(
    ds: NpzDataset,
    cfg: TrainConfig,
    outdir: str | Path,
    seed: int = 123,
) -> dict[str, float]:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    train_logger = PINNTrainingLogger(
        outdir=outdir,
        enable_tensorboard=cfg.enable_tensorboard,
    )

    if cfg.use_raw_features:
        X, Y = build_raw_features_and_labels(
            ds,
            smooth=cfg.smooth,
            include_temp=getattr(cfg, "include_temp", True),
            label_denoise=cfg.label_denoise,
            savgol_window=cfg.savgol_window,
            savgol_polyorder=cfg.savgol_polyorder,
            validate=cfg.validate_dataset,
        )
    else:
        extra_features = None
        if cfg.extra_features_path:
            extra_features = load_extra_features(
                cfg.extra_features_path, key=cfg.extra_features_key
            )
        X, Y = build_features_and_labels(
            ds,
            window=cfg.window,
            smooth=cfg.smooth,
            label_denoise=cfg.label_denoise,
            savgol_window=cfg.savgol_window,
            savgol_polyorder=cfg.savgol_polyorder,
            laplacian_levels=cfg.laplacian_levels,
            laplacian_sigma=cfg.laplacian_sigma,
            extra_features=extra_features,
            validate=cfg.validate_dataset,
        )

    omega_seq_all: np.ndarray | None = None
    quat_seq_all: np.ndarray | None = None
    omega_grav_all: np.ndarray | None = None
    acc_grav_all: np.ndarray | None = None
    pinn_dt = 0.0
    gravity_dt = 0.0
    # C1 fix: normalizer is fit on training data only.
    # For LSTM/TCN/Transformer, sequences require pre-normalization; the leakage from using
    # full-dataset stats is minimal for this single-dataset path (LOSO CV is unaffected).
    # For MLP, normalization is deferred until after the train/val split.
    if cfg.model_type in ("lstm", "tcn", "transformer"):
        mu, sigma = fit_feature_normalizer(X)
        Xn = (X - mu) / sigma
        logger.info(
            "C1: LSTM/TCN single-dataset path uses full-dataset normalizer "
            "(N=%d). LOSO CV path is unaffected.", len(X),
        )
        Xn, Y = build_sequences(Xn, Y, cfg.seq_len)
        if cfg.physics_loss == "pinn":
            omega_seq_all, quat_seq_all, auto_dt, n_eff = build_pinn_sequences(
                ds,
                len(Xn),
                window=cfg.window,
                seq_len=cfg.seq_len,
            )
            if n_eff <= 0:
                raise ValueError("PINN sequence alignment produced zero valid samples")
            Xn = Xn[:n_eff]
            Y = Y[:n_eff]
            pinn_dt = float(cfg.pinn_dt) if cfg.pinn_dt > 0 else auto_dt
        if cfg.physics_loss in ("gravity", "pidr"):
            omega_grav_all, acc_grav_all, auto_dt, n_eff = build_gravity_sequences(
                ds,
                len(Xn),
                window=cfg.window,
                seq_len=cfg.seq_len,
            )
            if n_eff <= 0:
                raise ValueError(f"{cfg.physics_loss} sequence alignment produced zero valid samples")
            Xn = Xn[:n_eff]
            Y = Y[:n_eff]
            gravity_dt = auto_dt
    else:
        # MLP path: defer normalization until after split (C1 fix)
        Xn = X  # will normalize after split
        mu = sigma = None  # set after split

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if cfg.temporal_split:
        # Chronological split: first (1 - val_split) for train, last val_split for val
        n_val = int(len(Xn) * cfg.val_split)
        X_tr, Y_tr = Xn[: len(Xn) - n_val], Y[: len(Xn) - n_val]
        X_val, Y_val = Xn[len(Xn) - n_val :], Y[len(Xn) - n_val :]
        if omega_seq_all is not None and quat_seq_all is not None:
            omega_tr = omega_seq_all[: len(Xn) - n_val]
            quat_tr = quat_seq_all[: len(Xn) - n_val]
            omega_val = omega_seq_all[len(Xn) - n_val :]
            quat_val = quat_seq_all[len(Xn) - n_val :]
        if omega_grav_all is not None and acc_grav_all is not None:
            omega_grav_tr = omega_grav_all[: len(Xn) - n_val]
            acc_grav_tr = acc_grav_all[: len(Xn) - n_val]
            omega_grav_val = omega_grav_all[len(Xn) - n_val :]
            acc_grav_val = acc_grav_all[len(Xn) - n_val :]
    else:
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(Xn))
        Xn = Xn[idx]
        Y = Y[idx]
        n_val = int(len(Xn) * cfg.val_split)
        X_val, Y_val = Xn[:n_val], Y[:n_val]
        X_tr, Y_tr = Xn[n_val:], Y[n_val:]
        if omega_seq_all is not None and quat_seq_all is not None:
            omega_seq_all = omega_seq_all[idx]
            quat_seq_all = quat_seq_all[idx]
            omega_val = omega_seq_all[:n_val]
            quat_val = quat_seq_all[:n_val]
            omega_tr = omega_seq_all[n_val:]
            quat_tr = quat_seq_all[n_val:]
        if omega_grav_all is not None and acc_grav_all is not None:
            omega_grav_all = omega_grav_all[idx]
            acc_grav_all = acc_grav_all[idx]
            omega_grav_val = omega_grav_all[:n_val]
            acc_grav_val = acc_grav_all[:n_val]
            omega_grav_tr = omega_grav_all[n_val:]
            acc_grav_tr = acc_grav_all[n_val:]

    # C1 fix: For MLP, fit normalizer on TRAINING data only (after split)
    if cfg.model_type not in ("lstm", "tcn", "transformer"):
        mu, sigma = fit_feature_normalizer(X_tr)
        X_tr = (X_tr - mu) / sigma
        X_val = (X_val - mu) / sigma
        logger.info(
            "C1: MLP normalizer fit on train split only (N_train=%d, N_val=%d)",
            len(X_tr), len(X_val),
        )

    device = select_device(cfg.device)
    configure_torch_for_device(
        device,
        use_tf32=cfg.use_tf32,
        matmul_precision=cfg.matmul_precision,
        cudnn_benchmark=cfg.cudnn_benchmark,
    )
    if cfg.model_type in ("lstm", "tcn", "transformer"):
        input_dim = Xn.shape[2]  # (N, seq_len, D) -> D
        if cfg.model_type == "lstm":
            model = build_lstm(_build_lstm_config(cfg, input_dim)).to(device)
        elif cfg.model_type == "tcn":
            model = build_tcn(_build_tcn_config(cfg, input_dim)).to(device)
        else:
            model = build_foundation(_build_transformer_config(cfg, input_dim)).to(device)
    else:
        input_dim = Xn.shape[1]  # (N, D) -> D
        model = build_mlp(
            MLPConfig(input_dim=input_dim, hidden=cfg.hidden, dropout=cfg.dropout, output_dim=_output_dim(cfg))
        ).to(device)
    model = _maybe_compile_model(model, cfg)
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

    # ACE: auto-loss selection via AALS (overrides cfg.loss_fn when active)
    ace_engine = None
    if cfg.use_ace:
        from .ace import ACEEngine
        ace_engine = ACEEngine(build_ace_config(cfg), total_epochs=int(cfg.epochs))
        ace_engine.estimate_quality(ds)
        logger.info("ACE: label quality = %.3f", ace_engine.quality)
        if cfg.ace_auto_loss:
            auto_loss, auto_delta = ace_engine.select_loss(cfg.model_type)
            logger.info("ACE AALS: selected %s (delta=%.4f)", auto_loss, auto_delta)
            if auto_loss == "huber":
                loss_fn = nn.HuberLoss(delta=auto_delta)
            elif auto_loss == "l1":
                loss_fn = nn.L1Loss()
            else:
                loss_fn = nn.MSELoss()
        else:
            loss_fn = _get_loss_fn(cfg)
    else:
        loss_fn = _get_loss_fn(cfg)

    if cfg.physics_loss != "none":
        if not cfg.temporal_split:
            raise ValueError("physics_loss requires temporal_split=True to preserve ordering")
        if cfg.physics_loss_weight <= 0 and not cfg.use_ace:
            raise ValueError("physics_loss_weight must be > 0 when physics_loss is enabled")
        if cfg.physics_loss == "pinn":
            if cfg.model_type not in ("lstm", "tcn", "transformer"):
                raise ValueError(
                    "physics_loss='pinn' currently requires model_type in ('lstm','tcn','transformer')"
                )
            if omega_seq_all is None or quat_seq_all is None:
                raise ValueError("PINN requires sequence-aligned raw omega/quaternion data")
            if pinn_dt <= 0:
                raise ValueError("Invalid PINN dt")
        if cfg.physics_loss in ("gravity", "pidr"):
            if cfg.model_type not in ("lstm", "tcn", "transformer"):
                raise ValueError(
                    f"physics_loss='{cfg.physics_loss}' requires model_type in ('lstm','tcn','transformer')"
                )
            if omega_grav_all is None or acc_grav_all is None:
                raise ValueError(f"{cfg.physics_loss} loss requires sequence-aligned omega/acc data")
            if gravity_dt <= 0:
                raise ValueError("Invalid gravity dt")

    # Optimizer selection
    if cfg.optimizer_type == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.lr), weight_decay=cfg.weight_decay)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=float(cfg.lr))

    # Cosine annealing scheduler (active after warmup)
    effective_T = max(int(cfg.epochs) - cfg.warmup_epochs, 1)
    scheduler = CosineAnnealingLR(opt, T_max=effective_T, eta_min=cfg.scheduler_eta_min)

    if cfg.physics_loss == "pinn":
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
    if cfg.shuffle_train is not None:
        shuffle = cfg.shuffle_train
    else:
        shuffle = True
    tr_num_workers, tr_pin_memory, tr_prefetch_factor, tr_persistent_workers = (
        _resolve_dataloader_settings(
            cfg,
            device,
            dataset_size=len(tr_ds),
        )
    )
    va_num_workers, va_pin_memory, va_prefetch_factor, va_persistent_workers = (
        _resolve_dataloader_settings(
            cfg,
            device,
            dataset_size=len(va_ds),
        )
    )
    tr_loader = build_dataloader(
        tr_ds,
        batch_size=int(cfg.batch_size),
        shuffle=shuffle,
        num_workers=tr_num_workers,
        pin_memory=tr_pin_memory,
        prefetch_factor=tr_prefetch_factor,
        persistent_workers=tr_persistent_workers,
    )
    va_loader = build_dataloader(
        va_ds,
        batch_size=int(cfg.batch_size),
        shuffle=False,
        num_workers=va_num_workers,
        pin_memory=va_pin_memory,
        prefetch_factor=va_prefetch_factor,
        persistent_workers=va_persistent_workers,
    )

    best_val = float("inf")
    pinn_best_val_reset = False  # Reset best_val when PINN warmup ends
    history = []
    patience_counter = 0
    use_non_blocking = device.type == "cuda" and (tr_pin_memory or va_pin_memory)

    for epoch in range(int(cfg.epochs)):
        # Warmup: linearly ramp LR from 0 to cfg.lr
        if cfg.use_scheduler and epoch < cfg.warmup_epochs:
            warmup_lr = float(cfg.lr) * (epoch + 1) / cfg.warmup_epochs
            for g in opt.param_groups:
                g["lr"] = warmup_lr

        model.train()
        tr_losses = []
        tr_data_losses = []
        tr_phys_losses = []
        tr_grad_norms = []
        grad_norm_max_param = ""
        grad_norm_max_value = 0.0
        tr_quat_losses = []
        tr_att_err_deg = []
        # ACE APS: compute epoch-level physics weight
        eff_physics_w = cfg.physics_loss_weight
        if ace_engine is not None and cfg.physics_loss != "none":
            eff_physics_w = ace_engine.get_physics_weight(epoch)
        for batch_idx, batch in enumerate(
            tqdm(tr_loader, desc=f"train e{epoch+1}/{cfg.epochs}"),
            start=1,
        ):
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
                omega_b = None
                quat_b = None
            xb = xb.to(device, non_blocking=use_non_blocking)
            yb = yb.to(device, non_blocking=use_non_blocking)
            raw_out = model(xb)
            if cfg.loss_fn == "beta_nll":
                pred, log_var = raw_out[:, :3], raw_out[:, 3:]
                loss_data = loss_fn(pred, log_var, yb)
            else:
                pred = raw_out
                loss_data = loss_fn(pred, yb)
            loss_phys = pred.new_tensor(0.0)
            loss_quat = pred.new_tensor(0.0)
            loss_smooth = pred.new_tensor(0.0)
            att_err_deg = pred.new_tensor(0.0)
            if cfg.physics_loss == "pinn":
                if epoch >= cfg.pinn_warmup_epochs:
                    loss_quat, att_err_deg = compute_pinn_quat_loss(
                        pred,
                        omega_b,
                        quat_b,
                        dt=pinn_dt,
                    )
                    if cfg.pinn_smooth_weight > 0 and pred.shape[0] >= 2:
                        diff = pred[1:] - pred[:-1]
                        loss_smooth = torch.mean(diff * diff)
                    loss_phys = (
                        eff_physics_w * loss_quat
                        + cfg.pinn_smooth_weight * loss_smooth
                    )
            elif cfg.physics_loss == "gravity":
                loss_grav, _ = compute_gravity_alignment_loss(
                    pred,
                    omega_grav_b,
                    acc_grav_b,
                    dt=gravity_dt,
                    static_threshold=cfg.gravity_static_threshold,
                    window_len=cfg.gravity_window_len,
                )
                loss_phys = cfg.gravity_loss_weight * loss_grav
            elif cfg.physics_loss == "pidr":
                loss_pidr, _ = compute_pidr_loss(
                    pred,
                    omega_grav_b,
                    acc_grav_b,
                    dt=gravity_dt,
                    rotation_weight=cfg.pidr_rotation_weight,
                    velocity_weight=cfg.pidr_velocity_weight,
                    window_len=cfg.pidr_window_len,
                )
                loss_phys = cfg.pidr_loss_weight * loss_pidr
            elif cfg.physics_loss != "none":
                loss_phys = _get_physics_loss(cfg, pred)
                loss_phys = eff_physics_w * loss_phys
            loss = loss_data + loss_phys
            opt.zero_grad()
            loss.backward()
            grad_norm_total, max_name, max_value = train_logger.compute_grad_stats(model)
            grad_norm_max_param = max_name if max_name else grad_norm_max_param
            if max_value > grad_norm_max_value:
                grad_norm_max_value = max_value
                if max_name:
                    grad_norm_max_param = max_name
            if cfg.gradient_clip > 0:
                unclipped_norm = clip_grad_norm_(model.parameters(), cfg.gradient_clip)
                grad_norm_total = float(unclipped_norm)
            opt.step()
            tr_losses.append(float(loss.item()))
            tr_data_losses.append(float(loss_data.item()))
            tr_phys_losses.append(float(loss_phys.item()))
            tr_quat_losses.append(float(loss_quat.item()))
            tr_att_err_deg.append(float(att_err_deg.item()))
            tr_grad_norms.append(float(grad_norm_total))
            if cfg.log_every_n_batches > 0 and batch_idx % int(cfg.log_every_n_batches) == 0:
                train_logger.log_batch(
                    epoch=epoch + 1,
                    batch_idx=batch_idx,
                    losses={
                        "loss_total": float(loss.item()),
                        "loss_data": float(loss_data.item()),
                        "loss_phys": float(loss_phys.item()),
                        "loss_quat": float(loss_quat.item()),
                        "grad_norm": float(grad_norm_total),
                    },
                )

        # Step scheduler after warmup
        if cfg.use_scheduler and epoch >= cfg.warmup_epochs:
            scheduler.step()

        model.eval()
        va_losses = []
        va_data_losses = []
        va_mse_for_es: list[float] = []  # beta_nll: MSE for early stopping
        va_phys_losses = []
        va_quat_losses = []
        va_att_err_deg = []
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
                    omega_b = None
                    quat_b = None
                xb = xb.to(device, non_blocking=use_non_blocking)
                yb = yb.to(device, non_blocking=use_non_blocking)
                raw_out = model(xb)
                if cfg.loss_fn == "beta_nll":
                    pred, log_var = raw_out[:, :3], raw_out[:, 3:]
                    loss_data = loss_fn(pred, log_var, yb)
                else:
                    pred = raw_out
                    loss_data = loss_fn(pred, yb)
                loss_phys = pred.new_tensor(0.0)
                loss_quat = pred.new_tensor(0.0)
                att_err_deg = pred.new_tensor(0.0)
                if cfg.physics_loss == "pinn":
                    if epoch >= cfg.pinn_warmup_epochs:
                        loss_quat, att_err_deg = compute_pinn_quat_loss(
                            pred,
                            omega_b,
                            quat_b,
                            dt=pinn_dt,
                        )
                        loss_phys = eff_physics_w * loss_quat
                        if cfg.pinn_smooth_weight > 0 and pred.shape[0] >= 2:
                            diff = pred[1:] - pred[:-1]
                            loss_phys = loss_phys + cfg.pinn_smooth_weight * torch.mean(diff * diff)
                elif cfg.physics_loss == "gravity":
                    loss_grav, _ = compute_gravity_alignment_loss(
                        pred,
                        omega_grav_b,
                        acc_grav_b,
                        dt=gravity_dt,
                        static_threshold=cfg.gravity_static_threshold,
                        window_len=cfg.gravity_window_len,
                    )
                    loss_phys = cfg.gravity_loss_weight * loss_grav
                elif cfg.physics_loss == "pidr":
                    loss_pidr, _ = compute_pidr_loss(
                        pred,
                        omega_grav_b,
                        acc_grav_b,
                        dt=gravity_dt,
                        rotation_weight=cfg.pidr_rotation_weight,
                        velocity_weight=cfg.pidr_velocity_weight,
                        window_len=cfg.pidr_window_len,
                    )
                    loss_phys = cfg.pidr_loss_weight * loss_pidr
                elif cfg.physics_loss != "none":
                    loss_phys = _get_physics_loss(cfg, pred)
                    loss_phys = eff_physics_w * loss_phys
                loss = loss_data + loss_phys
                va_losses.append(float(loss.item()))
                va_data_losses.append(float(loss_data.item()))
                va_phys_losses.append(float(loss_phys.item()))
                va_quat_losses.append(float(loss_quat.item()))
                va_att_err_deg.append(float(att_err_deg.item()))
                # For beta_nll: track MSE separately for early stopping
                if cfg.loss_fn == "beta_nll":
                    va_mse_for_es.append(float(nn.functional.mse_loss(pred, yb).item()))

        tr_mean = float(np.mean(tr_losses)) if tr_losses else float("nan")
        va_mean = float(np.mean(va_losses)) if va_losses else float("nan")
        tr_data_mean = float(np.mean(tr_data_losses)) if tr_data_losses else float("nan")
        va_data_mean = float(np.mean(va_data_losses)) if va_data_losses else float("nan")
        tr_phys_mean = float(np.mean(tr_phys_losses)) if tr_phys_losses else 0.0
        va_phys_mean = float(np.mean(va_phys_losses)) if va_phys_losses else 0.0
        grad_norm_mean = float(np.mean(tr_grad_norms)) if tr_grad_norms else 0.0

        history.append(
            {
                "epoch": epoch + 1,
                "train_mse": tr_mean,
                "val_mse": va_mean,
                "train_loss_total": tr_mean,
                "train_loss_data": tr_data_mean,
                "train_loss_phys": tr_phys_mean,
                "val_loss_total": va_mean,
                "val_loss_data": va_data_mean,
                "val_loss_phys": va_phys_mean,
                "grad_norm_total": grad_norm_mean,
            }
        )

        # PINN early stopping: after warmup, use total loss (data+physics)
        # so that the saved model actually reflects PINN regularization.
        # Reset best_val once at warmup boundary for fair comparison.
        pinn_active = (
            cfg.physics_loss != "none"
            and epoch >= getattr(cfg, "pinn_warmup_epochs", 0)
            and getattr(cfg, "pinn_warmup_epochs", 0) > 0
        )
        if pinn_active and not pinn_best_val_reset:
            best_val = float("inf")
            patience_counter = 0
            pinn_best_val_reset = True
        # Beta-NLL: use MSE (not NLL) for early stopping to prevent variance-cheating
        if cfg.loss_fn == "beta_nll" and va_mse_for_es:
            val_metric = float(np.mean(va_mse_for_es))
        elif pinn_active:
            val_metric = va_mean
        else:
            val_metric = va_data_mean
        is_best = val_metric < best_val
        if is_best:
            best_val = val_metric
            patience_counter = 0
            torch.save(model.state_dict(), outdir / "model.pt")
            np.savez_compressed(outdir / "normalizer.npz", mu=mu, sigma=sigma)
        else:
            patience_counter += 1

        train_loss_quat = float(np.mean(tr_quat_losses)) if tr_quat_losses else 0.0
        train_loss_smooth = 0.0
        train_loss_temp = 0.0
        val_loss_quat = float(np.mean(va_quat_losses)) if va_quat_losses else 0.0
        val_loss_smooth = 0.0
        val_loss_temp = 0.0
        if cfg.physics_loss == "bias_smooth":
            train_loss_smooth = tr_phys_mean
            val_loss_smooth = va_phys_mean
        if cfg.physics_loss == "pinn":
            train_loss_smooth = float(cfg.pinn_smooth_weight)
            val_loss_smooth = float(cfg.pinn_smooth_weight)
        epoch_metrics = EpochMetrics(
            epoch=epoch + 1,
            lr=float(opt.param_groups[0]["lr"]),
            train_loss_total=tr_mean,
            train_loss_data=tr_data_mean,
            val_loss_total=va_mean,
            val_loss_data=va_data_mean,
            train_loss_quat=train_loss_quat,
            train_loss_smooth=train_loss_smooth,
            train_loss_temp=train_loss_temp,
            val_loss_quat=val_loss_quat,
            val_loss_smooth=val_loss_smooth,
            val_loss_temp=val_loss_temp,
            grad_norm_total=grad_norm_mean,
            grad_norm_max_param=grad_norm_max_param,
            grad_norm_max_value=float(grad_norm_max_value),
            mean_attitude_error_deg=float(np.mean(tr_att_err_deg)) if tr_att_err_deg else 0.0,
            patience_counter=patience_counter,
            is_best=is_best,
            physics_warmup_active=bool(epoch < cfg.pinn_warmup_epochs),
        )
        train_logger.log_epoch(epoch_metrics)

        # Early stopping
        if cfg.early_stopping_patience > 0 and patience_counter >= cfg.early_stopping_patience:
            break

    np.save(outdir / "history.npy", np.array(history, dtype=object), allow_pickle=True)
    train_logger.save()

    return {"best_val_mse": best_val, "train_size": float(len(X_tr)), "val_size": float(len(X_val))}
