from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .dataset import (
    NpzDataset,
    build_features_and_labels,
    build_sequences,
    load_extra_features,
)
from .kinematics import integrate_quat, quat_angle_error
from .models.foundation import FoundationConfig, build_foundation
from .models.lstm import LSTMConfig, build_lstm
from .models.mlp import MLPConfig, build_mlp
from .models.tcn import TCNConfig, build_tcn
from .training import configure_torch_for_device, select_device


@dataclass
class EvalConfig:
    window: int
    hidden: list[int]
    dropout: float
    device: str
    plot: bool
    smooth: float = 0.1
    model_type: str = "mlp"  # "mlp" | "lstm" | "tcn" | "transformer"
    seq_len: int = 50  # for LSTM only
    lstm_hidden: int = 64  # LSTM hidden size
    lstm_layers: int = 2  # LSTM num layers
    # --- LSTM v2 fields (defaults = v1 off for checkpoint compat) ---
    lstm_use_layer_norm: bool = False
    lstm_use_residual: bool = False
    lstm_pooling: str = "last"
    lstm_attention_dim: int = 64
    lstm_input_dropout: float = 0.0
    # --- TCN fields ---
    tcn_num_channels: list[int] = field(
        default_factory=lambda: [32, 64, 64, 128, 128]
    )
    tcn_kernel_size: int = 3
    tcn_causal: bool = False
    tcn_pooling: str = "attention"
    tcn_attention_dim: int = 64
    # --- Preprocessing ---
    label_denoise: str = "ema"
    savgol_window: int = 31
    savgol_polyorder: int = 3
    laplacian_levels: int = 0
    laplacian_sigma: float = 2.0
    extra_features_path: str = ""
    extra_features_key: str = "extra_features"
    validate_dataset: bool = True
    # --- Transformer architecture ---
    transformer_d_model: int = 128
    transformer_n_heads: int = 4
    transformer_n_layers: int = 4
    transformer_d_ff: int = 0  # 0 = 4 * d_model
    transformer_max_seq_len: int = 1024
    transformer_use_cls_token: bool = True
    # --- Foundation model fields (legacy) ---
    foundation_d_model: int | None = None
    foundation_n_heads: int | None = None
    foundation_n_layers: int | None = None
    foundation_use_cls_token: bool = True
    foundation_batch_size: int = 256


def evaluate_drift(
    ds: NpzDataset,
    cfg: EvalConfig,
    ckpt: str | Path,
    normalizer: str | Path,
    outdir: str | Path,
) -> dict[str, float]:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    extra_features = None
    if cfg.extra_features_path:
        extra_features = load_extra_features(
            cfg.extra_features_path, key=cfg.extra_features_key
        )
    X, _Y = build_features_and_labels(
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
    norm = np.load(str(normalizer))
    mu, sigma = norm["mu"], norm["sigma"]
    Xn = (X - mu) / sigma

    # Build sequences if using LSTM or TCN
    if cfg.model_type in ("lstm", "tcn", "transformer"):
        Xn_seq, _Y_seq = build_sequences(Xn, _Y, cfg.seq_len)
    else:
        Xn_seq = Xn

    device = select_device(cfg.device)
    if cfg.model_type in ("lstm", "tcn", "transformer"):
        input_dim = Xn_seq.shape[2]  # (N, seq_len, D) -> D
        if cfg.model_type == "lstm":
            model = build_lstm(
                LSTMConfig(
                    input_dim=input_dim,
                    hidden_size=cfg.lstm_hidden,
                    num_layers=cfg.lstm_layers,
                    dropout=cfg.dropout,
                    output_dim=3,
                    use_layer_norm=cfg.lstm_use_layer_norm,
                    use_residual=cfg.lstm_use_residual,
                    pooling=cfg.lstm_pooling,
                    attention_dim=cfg.lstm_attention_dim,
                    input_dropout=cfg.lstm_input_dropout,
                )
            ).to(device)
        elif cfg.model_type == "tcn":
            model = build_tcn(
                TCNConfig(
                    input_dim=input_dim,
                    output_dim=3,
                    num_channels=list(cfg.tcn_num_channels),
                    kernel_size=cfg.tcn_kernel_size,
                    dropout=cfg.dropout,
                    causal=cfg.tcn_causal,
                    pooling=cfg.tcn_pooling,
                    attention_dim=cfg.tcn_attention_dim,
                )
            ).to(device)
        else:
            model = build_foundation(
                FoundationConfig(
                    input_dim=input_dim,
                    d_model=cfg.transformer_d_model,
                    n_heads=cfg.transformer_n_heads,
                    n_layers=cfg.transformer_n_layers,
                    d_ff=cfg.transformer_d_ff,
                    dropout=cfg.dropout,
                    max_seq_len=cfg.transformer_max_seq_len,
                    output_dim=3,
                    use_cls_token=cfg.transformer_use_cls_token,
                )
            ).to(device)
    else:
        input_dim = Xn_seq.shape[1]  # (N, D) -> D
        model = build_mlp(
            MLPConfig(input_dim=input_dim, hidden=cfg.hidden, dropout=cfg.dropout, output_dim=3)
        ).to(device)

    state = torch.load(str(ckpt), map_location=device)
    model.load_state_dict(state)
    model.eval()

    with torch.no_grad():
        pred = model(torch.from_numpy(Xn_seq).float().to(device)).cpu().numpy()

    n = ds.t.shape[0]
    bias_hat = np.zeros((n, 3), dtype=np.float64)

    if cfg.model_type in ("lstm", "tcn", "transformer"):
        # LSTM/TCN predictions start at (window - 1) + (seq_len - 1)
        start_k = cfg.window - 1 + cfg.seq_len - 1
    else:
        # MLP predictions start at window - 1
        start_k = cfg.window - 1

    bias_hat[start_k:] = pred.astype(np.float64)
    # Hold the first prediction constant for early steps (avoids a discontinuity)
    bias_hat[:start_k] = bias_hat[start_k]

    omega_corr = ds.omega_meas - bias_hat

    dt = float(ds.t[1] - ds.t[0])
    q0 = ds.quat_true[0]
    q_base = integrate_quat(ds.omega_meas, dt, q0=q0)
    q_corr = integrate_quat(omega_corr, dt, q0=q0)

    e_base = quat_angle_error(q_base, ds.quat_true)
    e_corr = quat_angle_error(q_corr, ds.quat_true)

    base_deg = np.degrees(e_base)
    corr_deg = np.degrees(e_corr)

    baseline_final = float(base_deg[-1])
    corrected_final = float(corr_deg[-1])
    baseline_rms = float(np.sqrt(np.mean(base_deg**2)))
    corrected_rms = float(np.sqrt(np.mean(corr_deg**2)))
    improvement = 100.0 * (baseline_final - corrected_final) / max(baseline_final, 1e-9)

    metrics = {
        "baseline_final_deg": baseline_final,
        "corrected_final_deg": corrected_final,
        "baseline_rms_deg": baseline_rms,
        "corrected_rms_deg": corrected_rms,
        "improvement_pct": float(improvement),
    }
    (outdir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    if cfg.plot:
        import matplotlib.pyplot as plt

        plt.figure(figsize=(10, 4))
        plt.plot(ds.t, base_deg, label="baseline")
        plt.plot(ds.t, corr_deg, label="corrected")
        plt.xlabel("time (s)")
        plt.ylabel("attitude error (deg)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(outdir / "attitude_error.png", dpi=160)
        plt.close()

    return metrics


def _infer_foundation_layers(state: dict) -> int | None:
    indices: set[int] = set()
    for key in state.keys():
        if not key.startswith("encoder.layers."):
            continue
        parts = key.split(".")
        if len(parts) > 2 and parts[2].isdigit():
            indices.add(int(parts[2]))
    if not indices:
        return None
    return max(indices) + 1


def evaluate_foundation_drift(
    ds: NpzDataset,
    cfg: EvalConfig,
    ckpt: str | Path,
    normalizer: str | Path,
    outdir: str | Path,
) -> dict[str, float]:
    """Evaluate foundation model (LoRA fine-tuned) on drift reduction.

    Args:
        ds: NpzDataset with IMU data.
        cfg: EvalConfig (window used as seq_len).
        ckpt: Path to fine-tuned model checkpoint (model.pt).
        normalizer: Path to normalizer (unused, but required for API consistency).
        outdir: Output directory for metrics and plots.

    Returns:
        Dictionary with evaluation metrics.
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    ckpt_path = Path(ckpt)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    normalizer_path = Path(normalizer)
    if not normalizer_path.exists():
        raise FileNotFoundError(f"Normalizer not found: {normalizer_path}")

    seq_len = int(cfg.window)
    n = int(ds.t.shape[0])
    if n < seq_len:
        raise ValueError("Dataset length shorter than seq_len")

    # Prepare raw 6-dim sequences: [omega_meas, acc_true]
    raw = np.concatenate([ds.omega_meas, ds.acc_true], axis=1).astype(np.float32)
    n_seq = n - seq_len + 1

    X = np.zeros((n_seq, seq_len, 6), dtype=np.float32)
    for i in range(n_seq):
        X[i] = raw[i : i + seq_len]

    # Infer model configuration
    state = torch.load(str(ckpt_path), map_location="cpu")
    d_model = cfg.foundation_d_model
    if d_model is None and cfg.hidden:
        d_model = int(cfg.hidden[0])
    if d_model is None and "input_proj.weight" in state:
        d_model = int(state["input_proj.weight"].shape[0])
    if d_model is None:
        raise ValueError("Unable to infer d_model for foundation model")

    n_heads = cfg.foundation_n_heads or 4
    if d_model % n_heads != 0:
        n_heads = 1

    n_layers = cfg.foundation_n_layers
    if n_layers is None:
        n_layers = _infer_foundation_layers(state) or 4

    # Build model
    foundation_cfg = FoundationConfig(
        input_dim=6,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        max_seq_len=seq_len + 1,
        output_dim=3,
        use_cls_token=cfg.foundation_use_cls_token,
    )
    device_obj = select_device(cfg.device)
    configure_torch_for_device(device_obj)
    model = build_foundation(foundation_cfg).to(device_obj)

    # Load checkpoint
    if "pos_embed" in state:
        src = state["pos_embed"]
        tgt = model.pos_embed
        if src.shape != tgt.shape:
            min_len = min(src.shape[1], tgt.shape[1])
            with torch.no_grad():
                tgt[:, :min_len, :] = src[:, :min_len, :]
            state = {k: v for k, v in state.items() if k != "pos_embed"}
    model.load_state_dict(state, strict=False)
    model.eval()

    # Predict bias for each sequence
    batch_size = max(int(cfg.foundation_batch_size), 1)
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, n_seq, batch_size):
            xb = torch.from_numpy(X[i : i + batch_size]).float().to(device_obj)
            preds.append(model(xb).cpu().numpy())
    pred = np.concatenate(preds, axis=0)

    # Align predictions: start at seq_len - 1
    bias_hat = np.zeros((n, 3), dtype=np.float64)
    start_k = seq_len - 1
    bias_hat[start_k:] = pred.astype(np.float64)
    # Hold first prediction constant for early steps
    bias_hat[:start_k] = bias_hat[start_k]

    # Correct gyro measurements
    omega_corr = ds.omega_meas - bias_hat

    # Integrate attitude
    dt = float(ds.t[1] - ds.t[0])
    q0 = ds.quat_true[0]
    q_base = integrate_quat(ds.omega_meas, dt, q0=q0)
    q_corr = integrate_quat(omega_corr, dt, q0=q0)

    # Compute errors
    e_base = quat_angle_error(q_base, ds.quat_true)
    e_corr = quat_angle_error(q_corr, ds.quat_true)

    base_deg = np.degrees(e_base)
    corr_deg = np.degrees(e_corr)

    baseline_final = float(base_deg[-1])
    corrected_final = float(corr_deg[-1])
    baseline_rms = float(np.sqrt(np.mean(base_deg**2)))
    corrected_rms = float(np.sqrt(np.mean(corr_deg**2)))
    improvement = 100.0 * (baseline_final - corrected_final) / max(baseline_final, 1e-9)

    metrics = {
        "baseline_final_deg": baseline_final,
        "corrected_final_deg": corrected_final,
        "baseline_rms_deg": baseline_rms,
        "corrected_rms_deg": corrected_rms,
        "improvement_pct": float(improvement),
    }
    (outdir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    if cfg.plot:
        import matplotlib.pyplot as plt

        plt.figure(figsize=(10, 4))
        plt.plot(ds.t, base_deg, label="baseline")
        plt.plot(ds.t, corr_deg, label="corrected")
        plt.xlabel("time (s)")
        plt.ylabel("attitude error (deg)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(outdir / "attitude_error.png", dpi=160)
        plt.close()

    return metrics


def load_metrics(path: str | Path) -> dict[str, float]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
