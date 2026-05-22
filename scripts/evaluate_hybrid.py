#!/usr/bin/env python3
"""Evaluate Hybrid ML+ESKF filter and compare with baselines.

Compares four approaches:
1. Dead-reckoning (gyro only, no correction)
2. ESKF only (gyro + accel, no ML)
3. ML only (current evaluate_drift approach)
4. Hybrid (gyro + accel + ML)

Usage:
    python scripts/evaluate_hybrid.py \\
        --data data/demo_imu.npz \\
        --model runs/demo/model.pt \\
        --normalizer runs/demo/normalizer.npz \\
        --config configs/demo.yaml \\
        --outdir runs/hybrid_eval
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from mems_ai_calibration.dataset import (
    NpzDataset,
    build_features_and_labels,
    build_sequences,
    load_extra_features,
)
from mems_ai_calibration.filters.eskf import ESKF, ESKFConfig
from mems_ai_calibration.filters.hybrid_eskf import HybridESKF, HybridESKFConfig
from mems_ai_calibration.kinematics import integrate_quat, quat_angle_error
from mems_ai_calibration.models.foundation import FoundationConfig, build_foundation
from mems_ai_calibration.models.lstm import LSTMConfig, build_lstm
from mems_ai_calibration.models.mlp import MLPConfig, build_mlp
from mems_ai_calibration.models.tcn import TCNConfig, build_tcn
from mems_ai_calibration.training import select_device


def load_config(cfg_path: str | Path) -> dict:
    """Load YAML configuration file."""
    with open(cfg_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def generate_ml_predictions(
    ds: NpzDataset,
    model_path: str | Path,
    normalizer_path: str | Path,
    window: int,
    smooth: float,
    device: str,
    model_type: str = "mlp",
    seq_len: int = 50,
    lstm_hidden: int = 64,
    lstm_layers: int = 2,
    dropout: float = 0.1,
    *,
    tcn_num_channels: list[int] | None = None,
    tcn_kernel_size: int = 3,
    tcn_pooling: str = "attention",
    transformer_d_model: int = 128,
    transformer_n_heads: int = 4,
    transformer_n_layers: int = 2,
    transformer_d_ff: int = 512,
    transformer_max_seq_len: int = 1024,
    label_denoise: str = "ema",
    savgol_window: int = 31,
    savgol_polyorder: int = 3,
    laplacian_levels: int = 0,
    laplacian_sigma: float = 2.0,
    extra_features_path: str = "",
    extra_features_key: str = "extra_features",
    validate_dataset: bool = True,
) -> np.ndarray:
    """Generate ML bias predictions for all timesteps.

    Args:
        ds: Dataset
        model_path: Path to trained model checkpoint
        normalizer_path: Path to feature normalizer
        window: Feature window size
        smooth: EMA smoothing for labels (unused in inference)
        device: Device string
        model_type: "mlp" | "lstm" | "tcn" | "transformer"
        seq_len: Sequence length for temporal models
        lstm_hidden: LSTM hidden size
        lstm_layers: LSTM number of layers
        dropout: Dropout rate

    Returns:
        ml_bias: (N, 3) ML predictions for all timesteps
    """
    # Build features
    extra_features = None
    if extra_features_path:
        extra_features = load_extra_features(extra_features_path, key=extra_features_key)
    X, _Y = build_features_and_labels(
        ds,
        window=window,
        smooth=smooth,
        label_denoise=label_denoise,
        savgol_window=savgol_window,
        savgol_polyorder=savgol_polyorder,
        laplacian_levels=laplacian_levels,
        laplacian_sigma=laplacian_sigma,
        extra_features=extra_features,
        validate=validate_dataset,
    )
    norm = np.load(str(normalizer_path))
    mu, sigma = norm["mu"], norm["sigma"]
    Xn = (X - mu) / sigma

    # Build sequences for temporal models
    if model_type in ("lstm", "tcn", "transformer"):
        Xn_seq, _Y_seq = build_sequences(Xn, _Y, seq_len)
    else:
        Xn_seq = Xn

    # Load model
    dev = select_device(device)
    if model_type == "lstm":
        input_dim = Xn_seq.shape[2]
        model = build_lstm(
            LSTMConfig(
                input_dim=input_dim,
                hidden_size=lstm_hidden,
                num_layers=lstm_layers,
                dropout=dropout,
                output_dim=3,
            )
        ).to(dev)
    elif model_type == "tcn":
        input_dim = Xn_seq.shape[2]
        model = build_tcn(
            TCNConfig(
                input_dim=input_dim,
                output_dim=3,
                num_channels=tcn_num_channels or [32, 64, 64, 128, 128],
                kernel_size=tcn_kernel_size,
                dropout=dropout,
                pooling=tcn_pooling,
            )
        ).to(dev)
    elif model_type == "transformer":
        input_dim = Xn_seq.shape[2]
        model = build_foundation(
            FoundationConfig(
                input_dim=input_dim,
                d_model=transformer_d_model,
                n_heads=transformer_n_heads,
                n_layers=transformer_n_layers,
                d_ff=transformer_d_ff,
                dropout=dropout,
                max_seq_len=transformer_max_seq_len,
                output_dim=3,
            )
        ).to(dev)
    else:
        input_dim = Xn_seq.shape[1]
        model = build_mlp(
            MLPConfig(input_dim=input_dim, hidden=[64, 64], dropout=dropout, output_dim=3)
        ).to(dev)

    state = torch.load(str(model_path), map_location=dev)
    model.load_state_dict(state)
    model.eval()

    # Generate predictions
    with torch.no_grad():
        pred = model(torch.from_numpy(Xn_seq).float().to(dev)).cpu().numpy()

    # Align predictions with original timesteps
    n = ds.t.shape[0]
    ml_bias = np.zeros((n, 3), dtype=np.float64)

    if model_type in ("lstm", "tcn", "transformer"):
        start_k = window - 1 + seq_len - 1
    else:
        start_k = window - 1

    ml_bias[start_k:] = pred.astype(np.float64)
    # Hold first prediction constant for early steps
    ml_bias[:start_k] = ml_bias[start_k]

    return ml_bias


def evaluate_all_methods(
    ds: NpzDataset,
    ml_bias: np.ndarray,
    dt: float,
    eskf_cfg: ESKFConfig,
    hybrid_cfg: HybridESKFConfig,
) -> dict[str, dict[str, float]]:
    """Evaluate all four methods and return metrics.

    Args:
        ds: Dataset with ground truth
        ml_bias: ML predictions (N, 3)
        dt: Time step
        eskf_cfg: ESKF configuration
        hybrid_cfg: Hybrid ESKF configuration

    Returns:
        Dictionary with metrics for each method
    """
    results = {}
    q0 = ds.quat_true[0]

    # 1. Dead-reckoning (gyro only)
    q_dead = integrate_quat(ds.omega_meas, dt, q0=q0)
    e_dead = quat_angle_error(q_dead, ds.quat_true)
    dead_deg = np.degrees(e_dead)

    results["dead_reckoning"] = {
        "final_error_deg": float(dead_deg[-1]),
        "rms_error_deg": float(np.sqrt(np.mean(dead_deg**2))),
        "max_error_deg": float(np.max(dead_deg)),
    }

    # 2. ESKF only (gyro + accel)
    eskf = ESKF(eskf_cfg)
    q_eskf = eskf.run(ds.omega_meas, ds.acc_true, dt, q0=q0)
    e_eskf = quat_angle_error(q_eskf, ds.quat_true)
    eskf_deg = np.degrees(e_eskf)

    results["eskf_only"] = {
        "final_error_deg": float(eskf_deg[-1]),
        "rms_error_deg": float(np.sqrt(np.mean(eskf_deg**2))),
        "max_error_deg": float(np.max(eskf_deg)),
    }

    # 3. ML only (direct bias correction)
    omega_ml_corr = ds.omega_meas - ml_bias
    q_ml = integrate_quat(omega_ml_corr, dt, q0=q0)
    e_ml = quat_angle_error(q_ml, ds.quat_true)
    ml_deg = np.degrees(e_ml)

    results["ml_only"] = {
        "final_error_deg": float(ml_deg[-1]),
        "rms_error_deg": float(np.sqrt(np.mean(ml_deg**2))),
        "max_error_deg": float(np.max(ml_deg)),
    }

    # 4. Hybrid (gyro + accel + ML)
    hybrid = HybridESKF(hybrid_cfg)
    q_hybrid = hybrid.run(ds.omega_meas, ds.acc_true, ml_bias, dt, q0=q0)
    e_hybrid = quat_angle_error(q_hybrid, ds.quat_true)
    hybrid_deg = np.degrees(e_hybrid)

    results["hybrid"] = {
        "final_error_deg": float(hybrid_deg[-1]),
        "rms_error_deg": float(np.sqrt(np.mean(hybrid_deg**2))),
        "max_error_deg": float(np.max(hybrid_deg)),
    }

    # Store trajectories for plotting
    results["_trajectories"] = {
        "t": ds.t,
        "dead_reckoning": dead_deg,
        "eskf_only": eskf_deg,
        "ml_only": ml_deg,
        "hybrid": hybrid_deg,
    }

    return results


def compute_improvements(results: dict) -> dict[str, float]:
    """Compute improvement percentages relative to dead-reckoning."""
    baseline = results["dead_reckoning"]["final_error_deg"]
    improvements = {}

    for method in ["eskf_only", "ml_only", "hybrid"]:
        corrected = results[method]["final_error_deg"]
        pct = 100.0 * (baseline - corrected) / max(baseline, 1e-9)
        improvements[f"{method}_improvement_pct"] = float(pct)

    return improvements


def plot_comparison(results: dict, outdir: Path) -> None:
    """Plot attitude error comparison for all methods."""
    traj = results["_trajectories"]
    t = traj["t"]

    plt.figure(figsize=(12, 6))

    plt.plot(t, traj["dead_reckoning"], label="Dead-reckoning", linestyle="--", alpha=0.7)
    plt.plot(t, traj["eskf_only"], label="ESKF only", linestyle="-.", alpha=0.7)
    plt.plot(t, traj["ml_only"], label="ML only", alpha=0.8)
    plt.plot(t, traj["hybrid"], label="Hybrid ML+ESKF", linewidth=2)

    plt.xlabel("Time (s)")
    plt.ylabel("Attitude error (deg)")
    plt.title("Attitude Error Comparison: All Methods")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(outdir / "attitude_error_comparison.png", dpi=160)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Evaluate Hybrid ML+ESKF filter")
    parser.add_argument("--data", type=str, required=True, help="Path to dataset (.npz)")
    parser.add_argument("--model", type=str, required=True, help="Path to trained model (.pt)")
    parser.add_argument(
        "--normalizer", type=str, required=True, help="Path to normalizer (.npz)"
    )
    parser.add_argument("--config", type=str, required=True, help="Path to config (.yaml)")
    parser.add_argument("--outdir", type=str, required=True, help="Output directory")
    parser.add_argument("--device", type=str, default="auto", help="Device (auto|cpu|cuda)")
    parser.add_argument(
        "--ml-noise-std", type=float, default=0.001, help="ML bias noise std (rad/s)"
    )

    args = parser.parse_args()

    # Load data and config
    ds = NpzDataset.load(args.data)
    cfg = load_config(args.config)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"Loaded dataset: {len(ds.t)} samples, dt={ds.t[1] - ds.t[0]:.4f}s")

    # Generate ML predictions
    print("Generating ML predictions...")
    # Detect model type from config (unified baseline stores model_type directly)
    if "model_type" in cfg:
        model_type = cfg["model_type"]
    elif "lstm" in cfg:
        model_type = "lstm"
    elif "tcn" in cfg:
        model_type = "tcn"
    elif "transformer" in cfg:
        model_type = "transformer"
    else:
        model_type = "mlp"

    # Get model-specific config section
    model_cfg = cfg.get(model_type, cfg.get("mlp", {}))
    preprocess_cfg = cfg.get("preprocess", {})
    tcn_cfg = cfg.get("tcn", {})
    transformer_cfg = cfg.get("transformer", {})

    ml_bias = generate_ml_predictions(
        ds=ds,
        model_path=args.model,
        normalizer_path=args.normalizer,
        window=model_cfg.get("window", cfg.get("train", {}).get("window", 25)),
        smooth=model_cfg.get("smooth", 0.1),
        device=args.device,
        model_type=model_type,
        seq_len=cfg.get("seq_len", cfg.get("lstm", {}).get("seq_len", 50)),
        lstm_hidden=cfg.get("lstm_hidden", cfg.get("lstm", {}).get("hidden", 64)),
        lstm_layers=cfg.get("lstm_layers", cfg.get("lstm", {}).get("layers", 2)),
        dropout=model_cfg.get("dropout", cfg.get("dropout", 0.1)),
        tcn_num_channels=tcn_cfg.get("num_channels", cfg.get("tcn_num_channels")),
        tcn_kernel_size=int(tcn_cfg.get("kernel_size", cfg.get("tcn_kernel_size", 3))),
        tcn_pooling=str(tcn_cfg.get("pooling", cfg.get("tcn_pooling", "attention"))),
        transformer_d_model=int(transformer_cfg.get("d_model", cfg.get("transformer_d_model", 128))),
        transformer_n_heads=int(transformer_cfg.get("n_heads", cfg.get("transformer_n_heads", 4))),
        transformer_n_layers=int(transformer_cfg.get("n_layers", cfg.get("transformer_n_layers", 2))),
        transformer_d_ff=int(transformer_cfg.get("d_ff", cfg.get("transformer_d_ff", 512))),
        transformer_max_seq_len=int(transformer_cfg.get("max_seq_len", cfg.get("transformer_max_seq_len", 1024))),
        label_denoise=str(preprocess_cfg.get("label_denoise", "ema")),
        savgol_window=int(preprocess_cfg.get("savgol_window", 31)),
        savgol_polyorder=int(preprocess_cfg.get("savgol_polyorder", 3)),
        laplacian_levels=int(preprocess_cfg.get("laplacian_levels", 0)),
        laplacian_sigma=float(preprocess_cfg.get("laplacian_sigma", 2.0)),
        extra_features_path=str(preprocess_cfg.get("extra_features_path", "")),
        extra_features_key=str(preprocess_cfg.get("extra_features_key", "extra_features")),
        validate_dataset=bool(preprocess_cfg.get("validate_dataset", True)),
    )

    # Configure filters (read from YAML if available, else use defaults)
    dt = float(ds.t[1] - ds.t[0])

    eskf_section = cfg.get("eskf", {})
    eskf_cfg = ESKFConfig(
        gyro_noise_std=float(eskf_section.get("gyro_noise_std", 0.002)),
        gyro_bias_rw_std=float(eskf_section.get("gyro_bias_rw_std", 0.0008)),
        accel_noise_std=float(eskf_section.get("accel_noise_std", 0.05)),
        gravity=float(eskf_section.get("gravity", 9.81)),
    )

    hybrid_section = cfg.get("hybrid", {})
    # CLI --ml-noise-std overrides YAML if explicitly changed from default
    ml_noise = (
        args.ml_noise_std
        if args.ml_noise_std != 0.001
        else float(hybrid_section.get("ml_bias_noise_std", 0.001))
    )
    hybrid_cfg = HybridESKFConfig(
        gyro_noise_std=eskf_cfg.gyro_noise_std,
        gyro_bias_rw_std=eskf_cfg.gyro_bias_rw_std,
        accel_noise_std=eskf_cfg.accel_noise_std,
        gravity=eskf_cfg.gravity,
        ml_bias_noise_std=ml_noise,
    )

    # Evaluate all methods
    print("Evaluating all methods...")
    results = evaluate_all_methods(
        ds=ds, ml_bias=ml_bias, dt=dt, eskf_cfg=eskf_cfg, hybrid_cfg=hybrid_cfg
    )

    # Compute improvements
    improvements = compute_improvements(results)

    # Combine metrics (exclude trajectory data for JSON)
    metrics = {k: v for k, v in results.items() if not k.startswith("_")}
    metrics["improvements"] = improvements

    # Save metrics
    metrics_path = outdir / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nResults saved to {outdir}/")
    print("\n=== Final Attitude Error (deg) ===")
    print(f"Dead-reckoning: {results['dead_reckoning']['final_error_deg']:.2f}")
    print(f"ESKF only:      {results['eskf_only']['final_error_deg']:.2f}")
    print(f"ML only:        {results['ml_only']['final_error_deg']:.2f}")
    print(f"Hybrid:         {results['hybrid']['final_error_deg']:.2f}")

    print("\n=== Improvement over Dead-Reckoning ===")
    print(f"ESKF only: {improvements['eskf_only_improvement_pct']:.1f}%")
    print(f"ML only:   {improvements['ml_only_improvement_pct']:.1f}%")
    print(f"Hybrid:    {improvements['hybrid_improvement_pct']:.1f}%")

    # Plot comparison
    print("\nGenerating comparison plot...")
    plot_comparison(results, outdir)
    print(f"Plot saved to {outdir}/attitude_error_comparison.png")


if __name__ == "__main__":
    main()
