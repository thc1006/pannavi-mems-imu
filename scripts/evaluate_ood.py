#!/usr/bin/env python3
"""Evaluate OOD detection via MC Dropout on trained models.

Compares three approaches:
1. Standard ML prediction (no uncertainty)
2. MC Dropout with OOD-aware fallback
3. Dead-reckoning baseline (gyro only)

Usage:
    # On synthetic data (should show low OOD rate)
    uv run python scripts/evaluate_ood.py \
        --data data/demo_imu.npz \
        --model runs/demo/model.pt \
        --normalizer runs/demo/normalizer.npz \
        --config configs/demo.yaml \
        --outdir runs/ood_eval

    # On TUM-VI GTSAM data
    uv run python scripts/evaluate_ood.py \
        --data data/tumvi_room1_gtsam.npz \
        --model runs/some_model/model.pt \
        --normalizer runs/some_model/normalizer.npz \
        --config configs/tumvi_mlp.yaml \
        --outdir runs/ood_tumvi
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
    load_extra_features,
)
from mems_ai_calibration.filters.hybrid_eskf import HybridESKF, HybridESKFConfig
from mems_ai_calibration.kinematics import integrate_quat, quat_angle_error
from mems_ai_calibration.models.mlp import MLPConfig, build_mlp
from mems_ai_calibration.ood import (
    compute_ood_threshold,
    run_ood_aware_inference,
    run_soft_ood_inference,
)
from mems_ai_calibration.training import select_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate OOD detection")
    parser.add_argument("--data", required=True, help="Path to dataset (.npz)")
    parser.add_argument("--model", required=True, help="Path to trained model (.pt)")
    parser.add_argument("--normalizer", required=True, help="Path to normalizer (.npz)")
    parser.add_argument("--config", required=True, help="Path to config (.yaml)")
    parser.add_argument("--outdir", required=True, help="Output directory")
    parser.add_argument("--device", default="auto", help="Device")
    parser.add_argument("--mc-samples", type=int, default=20, help="MC forward passes")
    parser.add_argument(
        "--ood-percentile", type=float, default=95.0,
        help="Percentile for OOD threshold",
    )
    args = parser.parse_args()

    # Load data and config
    ds = NpzDataset.load(args.data)
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    dt = float(ds.t[1] - ds.t[0])
    q0 = ds.quat_true[0]

    print(f"Dataset: {len(ds.t)} samples, dt={dt:.4f}s")

    # Build features
    mlp_cfg = cfg.get("mlp", {})
    preprocess_cfg = cfg.get("preprocess", {})
    window = mlp_cfg.get("window", 25)
    smooth = mlp_cfg.get("smooth", 0.1)
    dropout = mlp_cfg.get("dropout", 0.05)

    extra_features = None
    if preprocess_cfg.get("extra_features_path"):
        extra_features = load_extra_features(
            preprocess_cfg["extra_features_path"],
            key=str(preprocess_cfg.get("extra_features_key", "extra_features")),
        )
    X, _Y = build_features_and_labels(
        ds,
        window=window,
        smooth=smooth,
        label_denoise=str(preprocess_cfg.get("label_denoise", "ema")),
        savgol_window=int(preprocess_cfg.get("savgol_window", 31)),
        savgol_polyorder=int(preprocess_cfg.get("savgol_polyorder", 3)),
        laplacian_levels=int(preprocess_cfg.get("laplacian_levels", 0)),
        laplacian_sigma=float(preprocess_cfg.get("laplacian_sigma", 2.0)),
        extra_features=extra_features,
        validate=bool(preprocess_cfg.get("validate_dataset", True)),
    )
    norm = np.load(args.normalizer)
    Xn = (X - norm["mu"]) / norm["sigma"]
    Xn_t = torch.from_numpy(Xn).float()

    # Load model
    dev = select_device(args.device)
    input_dim = Xn.shape[1]
    model = build_mlp(
        MLPConfig(
            input_dim=input_dim,
            hidden=mlp_cfg.get("hidden", [64, 64]),
            dropout=dropout,
            output_dim=3,
        )
    ).to(dev)
    state = torch.load(args.model, map_location=dev)
    model.load_state_dict(state)

    # Split for threshold calibration (use first 20% as "validation")
    n_val = max(1, int(0.2 * len(Xn)))
    x_val = Xn_t[:n_val]
    print(f"Calibrating threshold on {n_val} validation samples...")

    threshold = compute_ood_threshold(
        model, x_val, n_samples=args.mc_samples,
        percentile=args.ood_percentile,
    )
    print(f"OOD threshold (p{args.ood_percentile:.0f}): {threshold:.6f}")

    # Run hard OOD-aware inference
    print(f"Running MC Dropout inference (T={args.mc_samples})...")
    bias_ood, var_out, ood_flags, ood_rate = run_ood_aware_inference(
        model, Xn_t, threshold=threshold, dt=dt,
        n_samples=args.mc_samples, grace_period_s=1.0,
    )
    print(f"Hard OOD rate: {ood_rate:.1%}")

    # Run soft OOD inference (always uses MC mean, modulates trust)
    print("Running soft OOD inference...")
    bias_soft, var_soft, noise_std_soft = run_soft_ood_inference(
        model, Xn_t, n_samples=args.mc_samples,
        base_noise_std=0.001, scale_factor=10.0,
    )

    # Standard inference (single pass, no dropout)
    model.eval()
    with torch.no_grad():
        bias_std = model(Xn_t.to(dev)).cpu().numpy()

    # Align predictions with full timeline
    n = ds.t.shape[0]
    start_k = window - 1

    def _align(arr: np.ndarray) -> np.ndarray:
        """Align (N_feat, ...) predictions to (N, ...) timeline."""
        shape = (n,) + arr.shape[1:] if arr.ndim > 1 else (n,)
        out = np.zeros(shape, dtype=arr.dtype)
        out[start_k:] = arr
        out[:start_k] = out[start_k]
        return out

    bias_ood_full = _align(bias_ood)
    bias_std_full = _align(bias_std)
    bias_soft_full = _align(bias_soft)
    var_full = _align(var_out)
    ood_full = np.zeros(n, dtype=bool)
    ood_full[start_k:] = ood_flags
    noise_std_full = _align(noise_std_soft)

    # Evaluate all methods
    # 1. Dead-reckoning baseline
    q_dead = integrate_quat(ds.omega_meas, dt, q0=q0)
    e_dead = np.degrees(quat_angle_error(q_dead, ds.quat_true))

    # 2. Standard ML (single pass)
    omega_std = ds.omega_meas - bias_std_full
    q_std = integrate_quat(omega_std, dt, q0=q0)
    e_std = np.degrees(quat_angle_error(q_std, ds.quat_true))

    # 3. Hard OOD-aware ML (zero fallback)
    omega_ood = ds.omega_meas - bias_ood_full
    q_ood = integrate_quat(omega_ood, dt, q0=q0)
    e_ood = np.degrees(quat_angle_error(q_ood, ds.quat_true))

    # 4. Soft OOD + Hybrid ESKF (variance-modulated trust)
    hybrid_cfg = HybridESKFConfig(ml_bias_noise_std=0.001)
    hybrid = HybridESKF(hybrid_cfg)
    q_soft = hybrid.run(
        ds.omega_meas, ds.acc_true, bias_soft_full, dt,
        q0=q0, ml_noise_std_seq=noise_std_full,
    )
    e_soft = np.degrees(quat_angle_error(q_soft, ds.quat_true))

    # Metrics
    results = {
        "dead_reckoning": {
            "final_error_deg": float(e_dead[-1]),
            "rms_error_deg": float(np.sqrt(np.mean(e_dead**2))),
        },
        "standard_ml": {
            "final_error_deg": float(e_std[-1]),
            "rms_error_deg": float(np.sqrt(np.mean(e_std**2))),
        },
        "ood_hard": {
            "final_error_deg": float(e_ood[-1]),
            "rms_error_deg": float(np.sqrt(np.mean(e_ood**2))),
        },
        "soft_ood_hybrid": {
            "final_error_deg": float(e_soft[-1]),
            "rms_error_deg": float(np.sqrt(np.mean(e_soft**2))),
        },
        "ood_stats": {
            "threshold": float(threshold),
            "hard_ood_rate": float(ood_rate),
            "n_ood_samples": int(ood_flags.sum()),
            "mc_samples": args.mc_samples,
            "percentile": args.ood_percentile,
            "mean_variance": float(var_out.mean()),
            "max_variance": float(var_out.max()),
            "noise_std_mean": float(noise_std_full.mean()),
            "noise_std_max": float(noise_std_full.max()),
        },
    }

    # Improvements
    baseline = results["dead_reckoning"]["final_error_deg"]
    for method in ["standard_ml", "ood_hard", "soft_ood_hybrid"]:
        corrected = results[method]["final_error_deg"]
        pct = 100.0 * (baseline - corrected) / max(baseline, 1e-9)
        results[method]["improvement_pct"] = float(pct)

    # Save metrics
    with open(outdir / "ood_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Print results
    print("\n=== Final Attitude Error (deg) ===")
    print(f"Dead-reckoning:    {e_dead[-1]:.2f}")
    print(f"Standard ML:       {e_std[-1]:.2f} ({results['standard_ml']['improvement_pct']:+.1f}%)")
    print(f"Hard OOD (fallback): {e_ood[-1]:.2f} ({results['ood_hard']['improvement_pct']:+.1f}%)")
    soft_pct = results["soft_ood_hybrid"]["improvement_pct"]
    print(f"Soft OOD + Hybrid: {e_soft[-1]:.2f} ({soft_pct:+.1f}%)")
    print(f"\nHard OOD rate: {ood_rate:.1%} ({int(ood_flags.sum())}/{len(ood_flags)} samples)")
    print(f"Noise std range: [{noise_std_full.min():.4f}, {noise_std_full.max():.4f}]")

    # Plot
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

    # Attitude error
    ax = axes[0]
    ax.plot(ds.t, e_dead, label="Dead-reckoning", ls="--", alpha=0.7)
    ax.plot(ds.t, e_std, label="Standard ML", alpha=0.8)
    ax.plot(ds.t, e_ood, label="Hard OOD (fallback)", ls=":", alpha=0.7)
    ax.plot(ds.t, e_soft, label="Soft OOD + Hybrid", linewidth=2)
    ax.set_ylabel("Attitude error (deg)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_title("Attitude Error Comparison")

    # Predictive variance + adaptive noise
    ax = axes[1]
    ax.semilogy(ds.t, var_full, color="tab:orange", alpha=0.8, label="Variance")
    ax.axhline(threshold, color="red", ls="--", label=f"Threshold ({threshold:.2e})")
    ax2 = ax.twinx()
    ax2.plot(ds.t, noise_std_full, color="tab:green", alpha=0.6, label="Noise std")
    ax2.set_ylabel("Noise std (rad/s)", color="tab:green")
    ax.set_ylabel("Mean variance")
    ax.legend(loc="upper left")
    ax2.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    ax.set_title("MC Dropout Variance & Adaptive Noise")

    # OOD flags
    ax = axes[2]
    ax.fill_between(ds.t, 0, ood_full.astype(float), alpha=0.4, color="red", label="Hard OOD")
    ax.set_ylabel("OOD flag")
    ax.set_xlabel("Time (s)")
    ax.set_ylim(-0.1, 1.1)
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_title(f"Hard OOD Detection (rate: {ood_rate:.1%})")

    plt.tight_layout()
    plt.savefig(outdir / "ood_evaluation.png", dpi=160)
    plt.close()

    print(f"\nResults saved to {outdir}/")


if __name__ == "__main__":
    main()
