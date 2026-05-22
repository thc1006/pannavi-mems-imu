#!/usr/bin/env python3
"""Closed-loop ESKF evaluation for reviewer response (RC3).

Evaluates trained models from unified baseline through hybrid ML+ESKF filter.
Purpose: verify that open-loop rankings are preserved under closed-loop conditions.

Usage:
    python scripts/run_closed_loop_eval.py --runs-dir runs/unified_baseline_5090 \
        --data-dir data/ --outdir runs/closed_loop_eval
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import traceback
from pathlib import Path

import numpy as np
import torch

# Disable torch compile/inductor for stability
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("TORCHINDUCTOR_CUDAGRAPHS", "0")

from mems_ai_calibration.dataset import NpzDataset, build_features_and_labels, build_sequences
from mems_ai_calibration.filters.eskf import ESKF, ESKFConfig
from mems_ai_calibration.filters.hybrid_eskf import HybridESKF, HybridESKFConfig
from mems_ai_calibration.kinematics import integrate_quat, quat_angle_error
from mems_ai_calibration.models.foundation import FoundationConfig, build_foundation
from mems_ai_calibration.models.lstm import LSTMConfig, build_lstm
from mems_ai_calibration.models.mlp import MLPConfig, build_mlp
from mems_ai_calibration.models.tcn import TCNConfig, build_tcn
from mems_ai_calibration.training import select_device, fit_feature_normalizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# Seeds matching unified baseline
ABLATION_SEEDS = [42, 123, 314, 2024, 31415]

MODELS = ["mlp", "lstm", "tcn", "transformer"]

# EuRoC Vicon sequences
EUROC_SEQS = ["V1_02", "V1_03", "V2_01", "V2_02", "V2_03"]

# Model configs matching unified baseline EXACTLY
MODEL_CONFIGS = {
    "mlp": {
        "model_type": "mlp", "hidden": [64, 64], "window": 50,
        "seq_len": 200, "dropout": 0.2,
    },
    "lstm": {
        "model_type": "lstm", "lstm_hidden": 64, "lstm_layers": 2,
        "lstm_use_layer_norm": True, "lstm_use_residual": True,
        "lstm_pooling": "attention",
        "window": 50, "seq_len": 200, "dropout": 0.2,
    },
    "tcn": {
        "model_type": "tcn", "tcn_num_channels": [32, 64, 64, 128, 128],
        "tcn_kernel_size": 3, "tcn_pooling": "attention",
        "window": 50, "seq_len": 200, "dropout": 0.2,
    },
    "transformer": {
        "model_type": "transformer", "transformer_d_model": 128,
        "transformer_n_heads": 4, "transformer_n_layers": 2,
        "transformer_d_ff": 0, "transformer_max_seq_len": 1024,
        "transformer_use_cls_token": True,
        "window": 50, "seq_len": 200, "dropout": 0.2,
    },
}


def load_euroc_datasets(data_dir: Path) -> dict[str, NpzDataset]:
    d: dict[str, NpzDataset] = {}
    for seq in EUROC_SEQS:
        npz = data_dir / f"euroc_{seq}.npz"
        if not npz.exists():
            raise FileNotFoundError(f"Missing: {npz}")
        d[seq] = NpzDataset.load(str(npz))
    return d


def load_model(model_path: Path, model_type: str, input_dim: int, cfg: dict, device: torch.device):
    """Load a trained model from checkpoint."""
    if model_type == "mlp":
        model = build_mlp(MLPConfig(
            input_dim=input_dim, hidden=cfg.get("hidden", [64, 64]),
            dropout=cfg.get("dropout", 0.2), output_dim=3,
        )).to(device)
    elif model_type == "lstm":
        model = build_lstm(LSTMConfig(
            input_dim=input_dim, hidden_size=cfg.get("lstm_hidden", 64),
            num_layers=cfg.get("lstm_layers", 2), dropout=cfg.get("dropout", 0.1),
            output_dim=3,
            use_layer_norm=cfg.get("lstm_use_layer_norm", True),
            use_residual=cfg.get("lstm_use_residual", True),
            pooling=cfg.get("lstm_pooling", "attention"),
        )).to(device)
    elif model_type == "tcn":
        model = build_tcn(TCNConfig(
            input_dim=input_dim, output_dim=3,
            num_channels=cfg.get("tcn_num_channels", [32, 64, 64, 128, 128]),
            kernel_size=cfg.get("tcn_kernel_size", 3), dropout=cfg.get("dropout", 0.2),
            pooling=cfg.get("tcn_pooling", "attention"),
        )).to(device)
    elif model_type == "transformer":
        model = build_foundation(FoundationConfig(
            input_dim=input_dim, d_model=cfg.get("transformer_d_model", 128),
            n_heads=cfg.get("transformer_n_heads", 4),
            n_layers=cfg.get("transformer_n_layers", 2),
            d_ff=cfg.get("transformer_d_ff", 0), dropout=cfg.get("dropout", 0.2),
            max_seq_len=cfg.get("transformer_max_seq_len", 1024), output_dim=3,
            use_cls_token=cfg.get("transformer_use_cls_token", True),
        )).to(device)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    state = torch.load(str(model_path), map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def evaluate_closed_loop(
    ds: NpzDataset, ml_bias: np.ndarray, dt: float,
) -> dict[str, float]:
    """Run dead-reckoning, ML-only, ESKF-only, and Hybrid evaluations."""
    q0 = ds.quat_true[0]

    # Dead-reckoning
    q_dead = integrate_quat(ds.omega_meas, dt, q0=q0)
    e_dead = np.degrees(quat_angle_error(q_dead, ds.quat_true))

    # ML-only (open-loop)
    omega_corr = ds.omega_meas - ml_bias
    q_ml = integrate_quat(omega_corr, dt, q0=q0)
    e_ml = np.degrees(quat_angle_error(q_ml, ds.quat_true))

    # ESKF-only
    eskf_cfg = ESKFConfig(
        gyro_noise_std=0.002, gyro_bias_rw_std=0.0008,
        accel_noise_std=0.05, gravity=9.81,
    )
    eskf = ESKF(eskf_cfg)
    q_eskf = eskf.run(ds.omega_meas, ds.acc_true, dt, q0=q0)
    e_eskf = np.degrees(quat_angle_error(q_eskf, ds.quat_true))

    # Hybrid ML+ESKF
    hybrid_cfg = HybridESKFConfig(
        gyro_noise_std=0.002, gyro_bias_rw_std=0.0008,
        accel_noise_std=0.05, gravity=9.81,
        ml_bias_noise_std=0.001,
    )
    hybrid = HybridESKF(hybrid_cfg)
    q_hybrid = hybrid.run(ds.omega_meas, ds.acc_true, ml_bias, dt, q0=q0)
    e_hybrid = np.degrees(quat_angle_error(q_hybrid, ds.quat_true))

    baseline = float(e_dead[-1])
    return {
        "dead_reckoning_deg": baseline,
        "ml_only_deg": float(e_ml[-1]),
        "eskf_only_deg": float(e_eskf[-1]),
        "hybrid_deg": float(e_hybrid[-1]),
        "ml_only_imp": 100.0 * (baseline - float(e_ml[-1])) / max(baseline, 1e-9),
        "eskf_only_imp": 100.0 * (baseline - float(e_eskf[-1])) / max(baseline, 1e-9),
        "hybrid_imp": 100.0 * (baseline - float(e_hybrid[-1])) / max(baseline, 1e-9),
    }


def main():
    parser = argparse.ArgumentParser(description="Closed-loop ESKF evaluation")
    parser.add_argument("--runs-dir", type=str, required=True, help="Directory with unified baseline runs")
    parser.add_argument("--data-dir", type=str, default="data/", help="Directory with euroc_*.npz files")
    parser.add_argument("--outdir", type=str, default="runs/closed_loop_eval")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seeds", type=int, nargs="+", default=ABLATION_SEEDS)
    parser.add_argument("--models", type=str, nargs="+", default=MODELS)
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)

    # Load EuRoC datasets once (test data comes from here, not from fold dirs)
    datasets = load_euroc_datasets(data_dir)

    device = select_device(args.device)
    all_results = []

    for model_name in args.models:
        cfg = MODEL_CONFIGS[model_name]
        for seed in args.seeds:
            exp_id = f"{model_name}_euroc_ts_s{seed}"
            exp_dir = runs_dir / exp_id

            if not exp_dir.exists():
                logger.warning(f"Skip {exp_id}: directory not found")
                continue

            # Load per-fold results
            fold_dirs = sorted(exp_dir.glob("fold_*"))
            if not fold_dirs:
                logger.warning(f"Skip {exp_id}: no fold directories found")
                continue

            for fold_dir in fold_dirs:
                model_path = fold_dir / "model.pt"
                norm_path = fold_dir / "normalizer.npz"
                if not model_path.exists() or not norm_path.exists():
                    logger.warning(f"Skip {fold_dir.name}: missing model.pt or normalizer.npz")
                    continue

                # Extract test sequence name from fold directory name
                test_seq = fold_dir.name.replace("fold_", "")

                # Load test data from original EuRoC npz
                if test_seq not in datasets:
                    logger.warning(f"Skip {fold_dir.name}: sequence {test_seq} not in datasets")
                    continue

                try:
                    ds = datasets[test_seq]
                    dt = float(ds.t[1] - ds.t[0])

                    # Build features (matching training pipeline)
                    window = cfg.get("window", 50)
                    X, Y = build_features_and_labels(ds, window=window, smooth=0.1)
                    norm = np.load(str(norm_path))
                    mu, sigma = norm["mu"], norm["sigma"]
                    Xn = (X - mu) / sigma

                    model_type = cfg["model_type"]
                    seq_len = cfg.get("seq_len", 200)

                    if model_type in ("lstm", "tcn", "transformer"):
                        Xn_input, _ = build_sequences(Xn, Y, seq_len)
                        input_dim = Xn_input.shape[2]
                    else:
                        Xn_input = Xn
                        input_dim = Xn.shape[1]

                    # Load model and predict (batched to avoid OOM)
                    model = load_model(model_path, model_type, input_dim, cfg, device)
                    BATCH = 4096
                    with torch.no_grad():
                        if len(Xn_input) <= BATCH:
                            pred = model(torch.from_numpy(Xn_input).float().to(device)).cpu().numpy()
                        else:
                            parts = []
                            for i in range(0, len(Xn_input), BATCH):
                                chunk = torch.from_numpy(Xn_input[i:i+BATCH]).float().to(device)
                                parts.append(model(chunk).cpu().numpy())
                            pred = np.concatenate(parts, axis=0)

                    # Align predictions to full timeline
                    n = ds.t.shape[0]
                    ml_bias = np.zeros((n, 3), dtype=np.float64)
                    if model_type in ("lstm", "tcn", "transformer"):
                        start_k = window - 1 + seq_len - 1
                    else:
                        start_k = window - 1
                    ml_bias[start_k:start_k + len(pred)] = pred.astype(np.float64)
                    # Fill forward/backward
                    if start_k + len(pred) < n:
                        ml_bias[start_k + len(pred):] = ml_bias[start_k + len(pred) - 1]
                    ml_bias[:start_k] = ml_bias[start_k]

                    # Evaluate all methods
                    result = evaluate_closed_loop(ds, ml_bias, dt)
                    result["model"] = model_name
                    result["seed"] = seed
                    result["fold"] = test_seq
                    all_results.append(result)

                    logger.info(
                        f"{exp_id}/{test_seq}: ML={result['ml_only_imp']:.1f}% "
                        f"ESKF={result['eskf_only_imp']:.1f}% "
                        f"Hybrid={result['hybrid_imp']:.1f}%"
                    )

                except Exception as e:
                    logger.error(f"Error in {exp_id}/{fold_dir.name}: {e}")
                    traceback.print_exc()
                    continue

    # Save results
    results_path = outdir / "closed_loop_results.json"
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)

    # Print summary
    if all_results:
        print("\n=== Closed-Loop Evaluation Summary ===")
        for model_name in args.models:
            model_results = [r for r in all_results if r["model"] == model_name]
            if not model_results:
                continue
            ml_imps = [r["ml_only_imp"] for r in model_results]
            hybrid_imps = [r["hybrid_imp"] for r in model_results]
            print(f"{model_name:12s}: ML-only {np.mean(ml_imps):6.2f}% ± {np.std(ml_imps):5.2f}  "
                  f"Hybrid {np.mean(hybrid_imps):6.2f}% ± {np.std(hybrid_imps):5.2f}  "
                  f"(N={len(model_results)})")
    else:
        print("\nNo results produced. Check --runs-dir path and fold structure.")

    print(f"\nResults saved to {results_path}")


if __name__ == "__main__":
    main()
