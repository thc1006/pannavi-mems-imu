"""Robustness sweep for MLP bias predictor under varied IMU error conditions."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from .dataset import NpzDataset
from .evaluation import EvalConfig, evaluate_drift
from .imu_error_models import AccelErrorParams, GyroErrorParams, simulate_imu
from .training import TrainConfig, train_mlp_bias_predictor


@dataclass
class RobustnessSweepConfig:
    """Parameter sweep configuration for robustness testing."""

    # Noise levels to sweep
    gyro_noise_std: list[float]  # rad/s
    bias_drift_rate: list[float]  # rad/s/sqrt(Hz)
    temp_range: list[tuple[float, float]]  # (min, max) degC

    # Fixed test parameters
    duration_s: float = 60.0
    dt: float = 0.01
    epochs: int = 8
    window: int = 25
    hidden: list[int] | None = None
    dropout: float = 0.05
    batch_size: int = 512
    lr: float = 0.001
    val_split: float = 0.2
    smooth: float = 0.1

    # Pass/fail threshold
    improvement_threshold_pct: float = 50.0

    def __post_init__(self) -> None:
        if self.hidden is None:
            self.hidden = [64, 64]


def _build_motion_segments(duration_s: float) -> list[dict]:
    """Build simple motion profile for test."""
    quarter = duration_s / 4.0
    return [
        {"t_end": quarter, "omega": [0.0, 0.0, 0.5]},
        {"t_end": 2 * quarter, "omega": [0.2, 0.0, 0.2]},
        {"t_end": 3 * quarter, "omega": [0.0, 0.3, 0.0]},
        {"t_end": duration_s, "omega": [0.1, 0.1, 0.1]},
    ]


def _build_config_for_condition(
    cfg: RobustnessSweepConfig,
    gyro_noise: float,
    bias_drift: float,
    temp_range: tuple[float, float],
    seed: int,
) -> dict:
    """Build YAML-compatible config dict for one condition."""
    temp_min, temp_max = temp_range
    temp_base = (temp_min + temp_max) / 2.0
    temp_swing = (temp_max - temp_min) / 2.0

    return {
        "seed": seed,
        "data": {
            "duration_s": cfg.duration_s,
            "dt": cfg.dt,
            "temp_c": {
                "base": temp_base,
                "swing": temp_swing,
                "period_s": 40.0,
            },
        },
        "motion": {"segments": _build_motion_segments(cfg.duration_s)},
        "imu_error": {
            "gyro": {
                "bias0_rad_s": [0.01, -0.015, 0.005],
                "bias_rw_std_rad_s_sqrtHz": [bias_drift] * 3,
                "scale_ppm": [300.0, -200.0, 150.0],
                "misalign_mrad": [1.0, -0.5, 0.8],
                "g_sens_rad_s_per_g": [0.003, 0.003, 0.003],
                "temp_coeff_rad_s_per_c": [0.0006, -0.0004, 0.0003],
                "white_noise_std_rad_s": gyro_noise,
            },
            "accel": {"noise_std_m_s2": 0.05},
        },
        "mlp": {
            "window": cfg.window,
            "hidden": cfg.hidden,
            "dropout": cfg.dropout,
            "smooth": cfg.smooth,
        },
        "train": {
            "batch_size": cfg.batch_size,
            "lr": cfg.lr,
            "epochs": cfg.epochs,
            "val_split": cfg.val_split,
            "device": "auto",
        },
        "eval": {"plot": False},
    }


def run_single_condition(
    cfg: RobustnessSweepConfig,
    gyro_noise: float,
    bias_drift: float,
    temp_range: tuple[float, float],
    outdir: Path,
    seed: int = 123,
) -> dict:
    """Generate data, train, and evaluate for one parameter condition.

    Returns:
        Dict with keys: gyro_noise, bias_drift, temp_range, metrics, pass/fail
    """
    outdir.mkdir(parents=True, exist_ok=True)

    # Build config for this condition
    condition_cfg = _build_config_for_condition(
        cfg, gyro_noise, bias_drift, temp_range, seed
    )

    # Save config
    config_path = outdir / "config.yaml"
    config_path.write_text(yaml.dump(condition_cfg), encoding="utf-8")

    # Generate synthetic data
    t = np.arange(0.0, cfg.duration_s + 1e-12, cfg.dt)
    tc = condition_cfg["data"]["temp_c"]
    temp_base = float(tc["base"])
    temp_swing = float(tc["swing"])
    temp_period = float(tc["period_s"])
    temp = temp_base + temp_swing * np.sin(2 * np.pi * t / temp_period)

    # Build omega_true from motion segments
    segs = condition_cfg["motion"]["segments"]
    omega_true = np.zeros((len(t), 3), dtype=np.float64)
    last_end = 0.0
    for seg in segs:
        t_end = float(seg["t_end"])
        w = np.asarray(seg["omega"], dtype=np.float64)
        mask = (t >= last_end) & (t < t_end)
        omega_true[mask] = w
        last_end = t_end

    g = condition_cfg["imu_error"]["gyro"]
    a = condition_cfg["imu_error"]["accel"]
    gyro = GyroErrorParams(
        bias0_rad_s=np.asarray(g["bias0_rad_s"], dtype=np.float64),
        bias_rw_std_rad_s_sqrtHz=np.asarray(
            g["bias_rw_std_rad_s_sqrtHz"], dtype=np.float64
        ),
        scale_ppm=np.asarray(g["scale_ppm"], dtype=np.float64),
        misalign_mrad=np.asarray(g["misalign_mrad"], dtype=np.float64),
        g_sens_rad_s_per_g=np.asarray(g["g_sens_rad_s_per_g"], dtype=np.float64),
        temp_coeff_rad_s_per_c=np.asarray(
            g["temp_coeff_rad_s_per_c"], dtype=np.float64
        ),
        white_noise_std_rad_s=float(g["white_noise_std_rad_s"]),
    )
    accel = AccelErrorParams(noise_std_m_s2=float(a["noise_std_m_s2"]))

    sim_out = simulate_imu(
        omega_true=omega_true, dt=cfg.dt, temp=temp, gyro=gyro, accel=accel, seed=seed
    )

    ds = NpzDataset(
        t=t.astype(np.float64),
        omega_true=omega_true.astype(np.float64),
        omega_meas=sim_out["omega_meas"].astype(np.float64),
        acc_true=sim_out["acc_true"].astype(np.float64),
        temp=temp.astype(np.float64),
        quat_true=sim_out["quat_true"].astype(np.float64),
        bias_true=sim_out["bias_true"].astype(np.float64),
    )
    data_path = outdir / "data.npz"
    ds.save(data_path)

    # Train MLP
    tc = TrainConfig(
        window=cfg.window,
        hidden=cfg.hidden or [64, 64],
        dropout=cfg.dropout,
        batch_size=cfg.batch_size,
        lr=cfg.lr,
        epochs=cfg.epochs,
        val_split=cfg.val_split,
        device="auto",
        smooth=cfg.smooth,
    )
    train_mlp_bias_predictor(ds=ds, cfg=tc, outdir=outdir, seed=seed)

    # Evaluate drift
    ec = EvalConfig(
        window=cfg.window,
        hidden=cfg.hidden or [64, 64],
        dropout=cfg.dropout,
        device="auto",
        plot=False,
        smooth=cfg.smooth,
    )
    metrics = evaluate_drift(
        ds=ds,
        cfg=ec,
        ckpt=outdir / "model.pt",
        normalizer=outdir / "normalizer.npz",
        outdir=outdir,
    )

    # Determine pass/fail
    improvement = metrics["improvement_pct"]
    passed = improvement >= cfg.improvement_threshold_pct

    return {
        "gyro_noise_std": gyro_noise,
        "bias_drift_rate": bias_drift,
        "temp_range": temp_range,
        "metrics": metrics,
        "passed": passed,
    }


def run_sweep(
    cfg: RobustnessSweepConfig, outdir: Path, seed: int = 123
) -> list[dict]:
    """Run full parameter sweep.

    Returns:
        List of result dicts, one per condition.
    """
    outdir.mkdir(parents=True, exist_ok=True)
    results = []

    total = (
        len(cfg.gyro_noise_std) * len(cfg.bias_drift_rate) * len(cfg.temp_range)
    )
    count = 0

    for gyro_noise in cfg.gyro_noise_std:
        for bias_drift in cfg.bias_drift_rate:
            for temp_range in cfg.temp_range:
                count += 1
                print(
                    f"[{count}/{total}] noise={gyro_noise:.4f}, "
                    f"drift={bias_drift:.5f}, temp={temp_range}"
                )

                cond_name = (
                    f"noise{gyro_noise:.4f}_"
                    f"drift{bias_drift:.5f}_"
                    f"temp{temp_range[0]}to{temp_range[1]}"
                )
                cond_dir = outdir / cond_name
                result = run_single_condition(
                    cfg, gyro_noise, bias_drift, temp_range, cond_dir, seed
                )
                results.append(result)

    # Save summary
    summary_path = outdir / "summary.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    return results
