from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml
from rich.console import Console

from mems_ai_calibration.dataset import NpzDataset
from mems_ai_calibration.imu_error_models import AccelErrorParams, GyroErrorParams, simulate_imu

console = Console()


def build_time_and_temp(cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    dt = float(cfg["data"]["dt"])
    T = float(cfg["data"]["duration_s"])
    t = np.arange(0.0, T + 1e-12, dt)
    tc = cfg["data"]["temp_c"]
    base = float(tc["base"])
    swing = float(tc["swing"])
    period = float(tc["period_s"])
    temp = base + swing * np.sin(2 * np.pi * t / period)
    return t, temp


def build_omega_true(t: np.ndarray, cfg: dict) -> np.ndarray:
    segs = cfg["motion"]["segments"]
    omega = np.zeros((len(t), 3), dtype=np.float64)
    last_end = 0.0
    for seg in segs:
        t_end = float(seg["t_end"])
        w = np.asarray(seg["omega"], dtype=np.float64)
        mask = (t >= last_end) & (t < t_end)
        omega[mask] = w
        last_end = t_end
    omega[t >= last_end] = omega[t >= last_end]  # keep last
    return omega


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="YAML config")
    ap.add_argument("--out", required=True, help="Output NPZ path")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed = int(cfg.get("seed", 123))

    t, temp = build_time_and_temp(cfg)
    omega_true = build_omega_true(t, cfg)

    g = cfg["imu_error"]["gyro"]
    a = cfg["imu_error"]["accel"]
    gyro = GyroErrorParams(
        bias0_rad_s=np.asarray(g["bias0_rad_s"], dtype=np.float64),
        bias_rw_std_rad_s_sqrtHz=np.asarray(g["bias_rw_std_rad_s_sqrtHz"], dtype=np.float64),
        scale_ppm=np.asarray(g["scale_ppm"], dtype=np.float64),
        misalign_mrad=np.asarray(g["misalign_mrad"], dtype=np.float64),
        g_sens_rad_s_per_g=np.asarray(g["g_sens_rad_s_per_g"], dtype=np.float64),
        temp_coeff_rad_s_per_c=np.asarray(g["temp_coeff_rad_s_per_c"], dtype=np.float64),
        white_noise_std_rad_s=float(g["white_noise_std_rad_s"]),
    )
    accel = AccelErrorParams(noise_std_m_s2=float(a["noise_std_m_s2"]))

    dt = float(cfg["data"]["dt"])
    out = simulate_imu(
        omega_true=omega_true,
        dt=dt,
        temp=temp,
        gyro=gyro,
        accel=accel,
        seed=seed,
    )

    ds = NpzDataset(
        t=t.astype(np.float64),
        omega_true=omega_true.astype(np.float64),
        omega_meas=out["omega_meas"].astype(np.float64),
        acc_true=out["acc_true"].astype(np.float64),
        temp=temp.astype(np.float64),
        quat_true=out["quat_true"].astype(np.float64),
        bias_true=out["bias_true"].astype(np.float64),
    )
    ds.save(args.out)

    console.print(f"[green]Saved dataset:[/green] {args.out}")
    console.print(
        {
            "N": int(len(t)),
            "dt": dt,
            "temp_range": [float(temp.min()), float(temp.max())],
        }
    )


if __name__ == "__main__":
    main()
