#!/usr/bin/env python3
"""Apply GTSAM batch smoothing to a TUM-VI NPZ dataset.

Usage:
    uv run python scripts/smooth_tumvi.py \
        --input data/tumvi_room1.npz \
        --output data/tumvi_room1_gtsam.npz

    # Custom noise parameters
    uv run python scripts/smooth_tumvi.py \
        --input data/tumvi_room1.npz \
        --output data/tumvi_room1_gtsam.npz \
        --mocap-sigma-deg 0.5 \
        --gyro-noise-density 0.004
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from mems_ai_calibration.dataset import NpzDataset
from mems_ai_calibration.smoothing.gtsam_smoother import SmootherConfig, smooth_rotations


def main() -> None:
    parser = argparse.ArgumentParser(description="GTSAM rotation smoother for TUM-VI data")
    parser.add_argument("--input", required=True, help="Input NPZ file (TUM-VI converted)")
    parser.add_argument("--output", required=True, help="Output NPZ file (GTSAM smoothed)")
    parser.add_argument("--mocap-sigma-deg", type=float, default=0.5, help="MoCap prior σ (deg)")
    parser.add_argument(
        "--gyro-noise-density", type=float, default=0.004, help="Gyro noise density (rad/s/√Hz)"
    )
    parser.add_argument(
        "--mocap-prior-every", type=int, default=1, help="Add MoCap prior every N steps"
    )
    parser.add_argument("--savgol-window", type=int, default=15, help="Savitzky-Golay window")
    args = parser.parse_args()

    # Load dataset
    ds = NpzDataset.load(args.input)
    N = len(ds.t)
    print(f"Loaded {args.input}: {N} samples, {ds.t[-1] - ds.t[0]:.1f}s")

    # Configure smoother
    config = SmootherConfig(
        mocap_sigma_rad=args.mocap_sigma_deg * np.pi / 180,
        gyro_noise_density=args.gyro_noise_density,
        mocap_prior_every=args.mocap_prior_every,
        savgol_window=args.savgol_window,
    )

    # Run smoother
    print(f"Running GTSAM smoother ({N} variables, ~{N * 2} factors)...")
    t0 = time.perf_counter()
    result = smooth_rotations(ds.t, ds.quat_true, ds.omega_meas, config)
    elapsed = time.perf_counter() - t0
    print(f"Optimization done in {elapsed:.1f}s")

    # Compute label quality metrics
    old_bias = ds.omega_meas - ds.omega_true
    new_bias = result["bias_estimate"]
    print(f"Old bias_true std: {np.std(old_bias):.4f} rad/s")
    print(f"New bias_true std: {np.std(new_bias):.4f} rad/s")
    print(f"Noise reduction: {np.std(old_bias) / max(np.std(new_bias), 1e-10):.1f}x")

    # Save smoothed dataset
    ds_smooth = NpzDataset(
        t=ds.t,
        omega_true=result["omega_smooth"],
        omega_meas=ds.omega_meas,
        acc_true=ds.acc_true,
        temp=ds.temp,
        quat_true=result["quat_smooth"],
        bias_true=new_bias,
    )
    ds_smooth.save(args.output)
    print(f"Saved smoothed dataset to {args.output}")


if __name__ == "__main__":
    main()
