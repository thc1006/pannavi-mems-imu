#!/usr/bin/env python3
"""Allan variance analysis for TUM-VI BMI160 gyroscope.

Characterizes noise using overlapping Allan deviation on static IMU recording.
Extracts: ARW (Angle Random Walk), BI (Bias Instability), RRW (Rate Random Walk).

The Allan variance analysis identifies three key noise parameters:
- ARW (N): Angle Random Walk at τ=1s (white noise)
- BI (B): Bias Instability at minimum of ADEV curve
- RRW (K): Rate Random Walk from slope at τ=3s

These parameters directly map to ESKF noise covariance settings.

Usage:
    python scripts/analyze_allan_variance.py \
        --input data/tumvi_static_imu.npz \
        --rate 200 \
        --outdir runs/allan_variance

References:
- IEEE Std 952-2020: Allan Variance for Gyro Noise
- Woodman 2007: "An introduction to inertial navigation"
"""
import argparse
import json
from pathlib import Path

import allantools
import numpy as np


def analyze_gyro_allan(omega: np.ndarray, rate: float, outdir: Path):
    """Run per-axis Allan variance analysis.

    Args:
        omega: (N,3) gyroscope measurements in rad/s
        rate: Sample rate in Hz
        outdir: Output directory for results and plots
    """
    outdir.mkdir(parents=True, exist_ok=True)
    axis_names = ['x', 'y', 'z']
    results = {}

    print("Computing Overlapping Allan Deviation (OAVAR)...")
    print(f"  Samples: {len(omega)}")
    print(f"  Duration: {len(omega)/rate/3600:.2f} hours")
    print(f"  Rate: {rate} Hz")
    print()

    for i, axis in enumerate(axis_names):
        print(f"Axis {axis}:")
        print(f"  Mean: {omega[:, i].mean():.6e} rad/s")
        print(f"  Std:  {omega[:, i].std():.6e} rad/s")

        # Compute overlapping Allan deviation
        # Using 'octave' for logarithmically spaced tau values
        tau, adev, adeverr, n = allantools.oadev(
            omega[:, i], rate=rate, data_type='freq', taus='octave'
        )

        # Extract noise parameters
        # ARW (N): value at tau=1s (or closest)
        idx_1s = np.argmin(np.abs(tau - 1.0))
        N_arw = float(adev[idx_1s])

        # Bias Instability (B): minimum of curve
        idx_min = np.argmin(adev)
        B_bi = float(adev[idx_min])
        tau_bi = float(tau[idx_min])

        # RRW (K): value at tau=3s * sqrt(3)
        idx_3s = np.argmin(np.abs(tau - 3.0))
        K_rrw = float(adev[idx_3s] * np.sqrt(3))

        # Store results
        results[axis] = {
            'arw_rad_per_sqrt_s': N_arw,
            'arw_deg_per_sqrt_hr': N_arw * 3600**0.5 * np.degrees(1),
            'bias_instability_rad_per_s': B_bi,
            'bias_instability_deg_per_hr': B_bi * 3600 * np.degrees(1),
            'tau_bi_s': tau_bi,
            'rrw_rad_per_s_sqrt_s': K_rrw,
            'rrw_rad_per_s_3_2': K_rrw,  # Also in s^(3/2) units
            'tau': tau.tolist(),
            'adev': adev.tolist(),
            'adev_err': adeverr.tolist(),
            'n_samples': n.tolist(),
        }

        print(f"  ARW (N):  {results[axis]['arw_deg_per_sqrt_hr']:.4f} °/√hr")
        bi_dph = results[axis]['bias_instability_deg_per_hr']
        print(f"  BI (B):   {bi_dph:.4f} °/hr @ τ={tau_bi:.1f}s")
        print(f"  RRW (K):  {K_rrw:.6e} rad/s^(3/2)")
        print()

    # Save JSON results (without full arrays)
    json_path = outdir / 'allan_variance_results.json'
    json_results = {}
    for axis, r in results.items():
        json_results[axis] = {
            k: v for k, v in r.items()
            if k not in ('tau', 'adev', 'adev_err', 'n_samples')
        }
    json_path.write_text(json.dumps(json_results, indent=2))
    print(f"Results saved to: {json_path}")

    # Save full data for plotting
    npz_path = outdir / 'allan_variance_data.npz'
    np.savez_compressed(
        npz_path,
        **{f'tau_{a}': np.array(results[a]['tau']) for a in axis_names},
        **{f'adev_{a}': np.array(results[a]['adev']) for a in axis_names},
        **{f'adev_err_{a}': np.array(results[a]['adev_err']) for a in axis_names},
    )
    print(f"Full data saved to: {npz_path}")

    # Generate plot
    _plot_allan(results, axis_names, outdir)

    # Compute ESKF parameters
    print("\n" + "="*60)
    print("ESKF Noise Parameters (from Allan Variance)")
    print("="*60)

    dt = 1.0 / rate
    for axis in axis_names:
        N = results[axis]['arw_rad_per_sqrt_s']
        K = results[axis]['rrw_rad_per_s_sqrt_s']

        # Discrete-time noise standard deviations
        # gyro_noise_std = N / sqrt(dt)  — measurement noise
        # bias_noise_std = K * sqrt(dt)  — random walk process noise
        gyro_noise_std = N / np.sqrt(dt)
        bias_noise_std = K * np.sqrt(dt)

        print(f"Axis {axis}:")
        print(f"  gyro_noise_std = {gyro_noise_std:.6e} rad/s")
        print(f"  bias_noise_std = {bias_noise_std:.6e} rad/s")

    print("="*60)
    print("\nNote: These values are for the ESKF predict step.")
    print("Use gyro_noise_std for measurement covariance R_gyro.")
    print("Use bias_noise_std for bias random walk process noise Q_bias.")
    print()

    return results


def _plot_allan(results, axis_names, outdir):
    """Generate Allan deviation plot."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 7))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']  # blue, orange, green

    for i, axis in enumerate(axis_names):
        tau = np.array(results[axis]['tau'])
        adev = np.array(results[axis]['adev'])

        # Plot ADEV curve
        ax.loglog(tau, adev, color=colors[i], linewidth=2, label=f'Gyro {axis}')

        # Mark Bias Instability
        bi = results[axis]['bias_instability_rad_per_s']
        tau_bi = results[axis]['tau_bi_s']
        ax.plot(tau_bi, bi, 'o', color=colors[i], markersize=10,
                markeredgecolor='white', markeredgewidth=1.5)

        # Add annotation for BI
        ax.annotate(
            f'BI: {results[axis]["bias_instability_deg_per_hr"]:.2f} °/hr',
            xy=(tau_bi, bi), xytext=(tau_bi * 2, bi * 2),
            arrowprops=dict(arrowstyle='->', color=colors[i], lw=1.5),
            fontsize=9, color=colors[i]
        )

    # Reference slope lines
    tau_ref = np.logspace(-1, 4, 100)
    arw_mean = np.mean([results[a]['arw_rad_per_sqrt_s'] for a in axis_names])

    # ARW slope: -1/2 (white noise)
    ax.loglog(tau_ref, arw_mean / np.sqrt(tau_ref), 'k--', alpha=0.4,
              linewidth=1.5, label='slope -1/2 (ARW)')

    # RRW slope: +1/2 (random walk)
    rrw_mean = np.mean([results[a]['rrw_rad_per_s_sqrt_s'] for a in axis_names])
    ax.loglog(tau_ref, rrw_mean * np.sqrt(tau_ref) / 3, 'k:', alpha=0.4,
              linewidth=1.5, label='slope +1/2 (RRW)')

    # Formatting
    ax.set_xlabel('Averaging Time τ (s)', fontsize=13, fontweight='bold')
    ax.set_ylabel('Allan Deviation σ(τ) (rad/s)', fontsize=13, fontweight='bold')
    ax.set_title('Allan Deviation — TUM-VI BMI160 Gyroscope (Static Calibration)',
                 fontsize=15, fontweight='bold')
    ax.legend(fontsize=11, loc='best', framealpha=0.9)
    ax.grid(True, which='both', alpha=0.3, linestyle='-', linewidth=0.5)
    ax.set_xlim([tau_ref[0], tau_ref[-1]])

    fig.tight_layout()
    plot_path = outdir / 'allan_deviation_tumvi.png'
    fig.savefig(plot_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"Plot saved to: {plot_path}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('--input', required=True,
                    help='Path to NPZ with omega_meas (N,3)')
    ap.add_argument('--rate', type=float, default=200.0,
                    help='IMU sample rate in Hz (default: 200)')
    ap.add_argument('--outdir', default='runs/allan_variance',
                    help='Output directory for results')
    args = ap.parse_args()

    # Load data
    data = np.load(args.input)
    omega = data['omega_meas']
    print(f"Loaded {len(omega)} samples ({len(omega)/args.rate/3600:.1f} hours) at {args.rate} Hz")
    print()

    # Run analysis
    analyze_gyro_allan(omega, args.rate, Path(args.outdir))
