#!/usr/bin/env python3
"""Run robustness parameter sweep for MLP bias predictor."""

from __future__ import annotations

import argparse
from pathlib import Path

from rich.console import Console
from rich.table import Table

from mems_ai_calibration.robustness import RobustnessSweepConfig, run_sweep

console = Console()


def print_results_table(results: list[dict]) -> None:
    """Print results as a formatted markdown-style table."""
    table = Table(title="Robustness Sweep Results", show_header=True)
    table.add_column("Gyro Noise", justify="right")
    table.add_column("Bias Drift", justify="right")
    table.add_column("Temp Range", justify="center")
    table.add_column("Improvement", justify="right")
    table.add_column("Final Error", justify="right")
    table.add_column("Status", justify="center")

    for r in results:
        gyro_noise = f"{r['gyro_noise_std']:.4f}"
        bias_drift = f"{r['bias_drift_rate']:.5f}"
        temp_range = f"{r['temp_range'][0]}-{r['temp_range'][1]}°C"
        improvement = f"{r['metrics']['improvement_pct']:.1f}%"
        final_error = f"{r['metrics']['corrected_final_deg']:.2f}°"
        status = "✓ PASS" if r["passed"] else "✗ FAIL"
        status_style = "green" if r["passed"] else "red"

        table.add_row(
            gyro_noise,
            bias_drift,
            temp_range,
            improvement,
            final_error,
            f"[{status_style}]{status}[/{status_style}]",
        )

    console.print(table)


def print_summary_stats(results: list[dict]) -> None:
    """Print overall statistics."""
    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    failed = total - passed

    console.print("\n[bold]Summary Statistics:[/bold]")
    console.print(f"  Total conditions: {total}")
    console.print(f"  [green]Passed: {passed} ({100*passed/total:.1f}%)[/green]")
    console.print(f"  [red]Failed: {failed} ({100*failed/total:.1f}%)[/red]")

    # Find hardest conditions (lowest improvement)
    sorted_results = sorted(results, key=lambda r: r["metrics"]["improvement_pct"])
    console.print("\n[bold]Hardest Conditions (lowest improvement):[/bold]")
    for r in sorted_results[:3]:
        console.print(
            f"  noise={r['gyro_noise_std']:.4f}, drift={r['bias_drift_rate']:.5f}, "
            f"temp={r['temp_range']}: {r['metrics']['improvement_pct']:.1f}% "
            f"({'PASS' if r['passed'] else 'FAIL'})"
        )


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Run robustness sweep for MLP bias predictor"
    )
    ap.add_argument(
        "--outdir",
        type=Path,
        default=Path("runs/robustness_sweep"),
        help="Output directory (default: runs/robustness_sweep)",
    )
    ap.add_argument(
        "--epochs", type=int, default=8, help="Training epochs per condition"
    )
    ap.add_argument(
        "--duration", type=float, default=60.0, help="Test duration in seconds"
    )
    ap.add_argument(
        "--seed", type=int, default=123, help="Random seed for reproducibility"
    )
    ap.add_argument(
        "--threshold",
        type=float,
        default=50.0,
        help="Pass/fail threshold (improvement %%)",
    )
    args = ap.parse_args()

    # Define parameter sweep ranges
    cfg = RobustnessSweepConfig(
        gyro_noise_std=[0.001, 0.005, 0.01, 0.02],
        bias_drift_rate=[1e-5, 5e-5, 1e-4, 5e-4],
        temp_range=[(20.0, 30.0), (10.0, 50.0), (-20.0, 60.0)],
        duration_s=args.duration,
        epochs=args.epochs,
        improvement_threshold_pct=args.threshold,
    )

    total_conditions = (
        len(cfg.gyro_noise_std) * len(cfg.bias_drift_rate) * len(cfg.temp_range)
    )
    console.print("[bold]Starting robustness sweep:[/bold]")
    console.print(f"  Gyro noise levels: {cfg.gyro_noise_std}")
    console.print(f"  Bias drift rates: {cfg.bias_drift_rate}")
    console.print(f"  Temperature ranges: {cfg.temp_range}")
    console.print(f"  Total conditions: {total_conditions}")
    console.print(f"  Epochs per condition: {args.epochs}")
    console.print(f"  Duration per test: {args.duration}s")
    console.print(f"  Output directory: {args.outdir}")
    console.print("")

    # Run sweep
    results = run_sweep(cfg, outdir=args.outdir, seed=args.seed)

    # Print results
    print_results_table(results)
    print_summary_stats(results)

    console.print("\n[green]✓ Sweep complete![/green]")
    console.print(f"Results saved to: {args.outdir / 'summary.json'}")


if __name__ == "__main__":
    main()
