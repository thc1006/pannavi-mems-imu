#!/usr/bin/env python3
"""Statistical comparison of multiple models from CV reports.

Loads CV report JSON files and performs bootstrap CI + paired permutation tests.

Usage:
    uv run python scripts/compare_models_statistical.py \
        --reports runs/cv_euroc_mlp/cv_report.json \
                  runs/cv_euroc_lstm/cv_report.json \
                  runs/cv_euroc_lstm_v2/cv_report.json \
                  runs/cv_euroc_tcn/cv_report.json \
        --names mlp lstm_v1 lstm_v2 tcn \
        --metric corrected_final_deg \
        --outdir runs/statistical_comparison
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rich.console import Console
from rich.table import Table

from mems_ai_calibration.statistics import model_comparison_report

console = Console()


def main() -> None:
    parser = argparse.ArgumentParser(description="Statistical model comparison")
    parser.add_argument(
        "--reports", nargs="+", required=True,
        help="Paths to CV report JSON files",
    )
    parser.add_argument(
        "--names", nargs="+", default=None,
        help="Model names (one per report). If not given, uses model_type from JSON.",
    )
    parser.add_argument(
        "--metric", default="corrected_final_deg",
        help="Metric key to extract from each fold (default: corrected_final_deg)",
    )
    parser.add_argument("--outdir", required=True, help="Output directory")
    args = parser.parse_args()

    if args.names and len(args.names) != len(args.reports):
        console.print("[red]ERROR: --names must have same length as --reports[/red]")
        return

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Load per-fold errors from each report
    results: dict[str, list[float]] = {}
    for i, path_str in enumerate(args.reports):
        path = Path(path_str)
        if not path.exists():
            console.print(f"[red]WARNING: {path} not found, skipping[/red]")
            continue
        report = json.loads(path.read_text(encoding="utf-8"))
        if args.names:
            model_name = args.names[i]
        else:
            model_name = report.get("model_type", path.parent.name)
        metric_key = args.metric
        errors = [f[metric_key] for f in report["folds"]]
        results[model_name] = errors
        console.print(f"Loaded {model_name}: {len(errors)} folds from {path}")

    if len(results) < 2:
        console.print("[red]ERROR: Need at least 2 models to compare[/red]")
        return

    # Run statistical comparison
    comparison = model_comparison_report(results)

    # Print per-model table
    table = Table(title="Per-Model Statistics (Bootstrap 95% CI)")
    table.add_column("Model", style="cyan")
    table.add_column("Mean Error (deg)", justify="right")
    table.add_column("Std", justify="right")
    table.add_column("95% CI", justify="right")
    table.add_column("N", justify="right")

    for name, stats in comparison["per_model"].items():
        table.add_row(
            name,
            f"{stats['mean']:.2f}",
            f"{stats['std']:.2f}",
            f"[{stats['ci_95_lower']:.2f}, {stats['ci_95_upper']:.2f}]",
            str(stats["n_folds"]),
        )
    console.print(table)

    # Print pairwise comparison table
    pw_table = Table(title="Pairwise Permutation Tests")
    pw_table.add_column("Model A", style="cyan")
    pw_table.add_column("Model B", style="cyan")
    pw_table.add_column("Diff (A-B)", justify="right")
    pw_table.add_column("p-value", justify="right")
    pw_table.add_column("Sig.", justify="center")

    for pw in comparison["pairwise_tests"]:
        pw_table.add_row(
            pw["model_a"],
            pw["model_b"],
            f"{pw['diff_mean']:+.3f}",
            f"{pw['p_value']:.4f}",
            pw["significance"],
        )
    console.print(pw_table)

    # Save
    out_path = outdir / "statistical_comparison.json"
    out_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    console.print(f"\n[green]Saved to {out_path}[/green]")


if __name__ == "__main__":
    main()
