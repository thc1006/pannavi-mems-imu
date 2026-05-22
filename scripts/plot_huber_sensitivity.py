#!/usr/bin/env python3
"""Plot Huber loss delta sensitivity from experiment results."""

import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from rich.console import Console

console = Console()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", required=True, help="summary.json from exp_huber")
    parser.add_argument("--outdir", required=True, help="Output directory")
    args = parser.parse_args()

    summary = json.loads(Path(args.summary).read_text())
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Extract data
    models = {}
    for exp in summary["experiments"]:
        model = exp["model"]
        loss = exp["loss"]
        delta = exp.get("delta")
        improvement = exp["improvement_pct"]

        if model not in models:
            models[model] = {"deltas": [], "improvements": []}

        if loss == "mse":
            models[model]["mse_baseline"] = improvement
        else:
            models[model]["deltas"].append(delta)
            models[model]["improvements"].append(improvement)

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for i, (model_name, ax) in enumerate(zip(["mlp", "lstm", "tcn"], axes)):
        data = models[model_name]
        deltas = data["deltas"]
        improvements = data["improvements"]
        mse_baseline = data["mse_baseline"]

        # Sort by delta
        sorted_pairs = sorted(zip(deltas, improvements))
        deltas_sorted, improvements_sorted = zip(*sorted_pairs)

        ax.plot(deltas_sorted, improvements_sorted, 'o-', linewidth=2, markersize=8)
        ax.axhline(mse_baseline, color='red', linestyle='--', label=f'MSE baseline ({mse_baseline:.1f}%)')
        ax.axhline(0, color='gray', linestyle=':')
        ax.set_xlabel('Huber Delta (δ)', fontsize=12)
        ax.set_ylabel('Improvement (%)', fontsize=12)
        ax.set_title(f'{model_name.upper()}', fontsize=14, fontweight='bold')
        ax.set_xscale('log')
        ax.grid(True, alpha=0.3)
        ax.legend()

    plt.tight_layout()
    plt.savefig(outdir / "huber_sensitivity.png", dpi=150, bbox_inches='tight')
    console.print(f"[green]Saved: {outdir}/huber_sensitivity.png[/green]")

if __name__ == "__main__":
    main()
