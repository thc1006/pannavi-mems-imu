#!/usr/bin/env python3
"""
Plot Huber loss delta sensitivity analysis.

Usage:
    uv run python scripts/plot_huber_analysis.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Load summary
summary_file = Path("runs/exp_huber_tumvi/summary.json")
summary = json.loads(summary_file.read_text())

# Extract data
results = summary["results"]
models = ["mlp", "lstm", "tcn"]
deltas = [None, 0.001, 0.005, 0.01]

# Build matrix: [model, delta] -> improvement
data = {}
for model in models:
    data[model] = {}
    for r in results:
        if r["model"] == model:
            delta_key = r["huber_delta"] if r["huber_delta"] is not None else "mse"
            data[model][delta_key] = r["improvement_pct"]

# Plotting
fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)

for i, model in enumerate(models):
    ax = axes[i]

    # Get values
    mse_val = data[model]["mse"]
    huber_vals = [data[model][d] for d in [0.001, 0.005, 0.01]]

    # X positions
    x_pos = [0, 1, 2, 3]
    y_vals = [mse_val] + huber_vals
    labels = ["MSE", "δ=0.001", "δ=0.005", "δ=0.01"]
    colors = ["green" if v > 0 else "red" for v in y_vals]

    # Bar plot
    bars = ax.bar(x_pos, y_vals, color=colors, alpha=0.7, edgecolor="black")

    # Annotations
    for j, (x, y) in enumerate(zip(x_pos, y_vals)):
        ax.text(x, y, f"{y:.1f}%", ha="center", va="bottom" if y > 0 else "top", fontsize=10)

    # Zero line
    ax.axhline(0, color="black", linestyle="--", linewidth=0.8)

    # Labels
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_title(f"{model.upper()}", fontsize=14, fontweight="bold")
    ax.set_ylabel("Improvement (%)" if i == 0 else "")
    ax.grid(axis="y", alpha=0.3)

# Main title
fig.suptitle(
    "Huber Loss Delta Sensitivity: TUM-VI room1 GTSAM\nBaseline: 4.14° (no correction)",
    fontsize=16,
    fontweight="bold",
)

plt.tight_layout()
plt.savefig("runs/exp_huber_tumvi/delta_sensitivity.png", dpi=150, bbox_inches="tight")
print(f"✓ Plot saved to: runs/exp_huber_tumvi/delta_sensitivity.png")

# Additional plot: Comparison across models for each loss
fig2, ax2 = plt.subplots(figsize=(10, 6))

width = 0.2
x_base = np.arange(4)

for i, model in enumerate(models):
    vals = [
        data[model]["mse"],
        data[model][0.001],
        data[model][0.005],
        data[model][0.01],
    ]
    x_pos = x_base + i * width
    bars = ax2.bar(x_pos, vals, width, label=model.upper(), alpha=0.7)

    # Annotations
    for x, y in zip(x_pos, vals):
        ax2.text(x, y, f"{y:.0f}", ha="center", va="bottom" if y > 0 else "top", fontsize=8)

ax2.axhline(0, color="black", linestyle="--", linewidth=0.8)
ax2.set_xticks(x_base + width)
ax2.set_xticklabels(["MSE", "Huber δ=0.001", "Huber δ=0.005", "Huber δ=0.01"])
ax2.set_ylabel("Improvement (%)")
ax2.set_title("Model Comparison Across Loss Configurations", fontsize=14, fontweight="bold")
ax2.legend()
ax2.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("runs/exp_huber_tumvi/model_comparison.png", dpi=150, bbox_inches="tight")
print(f"✓ Plot saved to: runs/exp_huber_tumvi/model_comparison.png")

print("\nSummary Statistics:")
print("=" * 60)
for model in models:
    print(f"\n{model.upper()}:")
    print(f"  MSE baseline:     {data[model]['mse']:>7.1f}%")
    print(f"  Huber δ=0.001:    {data[model][0.001]:>7.1f}%")
    print(f"  Huber δ=0.005:    {data[model][0.005]:>7.1f}%")
    print(f"  Huber δ=0.01:     {data[model][0.01]:>7.1f}%")
    huber_avg = np.mean([data[model][d] for d in [0.001, 0.005, 0.01]])
    print(f"  Huber avg:        {huber_avg:>7.1f}%")
    delta_vs_mse = data[model]['mse'] - huber_avg
    print(f"  MSE advantage:    {delta_vs_mse:>7.1f} pp")
