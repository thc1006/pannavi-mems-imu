#!/usr/bin/env python3
"""Plot CV fold error distributions for model comparison."""

import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from rich.console import Console

console = Console()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports", nargs="+", required=True)
    parser.add_argument("--names", nargs="+", required=True)
    parser.add_argument("--outdir", required=True)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Load data
    all_errors = []
    for path, name in zip(args.reports, args.names):
        report = json.loads(Path(path).read_text())
        errors = [f["corrected_final_deg"] for f in report["folds"]]
        all_errors.append((name, errors))

    # Box plot
    fig, ax = plt.subplots(figsize=(10, 6))
    positions = np.arange(len(all_errors))
    bp = ax.boxplot([errors for _, errors in all_errors], positions=positions,
                     widths=0.6, patch_artist=True)

    # Color boxes
    colors = ['lightblue', 'lightgreen', 'lightcoral', 'lightyellow']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)

    ax.set_xticks(positions)
    ax.set_xticklabels([name for name, _ in all_errors])
    ax.set_ylabel('Final Attitude Error (deg)', fontsize=12)
    ax.set_title('EuRoC LOSO CV: Model Comparison', fontsize=14, fontweight='bold')
    ax.grid(True, axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(outdir / "cv_distributions.png", dpi=150, bbox_inches='tight')
    console.print(f"[green]Saved: {outdir}/cv_distributions.png[/green]")

if __name__ == "__main__":
    main()
