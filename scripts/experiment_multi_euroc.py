#!/usr/bin/env python3
"""Multi-dataset training experiment on EuRoC 5 sequences.

Trains MLP/LSTM/TCN models on combined EuRoC data, then evaluates
on each sequence individually for per-sequence performance analysis.

Usage:
    uv run python scripts/experiment_multi_euroc.py

Output:
    runs/exp_multi_euroc/
        mlp/
            model.pt
            normalizer.npz
            train_report.json
            eval_euroc_V1_02/
                metrics.json
                attitude_error.png
            ...
        lstm/
        tcn/
        summary.json
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

console = Console()

# Model and config pairs
MODELS = [
    ("mlp", "configs/multi_euroc_mlp.yaml"),
    ("lstm", "configs/multi_euroc_lstm.yaml"),
    ("tcn", "configs/multi_euroc_tcn.yaml"),
]

# EuRoC sequences
EUROC_SEQS = [
    "euroc_V1_02",
    "euroc_V1_03",
    "euroc_V2_01",
    "euroc_V2_02",
    "euroc_V2_03",
]

BASE_OUTDIR = Path("runs/exp_multi_euroc")


def _run_cmd(cmd: list[str], desc: str) -> bool:
    """Run a command and report success/failure."""
    try:
        subprocess.run(cmd, check=True, capture_output=False)
        return True
    except subprocess.CalledProcessError as e:
        console.print(f"[red]ERROR ({desc}): {e}[/red]")
        return False


def train_model(model: str, config: str) -> Path | None:
    """Train a single model on combined EuRoC data.

    Args:
        model: Model name (mlp/lstm/tcn)
        config: Path to config file

    Returns:
        Output directory if successful, None otherwise
    """
    outdir = BASE_OUTDIR / model
    console.print(
        f"\n[bold cyan]Training {model.upper()} on 5 EuRoC sequences...[/bold cyan]"
    )

    cmd = [
        "uv",
        "run",
        "python",
        "scripts/train_multi_dataset.py",
        "--config",
        config,
        "--outdir",
        str(outdir),
    ]

    if not _run_cmd(cmd, f"train_{model}"):
        return None

    console.print(f"[green]✓ {model.upper()} training complete[/green]")
    return outdir


def evaluate_sequence(
    model: str, outdir: Path, seq_name: str
) -> dict[str, Any] | None:
    """Evaluate a trained model on a single EuRoC sequence.

    Args:
        model: Model name
        outdir: Path to model output directory
        seq_name: EuRoC sequence name

    Returns:
        Dictionary with metrics if successful, None otherwise
    """
    data_path = Path("data") / f"{seq_name}.npz"
    if not data_path.exists():
        console.print(f"[yellow]WARNING: {data_path} not found, skipping {seq_name}[/yellow]")
        return None

    eval_outdir = outdir / f"eval_{seq_name}"

    # Find config file
    config_path = Path("configs") / f"multi_{model.lower()}_mlp.yaml"
    if not config_path.exists():
        # Fallback: use the training config
        config_path = Path("configs") / f"multi_euroc_{model}.yaml"
    if not config_path.exists():
        console.print(f"[red]ERROR: Config not found for {model}[/red]")
        return None

    cmd = [
        "uv",
        "run",
        "python",
        "scripts/evaluate_drift.py",
        "--config",
        str(config_path),
        "--data",
        str(data_path),
        "--ckpt",
        str(outdir / "model.pt"),
        "--outdir",
        str(eval_outdir),
    ]

    console.print(f"  [cyan]Evaluating {seq_name}...[/cyan]", end=" ")
    if not _run_cmd(cmd, f"eval_{model}_{seq_name}"):
        console.print("[red]FAILED[/red]")
        return None

    metrics_path = eval_outdir / "metrics.json"
    if not metrics_path.exists():
        console.print(f"[red]ERROR: metrics.json not found in {eval_outdir}[/red]")
        return None

    try:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        console.print("[green]✓[/green]")
        return {
            "sequence": seq_name,
            "baseline_final_deg": metrics["baseline_final_deg"],
            "corrected_final_deg": metrics["corrected_final_deg"],
            "improvement_pct": metrics["improvement_pct"],
        }
    except (json.JSONDecodeError, KeyError) as e:
        console.print(f"[red]ERROR parsing metrics: {e}[/red]")
        return None


def print_results(all_results: dict[str, Any]) -> None:
    """Print results in a nicely formatted table."""
    console.print("\n[bold]=" * 80)
    console.print("[bold]MULTI-EUROC EXPERIMENT RESULTS[/bold]")
    console.print("[bold]=" * 80)

    for model in ["mlp", "lstm", "tcn"]:
        if model not in all_results:
            continue

        data = all_results[model]
        console.print(f"\n[bold cyan]{model.upper()} Model[/bold cyan]")

        # Per-sequence table
        table = Table(title="Per-Sequence Results")
        table.add_column("Sequence", style="cyan")
        table.add_column("Baseline (°)", style="magenta")
        table.add_column("Corrected (°)", style="green")
        table.add_column("Improvement (%)", style="yellow")

        for res in data["per_sequence"]:
            table.add_row(
                res["sequence"],
                f"{res['baseline_final_deg']:.2f}",
                f"{res['corrected_final_deg']:.2f}",
                f"{res['improvement_pct']:.1f}",
            )

        console.print(table)

        # Summary
        mean_imp = data["mean_improvement_pct"]
        console.print(f"[bold]Mean Improvement: {mean_imp:.1f}%[/bold]")


def main() -> int:
    """Run the full experiment."""
    BASE_OUTDIR.mkdir(parents=True, exist_ok=True)

    all_results: dict[str, Any] = {}

    for model, config in MODELS:
        # Train
        outdir = train_model(model, config)
        if outdir is None:
            console.print(f"[red]Training {model} failed, skipping[/red]")
            continue

        # Evaluate on each sequence
        seq_results = []
        for seq in EUROC_SEQS:
            res = evaluate_sequence(model, outdir, seq)
            if res is not None:
                seq_results.append(res)

        if not seq_results:
            console.print(f"[yellow]No eval results for {model}, skipping[/yellow]")
            continue

        # Compute stats
        mean_improvement = sum(r["improvement_pct"] for r in seq_results) / len(
            seq_results
        )
        std_improvement = (
            (
                sum(
                    (r["improvement_pct"] - mean_improvement) ** 2 for r in seq_results
                )
                / len(seq_results)
            )
            ** 0.5
        )
        min_improvement = min(r["improvement_pct"] for r in seq_results)
        max_improvement = max(r["improvement_pct"] for r in seq_results)

        all_results[model] = {
            "per_sequence": seq_results,
            "mean_improvement_pct": mean_improvement,
            "std_improvement_pct": std_improvement,
            "min_improvement_pct": min_improvement,
            "max_improvement_pct": max_improvement,
            "num_sequences": len(seq_results),
        }

    # Print results
    if all_results:
        print_results(all_results)

    # Save summary
    summary_path = BASE_OUTDIR / "summary.json"
    summary_data = {"models": all_results, "experiment": "multi_euroc"}
    summary_path.write_text(json.dumps(summary_data, indent=2), encoding="utf-8")
    console.print(f"\n[green]✓ Summary saved: {summary_path}[/green]")

    # Return exit code based on results
    if not all_results:
        console.print("[red]No results generated[/red]")
        return 1

    console.print("\n[bold green]Experiment complete![/bold green]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
