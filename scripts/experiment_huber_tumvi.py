#!/usr/bin/env python3
"""
Huber loss experiment orchestrator for TUM-VI room1 GTSAM data.

Trains 12 models across 3 architectures (MLP/LSTM/TCN) × 4 loss configurations
(MSE baseline + Huber with delta=0.001, 0.005, 0.01) and evaluates performance
to quantify robustness to label noise.

Run:
    PY="uv run python" make experiment_huber
    or
    uv run python scripts/experiment_huber_tumvi.py
"""

import json
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

console = Console()


@dataclass
class ExperimentConfig:
    """Single experiment configuration."""

    model: str  # "mlp", "lstm", "tcn"
    loss_fn: str  # "mse", "huber"
    huber_delta: float | None  # None for MSE, else delta value
    config_path: str

    @property
    def tag(self) -> str:
        """Short experiment tag for directory."""
        delta_str = (
            f"_{self.huber_delta:.4f}".replace(".", "").lstrip("_")
            if self.huber_delta is not None
            else ""
        )
        return f"{self.model}_{self.loss_fn}{delta_str}"

    @property
    def display_name(self) -> str:
        """Human-readable name."""
        if self.huber_delta is not None:
            return f"{self.model.upper()} + Huber(δ={self.huber_delta})"
        return f"{self.model.upper()} + MSE"


# Experiment matrix: 12 configurations
EXPERIMENTS: list[ExperimentConfig] = [
    # MLP baseline + Huber variants
    ExperimentConfig(
        "mlp", "mse", None, "configs/tumvi_mlp_gtsam.yaml"
    ),
    ExperimentConfig(
        "mlp", "huber", 0.001, "configs/tumvi_mlp_gtsam_huber_0001.yaml"
    ),
    ExperimentConfig(
        "mlp", "huber", 0.005, "configs/tumvi_mlp_gtsam_huber_0005.yaml"
    ),
    ExperimentConfig(
        "mlp", "huber", 0.01, "configs/tumvi_mlp_gtsam_huber_001.yaml"
    ),
    # LSTM v2 baseline + Huber variants
    ExperimentConfig(
        "lstm", "mse", None, "configs/tumvi_lstm_gtsam.yaml"
    ),
    ExperimentConfig(
        "lstm", "huber", 0.001, "configs/tumvi_lstm_gtsam_huber_0001.yaml"
    ),
    ExperimentConfig(
        "lstm", "huber", 0.005, "configs/tumvi_lstm_gtsam_huber.yaml"
    ),
    ExperimentConfig(
        "lstm", "huber", 0.01, "configs/tumvi_lstm_gtsam_huber_001.yaml"
    ),
    # TCN baseline + Huber variants
    ExperimentConfig(
        "tcn", "mse", None, "configs/tumvi_tcn_gtsam.yaml"
    ),
    ExperimentConfig(
        "tcn", "huber", 0.001, "configs/tumvi_tcn_gtsam_huber_0001.yaml"
    ),
    ExperimentConfig(
        "tcn", "huber", 0.005, "configs/tumvi_tcn_gtsam_huber_0005.yaml"
    ),
    ExperimentConfig(
        "tcn", "huber", 0.01, "configs/tumvi_tcn_gtsam_huber_001.yaml"
    ),
]

# Fixed data path
DATA_PATH = "data/tumvi_room1_gtsam.npz"
BASE_OUTDIR = Path("runs/exp_huber_tumvi")


def run_training(
    config: ExperimentConfig,
) -> bool:
    """Run training for a single experiment."""
    outdir = BASE_OUTDIR / config.tag

    cmd = [
        "uv",
        "run",
        "python",
        "scripts/train_mlp_bias_predictor.py",
        "--config",
        config.config_path,
        "--data",
        DATA_PATH,
        "--outdir",
        str(outdir),
    ]

    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        return True
    except subprocess.CalledProcessError as e:
        console.print(f"[red]Training failed for {config.tag}[/red]")
        console.print(f"[red]STDOUT: {e.stdout}[/red]")
        console.print(f"[red]STDERR: {e.stderr}[/red]")
        return False


def run_evaluation(
    config: ExperimentConfig,
) -> bool:
    """Run evaluation for a single experiment."""
    outdir = BASE_OUTDIR / config.tag
    model_pt = outdir / "model.pt"

    if not model_pt.exists():
        console.print(f"[red]Model file not found: {model_pt}[/red]")
        return False

    cmd = [
        "uv",
        "run",
        "python",
        "scripts/evaluate_drift.py",
        "--config",
        config.config_path,
        "--data",
        DATA_PATH,
        "--ckpt",
        str(model_pt),
        "--outdir",
        str(outdir),
    ]

    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        return True
    except subprocess.CalledProcessError as e:
        console.print(f"[red]Evaluation failed for {config.tag}[/red]")
        console.print(f"[red]STDOUT: {e.stdout}[/red]")
        console.print(f"[red]STDERR: {e.stderr}[/red]")
        return False


def extract_metrics(config: ExperimentConfig) -> dict[str, Any] | None:
    """Load and parse metrics.json for an experiment."""
    outdir = BASE_OUTDIR / config.tag
    metrics_file = outdir / "metrics.json"

    if not metrics_file.exists():
        console.print(f"[yellow]Metrics file not found: {metrics_file}[/yellow]")
        return None

    try:
        return json.loads(metrics_file.read_text())
    except Exception as e:
        console.print(f"[red]Failed to parse metrics: {e}[/red]")
        return None


def run_experiment(config: ExperimentConfig) -> dict[str, Any] | None:
    """Run complete experiment pipeline: train + eval + extract metrics."""
    console.print(
        f"\n[cyan]{'=' * 70}[/cyan]"
    )
    console.print(
        f"[cyan]Running: {config.display_name}[/cyan]"
    )
    console.print(
        f"[cyan]Config: {config.config_path}[/cyan]"
    )
    console.print(
        f"[cyan]{'=' * 70}[/cyan]"
    )

    # Training
    console.print("[yellow]Training...[/yellow]")
    if not run_training(config):
        return None

    # Evaluation
    console.print("[yellow]Evaluating...[/yellow]")
    if not run_evaluation(config):
        return None

    # Extract metrics
    metrics = extract_metrics(config)
    if metrics is None:
        return None

    result = {
        "model": config.model,
        "loss_fn": config.loss_fn,
        "huber_delta": config.huber_delta,
        "baseline_final_deg": metrics.get("baseline_final_deg"),
        "corrected_final_deg": metrics.get("corrected_final_deg"),
        "improvement_pct": metrics.get("improvement_pct"),
    }

    console.print(f"[green]✓ Baseline: {result['baseline_final_deg']:.2f}°[/green]")
    console.print(f"[green]✓ Corrected: {result['corrected_final_deg']:.2f}°[/green]")
    console.print(
        f"[green]✓ Improvement: {result['improvement_pct']:.1f}%[/green]"
    )

    return result


def main():
    """Main orchestration function."""
    BASE_OUTDIR.mkdir(parents=True, exist_ok=True)

    console.print("\n" + "[bold blue]" + "=" * 70 + "[/bold blue]")
    console.print("[bold blue]Huber Loss Experiment: TUM-VI room1 GTSAM[/bold blue]")
    console.print(f"[bold blue]Timestamp: {datetime.now().isoformat()}[/bold blue]")
    console.print(
        f"[bold blue]Output dir: {BASE_OUTDIR}[/bold blue]"
    )
    console.print("[bold blue]" + "=" * 70 + "[/bold blue]\n")

    # Check data file
    if not Path(DATA_PATH).exists():
        console.print(f"[red]ERROR: Data file not found: {DATA_PATH}[/red]")
        console.print("[red]Run 'make demo' or 'PY=\"uv run python\" make demo' first.[/red]")
        return 1

    # Run all experiments
    results = []
    failed = []

    for i, config in enumerate(EXPERIMENTS, start=1):
        console.print(f"\n[cyan][{i}/{len(EXPERIMENTS)}][/cyan]")
        result = run_experiment(config)
        if result:
            results.append(result)
        else:
            failed.append(config.tag)

    # Print summary table
    console.print("\n" + "[bold blue]" + "=" * 70 + "[/bold blue]")
    console.print("[bold blue]SUMMARY[/bold blue]")
    console.print("[bold blue]" + "=" * 70 + "[/bold blue]\n")

    if results:
        table = Table(title="Experiment Results", show_header=True, header_style="bold")
        table.add_column("Model", style="cyan")
        table.add_column("Loss", style="magenta")
        table.add_column("Delta", style="yellow")
        table.add_column("Baseline (°)", justify="right")
        table.add_column("Corrected (°)", justify="right")
        table.add_column("Improvement (%)", justify="right")

        for result in results:
            table.add_row(
                result["model"].upper(),
                result["loss_fn"],
                (
                    f"{result['huber_delta']:.4f}"
                    if result["huber_delta"]
                    else "—"
                ),
                f"{result['baseline_final_deg']:.2f}",
                f"{result['corrected_final_deg']:.2f}",
                f"{result['improvement_pct']:.1f}",
            )

        console.print(table)

    # Save summary to JSON
    summary = {
        "timestamp": datetime.now().isoformat(),
        "total_experiments": len(EXPERIMENTS),
        "successful": len(results),
        "failed": len(failed),
        "failed_tags": failed,
        "data_path": DATA_PATH,
        "results": results,
    }

    summary_file = BASE_OUTDIR / "summary.json"
    summary_file.write_text(json.dumps(summary, indent=2))
    console.print(f"\n[green]✓ Summary saved to: {summary_file}[/green]")

    # Print statistics per model
    console.print("\n[bold blue]Per-Model Statistics[/bold blue]\n")
    for model in ["mlp", "lstm", "tcn"]:
        model_results = [r for r in results if r["model"] == model]
        if not model_results:
            continue

        improvements = [r["improvement_pct"] for r in model_results]
        avg_improvement = sum(improvements) / len(improvements)
        best_config = max(model_results, key=lambda r: r["improvement_pct"])

        console.print(f"[cyan]{model.upper()}[/cyan]:")
        console.print(f"  Configurations: {len(model_results)}/4")
        console.print(f"  Avg Improvement: {avg_improvement:.1f}%")
        delta_str = (
            "δ=" + str(best_config["huber_delta"])
            if best_config["huber_delta"]
            else "baseline"
        )
        improve = best_config["improvement_pct"]
        best_str = f"{best_config['loss_fn']}({delta_str}) → {improve:.1f}%"
        console.print(f"  Best: {best_str}")

    # Exit code
    if failed:
        console.print(
            f"\n[yellow]⚠ {len(failed)} experiment(s) failed:[/yellow]"
        )
        for tag in failed:
            console.print(f"  {tag}")
        return 1

    console.print("\n[green bold]✓ All experiments completed successfully![/green bold]")
    return 0


if __name__ == "__main__":
    exit(main())
