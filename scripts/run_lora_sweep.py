#!/usr/bin/env python3
"""Execute planned LoRA sweep jobs with max-parallel concurrency control.

Usage:
    uv run python scripts/run_lora_sweep.py \
        --datasets data/euroc_*.npz \
        --pretrained runs/pretrain/pretrained.pt \
        --output-base runs/lora_sweep \
        --max-parallel 4 \
        --dry-run
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from rich.console import Console

from mems_ai_calibration.experiments.lora_sweep import plan_lora_sweep

console = Console()


def _parse_optional_bool(value: str | None) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    lowered = value.lower()
    if lowered in {"1", "true", "yes", "y"}:
        return True
    if lowered in {"0", "false", "no", "n"}:
        return False
    raise ValueError(f"Invalid boolean value: {value}")


def execute_job(job: dict, dry_run: bool = False) -> tuple[str, bool, str]:
    """Execute a single job command.

    Args:
        job: Job dictionary with 'name' and 'command' keys.
        dry_run: If True, only print command without executing.

    Returns:
        Tuple of (job_name, success, output/error_message).
    """
    job_name = job["name"]
    cmd = job["command"]

    if dry_run:
        console.print(f"[yellow][DRY-RUN] {job_name}:[/yellow] {' '.join(cmd)}")
        return job_name, True, "dry-run (not executed)"

    console.print(f"[cyan]Starting {job_name}...[/cyan]")
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True,
        )
        console.print(f"[green]✓ {job_name} completed[/green]")
        return job_name, True, result.stdout
    except subprocess.CalledProcessError as e:
        console.print(f"[red]✗ {job_name} failed[/red]")
        return job_name, False, e.stderr


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LoRA sweep experiments")
    parser.add_argument("--datasets", nargs="+", required=True, help="Dataset .npz files (glob patterns supported)")
    parser.add_argument("--pretrained", required=True, help="Path to pretrained checkpoint")
    parser.add_argument("--output-base", required=True, help="Base output directory")
    parser.add_argument("--eval-config", default="configs/foundation_eval.yaml", help="Eval config YAML")
    parser.add_argument("--device", default="cuda:0", help="Device (default: cuda:0)")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--seq-len", type=int, default=200, help="Sequence length")
    parser.add_argument("--d-model", type=int, default=128, help="Model dimension")
    parser.add_argument("--n-heads", type=int, default=4, help="Attention heads")
    parser.add_argument("--n-layers", type=int, default=4, help="Transformer layers")
    parser.add_argument("--lora-rank", type=int, default=4, help="LoRA rank")
    parser.add_argument("--lora-alpha", type=float, default=8.0, help="LoRA alpha")
    parser.add_argument("--smooth", type=float, default=0.1, help="EMA smoothing for labels")
    parser.add_argument("--label-denoise", type=str, default="ema", help="Label denoising method: ema, savgol, or none")
    parser.add_argument("--savgol-window", type=int, default=31, help="Savitzky-Golay window length")
    parser.add_argument("--savgol-polyorder", type=int, default=3, help="Savitzky-Golay polynomial order")
    parser.add_argument("--num-workers", type=int, default=20, help="DataLoader workers")
    parser.add_argument("--pin-memory", nargs="?", const="true", default=None, help="Enable pin_memory")
    parser.add_argument("--prefetch-factor", type=int, default=2, help="DataLoader prefetch factor")
    parser.add_argument("--persistent-workers", nargs="?", const="true", default=None, help="Persistent workers")
    parser.add_argument("--max-parallel", type=int, default=1, help="Max parallel jobs")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing")
    args = parser.parse_args()

    # Expand dataset globs
    dataset_files = []
    for pattern in args.datasets:
        matches = list(Path().glob(pattern))
        if not matches:
            console.print(f"[yellow]Warning: No files matched pattern {pattern}[/yellow]")
        dataset_files.extend([str(m) for m in matches])

    if not dataset_files:
        console.print("[red]Error: No dataset files found[/red]")
        sys.exit(1)

    console.print(f"[cyan]Planning sweep for {len(dataset_files)} datasets...[/cyan]")

    # Plan jobs
    pin_memory = _parse_optional_bool(args.pin_memory)
    if pin_memory is None:
        pin_memory = args.device.startswith("cuda")

    persistent_workers = _parse_optional_bool(args.persistent_workers)
    if persistent_workers is None:
        persistent_workers = args.num_workers > 0

    jobs = plan_lora_sweep(
        dataset_files=dataset_files,
        pretrained_ckpt=args.pretrained,
        output_base=args.output_base,
        eval_config=args.eval_config,
        device=args.device,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        smooth=args.smooth,
        label_denoise=args.label_denoise,
        savgol_window=args.savgol_window,
        savgol_polyorder=args.savgol_polyorder,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        prefetch_factor=args.prefetch_factor,
        persistent_workers=persistent_workers,
    )

    console.print(f"[cyan]Generated {len(jobs)} jobs[/cyan]")

    if args.dry_run:
        console.print("[yellow]DRY-RUN MODE: Commands will not be executed[/yellow]")
        for job in jobs:
            execute_job(job, dry_run=True)
        return

    # Execute jobs with concurrency control
    console.print(f"[cyan]Executing with max-parallel={args.max_parallel}...[/cyan]")

    def run_jobs(job_list: list[dict]) -> list[tuple[str, str]]:
        failed: list[tuple[str, str]] = []
        if not job_list:
            return failed
        with ThreadPoolExecutor(max_workers=args.max_parallel) as executor:
            futures = {executor.submit(execute_job, job, args.dry_run): job for job in job_list}
            for future in as_completed(futures):
                job_name, success, message = future.result()
                if not success:
                    failed.append((job_name, message))
        return failed

    finetune_jobs = [job for job in jobs if job["name"].startswith("finetune_")]
    eval_jobs = [job for job in jobs if job["name"].startswith("eval_")]

    failed_jobs = run_jobs(finetune_jobs)
    if not failed_jobs:
        failed_jobs = run_jobs(eval_jobs)

    # Summary
    console.print("\n[bold]Summary:[/bold]")
    console.print(f"  Total jobs: {len(jobs)}")
    console.print(f"  [green]Successful: {len(jobs) - len(failed_jobs)}[/green]")
    console.print(f"  [red]Failed: {len(failed_jobs)}[/red]")

    if failed_jobs:
        console.print("\n[red]Failed jobs:[/red]")
        for job_name, error in failed_jobs:
            console.print(f"  - {job_name}")
            console.print(f"    {error[:200]}...")
        sys.exit(1)

    console.print("[green]All jobs completed successfully![/green]")


if __name__ == "__main__":
    main()
