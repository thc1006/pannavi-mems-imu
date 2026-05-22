#!/usr/bin/env python3
"""PINN confirmatory study runner.

Tests H1-H4: whether small λ provides beneficial regularization,
whether optimal λ is model-dependent, and whether PINN specifically
helps on low-drift sequences.

Experiment matrix:
    5 λ × 3 models × 2 datasets × 5 seeds = 150 experiments

Usage:
    python scripts/run_pinn_confirmatory.py --machine 3090 --model lstm
    python scripts/run_pinn_confirmatory.py --machine pro6000 --model tcn --model transformer
    python scripts/run_pinn_confirmatory.py --dry-run
    python scripts/run_pinn_confirmatory.py --machine 3090 --model transformer --dataset euroc --lambda 0.01 --seeds 42 --parallel-jobs 1
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import multiprocessing
import os
import resource
import socket
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

# ── Fix EMFILE: raise fd limit before anything else ──────────────
def _raise_fd_limit(target: int = 65536) -> None:
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    new_soft = min(target, hard) if hard > 0 else target
    if soft < new_soft:
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (new_soft, hard))
        except (ValueError, OSError):
            pass

_raise_fd_limit()

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("TORCHINDUCTOR_CUDAGRAPHS", "0")

from mems_ai_calibration.cross_validation import leave_one_room_out
from mems_ai_calibration.dataset import NpzDataset
from mems_ai_calibration.training import TrainConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [PID %(process)d] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────────────────

EUROC_SEQS = ["V1_02", "V1_03", "V2_01", "V2_02", "V2_03"]
TUMVI_ROOMS = ["room1", "room2", "room3", "room4", "room5", "room6"]
SEEDS = [42, 123, 314, 2024, 31415]
LAMBDAS = [0.0, 0.001, 0.01, 0.1, 1.0]

# ── Hardware profiles ────────────────────────────────────────────────

HARDWARE_PROFILES = {
    "3090": {
        "parallel_jobs": 2,
        "batch_size": 3072,
        "min_batch_size": 128,
        "num_workers": 2,
        "prefetch_factor": 2,
    },
    "pro6000": {
        "parallel_jobs": 6,
        "batch_size": 2048,
        "min_batch_size": 256,
        "num_workers": 2,
        "prefetch_factor": 2,
    },
    "5090": {
        "parallel_jobs": 4,
        "batch_size": 4096,
        "min_batch_size": 256,
        "num_workers": 4,
        "prefetch_factor": 4,
    },
    "4080-0": {
        "parallel_jobs": 2,
        "batch_size": 1024,
        "min_batch_size": 64,
        "num_workers": 2,
        "prefetch_factor": 2,
    },
    "4080-1": {
        "parallel_jobs": 2,
        "batch_size": 1024,
        "min_batch_size": 64,
        "num_workers": 2,
        "prefetch_factor": 2,
    },
    "spark": {
        "parallel_jobs": 2,
        "batch_size": 2048,
        "min_batch_size": 256,
        "num_workers": 2,
        "prefetch_factor": 2,
    },
    "5080": {
        "parallel_jobs": 2,
        "batch_size": 1024,
        "min_batch_size": 64,
        "num_workers": 2,
        "prefetch_factor": 2,
    },
    "2080": {
        "parallel_jobs": 1,
        "batch_size": 4096,
        "min_batch_size": 128,
        "num_workers": 0,
        "prefetch_factor": None,
    },
    "3060": {
        "parallel_jobs": 2,
        "batch_size": 768,
        "min_batch_size": 64,
        "num_workers": 2,
        "prefetch_factor": 2,
    },
    "acarcubb": {
        "parallel_jobs": 3,
        "batch_size": 2048,
        "min_batch_size": 64,
        "num_workers": 2,
        "prefetch_factor": 2,
    },
    "nano5": {
        "parallel_jobs": 4,       # H100 80GB single-GPU: 4 × ~10GB peak = 40GB, safe margin
        "batch_size": 8192,       # H100 HBM3 bandwidth handles this easily
        "min_batch_size": 512,
        "num_workers": 0,         # in-process loading: 12 CPUs not enough for DL workers
        "prefetch_factor": None,  # N/A with num_workers=0
        "persistent_workers": False,
    },
    "c008": {
        "parallel_jobs": 1,
        "batch_size": 4096,
        "min_batch_size": 256,
        "num_workers": 0,
        "prefetch_factor": None,
    },
    "metacentrum": {
        "parallel_jobs": 4,       # PBS only gives 4 CPUs (higher = queue_list error)
        "batch_size": 8192,
        "min_batch_size": 512,
        "num_workers": 0,         # in-process: 4 CPUs shared by 4 parallel jobs
        "prefetch_factor": None,  # N/A with num_workers=0
        "persistent_workers": False,
    },
}

# ── Per-model base configs (matching verified baselines) ─────────────

MODEL_CONFIGS = {
    "lstm": {
        "model_type": "lstm",
        "lstm_hidden": 64,
        "lstm_layers": 2,
        "lstm_use_layer_norm": True,
        "lstm_use_residual": True,
        "lstm_pooling": "attention",
        "hidden": [64, 64],
        "window": 50,
        "seq_len": 200,
        "dropout": 0.2,
        "lr": 1e-3,
        "epochs": 200,
        "val_split": 0.2,
        "optimizer_type": "adamw",
        "weight_decay": 1e-4,
        "gradient_clip": 1.0,
        "use_scheduler": True,
        "warmup_epochs": 20,
        "scheduler_eta_min": 1e-6,
        "early_stopping_patience": 15,
    },
    "tcn": {
        "model_type": "tcn",
        "tcn_num_channels": [32, 64, 64, 128, 128],
        "tcn_kernel_size": 3,
        "tcn_pooling": "attention",
        "hidden": [64, 64],
        "window": 50,
        "seq_len": 200,
        "dropout": 0.2,
        "lr": 1e-3,
        "epochs": 200,
        "val_split": 0.2,
        "optimizer_type": "adamw",
        "weight_decay": 1e-4,
        "gradient_clip": 1.0,
        "use_scheduler": True,
        "warmup_epochs": 20,
        "scheduler_eta_min": 1e-6,
        "early_stopping_patience": 20,
    },
    "transformer": {
        "model_type": "transformer",
        "transformer_d_model": 128,
        "transformer_n_heads": 4,
        "transformer_n_layers": 2,
        "transformer_d_ff": 0,  # 4 * d_model = 512
        "transformer_max_seq_len": 1024,
        "transformer_use_cls_token": True,
        "hidden": [64, 64],
        "window": 50,
        "seq_len": 200,
        "dropout": 0.2,
        "lr": 5e-4,
        "epochs": 200,
        "val_split": 0.2,
        "optimizer_type": "adamw",
        "weight_decay": 1e-4,
        "gradient_clip": 1.0,
        "use_scheduler": True,
        "warmup_epochs": 20,
        "scheduler_eta_min": 1e-6,
        "early_stopping_patience": 15,
    },
}

# Dataset-specific smooth overrides
DATASET_SMOOTH = {
    "euroc": 0.1,
    "tumvi": 0.01,
}

# ── Experiment spec ──────────────────────────────────────────────────

@dataclass
class PINNJobSpec:
    model: str         # "lstm" | "tcn" | "transformer"
    dataset: str       # "euroc" | "tumvi"
    lam: float         # physics_loss_weight (0 = baseline)
    seed: int
    exp_id: str = ""

    def __post_init__(self):
        if not self.exp_id:
            lam_tag = f"lambda{self.lam:.4f}".rstrip("0").rstrip(".")
            self.exp_id = f"{self.model}_{self.dataset}_{lam_tag}_s{self.seed}"


def _build_all_jobs(
    models: list[str] | None = None,
    datasets: list[str] | None = None,
    lambdas: list[float] | None = None,
    seeds: list[int] | None = None,
) -> list[PINNJobSpec]:
    """Build the full experiment matrix."""
    _models = models or list(MODEL_CONFIGS.keys())
    _datasets = datasets or ["euroc", "tumvi"]
    _lambdas = lambdas or LAMBDAS
    _seeds = seeds or SEEDS

    jobs: list[PINNJobSpec] = []
    for model in _models:
        for dataset in _datasets:
            for lam in _lambdas:
                for seed in _seeds:
                    jobs.append(PINNJobSpec(
                        model=model, dataset=dataset, lam=lam, seed=seed,
                    ))
    return jobs


def _build_train_config(
    spec: PINNJobSpec,
    hw: dict[str, Any],
    *,
    no_shuffle: bool = False,
    label_denoise: str | None = None,
) -> TrainConfig:
    """Build a TrainConfig for a PINN confirmatory experiment."""
    base = MODEL_CONFIGS[spec.model]

    # PINN settings
    if spec.lam > 0:
        physics_loss = "pinn"
        physics_loss_weight = spec.lam
    else:
        physics_loss = "none"
        physics_loss_weight = 0.0

    kwargs: dict[str, Any] = {
        # From model base config
        "model_type": base["model_type"],
        "window": base["window"],
        "hidden": base["hidden"],
        "dropout": base["dropout"],
        "batch_size": hw["batch_size"],
        "lr": base["lr"],
        "epochs": base["epochs"],
        "val_split": base["val_split"],
        "device": "auto",
        "smooth": DATASET_SMOOTH[spec.dataset],
        "seq_len": base["seq_len"],
        "optimizer_type": base["optimizer_type"],
        "weight_decay": base["weight_decay"],
        "gradient_clip": base["gradient_clip"],
        "use_scheduler": base["use_scheduler"],
        "warmup_epochs": base["warmup_epochs"],
        "scheduler_eta_min": base["scheduler_eta_min"],
        "early_stopping_patience": base["early_stopping_patience"],
        # Fixed: MSE loss, no OOD, temporal_split=True
        "loss_fn": "mse",
        "enable_ood_gate": False,
        "enable_low_drift_fallback": False,
        "temporal_split": True,
        # Shuffle override for controlled experiments
        **({"shuffle_train": False} if no_shuffle else {}),
        # Label denoising override (use "none" for Strategy A consistency)
        **({"label_denoise": label_denoise} if label_denoise is not None else {}),
        # PINN settings
        "physics_loss": physics_loss,
        "physics_loss_weight": physics_loss_weight,
        "pinn_smooth_weight": 0.0,  # Was 0.01 — BUG: meaningless with shuffle=ON (random pairs, not consecutive)
        "pinn_warmup_epochs": 5,
        # Hardware
        "num_workers": hw["num_workers"],
        "pin_memory": True,
        "prefetch_factor": hw["prefetch_factor"],
        "persistent_workers": hw.get("persistent_workers", True),
        "use_tf32": True,
        "matmul_precision": "high",
        "cudnn_benchmark": True,
        "use_amp": True,
        "oom_retry": True,
        "min_batch_size": hw["min_batch_size"],
    }

    # Model-specific architecture params
    if spec.model == "lstm":
        kwargs.update({
            "lstm_hidden": base["lstm_hidden"],
            "lstm_layers": base["lstm_layers"],
            "lstm_use_layer_norm": base["lstm_use_layer_norm"],
            "lstm_use_residual": base["lstm_use_residual"],
            "lstm_pooling": base["lstm_pooling"],
        })
    elif spec.model == "tcn":
        kwargs.update({
            "tcn_num_channels": base["tcn_num_channels"],
            "tcn_kernel_size": base["tcn_kernel_size"],
            "tcn_pooling": base["tcn_pooling"],
        })
    elif spec.model == "transformer":
        kwargs.update({
            "transformer_d_model": base["transformer_d_model"],
            "transformer_n_heads": base["transformer_n_heads"],
            "transformer_n_layers": base["transformer_n_layers"],
            "transformer_d_ff": base["transformer_d_ff"],
            "transformer_max_seq_len": base["transformer_max_seq_len"],
            "transformer_use_cls_token": base["transformer_use_cls_token"],
        })

    return TrainConfig(**kwargs)


# ── Dataset loading ──────────────────────────────────────────────────

def _load_datasets(data_dir: Path, dataset: str) -> dict[str, NpzDataset]:
    if dataset == "euroc":
        d: dict[str, NpzDataset] = {}
        for seq in EUROC_SEQS:
            npz = data_dir / f"euroc_{seq}.npz"
            if not npz.exists():
                raise FileNotFoundError(f"Missing: {npz}")
            d[seq] = NpzDataset.load(str(npz))
        return d
    elif dataset == "tumvi":
        d = {}
        for room in TUMVI_ROOMS:
            npz = data_dir / f"tumvi_{room}.npz"
            if not npz.exists():
                raise FileNotFoundError(f"Missing: {npz}")
            d[room] = NpzDataset.load(str(npz))
        return d
    else:
        raise ValueError(f"Unknown dataset: {dataset}")


# ── Single job runner ────────────────────────────────────────────────

def _run_single_job(
    spec_dict: dict[str, Any],
    *,
    data_dir: str,
    output_root: str,
    hw_profile: dict[str, Any],
    no_shuffle: bool = False,
    label_denoise: str | None = None,
) -> dict[str, Any]:
    """Run a single PINN experiment. Called in a subprocess."""
    t0 = time.time()
    spec = PINNJobSpec(**spec_dict)
    run_dir = Path(output_root) / spec.exp_id
    report_path = run_dir / "cv_report.json"

    # Resume support: skip if already done
    if report_path.exists():
        try:
            with open(report_path) as f:
                report = json.load(f)
            if not report.get("_placeholder"):
                logger.info("SKIP (exists): %s", spec.exp_id)
                return {
                    "exp_id": spec.exp_id, "status": "skipped",
                    "global_improvement_pct": report.get("global_improvement_pct"),
                    "mean_final_error_deg": report.get("mean_final_error_deg"),
                    "elapsed_s": 0,
                }
        except Exception:
            pass

    logger.info("START: %s (lambda=%.4f)", spec.exp_id, spec.lam)
    try:
        cfg = _build_train_config(spec, hw_profile, no_shuffle=no_shuffle, label_denoise=label_denoise)
        datasets = _load_datasets(Path(data_dir), spec.dataset)
        run_dir.mkdir(parents=True, exist_ok=True)

        # Save config for reproducibility
        cfg_path = run_dir / "train_config.json"
        cfg_path.write_text(json.dumps(asdict(cfg), indent=2, default=str))

        result = leave_one_room_out(
            room_datasets=datasets,
            cfg=cfg,
            outdir=run_dir,
            seed=spec.seed,
        )

        report_data = result.to_dict()
        # Add PINN-specific metadata
        report_data["pinn_lambda"] = spec.lam
        report_data["pinn_model"] = spec.model
        report_data["pinn_dataset"] = spec.dataset
        report_data["pinn_seed"] = spec.seed
        report_path.write_text(json.dumps(report_data, indent=2, default=str))

        elapsed = time.time() - t0
        logger.info(
            "DONE: %s — %.1f° (global_imp=%.1f%%) in %.0fs",
            spec.exp_id,
            result.mean_final_error,
            result.global_improvement_pct,
            elapsed,
        )
        return {
            "exp_id": spec.exp_id, "status": "success",
            "global_improvement_pct": result.global_improvement_pct,
            "mean_final_error_deg": result.mean_final_error,
            "std_final_error_deg": result.std_final_error,
            "elapsed_s": elapsed,
        }
    except Exception as exc:
        elapsed = time.time() - t0
        tb = traceback.format_exc()
        logger.error("FAIL: %s — %s\n%s", spec.exp_id, exc, tb)
        try:
            err_path = run_dir / "error.txt"
            run_dir.mkdir(parents=True, exist_ok=True)
            err_path.write_text(f"{exc}\n\n{tb}")
        except OSError:
            pass
        return {
            "exp_id": spec.exp_id, "status": "failed",
            "error": str(exc), "elapsed_s": elapsed,
        }
    finally:
        gc.collect()
        try:
            import torch as _t
            if _t.cuda.is_available():
                _t.cuda.empty_cache()
        except Exception:
            pass


# ── Main ─────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="PINN confirmatory study runner")
    ap.add_argument(
        "--machine", choices=list(HARDWARE_PROFILES.keys()),
        help="Machine name (hardware params)",
    )
    ap.add_argument("--parallel-jobs", type=int, default=0,
                    help="Override parallel jobs (0 = use profile default)")
    ap.add_argument("--data-dir", default="data",
                    help="Directory containing euroc_*.npz and tumvi_*.npz")
    ap.add_argument("--output-dir", default="runs/pinn_confirmatory",
                    help="Output directory for experiment results")
    ap.add_argument("--model", action="append", dest="models",
                    choices=["lstm", "tcn", "transformer"],
                    help="Filter to specific model(s); repeatable")
    ap.add_argument("--dataset", action="append", dest="datasets",
                    choices=["euroc", "tumvi"],
                    help="Filter to specific dataset(s); repeatable")
    ap.add_argument("--lambda", action="append", dest="lambdas", type=float,
                    help="Filter to specific lambda(s); repeatable (e.g. --lambda 0 --lambda 0.01)")
    ap.add_argument("--seeds", type=str, default="",
                    help="Comma-separated seed filter (e.g. '42,123')")
    ap.add_argument("--no-shuffle", action="store_true",
                    help="Force shuffle=OFF for controlled comparison (shuffle confound isolation)")
    ap.add_argument("--label-denoise", default=None,
                    choices=["ema", "savgol", "none"],
                    help="Override label_denoise (default: TrainConfig default 'ema'). "
                         "Use 'none' for Strategy A consistency.")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print experiment list without running")
    args = ap.parse_args()

    # Parse seed filter
    seed_filter = None
    if args.seeds:
        seed_filter = [int(s) for s in args.seeds.split(",")]

    all_jobs = _build_all_jobs(
        models=args.models,
        datasets=args.datasets,
        lambdas=args.lambdas,
        seeds=seed_filter,
    )

    if args.dry_run:
        print(f"Total experiments: {len(all_jobs)}")
        print(f"{'#':>3}  {'exp_id':<50}  {'model':<12}  {'dataset':<6}  {'lambda':<8}  {'seed':<6}")
        print("-" * 95)
        for i, j in enumerate(all_jobs, 1):
            print(f"{i:3d}  {j.exp_id:<50}  {j.model:<12}  {j.dataset:<6}  {j.lam:<8.4f}  {j.seed:<6}")

        # Summary by factor
        models_set = sorted(set(j.model for j in all_jobs))
        datasets_set = sorted(set(j.dataset for j in all_jobs))
        lambdas_set = sorted(set(j.lam for j in all_jobs))
        seeds_set = sorted(set(j.seed for j in all_jobs))
        print(f"\nModels:   {models_set}")
        print(f"Datasets: {datasets_set}")
        print(f"Lambdas:  {lambdas_set}")
        print(f"Seeds:    {seeds_set}")
        print(f"Matrix:   {len(lambdas_set)}λ × {len(models_set)} models × "
              f"{len(datasets_set)} datasets × {len(seeds_set)} seeds = {len(all_jobs)}")
        return

    if not args.machine:
        hostname = socket.gethostname()
        machine = None
        for name in HARDWARE_PROFILES:
            if name in hostname.lower():
                machine = name
                break
        if machine is None:
            print(f"Cannot auto-detect machine from hostname '{hostname}'.")
            print(f"Use --machine {{{','.join(HARDWARE_PROFILES.keys())}}}")
            sys.exit(1)
    else:
        machine = args.machine

    hw = HARDWARE_PROFILES[machine]
    n_parallel = args.parallel_jobs if args.parallel_jobs > 0 else hw["parallel_jobs"]

    # Check data availability
    data_dir = Path(args.data_dir)
    datasets_needed = sorted(set(j.dataset for j in all_jobs))
    for ds in datasets_needed:
        if ds == "euroc":
            for seq in EUROC_SEQS:
                p = data_dir / f"euroc_{seq}.npz"
                if not p.exists():
                    print(f"ERROR: Missing data file: {p}")
                    sys.exit(1)
        elif ds == "tumvi":
            for room in TUMVI_ROOMS:
                p = data_dir / f"tumvi_{room}.npz"
                if not p.exists():
                    print(f"ERROR: Missing data file: {p}")
                    sys.exit(1)
    print(f"Data check passed: all required files exist in {data_dir}")

    # Filter jobs that already have results
    output_root = Path(args.output_dir)
    pending = []
    skipped = 0
    for j in all_jobs:
        report_path = output_root / j.exp_id / "cv_report.json"
        if report_path.exists():
            try:
                data = json.loads(report_path.read_text())
                if not data.get("_placeholder"):
                    skipped += 1
                    continue
            except Exception:
                pass
        pending.append(j)

    print(f"\n=== PINN Confirmatory Study on {machine} ===")
    print(f"Total: {len(all_jobs)} | Pending: {len(pending)} | Skipped: {skipped}")
    print(f"Parallel jobs: {n_parallel} | Batch size: {hw['batch_size']}")
    print(f"Output: {output_root}")
    print()

    if not pending:
        print("All experiments complete!")
        return

    results: list[dict[str, Any]] = []
    t_start = time.time()

    mp_ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=n_parallel, mp_context=mp_ctx) as pool:
        futures = {}
        for j in pending:
            fut = pool.submit(
                _run_single_job,
                asdict(j),
                data_dir=str(Path(args.data_dir).resolve()),
                output_root=str(output_root.resolve()),
                hw_profile=hw,
                no_shuffle=args.no_shuffle,
                label_denoise=args.label_denoise,
            )
            futures[fut] = j.exp_id

        for fut in as_completed(futures):
            exp_id = futures[fut]
            try:
                res = fut.result()
                results.append(res)
                status = res["status"]
                done = len(results)
                total = len(pending)
                if status == "success":
                    print(f"  [{done}/{total}] ✓ {exp_id}: {res['mean_final_error_deg']:.1f}° "
                          f"(global_imp={res['global_improvement_pct']:.1f}%) "
                          f"[{res['elapsed_s']:.0f}s]")
                elif status == "skipped":
                    print(f"  [{done}/{total}] ⏭ {exp_id}: skipped")
                else:
                    print(f"  [{done}/{total}] ✗ {exp_id}: {res.get('error', 'unknown')[:80]}")
            except Exception as exc:
                results.append({"exp_id": exp_id, "status": "worker_error", "error": str(exc)})
                print(f"  ✗ {exp_id}: WORKER ERROR: {exc}")

    elapsed_total = time.time() - t_start
    successes = [r for r in results if r["status"] == "success"]
    failures = [r for r in results if r["status"] not in ("success", "skipped")]

    print(f"\n=== Summary ===")
    print(f"Succeeded: {len(successes)} | Failed: {len(failures)} | Total: {len(results)}")
    print(f"Wall time: {elapsed_total:.0f}s ({elapsed_total/60:.1f} min)")

    if failures:
        print("\nFailed experiments:")
        for f in failures:
            print(f"  - {f['exp_id']}: {f.get('error', 'unknown')[:100]}")

    # Save summary
    summary_path = output_root / f"summary_{machine}_{datetime.now():%Y%m%d_%H%M%S}.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(results, indent=2, default=str))
    print(f"Summary saved: {summary_path}")


if __name__ == "__main__":
    main()
