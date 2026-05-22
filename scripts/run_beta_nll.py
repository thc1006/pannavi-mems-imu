#!/usr/bin/env python3
"""Beta-NLL Phase 3a experiment runner.

Tests heteroscedastic uncertainty (beta-NLL loss) vs MSE baseline.
Each seed runs both MSE and beta_nll for paired comparison.

Experiment matrix:
    2 loss × 2 models × 2 datasets × N seeds = 8N experiments

Usage:
    python scripts/run_beta_nll.py --machine 4080-0 --seeds "42,256,512" --parallel-jobs 3
    python scripts/run_beta_nll.py --machine 3090 --seeds "1234,777" --parallel-jobs 2
    python scripts/run_beta_nll.py --dry-run --seeds "42,256,512,1234,777"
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
EXPLORE_SEEDS = [42, 256, 512, 777, 1234]

HARDWARE_PROFILES = {
    "3090": {
        "parallel_jobs": 2,
        "batch_size": 3072,
        "min_batch_size": 128,
        "num_workers": 2,
        "prefetch_factor": 2,
    },
    "4080-0": {
        "parallel_jobs": 3,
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
}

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
}

# ── Experiment spec ──────────────────────────────────────────────────

@dataclass
class BetaNLLJobSpec:
    model: str       # "lstm" | "tcn"
    dataset: str     # "euroc" | "tumvi"
    loss: str        # "mse" | "beta_nll"
    beta: float      # beta_nll_beta (only used when loss=="beta_nll")
    seed: int
    exp_id: str = ""

    def __post_init__(self):
        if not self.exp_id:
            loss_tag = f"beta_nll_b{self.beta}" if self.loss == "beta_nll" else "mse"
            self.exp_id = f"{self.model}_{self.dataset}_{loss_tag}_s{self.seed}"


def _build_all_jobs(
    models: list[str] | None = None,
    datasets: list[str] | None = None,
    seeds: list[int] | None = None,
    beta: float = 0.5,
) -> list[BetaNLLJobSpec]:
    _models = models or list(MODEL_CONFIGS.keys())
    _datasets = datasets or ["euroc", "tumvi"]
    _seeds = seeds or EXPLORE_SEEDS

    jobs: list[BetaNLLJobSpec] = []
    for model in _models:
        for dataset in _datasets:
            for seed in _seeds:
                # MSE baseline (paired control)
                jobs.append(BetaNLLJobSpec(
                    model=model, dataset=dataset, loss="mse",
                    beta=0.0, seed=seed,
                ))
                # Beta-NLL
                jobs.append(BetaNLLJobSpec(
                    model=model, dataset=dataset, loss="beta_nll",
                    beta=beta, seed=seed,
                ))
    return jobs


def _build_train_config(
    spec: BetaNLLJobSpec,
    hw: dict[str, Any],
) -> TrainConfig:
    base = MODEL_CONFIGS[spec.model]

    kwargs: dict[str, Any] = {
        "model_type": base["model_type"],
        "window": base["window"],
        "hidden": base["hidden"],
        "dropout": base["dropout"],
        "batch_size": hw["batch_size"],
        "lr": base["lr"],
        "epochs": base["epochs"],
        "val_split": base["val_split"],
        "device": "auto",
        "smooth": 0.0,  # no EMA smoothing (Strategy A consistency)
        "seq_len": base["seq_len"],
        "optimizer_type": base["optimizer_type"],
        "weight_decay": base["weight_decay"],
        "gradient_clip": base["gradient_clip"],
        "use_scheduler": base["use_scheduler"],
        "warmup_epochs": base["warmup_epochs"],
        "scheduler_eta_min": base["scheduler_eta_min"],
        "early_stopping_patience": base["early_stopping_patience"],
        # Loss function
        "loss_fn": spec.loss,
        "beta_nll_beta": spec.beta,
        # Fixed settings (Strategy A consistency)
        "label_denoise": "none",
        "temporal_split": True,
        "physics_loss": "none",
        "physics_loss_weight": 0.0,
        "enable_ood_gate": False,
        "enable_low_drift_fallback": False,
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
) -> dict[str, Any]:
    t0 = time.time()
    spec = BetaNLLJobSpec(**spec_dict)
    run_dir = Path(output_root) / spec.exp_id
    report_path = run_dir / "cv_report.json"

    if report_path.exists():
        try:
            with open(report_path) as f:
                report = json.load(f)
            if not report.get("_placeholder"):
                logger.info("SKIP (exists): %s", spec.exp_id)
                return {
                    "exp_id": spec.exp_id, "status": "skipped",
                    "global_improvement_pct": report.get("global_improvement_pct"),
                    "elapsed_s": 0,
                }
        except Exception:
            pass

    logger.info("START: %s (loss=%s, beta=%.2f)", spec.exp_id, spec.loss, spec.beta)
    try:
        cfg = _build_train_config(spec, hw_profile)
        datasets = _load_datasets(Path(data_dir), spec.dataset)
        run_dir.mkdir(parents=True, exist_ok=True)

        cfg_path = run_dir / "train_config.json"
        cfg_path.write_text(json.dumps(asdict(cfg), indent=2, default=str))

        result = leave_one_room_out(
            room_datasets=datasets,
            cfg=cfg,
            outdir=run_dir,
            seed=spec.seed,
        )

        report_data = result.to_dict()
        report_data["beta_nll_loss"] = spec.loss
        report_data["beta_nll_beta"] = spec.beta
        report_data["beta_nll_model"] = spec.model
        report_data["beta_nll_dataset"] = spec.dataset
        report_data["beta_nll_seed"] = spec.seed
        report_path.write_text(json.dumps(report_data, indent=2, default=str))

        elapsed = time.time() - t0
        logger.info(
            "DONE: %s — %.1f° (global_imp=%.1f%%) in %.0fs",
            spec.exp_id, result.mean_final_error,
            result.global_improvement_pct, elapsed,
        )
        return {
            "exp_id": spec.exp_id, "status": "success",
            "global_improvement_pct": result.global_improvement_pct,
            "mean_final_error_deg": result.mean_final_error,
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
        return {"exp_id": spec.exp_id, "status": "failed", "error": str(exc), "elapsed_s": elapsed}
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
    ap = argparse.ArgumentParser(description="Beta-NLL Phase 3a experiment runner")
    ap.add_argument("--machine", choices=list(HARDWARE_PROFILES.keys()),
                    help="Machine name (hardware params)")
    ap.add_argument("--parallel-jobs", type=int, default=0)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--output-dir", default="runs/beta_nll_phase3a")
    ap.add_argument("--model", action="append", dest="models",
                    choices=["lstm", "tcn"])
    ap.add_argument("--dataset", action="append", dest="datasets",
                    choices=["euroc", "tumvi"])
    ap.add_argument("--seeds", type=str, default="")
    ap.add_argument("--beta", type=float, default=0.5,
                    help="Beta-NLL beta parameter (default: 0.5)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    seed_filter = [int(s) for s in args.seeds.split(",")] if args.seeds else None

    all_jobs = _build_all_jobs(
        models=args.models, datasets=args.datasets,
        seeds=seed_filter, beta=args.beta,
    )

    if args.dry_run:
        print(f"Total experiments: {len(all_jobs)}")
        print(f"{'#':>3}  {'exp_id':<50}  {'model':<6}  {'dataset':<6}  {'loss':<12}  {'seed':<6}")
        print("-" * 95)
        for i, j in enumerate(all_jobs, 1):
            print(f"{i:3d}  {j.exp_id:<50}  {j.model:<6}  {j.dataset:<6}  {j.loss:<12}  {j.seed:<6}")
        print(f"\nMatrix: 2 loss × {len(set(j.model for j in all_jobs))} models × "
              f"{len(set(j.dataset for j in all_jobs))} datasets × "
              f"{len(set(j.seed for j in all_jobs))} seeds = {len(all_jobs)}")
        return

    if not args.machine:
        hostname = socket.gethostname()
        machine = None
        for name in HARDWARE_PROFILES:
            if name in hostname.lower():
                machine = name
                break
        if machine is None:
            print(f"Cannot auto-detect machine. Use --machine {{{','.join(HARDWARE_PROFILES.keys())}}}")
            sys.exit(1)
    else:
        machine = args.machine

    hw = HARDWARE_PROFILES[machine]
    n_parallel = args.parallel_jobs if args.parallel_jobs > 0 else hw["parallel_jobs"]

    # Check data
    data_dir = Path(args.data_dir)
    for ds in sorted(set(j.dataset for j in all_jobs)):
        seqs = EUROC_SEQS if ds == "euroc" else TUMVI_ROOMS
        prefix = "euroc" if ds == "euroc" else "tumvi"
        for seq in seqs:
            p = data_dir / f"{prefix}_{seq}.npz"
            if not p.exists():
                print(f"ERROR: Missing {p}")
                sys.exit(1)

    # Skip completed
    output_root = Path(args.output_dir)
    pending = []
    skipped = 0
    for j in all_jobs:
        rp = output_root / j.exp_id / "cv_report.json"
        if rp.exists():
            try:
                data = json.loads(rp.read_text())
                if not data.get("_placeholder"):
                    skipped += 1
                    continue
            except Exception:
                pass
        pending.append(j)

    print(f"\n=== Beta-NLL Phase 3a on {machine} ===")
    print(f"Total: {len(all_jobs)} | Pending: {len(pending)} | Skipped: {skipped}")
    print(f"Parallel: {n_parallel} | Batch: {hw['batch_size']} | Beta: {args.beta}")
    print(f"Output: {output_root}\n")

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
                _run_single_job, asdict(j),
                data_dir=str(Path(args.data_dir).resolve()),
                output_root=str(output_root.resolve()),
                hw_profile=hw,
            )
            futures[fut] = j.exp_id

        for fut in as_completed(futures):
            exp_id = futures[fut]
            try:
                res = fut.result()
                results.append(res)
                done = len(results)
                total = len(pending)
                if res["status"] == "success":
                    print(f"  [{done}/{total}] ✓ {exp_id}: "
                          f"imp={res['global_improvement_pct']:.1f}% [{res['elapsed_s']:.0f}s]")
                elif res["status"] == "skipped":
                    print(f"  [{done}/{total}] ⏭ {exp_id}")
                else:
                    print(f"  [{done}/{total}] ✗ {exp_id}: {res.get('error', '?')[:80]}")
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
        print("\nFailed:")
        for f in failures:
            print(f"  - {f['exp_id']}: {f.get('error', '?')[:100]}")

    summary_path = output_root / f"summary_{machine}_{datetime.now():%Y%m%d_%H%M%S}.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps({
        "machine": machine, "beta": args.beta,
        "wall_time_s": elapsed_total,
        "succeeded": len(successes), "failed": len(failures),
        "results": results,
    }, indent=2, default=str))
    print(f"Summary saved: {summary_path}")


if __name__ == "__main__":
    main()
