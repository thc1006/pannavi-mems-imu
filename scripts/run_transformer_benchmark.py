#!/usr/bin/env python3
"""Transformer benchmark runner for RA-L paper.

Runs IMUTransformerEncoder LOSO CV experiments matching existing
MLP/LSTM/TCN protocol for a fair 4-architecture comparison.

Experiment matrix:
    2 datasets (EuRoC, TUM-VI) × 2 OOD configs × 5 seeds = 20 experiments
    Plus: Huber loss × 5 seeds × 2 datasets = 20 more (optional)

Usage:
    python scripts/run_transformer_benchmark.py --machine 5090 --parallel-jobs 3
    python scripts/run_transformer_benchmark.py --machine pro6000 --parallel-jobs 6
    python scripts/run_transformer_benchmark.py --dry-run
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
from dataclasses import asdict, dataclass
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

# ── Hardware profiles ────────────────────────────────────────────────
# Transformer is memory-hungry (self-attention O(n²)); batch sizes lower than LSTM

HARDWARE_PROFILES = {
    "5090": {
        "parallel_jobs": 3,
        "batch_size": 1024,
        "min_batch_size": 128,
        "num_workers": 6,
        "prefetch_factor": 4,
    },
    "nano5": {
        "parallel_jobs": 10,
        "batch_size": 4096,
        "min_batch_size": 256,
        "num_workers": 0,
        "prefetch_factor": None,
        "persistent_workers": False,
    },
    "pro6000": {
        "parallel_jobs": 6,
        "batch_size": 2048,
        "min_batch_size": 256,
        "num_workers": 6,
        "prefetch_factor": 4,
    },
    "3090": {
        "parallel_jobs": 2,
        "batch_size": 1024,
        "min_batch_size": 128,
        "num_workers": 24,
        "prefetch_factor": 12,
    },
    "4080-0": {
        "parallel_jobs": 2,
        "batch_size": 512,
        "min_batch_size": 64,
        "num_workers": 24,
        "prefetch_factor": 12,
    },
    "4080-1": {
        "parallel_jobs": 2,
        "batch_size": 512,
        "min_batch_size": 64,
        "num_workers": 15,
        "prefetch_factor": 8,
    },
    "spark": {
        "parallel_jobs": 2,
        "batch_size": 2048,
        "min_batch_size": 256,
        "num_workers": 6,
        "prefetch_factor": 4,
    },
    "s8": {
        "parallel_jobs": 1,
        "batch_size": 1024,
        "min_batch_size": 128,
        "num_workers": 8,
        "prefetch_factor": 4,
    },
    "s9": {
        "parallel_jobs": 1,
        "batch_size": 1024,
        "min_batch_size": 128,
        "num_workers": 8,
        "prefetch_factor": 4,
    },
    "s11": {
        "parallel_jobs": 1,
        "batch_size": 1024,
        "min_batch_size": 128,
        "num_workers": 8,
        "prefetch_factor": 4,
    },
    "s21": {
        "parallel_jobs": 1,
        "batch_size": 1024,
        "min_batch_size": 128,
        "num_workers": 10,
        "prefetch_factor": 4,
    },
    "s22": {
        "parallel_jobs": 1,
        "batch_size": 1024,
        "min_batch_size": 128,
        "num_workers": 6,
        "prefetch_factor": 4,
    },
    "s20": {
        "parallel_jobs": 1,
        "batch_size": 1024,
        "min_batch_size": 128,
        "num_workers": 10,
        "prefetch_factor": 4,
    },
}

# ── Experiment spec ──────────────────────────────────────────────────

@dataclass
class TransformerJobSpec:
    dataset: str       # "euroc" | "tumvi"
    loss_fn: str       # "mse" | "huber"
    ood: bool          # True = enable OOD gating
    seed: int
    variant: str = ""  # "" = default, "seq50", "small"
    exp_id: str = ""

    def __post_init__(self):
        if not self.exp_id:
            ood_tag = "ood" if self.ood else "noood"
            vtag = f"_{self.variant}" if self.variant else ""
            self.exp_id = f"transformer{vtag}_{self.dataset}_{self.loss_fn}_{ood_tag}_s{self.seed}"


def _build_all_jobs(include_huber: bool = False, variant: str = "") -> list[TransformerJobSpec]:
    """Build the full experiment matrix."""
    jobs: list[TransformerJobSpec] = []
    losses = ["mse"]
    if include_huber:
        losses.append("huber")

    for dataset in ["euroc", "tumvi"]:
        for loss in losses:
            for ood in [False, True]:
                for seed in SEEDS:
                    jobs.append(TransformerJobSpec(
                        dataset=dataset, loss_fn=loss, ood=ood, seed=seed,
                        variant=variant,
                    ))
    return jobs


# ── Variant configs ─────────────────────────────────────────────────

VARIANT_OVERRIDES: dict[str, dict] = {
    "seq50": {
        # Fair comparison: same seq_len as LSTM/TCN
        "seq_len": 50,
    },
    "small": {
        # Parameter-matched to LSTM (~60K params)
        "seq_len": 50,
        "transformer_d_model": 64,
        "transformer_n_heads": 4,
        "transformer_n_layers": 1,
        "transformer_d_ff": 0,  # 4*64=256
        "lr": 1e-3,  # can use higher LR for smaller model
    },
}


# ── Transformer config ───────────────────────────────────────────────
# Architecture: d_model=128, n_heads=4, n_layers=4, [CLS] token pooling
# Same window/seq_len as LSTM/TCN for fair comparison

TRANSFORMER_BASE = {
    "model_type": "transformer",
    "window": 50,
    "seq_len": 200,
    "hidden": [64, 64],     # unused for transformer but required by TrainConfig
    "dropout": 0.2,         # higher than LSTM/TCN (0.1); Transformer overfits more on small data
    "smooth": 0.1,
    "lr": 5e-4,             # lower LR typical for Transformers (Buchanan: 1e-5, iMoT: 1e-4)
    "epochs": 200,
    "val_split": 0.2,
    "optimizer_type": "adamw",
    "weight_decay": 1e-4,
    "gradient_clip": 1.0,
    "use_scheduler": True,
    "warmup_epochs": 20,
    "scheduler_eta_min": 1e-6,
    "early_stopping_patience": 15,
    # Transformer architecture — based on literature survey:
    # Buchanan(2023): d=512, L=2+2, H=8 (large)
    # iMoT(AAAI2025): L=2+2, H=4 (14.49M params)
    # TE-PINN(2024): d=?, L=? (unspecified)
    # TIC(SIGGRAPH2025): L=3 encoder
    # Our choice: d=128, L=2, H=4 (~200K params; conservative for small data)
    "transformer_d_model": 128,
    "transformer_n_heads": 4,
    "transformer_n_layers": 2,   # 2 layers (Buchanan & iMoT consensus; 4 risks overfitting)
    "transformer_d_ff": 0,       # 0 = 4 * d_model = 512
    "transformer_max_seq_len": 1024,
    "transformer_use_cls_token": True,
}


def _build_train_config(
    spec: TransformerJobSpec,
    hw: dict[str, Any],
) -> TrainConfig:
    """Build a TrainConfig for Transformer experiments."""
    # Merge base config with variant overrides
    cfg = {**TRANSFORMER_BASE}
    if spec.variant and spec.variant in VARIANT_OVERRIDES:
        cfg.update(VARIANT_OVERRIDES[spec.variant])

    # Dataset-dependent smooth: 0.1 for EuRoC (clean labels), 0.01 for TUM-VI (noisy)
    smooth = 0.1 if spec.dataset == "euroc" else 0.01

    return TrainConfig(
        model_type="transformer",
        window=cfg["window"],
        hidden=cfg["hidden"],
        dropout=cfg["dropout"],
        batch_size=hw["batch_size"],
        lr=cfg["lr"],
        epochs=cfg["epochs"],
        val_split=cfg["val_split"],
        device="auto",
        smooth=smooth,
        seq_len=cfg["seq_len"],
        optimizer_type=cfg["optimizer_type"],
        weight_decay=cfg["weight_decay"],
        gradient_clip=cfg["gradient_clip"],
        use_scheduler=cfg["use_scheduler"],
        warmup_epochs=cfg["warmup_epochs"],
        scheduler_eta_min=cfg["scheduler_eta_min"],
        early_stopping_patience=cfg["early_stopping_patience"],
        loss_fn=spec.loss_fn,
        huber_delta=0.005 if spec.loss_fn == "huber" else 1.0,
        # Transformer architecture
        transformer_d_model=int(cfg["transformer_d_model"]),
        transformer_n_heads=int(cfg["transformer_n_heads"]),
        transformer_n_layers=int(cfg["transformer_n_layers"]),
        transformer_d_ff=int(cfg["transformer_d_ff"]),
        transformer_max_seq_len=int(cfg["transformer_max_seq_len"]),
        transformer_use_cls_token=bool(cfg["transformer_use_cls_token"]),
        # Temporal split (match unified baseline protocol)
        temporal_split=True,
        shuffle_train=True,
        # OOD gating
        enable_ood_gate=spec.ood,
        enable_low_drift_fallback=False,
        ood_mc_samples=20,
        ood_percentile=95.0,
        ood_grace_period_s=1.0,
        ood_calibration_max_samples=20000,
        ood_low_drift_baseline_deg=10.0,
        # Hardware
        num_workers=hw["num_workers"],
        pin_memory=True,
        prefetch_factor=hw["prefetch_factor"],
        persistent_workers=hw.get("persistent_workers", True),
        use_tf32=True,
        matmul_precision="high",
        cudnn_benchmark=True,
        use_amp=True,
        oom_retry=True,
        min_batch_size=hw["min_batch_size"],
    )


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
    """Run a single Transformer experiment. Called in a subprocess."""
    t0 = time.time()
    spec = TransformerJobSpec(**spec_dict)
    run_dir = Path(output_root) / spec.exp_id
    report_path = run_dir / "cv_report.json"

    # Resume support: skip if already done
    if report_path.exists():
        try:
            with open(report_path) as f:
                report = json.load(f)
            if report.get("_placeholder"):
                pass  # placeholder → re-run
            else:
                logger.info("SKIP (exists): %s", spec.exp_id)
                return {
                    "exp_id": spec.exp_id, "status": "skipped",
                    "mean_final_error_deg": report.get("mean_final_error_deg"),
                    "mean_improvement_pct": report.get("mean_improvement_pct"),
                    "elapsed_s": 0,
                }
        except Exception:
            pass

    logger.info("START: %s", spec.exp_id)
    try:
        cfg = _build_train_config(spec, hw_profile)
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
        report_path.write_text(json.dumps(report_data, indent=2, default=str))

        elapsed = time.time() - t0
        logger.info(
            "DONE: %s — %.1f° (%.1f%%) in %.0fs",
            spec.exp_id,
            result.mean_final_error,
            result.mean_improvement,
            elapsed,
        )
        return {
            "exp_id": spec.exp_id, "status": "success",
            "mean_final_error_deg": result.mean_final_error,
            "mean_improvement_pct": result.mean_improvement,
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
    ap = argparse.ArgumentParser(description="Transformer benchmark runner")
    ap.add_argument(
        "--machine", choices=list(HARDWARE_PROFILES.keys()),
        help="Machine name (hardware params)",
    )
    ap.add_argument("--parallel-jobs", type=int, default=0,
                    help="Override parallel jobs (0 = use profile default)")
    ap.add_argument("--data-dir", default="data",
                    help="Directory containing euroc_*.npz and tumvi_*.npz")
    ap.add_argument("--output-dir", default="runs/transformer_benchmark",
                    help="Output directory for experiment results")
    ap.add_argument("--include-huber", action="store_true",
                    help="Also run Huber loss experiments (doubles the matrix)")
    ap.add_argument("--dataset", choices=["euroc", "tumvi"],
                    help="Filter to a single dataset (default: both)")
    ap.add_argument("--loss", choices=["mse", "huber"],
                    help="Filter to a single loss function (default: per --include-huber)")
    ap.add_argument("--ood", choices=["yes", "no"],
                    help="Filter by OOD gating (yes=OOD only, no=noOOD only)")
    ap.add_argument("--seeds", type=str, default="",
                    help="Comma-separated seed filter (e.g. '42,123')")
    ap.add_argument("--variant", choices=["seq50", "small"], default="",
                    help="Transformer variant: seq50 (L=50), small (d=64,L=1,~60K)")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print experiment list without running")
    args = ap.parse_args()

    all_jobs = _build_all_jobs(include_huber=args.include_huber, variant=args.variant)
    if args.dataset:
        all_jobs = [j for j in all_jobs if j.dataset == args.dataset]
    if args.loss:
        all_jobs = [j for j in all_jobs if j.loss_fn == args.loss]
    if args.ood:
        want_ood = args.ood == "yes"
        all_jobs = [j for j in all_jobs if j.ood == want_ood]
    if args.seeds:
        seed_set = {int(s) for s in args.seeds.split(",")}
        all_jobs = [j for j in all_jobs if j.seed in seed_set]

    if args.dry_run:
        print(f"Total experiments: {len(all_jobs)}")
        print(f"{'#':>3}  {'exp_id':<55}  {'dataset':<6}  {'loss':<5}  {'ood':<4}")
        print("-" * 80)
        for i, j in enumerate(all_jobs, 1):
            print(f"{i:3d}  {j.exp_id:<55}  {j.dataset:<6}  {j.loss_fn:<5}  {str(j.ood):<4}")
        return

    if not args.machine:
        # Auto-detect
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

    print(f"=== Transformer Benchmark on {machine} ===")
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
                output_root=str(output_root),
                hw_profile=hw,
            )
            futures[fut] = j.exp_id

        for fut in as_completed(futures):
            exp_id = futures[fut]
            try:
                res = fut.result()
                results.append(res)
                status = res["status"]
                if status == "success":
                    print(f"  ✓ {exp_id}: {res['mean_final_error_deg']:.1f}° "
                          f"({res['mean_improvement_pct']:.1f}%) "
                          f"[{res['elapsed_s']:.0f}s]")
                elif status == "skipped":
                    print(f"  ⏭ {exp_id}: skipped")
                else:
                    print(f"  ✗ {exp_id}: {res.get('error', 'unknown error')}")
            except Exception as exc:
                print(f"  ✗ {exp_id}: WORKER ERROR: {exc}")
                results.append({"exp_id": exp_id, "status": "worker_error", "error": str(exc)})

    elapsed_total = time.time() - t_start
    successes = [r for r in results if r["status"] == "success"]
    failures = [r for r in results if r["status"] not in ("success", "skipped")]

    print(f"\n=== Summary ===")
    print(f"Succeeded: {len(successes)} | Failed: {len(failures)} | Total: {len(results)}")
    print(f"Wall time: {elapsed_total:.0f}s ({elapsed_total/60:.1f} min)")

    # Save summary
    summary_path = output_root / f"summary_{machine}_{datetime.now():%Y%m%d_%H%M%S}.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(results, indent=2, default=str))
    print(f"Summary saved: {summary_path}")


if __name__ == "__main__":
    main()
