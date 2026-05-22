#!/usr/bin/env python3
"""Unified baseline re-run: single GPU, unified config, all controls.

Resolves 3 data-integrity issues from PINN confirmatory study audit:
  1. Temporal split confound (some Table II used temporal_split=False)
  2. GPU provenance unknown (76% of 1,700 pre-PINN experiments)
  3. Label confound (plain vs GTSAM tumvi labels)

Experiment matrix:
  Phase 1 (main):  4 models × 2 datasets × 2 temporal_split × 5 seeds = 80
  Phase 2 (label): 4 models × 1 dataset(tumvi) × 1 temporal_split(True) × 5 seeds = 20
  Grand total: 100 experiments

Usage:
    python scripts/run_unified_baseline.py --dry-run --phase all
    python scripts/run_unified_baseline.py --machine 5090 --phase main --parallel-jobs 3
    python scripts/run_unified_baseline.py --machine 5090 --phase label --parallel-jobs 3
    python scripts/run_unified_baseline.py --machine 5090 --model mlp --dataset euroc \
        --temporal-split true --seeds 42 --parallel-jobs 1  # smoke test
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

# ── Hardware profiles (from run_pinn_confirmatory.py) ────────────────

HARDWARE_PROFILES = {
    "5090": {
        "parallel_jobs": 3,  # CR-2: reduced from 4 for OOM safety (no retry)
        "batch_size": 4096,
        "min_batch_size": 256,
        "num_workers": 4,
        "prefetch_factor": 4,
    },
    "3090": {
        "parallel_jobs": 2,
        "batch_size": 3072,
        "min_batch_size": 128,
        "num_workers": 2,
        "prefetch_factor": 2,
    },
    "nano5": {
        "parallel_jobs": 10,      # H100 80GB: 10 × ~7GB peak = 70GB + 2GB CUDA ctx < 80GB
        "batch_size": 4096,       # MUST match 5090 to avoid batch_size confound
        "min_batch_size": 256,
        "num_workers": 0,         # 12 CPUs hard limit, in-process loading
        "prefetch_factor": None,
        "persistent_workers": False,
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
    "a6000": {
        "parallel_jobs": 3,
        "batch_size": 4096,
        "min_batch_size": 64,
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
    "3060": {
        "parallel_jobs": 1,
        "batch_size": 768,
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
    "spark": {
        "parallel_jobs": 2,
        "batch_size": 2048,
        "min_batch_size": 256,
        "num_workers": 2,
        "prefetch_factor": 2,
    },
}

# ── Per-model base configs (matching PINN study exactly) ─────────────

MODEL_CONFIGS = {
    "mlp": {
        "model_type": "mlp",
        "hidden": [64, 64],
        "window": 50,
        "seq_len": 200,  # unused for MLP, but kept for consistency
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
        "early_stopping_patience": 10,
    },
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
        "transformer_n_layers": 2,  # matches PINN study, NOT FoundationConfig default 4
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
class UnifiedJobSpec:
    model: str           # "mlp" | "lstm" | "tcn" | "transformer"
    dataset: str         # "euroc" | "tumvi"
    temporal_split: bool  # True | False
    seed: int
    label_type: str = "plain"  # "plain" | "gtsam"
    exclude_rooms: list[str] = field(default_factory=list)
    loss_fn: str = "mse"  # "mse" | "huber" | "l1"
    huber_delta: float = 0.005
    enable_ood_gate: bool = False
    label_denoise: str = "ema"  # "ema" | "savgol" | "none"
    exp_id: str = ""

    def __post_init__(self):
        if not self.exp_id:
            ts_tag = "ts" if self.temporal_split else "nots"
            label_tag = "_gtsam" if self.label_type == "gtsam" else ""
            excl_tag = ""
            if self.exclude_rooms:
                # e.g. ["room1"] -> "_noR1", ["room1","room3"] -> "_noR1R3"
                nums = "".join(r.replace("room", "R") for r in sorted(self.exclude_rooms))
                excl_tag = f"_no{nums}"
            # Include loss_fn in ID when non-default
            loss_tag = f"_{self.loss_fn}" if self.loss_fn != "mse" else ""
            # Include OOD gate in ID when enabled
            ood_tag = "_ood" if self.enable_ood_gate else ""
            # Include label_denoise when non-default
            denoise_tag = f"_ld{self.label_denoise}" if self.label_denoise != "ema" else ""
            self.exp_id = f"{self.model}_{self.dataset}{label_tag}_{ts_tag}{excl_tag}{loss_tag}{ood_tag}{denoise_tag}_s{self.seed}"


def _build_all_jobs(
    phase: str = "all",
    models: list[str] | None = None,
    datasets: list[str] | None = None,
    temporal_split: str = "both",  # "true" | "false" | "both"
    seeds: list[int] | None = None,
    exclude_rooms: list[str] | None = None,
    loss_fn: str = "mse",
    huber_delta: float = 0.005,
    enable_ood_gate: bool = False,
    label_denoise: str = "ema",
) -> list[UnifiedJobSpec]:
    """Build experiment matrix based on phase."""
    _models = models or list(MODEL_CONFIGS.keys())
    _seeds = seeds or SEEDS
    _exclude = exclude_rooms or []

    jobs: list[UnifiedJobSpec] = []

    # Phase 1: Main factorial
    if phase in ("all", "main"):
        _datasets = datasets or ["euroc", "tumvi"]
        ts_values: list[bool] = []
        if temporal_split in ("true", "both"):
            ts_values.append(True)
        if temporal_split in ("false", "both"):
            ts_values.append(False)

        for model in _models:
            for dataset in _datasets:
                for ts in ts_values:
                    for seed in _seeds:
                        jobs.append(UnifiedJobSpec(
                            model=model,
                            dataset=dataset,
                            temporal_split=ts,
                            seed=seed,
                            label_type="plain",
                            exclude_rooms=_exclude,
                            loss_fn=loss_fn,
                            huber_delta=huber_delta,
                            enable_ood_gate=enable_ood_gate,
                            label_denoise=label_denoise,
                        ))

    # Phase 2: Label ablation (TUM-VI GTSAM, temporal_split=True only)
    if phase in ("all", "label"):
        for model in _models:
            for seed in _seeds:
                jobs.append(UnifiedJobSpec(
                    model=model,
                    dataset="tumvi",
                    temporal_split=True,
                    seed=seed,
                    label_type="gtsam",
                    exclude_rooms=_exclude,
                    loss_fn=loss_fn,
                    huber_delta=huber_delta,
                    enable_ood_gate=enable_ood_gate,
                    label_denoise=label_denoise,
                ))

    return jobs


def _build_train_config(
    spec: UnifiedJobSpec,
    hw: dict[str, Any],
) -> TrainConfig:
    """Build a TrainConfig for a unified baseline experiment."""
    base = MODEL_CONFIGS[spec.model]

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
        # Loss function and OOD gating (configurable via CLI args)
        "loss_fn": spec.loss_fn,
        "huber_delta": spec.huber_delta if spec.loss_fn == "huber" else 1.0,
        "enable_ood_gate": spec.enable_ood_gate,
        "enable_low_drift_fallback": False,
        "physics_loss": "none",
        "physics_loss_weight": 0.0,
        # Temporal split and label denoising from spec
        "temporal_split": spec.temporal_split,
        "label_denoise": spec.label_denoise,
        # CR-3: explicit shuffle=True, not relying on C3 auto-logic
        "shuffle_train": True,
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

def _load_datasets(
    data_dir: Path,
    dataset: str,
    label_type: str = "plain",
    exclude_rooms: list[str] | None = None,
) -> dict[str, NpzDataset]:
    """Load dataset files. label_type controls tumvi variant."""
    _exclude = set(exclude_rooms or [])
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
            if room in _exclude:
                continue
            if label_type == "gtsam":
                npz = data_dir / f"tumvi_{room}_gtsam.npz"
            else:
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
    machine: str,
) -> dict[str, Any]:
    """Run a single unified baseline experiment. Called in a subprocess."""
    t0 = time.time()
    spec = UnifiedJobSpec(**spec_dict)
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

    logger.info("START: %s", spec.exp_id)
    try:
        cfg = _build_train_config(spec, hw_profile)
        datasets = _load_datasets(
            Path(data_dir), spec.dataset, spec.label_type,
            exclude_rooms=spec.exclude_rooms,
        )
        run_dir.mkdir(parents=True, exist_ok=True)

        # Save config for reproducibility
        cfg_dict = asdict(cfg)
        cfg_path = run_dir / "train_config.json"
        cfg_path.write_text(json.dumps(cfg_dict, indent=2, default=str))

        result = leave_one_room_out(
            room_datasets=datasets,
            cfg=cfg,
            outdir=run_dir,
            seed=spec.seed,
        )

        report_data = result.to_dict()
        # Add unified baseline metadata
        report_data["unified_model"] = spec.model
        report_data["unified_dataset"] = spec.dataset
        report_data["unified_temporal_split"] = spec.temporal_split
        report_data["unified_label_type"] = spec.label_type
        report_data["unified_seed"] = spec.seed
        report_data["unified_gpu"] = machine
        report_data["unified_batch_size"] = hw_profile["batch_size"]
        report_data["unified_shuffle_train"] = True
        report_data["unified_exclude_rooms"] = spec.exclude_rooms
        report_data["unified_loss_fn"] = spec.loss_fn
        report_data["unified_huber_delta"] = spec.huber_delta
        report_data["unified_enable_ood_gate"] = spec.enable_ood_gate
        report_data["unified_label_denoise"] = spec.label_denoise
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


# ── Verification ─────────────────────────────────────────────────────

def _verify_data_files(
    data_dir: Path, jobs: list[UnifiedJobSpec],
) -> bool:
    """Check all required data files exist. Returns True if all present."""
    ok = True
    seen: set[str] = set()
    for j in jobs:
        if j.dataset == "euroc":
            for seq in EUROC_SEQS:
                p = data_dir / f"euroc_{seq}.npz"
                key = str(p)
                if key not in seen:
                    seen.add(key)
                    if not p.exists():
                        print(f"ERROR: Missing data file: {p}")
                        ok = False
        elif j.dataset == "tumvi":
            _exclude = set(j.exclude_rooms) if j.exclude_rooms else set()
            for room in TUMVI_ROOMS:
                if room in _exclude:
                    continue
                if j.label_type == "gtsam":
                    p = data_dir / f"tumvi_{room}_gtsam.npz"
                else:
                    p = data_dir / f"tumvi_{room}.npz"
                key = str(p)
                if key not in seen:
                    seen.add(key)
                    if not p.exists():
                        print(f"ERROR: Missing data file: {p}")
                        ok = False
    return ok


# ── Main ─────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Unified baseline re-run: single GPU, unified config",
    )
    ap.add_argument(
        "--machine", choices=list(HARDWARE_PROFILES.keys()),
        help="Machine name (hardware params)",
    )
    ap.add_argument("--parallel-jobs", type=int, default=0,
                    help="Override parallel jobs (0 = use profile default)")
    ap.add_argument("--data-dir", default="data",
                    help="Directory containing euroc_*.npz and tumvi_*.npz")
    ap.add_argument("--output-dir", default="runs/unified_baseline",
                    help="Output directory for experiment results")
    ap.add_argument("--phase", default="all", choices=["all", "main", "label"],
                    help="Which phase to run (all=80+20, main=80, label=20)")
    ap.add_argument("--model", action="append", dest="models",
                    choices=["mlp", "lstm", "tcn", "transformer"],
                    help="Filter to specific model(s); repeatable")
    ap.add_argument("--dataset", action="append", dest="datasets",
                    choices=["euroc", "tumvi"],
                    help="Filter to specific dataset(s); repeatable")
    ap.add_argument("--temporal-split", default="both",
                    choices=["true", "false", "both"],
                    help="Filter temporal_split (both=full factorial)")
    ap.add_argument("--seeds", type=str, default="",
                    help="Comma-separated seed filter (e.g. '42,123')")
    ap.add_argument("--batch-size", type=int, default=0,
                    help="Override batch_size (0 = use profile default)")
    ap.add_argument("--exclude-rooms", type=str, default="",
                    help="Comma-separated rooms to exclude from TUM-VI LOSO (e.g. 'room1')")
    ap.add_argument("--loss-fn", choices=["mse", "huber", "l1"], default="mse",
                    help="Loss function (default: mse)")
    ap.add_argument("--huber-delta", type=float, default=0.005,
                    help="Huber delta threshold (default: 0.005, only used with --loss-fn huber)")
    ap.add_argument("--enable-ood-gate", action="store_true", default=False,
                    help="Enable OOD gating during evaluation")
    ap.add_argument("--label-denoise", choices=["ema", "savgol", "none"],
                    default="ema",
                    help="Label denoising method (default: ema)")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print experiment list without running")
    args = ap.parse_args()

    # Parse seed filter
    seed_filter = None
    if args.seeds:
        seed_filter = [int(s) for s in args.seeds.split(",")]

    # Parse exclude-rooms
    exclude_rooms = [r.strip() for r in args.exclude_rooms.split(",") if r.strip()] if args.exclude_rooms else []

    all_jobs = _build_all_jobs(
        phase=args.phase,
        models=args.models,
        datasets=args.datasets,
        temporal_split=args.temporal_split,
        seeds=seed_filter,
        exclude_rooms=exclude_rooms,
        loss_fn=args.loss_fn,
        huber_delta=args.huber_delta,
        enable_ood_gate=args.enable_ood_gate,
        label_denoise=args.label_denoise,
    )

    if args.dry_run:
        print(f"Total experiments: {len(all_jobs)}")
        header = (f"{'#':>3}  {'exp_id':<48}  {'model':<12}  {'dataset':<6}  "
                  f"{'ts':>3}  {'label':<6}  {'seed':<6}")
        print(header)
        print("-" * len(header))
        for i, j in enumerate(all_jobs, 1):
            ts_str = "T" if j.temporal_split else "F"
            print(f"{i:3d}  {j.exp_id:<48}  {j.model:<12}  {j.dataset:<6}  "
                  f"{ts_str:>3}  {j.label_type:<6}  {j.seed:<6}")

        # Summary by factor
        models_set = sorted(set(j.model for j in all_jobs))
        datasets_set = sorted(set(j.dataset for j in all_jobs))
        ts_set = sorted(set(j.temporal_split for j in all_jobs))
        seeds_set = sorted(set(j.seed for j in all_jobs))
        labels_set = sorted(set(j.label_type for j in all_jobs))
        print(f"\nModels:         {models_set}")
        print(f"Datasets:       {datasets_set}")
        print(f"temporal_split: {ts_set}")
        print(f"Labels:         {labels_set}")
        print(f"Seeds:          {seeds_set}")
        if exclude_rooms:
            print(f"Exclude rooms:  {exclude_rooms}")

        # Count by phase
        main_count = sum(1 for j in all_jobs if j.label_type == "plain")
        label_count = sum(1 for j in all_jobs if j.label_type == "gtsam")
        print(f"\nPhase 1 (main): {main_count}")
        print(f"Phase 2 (label): {label_count}")
        print(f"Total: {len(all_jobs)}")
        return

    # Resolve machine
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

    hw = dict(HARDWARE_PROFILES[machine])  # copy to allow override
    if args.batch_size > 0:
        hw["batch_size"] = args.batch_size
    n_parallel = args.parallel_jobs if args.parallel_jobs > 0 else hw["parallel_jobs"]

    # Check data availability
    data_dir = Path(args.data_dir)
    if not _verify_data_files(data_dir, all_jobs):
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

    print(f"\n=== Unified Baseline Re-run on {machine} ===")
    print(f"Phase: {args.phase} | Total: {len(all_jobs)} | "
          f"Pending: {len(pending)} | Skipped: {skipped}")
    print(f"Parallel jobs: {n_parallel} | Batch size: {hw['batch_size']}")
    loss_desc = args.loss_fn.upper()
    if args.loss_fn == "huber":
        loss_desc += f"(delta={args.huber_delta})"
    ood_desc = "ON" if args.enable_ood_gate else "OFF"
    print(f"Controls: {loss_desc} loss, physics=none, shuffle=True, OOD={ood_desc}")
    if exclude_rooms:
        print(f"Exclude rooms: {exclude_rooms}")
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
                machine=machine,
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
                    print(f"  [{done}/{total}] OK {exp_id}: "
                          f"{res['mean_final_error_deg']:.1f}deg "
                          f"(global_imp={res['global_improvement_pct']:.1f}%) "
                          f"[{res['elapsed_s']:.0f}s]")
                elif status == "skipped":
                    print(f"  [{done}/{total}] SKIP {exp_id}")
                else:
                    print(f"  [{done}/{total}] FAIL {exp_id}: "
                          f"{res.get('error', 'unknown')[:80]}")
            except Exception as exc:
                results.append({
                    "exp_id": exp_id, "status": "worker_error", "error": str(exc),
                })
                print(f"  WORKER_ERROR {exp_id}: {exc}")

    elapsed_total = time.time() - t_start
    successes = [r for r in results if r["status"] == "success"]
    failures = [r for r in results if r["status"] not in ("success", "skipped")]

    print(f"\n=== Summary ===")
    print(f"Succeeded: {len(successes)} | Failed: {len(failures)} | Total: {len(results)}")
    print(f"Wall time: {elapsed_total:.0f}s ({elapsed_total/3600:.1f} hrs)")

    if failures:
        print("\nFailed experiments:")
        for f in failures:
            print(f"  - {f['exp_id']}: {f.get('error', 'unknown')[:100]}")

    # Save summary
    summary_path = output_root / f"summary_{machine}_{datetime.now():%Y%m%d_%H%M%S}.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "machine": machine,
        "phase": args.phase,
        "n_total": len(all_jobs),
        "n_pending": len(pending),
        "n_succeeded": len(successes),
        "n_failed": len(failures),
        "wall_time_s": elapsed_total,
        "batch_size": hw["batch_size"],
        "parallel_jobs": n_parallel,
        "timestamp": datetime.now().isoformat(),
        "results": results,
    }
    summary_path.write_text(json.dumps(summary, indent=2, default=str))
    print(f"Summary saved: {summary_path}")


if __name__ == "__main__":
    main()
