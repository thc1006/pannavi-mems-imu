#!/usr/bin/env python3
"""ACE distributed experiment matrix runner.

Runs Phase 1 (ablation) + Phase 2 (sensitivity) ACE experiments across
multiple GPU workstations. Each machine runs its assigned slice.

Usage:
    python scripts/run_ace_matrix.py --machine 3090 --parallel-jobs 4
    python scripts/run_ace_matrix.py --machine 5090 --parallel-jobs 6
    python scripts/run_ace_matrix.py --dry-run  # show all 195 experiments
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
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
import yaml

# ── Fix EMFILE: raise fd limit before anything else ──────────────
def _raise_fd_limit(target: int = 65536) -> None:
    """Raise open file descriptor limit to prevent EMFILE errors.

    Root cause: each LOSO CV fold opens data files + DataLoader workers
    + model checkpoints + logs.  With 3-6 parallel jobs × 5-6 folds ×
    num_workers each holding fds, the default 1024 is quickly exhausted.
    Leaked fds from completed folds accumulate across sequential runs
    within the same ProcessPoolExecutor worker process.
    """
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    new_soft = min(target, hard) if hard > 0 else target
    if soft < new_soft:
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (new_soft, hard))
            logging.getLogger(__name__).info(
                "Raised fd limit: %d -> %d (hard=%d)", soft, new_soft, hard
            )
        except (ValueError, OSError) as e:
            logging.getLogger(__name__).warning(
                "Cannot raise fd limit from %d to %d: %s", soft, new_soft, e
            )

_raise_fd_limit()

# Must be set before importing torch in workers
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

EUROC_SEQS = ["V1_02", "V1_03", "V2_01", "V2_02", "V2_03"]
TUMVI_ROOMS = ["room1", "room2", "room3", "room4", "room5", "room6"]

# ── Experiment matrix ────────────────────────────────────────────────

ACE_VARIANTS = ["full", "no_lqe", "no_aps", "no_aals", "no_daa"]
MODELS = ["mlp", "lstm", "tcn"]
DATASETS = ["euroc", "tumvi"]
SEEDS = [42, 123, 314, 2024, 31415]
PHASE2_SEEDS = [42, 123, 314]

# ACE variant overrides (on top of base ACE-enabled config)
VARIANT_OVERRIDES: dict[str, dict[str, Any]] = {
    "full": {},
    "no_lqe": {"ace_lqe_cap": 50.0},  # Forces quality≈0.5 always
    "no_aps": {"physics_loss": "none", "physics_loss_weight": 0.0},
    "no_aals": {"ace_auto_loss": False},  # Use base loss_fn
    "no_daa": {"ace_daa_threshold": 0.0},  # Never abstain
}

SENSITIVITY_SWEEPS = {
    "lqe_cap": [20.0, 50.0, 100.0, 150.0, 200.0],
    "aps_quality_high": [0.5, 0.6, 0.7, 0.8, 0.9],
    "daa_threshold": [0.1, 0.2, 0.3, 0.4, 0.5],
}

# ── Hardware profiles ────────────────────────────────────────────────

HARDWARE_PROFILES = {
    "3090": {
        "parallel_jobs": 4,
        "per_model": {
            "mlp": {"batch_size": 16384, "min_batch_size": 1024},
            "lstm": {"batch_size": 3072, "min_batch_size": 256},
            "tcn": {"batch_size": 2048, "min_batch_size": 128},
        },
        "num_workers": 24,
        "prefetch_factor": 12,
    },
    "4080-0": {
        "parallel_jobs": 3,
        "per_model": {
            "mlp": {"batch_size": 8192, "min_batch_size": 512},
            "lstm": {"batch_size": 2048, "min_batch_size": 192},
            "tcn": {"batch_size": 1024, "min_batch_size": 96},
        },
        "num_workers": 24,
        "prefetch_factor": 12,
    },
    "4080-1": {
        "parallel_jobs": 3,
        "per_model": {
            "mlp": {"batch_size": 8192, "min_batch_size": 512},
            "lstm": {"batch_size": 2048, "min_batch_size": 192},
            "tcn": {"batch_size": 1024, "min_batch_size": 96},
        },
        "num_workers": 15,
        "prefetch_factor": 8,
    },
    "5090": {
        "parallel_jobs": 6,
        "per_model": {
            "mlp": {"batch_size": 32768, "min_batch_size": 2048},
            "lstm": {"batch_size": 2048, "min_batch_size": 256},
            "tcn": {"batch_size": 2048, "min_batch_size": 192},
        },
        "num_workers": 6,
        "prefetch_factor": 4,
    },
    "3090_extra": {
        "parallel_jobs": 2,
        "per_model": {
            "mlp": {"batch_size": 16384, "min_batch_size": 1024},
            "lstm": {"batch_size": 2048, "min_batch_size": 256},
            "tcn": {"batch_size": 2048, "min_batch_size": 128},
        },
        "num_workers": 2,
        "prefetch_factor": 2,
    },
    "spark": {
        "parallel_jobs": 3,
        "per_model": {
            "mlp": {"batch_size": 4096, "min_batch_size": 256},
            "lstm": {"batch_size": 1024, "min_batch_size": 128},
            "tcn": {"batch_size": 512, "min_batch_size": 64},
        },
        "num_workers": 12,
        "prefetch_factor": 4,
    },
    # Relief profiles — same hardware, different task assignments
    "5090_relief": {
        "parallel_jobs": 6,
        "per_model": {
            "mlp": {"batch_size": 32768, "min_batch_size": 2048},
            "lstm": {"batch_size": 2048, "min_batch_size": 256},
            "tcn": {"batch_size": 2048, "min_batch_size": 192},
        },
        "num_workers": 6,
        "prefetch_factor": 4,
    },
    "spark_relief": {
        "parallel_jobs": 3,
        "per_model": {
            "mlp": {"batch_size": 4096, "min_batch_size": 256},
            "lstm": {"batch_size": 1024, "min_batch_size": 128},
            "tcn": {"batch_size": 512, "min_batch_size": 64},
        },
        "num_workers": 12,
        "prefetch_factor": 4,
    },
}

# ── Machine assignment (load-balanced by estimated compute weight) ───

# Weight: MLP=1, TCN=4, LSTM=5; EuRoC=1, TUM-VI=1.2
# Phase 2 sweeps = all LSTM EuRoC
# 5090 (fastest) → heavy LSTM; Spark (slowest) → light MLP

MACHINE_ASSIGNMENTS: dict[str, list[dict[str, Any]]] = {
    "5090": [
        # Phase 2 sweeps (45 runs, all LSTM EuRoC)
        *[{"phase": 2, "sweep": s, "value": v, "model": "lstm", "dataset": "euroc", "seed": sd}
          for s, vals in SENSITIVITY_SWEEPS.items() for v in vals for sd in PHASE2_SEEDS],
        # LSTM TUM-VI (25 runs) → moved to 3090_extra
    ],
    "4080-0": [
        # Phase 1: LSTM EuRoC (25 runs)
        *[{"phase": 1, "variant": var, "model": "lstm", "dataset": "euroc", "seed": sd}
          for var in ACE_VARIANTS for sd in SEEDS],
        # Phase 1: TCN EuRoC partial (12 runs — first 12)
        *[{"phase": 1, "variant": var, "model": "tcn", "dataset": "euroc", "seed": sd}
          for var in ACE_VARIANTS[:3] for sd in SEEDS][:12],
    ],
    "4080-1": [
        # Phase 1: TCN EuRoC remaining (13 runs)
        *[{"phase": 1, "variant": var, "model": "tcn", "dataset": "euroc", "seed": sd}
          for var in ACE_VARIANTS for sd in SEEDS][12:],
        # Phase 1: TCN TUM-VI (25 runs)
        *[{"phase": 1, "variant": var, "model": "tcn", "dataset": "tumvi", "seed": sd}
          for var in ACE_VARIANTS for sd in SEEDS],
    ],
    "3090": [
        # Phase 1: MLP EuRoC (25 runs)
        *[{"phase": 1, "variant": var, "model": "mlp", "dataset": "euroc", "seed": sd}
          for var in ACE_VARIANTS for sd in SEEDS],
        # Phase 1: MLP TUM-VI partial (7 runs)
        *[{"phase": 1, "variant": var, "model": "mlp", "dataset": "tumvi", "seed": sd}
          for var in ACE_VARIANTS for sd in SEEDS][:7],
    ],
    "3090_extra": [
        # Offload from 5090: LSTM TUM-VI (25 runs)
        *[{"phase": 1, "variant": var, "model": "lstm", "dataset": "tumvi", "seed": sd}
          for var in ACE_VARIANTS for sd in SEEDS],
        # TCN TUM-VI (25 runs) — relief: pick up remaining after LSTM done
        *[{"phase": 1, "variant": var, "model": "tcn", "dataset": "tumvi", "seed": sd}
          for var in ACE_VARIANTS for sd in SEEDS],
    ],
    "spark": [
        # Phase 1: MLP TUM-VI remaining (18 runs)
        *[{"phase": 1, "variant": var, "model": "mlp", "dataset": "tumvi", "seed": sd}
          for var in ACE_VARIANTS for sd in SEEDS][7:],
    ],
    # ── Relief assignments: redistribute bottleneck to idle machines ───
    "5090_relief": [
        # Phase 2 sweeps (45 runs) — 42 done, 3 remaining; skip logic handles
        *[{"phase": 2, "sweep": s, "value": v, "model": "lstm", "dataset": "euroc", "seed": sd}
          for s, vals in SENSITIVITY_SWEEPS.items() for v in vals for sd in PHASE2_SEEDS],
        # TCN TUM-VI (25 runs) — relieve 4080-1 bottleneck (~8h → ~3h on 5090)
        *[{"phase": 1, "variant": var, "model": "tcn", "dataset": "tumvi", "seed": sd}
          for var in ACE_VARIANTS for sd in SEEDS],
        # LSTM TUM-VI (25 runs) — relieve 3090_extra bottleneck (~10h → ~4h on 5090)
        *[{"phase": 1, "variant": var, "model": "lstm", "dataset": "tumvi", "seed": sd}
          for var in ACE_VARIANTS for sd in SEEDS],
    ],
    "spark_relief": [
        # LSTM EuRoC (25 runs) — relieve 4080-0 bottleneck
        *[{"phase": 1, "variant": var, "model": "lstm", "dataset": "euroc", "seed": sd}
          for var in ACE_VARIANTS for sd in SEEDS],
        # TCN EuRoC (25 runs) — relieve 4080-0 + 4080-1
        *[{"phase": 1, "variant": var, "model": "tcn", "dataset": "euroc", "seed": sd}
          for var in ACE_VARIANTS for sd in SEEDS],
    ],
}


@dataclass(frozen=True)
class ACEJobSpec:
    phase: int
    variant: str  # "full"/"no_lqe" etc. for phase 1; sweep name for phase 2
    model: str
    dataset: str
    seed: int
    sweep_param: str = ""
    sweep_value: float = 0.0

    @property
    def exp_id(self) -> str:
        seqs = "-".join(EUROC_SEQS) if self.dataset == "euroc" else "-".join(TUMVI_ROOMS)
        if self.phase == 1:
            return f"ace_p1_{self.variant}_{self.model}_{self.dataset}_s{self.seed}_{seqs}"
        return (
            f"ace_p2_{self.variant}_{self.sweep_param}_{self.sweep_value}"
            f"_{self.model}_{self.dataset}_s{self.seed}_{seqs}"
        )


def _build_all_jobs(machine: str | None = None) -> list[ACEJobSpec]:
    """Build job specs. If machine is given, only return that machine's jobs."""
    if machine:
        raw = MACHINE_ASSIGNMENTS.get(machine, [])
        jobs = []
        for r in raw:
            if r["phase"] == 1:
                jobs.append(ACEJobSpec(
                    phase=1, variant=r["variant"], model=r["model"],
                    dataset=r["dataset"], seed=r["seed"],
                ))
            else:
                jobs.append(ACEJobSpec(
                    phase=2, variant=r["sweep"], model=r["model"],
                    dataset=r["dataset"], seed=r["seed"],
                    sweep_param=r["sweep"], sweep_value=r["value"],
                ))
        return jobs

    # All experiments (for --dry-run or --all)
    jobs = []
    for var in ACE_VARIANTS:
        for m in MODELS:
            for ds in DATASETS:
                for sd in SEEDS:
                    jobs.append(ACEJobSpec(phase=1, variant=var, model=m, dataset=ds, seed=sd))
    for sweep_name, values in SENSITIVITY_SWEEPS.items():
        for val in values:
            for sd in PHASE2_SEEDS:
                jobs.append(ACEJobSpec(
                    phase=2, variant=sweep_name, model="lstm", dataset="euroc",
                    seed=sd, sweep_param=sweep_name, sweep_value=val,
                ))
    return jobs


# ── Config construction ──────────────────────────────────────────────

# Base model configs (matching existing optimal hyperparameters)
BASE_CONFIGS: dict[tuple[str, str], dict[str, Any]] = {
    ("mlp", "euroc"): {
        "model_type": "mlp", "window": 50, "hidden": [64, 64], "dropout": 0.2,
        "smooth": 0.1, "batch_size": 256, "lr": 1e-3, "epochs": 100,
        "val_split": 0.2, "optimizer_type": "adamw", "weight_decay": 1e-4,
        "gradient_clip": 1.0, "use_scheduler": True, "warmup_epochs": 10,
        "early_stopping_patience": 15, "loss_fn": "mse", "huber_delta": 0.005,
    },
    ("mlp", "tumvi"): {
        "model_type": "mlp", "window": 50, "hidden": [64, 64], "dropout": 0.2,
        "smooth": 0.1, "batch_size": 256, "lr": 1e-3, "epochs": 100,
        "val_split": 0.2, "optimizer_type": "adamw", "weight_decay": 1e-4,
        "gradient_clip": 1.0, "use_scheduler": True, "warmup_epochs": 10,
        "early_stopping_patience": 15, "loss_fn": "mse", "huber_delta": 0.005,
    },
    ("lstm", "euroc"): {
        "model_type": "lstm", "seq_len": 200, "lstm_hidden": 64, "lstm_layers": 2,
        "lstm_use_layer_norm": True, "lstm_use_residual": True,
        "lstm_pooling": "attention", "lstm_attention_dim": 64, "lstm_input_dropout": 0.0,
        "window": 50, "hidden": [64, 64], "dropout": 0.2, "smooth": 0.1,
        "batch_size": 64, "lr": 1e-3, "epochs": 200, "val_split": 0.2,
        "optimizer_type": "adamw", "weight_decay": 1e-4, "gradient_clip": 1.0,
        "use_scheduler": True, "warmup_epochs": 20, "early_stopping_patience": 15,
        "loss_fn": "mse", "huber_delta": 0.005,
    },
    ("lstm", "tumvi"): {
        "model_type": "lstm", "seq_len": 200, "lstm_hidden": 64, "lstm_layers": 2,
        "lstm_use_layer_norm": True, "lstm_use_residual": True,
        "lstm_pooling": "attention", "lstm_attention_dim": 64, "lstm_input_dropout": 0.0,
        "window": 50, "hidden": [64, 64], "dropout": 0.2, "smooth": 0.1,
        "batch_size": 64, "lr": 1e-3, "epochs": 200, "val_split": 0.2,
        "optimizer_type": "adamw", "weight_decay": 1e-4, "gradient_clip": 1.0,
        "use_scheduler": True, "warmup_epochs": 20, "early_stopping_patience": 15,
        "loss_fn": "mse", "huber_delta": 0.005,
    },
    ("tcn", "euroc"): {
        "model_type": "tcn", "seq_len": 200,
        "tcn_num_channels": [32, 64, 64, 128, 128], "tcn_kernel_size": 3,
        "tcn_causal": False, "tcn_pooling": "attention", "tcn_attention_dim": 64,
        "window": 50, "hidden": [64, 64], "dropout": 0.2, "smooth": 0.1,
        "batch_size": 64, "lr": 1e-3, "epochs": 200, "val_split": 0.2,
        "optimizer_type": "adamw", "weight_decay": 1e-4, "gradient_clip": 1.0,
        "use_scheduler": True, "warmup_epochs": 20, "early_stopping_patience": 15,
        "loss_fn": "mse", "huber_delta": 0.005,
    },
    ("tcn", "tumvi"): {
        "model_type": "tcn", "seq_len": 200,
        "tcn_num_channels": [32, 64, 64, 128, 128], "tcn_kernel_size": 3,
        "tcn_causal": False, "tcn_pooling": "attention", "tcn_attention_dim": 64,
        "window": 50, "hidden": [64, 64], "dropout": 0.2, "smooth": 0.1,
        "batch_size": 64, "lr": 1e-3, "epochs": 200, "val_split": 0.2,
        "optimizer_type": "adamw", "weight_decay": 1e-4, "gradient_clip": 1.0,
        "use_scheduler": True, "warmup_epochs": 20, "early_stopping_patience": 15,
        "loss_fn": "mse", "huber_delta": 0.005,
    },
}


def _build_train_config(
    spec: ACEJobSpec,
    hw: dict[str, Any],
) -> TrainConfig:
    """Build a TrainConfig with ACE enabled and hardware-optimized params."""
    base = dict(BASE_CONFIGS[(spec.model, spec.dataset)])
    model_hw = hw["per_model"][spec.model]

    # Hardware overrides
    base["batch_size"] = model_hw["batch_size"]
    base["min_batch_size"] = model_hw["min_batch_size"]
    base["num_workers"] = hw["num_workers"]
    base["prefetch_factor"] = hw["prefetch_factor"]
    base["pin_memory"] = True
    base["persistent_workers"] = True
    base["device"] = "auto"
    base["use_tf32"] = True
    base["matmul_precision"] = "high"
    base["cudnn_benchmark"] = True
    base["use_amp"] = True
    base["oom_retry"] = True

    # ACE base settings (always enabled)
    base["use_ace"] = True
    base["ace_auto_loss"] = True
    base["ace_physics_weight_max"] = 0.1
    base["ace_quality_threshold_high"] = 0.7
    base["ace_quality_threshold_low"] = 0.3
    base["ace_aals_quality_threshold"] = 0.5
    base["ace_daa_threshold"] = 0.3
    base["ace_daa_scale"] = 0.01
    base["ace_daa_center"] = 0.05
    base["ace_daa_soft"] = True
    base["ace_lqe_cap"] = 100.0

    # OOD gating — enable for fair comparison with previous experiments
    base["enable_ood_gate"] = True
    base["enable_low_drift_fallback"] = False  # DAA replaces this
    base["ood_mc_samples"] = 20
    base["ood_percentile"] = 95.0
    base["ood_grace_period_s"] = 1.0
    base["ood_calibration_max_samples"] = 20000
    base["ood_low_drift_baseline_deg"] = 10.0

    # Variant-specific overrides (Phase 1)
    if spec.phase == 1:
        overrides = VARIANT_OVERRIDES.get(spec.variant, {})
        for k, v in overrides.items():
            base[k] = v

    # Sweep-specific overrides (Phase 2)
    if spec.phase == 2:
        param_map = {
            "lqe_cap": "ace_lqe_cap",
            "aps_quality_high": "ace_quality_threshold_high",
            "daa_threshold": "ace_daa_threshold",
        }
        cfg_key = param_map.get(spec.sweep_param, spec.sweep_param)
        base[cfg_key] = spec.sweep_value

    # Build TrainConfig from flat dict
    cfg = TrainConfig(
        window=int(base["window"]),
        hidden=list(base["hidden"]),
        dropout=float(base["dropout"]),
        batch_size=int(base["batch_size"]),
        lr=float(base["lr"]),
        epochs=int(base["epochs"]),
        val_split=float(base["val_split"]),
        device=str(base["device"]),
        smooth=float(base["smooth"]),
        model_type=str(base["model_type"]),
        seq_len=int(base.get("seq_len", 200)),
        lstm_hidden=int(base.get("lstm_hidden", 64)),
        lstm_layers=int(base.get("lstm_layers", 2)),
        optimizer_type=str(base.get("optimizer_type", "adamw")),
        weight_decay=float(base.get("weight_decay", 1e-4)),
        gradient_clip=float(base.get("gradient_clip", 1.0)),
        use_scheduler=bool(base.get("use_scheduler", True)),
        warmup_epochs=int(base.get("warmup_epochs", 20)),
        scheduler_eta_min=float(base.get("scheduler_eta_min", 1e-5)),
        early_stopping_patience=int(base.get("early_stopping_patience", 15)),
        lstm_use_layer_norm=bool(base.get("lstm_use_layer_norm", True)),
        lstm_use_residual=bool(base.get("lstm_use_residual", True)),
        lstm_pooling=str(base.get("lstm_pooling", "attention")),
        lstm_attention_dim=int(base.get("lstm_attention_dim", 64)),
        lstm_input_dropout=float(base.get("lstm_input_dropout", 0.0)),
        loss_fn=str(base.get("loss_fn", "mse")),
        huber_delta=float(base.get("huber_delta", 0.005)),
        temporal_split=bool(base.get("temporal_split", False)),
        tcn_num_channels=list(base.get("tcn_num_channels", [32, 64, 64, 128, 128])),
        tcn_kernel_size=int(base.get("tcn_kernel_size", 3)),
        tcn_causal=bool(base.get("tcn_causal", False)),
        tcn_pooling=str(base.get("tcn_pooling", "attention")),
        tcn_attention_dim=int(base.get("tcn_attention_dim", 64)),
        num_workers=int(base.get("num_workers", 8)),
        pin_memory=bool(base.get("pin_memory", True)),
        prefetch_factor=int(base.get("prefetch_factor", 8)),
        persistent_workers=bool(base.get("persistent_workers", True)),
        use_tf32=bool(base.get("use_tf32", True)),
        matmul_precision=str(base.get("matmul_precision", "high")),
        cudnn_benchmark=bool(base.get("cudnn_benchmark", True)),
        enable_ood_gate=bool(base.get("enable_ood_gate", True)),
        enable_low_drift_fallback=bool(base.get("enable_low_drift_fallback", False)),
        ood_mc_samples=int(base.get("ood_mc_samples", 20)),
        ood_percentile=float(base.get("ood_percentile", 95.0)),
        ood_grace_period_s=float(base.get("ood_grace_period_s", 1.0)),
        ood_calibration_max_samples=int(base.get("ood_calibration_max_samples", 20000)),
        ood_low_drift_baseline_deg=float(base.get("ood_low_drift_baseline_deg", 10.0)),
        use_amp=bool(base.get("use_amp", True)),
        oom_retry=bool(base.get("oom_retry", True)),
        min_batch_size=int(base.get("min_batch_size", 64)),
        # ACE fields
        use_ace=bool(base.get("use_ace", True)),
        ace_auto_loss=bool(base.get("ace_auto_loss", True)),
        ace_physics_weight_max=float(base.get("ace_physics_weight_max", 0.1)),
        ace_quality_threshold_high=float(base.get("ace_quality_threshold_high", 0.7)),
        ace_quality_threshold_low=float(base.get("ace_quality_threshold_low", 0.3)),
        ace_aals_quality_threshold=float(base.get("ace_aals_quality_threshold", 0.5)),
        ace_daa_threshold=float(base.get("ace_daa_threshold", 0.3)),
        ace_daa_scale=float(base.get("ace_daa_scale", 0.01)),
        ace_daa_center=float(base.get("ace_daa_center", 0.05)),
        ace_daa_soft=bool(base.get("ace_daa_soft", True)),
        ace_lqe_cap=float(base.get("ace_lqe_cap", 100.0)),
    )
    # Physics loss setup for ACE
    if str(base.get("physics_loss", "none")) != "none":
        cfg.physics_loss = str(base["physics_loss"])
        cfg.physics_loss_weight = float(base.get("physics_loss_weight", 0.1))
        cfg.temporal_split = True
    else:
        cfg.physics_loss = "none"
        cfg.physics_loss_weight = 0.0
    return cfg


# ── Dataset loading ──────────────────────────────────────────────────

def _load_datasets(data_dir: Path, dataset: str) -> dict[str, NpzDataset]:
    if dataset == "euroc":
        names = EUROC_SEQS
        pattern = "euroc_{name}.npz"
    elif dataset == "tumvi":
        names = TUMVI_ROOMS
        pattern = "tumvi_{name}_gtsam.npz"
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    out = {}
    for name in names:
        p = data_dir / pattern.format(name=name)
        if not p.exists():
            raise FileNotFoundError(f"Missing: {p}")
        out[name] = NpzDataset.load(p)
    return out


# ── Single job executor (runs in subprocess) ─────────────────────────

def _run_single_job(
    spec_dict: dict[str, Any],
    *,
    data_dir: str,
    output_root: str,
    hw_profile: dict[str, Any],
) -> dict[str, Any]:
    """Run a single ACE experiment. Called in a subprocess."""
    t0 = time.time()
    spec = ACEJobSpec(**spec_dict)
    run_dir = Path(output_root) / spec.exp_id
    report_path = run_dir / "cv_report.json"

    # Resume support: skip if already done
    if report_path.exists():
        try:
            with open(report_path) as f:
                report = json.load(f)
            logger.info("SKIP (exists): %s", spec.exp_id)
            return {
                "exp_id": spec.exp_id, "status": "skipped",
                "mean_final_error_deg": report.get("mean_final_error_deg"),
                "mean_improvement_pct": report.get("mean_improvement_pct"),
                "elapsed_s": 0,
            }
        except Exception:
            pass  # corrupted, re-run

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

        # Write cv_report.json for resume support + analysis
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
            pass  # if we can't even write the error file, just log it
        return {
            "exp_id": spec.exp_id, "status": "failed",
            "error": str(exc), "elapsed_s": elapsed,
        }
    finally:
        # Force cleanup to release file descriptors between runs
        gc.collect()


# ── Main ─────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="ACE distributed matrix runner")
    ap.add_argument(
        "--machine", choices=list(HARDWARE_PROFILES.keys()),
        help="Machine name (determines assigned experiments + hardware params)",
    )
    ap.add_argument("--parallel-jobs", type=int, default=0,
                    help="Override parallel jobs (0=use profile default)")
    ap.add_argument("--data-dir", default="data", help="Data directory")
    ap.add_argument("--output-root", default="runs/ace_matrix", help="Output root")
    ap.add_argument("--dry-run", action="store_true", help="Print experiments only")
    ap.add_argument("--all", action="store_true", help="Run all 195 experiments (ignore machine)")
    args = ap.parse_args()

    # Build job list
    if args.all:
        jobs = _build_all_jobs()
        hw = HARDWARE_PROFILES.get(args.machine, HARDWARE_PROFILES["3090"])
    elif args.machine:
        jobs = _build_all_jobs(args.machine)
        hw = HARDWARE_PROFILES[args.machine]
    else:
        ap.error("Must specify --machine or --all")
        return

    parallel_jobs = args.parallel_jobs if args.parallel_jobs > 0 else hw["parallel_jobs"]

    # Dedup by exp_id (safety net)
    seen = set()
    unique_jobs = []
    for j in jobs:
        if j.exp_id not in seen:
            seen.add(j.exp_id)
            unique_jobs.append(j)
    jobs = unique_jobs

    print(f"{'='*60}")
    print(f"ACE Matrix Runner")
    print(f"Machine: {args.machine or 'ALL'}")
    print(f"Experiments: {len(jobs)}")
    print(f"Parallel jobs: {parallel_jobs}")
    print(f"Output: {args.output_root}")
    print(f"Host: {socket.gethostname()}")
    print(f"{'='*60}")

    if args.dry_run:
        for j in jobs:
            print(f"  {j.exp_id} (phase={j.phase} model={j.model} dataset={j.dataset} seed={j.seed})")
        print(f"\nTotal: {len(jobs)} experiments")
        # Count by category
        from collections import Counter
        cats = Counter(f"{j.model}_{j.dataset}" for j in jobs)
        for cat, cnt in sorted(cats.items()):
            print(f"  {cat}: {cnt}")
        return

    # Save manifest
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "machine": args.machine,
        "hostname": socket.gethostname(),
        "started_at": datetime.now().isoformat(),
        "n_experiments": len(jobs),
        "parallel_jobs": parallel_jobs,
        "hardware_profile": hw,
        "experiments": [asdict(j) for j in jobs],
    }
    manifest_path = output_root / f"manifest_{args.machine or 'all'}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str))

    # Run experiments in parallel
    results = []
    t_start = time.time()
    with ProcessPoolExecutor(max_workers=parallel_jobs) as pool:
        futures = {}
        for j in jobs:
            fut = pool.submit(
                _run_single_job,
                asdict(j),
                data_dir=str(args.data_dir),
                output_root=str(args.output_root),
                hw_profile=hw,
            )
            futures[fut] = j

        for fut in as_completed(futures):
            spec = futures[fut]
            try:
                res = fut.result()
                results.append(res)
                done = len(results)
                status = res["status"]
                print(f"[{done}/{len(jobs)}] {status}: {spec.exp_id}")
            except Exception as exc:
                results.append({"exp_id": spec.exp_id, "status": "exception", "error": str(exc)})
                print(f"[{len(results)}/{len(jobs)}] EXCEPTION: {spec.exp_id}: {exc}")

    elapsed_total = time.time() - t_start

    # Summary
    n_ok = sum(1 for r in results if r["status"] == "success")
    n_skip = sum(1 for r in results if r["status"] == "skipped")
    n_fail = sum(1 for r in results if r["status"] not in ("success", "skipped"))
    print(f"\n{'='*60}")
    print(f"COMPLETE: {n_ok} success, {n_skip} skipped, {n_fail} failed")
    print(f"Total time: {elapsed_total/3600:.1f} hours")
    print(f"{'='*60}")

    # Save results summary
    summary_path = output_root / f"summary_{args.machine or 'all'}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    summary_path.write_text(json.dumps({
        "machine": args.machine,
        "total_time_hours": round(elapsed_total / 3600, 2),
        "success": n_ok,
        "skipped": n_skip,
        "failed": n_fail,
        "results": results,
    }, indent=2, default=str))


if __name__ == "__main__":
    main()
