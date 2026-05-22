#!/usr/bin/env python3
"""Rigorous follow-up studies for publication-grade evidence.

Studies:
1) OOD calibration sweep (percentile sensitivity).
2) PINN lambda sweep (regularization weight sensitivity).
3) Label corruption sweep (controlled noisy-label stress test).

Design goals:
- Deterministic, resumable execution with checkpointing.
- Full artifact trail (job plan, metrics CSV, summary JSON/TXT).
- Compatible with existing LOSO CV pipeline in cross_validation.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import socket
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
import yaml

from mems_ai_calibration.cross_validation import leave_one_room_out
from mems_ai_calibration.dataset import NpzDataset
from mems_ai_calibration.statistics import bootstrap_ci
from mems_ai_calibration.training import TrainConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [PID %(process)d] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

EUROC_SEQS = ["V1_02", "V1_03", "V2_01", "V2_02", "V2_03"]
TUMVI_ROOMS = ["room1", "room2", "room3", "room4", "room5", "room6"]


def _run_cmd(args: list[str]) -> str:
    try:
        out = subprocess.check_output(args, stderr=subprocess.DEVNULL, text=True)
        return out.strip()
    except Exception:
        return ""


def _collect_run_manifest(args: argparse.Namespace) -> dict[str, Any]:
    def _jsonable(v: Any) -> Any:
        if isinstance(v, Path):
            return str(v)
        if isinstance(v, dict):
            return {str(k): _jsonable(val) for k, val in v.items()}
        if isinstance(v, (list, tuple)):
            return [_jsonable(x) for x in v]
        return v

    git_sha = _run_cmd(["git", "rev-parse", "HEAD"])
    git_status = _run_cmd(["git", "status", "--porcelain"])
    return {
        "created_at": datetime.now().isoformat(),
        "hostname": socket.gethostname(),
        "pid": os.getpid(),
        "git_sha": git_sha or "unknown",
        "git_dirty": bool(git_status),
        "argv": list(os.sys.argv),
        "params": _jsonable(vars(args)),
    }


@dataclass(frozen=True)
class JobSpec:
    study: str
    dataset: str
    loss: str
    seed: int
    ood_enabled: int = 1
    ood_percentile: float = 95.0
    physics_weight: float = 0.0
    noise_type: str = "none"
    noise_std: float = 0.0

    @property
    def exp_id(self) -> str:
        subset = (
            "V1_02-V1_03-V2_01-V2_02-V2_03"
            if self.dataset == "euroc"
            else "room1-room2-room3-room4-room5-room6"
        )
        if self.study == "ood":
            return (
                f"followup_ood_{self.dataset}_{self.loss}_seed{self.seed}_"
                f"p{self.ood_percentile:g}_{subset}"
            )
        if self.study == "pinn_lambda":
            return (
                f"followup_pinn_{self.dataset}_{self.loss}_seed{self.seed}_"
                f"lambda{self.physics_weight:g}_ood{self.ood_enabled}_{subset}"
            )
        return (
            f"followup_noise_{self.dataset}_{self.loss}_seed{self.seed}_"
            f"{self.noise_type}{self.noise_std:g}_ood{self.ood_enabled}_{subset}"
        )


def _load_yaml(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _load_datasets(data_dir: Path, dataset: str) -> dict[str, NpzDataset]:
    if dataset == "euroc":
        names = EUROC_SEQS
        pattern = "euroc_{name}.npz"
    elif dataset == "tumvi":
        names = TUMVI_ROOMS
        pattern = "tumvi_{name}_gtsam.npz"
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    out: dict[str, NpzDataset] = {}
    for name in names:
        p = data_dir / pattern.format(name=name)
        if not p.exists():
            raise FileNotFoundError(f"Missing dataset file: {p}")
        out[name] = NpzDataset.load(p)
    return out


def _corrupt_bias_labels(
    ds: NpzDataset,
    noise_type: str,
    noise_std: float,
    seed: int,
) -> NpzDataset:
    if noise_type == "none" or noise_std <= 0:
        return ds
    rng = np.random.default_rng(seed)
    b = ds.bias_true.astype(np.float64).copy()
    if noise_type == "gaussian":
        eps = rng.normal(0.0, noise_std, size=b.shape)
    elif noise_type == "laplace":
        scale = noise_std / np.sqrt(2.0)
        eps = rng.laplace(0.0, scale, size=b.shape)
    elif noise_type == "spike":
        eps = rng.normal(0.0, noise_std, size=b.shape)
        spike_mask = rng.random(size=b.shape) < 0.02
        eps[spike_mask] += rng.normal(0.0, noise_std * 8.0, size=spike_mask.sum())
    else:
        raise ValueError(f"Unsupported noise_type: {noise_type}")
    b += eps
    return NpzDataset(
        t=ds.t,
        omega_true=ds.omega_true,
        omega_meas=ds.omega_meas,
        acc_true=ds.acc_true,
        temp=ds.temp,
        quat_true=ds.quat_true,
        bias_true=b.astype(np.float32),
    )


def _train_cfg_from_yaml(
    cfg_raw: dict[str, Any],
    *,
    loss: str,
    ood_enabled: int,
    ood_percentile: float,
    physics_weight: float,
    dataloader_workers: int,
) -> TrainConfig:
    mlp_cfg = cfg_raw.get("mlp", {})
    train_cfg = cfg_raw.get("train", {})
    use_cuda = str(train_cfg.get("device", "auto")) in ("auto", "cuda")

    cfg = TrainConfig(
        window=int(mlp_cfg.get("window", 50)),
        hidden=[int(x) for x in mlp_cfg.get("hidden", [64, 64])],
        dropout=float(mlp_cfg.get("dropout", 0.2)),
        batch_size=int(train_cfg.get("batch_size", 64)),
        lr=float(train_cfg.get("lr", 1e-3)),
        epochs=int(train_cfg.get("epochs", 200)),
        val_split=float(train_cfg.get("val_split", 0.2)),
        device=str(train_cfg.get("device", "auto")),
        smooth=float(mlp_cfg.get("smooth", 0.1)),
        model_type=str(cfg_raw.get("model_type", "lstm")),
        seq_len=int(cfg_raw.get("seq_len", 200)),
        lstm_hidden=int(cfg_raw.get("lstm_hidden", 64)),
        lstm_layers=int(cfg_raw.get("lstm_layers", 2)),
        optimizer_type=str(train_cfg.get("optimizer_type", "adamw")),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
        gradient_clip=float(train_cfg.get("gradient_clip", 1.0)),
        use_scheduler=bool(train_cfg.get("use_scheduler", True)),
        warmup_epochs=int(train_cfg.get("warmup_epochs", 20)),
        scheduler_eta_min=float(train_cfg.get("scheduler_eta_min", 1e-5)),
        early_stopping_patience=int(train_cfg.get("early_stopping_patience", 15)),
        lstm_use_layer_norm=bool(cfg_raw.get("lstm_use_layer_norm", True)),
        lstm_use_residual=bool(cfg_raw.get("lstm_use_residual", True)),
        lstm_pooling=str(cfg_raw.get("lstm_pooling", "attention")),
        lstm_attention_dim=int(cfg_raw.get("lstm_attention_dim", 64)),
        lstm_input_dropout=float(cfg_raw.get("lstm_input_dropout", 0.0)),
        loss_fn=loss,
        huber_delta=float(train_cfg.get("huber_delta", 0.005)),
        temporal_split=bool(train_cfg.get("temporal_split", False)),
        tcn_num_channels=[int(x) for x in cfg_raw.get("tcn_num_channels", [32, 64, 64, 128, 128])],
        tcn_kernel_size=int(cfg_raw.get("tcn_kernel_size", 3)),
        tcn_causal=bool(cfg_raw.get("tcn_causal", False)),
        tcn_pooling=str(cfg_raw.get("tcn_pooling", "attention")),
        tcn_attention_dim=int(cfg_raw.get("tcn_attention_dim", 64)),
        num_workers=int(dataloader_workers),
        pin_memory=bool(train_cfg.get("pin_memory", use_cuda)),
        prefetch_factor=int(train_cfg.get("prefetch_factor", 2)),
        persistent_workers=False,
        use_tf32=bool(train_cfg.get("use_tf32", True)),
        matmul_precision=str(train_cfg.get("matmul_precision", "high")),
        cudnn_benchmark=bool(train_cfg.get("cudnn_benchmark", False)),
        enable_ood_gate=bool(ood_enabled),
        enable_low_drift_fallback=bool(ood_enabled),
        ood_mc_samples=int(train_cfg.get("ood_mc_samples", 20)),
        ood_percentile=float(ood_percentile),
        ood_grace_period_s=float(train_cfg.get("ood_grace_period_s", 1.0)),
        ood_calibration_max_samples=int(train_cfg.get("ood_calibration_max_samples", 20000)),
        ood_low_drift_baseline_deg=float(train_cfg.get("ood_low_drift_baseline_deg", 10.0)),
    )
    if physics_weight > 0.0:
        cfg.physics_loss = "bias_smooth"
        cfg.physics_loss_weight = float(physics_weight)
        cfg.temporal_split = True
    else:
        cfg.physics_loss = "none"
        cfg.physics_loss_weight = 0.0
    return cfg


def _run_single_job(
    spec_dict: dict[str, Any],
    *,
    data_dir: Path,
    config_paths: dict[str, Path],
    output_dir: Path,
    dataloader_workers: int,
    noise_scope: str,
) -> dict[str, Any]:
    spec = JobSpec(**spec_dict)

    # Filesystem-based skip: if cv_report.json exists, reuse it.
    run_dir = output_dir / spec.exp_id
    cv_report_path = run_dir / "cv_report.json"
    if cv_report_path.exists():
        logger.info("Skip (cv_report exists) %s", spec.exp_id)
        with open(cv_report_path, encoding="utf-8") as f:
            report = json.load(f)
        return {
            "exp_id": spec.exp_id,
            "study": spec.study,
            "dataset": spec.dataset,
            "loss_fn": spec.loss,
            "seed": spec.seed,
            "ood_enabled": bool(spec.ood_enabled),
            "ood_percentile": float(spec.ood_percentile),
            "physics_weight": float(spec.physics_weight),
            "noise_type": spec.noise_type,
            "noise_std": float(spec.noise_std),
            "mean_final_error_deg": report["mean_final_error_deg"],
            "mean_improvement_pct": report["mean_improvement_pct"],
            "std_final_error_deg": report["std_final_error_deg"],
            "ci_95_lower": report["ci_95_lower"],
            "ci_95_upper": report["ci_95_upper"],
            "n_folds": report["n_folds"],
            "path": str(run_dir),
        }

    logger.info("Start %s", spec.exp_id)

    cfg_raw = _load_yaml(config_paths[spec.dataset])
    cfg = _train_cfg_from_yaml(
        cfg_raw,
        loss=spec.loss,
        ood_enabled=spec.ood_enabled,
        ood_percentile=spec.ood_percentile,
        physics_weight=spec.physics_weight,
        dataloader_workers=dataloader_workers,
    )
    rooms = _load_datasets(data_dir, spec.dataset)
    room_transform: Callable[[str, NpzDataset, bool, int], NpzDataset] | None = None
    if spec.study == "label_noise" and spec.noise_std > 0:
        if noise_scope == "all":
            rooms = {
                k: _corrupt_bias_labels(
                    ds=v,
                    noise_type=spec.noise_type,
                    noise_std=spec.noise_std,
                    seed=spec.seed + i * 1009,
                )
                for i, (k, v) in enumerate(rooms.items())
            }
        elif noise_scope == "train_only":
            def _transform(room_name: str, ds: NpzDataset, is_train: bool, fold_seed: int) -> NpzDataset:
                if not is_train:
                    return ds
                mix = int(sum((i + 1) * ord(ch) for i, ch in enumerate(room_name)) * 1315423911)
                return _corrupt_bias_labels(
                    ds=ds,
                    noise_type=spec.noise_type,
                    noise_std=spec.noise_std,
                    seed=int(spec.seed + fold_seed + mix),
                )

            room_transform = _transform
        else:
            raise ValueError(f"Unsupported noise_scope: {noise_scope}")

    run_dir = output_dir / spec.exp_id
    run_dir.mkdir(parents=True, exist_ok=True)
    result = leave_one_room_out(
        rooms,
        cfg,
        outdir=run_dir,
        seed=spec.seed,
        room_dataset_transform=room_transform,
    )
    report = result.to_dict()
    report["config"] = {
        "study": spec.study,
        "seed": spec.seed,
        "dataset_name": spec.dataset,
        "loss_fn": spec.loss,
        "ood_enabled": bool(spec.ood_enabled),
        "ood_percentile": float(spec.ood_percentile),
        "physics_weight": float(spec.physics_weight),
        "noise_type": spec.noise_type,
        "noise_std": float(spec.noise_std),
        "train_cfg": asdict(cfg),
    }
    with open(run_dir / "cv_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    out = {
        "exp_id": spec.exp_id,
        "study": spec.study,
        "dataset": spec.dataset,
        "loss_fn": spec.loss,
        "seed": spec.seed,
        "ood_enabled": bool(spec.ood_enabled),
        "ood_percentile": float(spec.ood_percentile),
        "physics_weight": float(spec.physics_weight),
        "noise_type": spec.noise_type,
        "noise_std": float(spec.noise_std),
        "mean_final_error_deg": report["mean_final_error_deg"],
        "mean_improvement_pct": report["mean_improvement_pct"],
        "std_final_error_deg": report["std_final_error_deg"],
        "ci_95_lower": report["ci_95_lower"],
        "ci_95_upper": report["ci_95_upper"],
        "n_folds": report["n_folds"],
        "path": str(run_dir),
    }
    logger.info(
        "Done %s: final=%.3f deg, impr=%.3f%%",
        spec.exp_id,
        out["mean_final_error_deg"],
        out["mean_improvement_pct"],
    )
    return out


def _build_jobs(
    study: str,
    datasets: list[str],
    losses: list[str],
    seeds: list[int],
    ood_percentiles: list[float],
    lambda_values: list[float],
    pinn_ood_values: list[int],
    noise_types: list[str],
    noise_stds: list[float],
    noise_ood_values: list[int],
) -> list[JobSpec]:
    jobs: list[JobSpec] = []
    if study == "ood":
        for ds in datasets:
            for loss in losses:
                for p in ood_percentiles:
                    for seed in seeds:
                        jobs.append(
                            JobSpec(
                                study=study,
                                dataset=ds,
                                loss=loss,
                                seed=seed,
                                ood_enabled=1,
                                ood_percentile=float(p),
                            )
                        )
    elif study == "pinn_lambda":
        for ds in datasets:
            for loss in losses:
                for lam in lambda_values:
                    for ood in pinn_ood_values:
                        for seed in seeds:
                            jobs.append(
                                JobSpec(
                                    study=study,
                                    dataset=ds,
                                    loss=loss,
                                    seed=seed,
                                    ood_enabled=int(ood),
                                    ood_percentile=95.0,
                                    physics_weight=float(lam),
                                )
                            )
    elif study == "label_noise":
        for ds in datasets:
            for loss in losses:
                for ntype in noise_types:
                    for nstd in noise_stds:
                        for ood in noise_ood_values:
                            for seed in seeds:
                                jobs.append(
                                    JobSpec(
                                        study=study,
                                        dataset=ds,
                                        loss=loss,
                                        seed=seed,
                                        ood_enabled=int(ood),
                                        noise_type=ntype,
                                        noise_std=float(nstd),
                                    )
                                )
    else:
        raise ValueError(f"Unsupported study: {study}")
    return jobs


def _apply_preset(args: argparse.Namespace) -> None:
    if not args.preset:
        return
    if args.preset == "A":
        args.study = "ood"
        args.datasets = ["euroc", "tumvi"]
        args.losses = ["mse", "huber"]
        args.seeds = [42, 123, 2027, 3407, 65537]
        args.ood_percentiles = [90.0, 95.0, 99.0]
    elif args.preset == "B":
        args.study = "pinn_lambda"
        args.datasets = ["euroc", "tumvi"]
        args.losses = ["mse", "huber"]
        args.seeds = [42, 123, 2027, 3407, 65537]
        args.lambda_values = [0.0, 1e-4, 3e-4, 1e-3, 3e-3]
        args.pinn_ood_values = [1]
        args.ood_percentiles = [95.0]
    elif args.preset == "C":
        args.study = "label_noise"
        args.datasets = ["euroc", "tumvi"]
        args.losses = ["huber"]
        args.seeds = [42, 123, 2027, 3407, 65537]
        args.noise_types = ["gaussian", "spike"]
        args.noise_stds = [0.0, 1e-4, 3e-4, 1e-3]
        args.noise_ood_values = [1]
        args.ood_percentiles = [95.0]
        args.noise_scope = "train_only"
    else:
        raise ValueError(f"Unsupported preset: {args.preset}")


def _write_checkpoint(
    path: Path,
    completed: list[dict[str, Any]],
    pending: list[dict[str, Any]],
    failed: list[dict[str, Any]] | None = None,
) -> None:
    payload = {
        "updated_at": datetime.now().isoformat(),
        "completed": completed,
        "pending": pending,
        "failed": failed or [],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _load_checkpoint(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"completed": [], "pending": [], "failed": []}
    with open(path, encoding="utf-8") as f:
        cp = json.load(f)
    cp.setdefault("completed", [])
    cp.setdefault("pending", [])
    cp.setdefault("failed", [])
    return cp


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[float]] = {}
    for r in rows:
        key = (
            f"{r['study']}|{r['dataset']}|{r['loss_fn']}|ood{int(bool(r['ood_enabled']))}|"
            f"p{r['ood_percentile']}|lambda{r['physics_weight']}|{r['noise_type']}|{r['noise_std']}"
        )
        groups.setdefault(key, []).append(float(r["mean_final_error_deg"]))

    out: dict[str, Any] = {}
    for k, vals in sorted(groups.items()):
        mean_v, lo, hi = bootstrap_ci(vals, n_bootstrap=5000, seed=42)
        out[k] = {
            "n": len(vals),
            "mean_final_error_deg": mean_v,
            "ci_95_lower": lo,
            "ci_95_upper": hi,
            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run rigorous follow-up studies")
    parser.add_argument("--preset", choices=["A", "B", "C"], help="Use strict paper preset for Study A/B/C.")
    parser.add_argument("--study", choices=["ood", "pinn_lambda", "label_noise"], default="ood")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--euroc-config", type=Path, default=Path("configs/euroc_lstm.yaml"))
    parser.add_argument("--tumvi-config", type=Path, default=Path("configs/tumvi_lstm_gtsam.yaml"))
    parser.add_argument("--datasets", nargs="+", default=["euroc", "tumvi"])
    parser.add_argument("--losses", nargs="+", default=["huber"])
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42, 123, 456, 789, 999, 1203, 2026, 3407, 8888, 9999],
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parallel-runs", type=int, default=3)
    parser.add_argument("--dataloader-workers", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-on-error", action="store_true")
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--retry-backoff-sec", type=float, default=3.0)

    parser.add_argument("--ood-percentiles", nargs="+", type=float, default=[90.0, 95.0, 97.0, 99.0])
    parser.add_argument("--lambda-values", nargs="+", type=float, default=[0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2])
    parser.add_argument("--pinn-ood-values", nargs="+", type=int, default=[1])
    parser.add_argument("--noise-types", nargs="+", default=["gaussian", "laplace", "spike"])
    parser.add_argument("--noise-stds", nargs="+", type=float, default=[0.0, 1e-4, 3e-4, 1e-3])
    parser.add_argument("--noise-ood-values", nargs="+", type=int, default=[1])
    parser.add_argument("--noise-scope", choices=["train_only", "all"], default="train_only")
    args = parser.parse_args()
    _user_seeds = args.seeds if "--seeds" in sys.argv else None
    _apply_preset(args)
    if _user_seeds is not None:
        args.seeds = _user_seeds

    args.output.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(args.output / "followup.log")
    fh.setFormatter(logging.Formatter("%(asctime)s [PID %(process)d] [%(levelname)s] %(message)s"))
    logger.addHandler(fh)
    eh = logging.FileHandler(args.output / "exceptions.log")
    eh.setFormatter(logging.Formatter("%(asctime)s [PID %(process)d] [%(levelname)s] %(message)s"))
    eh.setLevel(logging.ERROR)
    logger.addHandler(eh)

    with open(args.output / "run_manifest.json", "w", encoding="utf-8") as f:
        json.dump(_collect_run_manifest(args), f, indent=2)

    logger.info("=" * 72)
    logger.info("Rigorous Follow-up - START")
    logger.info("study=%s output=%s", args.study, args.output)
    logger.info("preset=%s", args.preset)
    logger.info("datasets=%s losses=%s seeds=%s", args.datasets, args.losses, args.seeds)
    logger.info("parallel_runs=%s dataloader_workers=%s", args.parallel_runs, args.dataloader_workers)
    logger.info(
        "stop_on_error=%s max_retries=%s retry_backoff_sec=%.1f noise_scope=%s",
        args.stop_on_error,
        args.max_retries,
        args.retry_backoff_sec,
        args.noise_scope,
    )
    logger.info("=" * 72)

    config_paths = {"euroc": args.euroc_config, "tumvi": args.tumvi_config}
    jobs = _build_jobs(
        study=args.study,
        datasets=args.datasets,
        losses=args.losses,
        seeds=args.seeds,
        ood_percentiles=args.ood_percentiles,
        lambda_values=args.lambda_values,
        pinn_ood_values=args.pinn_ood_values,
        noise_types=args.noise_types,
        noise_stds=args.noise_stds,
        noise_ood_values=args.noise_ood_values,
    )
    expected_ids = {j.exp_id for j in jobs}
    with open(args.output / "job_plan.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "generated_at": datetime.now().isoformat(),
                "study": args.study,
                "n_jobs_total": len(jobs),
                "exp_ids": sorted(expected_ids),
                "params": {
                    "preset": args.preset,
                    "datasets": args.datasets,
                    "losses": args.losses,
                    "seeds": args.seeds,
                    "ood_percentiles": args.ood_percentiles,
                    "lambda_values": args.lambda_values,
                    "pinn_ood_values": args.pinn_ood_values,
                    "noise_types": args.noise_types,
                    "noise_stds": args.noise_stds,
                    "noise_ood_values": args.noise_ood_values,
                    "noise_scope": args.noise_scope,
                },
            },
            f,
            indent=2,
        )

    cp_path = args.output / "checkpoint.json"
    cp = _load_checkpoint(cp_path) if args.resume else {"completed": [], "pending": [], "failed": []}
    done_ids = {r.get("exp_id") for r in cp.get("completed", []) if isinstance(r.get("exp_id"), str)}
    pending_jobs = [j for j in jobs if j.exp_id not in done_ids]
    failed_records = list(cp.get("failed", []))
    _write_checkpoint(cp_path, cp.get("completed", []), [asdict(j) for j in pending_jobs], failed_records)
    logger.info("Total jobs=%s completed=%s pending=%s", len(jobs), len(done_ids), len(pending_jobs))

    completed = list(cp.get("completed", []))
    start = time.time()
    worker_kwargs = {
        "data_dir": args.data_dir,
        "config_paths": config_paths,
        "output_dir": args.output,
        "dataloader_workers": args.dataloader_workers,
        "noise_scope": args.noise_scope,
    }
    failed_jobs_path = args.output / "failed_jobs.json"

    if pending_jobs:
        max_workers = max(1, min(int(args.parallel_runs), len(pending_jobs), os.cpu_count() or 1))
        logger.info("Launching workers: %s", max_workers)
        done_local = {r["exp_id"] for r in completed if "exp_id" in r}
        attempts: dict[str, int] = {}
        failed_local: dict[str, dict[str, Any]] = {}
        for rec in failed_records:
            exp_id = rec.get("exp_id")
            if isinstance(exp_id, str):
                attempts[exp_id] = int(rec.get("attempts", 0))
                failed_local[exp_id] = rec

        def _remaining_jobs() -> list[dict[str, Any]]:
            failed_ids = set(failed_local.keys())
            return [asdict(j) for j in pending_jobs if j.exp_id not in done_local and j.exp_id not in failed_ids]

        def _persist_state() -> None:
            failed_list = sorted(failed_local.values(), key=lambda x: x["exp_id"])
            _write_checkpoint(cp_path, completed, _remaining_jobs(), failed_list)
            with open(failed_jobs_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "generated_at": datetime.now().isoformat(),
                        "n_failed": len(failed_list),
                        "failed": failed_list,
                    },
                    f,
                    indent=2,
                )

        if max_workers == 1:
            queue = list(pending_jobs)
            while queue:
                job = queue.pop(0)
                if job.exp_id in done_local or job.exp_id in failed_local:
                    continue
                attempts[job.exp_id] = attempts.get(job.exp_id, 0) + 1
                try:
                    res = _run_single_job(asdict(job), **worker_kwargs)
                    if res["exp_id"] not in done_local:
                        completed.append(res)
                        done_local.add(res["exp_id"])
                    failed_local.pop(job.exp_id, None)
                except Exception:
                    tb = traceback.format_exc()
                    logger.error("Job failed exp_id=%s attempt=%s", job.exp_id, attempts[job.exp_id])
                    logger.error(tb)
                    max_attempts = int(args.max_retries) + 1
                    if attempts[job.exp_id] < max_attempts:
                        logger.info(
                            "Retry scheduled exp_id=%s next_attempt=%s/%s",
                            job.exp_id,
                            attempts[job.exp_id] + 1,
                            max_attempts,
                        )
                        if args.retry_backoff_sec > 0:
                            time.sleep(float(args.retry_backoff_sec))
                        queue.append(job)
                    else:
                        failed_local[job.exp_id] = {
                            "exp_id": job.exp_id,
                            "attempts": attempts[job.exp_id],
                            "last_failed_at": datetime.now().isoformat(),
                            "spec": asdict(job),
                            "error": tb.splitlines()[-1] if tb.splitlines() else "unknown",
                            "traceback": tb,
                        }
                        if args.stop_on_error:
                            _persist_state()
                            raise RuntimeError(f"Stop on error: {job.exp_id}") from None
                _persist_state()
                logger.info(
                    "Progress: %s/%s complete, failed=%s",
                    len(done_local),
                    len(jobs),
                    len(failed_local),
                )
        else:
            queue = list(pending_jobs)
            with ProcessPoolExecutor(max_workers=max_workers) as ex:
                futs: dict[Any, JobSpec] = {}

                def _submit(job: JobSpec) -> None:
                    attempts[job.exp_id] = attempts.get(job.exp_id, 0) + 1
                    fut = ex.submit(_run_single_job, asdict(job), **worker_kwargs)
                    futs[fut] = job
                    logger.info(
                        "Dispatch exp_id=%s attempt=%s/%s",
                        job.exp_id,
                        attempts[job.exp_id],
                        int(args.max_retries) + 1,
                    )

                while queue and len(futs) < max_workers:
                    job = queue.pop(0)
                    if job.exp_id not in done_local and job.exp_id not in failed_local:
                        _submit(job)

                while futs:
                    fut = next(as_completed(list(futs.keys())))
                    job = futs.pop(fut)
                    try:
                        res = fut.result()
                        if res["exp_id"] not in done_local:
                            completed.append(res)
                            done_local.add(res["exp_id"])
                        failed_local.pop(job.exp_id, None)
                    except Exception:
                        tb = traceback.format_exc()
                        logger.error("Job failed exp_id=%s attempt=%s", job.exp_id, attempts[job.exp_id])
                        logger.error(tb)
                        max_attempts = int(args.max_retries) + 1
                        if attempts[job.exp_id] < max_attempts:
                            logger.info(
                                "Retry scheduled exp_id=%s next_attempt=%s/%s",
                                job.exp_id,
                                attempts[job.exp_id] + 1,
                                max_attempts,
                            )
                            if args.retry_backoff_sec > 0:
                                time.sleep(float(args.retry_backoff_sec))
                            queue.append(job)
                        else:
                            failed_local[job.exp_id] = {
                                "exp_id": job.exp_id,
                                "attempts": attempts[job.exp_id],
                                "last_failed_at": datetime.now().isoformat(),
                                "spec": asdict(job),
                                "error": tb.splitlines()[-1] if tb.splitlines() else "unknown",
                                "traceback": tb,
                            }
                            if args.stop_on_error:
                                _persist_state()
                                raise RuntimeError(f"Stop on error: {job.exp_id}") from None

                    while queue and len(futs) < max_workers:
                        nxt = queue.pop(0)
                        if nxt.exp_id not in done_local and nxt.exp_id not in failed_local:
                            _submit(nxt)

                    _persist_state()
                    logger.info(
                        "Progress: %s/%s complete, failed=%s, active=%s, queue=%s",
                        len(done_local),
                        len(jobs),
                        len(failed_local),
                        len(futs),
                        len(queue),
                    )

    elapsed = time.time() - start
    logger.info("All jobs finished in %.1fs (%.2f min)", elapsed, elapsed / 60.0)

    fields = [
        "exp_id",
        "study",
        "dataset",
        "loss_fn",
        "seed",
        "ood_enabled",
        "ood_percentile",
        "physics_weight",
        "noise_type",
        "noise_std",
        "mean_final_error_deg",
        "mean_improvement_pct",
        "std_final_error_deg",
        "ci_95_lower",
        "ci_95_upper",
        "n_folds",
        "path",
    ]
    rows = sorted(completed, key=lambda r: r["exp_id"])
    with open(args.output / "metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    summary = {
        "generated_at": datetime.now().isoformat(),
        "study": args.study,
        "preset": args.preset,
        "n_jobs_total": len(jobs),
        "n_jobs_completed": len(rows),
        "n_jobs_failed": max(0, len(jobs) - len(rows)),
        "params": {
            "datasets": args.datasets,
            "losses": args.losses,
            "seeds": args.seeds,
            "ood_percentiles": args.ood_percentiles,
            "lambda_values": args.lambda_values,
            "pinn_ood_values": args.pinn_ood_values,
            "noise_types": args.noise_types,
            "noise_stds": args.noise_stds,
            "noise_ood_values": args.noise_ood_values,
            "noise_scope": args.noise_scope,
            "parallel_runs": args.parallel_runs,
            "dataloader_workers": args.dataloader_workers,
            "max_retries": args.max_retries,
            "retry_backoff_sec": args.retry_backoff_sec,
            "stop_on_error": args.stop_on_error,
        },
        "group_summary": _aggregate(rows),
    }
    with open(args.output / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    lines = [
        "Rigorous Follow-up Summary",
        "=" * 72,
        f"study: {args.study}",
        f"preset: {args.preset}",
        f"output: {args.output}",
        f"jobs: {len(rows)}/{len(jobs)}",
        f"failed: {max(0, len(jobs) - len(rows))}",
        f"elapsed_min: {elapsed / 60.0:.2f}",
        "",
        "Top groups (lower final error is better):",
    ]
    top = sorted(summary["group_summary"].items(), key=lambda kv: kv[1]["mean_final_error_deg"])[:12]
    for k, v in top:
        lines.append(
            f"- {k}: mean={v['mean_final_error_deg']:.3f} "
            f"[{v['ci_95_lower']:.3f}, {v['ci_95_upper']:.3f}] (n={v['n']})"
        )
    with open(args.output / "summary.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    completed_ids = {r["exp_id"] for r in rows}
    missing = sorted(expected_ids - completed_ids)
    extras = sorted(completed_ids - expected_ids)
    with open(args.output / "allocation_audit.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "generated_at": datetime.now().isoformat(),
                "expected_total": len(expected_ids),
                "completed_total": len(completed_ids),
                "failed_total": len(missing),
                "missing_exp_ids": missing,
                "extra_exp_ids": extras,
            },
            f,
            indent=2,
        )
    with open(failed_jobs_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "generated_at": datetime.now().isoformat(),
                "n_failed": len(missing),
                "missing_exp_ids": missing,
            },
            f,
            indent=2,
        )
    logger.info("Rigorous Follow-up - COMPLETE")


if __name__ == "__main__":
    main()
