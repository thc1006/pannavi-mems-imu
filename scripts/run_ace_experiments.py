#!/usr/bin/env python3
"""ACE experiment runner — Phase 1 validation + Phase 2 sensitivity.

Usage:
    python scripts/run_ace_experiments.py --phase 1 --dataset euroc --model lstm --seed 42
    python scripts/run_ace_experiments.py --phase 1 --all
    python scripts/run_ace_experiments.py --phase 2 --sweep lqe_threshold
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

# Default experiment matrix
PHASE1_MODELS = ["mlp", "lstm", "tcn"]
PHASE1_DATASETS = ["euroc", "tumvi"]
PHASE1_SEEDS = [42, 123, 314, 2024, 31415]

# ACE ablation variants
ACE_VARIANTS = {
    "full": {},  # All ACE components enabled
    "no_lqe": {"ace_lqe_cap": 50.0},  # Fixed quality=0.5
    "no_aps": {"use_ace": True, "physics_loss": "none"},  # No physics at all
    "no_aals": {"ace_auto_loss": False},  # Use config loss, not AALS
    "no_daa": {"ace_daa_threshold": 0.0},  # Never abstain
}

# Phase 2 sensitivity sweeps
SENSITIVITY_SWEEPS = {
    "lqe_threshold": {
        "param": "ace_lqe_cap",
        "values": [20.0, 50.0, 100.0, 150.0, 200.0],
    },
    "aps_decay": {
        "param": "ace_quality_threshold_high",
        "values": [0.5, 0.6, 0.7, 0.8, 0.9],
    },
    "daa_threshold": {
        "param": "ace_daa_threshold",
        "values": [0.1, 0.2, 0.3, 0.4, 0.5],
    },
}

CONFIG_MAP = {
    ("mlp", "euroc"): "configs/euroc_mlp.yaml",
    ("lstm", "euroc"): "configs/euroc_lstm.yaml",
    ("tcn", "euroc"): "configs/euroc_tcn.yaml",
    ("mlp", "tumvi"): "configs/tumvi_mlp_gtsam.yaml",
    ("lstm", "tumvi"): "configs/tumvi_lstm_gtsam.yaml",
    ("tcn", "tumvi"): "configs/tumvi_tcn_gtsam.yaml",
}

DATASET_SCRIPT_MAP = {
    "euroc": "scripts/run_euroc_loso.py",
    "tumvi": "scripts/run_tumvi_loso.py",
}


def _timestamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%d_%H%M%S")


def build_ace_overrides(variant: str, extra: dict | None = None) -> dict:
    """Build ACE config overrides for a given variant."""
    base = {
        "use_ace": True,
        "ace_auto_loss": True,
        "ace_physics_weight_max": 0.1,
        "ace_quality_threshold_high": 0.7,
        "ace_quality_threshold_low": 0.3,
        "ace_aals_quality_threshold": 0.5,
        "ace_daa_threshold": 0.3,
        "ace_daa_scale": 0.01,
        "ace_daa_center": 0.05,
        "ace_daa_soft": True,
        "ace_lqe_cap": 100.0,
    }
    if variant in ACE_VARIANTS:
        base.update(ACE_VARIANTS[variant])
    if extra:
        base.update(extra)
    return base


def build_command(
    model: str,
    dataset: str,
    seed: int,
    outdir: str,
    ace_overrides: dict,
) -> list[str]:
    """Build the command line for a single experiment."""
    base_config = CONFIG_MAP.get((model, dataset))
    script = DATASET_SCRIPT_MAP.get(dataset)
    if not base_config or not script:
        raise ValueError(f"Unknown model/dataset: {model}/{dataset}")

    cmd = [
        sys.executable, script,
        "--config", base_config,
        "--outdir", outdir,
        "--seed", str(seed),
    ]

    # Pass ACE overrides as --override key=value
    for k, v in ace_overrides.items():
        if isinstance(v, bool):
            cmd.extend(["--override", f"{k}={'true' if v else 'false'}"])
        else:
            cmd.extend(["--override", f"{k}={v}"])

    return cmd


def run_phase1(args):
    """Run Phase 1: ACE full + 4 ablations × models × datasets × seeds."""
    models = [args.model] if args.model else PHASE1_MODELS
    datasets = [args.dataset] if args.dataset else PHASE1_DATASETS
    seeds = [args.seed] if args.seed else PHASE1_SEEDS

    experiments = []
    for variant in ACE_VARIANTS:
        for model, dataset, seed in itertools.product(models, datasets, seeds):
            ts = _timestamp()
            outdir = f"runs/ace_{variant}_{model}_{dataset}_s{seed}_{ts}"
            overrides = build_ace_overrides(variant)
            experiments.append({
                "variant": variant,
                "model": model,
                "dataset": dataset,
                "seed": seed,
                "outdir": outdir,
                "overrides": overrides,
            })

    print(f"Phase 1: {len(experiments)} experiments queued")
    manifest_path = Path(f"runs/ace_phase1_manifest_{_timestamp()}.json")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w") as f:
        json.dump(experiments, f, indent=2, default=str)
    print(f"Manifest: {manifest_path}")

    if args.dry_run:
        for e in experiments:
            cmd = build_command(e["model"], e["dataset"], e["seed"],
                                e["outdir"], e["overrides"])
            print(" ".join(cmd))
        return

    for i, e in enumerate(experiments):
        print(f"\n[{i+1}/{len(experiments)}] {e['variant']} {e['model']} {e['dataset']} seed={e['seed']}")
        cmd = build_command(e["model"], e["dataset"], e["seed"],
                            e["outdir"], e["overrides"])
        print(f"  CMD: {' '.join(cmd[:6])}...")
        result = subprocess.run(cmd, capture_output=False)
        if result.returncode != 0:
            print(f"  FAILED (rc={result.returncode})")
        else:
            print(f"  OK → {e['outdir']}")


def run_phase2(args):
    """Run Phase 2: sensitivity sweeps."""
    sweep_name = args.sweep
    if sweep_name not in SENSITIVITY_SWEEPS:
        print(f"Unknown sweep: {sweep_name}. Choose from: {list(SENSITIVITY_SWEEPS)}")
        return

    sweep = SENSITIVITY_SWEEPS[sweep_name]
    param = sweep["param"]
    values = sweep["values"]
    model = args.model or "lstm"
    dataset = args.dataset or "euroc"
    seeds = [args.seed] if args.seed else [42, 123, 314]

    experiments = []
    for val, seed in itertools.product(values, seeds):
        ts = _timestamp()
        outdir = f"runs/ace_sweep_{sweep_name}_{val}_{model}_{dataset}_s{seed}_{ts}"
        overrides = build_ace_overrides("full", {param: val})
        experiments.append({
            "sweep": sweep_name,
            "param": param,
            "value": val,
            "model": model,
            "dataset": dataset,
            "seed": seed,
            "outdir": outdir,
            "overrides": overrides,
        })

    print(f"Phase 2 sweep '{sweep_name}': {len(experiments)} experiments")

    if args.dry_run:
        for e in experiments:
            print(f"  {param}={e['value']} seed={e['seed']}")
        return

    for i, e in enumerate(experiments):
        print(f"\n[{i+1}/{len(experiments)}] {param}={e['value']} seed={e['seed']}")
        cmd = build_command(e["model"], e["dataset"], e["seed"],
                            e["outdir"], e["overrides"])
        result = subprocess.run(cmd, capture_output=False)
        if result.returncode != 0:
            print(f"  FAILED")


def main():
    parser = argparse.ArgumentParser(description="ACE experiment runner")
    parser.add_argument("--phase", type=int, required=True, choices=[1, 2])
    parser.add_argument("--model", type=str, choices=PHASE1_MODELS)
    parser.add_argument("--dataset", type=str, choices=PHASE1_DATASETS)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--sweep", type=str, help="Phase 2 sweep name")
    parser.add_argument("--dry-run", action="store_true", help="Print commands only")
    parser.add_argument("--all", action="store_true", help="Run full matrix")

    args = parser.parse_args()
    if args.phase == 1:
        run_phase1(args)
    elif args.phase == 2:
        if not args.sweep:
            parser.error("Phase 2 requires --sweep")
        run_phase2(args)


if __name__ == "__main__":
    main()
