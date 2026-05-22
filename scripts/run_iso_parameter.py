#!/usr/bin/env python3
"""Iso-parameter ablation study for reviewer response (RC4).

Trains models at two parameter tiers (~5K and ~60K) on EuRoC LOSO
to test whether rankings change when parameter counts are controlled.

Usage:
    python scripts/run_iso_parameter.py --data-dir data/ --outdir runs/iso_parameter
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("TORCHINDUCTOR_CUDAGRAPHS", "0")

from mems_ai_calibration.cross_validation import leave_one_room_out
from mems_ai_calibration.dataset import NpzDataset
from mems_ai_calibration.training import TrainConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

SEEDS = [42, 123, 314, 2024, 31415]
EUROC_SEQS = ["V1_02", "V1_03", "V2_01", "V2_02", "V2_03"]

# ── Iso-parameter configurations ─────────────────────────────────────
# Tier 1: ~5K parameters (MLP's native scale)
ISO_CONFIGS = {
    "mlp_5k": {
        "model_type": "mlp", "hidden": [64, 64],  # 5,571 (original)
        "window": 50, "seq_len": 200, "dropout": 0.2, "lr": 1e-3,
        "early_stopping_patience": 10,
    },
    "lstm_5k": {
        "model_type": "lstm", "hidden": [64, 64], "lstm_hidden": 16, "lstm_layers": 2,
        "lstm_use_layer_norm": True, "lstm_use_residual": True, "lstm_pooling": "attention",
        "window": 50, "seq_len": 200, "dropout": 0.1, "lr": 1e-3,
        "early_stopping_patience": 15,
    },
    "tcn_5k": {
        "model_type": "tcn", "hidden": [64, 64], "tcn_num_channels": [8, 16, 16],
        "tcn_kernel_size": 3, "tcn_pooling": "attention",
        "window": 50, "seq_len": 200, "dropout": 0.2, "lr": 1e-3,
        "early_stopping_patience": 20,
    },
    # Tier 2: ~60K parameters (LSTM's native scale)
    "mlp_60k": {
        "model_type": "mlp", "hidden": [235, 235],
        "window": 50, "seq_len": 200, "dropout": 0.2, "lr": 1e-3,
        "early_stopping_patience": 10,
    },
    "lstm_60k": {
        "model_type": "lstm", "hidden": [64, 64], "lstm_hidden": 64, "lstm_layers": 2,
        "lstm_use_layer_norm": True, "lstm_use_residual": True, "lstm_pooling": "attention",
        "window": 50, "seq_len": 200, "dropout": 0.1, "lr": 1e-3,
        "early_stopping_patience": 15,
    },
    "tcn_60k": {
        "model_type": "tcn", "hidden": [64, 64], "tcn_num_channels": [32, 64, 64],
        "tcn_kernel_size": 3, "tcn_pooling": "attention",
        "window": 50, "seq_len": 200, "dropout": 0.2, "lr": 1e-3,
        "early_stopping_patience": 20,
    },
}

COMMON = {
    "epochs": 200, "val_split": 0.2, "batch_size": 256, "smooth": 0.1,
    "optimizer_type": "adamw", "weight_decay": 1e-4, "gradient_clip": 1.0,
    "use_scheduler": True, "warmup_epochs": 20, "scheduler_eta_min": 1e-6,
    "temporal_split": True,
    "shuffle_train": True, "loss_fn": "mse",
    "use_amp": True, "use_tf32": True, "matmul_precision": "high",
    "cudnn_benchmark": True,
}


def load_euroc_datasets(data_dir: Path) -> dict[str, NpzDataset]:
    d: dict[str, NpzDataset] = {}
    for seq in EUROC_SEQS:
        npz = data_dir / f"euroc_{seq}.npz"
        if not npz.exists():
            raise FileNotFoundError(f"Missing: {npz}")
        d[seq] = NpzDataset.load(str(npz))
    return d


def main():
    parser = argparse.ArgumentParser(description="Iso-parameter ablation")
    parser.add_argument("--data-dir", type=str, default="data/")
    parser.add_argument("--outdir", type=str, default="runs/iso_parameter")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--configs", type=str, nargs="+", default=list(ISO_CONFIGS.keys()))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)

    total = len(args.configs) * len(args.seeds)
    done = 0

    # Load EuRoC datasets once
    datasets = load_euroc_datasets(data_dir)

    for config_name in args.configs:
        iso_cfg = ISO_CONFIGS[config_name]
        for seed in args.seeds:
            exp_id = f"{config_name}_euroc_s{seed}"
            run_dir = outdir / exp_id

            if (run_dir / "cv_report.json").exists():
                logger.info(f"Skip {exp_id}: already done")
                done += 1
                continue

            if args.dry_run:
                print(f"{exp_id}: {iso_cfg['model_type']} seed={seed}")
                done += 1
                continue

            logger.info(f"[{done+1}/{total}] Running {exp_id}")
            t0 = time.time()

            try:
                kwargs = {**COMMON, **iso_cfg}
                kwargs["device"] = args.device
                valid_keys = {f.name for f in fields(TrainConfig)}
                cfg = TrainConfig(**{k: v for k, v in kwargs.items() if k in valid_keys})

                run_dir.mkdir(parents=True, exist_ok=True)
                cfg_path = run_dir / "train_config.json"
                cfg_path.write_text(json.dumps(asdict(cfg), indent=2, default=str))

                result = leave_one_room_out(
                    room_datasets=datasets, cfg=cfg,
                    outdir=run_dir, seed=seed,
                )

                report = result.to_dict()
                report["iso_config"] = config_name
                report["iso_seed"] = seed
                with open(run_dir / "cv_report.json", "w") as f:
                    json.dump(report, f, indent=2)

                logger.info(
                    f"Done {exp_id}: global_imp={report.get('global_improvement_pct', 'N/A'):.2f}% "
                    f"in {time.time()-t0:.0f}s"
                )

            except Exception as e:
                logger.error(f"Failed {exp_id}: {e}")
                import traceback
                traceback.print_exc()

            done += 1

    print(f"\nCompleted {done}/{total}")


if __name__ == "__main__":
    main()
