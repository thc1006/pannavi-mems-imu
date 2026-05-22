#!/usr/bin/env python3
"""Raw-input ablation study for reviewer response (RC-additional-1).

Compares 18-dim hand-crafted features (window=50) vs 7-dim raw IMU input
on EuRoC LOSO to test whether feature engineering biases results.

Uses `use_raw_features=True` in TrainConfig to switch to 7-dim raw features
(omega_meas + acc_true + temp) without windowed statistics.

Usage:
    python scripts/run_raw_input_ablation.py --data-dir data/ --outdir runs/raw_input_ablation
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
MODELS = ["mlp", "lstm", "tcn", "transformer"]

# Raw-input configs: use_raw_features=True produces 7-dim (omega+acc+temp)
# All other hyperparams match unified baseline per-model configs
RAW_CONFIGS = {
    "mlp": {
        "model_type": "mlp", "hidden": [64, 64],
        "window": 50, "seq_len": 200, "dropout": 0.2, "lr": 1e-3,
        "early_stopping_patience": 10,
        "use_raw_features": True,
    },
    "lstm": {
        "model_type": "lstm", "hidden": [64, 64], "lstm_hidden": 64, "lstm_layers": 2,
        "lstm_use_layer_norm": True, "lstm_use_residual": True, "lstm_pooling": "attention",
        "window": 50, "seq_len": 200, "dropout": 0.2, "lr": 1e-3,
        "early_stopping_patience": 15,
        "use_raw_features": True,
    },
    "tcn": {
        "model_type": "tcn", "hidden": [64, 64],
        "tcn_num_channels": [32, 64, 64, 128, 128],
        "tcn_kernel_size": 3, "tcn_pooling": "attention",
        "window": 50, "seq_len": 200, "dropout": 0.2, "lr": 1e-3,
        "early_stopping_patience": 20,
        "use_raw_features": True,
    },
    "transformer": {
        "model_type": "transformer", "hidden": [64, 64],
        "transformer_d_model": 128, "transformer_n_heads": 4,
        "transformer_n_layers": 2, "transformer_d_ff": 0,
        "transformer_max_seq_len": 1024, "transformer_use_cls_token": True,
        "window": 50, "seq_len": 200, "dropout": 0.2, "lr": 5e-4,
        "early_stopping_patience": 15,
        "use_raw_features": True,
    },
}

COMMON = {
    "epochs": 200, "val_split": 0.2, "batch_size": 4096, "smooth": 0.1,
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
    parser = argparse.ArgumentParser(description="Raw-input ablation (7-dim vs 18-dim)")
    parser.add_argument("--data-dir", type=str, default="data/")
    parser.add_argument("--outdir", type=str, default="runs/raw_input_ablation")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--models", type=str, nargs="+", default=MODELS)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)

    total = len(args.models) * len(args.seeds)
    done = 0

    datasets = load_euroc_datasets(data_dir)

    for model_name in args.models:
        raw_cfg = RAW_CONFIGS[model_name]
        for seed in args.seeds:
            exp_id = f"{model_name}_raw7_euroc_s{seed}"
            run_dir = outdir / exp_id

            if (run_dir / "cv_report.json").exists():
                logger.info(f"Skip {exp_id}: already done")
                done += 1
                continue

            if args.dry_run:
                print(f"{exp_id}: {model_name} raw_features=True seed={seed}")
                done += 1
                continue

            logger.info(f"[{done+1}/{total}] Running {exp_id}")
            t0 = time.time()

            try:
                kwargs = {**COMMON, **raw_cfg}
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
                report["ablation_type"] = "raw_input_7dim"
                report["use_raw_features"] = True
                report["seed"] = seed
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
