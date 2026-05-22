#!/usr/bin/env python3
"""EuRoC label corruption ablation with parallel execution."""
from __future__ import annotations
import argparse, gc, json, multiprocessing, os, resource, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import numpy as np

def _raise_fd_limit(target=65536):
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    new_soft = min(target, hard) if hard > 0 else target
    if soft < new_soft:
        try: resource.setrlimit(resource.RLIMIT_NOFILE, (new_soft, hard))
        except: pass
_raise_fd_limit()
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("TORCHINDUCTOR_CUDAGRAPHS", "0")

from mems_ai_calibration.dataset import NpzDataset
from mems_ai_calibration.cross_validation import leave_one_room_out
from mems_ai_calibration.training import TrainConfig

EUROC_SEQS = ["V1_02", "V1_03", "V2_01", "V2_02", "V2_03"]
MODELS = ["lstm", "tcn"]
SEEDS = [42, 256, 512, 777, 1234]

MODEL_CFGS = {
    "lstm": dict(model_type="lstm", lstm_hidden=64, lstm_layers=2,
                 lstm_use_layer_norm=True, lstm_use_residual=True,
                 lstm_pooling="attention", hidden=[64,64], window=50,
                 seq_len=200, dropout=0.2, lr=1e-3, epochs=200,
                 early_stopping_patience=15),
    "tcn": dict(model_type="tcn", tcn_num_channels=[32,64,64,128,128],
                tcn_kernel_size=3, tcn_pooling="attention", hidden=[64,64],
                window=50, seq_len=200, dropout=0.2, lr=1e-3, epochs=200,
                early_stopping_patience=20),
}

def _run_one(spec, data_dir, output_root, batch_size):
    model, sigma, seed = spec["model"], spec["sigma"], spec["seed"]
    exp_id = f"{model}_euroc_sigma{sigma}_s{seed}"
    outdir = Path(output_root) / exp_id
    report_path = outdir / "cv_report.json"
    if report_path.exists():
        try:
            r = json.loads(report_path.read_text())
            if not r.get("_placeholder"):
                return {"exp_id": exp_id, "status": "skipped", "imp": r.get("global_improvement_pct")}
        except: pass

    t0 = time.time()
    try:
        rng = np.random.RandomState(seed + int(sigma * 1000))
        datasets = {}
        for seq in EUROC_SEQS:
            ds = NpzDataset.load(f"{data_dir}/euroc_{seq}.npz")
            if sigma > 0:
                ds = NpzDataset(t=ds.t, omega_true=ds.omega_true, omega_meas=ds.omega_meas,
                               acc_true=ds.acc_true, temp=ds.temp, quat_true=ds.quat_true,
                               bias_true=ds.bias_true + rng.randn(*ds.bias_true.shape) * sigma)
            datasets[seq] = ds

        cfg = TrainConfig(**{**MODEL_CFGS[model],
            "batch_size": batch_size, "val_split": 0.2, "device": "auto",
            "smooth": 0.0, "label_denoise": "none", "temporal_split": True,
            "loss_fn": "mse", "num_workers": 2, "pin_memory": True,
            "use_tf32": True, "cudnn_benchmark": True, "use_amp": True,
            "oom_retry": True, "min_batch_size": 64,
            "optimizer_type": "adamw", "weight_decay": 1e-4,
            "gradient_clip": 1.0, "use_scheduler": True,
            "warmup_epochs": 20, "scheduler_eta_min": 1e-6})

        outdir.mkdir(parents=True, exist_ok=True)
        result = leave_one_room_out(datasets, cfg, outdir, seed=seed)
        report = result.to_dict()
        report["corruption_sigma"] = sigma
        report_path.write_text(json.dumps(report, indent=2, default=str))
        elapsed = time.time() - t0
        print(f"  DONE {exp_id}: {result.global_improvement_pct:.2f}% ({elapsed:.0f}s)")
        return {"exp_id": exp_id, "status": "success", "imp": result.global_improvement_pct, "elapsed": elapsed}
    except Exception as e:
        print(f"  FAIL {exp_id}: {e}")
        return {"exp_id": exp_id, "status": "failed", "error": str(e)}
    finally:
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available(): torch.cuda.empty_cache()
        except: pass

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sigmas", required=True, help="Comma-separated sigma values")
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--output-dir", default="runs/label_corruption_ablation")
    args = ap.parse_args()

    sigmas = [float(s) for s in args.sigmas.split(",")]
    jobs = [{"model": m, "sigma": s, "seed": sd}
            for m in MODELS for s in sigmas for sd in SEEDS]

    # Skip completed
    pending = []
    for j in jobs:
        exp_id = f"{j['model']}_euroc_sigma{j['sigma']}_s{j['seed']}"
        rp = Path(args.output_dir) / exp_id / "cv_report.json"
        if rp.exists():
            try:
                if not json.loads(rp.read_text()).get("_placeholder"):
                    continue
            except: pass
        pending.append(j)

    print(f"=== Label Corruption Ablation ===")
    print(f"Total: {len(jobs)} | Pending: {len(pending)} | Parallel: {args.parallel}")
    print(f"Sigmas: {sigmas} | Batch: {args.batch_size}")

    if not pending:
        print("All done!"); return

    results = []
    t_start = time.time()
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.parallel, mp_context=ctx) as pool:
        futs = {pool.submit(_run_one, j, str(Path(args.data_dir).resolve()),
                           str(Path(args.output_dir).resolve()), args.batch_size): j for j in pending}
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            done = len(results)
            print(f"[{done}/{len(pending)}] {res['status']}: {res['exp_id']}")

    elapsed = time.time() - t_start
    print(f"\nDone: {len(results)} in {elapsed:.0f}s ({elapsed/60:.1f}min)")
    summary = Path(args.output_dir) / f"summary_{datetime.now():%Y%m%d_%H%M%S}.json"
    summary.write_text(json.dumps(results, indent=2, default=str))

if __name__ == "__main__":
    main()
