#!/usr/bin/env python3
"""Exhaustive experiment inventory — single source of truth.

Scans ALL cv_report.json under supplementary/, extracts metadata into a
uniform schema, SHA256 deduplicates, and outputs:
  supplementary/INVENTORY.csv          — one row per unique experiment
  supplementary/INVENTORY_SUMMARY.txt  — human-readable summary
  supplementary/INVENTORY_DUPLICATES.csv — duplicate files (same SHA256)

Usage:
    python scripts/inventory_all_experiments.py [--root supplementary]
"""

import argparse
import csv
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_metadata(data: dict, rel_path: str, source_dir: str) -> dict:
    """Extract uniform metadata from any cv_report.json schema."""
    meta = {
        "source_dir": source_dir,
        "rel_path": rel_path,
        "model_type": None,
        "dataset": None,
        "seed": None,
        "loss_fn": None,
        "ood_enabled": None,
        "physics_loss": None,
        "pinn_lambda": None,
        "temporal_split": None,
        "shuffle": None,
        "batch_size": None,
        "gpu": None,
        "label_type": None,
        "smooth_weight": None,
        "n_folds": None,
        "global_improvement_pct": None,
        "mean_improvement_pct": None,
        "mean_final_error_deg": None,
        "mean_baseline_final_deg": None,
        "std_improvement_pct": None,
        "ci_95_lower": None,
        "ci_95_upper": None,
    }

    # Direct top-level fields (all schemas)
    meta["model_type"] = data.get("model_type")
    meta["n_folds"] = data.get("n_folds")
    meta["global_improvement_pct"] = data.get("global_improvement_pct")
    meta["mean_improvement_pct"] = data.get("mean_improvement_pct")
    meta["mean_final_error_deg"] = data.get("mean_final_error_deg")
    meta["mean_baseline_final_deg"] = data.get("mean_baseline_final_deg")
    meta["std_improvement_pct"] = data.get("std_improvement_pct")
    meta["ci_95_lower"] = data.get("ci_95_bootstrap_lower", data.get("ci_95_lower"))
    meta["ci_95_upper"] = data.get("ci_95_bootstrap_upper", data.get("ci_95_upper"))

    # --- Schema 1: unified_baseline (unified_* prefix) ---
    if "unified_model" in data:
        meta["model_type"] = data.get("unified_model", meta["model_type"])
        meta["dataset"] = data.get("unified_dataset")
        meta["seed"] = data.get("unified_seed")
        meta["gpu"] = data.get("unified_gpu")
        meta["temporal_split"] = data.get("unified_temporal_split")
        meta["batch_size"] = data.get("unified_batch_size")
        meta["label_type"] = data.get("unified_label_type")
        meta["shuffle"] = data.get("unified_shuffle_train")
        meta["loss_fn"] = "mse"  # unified baseline always MSE
        meta["ood_enabled"] = False
        meta["physics_loss"] = "none"
        return meta

    # --- Schema 2: pinn_confirmatory (pinn_* prefix) ---
    if "pinn_model" in data:
        meta["model_type"] = data.get("pinn_model", meta["model_type"])
        meta["dataset"] = data.get("pinn_dataset")
        meta["seed"] = data.get("pinn_seed")
        meta["pinn_lambda"] = data.get("pinn_lambda")
        meta["shuffle"] = data.get("pinn_shuffle")
        meta["smooth_weight"] = data.get("pinn_smooth_weight")
        # Infer from source_dir
        if "nano5" in source_dir:
            meta["gpu"] = "nano5"
        elif "5090" in source_dir or "confirmatory" in source_dir:
            meta["gpu"] = "5090"
        meta["loss_fn"] = "mse"
        meta["ood_enabled"] = False
        meta["physics_loss"] = "pinn" if meta["pinn_lambda"] and meta["pinn_lambda"] > 0 else "none"
        meta["temporal_split"] = True
        return meta

    # --- Schema 3: config dict (legacy/studies) ---
    cfg = data.get("config", {})
    train_cfg = cfg.get("train_cfg") or cfg.get("train", {})

    # Dataset
    meta["dataset"] = cfg.get("dataset_name")
    if not meta["dataset"]:
        # Infer from n_folds
        nf = meta["n_folds"]
        if nf == 5:
            meta["dataset"] = "euroc"
        elif nf == 6:
            meta["dataset"] = "tumvi"

    # Seed
    meta["seed"] = cfg.get("seed")
    if not meta["seed"] and isinstance(train_cfg, dict):
        meta["seed"] = train_cfg.get("seed")

    # Loss
    meta["loss_fn"] = cfg.get("loss_fn")
    if not meta["loss_fn"] and isinstance(train_cfg, dict):
        meta["loss_fn"] = train_cfg.get("loss_fn")

    # OOD
    meta["ood_enabled"] = cfg.get("ood_enabled")
    if meta["ood_enabled"] is None and isinstance(train_cfg, dict):
        meta["ood_enabled"] = train_cfg.get("enable_ood_gate")

    # Physics
    pw = cfg.get("physics_weight", 0)
    if isinstance(train_cfg, dict):
        pl = train_cfg.get("physics_loss", "none")
        pw2 = train_cfg.get("physics_loss_weight", 0)
        meta["physics_loss"] = pl if pl != "none" else ("pinn" if (pw or pw2) else "none")
        meta["pinn_lambda"] = pw or pw2 or None
    else:
        meta["physics_loss"] = "pinn" if pw else "none"
        meta["pinn_lambda"] = pw if pw else None

    # Temporal split
    if isinstance(train_cfg, dict):
        meta["temporal_split"] = train_cfg.get("temporal_split")

    # Batch size
    if isinstance(train_cfg, dict):
        meta["batch_size"] = train_cfg.get("batch_size")

    # Model type (config may override)
    if not meta["model_type"] and isinstance(cfg, dict):
        meta["model_type"] = cfg.get("model_type")
    if not meta["model_type"] and isinstance(train_cfg, dict):
        meta["model_type"] = train_cfg.get("model_type")

    # GPU from directory name or infer
    for gpu_name in ["5090", "nano5", "3090", "4080", "4081", "a6000", "5080"]:
        if gpu_name in source_dir or gpu_name in rel_path:
            meta["gpu"] = gpu_name
            break

    # Noise info (studyC)
    if cfg.get("noise_type") and cfg["noise_type"] != "none":
        meta["label_type"] = f"noise_{cfg['noise_type']}_{cfg.get('noise_std', 0)}"

    # Smooth weight
    if isinstance(train_cfg, dict):
        meta["smooth_weight"] = train_cfg.get("pinn_smooth_weight") or train_cfg.get("smooth")

    return meta


def extract_per_fold(data: dict) -> list:
    """Extract per-fold results."""
    folds = data.get("folds", [])
    results = []
    for fold in folds:
        results.append({
            "fold_name": fold.get("test_sequences", fold.get("fold_id", "?")),
            "baseline_deg": fold.get("baseline_final_deg"),
            "corrected_deg": fold.get("final_error_deg"),
            "improvement_pct": fold.get("improvement_pct"),
        })
    return results


def main():
    parser = argparse.ArgumentParser(description="Exhaustive experiment inventory")
    parser.add_argument("--root", default="supplementary", help="Root directory to scan")
    parser.add_argument("--output-dir", default="supplementary", help="Output directory for CSV/TXT")
    args = parser.parse_args()

    root = Path(args.root)
    out_dir = Path(args.output_dir)

    # Find all cv_report.json
    all_files = sorted(root.rglob("cv_report.json"))
    print(f"Found {len(all_files)} cv_report.json files")

    # SHA256 dedup
    sha_to_files = defaultdict(list)
    file_sha = {}
    for f in all_files:
        sha = sha256_file(str(f))
        sha_to_files[sha].append(str(f))
        file_sha[str(f)] = sha

    unique_shas = sorted(sha_to_files.keys())
    n_unique = len(unique_shas)
    n_dup = len(all_files) - n_unique
    print(f"Unique experiments (by SHA256): {n_unique}")
    print(f"Duplicates: {n_dup}")

    # Process unique experiments
    rows = []
    errors = []
    for sha in unique_shas:
        # Pick the first file for this SHA
        fpath = sha_to_files[sha][0]
        rel = os.path.relpath(fpath, str(root))
        parts = rel.split(os.sep)
        source_dir = parts[0] if len(parts) > 1 else "root"

        try:
            with open(fpath) as fh:
                data = json.load(fh)
            meta = extract_metadata(data, rel, source_dir)
            meta["sha256"] = sha
            meta["n_duplicates"] = len(sha_to_files[sha])
            rows.append(meta)
        except Exception as e:
            errors.append((fpath, str(e)))

    # Sort by source_dir, model, dataset, seed
    rows.sort(key=lambda r: (
        r["source_dir"] or "",
        r["model_type"] or "",
        r["dataset"] or "",
        str(r["seed"] or ""),
    ))

    # Write INVENTORY.csv
    csv_path = out_dir / "INVENTORY.csv"
    fieldnames = [
        "sha256", "source_dir", "rel_path", "model_type", "dataset", "seed",
        "loss_fn", "ood_enabled", "physics_loss", "pinn_lambda",
        "temporal_split", "shuffle", "batch_size", "gpu", "label_type",
        "smooth_weight", "n_folds", "global_improvement_pct",
        "mean_improvement_pct", "mean_final_error_deg",
        "mean_baseline_final_deg", "std_improvement_pct",
        "ci_95_lower", "ci_95_upper", "n_duplicates",
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fieldnames})
    print(f"Wrote {csv_path} ({len(rows)} rows)")

    # Write INVENTORY_DUPLICATES.csv
    dup_path = out_dir / "INVENTORY_DUPLICATES.csv"
    with open(dup_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sha256", "n_copies", "files"])
        for sha in sorted(sha_to_files.keys()):
            files = sha_to_files[sha]
            if len(files) > 1:
                writer.writerow([sha, len(files), " | ".join(files)])
    dup_count = sum(1 for v in sha_to_files.values() if len(v) > 1)
    print(f"Wrote {dup_path} ({dup_count} duplicate groups)")

    # Generate summary
    summary_lines = []
    summary_lines.append("=" * 70)
    summary_lines.append("EXPERIMENT INVENTORY SUMMARY")
    summary_lines.append(f"Generated from: {root}")
    summary_lines.append(f"Total cv_report.json files: {len(all_files)}")
    summary_lines.append(f"Unique experiments (SHA256): {n_unique}")
    summary_lines.append(f"Duplicates: {n_dup}")
    summary_lines.append(f"Parse errors: {len(errors)}")
    summary_lines.append("=" * 70)

    # By source directory
    summary_lines.append("\n--- By Source Directory ---")
    src_counts = Counter(r["source_dir"] for r in rows)
    for src, cnt in src_counts.most_common():
        summary_lines.append(f"  {src:40s} {cnt:5d}")
    summary_lines.append(f"  {'TOTAL':40s} {len(rows):5d}")

    # By model
    summary_lines.append("\n--- By Model ---")
    model_counts = Counter(r["model_type"] for r in rows)
    for m, c in model_counts.most_common():
        summary_lines.append(f"  {str(m):20s} {c:5d}")

    # By dataset
    summary_lines.append("\n--- By Dataset ---")
    ds_counts = Counter(r["dataset"] for r in rows)
    for d, c in ds_counts.most_common():
        summary_lines.append(f"  {str(d):20s} {c:5d}")

    # By loss function
    summary_lines.append("\n--- By Loss Function ---")
    loss_counts = Counter(r["loss_fn"] for r in rows)
    for l, c in loss_counts.most_common():
        summary_lines.append(f"  {str(l):20s} {c:5d}")

    # By GPU
    summary_lines.append("\n--- By GPU ---")
    gpu_counts = Counter(r["gpu"] for r in rows)
    for g, c in gpu_counts.most_common():
        summary_lines.append(f"  {str(g):20s} {c:5d}")

    # By physics loss
    summary_lines.append("\n--- By Physics Loss ---")
    phys_counts = Counter(r["physics_loss"] for r in rows)
    for p, c in phys_counts.most_common():
        summary_lines.append(f"  {str(p):20s} {c:5d}")

    # By OOD
    summary_lines.append("\n--- By OOD ---")
    ood_counts = Counter(r["ood_enabled"] for r in rows)
    for o, c in ood_counts.most_common():
        summary_lines.append(f"  {str(o):20s} {c:5d}")

    # By temporal split
    summary_lines.append("\n--- By Temporal Split ---")
    ts_counts = Counter(r["temporal_split"] for r in rows)
    for t, c in ts_counts.most_common():
        summary_lines.append(f"  {str(t):20s} {c:5d}")

    # Cross-tabulation: model × dataset
    summary_lines.append("\n--- Model × Dataset ---")
    md_counts = Counter((r["model_type"], r["dataset"]) for r in rows)
    for (m, d), c in sorted(md_counts.items(), key=lambda x: (-x[1], str(x[0]))):
        summary_lines.append(f"  {str(m):12s} × {str(d):12s} {c:5d}")

    # Paper-critical subsets
    summary_lines.append("\n--- Paper-Critical Subsets ---")

    # Table II: unified baseline (MSE, no OOD, no PINN, ts=True, 5090 + nano5)
    ub_rows = [r for r in rows if r["source_dir"] in ("unified_baseline_5090", "unified_baseline_nano5")]
    summary_lines.append(f"  Unified Baseline (Table II source):     {len(ub_rows)}")

    ub_5090 = [r for r in ub_rows if r["gpu"] == "5090"]
    ub_nano5 = [r for r in ub_rows if r["gpu"] == "nano5"]
    summary_lines.append(f"    5090: {len(ub_5090)}, NANO5: {len(ub_nano5)}")

    # PINN confirmatory
    pinn_rows = [r for r in rows if "pinn" in (r["source_dir"] or "").lower() and "confirmatory" in (r["source_dir"] or "")]
    summary_lines.append(f"  PINN Confirmatory (Table V source):     {len(pinn_rows)}")

    # OOD sweep
    ood_rows = [r for r in rows if r["source_dir"] == "ood_sweep"]
    summary_lines.append(f"  OOD Sweep (Table IV source):            {len(ood_rows)}")

    # Huber delta sweep
    huber_rows = [r for r in rows if r["source_dir"] == "huber_delta_sweep"]
    summary_lines.append(f"  Huber Delta Sweep (Table VI source):    {len(huber_rows)}")

    # Transformer benchmark
    trans_rows = [r for r in rows if r["source_dir"] == "transformer_benchmark"]
    summary_lines.append(f"  Transformer Benchmark (Table VII src):  {len(trans_rows)}")

    # Errors
    if errors:
        summary_lines.append("\n--- Parse Errors ---")
        for fpath, err in errors:
            summary_lines.append(f"  {fpath}: {err}")

    summary_text = "\n".join(summary_lines)
    summary_path = out_dir / "INVENTORY_SUMMARY.txt"
    with open(summary_path, "w") as f:
        f.write(summary_text)
    print(f"Wrote {summary_path}")
    print()
    print(summary_text)


if __name__ == "__main__":
    main()
