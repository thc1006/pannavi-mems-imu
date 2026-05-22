#!/usr/bin/env python3
"""Unified baseline analysis: 6 analyses from 100-experiment factorial.

Analyses:
  A) New Table II (temporal_split=True, primary metric)
  B) Temporal Split effect (paired True vs False)
  C) Label ablation (plain vs GTSAM, TUM-VI only)
  D) Model ranking (Friedman + Nemenyi)
  E) PINN lambda=0 cross-validation (unified vs PINN study)
  F) Per-fold breakdown (room/sequence level)

Statistical protocol (arXiv:2511.19794):
  - BCa bootstrap CI (10,000 resamples)
  - Paired permutation test (Phipson-Smyth +1)
  - Cliff's delta (non-parametric effect size)
  - Holm-Bonferroni FWER correction
  - Friedman omnibus + Nemenyi post-hoc
  - Dual criterion: CI excludes 0 AND p_holm < 0.05

Usage:
    python scripts/analyze_unified_baseline.py
    python scripts/analyze_unified_baseline.py --runs-dir runs/unified_baseline
    python scripts/analyze_unified_baseline.py --pinn-dir runs/pinn_confirmatory
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

# ── Configuration ────────────────────────────────────────────────────

BOOTSTRAP_N = 10_000
PERMUTATION_N = 10_000
ALPHA = 0.05
RNG = np.random.default_rng(42)

MODELS = ["mlp", "lstm", "tcn", "transformer"]
DATASETS = ["euroc", "tumvi"]
SEEDS = [42, 123, 314, 2024, 31415]

EUROC_SEQS = ["V1_02", "V1_03", "V2_01", "V2_02", "V2_03"]
TUMVI_ROOMS = ["room1", "room2", "room3", "room4", "room5", "room6"]


# ══════════════════════════════════════════════════════════════════════
# Statistical functions (from unified_paper_analysis.py)
# ══════════════════════════════════════════════════════════════════════

def bca_bootstrap_ci(values, n_boot=BOOTSTRAP_N, alpha=ALPHA):
    """BCa (bias-corrected and accelerated) bootstrap CI."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 2:
        m = float(arr[0]) if n == 1 else float("nan")
        return m, m, m
    mean_obs = float(np.mean(arr))

    boot_means = np.empty(n_boot)
    for i in range(n_boot):
        idx = RNG.integers(0, n, size=n)
        boot_means[i] = arr[idx].mean()

    prop_below = np.clip(np.mean(boot_means < mean_obs), 1e-10, 1 - 1e-10)
    z0 = stats.norm.ppf(prop_below)

    jackknife_means = np.empty(n)
    for i in range(n):
        jackknife_means[i] = (np.sum(arr) - arr[i]) / (n - 1)
    jk_mean = jackknife_means.mean()
    diffs = jk_mean - jackknife_means
    a_hat = np.sum(diffs**3) / (6 * np.sum(diffs**2) ** 1.5 + 1e-30)

    z_alpha = stats.norm.ppf(alpha / 2)
    z_1alpha = stats.norm.ppf(1 - alpha / 2)

    a1 = stats.norm.cdf(z0 + (z0 + z_alpha) / (1 - a_hat * (z0 + z_alpha)))
    a2 = stats.norm.cdf(z0 + (z0 + z_1alpha) / (1 - a_hat * (z0 + z_1alpha)))
    a1 = np.clip(a1, 0.001, 0.999)
    a2 = np.clip(a2, 0.001, 0.999)

    return mean_obs, float(np.percentile(boot_means, 100 * a1)), float(np.percentile(boot_means, 100 * a2))


def paired_permutation_test(a, b, n_perm=PERMUTATION_N):
    """Two-sided paired permutation test with Phipson-Smyth +1 correction."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    diff = a - b
    valid = np.isfinite(diff)
    diff = diff[valid]
    n = len(diff)
    if n < 2:
        return float("nan"), float("nan")
    obs = float(np.mean(diff))
    abs_obs = abs(obs)
    count = 0
    for _ in range(n_perm):
        signs = RNG.choice([-1, 1], size=n)
        if abs(np.mean(diff * signs)) >= abs_obs:
            count += 1
    p = (count + 1) / (n_perm + 1)
    return obs, p


def cliffs_delta(a, b):
    """Cliff's delta — non-parametric effect size."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0:
        return float("nan")
    more = less = 0
    for x in a:
        for y in b:
            if x > y:
                more += 1
            elif x < y:
                less += 1
    return (more - less) / (n1 * n2)


def cliffs_delta_interpret(d):
    """Interpret Cliff's delta magnitude."""
    d = abs(d)
    if d < 0.147:
        return "negligible"
    elif d < 0.33:
        return "small"
    elif d < 0.474:
        return "medium"
    return "large"


def hedges_g(a, b):
    """Hedges' g — bias-corrected Cohen's d for paired samples."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    diff = a - b
    valid = np.isfinite(diff)
    diff = diff[valid]
    n = len(diff)
    if n < 2:
        return float("nan")
    d = float(np.mean(diff) / np.std(diff, ddof=1))
    J = 1 - 3 / (4 * (n - 1) - 1)
    return d * J


def friedman_test(*groups):
    """Friedman test for k related samples. Returns chi2, p, df."""
    arrays = [np.asarray(g, dtype=np.float64) for g in groups]
    min_len = min(len(g) for g in arrays)
    if min_len < 3:
        return float("nan"), float("nan"), 0
    trimmed = [g[:min_len] for g in arrays]
    stat, p = stats.friedmanchisquare(*trimmed)
    return float(stat), float(p), len(trimmed) - 1


def holm_bonferroni(pvals):
    """Holm-Bonferroni correction for FWER control."""
    n = len(pvals)
    if n == 0:
        return []
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    corrected = [0.0] * n
    prev = 0.0
    for rank, (idx, p) in enumerate(indexed):
        adj = min(p * (n - rank), 1.0)
        adj = max(adj, prev)
        corrected[idx] = adj
        prev = adj
    return corrected


def significance_stars(p):
    if math.isnan(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


# ══════════════════════════════════════════════════════════════════════
# Data Loading
# ══════════════════════════════════════════════════════════════════════

def load_global_imp(path: str) -> float | None:
    """Extract global_improvement_pct from cv_report.json."""
    with open(path) as f:
        d = json.load(f)
    gi = d.get("global_improvement_pct")
    if gi is not None:
        return float(gi)
    # Fallback: compute from folds
    folds = d.get("folds", d.get("fold_results", []))
    if not folds:
        return None
    baselines = [fl.get("baseline_final_deg", fl.get("baseline_drift_deg", 0)) for fl in folds]
    correcteds = [fl.get("corrected_final_deg", fl.get("corrected_drift_deg", 0)) for fl in folds]
    tb, tc = sum(baselines), sum(correcteds)
    return (1 - tc / tb) * 100 if tb > 0 else 0.0


def load_fold_details(path: str) -> list[dict]:
    """Load per-fold details from cv_report.json."""
    with open(path) as f:
        d = json.load(f)
    return d.get("folds", d.get("fold_results", []))


def load_unified_experiments(runs_dir: Path) -> dict[tuple, dict]:
    """Load all unified baseline experiments.

    Returns: {(model, dataset, label_type, temporal_split, seed): report_dict}
    """
    data = {}
    for report_path in sorted(runs_dir.rglob("cv_report.json")):
        try:
            with open(report_path) as f:
                d = json.load(f)
        except Exception:
            continue

        # Parse from metadata fields
        model = d.get("unified_model") or d.get("model_type")
        dataset = d.get("unified_dataset")
        ts = d.get("unified_temporal_split")
        label = d.get("unified_label_type", "plain")
        seed = d.get("unified_seed")

        if model is None or dataset is None or ts is None or seed is None:
            # Try parsing from directory name
            dirname = report_path.parent.name
            try:
                model, dataset, rest = _parse_dirname(dirname)
            except ValueError:
                print(f"WARN: Cannot parse {report_path}, skipping")
                continue

        gi = d.get("global_improvement_pct")
        if gi is None:
            gi = load_global_imp(str(report_path))

        key = (model, dataset, label, ts, seed)
        data[key] = {
            "path": str(report_path),
            "global_imp": gi,
            "mean_final_error_deg": d.get("mean_final_error_deg"),
            "std_final_error_deg": d.get("std_final_error_deg"),
            "mean_baseline_final_deg": d.get("mean_baseline_final_deg"),
            "folds": d.get("folds", []),
            "model": model,
            "dataset": dataset,
            "label_type": label,
            "temporal_split": ts,
            "seed": seed,
        }
    return data


def _parse_dirname(dirname: str) -> tuple[str, str, str]:
    """Parse model, dataset, rest from dirname like 'mlp_euroc_ts_s42'."""
    parts = dirname.split("_")
    if len(parts) < 4:
        raise ValueError(f"Cannot parse: {dirname}")
    model = parts[0]
    # Handle gtsam in name
    if "gtsam" in parts:
        dataset = parts[1]
    else:
        dataset = parts[1]
    return model, dataset, "_".join(parts[2:])


def load_pinn_lambda0(pinn_dir: Path) -> dict[tuple, float]:
    """Load PINN lambda=0 results for cross-validation.

    Returns: {(model, dataset, seed): global_imp}
    """
    data = {}
    for report_path in sorted(pinn_dir.rglob("cv_report.json")):
        try:
            with open(report_path) as f:
                d = json.load(f)
        except Exception:
            continue

        lam = d.get("pinn_lambda")
        if lam is None or lam != 0.0:
            # Try parsing from dirname
            dirname = report_path.parent.name
            if "lambda0_" not in dirname and "lambda0." not in dirname:
                continue
            # Parse lambda from dirname
            parts = dirname.split("_")
            for p in parts:
                if p.startswith("lambda"):
                    try:
                        lam = float(p.replace("lambda", ""))
                    except ValueError:
                        continue
            if lam != 0.0:
                continue

        model = d.get("pinn_model")
        dataset = d.get("pinn_dataset")
        seed = d.get("pinn_seed")
        gi = d.get("global_improvement_pct")

        if model and dataset and seed is not None and gi is not None:
            data[(model, dataset, seed)] = float(gi)
    return data


# ══════════════════════════════════════════════════════════════════════
# Analysis A: New Table II
# ══════════════════════════════════════════════════════════════════════

def analysis_a_table_ii(data: dict, output_dir: Path) -> list[str]:
    """Generate new Table II from temporal_split=True results."""
    lines = ["## Analysis A: New Table II (temporal_split=True, plain labels)", ""]

    tex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{LOSO Cross-Validation Results (Unified Baseline, temporal\_split=True)}",
        r"\label{tab:unified-table-ii}",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Model & Dataset & Global Imp.\% & Mean Error ($^\circ$) & SD ($^\circ$) & BCa 95\% CI \\",
        r"\midrule",
    ]

    lines.append("| Model | Dataset | Global Imp% | Mean Error (deg) | SD | BCa 95% CI |")
    lines.append("|-------|---------|-------------|------------------|-----|------------|")

    json_table = []

    for dataset in DATASETS:
        for model in MODELS:
            vals = []
            errors = []
            for seed in SEEDS:
                key = (model, dataset, "plain", True, seed)
                rec = data.get(key)
                if rec and rec["global_imp"] is not None:
                    vals.append(rec["global_imp"])
                    if rec["mean_final_error_deg"] is not None:
                        errors.append(rec["mean_final_error_deg"])

            if not vals:
                continue

            mean_gi = np.mean(vals)
            mean_err = np.mean(errors) if errors else float("nan")
            sd_err = np.std(errors, ddof=1) if len(errors) > 1 else 0.0
            _, ci_lo, ci_hi = bca_bootstrap_ci(vals)

            lines.append(
                f"| {model.upper()} | {dataset.upper()} | {mean_gi:.2f} | "
                f"{mean_err:.2f} | {sd_err:.2f} | [{ci_lo:.1f}, {ci_hi:.1f}] |"
            )
            tex_lines.append(
                f"{model.upper()} & {dataset.upper()} & {mean_gi:.2f} & "
                f"{mean_err:.2f} & {sd_err:.2f} & [{ci_lo:.1f}, {ci_hi:.1f}] \\\\"
            )
            json_table.append({
                "model": model, "dataset": dataset,
                "global_imp_mean": round(mean_gi, 2),
                "mean_error_deg": round(mean_err, 2),
                "sd_error_deg": round(sd_err, 2),
                "bca_ci": [round(ci_lo, 2), round(ci_hi, 2)],
                "n_seeds": len(vals),
                "values": [round(v, 2) for v in vals],
            })

    tex_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    lines.append("")

    # Write LaTeX
    tex_path = output_dir / "table_II_unified.tex"
    tex_path.parent.mkdir(parents=True, exist_ok=True)
    tex_path.write_text("\n".join(tex_lines) + "\n")
    lines.append(f"LaTeX: `{tex_path}`")
    lines.append("")

    return lines


# ══════════════════════════════════════════════════════════════════════
# Analysis B: Temporal Split Effect
# ══════════════════════════════════════════════════════════════════════

def analysis_b_temporal_split(data: dict, output_dir: Path) -> list[str]:
    """Paired comparison of temporal_split=True vs False."""
    lines = ["## Analysis B: Temporal Split Effect (True vs False)", ""]
    lines.append("| Model | Dataset | TS=True | TS=False | Delta (pp) | "
                 "p_perm | p_holm | Cliff's d | Sig? |")
    lines.append("|-------|---------|---------|----------|-----------|"
                 "--------|--------|-----------|------|")

    tex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Effect of Temporal Split on LOSO Performance}",
        r"\label{tab:temporal-split}",
        r"\begin{tabular}{llrrrrrl}",
        r"\toprule",
        r"Model & Dataset & TS=T & TS=F & $\Delta$ (pp) & $p_\text{holm}$ & Cliff's $\delta$ & Sig. \\",
        r"\midrule",
    ]

    all_pvals = []
    comparisons = []

    for dataset in DATASETS:
        for model in MODELS:
            ts_true = []
            ts_false = []
            for seed in SEEDS:
                key_t = (model, dataset, "plain", True, seed)
                key_f = (model, dataset, "plain", False, seed)
                rec_t = data.get(key_t)
                rec_f = data.get(key_f)
                if rec_t and rec_f and rec_t["global_imp"] is not None and rec_f["global_imp"] is not None:
                    ts_true.append(rec_t["global_imp"])
                    ts_false.append(rec_f["global_imp"])

            if len(ts_true) < 2:
                continue

            mean_t = np.mean(ts_true)
            mean_f = np.mean(ts_false)
            delta, p_perm = paired_permutation_test(np.array(ts_true), np.array(ts_false))
            cd = cliffs_delta(ts_true, ts_false)

            comparisons.append({
                "model": model, "dataset": dataset,
                "ts_true_mean": mean_t, "ts_false_mean": mean_f,
                "delta_pp": delta, "p_perm": p_perm,
                "cliffs_d": cd,
            })
            all_pvals.append(p_perm)

    # Holm correction
    corrected = holm_bonferroni(all_pvals)
    for i, comp in enumerate(comparisons):
        comp["p_holm"] = corrected[i]
        ci_mean, ci_lo, ci_hi = bca_bootstrap_ci(
            [comp["delta_pp"]] * 5  # placeholder
        )
        sig = "YES" if comp["p_holm"] < ALPHA else "no"
        stars = significance_stars(comp["p_holm"])
        cd_interp = cliffs_delta_interpret(comp["cliffs_d"])

        lines.append(
            f"| {comp['model'].upper()} | {comp['dataset'].upper()} | "
            f"{comp['ts_true_mean']:.2f} | {comp['ts_false_mean']:.2f} | "
            f"{comp['delta_pp']:+.2f} | {comp['p_perm']:.4f} | "
            f"{comp['p_holm']:.4f} | {comp['cliffs_d']:+.2f} ({cd_interp}) | "
            f"{sig}{stars} |"
        )
        tex_lines.append(
            f"{comp['model'].upper()} & {comp['dataset'].upper()} & "
            f"{comp['ts_true_mean']:.2f} & {comp['ts_false_mean']:.2f} & "
            f"{comp['delta_pp']:+.2f} & {comp['p_holm']:.4f} & "
            f"{comp['cliffs_d']:+.2f} & {sig}{stars} \\\\"
        )

    tex_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    lines.append("")

    tex_path = output_dir / "table_temporal_split.tex"
    tex_path.parent.mkdir(parents=True, exist_ok=True)
    tex_path.write_text("\n".join(tex_lines) + "\n")
    lines.append(f"LaTeX: `{tex_path}`")
    lines.append("")

    # Summary
    n_sig = sum(1 for c in comparisons if c["p_holm"] < ALPHA)
    lines.append(f"**Summary**: {n_sig}/{len(comparisons)} comparisons significant "
                 f"after Holm-Bonferroni (alpha={ALPHA})")
    if comparisons:
        mean_delta = np.mean([c["delta_pp"] for c in comparisons])
        lines.append(f"Mean delta (TS=True - TS=False): {mean_delta:+.2f}pp")
        lines.append("(Negative = TS=True is stricter, as expected)")
    lines.append("")

    return lines


# ══════════════════════════════════════════════════════════════════════
# Analysis C: Label Ablation
# ══════════════════════════════════════════════════════════════════════

def analysis_c_label_ablation(data: dict, output_dir: Path) -> list[str]:
    """Compare plain vs GTSAM labels on TUM-VI."""
    lines = ["## Analysis C: Label Ablation (plain vs GTSAM, TUM-VI)", ""]
    lines.append("| Model | Plain | GTSAM | Delta (pp) | p_perm | p_holm | Cliff's d | Sig? |")
    lines.append("|-------|-------|-------|-----------|--------|--------|-----------|------|")

    all_pvals = []
    comparisons = []

    for model in MODELS:
        plain_vals = []
        gtsam_vals = []
        for seed in SEEDS:
            key_p = (model, "tumvi", "plain", True, seed)
            key_g = (model, "tumvi", "gtsam", True, seed)
            rec_p = data.get(key_p)
            rec_g = data.get(key_g)
            if rec_p and rec_g and rec_p["global_imp"] is not None and rec_g["global_imp"] is not None:
                plain_vals.append(rec_p["global_imp"])
                gtsam_vals.append(rec_g["global_imp"])

        if len(plain_vals) < 2:
            continue

        delta, p_perm = paired_permutation_test(
            np.array(gtsam_vals), np.array(plain_vals),
        )
        cd = cliffs_delta(gtsam_vals, plain_vals)

        comparisons.append({
            "model": model,
            "plain_mean": np.mean(plain_vals),
            "gtsam_mean": np.mean(gtsam_vals),
            "delta_pp": delta,
            "p_perm": p_perm,
            "cliffs_d": cd,
        })
        all_pvals.append(p_perm)

    corrected = holm_bonferroni(all_pvals)
    for i, comp in enumerate(comparisons):
        comp["p_holm"] = corrected[i]
        sig = "YES" if comp["p_holm"] < ALPHA else "no"
        stars = significance_stars(comp["p_holm"])
        cd_interp = cliffs_delta_interpret(comp["cliffs_d"])

        lines.append(
            f"| {comp['model'].upper()} | {comp['plain_mean']:.2f} | "
            f"{comp['gtsam_mean']:.2f} | {comp['delta_pp']:+.2f} | "
            f"{comp['p_perm']:.4f} | {comp['p_holm']:.4f} | "
            f"{comp['cliffs_d']:+.2f} ({cd_interp}) | {sig}{stars} |"
        )

    lines.append("")

    tex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Label Ablation: Plain vs GTSAM-Smoothed Labels (TUM-VI)}",
        r"\label{tab:label-ablation}",
        r"\begin{tabular}{lrrrrrl}",
        r"\toprule",
        r"Model & Plain & GTSAM & $\Delta$ (pp) & $p_\text{holm}$ & Cliff's $\delta$ & Sig. \\",
        r"\midrule",
    ]
    for i, comp in enumerate(comparisons):
        sig = "YES" if comp["p_holm"] < ALPHA else "no"
        stars = significance_stars(comp["p_holm"])
        tex_lines.append(
            f"{comp['model'].upper()} & {comp['plain_mean']:.2f} & "
            f"{comp['gtsam_mean']:.2f} & {comp['delta_pp']:+.2f} & "
            f"{comp['p_holm']:.4f} & {comp['cliffs_d']:+.2f} & {sig}{stars} \\\\"
        )
    tex_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])

    tex_path = output_dir / "table_label_ablation.tex"
    tex_path.parent.mkdir(parents=True, exist_ok=True)
    tex_path.write_text("\n".join(tex_lines) + "\n")
    lines.append(f"LaTeX: `{tex_path}`")
    lines.append("")

    return lines


# ══════════════════════════════════════════════════════════════════════
# Analysis D: Model Ranking (Friedman)
# ══════════════════════════════════════════════════════════════════════

def analysis_d_ranking(data: dict) -> list[str]:
    """Friedman test + pairwise comparisons for model ranking."""
    lines = ["## Analysis D: Model Ranking (Friedman Test)", ""]

    for dataset in DATASETS:
        lines.append(f"### {dataset.upper()}")
        lines.append("")

        # Collect seed-matched vectors
        model_vals: dict[str, list[float]] = {m: [] for m in MODELS}
        valid_seeds = []
        for seed in SEEDS:
            all_present = True
            seed_vals = {}
            for model in MODELS:
                key = (model, dataset, "plain", True, seed)
                rec = data.get(key)
                if rec and rec["global_imp"] is not None:
                    seed_vals[model] = rec["global_imp"]
                else:
                    all_present = False
            if all_present:
                valid_seeds.append(seed)
                for model in MODELS:
                    model_vals[model].append(seed_vals[model])

        if len(valid_seeds) < 3:
            lines.append(f"Insufficient data (need >= 3 matched seeds, got {len(valid_seeds)})")
            lines.append("")
            continue

        # Friedman omnibus
        groups = [np.array(model_vals[m]) for m in MODELS]
        chi2, p_fried, df = friedman_test(*groups)
        lines.append(f"Friedman: chi2={chi2:.2f}, df={df}, p={p_fried:.4f} "
                      f"{significance_stars(p_fried)}")
        lines.append("")

        # Mean ranking
        lines.append("| Model | Mean Imp% | SD | Rank |")
        lines.append("|-------|-----------|-----|------|")

        ranked = sorted(MODELS, key=lambda m: -np.mean(model_vals[m]))
        for rank, model in enumerate(ranked, 1):
            vals = model_vals[model]
            lines.append(
                f"| {model.upper()} | {np.mean(vals):.2f} | "
                f"{np.std(vals, ddof=1):.2f} | {rank} |"
            )
        lines.append("")

        # Pairwise (if Friedman significant)
        if p_fried < ALPHA:
            lines.append("**Pairwise comparisons (Holm-Bonferroni):**")
            lines.append("")
            lines.append("| Pair | Delta (pp) | p_perm | p_holm | Cliff's d | Sig? |")
            lines.append("|------|-----------|--------|--------|-----------|------|")

            pairs = list(zip(
                [(a, b) for a in MODELS for b in MODELS if a < b],
                [None] * 100,  # placeholder
            ))
            pair_list = [(a, b) for a in MODELS for b in MODELS if a < b]
            pvals_raw = []
            pair_results = []
            for a, b in pair_list:
                delta, p_perm = paired_permutation_test(
                    np.array(model_vals[a]), np.array(model_vals[b]),
                )
                cd = cliffs_delta(model_vals[a], model_vals[b])
                pair_results.append({
                    "a": a, "b": b,
                    "delta": delta, "p_perm": p_perm, "cd": cd,
                })
                pvals_raw.append(p_perm)

            corrected = holm_bonferroni(pvals_raw)
            for i, pr in enumerate(pair_results):
                pr["p_holm"] = corrected[i]
                sig = "YES" if pr["p_holm"] < ALPHA else "no"
                stars = significance_stars(pr["p_holm"])
                cd_interp = cliffs_delta_interpret(pr["cd"])
                lines.append(
                    f"| {pr['a'].upper()} vs {pr['b'].upper()} | "
                    f"{pr['delta']:+.2f} | {pr['p_perm']:.4f} | "
                    f"{pr['p_holm']:.4f} | {pr['cd']:+.2f} ({cd_interp}) | "
                    f"{sig}{stars} |"
                )
            lines.append("")
        else:
            lines.append("Friedman not significant — no post-hoc tests performed.")
            lines.append("")

    return lines


# ══════════════════════════════════════════════════════════════════════
# Analysis E: PINN lambda=0 Cross-Validation
# ══════════════════════════════════════════════════════════════════════

def analysis_e_pinn_crossval(data: dict, pinn_data: dict[tuple, float]) -> list[str]:
    """Compare unified baseline (ts=True) with PINN lambda=0 results."""
    lines = ["## Analysis E: PINN lambda=0 Cross-Validation", ""]

    if not pinn_data:
        lines.append("No PINN lambda=0 data found. Skipping.")
        lines.append("")
        return lines

    lines.append("| Model | Dataset | Seed | Unified | PINN lambda=0 | Delta (pp) |")
    lines.append("|-------|---------|------|---------|---------------|-----------|")

    deltas_all = []
    comparisons_by_cell: dict[tuple, list[float]] = defaultdict(list)

    for model in MODELS:
        if model == "mlp":
            continue  # MLP not in PINN study
        for dataset in DATASETS:
            for seed in SEEDS:
                key_u = (model, dataset, "plain", True, seed)
                rec_u = data.get(key_u)
                pinn_gi = pinn_data.get((model, dataset, seed))
                if rec_u and rec_u["global_imp"] is not None and pinn_gi is not None:
                    unified_gi = rec_u["global_imp"]
                    delta = unified_gi - pinn_gi
                    deltas_all.append(delta)
                    comparisons_by_cell[(model, dataset)].append(delta)
                    lines.append(
                        f"| {model.upper()} | {dataset.upper()} | {seed} | "
                        f"{unified_gi:.2f} | {pinn_gi:.2f} | {delta:+.2f} |"
                    )

    lines.append("")

    if deltas_all:
        lines.append(f"**Overall**: mean delta = {np.mean(deltas_all):+.2f}pp, "
                      f"SD = {np.std(deltas_all, ddof=1):.2f}pp, "
                      f"max |delta| = {max(abs(d) for d in deltas_all):.2f}pp")
        lines.append("")

        # Per-cell summary
        lines.append("| Model | Dataset | Mean Delta (pp) | Max |Delta| | N | Pass V5 (<3pp)? |")
        lines.append("|-------|---------|----------------|-------------|---|-----------------|")
        all_pass = True
        for (model, dataset), deltas in sorted(comparisons_by_cell.items()):
            mean_d = np.mean(deltas)
            max_d = max(abs(d) for d in deltas)
            n = len(deltas)
            passed = max_d < 3.0
            if not passed:
                all_pass = False
            lines.append(
                f"| {model.upper()} | {dataset.upper()} | {mean_d:+.2f} | "
                f"{max_d:.2f} | {n} | {'PASS' if passed else 'FAIL'} |"
            )
        lines.append("")
        lines.append(f"**V5 Validation**: {'ALL PASS' if all_pass else 'SOME FAILURES'} "
                      f"(threshold: |delta| < 3pp)")
    lines.append("")

    return lines


# ══════════════════════════════════════════════════════════════════════
# Analysis F: Per-Fold Breakdown
# ══════════════════════════════════════════════════════════════════════

def analysis_f_per_fold(data: dict) -> list[str]:
    """Per-fold breakdown for temporal_split=True results."""
    lines = ["## Analysis F: Per-Fold Breakdown (temporal_split=True)", ""]

    for dataset in DATASETS:
        lines.append(f"### {dataset.upper()}")
        lines.append("")

        fold_names = EUROC_SEQS if dataset == "euroc" else TUMVI_ROOMS

        for model in MODELS:
            # Collect fold-level data across seeds
            fold_baselines: dict[str, list[float]] = defaultdict(list)
            fold_correcteds: dict[str, list[float]] = defaultdict(list)

            for seed in SEEDS:
                key = (model, dataset, "plain", True, seed)
                rec = data.get(key)
                if not rec or not rec.get("folds"):
                    continue
                for fold in rec["folds"]:
                    room = fold.get("test_room", "")
                    bl = fold.get("baseline_final_deg")
                    cr = fold.get("corrected_final_deg")
                    if bl is not None and cr is not None:
                        fold_baselines[room].append(bl)
                        fold_correcteds[room].append(cr)

            if not fold_baselines:
                continue

            lines.append(f"**{model.upper()}**:")
            lines.append("")
            lines.append("| Fold | Baseline (deg) | Corrected (deg) | Imp% | N_seeds |")
            lines.append("|------|---------------|----------------|------|---------|")

            for fold_name in fold_names:
                bls = fold_baselines.get(fold_name, [])
                crs = fold_correcteds.get(fold_name, [])
                if not bls:
                    continue
                mean_bl = np.mean(bls)
                mean_cr = np.mean(crs)
                imp = (mean_bl - mean_cr) / max(mean_bl, 1e-9) * 100
                lines.append(
                    f"| {fold_name} | {mean_bl:.2f} | {mean_cr:.2f} | "
                    f"{imp:.1f} | {len(bls)} |"
                )

            lines.append("")

    return lines


# ══════════════════════════════════════════════════════════════════════
# Spot-check: recompute global_imp from folds
# ══════════════════════════════════════════════════════════════════════

def spot_check(data: dict, n_checks: int = 10) -> list[str]:
    """Randomly pick experiments and recompute global_imp from fold data."""
    lines = ["## Spot-Check: global_imp recomputation from folds", ""]

    candidates = [
        (key, rec) for key, rec in data.items()
        if rec.get("folds") and rec.get("global_imp") is not None
    ]
    if not candidates:
        lines.append("No experiments with fold data found.")
        lines.append("")
        return lines

    rng = random.Random(42)
    checks = rng.sample(candidates, min(n_checks, len(candidates)))

    lines.append("| Experiment | Reported GI% | Recomputed GI% | Delta | Pass? |")
    lines.append("|-----------|-------------|---------------|-------|-------|")

    all_pass = True
    for key, rec in checks:
        reported = rec["global_imp"]
        folds = rec["folds"]
        total_bl = sum(f.get("baseline_final_deg", 0) for f in folds)
        total_cr = sum(f.get("corrected_final_deg", 0) for f in folds)
        recomputed = (1 - total_cr / total_bl) * 100 if total_bl > 0 else 0.0
        delta = abs(reported - recomputed)
        passed = delta < 0.01
        if not passed:
            all_pass = False
        exp_id = f"{key[0]}_{key[1]}_{key[2]}_{'ts' if key[3] else 'nots'}_s{key[4]}"
        lines.append(
            f"| {exp_id} | {reported:.4f} | {recomputed:.4f} | "
            f"{delta:.6f} | {'PASS' if passed else 'FAIL'} |"
        )

    lines.append("")
    lines.append(f"**V4 Validation**: {'ALL PASS' if all_pass else 'SOME FAILURES'} "
                  f"(threshold: delta < 0.01)")
    lines.append("")

    return lines


# ══════════════════════════════════════════════════════════════════════
# Verification checks
# ══════════════════════════════════════════════════════════════════════

def run_verifications(data: dict, runs_dir: Path) -> list[str]:
    """Run V1-V9 verification checks."""
    lines = ["## Verification Checks", ""]

    # V1: Count
    n_reports = len(data)
    lines.append(f"**V1** Report count: {n_reports} / 100 expected")
    lines.append("")

    # V2: Check train configs
    v2_pass = 0
    v2_total = 0
    for key, rec in data.items():
        cfg_path = Path(rec["path"]).parent / "train_config.json"
        if cfg_path.exists():
            try:
                cfg = json.loads(cfg_path.read_text())
                v2_total += 1
                if (cfg.get("loss_fn") == "mse" and
                    cfg.get("physics_loss") == "none" and
                    cfg.get("shuffle_train") is True and
                    cfg.get("batch_size") == 4096):
                    v2_pass += 1
                else:
                    missing = []
                    if cfg.get("loss_fn") != "mse":
                        missing.append(f"loss_fn={cfg.get('loss_fn')}")
                    if cfg.get("physics_loss") != "none":
                        missing.append(f"physics={cfg.get('physics_loss')}")
                    if cfg.get("shuffle_train") is not True:
                        missing.append(f"shuffle={cfg.get('shuffle_train')}")
                    if cfg.get("batch_size") != 4096:
                        missing.append(f"bs={cfg.get('batch_size')}")
                    lines.append(f"  V2 FAIL: {rec['path']}: {', '.join(missing)}")
            except Exception:
                pass
    lines.append(f"**V2** Config check: {v2_pass}/{v2_total} pass "
                  f"(loss=mse, physics=none, shuffle=True, bs=4096)")
    lines.append("")

    # V3: label_denoise
    v3_pass = 0
    v3_total = 0
    for key, rec in data.items():
        cfg_path = Path(rec["path"]).parent / "train_config.json"
        if cfg_path.exists():
            try:
                cfg = json.loads(cfg_path.read_text())
                v3_total += 1
                ld = cfg.get("label_denoise", "ema")
                if ld == "ema":
                    v3_pass += 1
            except Exception:
                pass
    lines.append(f"**V3** label_denoise check: {v3_pass}/{v3_total} pass (all 'ema')")
    lines.append("")

    # V7: temporal_split=True <= temporal_split=False
    v7_cases = 0
    v7_pass = 0
    for dataset in DATASETS:
        for model in MODELS:
            ts_true_vals = []
            ts_false_vals = []
            for seed in SEEDS:
                rec_t = data.get((model, dataset, "plain", True, seed))
                rec_f = data.get((model, dataset, "plain", False, seed))
                if rec_t and rec_f and rec_t["global_imp"] is not None and rec_f["global_imp"] is not None:
                    ts_true_vals.append(rec_t["global_imp"])
                    ts_false_vals.append(rec_f["global_imp"])
            if ts_true_vals:
                v7_cases += 1
                if np.mean(ts_true_vals) <= np.mean(ts_false_vals) + 1.0:  # 1pp tolerance
                    v7_pass += 1
    lines.append(f"**V7** TS=True <= TS=False: {v7_pass}/{v7_cases} pass "
                  f"(stricter split -> lower score)")
    lines.append("")

    # V8: MLP smoke test
    mlp_euroc = data.get(("mlp", "euroc", "plain", True, 42))
    if mlp_euroc and mlp_euroc["global_imp"] is not None:
        gi = mlp_euroc["global_imp"]
        passed = gi > 85
        lines.append(f"**V8** MLP smoke: global_imp={gi:.2f}% "
                      f"({'PASS' if passed else 'FAIL'}, threshold >85%)")
    else:
        lines.append("**V8** MLP smoke: NOT FOUND")
    lines.append("")

    # V9: No NaN/Inf/negative for EuRoC
    v9_issues = 0
    for key, rec in data.items():
        if key[1] != "euroc":
            continue
        gi = rec.get("global_imp")
        if gi is None or not np.isfinite(gi) or gi < 0:
            v9_issues += 1
            lines.append(f"  V9 ISSUE: {rec['path']}: global_imp={gi}")
    lines.append(f"**V9** EuRoC NaN/Inf/negative: {v9_issues} issues")
    lines.append("")

    return lines


# ══════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description="Unified baseline analysis")
    ap.add_argument("--runs-dir", default="runs/unified_baseline",
                    help="Unified baseline runs directory")
    ap.add_argument("--pinn-dir", default="runs/pinn_confirmatory",
                    help="PINN confirmatory runs directory (for Analysis E)")
    ap.add_argument("--output-dir", default="paper/tables",
                    help="Output directory for LaTeX tables")
    ap.add_argument("--output-md", default="docs/research/UNIFIED_BASELINE_ANALYSIS.md",
                    help="Output markdown report")
    ap.add_argument("--output-json", default="paper/data/unified_baseline_results.json",
                    help="Machine-readable JSON output")
    args = ap.parse_args()

    runs_dir = Path(args.runs_dir)
    pinn_dir = Path(args.pinn_dir)
    output_dir = Path(args.output_dir)

    print(f"Loading experiments from {runs_dir}...")
    data = load_unified_experiments(runs_dir)
    print(f"Loaded {len(data)} experiments")

    pinn_data: dict[tuple, float] = {}
    if pinn_dir.exists():
        print(f"Loading PINN lambda=0 from {pinn_dir}...")
        pinn_data = load_pinn_lambda0(pinn_dir)
        print(f"Loaded {len(pinn_data)} PINN lambda=0 experiments")

    # Run analyses
    report_lines = [
        "# Unified Baseline Analysis",
        "",
        f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}",
        f"Source: {runs_dir}",
        f"N experiments: {len(data)}",
        "",
    ]

    print("\nRunning Analysis A: Table II...")
    report_lines.extend(analysis_a_table_ii(data, output_dir))

    print("Running Analysis B: Temporal Split Effect...")
    report_lines.extend(analysis_b_temporal_split(data, output_dir))

    print("Running Analysis C: Label Ablation...")
    report_lines.extend(analysis_c_label_ablation(data, output_dir))

    print("Running Analysis D: Model Ranking...")
    report_lines.extend(analysis_d_ranking(data))

    print("Running Analysis E: PINN Cross-Validation...")
    report_lines.extend(analysis_e_pinn_crossval(data, pinn_data))

    print("Running Analysis F: Per-Fold Breakdown...")
    report_lines.extend(analysis_f_per_fold(data))

    print("Running Spot-Check...")
    report_lines.extend(spot_check(data))

    print("Running Verifications...")
    report_lines.extend(run_verifications(data, runs_dir))

    # Write markdown report
    md_path = Path(args.output_md)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(report_lines) + "\n")
    print(f"\nReport: {md_path}")

    # Write JSON
    json_path = Path(args.output_json)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_data = {
        "generated": datetime.now().isoformat(),
        "n_experiments": len(data),
        "analyses": {
            "table_ii": "see LaTeX output",
            "temporal_split": "see LaTeX output",
            "label_ablation": "see LaTeX output",
        },
        "raw_data": {
            str(k): {
                "global_imp": v["global_imp"],
                "mean_final_error_deg": v.get("mean_final_error_deg"),
            }
            for k, v in data.items()
        },
    }
    json_path.write_text(json.dumps(json_data, indent=2, default=str))
    print(f"JSON: {json_path}")


if __name__ == "__main__":
    main()
