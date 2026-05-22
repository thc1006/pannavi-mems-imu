#!/usr/bin/env python3
"""Supplementary experiment analysis: power boost + cross-GPU ICC + Room1 exclusion.

Analyses:
  G) Power-Boosted Table II (N=17 seeds)
  H) Cross-GPU ICC & variance decomposition (up to 9 GPUs)
  I) Room1 Exclusion (paired comparison vs unified rooms2-6)
  J) MDE Verification via bootstrap power simulation

Statistical protocol (matching analyze_unified_baseline.py):
  - BCa bootstrap CI (10,000 resamples)
  - Paired permutation test (Phipson-Smyth +1)
  - Cliff's delta (non-parametric effect size)
  - Holm-Bonferroni FWER correction
  - Friedman omnibus + Nemenyi post-hoc
  - ICC(3,1) for cross-GPU reliability

Usage:
    python scripts/analyze_supplementary.py
    python scripts/analyze_supplementary.py --power-dirs runs/unified_baseline_5090 runs/supp_power_5090
    python scripts/analyze_supplementary.py --crossgpu-dirs runs/crossgpu_a6000 runs/crossgpu_3090
"""
from __future__ import annotations

import argparse
import json
import math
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
ORIGINAL_SEEDS = [42, 123, 314, 2024, 31415]
NEW_SEEDS = [7, 13, 99, 256, 512, 777, 1234, 1999, 3141, 4242, 8888, 9999]
ALL_SEEDS_17 = sorted(ORIGINAL_SEEDS + NEW_SEEDS)

EUROC_SEQS = ["V1_02", "V1_03", "V2_01", "V2_02", "V2_03"]
TUMVI_ROOMS = ["room1", "room2", "room3", "room4", "room5", "room6"]


# ══════════════════════════════════════════════════════════════════════
# Statistical functions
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
    d = abs(d)
    if d < 0.147:
        return "negligible"
    elif d < 0.33:
        return "small"
    elif d < 0.474:
        return "medium"
    return "large"


def holm_bonferroni(pvals):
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


def friedman_test(*groups):
    arrays = [np.asarray(g, dtype=np.float64) for g in groups]
    min_len = min(len(g) for g in arrays)
    if min_len < 3:
        return float("nan"), float("nan"), 0
    trimmed = [g[:min_len] for g in arrays]
    stat, p = stats.friedmanchisquare(*trimmed)
    return float(stat), float(p), len(trimmed) - 1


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


def icc_3_1(data_matrix):
    """ICC(3,1) — two-way mixed, consistency, single measures.

    data_matrix: (n_subjects x n_raters) numpy array
    Returns: ICC value, F-statistic, p-value
    """
    data = np.asarray(data_matrix, dtype=np.float64)
    n, k = data.shape
    if n < 2 or k < 2:
        return float("nan"), float("nan"), float("nan")

    grand_mean = data.mean()
    row_means = data.mean(axis=1)
    col_means = data.mean(axis=0)

    ss_total = np.sum((data - grand_mean) ** 2)
    ss_rows = k * np.sum((row_means - grand_mean) ** 2)
    ss_cols = n * np.sum((col_means - grand_mean) ** 2)
    ss_error = ss_total - ss_rows - ss_cols

    ms_rows = ss_rows / (n - 1)
    ms_error = ss_error / ((n - 1) * (k - 1))

    # ICC(3,1): (MS_rows - MS_error) / (MS_rows + (k-1) * MS_error)
    icc = (ms_rows - ms_error) / (ms_rows + (k - 1) * ms_error + 1e-30)
    f_stat = ms_rows / (ms_error + 1e-30)
    df1 = n - 1
    df2 = (n - 1) * (k - 1)
    p_val = 1.0 - stats.f.cdf(f_stat, df1, df2) if np.isfinite(f_stat) else float("nan")

    return float(icc), float(f_stat), float(p_val)


# ══════════════════════════════════════════════════════════════════════
# Data Loading
# ══════════════════════════════════════════════════════════════════════

def load_experiments(dirs: list[Path]) -> dict[tuple, dict]:
    """Load unified baseline experiments from multiple directories.

    Returns: {(model, dataset, label_type, temporal_split, seed): report_dict}
    """
    data = {}
    for runs_dir in dirs:
        if not runs_dir.exists():
            print(f"WARN: {runs_dir} does not exist, skipping")
            continue
        for report_path in sorted(runs_dir.rglob("cv_report.json")):
            try:
                with open(report_path) as f:
                    d = json.load(f)
            except Exception:
                continue

            model = d.get("unified_model")
            dataset = d.get("unified_dataset")
            ts = d.get("unified_temporal_split")
            label = d.get("unified_label_type", "plain")
            seed = d.get("unified_seed")
            exclude_rooms = d.get("unified_exclude_rooms", [])

            if model is None or dataset is None or ts is None or seed is None:
                continue

            gi = d.get("global_improvement_pct")
            if gi is None:
                folds = d.get("folds", [])
                if folds:
                    bl = sum(f.get("baseline_final_deg", 0) for f in folds)
                    cr = sum(f.get("corrected_final_deg", 0) for f in folds)
                    gi = (1 - cr / bl) * 100 if bl > 0 else 0.0

            key = (model, dataset, label, ts, seed)
            data[key] = {
                "path": str(report_path),
                "global_imp": float(gi) if gi is not None else None,
                "mean_final_error_deg": d.get("mean_final_error_deg"),
                "folds": d.get("folds", []),
                "model": model,
                "dataset": dataset,
                "label_type": label,
                "temporal_split": ts,
                "seed": seed,
                "gpu": d.get("unified_gpu", "unknown"),
                "exclude_rooms": exclude_rooms,
            }
    return data


def load_crossgpu_experiments(dirs: list[Path]) -> dict[tuple, dict]:
    """Load cross-GPU experiments keyed by (model, dataset, seed, gpu).

    Returns: {(model, dataset, seed, gpu): global_imp}
    """
    data = {}
    for runs_dir in dirs:
        if not runs_dir.exists():
            continue
        for report_path in sorted(runs_dir.rglob("cv_report.json")):
            try:
                with open(report_path) as f:
                    d = json.load(f)
            except Exception:
                continue

            model = d.get("unified_model")
            dataset = d.get("unified_dataset")
            seed = d.get("unified_seed")
            gpu = d.get("unified_gpu", "unknown")
            ts = d.get("unified_temporal_split")
            gi = d.get("global_improvement_pct")

            if model is None or dataset is None or seed is None or gi is None:
                continue
            if ts is not True:
                continue  # Only ts=True for cross-GPU

            data[(model, dataset, seed, gpu)] = float(gi)
    return data


def load_room1_exclusion(dirs: list[Path]) -> dict[tuple, dict]:
    """Load Room1 exclusion experiments.

    Returns: {(model, seed): report_dict} with fold-level details
    """
    data = {}
    for runs_dir in dirs:
        if not runs_dir.exists():
            continue
        for report_path in sorted(runs_dir.rglob("cv_report.json")):
            try:
                with open(report_path) as f:
                    d = json.load(f)
            except Exception:
                continue

            model = d.get("unified_model")
            dataset = d.get("unified_dataset")
            seed = d.get("unified_seed")
            exclude = d.get("unified_exclude_rooms", [])

            if model is None or dataset != "tumvi" or seed is None:
                continue
            if "room1" not in exclude:
                continue

            gi = d.get("global_improvement_pct")
            data[(model, seed)] = {
                "global_imp": float(gi) if gi is not None else None,
                "folds": d.get("folds", []),
                "mean_final_error_deg": d.get("mean_final_error_deg"),
            }
    return data


# ══════════════════════════════════════════════════════════════════════
# Analysis G: Power-Boosted Table II (N=17)
# ══════════════════════════════════════════════════════════════════════

def analysis_g_table_ii_n17(data: dict, output_dir: Path) -> list[str]:
    """Generate Table II with N=17 seeds (power-boosted)."""
    lines = [
        "## Analysis G: Power-Boosted Table II (N=17 seeds, temporal_split=True)",
        "",
    ]

    tex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{LOSO Cross-Validation (N=17 seeds, Power-Boosted)}",
        r"\label{tab:table-ii-n17}",
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"Model & Dataset & $N$ & Global Imp.\% & SD & BCa 95\% CI & CV\% \\",
        r"\midrule",
    ]

    lines.append("| Model | Dataset | N | Global Imp% | SD | BCa 95% CI | CV% |")
    lines.append("|-------|---------|---|-------------|-----|------------|-----|")

    for dataset in DATASETS:
        for model in MODELS:
            vals = []
            for seed in ALL_SEEDS_17:
                key = (model, dataset, "plain", True, seed)
                rec = data.get(key)
                if rec and rec["global_imp"] is not None:
                    vals.append(rec["global_imp"])

            if not vals:
                continue

            n = len(vals)
            mean_gi = np.mean(vals)
            sd = np.std(vals, ddof=1)
            cv = (sd / abs(mean_gi) * 100) if abs(mean_gi) > 1e-6 else float("inf")
            _, ci_lo, ci_hi = bca_bootstrap_ci(vals)

            lines.append(
                f"| {model.upper()} | {dataset.upper()} | {n} | "
                f"{mean_gi:.2f} | {sd:.2f} | [{ci_lo:.1f}, {ci_hi:.1f}] | {cv:.1f} |"
            )
            tex_lines.append(
                f"{model.upper()} & {dataset.upper()} & {n} & "
                f"{mean_gi:.2f} & {sd:.2f} & [{ci_lo:.1f}, {ci_hi:.1f}] & {cv:.1f} \\\\"
            )

        if dataset == "euroc":
            tex_lines.append(r"\midrule")

    tex_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    lines.append("")

    tex_path = output_dir / "table_II_N17.tex"
    tex_path.parent.mkdir(parents=True, exist_ok=True)
    tex_path.write_text("\n".join(tex_lines) + "\n")
    lines.append(f"LaTeX: `{tex_path}`")
    lines.append("")

    # Model ranking with Friedman (N=17)
    for dataset in DATASETS:
        lines.append(f"### Friedman Ranking — {dataset.upper()} (N=17)")
        model_vals: dict[str, list[float]] = {m: [] for m in MODELS}
        valid_seeds = []
        for seed in ALL_SEEDS_17:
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

        if len(valid_seeds) >= 3:
            groups = [np.array(model_vals[m]) for m in MODELS]
            chi2, p_fried, df = friedman_test(*groups)
            lines.append(
                f"Friedman: chi2={chi2:.2f}, df={df}, p={p_fried:.4f} "
                f"{significance_stars(p_fried)} (N={len(valid_seeds)} matched seeds)"
            )

            # Bootstrap stability: proportion of bootstrap resamples where model is rank #1
            lines.append("")
            lines.append("| Model | Mean Imp% | Bootstrap Rank-1% |")
            lines.append("|-------|-----------|-------------------|")
            n_boot = 5000
            rank1_counts = {m: 0 for m in MODELS}
            for _ in range(n_boot):
                idx = RNG.integers(0, len(valid_seeds), size=len(valid_seeds))
                boot_means = {m: np.mean(np.array(model_vals[m])[idx]) for m in MODELS}
                winner = max(boot_means, key=boot_means.get)
                rank1_counts[winner] += 1

            ranked = sorted(MODELS, key=lambda m: -np.mean(model_vals[m]))
            for model in ranked:
                boot_pct = rank1_counts[model] / n_boot * 100
                lines.append(
                    f"| {model.upper()} | {np.mean(model_vals[model]):.2f} | "
                    f"{boot_pct:.1f}% |"
                )
        else:
            lines.append(f"Insufficient matched seeds: {len(valid_seeds)}")
        lines.append("")

    # Compare N=5 vs N=17 CI widths
    lines.append("### CI Width Comparison: N=5 vs N=17")
    lines.append("| Model | Dataset | CI_N5 width | CI_N17 width | Reduction |")
    lines.append("|-------|---------|-------------|--------------|-----------|")
    for dataset in DATASETS:
        for model in MODELS:
            vals_5 = []
            vals_17 = []
            for seed in ORIGINAL_SEEDS:
                key = (model, dataset, "plain", True, seed)
                rec = data.get(key)
                if rec and rec["global_imp"] is not None:
                    vals_5.append(rec["global_imp"])
            for seed in ALL_SEEDS_17:
                key = (model, dataset, "plain", True, seed)
                rec = data.get(key)
                if rec and rec["global_imp"] is not None:
                    vals_17.append(rec["global_imp"])

            if len(vals_5) >= 2 and len(vals_17) >= 2:
                _, lo5, hi5 = bca_bootstrap_ci(vals_5)
                _, lo17, hi17 = bca_bootstrap_ci(vals_17)
                w5 = hi5 - lo5
                w17 = hi17 - lo17
                reduction = (1 - w17 / w5) * 100 if w5 > 0 else 0
                lines.append(
                    f"| {model.upper()} | {dataset.upper()} | "
                    f"{w5:.1f}pp | {w17:.1f}pp | {reduction:.0f}% |"
                )
    lines.append("")

    return lines


# ══════════════════════════════════════════════════════════════════════
# Analysis H: Cross-GPU ICC & Variance
# ══════════════════════════════════════════════════════════════════════

def analysis_h_crossgpu_icc(crossgpu_data: dict, output_dir: Path) -> list[str]:
    """Cross-GPU ICC and variance decomposition."""
    lines = ["## Analysis H: Cross-GPU ICC & Variance Decomposition", ""]

    if not crossgpu_data:
        lines.append("No cross-GPU data found. Skipping.")
        lines.append("")
        return lines

    # Organize: {(model, dataset): {seed: {gpu: global_imp}}}
    organized: dict[tuple, dict[int, dict[str, float]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    all_gpus = set()
    for (model, dataset, seed, gpu), gi in crossgpu_data.items():
        organized[(model, dataset)][seed][gpu] = gi
        all_gpus.add(gpu)

    all_gpus = sorted(all_gpus)
    lines.append(f"GPUs detected: {all_gpus} ({len(all_gpus)} total)")
    lines.append("")

    tex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Cross-GPU Reproducibility: ICC(3,1) and Inter-GPU $\sigma$}",
        r"\label{tab:crossgpu-icc}",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Model & Dataset & $N_\text{GPU}$ & ICC(3,1) & Inter-GPU $\sigma$ (pp) & Max $\Delta$ (pp) \\",
        r"\midrule",
    ]

    lines.append("| Model | Dataset | N_GPU | ICC(3,1) | Inter-GPU sigma (pp) | Max Delta (pp) |")
    lines.append("|-------|---------|-------|----------|---------------------|----------------|")

    icc_results = []

    for dataset in DATASETS:
        for model in MODELS:
            cell = organized.get((model, dataset), {})
            if not cell:
                continue

            # Build matrix: seeds (rows) x GPUs (cols)
            # Only use seeds present on all GPUs
            seed_gpu_vals = cell
            common_gpus = None
            for seed, gpu_vals in seed_gpu_vals.items():
                if common_gpus is None:
                    common_gpus = set(gpu_vals.keys())
                else:
                    common_gpus &= set(gpu_vals.keys())

            if common_gpus is None or len(common_gpus) < 2:
                continue

            common_gpus = sorted(common_gpus)
            common_seeds = sorted(
                s for s in seed_gpu_vals
                if all(g in seed_gpu_vals[s] for g in common_gpus)
            )

            if len(common_seeds) < 2:
                continue

            matrix = np.array([
                [seed_gpu_vals[s][g] for g in common_gpus]
                for s in common_seeds
            ])

            icc_val, f_stat, p_val = icc_3_1(matrix)

            # Inter-GPU sigma: SD of per-GPU means
            gpu_means = matrix.mean(axis=0)
            inter_gpu_sigma = np.std(gpu_means, ddof=1)

            # Max delta between any two GPUs
            max_delta = gpu_means.max() - gpu_means.min()

            lines.append(
                f"| {model.upper()} | {dataset.upper()} | {len(common_gpus)} | "
                f"{icc_val:.3f} | {inter_gpu_sigma:.2f} | {max_delta:.2f} |"
            )
            tex_lines.append(
                f"{model.upper()} & {dataset.upper()} & {len(common_gpus)} & "
                f"{icc_val:.3f} & {inter_gpu_sigma:.2f} & {max_delta:.2f} \\\\"
            )
            icc_results.append({
                "model": model, "dataset": dataset,
                "n_gpu": len(common_gpus), "n_seeds": len(common_seeds),
                "icc": icc_val, "inter_gpu_sigma": inter_gpu_sigma,
                "max_delta": max_delta, "gpus": common_gpus,
            })

    tex_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    lines.append("")

    tex_path = output_dir / "table_crossgpu_icc.tex"
    tex_path.parent.mkdir(parents=True, exist_ok=True)
    tex_path.write_text("\n".join(tex_lines) + "\n")
    lines.append(f"LaTeX: `{tex_path}`")
    lines.append("")

    # Summary
    if icc_results:
        iccs = [r["icc"] for r in icc_results if np.isfinite(r["icc"])]
        sigmas = [r["inter_gpu_sigma"] for r in icc_results]
        lines.append(f"**Summary**: Mean ICC(3,1) = {np.mean(iccs):.3f} "
                      f"(range [{min(iccs):.3f}, {max(iccs):.3f}])")
        lines.append(f"Mean inter-GPU sigma = {np.mean(sigmas):.2f}pp "
                      f"(range [{min(sigmas):.2f}, {max(sigmas):.2f}]pp)")

        # ICC interpretation
        mean_icc = np.mean(iccs)
        if mean_icc >= 0.75:
            interp = "excellent"
        elif mean_icc >= 0.60:
            interp = "good"
        elif mean_icc >= 0.40:
            interp = "fair"
        else:
            interp = "poor"
        lines.append(f"ICC interpretation: {interp} (Cicchetti 1994)")
    lines.append("")

    # Per-GPU mean table
    lines.append("### Per-GPU Means")
    for dataset in DATASETS:
        for model in MODELS:
            cell = organized.get((model, dataset), {})
            if not cell:
                continue

            gpu_vals_all: dict[str, list[float]] = defaultdict(list)
            for seed, gpu_vals in cell.items():
                for gpu, gi in gpu_vals.items():
                    gpu_vals_all[gpu].append(gi)

            if len(gpu_vals_all) < 2:
                continue

            lines.append(f"**{model.upper()} x {dataset.upper()}**:")
            lines.append("| GPU | Mean Imp% | SD | N |")
            lines.append("|-----|-----------|-----|---|")
            for gpu in sorted(gpu_vals_all.keys()):
                vals = gpu_vals_all[gpu]
                lines.append(
                    f"| {gpu} | {np.mean(vals):.2f} | "
                    f"{np.std(vals, ddof=1):.2f} | {len(vals)} |"
                )
            lines.append("")

    return lines


# ══════════════════════════════════════════════════════════════════════
# Analysis I: Room1 Exclusion
# ══════════════════════════════════════════════════════════════════════

def analysis_i_room1_exclusion(
    r1_data: dict,
    baseline_data: dict,
    output_dir: Path,
) -> list[str]:
    """Compare Room1-excluded vs full LOSO (rooms 2-6 folds only)."""
    lines = ["## Analysis I: Room1 Exclusion Study", ""]

    if not r1_data:
        lines.append("No Room1 exclusion data found. Skipping.")
        lines.append("")
        return lines

    tex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Room1 Exclusion: Improvement on Rooms 2--6 When Room1 is Excluded from Training}",
        r"\label{tab:room1-exclusion}",
        r"\begin{tabular}{lrrrrl}",
        r"\toprule",
        r"Model & Full LOSO & No-Room1 & $\Delta$ (pp) & $p_\text{perm}$ & Sig. \\",
        r"\midrule",
    ]

    lines.append("| Model | Full LOSO (R2-6) | No-Room1 (R2-6) | Delta (pp) | p_perm | Cliff's d | Sig? |")
    lines.append("|-------|-----------------|-----------------|-----------|--------|-----------|------|")

    all_pvals = []
    comparisons = []

    for model in MODELS:
        full_vals = []
        excl_vals = []

        for seed in ORIGINAL_SEEDS:
            # Get Room1-excluded result
            r1_rec = r1_data.get((model, seed))
            if r1_rec is None or r1_rec["global_imp"] is None:
                continue

            # Get baseline result: rooms 2-6 fold performance from full LOSO
            baseline_key = (model, "tumvi", "plain", True, seed)
            baseline_rec = baseline_data.get(baseline_key)
            if baseline_rec is None or not baseline_rec.get("folds"):
                continue

            # Compute global_imp from rooms 2-6 folds only (exclude room1 fold)
            folds_r26 = [
                f for f in baseline_rec["folds"]
                if f.get("test_room", "") != "room1"
            ]
            if not folds_r26:
                continue

            bl_sum = sum(f.get("baseline_final_deg", 0) for f in folds_r26)
            cr_sum = sum(f.get("corrected_final_deg", 0) for f in folds_r26)
            baseline_gi_r26 = (1 - cr_sum / bl_sum) * 100 if bl_sum > 0 else 0.0

            full_vals.append(baseline_gi_r26)
            excl_vals.append(r1_rec["global_imp"])

        if len(full_vals) < 2:
            continue

        delta, p_perm = paired_permutation_test(
            np.array(excl_vals), np.array(full_vals),
        )
        cd = cliffs_delta(excl_vals, full_vals)

        comparisons.append({
            "model": model,
            "full_mean": np.mean(full_vals),
            "excl_mean": np.mean(excl_vals),
            "delta_pp": delta,
            "p_perm": p_perm,
            "cliffs_d": cd,
            "n": len(full_vals),
        })
        all_pvals.append(p_perm)

    corrected = holm_bonferroni(all_pvals)
    for i, comp in enumerate(comparisons):
        p_holm = corrected[i]
        sig = "YES" if p_holm < ALPHA else "no"
        stars = significance_stars(p_holm)
        cd_interp = cliffs_delta_interpret(comp["cliffs_d"])

        lines.append(
            f"| {comp['model'].upper()} | {comp['full_mean']:.2f} | "
            f"{comp['excl_mean']:.2f} | {comp['delta_pp']:+.2f} | "
            f"{comp['p_perm']:.4f} | {comp['cliffs_d']:+.2f} ({cd_interp}) | "
            f"{sig}{stars} |"
        )
        tex_lines.append(
            f"{comp['model'].upper()} & {comp['full_mean']:.2f} & "
            f"{comp['excl_mean']:.2f} & {comp['delta_pp']:+.2f} & "
            f"{p_holm:.4f} & {sig}{stars} \\\\"
        )

    tex_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    lines.append("")

    tex_path = output_dir / "table_room1_exclusion.tex"
    tex_path.parent.mkdir(parents=True, exist_ok=True)
    tex_path.write_text("\n".join(tex_lines) + "\n")
    lines.append(f"LaTeX: `{tex_path}`")
    lines.append("")

    # Interpretation
    if comparisons:
        deltas = [c["delta_pp"] for c in comparisons]
        mean_delta = np.mean(deltas)
        lines.append(f"**Interpretation**: Mean delta = {mean_delta:+.2f}pp")
        if mean_delta > 0:
            lines.append("Positive delta = excluding Room1 IMPROVES rooms 2-6 performance")
            lines.append("(Room1 was indeed 'poisoning' the training)")
        else:
            lines.append("Negative delta = excluding Room1 HURTS rooms 2-6 performance")
            lines.append("(Room1 provides useful training signal despite poor test performance)")
    lines.append("")

    return lines


# ══════════════════════════════════════════════════════════════════════
# Analysis J: MDE Verification (Bootstrap Power Simulation)
# ══════════════════════════════════════════════════════════════════════

def analysis_j_mde_verification(data: dict) -> list[str]:
    """Bootstrap power simulation to verify MDE at N=5 and N=17."""
    lines = ["## Analysis J: MDE Verification (Bootstrap Power Simulation)", ""]

    lines.append(
        "Simulates power to detect effect size delta using a paired "
        "permutation test at alpha=0.05."
    )
    lines.append("")

    lines.append("| Model | Dataset | N | Observed SD | MDE (80% power) | MDE (90% power) |")
    lines.append("|-------|---------|---|-------------|-----------------|-----------------|")

    for dataset in DATASETS:
        for model in MODELS:
            for n_target, seeds_list in [
                (5, ORIGINAL_SEEDS),
                (17, ALL_SEEDS_17),
            ]:
                vals = []
                for seed in seeds_list:
                    key = (model, dataset, "plain", True, seed)
                    rec = data.get(key)
                    if rec and rec["global_imp"] is not None:
                        vals.append(rec["global_imp"])

                if len(vals) < 3:
                    continue

                observed_sd = np.std(vals, ddof=1)
                arr = np.array(vals)

                # Search for MDE at 80% and 90% power
                mde_80 = _find_mde(arr, power_target=0.80, alpha=0.05, n_sim=2000)
                mde_90 = _find_mde(arr, power_target=0.90, alpha=0.05, n_sim=2000)

                lines.append(
                    f"| {model.upper()} | {dataset.upper()} | {len(vals)} | "
                    f"{observed_sd:.2f} | {mde_80:.1f}pp | {mde_90:.1f}pp |"
                )

    lines.append("")
    lines.append("**Interpretation**: MDE = Minimum Detectable Effect at specified power.")
    lines.append("Smaller MDE = better statistical sensitivity.")
    lines.append("Target: MDE < 7pp for TUM-VI (down from >13pp at N=5).")
    lines.append("")

    return lines


def _find_mde(
    baseline_vals: np.ndarray,
    power_target: float = 0.80,
    alpha: float = 0.05,
    n_sim: int = 2000,
) -> float:
    """Binary search for the MDE that achieves target power.

    Simulates adding a constant delta to baseline_vals and checking
    if a permutation test rejects H0 at rate >= power_target.
    """
    n = len(baseline_vals)
    if n < 2:
        return float("inf")

    observed_sd = np.std(baseline_vals, ddof=1)

    # Binary search over delta
    lo, hi = 0.0, max(5 * observed_sd, 50.0)
    for _ in range(20):  # ~20 iterations for convergence
        mid = (lo + hi) / 2
        power = _estimate_power(baseline_vals, mid, alpha, n_sim)
        if power < power_target:
            lo = mid
        else:
            hi = mid

    return (lo + hi) / 2


def _estimate_power(
    baseline_vals: np.ndarray,
    delta: float,
    alpha: float = 0.05,
    n_sim: int = 2000,
) -> float:
    """Estimate power of paired permutation test for given effect delta."""
    n = len(baseline_vals)
    n_perm = 500  # Inner permutation count (speed vs accuracy)
    rejections = 0

    for _ in range(n_sim):
        # Resample baseline with replacement
        idx = RNG.integers(0, n, size=n)
        a = baseline_vals[idx]
        b = a + delta + RNG.normal(0, 0.1, size=n)  # Small noise

        # Quick permutation test
        diff = a - b
        obs = abs(np.mean(diff))
        count = 0
        for _ in range(n_perm):
            signs = RNG.choice([-1, 1], size=n)
            if abs(np.mean(diff * signs)) >= obs:
                count += 1
        p = (count + 1) / (n_perm + 1)
        if p < alpha:
            rejections += 1

    return rejections / n_sim


# ══════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description="Supplementary experiment analysis: power + cross-GPU + Room1",
    )
    ap.add_argument(
        "--power-dirs", nargs="+",
        default=[
            "runs/unified_baseline_5090",
            "runs/supp_power_5090",
        ],
        help="Directories containing power-boost experiments (original + new seeds)",
    )
    ap.add_argument(
        "--crossgpu-dirs", nargs="+",
        default=[
            "runs/unified_baseline_5090",
            "runs/unified_baseline_nano5",
            "runs/crossgpu_a6000",
            "runs/crossgpu_3090",
            "runs/crossgpu_5080",
            "runs/crossgpu_4080_0",
            "runs/crossgpu_4080_1",
            "runs/crossgpu_3060",
            "runs/crossgpu_2080",
            "runs/crossgpu_spark",
        ],
        help="Directories containing cross-GPU experiments",
    )
    ap.add_argument(
        "--room1-dirs", nargs="+",
        default=[
            "runs/room1_exclusion_5090",
            "runs/room1_exclusion_nano5",
        ],
        help="Directories containing Room1 exclusion experiments",
    )
    ap.add_argument(
        "--baseline-dirs", nargs="+",
        default=[
            "runs/unified_baseline_5090",
        ],
        help="Directories containing original unified baseline (for Room1 comparison)",
    )
    ap.add_argument("--output-dir", default="paper/tables",
                    help="Output directory for LaTeX tables")
    ap.add_argument("--output-md", default="docs/research/SUPPLEMENTARY_ANALYSIS.md",
                    help="Output markdown report")
    args = ap.parse_args()

    output_dir = Path(args.output_dir)

    # Load data
    print("Loading power-boost experiments...")
    power_data = load_experiments([Path(d) for d in args.power_dirs])
    print(f"  Loaded {len(power_data)} experiments")

    print("Loading cross-GPU experiments...")
    crossgpu_data = load_crossgpu_experiments([Path(d) for d in args.crossgpu_dirs])
    print(f"  Loaded {len(crossgpu_data)} experiments")

    print("Loading Room1 exclusion experiments...")
    r1_data = load_room1_exclusion([Path(d) for d in args.room1_dirs])
    print(f"  Loaded {len(r1_data)} experiments")

    print("Loading baseline experiments...")
    baseline_data = load_experiments([Path(d) for d in args.baseline_dirs])
    print(f"  Loaded {len(baseline_data)} experiments")

    # Build report
    report_lines = [
        "# Supplementary Experiment Analysis",
        "",
        f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}",
        f"Power data: {args.power_dirs}",
        f"Cross-GPU data: {args.crossgpu_dirs}",
        f"Room1 data: {args.room1_dirs}",
        "",
    ]

    print("\nRunning Analysis G: Power-Boosted Table II (N=17)...")
    report_lines.extend(analysis_g_table_ii_n17(power_data, output_dir))

    print("Running Analysis H: Cross-GPU ICC...")
    report_lines.extend(analysis_h_crossgpu_icc(crossgpu_data, output_dir))

    print("Running Analysis I: Room1 Exclusion...")
    report_lines.extend(analysis_i_room1_exclusion(r1_data, baseline_data, output_dir))

    print("Running Analysis J: MDE Verification...")
    report_lines.extend(analysis_j_mde_verification(power_data))

    # Write report
    md_path = Path(args.output_md)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(report_lines) + "\n")
    print(f"\nReport: {md_path}")

    # Write JSON summary
    json_path = output_dir / "supplementary_results.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_summary = {
        "generated": datetime.now().isoformat(),
        "n_power": len(power_data),
        "n_crossgpu": len(crossgpu_data),
        "n_room1_exclusion": len(r1_data),
    }
    json_path.write_text(json.dumps(json_summary, indent=2))
    print(f"JSON: {json_path}")


if __name__ == "__main__":
    main()
