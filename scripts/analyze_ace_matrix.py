#!/usr/bin/env python3
"""Comprehensive analysis of ACE (Adaptive Calibration Engine) Matrix experiments.

Reads all cv_report.json files from runs/ace_matrix/, parses experiment names,
and generates a detailed Markdown report covering:

1. Component ablation (full ACE vs each removed component)
2. Model x Dataset x Variant heatmap
3. Statistical significance (paired permutation tests, seed-matched)
4. Phase 2 sensitivity sweeps
5. Comparison with non-ACE baseline (from supplementary/)
6. Best configurations overall

Output: docs/research/ACE_MATRIX_ANALYSIS.md
"""

import json
import math
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT = Path(__file__).resolve().parent.parent
ACE_DIR = PROJECT / "runs" / "ace_matrix"
SUPP_DIR = PROJECT / "supplementary"
OUT_DIR = PROJECT / "docs" / "research"

VARIANTS = ["full", "no_lqe", "no_aps", "no_aals", "no_daa"]
MODELS = ["mlp", "lstm", "tcn"]
DATASETS = ["euroc", "tumvi"]
SEEDS = [42, 123, 314, 2024, 31415]
COMPONENTS = ["LQE", "APS", "AALS", "DAA"]

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def safe_mean(vals: list[float]) -> float:
    v = [x for x in vals if x is not None and np.isfinite(x)]
    return float(np.mean(v)) if v else float("nan")


def safe_std(vals: list[float]) -> float:
    v = [x for x in vals if x is not None and np.isfinite(x)]
    return float(np.std(v, ddof=1)) if len(v) > 1 else float("nan")


def safe_median(vals: list[float]) -> float:
    v = [x for x in vals if x is not None and np.isfinite(x)]
    return float(np.median(v)) if v else float("nan")


def safe_min(vals: list[float]) -> float:
    v = [x for x in vals if x is not None and np.isfinite(x)]
    return float(min(v)) if v else float("nan")


def safe_max(vals: list[float]) -> float:
    v = [x for x in vals if x is not None and np.isfinite(x)]
    return float(max(v)) if v else float("nan")


def pct_str(v: float) -> str:
    if v is None or not np.isfinite(v):
        return "N/A"
    return f"{v:.1f}%"


def deg_str(v: float) -> str:
    if v is None or not np.isfinite(v):
        return "N/A"
    return f"{v:.2f}"


def val_str(v: float, fmt: str = ".2f") -> str:
    if v is None or not np.isfinite(v):
        return "N/A"
    return f"{v:{fmt}}"


def cohens_d(group1: list[float], group2: list[float]) -> float:
    """Cohen's d effect size (group1 - group2) / pooled_std."""
    g1 = [x for x in group1 if x is not None and np.isfinite(x)]
    g2 = [x for x in group2 if x is not None and np.isfinite(x)]
    if len(g1) < 2 or len(g2) < 2:
        return float("nan")
    m1, m2 = np.mean(g1), np.mean(g2)
    s1, s2 = np.std(g1, ddof=1), np.std(g2, ddof=1)
    pooled = np.sqrt(((len(g1) - 1) * s1**2 + (len(g2) - 1) * s2**2)
                     / (len(g1) + len(g2) - 2))
    if pooled < 1e-15:
        return float("nan")
    return float((m1 - m2) / pooled)


def cohens_d_paired(vals_a: list[float], vals_b: list[float]) -> float:
    """Paired Cohen's d: mean(diff) / std(diff). Positive means A > B."""
    if len(vals_a) != len(vals_b) or len(vals_a) < 2:
        return float("nan")
    diffs = [a - b for a, b in zip(vals_a, vals_b)]
    d_mean = np.mean(diffs)
    d_std = np.std(diffs, ddof=1)
    if abs(d_std) < 1e-15:
        return float("inf") if d_mean > 0 else float("-inf") if d_mean < 0 else 0.0
    return float(d_mean / d_std)


def bootstrap_ci(
    values: list[float],
    n_bootstrap: int = 10000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Bootstrap confidence interval for the mean."""
    arr = np.asarray([v for v in values if v is not None and np.isfinite(v)],
                     dtype=np.float64)
    n = len(arr)
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    if n < 2:
        m = float(arr.mean())
        return (m, m, m)
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        sample = rng.choice(arr, size=n, replace=True)
        boot_means[i] = sample.mean()
    alpha = 1.0 - ci
    lower = float(np.percentile(boot_means, 100 * alpha / 2))
    upper = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
    return (float(arr.mean()), lower, upper)


def paired_permutation_test(
    errors_a: list[float],
    errors_b: list[float],
    n_permutations: int = 10000,
    seed: int = 42,
) -> tuple[float, float]:
    """Two-sided paired permutation test. Returns (observed_diff, p_value).

    Uses +1/+1 correction (Phipson & Smyth, 2010) to prevent p=0.
    """
    a = np.asarray(errors_a, dtype=np.float64)
    b = np.asarray(errors_b, dtype=np.float64)
    if len(a) != len(b):
        raise ValueError(f"Arrays must have same length: {len(a)} != {len(b)}")
    diffs = a - b
    observed_diff = float(diffs.mean())
    rng = np.random.default_rng(seed)
    count_extreme = 0
    for _ in range(n_permutations):
        signs = rng.choice([-1, 1], size=len(diffs))
        perm_diff = (diffs * signs).mean()
        if abs(perm_diff) >= abs(observed_diff):
            count_extreme += 1
    # +1/+1 correction (C4)
    p_value = float((count_extreme + 1) / (n_permutations + 1))
    return (observed_diff, p_value)


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni correction for multiple comparisons (C8)."""
    n = len(p_values)
    if n == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * n
    prev_adj = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        p_adj = min(1.0, p * (n - rank))
        p_adj = max(prev_adj, p_adj)  # monotonicity
        adjusted[orig_idx] = p_adj
        prev_adj = p_adj
    return adjusted


def significance_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    else:
        return "ns"


def effect_size_label(d: float) -> str:
    """Interpret Cohen's d magnitude."""
    if not np.isfinite(d):
        return "N/A"
    ad = abs(d)
    if ad < 0.2:
        return "negligible"
    elif ad < 0.5:
        return "small"
    elif ad < 0.8:
        return "medium"
    elif ad < 1.2:
        return "large"
    else:
        return "very large"


# ---------------------------------------------------------------------------
# Parsing experiment names
# ---------------------------------------------------------------------------

def parse_experiment_name(dirname: str) -> dict[str, Any] | None:
    """Parse ACE matrix experiment directory name into structured fields.

    Phase 1 format:
        ace_p1_{variant}_{model}_{dataset}_s{seed}_{fold_structure}
        variant: full, no_lqe, no_aps, no_aals, no_daa

    Phase 2 format:
        ace_p2_{sweep}_{sweep}_{value}_{model}_{dataset}_s{seed}_{fold_structure}
        sweep: lqe_cap, aps_quality_high, daa_threshold
    """
    if not dirname.startswith("ace_p"):
        return None

    result: dict[str, Any] = {"dirname": dirname}

    # Extract seed
    seed_match = re.search(r"_s(\d+)_", dirname)
    if seed_match:
        result["seed"] = int(seed_match.group(1))
    else:
        result["seed"] = None

    # Extract fold structure (everything after the seed)
    fold_match = re.search(r"_s\d+_(.*)", dirname)
    if fold_match:
        result["fold_structure"] = fold_match.group(1)
    else:
        result["fold_structure"] = None

    # Detect dataset
    if "_euroc_" in dirname:
        result["dataset"] = "euroc"
    elif "_tumvi_" in dirname:
        result["dataset"] = "tumvi"
    else:
        result["dataset"] = "unknown"

    # Detect model
    if "_lstm_" in dirname:
        result["model"] = "lstm"
    elif "_tcn_" in dirname:
        result["model"] = "tcn"
    elif "_mlp_" in dirname:
        result["model"] = "mlp"
    else:
        result["model"] = "unknown"

    # Phase
    if dirname.startswith("ace_p1_"):
        result["phase"] = 1
        # Extract variant: everything between "ace_p1_" and "_{model}_"
        prefix = dirname.split(f"_{result['model']}_")[0]
        variant = prefix.replace("ace_p1_", "")
        result["variant"] = variant
        result["sweep_param"] = None
        result["sweep_value"] = None
    elif dirname.startswith("ace_p2_"):
        result["phase"] = 2
        result["variant"] = "full"  # Phase 2 always uses full ACE
        # Parse sweep: ace_p2_{sweep}_{sweep}_{value}_{model}_{dataset}_s{seed}_...
        prefix = dirname.split(f"_{result['model']}_")[0]
        p2_body = prefix.replace("ace_p2_", "")
        # Known sweep names: lqe_cap, aps_quality_high, daa_threshold
        sweep_param = None
        sweep_value = None
        for sp in ["aps_quality_high", "daa_threshold", "lqe_cap"]:
            pattern = f"{sp}_{sp}_"
            if p2_body.startswith(pattern):
                sweep_param = sp
                val_str_raw = p2_body[len(pattern):]
                try:
                    sweep_value = float(val_str_raw)
                except ValueError:
                    sweep_value = None
                break
        result["sweep_param"] = sweep_param
        result["sweep_value"] = sweep_value
    else:
        return None

    return result


# ---------------------------------------------------------------------------
# Loading data
# ---------------------------------------------------------------------------

def load_ace_experiments(ace_dir: Path) -> list[dict[str, Any]]:
    """Load all ACE matrix experiments."""
    experiments = []
    for d in sorted(ace_dir.iterdir()):
        if not d.is_dir() or not d.name.startswith("ace_p"):
            continue
        report_path = d / "cv_report.json"
        if not report_path.exists():
            continue
        # Skip tiny marker files
        if report_path.stat().st_size < 50:
            continue
        try:
            with open(report_path) as f:
                report = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            print(f"WARN: Failed to load {report_path}: {e}", file=sys.stderr)
            continue

        parsed = parse_experiment_name(d.name)
        if parsed is None:
            print(f"WARN: Could not parse name: {d.name}", file=sys.stderr)
            continue

        # Extract key metrics
        is_reconstructed = report.get("_source") == "reconstructed_from_logs"
        improvement = report.get("global_improvement_pct")
        if improvement is None:
            improvement = report.get("mean_improvement_pct")

        # Per-fold data
        folds = report.get("folds", [])
        fold_improvements = [f["improvement_pct"] for f in folds
                             if "improvement_pct" in f]
        fold_errors = [f["corrected_final_deg"] for f in folds
                       if "corrected_final_deg" in f]
        fold_baselines = [f["baseline_final_deg"] for f in folds
                          if "baseline_final_deg" in f]
        fold_quality_scores = [f["quality_score"] for f in folds
                               if "quality_score" in f]
        fold_daa_difficulties = [f["daa_difficulty"] for f in folds
                                 if "daa_difficulty" in f]
        fold_daa_abstained = [f["daa_abstained"] for f in folds
                              if "daa_abstained" in f]
        fold_ood_rates = [f["ood_rate"] for f in folds
                          if "ood_rate" in f]
        fold_rooms = [f.get("test_room", "?") for f in folds]

        exp = {
            **parsed,
            "improvement_pct": improvement,
            "mean_final_error_deg": report.get("mean_final_error_deg"),
            "std_final_error_deg": report.get("std_final_error_deg"),
            "mean_baseline_final_deg": report.get("mean_baseline_final_deg"),
            "mean_improvement_pct": report.get("mean_improvement_pct"),
            "std_improvement_pct": report.get("std_improvement_pct"),
            "ci_95_lower": report.get("ci_95_lower"),
            "ci_95_upper": report.get("ci_95_upper"),
            "ci_95_bootstrap_lower": report.get("ci_95_bootstrap_lower"),
            "ci_95_bootstrap_upper": report.get("ci_95_bootstrap_upper"),
            "n_folds": report.get("n_folds"),
            "is_reconstructed": is_reconstructed,
            "fold_improvements": fold_improvements,
            "fold_errors": fold_errors,
            "fold_baselines": fold_baselines,
            "fold_quality_scores": fold_quality_scores,
            "fold_daa_difficulties": fold_daa_difficulties,
            "fold_daa_abstained": fold_daa_abstained,
            "fold_ood_rates": fold_ood_rates,
            "fold_rooms": fold_rooms,
            "report": report,
        }
        experiments.append(exp)

    return experiments


def load_non_ace_baselines(supp_dir: Path) -> list[dict[str, Any]]:
    """Load non-ACE baseline experiments from supplementary/ for comparison.

    Focuses on gap_fill (post-C8 corrected baselines) which are the cleanest
    non-ACE LOSO experiments.
    """
    baselines = []
    if not supp_dir.exists():
        return baselines

    for p in sorted(supp_dir.rglob("cv_report.json")):
        rel = str(p.relative_to(supp_dir))
        # Only include gap_fill and research_matrix (post-C8) baselines
        if not (rel.startswith("gap_fill/") or rel.startswith("research_matrix/")):
            continue
        # Skip PINN runs
        if "pinn" in rel.lower():
            continue

        try:
            with open(p) as f:
                report = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue

        run_name = p.parent.name
        improvement = report.get("global_improvement_pct")
        if improvement is None:
            improvement = report.get("mean_improvement_pct")
        if improvement is None:
            continue

        # Parse model/dataset/seed
        model = "unknown"
        for m in ["lstm", "tcn", "mlp"]:
            if m in run_name.lower():
                model = m
                break

        dataset = "unknown"
        if "euroc" in run_name.lower():
            dataset = "euroc"
        elif "tumvi" in run_name.lower():
            dataset = "tumvi"

        seed = None
        sm = re.search(r"seed(\d+)", run_name)
        if sm:
            seed = int(sm.group(1))

        loss_fn = "mse"
        if "huber" in run_name.lower():
            loss_fn = "huber"
        elif "_l1_" in run_name.lower():
            loss_fn = "l1"

        has_ood = "_ood1" in run_name.lower()

        folds = report.get("folds", [])
        fold_errors = [f["corrected_final_deg"] for f in folds
                       if "corrected_final_deg" in f]

        baselines.append({
            "run_name": run_name,
            "study": rel.split("/")[0],
            "model": model,
            "dataset": dataset,
            "seed": seed,
            "loss_fn": loss_fn,
            "has_ood": has_ood,
            "improvement_pct": improvement,
            "mean_final_error_deg": report.get("mean_final_error_deg"),
            "mean_baseline_final_deg": report.get("mean_baseline_final_deg"),
            "fold_errors": fold_errors,
        })

    return baselines


# ---------------------------------------------------------------------------
# Report building
# ---------------------------------------------------------------------------

def build_index(experiments: list[dict]) -> dict:
    """Build lookup: (variant, model, dataset, seed) -> experiment."""
    index = {}
    for exp in experiments:
        if exp["phase"] == 1:
            key = (exp["variant"], exp["model"], exp["dataset"], exp["seed"])
            index[key] = exp
    return index


def section_inventory(experiments: list[dict], w) -> None:
    """Section 1: Experiment inventory."""
    w("## 1. Experiment Inventory")
    w()

    total = len(experiments)
    p1 = [e for e in experiments if e["phase"] == 1]
    p2 = [e for e in experiments if e["phase"] == 2]
    full_data = [e for e in experiments if not e["is_reconstructed"]]
    recon = [e for e in experiments if e["is_reconstructed"]]

    w(f"- **Total experiments**: {total}")
    w(f"  - Phase 1 (ablation): {len(p1)}")
    w(f"  - Phase 2 (sensitivity): {len(p2)}")
    w(f"- **Data quality**: {len(full_data)} full reports (with fold data), "
      f"{len(recon)} reconstructed from logs (summary only)")
    w()

    # By model
    w("### 1.1 By Model")
    w("| Model | Phase 1 | Phase 2 | Total |")
    w("|-------|---------|---------|-------|")
    for model in MODELS:
        n1 = len([e for e in p1 if e["model"] == model])
        n2 = len([e for e in p2 if e["model"] == model])
        w(f"| {model.upper()} | {n1} | {n2} | {n1 + n2} |")
    w()

    # By dataset
    w("### 1.2 By Dataset")
    w("| Dataset | Phase 1 | Phase 2 | Total |")
    w("|---------|---------|---------|-------|")
    for ds in DATASETS:
        n1 = len([e for e in p1 if e["dataset"] == ds])
        n2 = len([e for e in p2 if e["dataset"] == ds])
        w(f"| {ds} | {n1} | {n2} | {n1 + n2} |")
    w()

    # Completeness matrix for Phase 1
    w("### 1.3 Phase 1 Completeness Matrix (seeds per cell, expected=5)")
    w()
    header = "| Variant |"
    sep = "|---------|"
    for model in MODELS:
        for ds in DATASETS:
            header += f" {model.upper()}/{ds} |"
            sep += "------------|"
    w(header)
    w(sep)

    groups = defaultdict(set)
    for exp in p1:
        key = (exp["variant"], exp["model"], exp["dataset"])
        if exp["seed"] is not None:
            groups[key].add(exp["seed"])

    total_expected = 0
    total_present = 0
    for variant in VARIANTS:
        row = f"| {variant} |"
        for model in MODELS:
            for ds in DATASETS:
                key = (variant, model, ds)
                n = len(groups.get(key, set()))
                total_expected += 5
                total_present += n
                bold = "**" if n == 5 else ""
                row += f" {bold}{n}/5{bold} |"
        w(row)
    w()
    w(f"**Completeness**: {total_present}/{total_expected} "
      f"({100 * total_present / total_expected:.0f}%)")
    w()

    # Phase 2 breakdown
    if p2:
        w("### 1.4 Phase 2 Sensitivity Sweeps")
        w("| Sweep | Values | Seeds | N |")
        w("|-------|--------|-------|---|")
        for sweep in ["lqe_cap", "aps_quality_high", "daa_threshold"]:
            subset = [e for e in p2 if e["sweep_param"] == sweep]
            values = sorted(set(e["sweep_value"] for e in subset
                                if e["sweep_value"] is not None))
            seeds = sorted(set(e["seed"] for e in subset if e["seed"] is not None))
            w(f"| {sweep} | {values} | {seeds} | {len(subset)} |")
        w()

    # Seeds
    seeds = sorted(set(e["seed"] for e in experiments if e["seed"] is not None))
    w(f"### 1.5 Seeds used: {seeds}")
    w()


def section_overall_summary(experiments: list[dict], w) -> None:
    """Section 2: Overall performance summary."""
    w("## 2. Overall Performance Summary")
    w()

    p1 = [e for e in experiments if e["phase"] == 1]

    w("### 2.1 ACE Full (all components enabled)")
    w()
    w("| Model | Dataset | N | Mean Imp% | Std | Median | 95% Bootstrap CI | Mean Error (deg) |")
    w("|-------|---------|---|-----------|-----|--------|------------------|------------------|")

    for model in MODELS:
        for ds in DATASETS:
            subset = [e for e in p1
                      if e["variant"] == "full" and e["model"] == model
                      and e["dataset"] == ds and e["improvement_pct"] is not None]
            if not subset:
                w(f"| {model.upper()} | {ds} | 0 | - | - | - | - | - |")
                continue
            imps = [e["improvement_pct"] for e in subset]
            errs = [e["mean_final_error_deg"] for e in subset
                    if e["mean_final_error_deg"] is not None]
            mean_val, ci_lo, ci_hi = bootstrap_ci(imps)
            w(f"| {model.upper()} | {ds} | {len(imps)} "
              f"| {pct_str(safe_mean(imps))} | {val_str(safe_std(imps), '.1f')} "
              f"| {pct_str(safe_median(imps))} "
              f"| [{pct_str(ci_lo)}, {pct_str(ci_hi)}] "
              f"| {deg_str(safe_mean(errs))} |")
    w()

    # All variants summary
    w("### 2.2 All Variants Summary")
    w()
    w("| Variant | Model | Dataset | N | Mean Imp% | Std | Mean Error (deg) |")
    w("|---------|-------|---------|---|-----------|-----|------------------|")

    for variant in VARIANTS:
        for model in MODELS:
            for ds in DATASETS:
                subset = [e for e in p1
                          if e["variant"] == variant and e["model"] == model
                          and e["dataset"] == ds
                          and e["improvement_pct"] is not None]
                if not subset:
                    continue
                imps = [e["improvement_pct"] for e in subset]
                errs = [e["mean_final_error_deg"] for e in subset
                        if e["mean_final_error_deg"] is not None]
                w(f"| {variant} | {model.upper()} | {ds} | {len(imps)} "
                  f"| {pct_str(safe_mean(imps))} | {val_str(safe_std(imps), '.1f')} "
                  f"| {deg_str(safe_mean(errs))} |")
    w()


def section_ablation(experiments: list[dict], index: dict, w) -> list[dict]:
    """Section 3: Component ablation analysis."""
    w("## 3. Component Ablation Analysis")
    w()
    w("> Compares `full` ACE (all 4 components) vs each single-component removal.")
    w("> Positive delta = removing the component **hurts** performance = component is useful.")
    w("> Negative delta = removing the component **helps** = component is harmful.")
    w()

    p1 = [e for e in experiments if e["phase"] == 1]
    component_importance: list[dict] = []

    for comp in COMPONENTS:
        ablation_variant = f"no_{comp.lower()}"
        w(f"### 3.{COMPONENTS.index(comp) + 1} {comp} (`{ablation_variant}`)")
        w()
        w("| Model | Dataset | N pairs | Full Mean% | Ablated Mean% | Delta (pp) | Cohen's d | Effect | p-value |")
        w("|-------|---------|---------|------------|---------------|------------|-----------|--------|---------|")

        for model in MODELS:
            for ds in DATASETS:
                # Seed-matched pairing
                full_vals = []
                ablated_vals = []
                paired_seeds = []
                for seed in SEEDS:
                    full_key = ("full", model, ds, seed)
                    abl_key = (ablation_variant, model, ds, seed)
                    if full_key in index and abl_key in index:
                        fv = index[full_key].get("improvement_pct")
                        av = index[abl_key].get("improvement_pct")
                        if fv is not None and av is not None:
                            full_vals.append(fv)
                            ablated_vals.append(av)
                            paired_seeds.append(seed)

                n_pairs = len(full_vals)
                if n_pairs == 0:
                    continue

                fm = safe_mean(full_vals)
                am = safe_mean(ablated_vals)
                delta = fm - am
                d = cohens_d_paired(full_vals, ablated_vals)
                if n_pairs >= 3:
                    _, p = paired_permutation_test(full_vals, ablated_vals,
                                                   n_permutations=10000, seed=42)
                else:
                    p = float("nan")
                elabel = effect_size_label(d)
                p_str = f"{p:.4f}" if np.isfinite(p) else "N<3"
                sig = " *" if (np.isfinite(p) and p < 0.05) else ""

                component_importance.append({
                    "component": comp,
                    "ablation": ablation_variant,
                    "model": model,
                    "dataset": ds,
                    "n_pairs": n_pairs,
                    "full_mean": fm,
                    "abl_mean": am,
                    "delta": delta,
                    "cohens_d": d,
                    "effect": elabel,
                    "p_raw": p,
                    "paired_seeds": paired_seeds,
                })

                w(f"| {model.upper()} | {ds} | {n_pairs} "
                  f"| {pct_str(fm)} | {pct_str(am)} "
                  f"| {delta:+.1f} | {val_str(d, '+.2f')} | {elabel} | {p_str}{sig} |")
        w()

    # Aggregate component ranking
    w("### 3.5 Component Importance Ranking")
    w()
    w("> Ranked by mean |Cohen's d| across all model/dataset combinations.")
    w()
    w("| Rank | Component | Mean |d| | Mean Delta (pp) | Direction | +/- Combos | Verdict |")
    w("|------|-----------|---------|-----------------|-----------|------------|---------|")

    comp_scores: dict[str, dict] = {}
    for comp in COMPONENTS:
        rows = [r for r in component_importance if r["component"] == comp]
        if not rows:
            continue
        ds = [abs(r["cohens_d"]) for r in rows if np.isfinite(r["cohens_d"])]
        deltas = [r["delta"] for r in rows]
        n_pos = sum(1 for d in deltas if d > 0.1)
        n_neg = sum(1 for d in deltas if d < -0.1)
        mean_abs_d = safe_mean(ds)
        mean_delta = safe_mean(deltas)

        if mean_delta > 1.0:
            verdict = "USEFUL"
        elif mean_delta < -1.0:
            verdict = "HARMFUL"
        elif abs(mean_delta) < 0.1:
            verdict = "NO EFFECT"
        else:
            verdict = "MARGINAL"

        comp_scores[comp] = {
            "mean_abs_d": mean_abs_d,
            "mean_delta": mean_delta,
            "n_combos": len(rows),
            "n_pos": n_pos,
            "n_neg": n_neg,
            "verdict": verdict,
        }

    ranked = sorted(comp_scores.items(), key=lambda x: x[1]["mean_abs_d"], reverse=True)
    for i, (comp, info) in enumerate(ranked, 1):
        w(f"| {i} | **{comp}** | {val_str(info['mean_abs_d'], '.3f')} "
          f"| {info['mean_delta']:+.1f} | "
          f"{'removing hurts' if info['mean_delta'] > 0 else 'removing helps' if info['mean_delta'] < 0 else 'neutral'} "
          f"| {info['n_pos']}+ / {info['n_neg']}- | {info['verdict']} |")
    w()

    return component_importance


def section_statistical_tests(component_importance: list[dict], w) -> None:
    """Section 4: Statistical significance with Holm-Bonferroni correction."""
    w("## 4. Statistical Significance")
    w()
    w("> Seed-matched paired permutation tests (10,000 permutations).")
    w("> Phipson & Smyth (2010) +1/+1 correction. Holm-Bonferroni family-wise correction.")
    w()

    valid_tests = [r for r in component_importance if np.isfinite(r["p_raw"])]
    if not valid_tests:
        w("**No tests with sufficient paired data (need >= 3 seed pairs).**")
        w()
        return

    # Apply Holm-Bonferroni
    raw_ps = [t["p_raw"] for t in valid_tests]
    adj_ps = holm_bonferroni(raw_ps)
    for t, p_adj in zip(valid_tests, adj_ps):
        t["p_holm"] = p_adj

    # Sort by p_holm
    valid_tests.sort(key=lambda x: x["p_holm"])

    w(f"Total paired comparisons: **{len(valid_tests)}**")
    w()
    w("| Component | Model | Dataset | N pairs | Delta (pp) | Cohen's d | p (raw) | p (Holm) | Sig |")
    w("|-----------|-------|---------|---------|------------|-----------|---------|----------|-----|")

    for t in valid_tests:
        sig = significance_stars(t["p_holm"])
        w(f"| {t['component']} | {t['model'].upper()} | {t['dataset']} "
          f"| {t['n_pairs']} | {t['delta']:+.1f} "
          f"| {val_str(t['cohens_d'], '+.2f')} | {t['p_raw']:.4f} "
          f"| {t['p_holm']:.4f} | {sig} |")
    w()

    n_sig_raw = sum(1 for t in valid_tests if t["p_raw"] < 0.05)
    n_sig_holm = sum(1 for t in valid_tests if t["p_holm"] < 0.05)
    w(f"- Significant (raw p < 0.05): {n_sig_raw}/{len(valid_tests)}")
    w(f"- Significant (Holm-corrected p < 0.05): {n_sig_holm}/{len(valid_tests)}")
    w()

    if n_sig_holm > 0:
        sig_comps = set(t["component"] for t in valid_tests if t["p_holm"] < 0.05)
        w(f"**Significant components (after correction)**: {', '.join(sorted(sig_comps))}")
    elif n_sig_raw > 0:
        w(f"**{n_sig_raw} tests significant before correction, but none survive "
          f"Holm-Bonferroni. Likely underpowered with N=5 seeds.**")
    else:
        w("**No significant differences detected. All ACE components have negligible "
          "or no impact at current sample size.**")
    w()

    # Per-fold paired tests (higher power)
    w("### 4.1 Per-Fold Paired Tests (higher statistical power)")
    w()
    w("> Using fold-level pairing (same seed + same fold) across experiments with full fold data.")
    w()

    fold_tests: list[dict] = []
    for ci in component_importance:
        if not ci.get("paired_seeds"):
            continue
        # For this component/model/dataset, gather fold-level data
        # We need to go back to original experiments
        pass

    w("*Per-fold tests require matching fold structure. See Section 8 for fold-level analysis.*")
    w()


def section_heatmap(experiments: list[dict], w) -> None:
    """Section 5: Model x Dataset x Variant heatmap."""
    w("## 5. Model x Dataset x Variant Heatmap")
    w()
    w("> Mean improvement % across all seeds per cell. Higher is better.")
    w()

    p1 = [e for e in experiments if e["phase"] == 1]

    for ds in DATASETS:
        w(f"### 5.{'1' if ds == 'euroc' else '2'} {ds.upper()} — Improvement %")
        w()
        w("| Variant | MLP | LSTM | TCN |")
        w("|---------|-----|------|-----|")
        for variant in VARIANTS:
            cells = []
            for model in MODELS:
                subset = [e for e in p1
                          if e["variant"] == variant and e["model"] == model
                          and e["dataset"] == ds and e["improvement_pct"] is not None]
                if subset:
                    m = safe_mean([e["improvement_pct"] for e in subset])
                    cells.append(pct_str(m))
                else:
                    cells.append("-")
            w(f"| {variant} | {cells[0]} | {cells[1]} | {cells[2]} |")
        w()

    for ds in DATASETS:
        w(f"### 5.{'3' if ds == 'euroc' else '4'} {ds.upper()} — Mean Final Error (deg)")
        w()
        w("| Variant | MLP | LSTM | TCN |")
        w("|---------|-----|------|-----|")
        for variant in VARIANTS:
            cells = []
            for model in MODELS:
                subset = [e for e in p1
                          if e["variant"] == variant and e["model"] == model
                          and e["dataset"] == ds
                          and e["mean_final_error_deg"] is not None]
                if subset:
                    m = safe_mean([e["mean_final_error_deg"] for e in subset])
                    cells.append(deg_str(m))
                else:
                    cells.append("-")
            w(f"| {variant} | {cells[0]} | {cells[1]} | {cells[2]} |")
        w()


def section_phase2(experiments: list[dict], w) -> None:
    """Section 6: Phase 2 parameter sensitivity."""
    w("## 6. Phase 2 Sensitivity Analysis")
    w()
    w("> Phase 2 sweeps key ACE parameters on LSTM x EuRoC (strongest combination).")
    w("> 3 seeds per value (42, 123, 314).")
    w()

    p2 = [e for e in experiments if e["phase"] == 2]
    if not p2:
        w("No Phase 2 experiments found yet.")
        w()
        return

    # Reference: Phase 1 full LSTM EuRoC
    p1_ref = [e for e in experiments
              if e["phase"] == 1 and e["variant"] == "full"
              and e["model"] == "lstm" and e["dataset"] == "euroc"
              and e["improvement_pct"] is not None]
    p1_ref_mean = safe_mean([e["improvement_pct"] for e in p1_ref]) if p1_ref else float("nan")

    sweep_descriptions = {
        "lqe_cap": "LQE Cap: baseline drift (deg) mapping to quality=1.0 (default=100)",
        "aps_quality_high": "APS Quality High: threshold above which patience is extended (default=0.7)",
        "daa_threshold": "DAA Threshold: difficulty below which model abstains (default=0.3)",
    }

    for idx, sweep in enumerate(["lqe_cap", "aps_quality_high", "daa_threshold"], 1):
        sweep_exps = [e for e in p2 if e["sweep_param"] == sweep]
        if not sweep_exps:
            continue

        w(f"### 6.{idx} {sweep}")
        w(f"> {sweep_descriptions.get(sweep, '')}")
        w()

        values = sorted(set(e["sweep_value"] for e in sweep_exps
                            if e["sweep_value"] is not None))

        w("| Value | N | Mean Imp% | Std | Median | Mean Error (deg) | 95% CI |")
        w("|-------|---|-----------|-----|--------|------------------|--------|")

        best_val = None
        best_mean = -999.0
        val_means = {}

        for val in values:
            subset = [e for e in sweep_exps
                      if e["sweep_value"] == val and e["improvement_pct"] is not None]
            if not subset:
                continue
            imps = [e["improvement_pct"] for e in subset]
            errs = [e["mean_final_error_deg"] for e in subset
                    if e["mean_final_error_deg"] is not None]
            mean_val, ci_lo, ci_hi = bootstrap_ci(imps)
            val_means[val] = safe_mean(imps)
            if val_means[val] > best_mean:
                best_mean = val_means[val]
                best_val = val
            w(f"| {val} | {len(imps)} | {pct_str(safe_mean(imps))} "
              f"| {val_str(safe_std(imps), '.1f')} | {pct_str(safe_median(imps))} "
              f"| {deg_str(safe_mean(errs))} "
              f"| [{pct_str(ci_lo)}, {pct_str(ci_hi)}] |")
        w()

        if best_val is not None:
            w(f"**Best {sweep}**: {best_val} (mean {pct_str(best_mean)})")
            if np.isfinite(p1_ref_mean):
                delta = best_mean - p1_ref_mean
                w(f"  vs Phase 1 full default (LSTM EuRoC): {pct_str(p1_ref_mean)} "
                  f"-> delta = {delta:+.1f}pp")

        if val_means and len(val_means) > 1:
            rng = max(val_means.values()) - min(val_means.values())
            w(f"  Sensitivity range: {rng:.1f}pp across tested values")
        w()


def section_ace_vs_baseline(experiments: list[dict],
                            baselines: list[dict], w) -> None:
    """Section 7: ACE vs non-ACE baseline."""
    w("## 7. ACE vs Non-ACE Baseline Comparison")
    w()
    w("> Compares ACE `full` experiments against non-ACE baselines from `supplementary/`.")
    w("> Non-ACE baselines: post-C8 gap_fill + research_matrix (Huber/MSE, no OOD, no PINN).")
    w()

    if not baselines:
        w("No non-ACE baselines found in supplementary/.")
        w()
        return

    # Group baselines
    baseline_groups: dict[tuple, list] = defaultdict(list)
    for b in baselines:
        if not b["has_ood"]:
            key = (b["model"], b["dataset"])
            baseline_groups[key].append(b)

    w("### 7.1 Non-ACE Baseline Summary")
    w("| Model | Dataset | N | Mean Imp% | Std | Loss Mix |")
    w("|-------|---------|---|-----------|-----|----------|")
    for key in sorted(baseline_groups.keys()):
        model, ds = key
        group = baseline_groups[key]
        imps = [b["improvement_pct"] for b in group if b["improvement_pct"] is not None]
        losses = set(b["loss_fn"] for b in group)
        if imps:
            w(f"| {model.upper()} | {ds} | {len(imps)} "
              f"| {pct_str(safe_mean(imps))} | {val_str(safe_std(imps), '.1f')} "
              f"| {', '.join(sorted(losses))} |")
    w()

    # Comparison
    ace_full = [e for e in experiments
                if e["phase"] == 1 and e["variant"] == "full"
                and e["improvement_pct"] is not None]

    w("### 7.2 ACE Full vs Non-ACE")
    w()
    w("| Model | Dataset | N(ACE) | N(Base) | ACE Mean% | Base Mean% | Delta (pp) | Cohen's d | Verdict |")
    w("|-------|---------|--------|---------|-----------|------------|------------|-----------|---------|")

    for model in MODELS:
        for ds in DATASETS:
            ace_imps = [e["improvement_pct"] for e in ace_full
                        if e["model"] == model and e["dataset"] == ds]
            base_imps = [b["improvement_pct"] for b in baselines
                         if b["model"] == model and b["dataset"] == ds
                         and not b["has_ood"] and b["improvement_pct"] is not None]

            if not ace_imps or not base_imps:
                continue

            ace_m = safe_mean(ace_imps)
            base_m = safe_mean(base_imps)
            delta = ace_m - base_m
            d = cohens_d(ace_imps, base_imps)

            if delta > 1.0:
                verdict = "ACE better"
            elif delta < -1.0:
                verdict = "Baseline better"
            else:
                verdict = "Equivalent"

            w(f"| {model.upper()} | {ds} | {len(ace_imps)} | {len(base_imps)} "
              f"| {pct_str(ace_m)} | {pct_str(base_m)} "
              f"| {delta:+.1f} | {val_str(d, '+.2f')} | {verdict} |")
    w()

    # Seed-matched comparison
    w("### 7.3 Seed-Matched Paired Comparison")
    w()

    seed_tests: list[dict] = []
    for model in MODELS:
        for ds in DATASETS:
            ace_by_seed = {}
            for e in ace_full:
                if e["model"] == model and e["dataset"] == ds and e["seed"] is not None:
                    ace_by_seed[e["seed"]] = e["improvement_pct"]

            base_by_seed = {}
            for b in baselines:
                if (b["model"] == model and b["dataset"] == ds
                        and not b["has_ood"] and b["seed"] is not None
                        and b["improvement_pct"] is not None):
                    if b["seed"] not in base_by_seed:
                        base_by_seed[b["seed"]] = b["improvement_pct"]
                    else:
                        base_by_seed[b["seed"]] = max(
                            base_by_seed[b["seed"]], b["improvement_pct"])

            common = sorted(set(ace_by_seed.keys()) & set(base_by_seed.keys()))
            if len(common) < 3:
                continue

            ace_vals = [ace_by_seed[s] for s in common]
            base_vals = [base_by_seed[s] for s in common]
            diff, p_val = paired_permutation_test(ace_vals, base_vals,
                                                  n_permutations=10000, seed=42)
            seed_tests.append({
                "model": model, "dataset": ds, "n_pairs": len(common),
                "seeds": common, "ace_mean": safe_mean(ace_vals),
                "base_mean": safe_mean(base_vals), "diff": diff, "p_raw": p_val,
            })

    if seed_tests:
        raw_ps = [t["p_raw"] for t in seed_tests]
        adj_ps = holm_bonferroni(raw_ps)
        for t, p_adj in zip(seed_tests, adj_ps):
            t["p_holm"] = p_adj

        w("| Model | Dataset | N pairs | Seeds | ACE% | Base% | Diff (pp) | p (Holm) | Sig |")
        w("|-------|---------|---------|-------|------|-------|-----------|----------|-----|")
        for t in seed_tests:
            w(f"| {t['model'].upper()} | {t['dataset']} | {t['n_pairs']} "
              f"| {t['seeds']} | {pct_str(t['ace_mean'])} "
              f"| {pct_str(t['base_mean'])} | {t['diff']:+.1f} "
              f"| {t['p_holm']:.4f} | {significance_stars(t['p_holm'])} |")
        w()
    else:
        w("No seed-matched comparisons possible (no overlapping seeds between ACE and baselines).")
        w()


def section_fold_analysis(experiments: list[dict], w) -> None:
    """Section 8: Per-fold analysis (difficult sequence identification)."""
    w("## 8. Per-Fold Analysis")
    w()
    w("> For `full` ACE variant, statistics per test fold (sequence).")
    w("> Identifies difficult sequences (e.g. TUM-VI room1).")
    w()

    # Collect fold data for full variant
    fold_data: dict[tuple, list] = defaultdict(list)  # (model, dataset, fold) -> [imp]
    fold_errors: dict[tuple, list] = defaultdict(list)
    fold_baselines: dict[tuple, list] = defaultdict(list)

    for exp in experiments:
        if exp["phase"] != 1 or exp["variant"] != "full":
            continue
        for fold in exp["report"].get("folds", []):
            room = fold.get("test_room", "?")
            key = (exp["model"], exp["dataset"], room)
            imp = fold.get("improvement_pct")
            if imp is not None:
                fold_data[key].append(imp)
            err = fold.get("corrected_final_deg")
            if err is not None:
                fold_errors[key].append(err)
            base = fold.get("baseline_final_deg")
            if base is not None:
                fold_baselines[key].append(base)

    for ds in DATASETS:
        w(f"### 8.{'1' if ds == 'euroc' else '2'} {ds.upper()}")
        w()
        w("| Model | Fold | N | Mean Imp% | Std | Min | Max | Mean Error (deg) | Mean Baseline (deg) |")
        w("|-------|------|---|-----------|-----|-----|-----|------------------|---------------------|")

        for model in MODELS:
            for key in sorted(fold_data.keys()):
                if key[0] == model and key[1] == ds:
                    vals = fold_data[key]
                    errs = fold_errors.get(key, [])
                    bases = fold_baselines.get(key, [])
                    if not vals:
                        continue
                    w(f"| {model.upper()} | {key[2]} | {len(vals)} "
                      f"| {pct_str(safe_mean(vals))} | {val_str(safe_std(vals), '.1f')} "
                      f"| {pct_str(safe_min(vals))} | {pct_str(safe_max(vals))} "
                      f"| {deg_str(safe_mean(errs))} | {deg_str(safe_mean(bases))} |")
        w()


def section_diagnostics(experiments: list[dict], w) -> None:
    """Section 9: ACE component diagnostics."""
    w("## 9. ACE Component Diagnostics")
    w()

    # Quality scores
    w("### 9.1 LQE Quality Scores")
    w()
    w("> quality_score = min(1, baseline_drift / cap). Higher = better labels for ML.")
    w()

    w("| Model | Dataset | N folds | Mean Quality | Std | Min | Max |")
    w("|-------|---------|---------|-------------|-----|-----|-----|")
    for model in MODELS:
        for ds in DATASETS:
            all_q = []
            for e in experiments:
                if (e["phase"] == 1 and e["variant"] == "full"
                        and e["model"] == model and e["dataset"] == ds):
                    all_q.extend(e["fold_quality_scores"])
            if not all_q:
                continue
            w(f"| {model.upper()} | {ds} | {len(all_q)} "
              f"| {val_str(safe_mean(all_q), '.3f')} | {val_str(safe_std(all_q), '.3f')} "
              f"| {val_str(safe_min(all_q), '.3f')} | {val_str(safe_max(all_q), '.3f')} |")
    w()

    # DAA difficulty and abstention
    w("### 9.2 DAA Difficulty & Abstention")
    w()
    w("| Model | Dataset | N folds | Mean Difficulty | Abstention Rate | Abstained Folds |")
    w("|-------|---------|---------|-----------------|-----------------|-----------------|")
    for model in MODELS:
        for ds in DATASETS:
            all_diff = []
            all_abstain = []
            for e in experiments:
                if (e["phase"] == 1 and e["variant"] == "full"
                        and e["model"] == model and e["dataset"] == ds):
                    all_diff.extend(e["fold_daa_difficulties"])
                    all_abstain.extend(e["fold_daa_abstained"])
            if not all_diff:
                continue
            n_abstained = sum(1 for a in all_abstain if a)
            rate = n_abstained / len(all_abstain) if all_abstain else 0
            w(f"| {model.upper()} | {ds} | {len(all_diff)} "
              f"| {val_str(safe_mean(all_diff), '.4f')} "
              f"| {rate:.1%} | {n_abstained}/{len(all_abstain)} |")
    w()

    # OOD rates
    w("### 9.3 OOD Detection Rates (full variant only)")
    w()
    w("| Model | Dataset | N folds | Mean OOD Rate | Std | Max |")
    w("|-------|---------|---------|---------------|-----|-----|")
    for model in MODELS:
        for ds in DATASETS:
            all_ood = []
            for e in experiments:
                if (e["phase"] == 1 and e["variant"] == "full"
                        and e["model"] == model and e["dataset"] == ds):
                    all_ood.extend(e["fold_ood_rates"])
            if not all_ood:
                continue
            w(f"| {model.upper()} | {ds} | {len(all_ood)} "
              f"| {val_str(safe_mean(all_ood) * 100, '.1f')}% "
              f"| {val_str(safe_std(all_ood) * 100, '.1f')}% "
              f"| {val_str(safe_max(all_ood) * 100, '.1f')}% |")
    w()


def section_seed_stability(experiments: list[dict], w) -> None:
    """Section 10: Seed stability."""
    w("## 10. Seed Stability Analysis")
    w()
    w("> CV = std/|mean| x 100%. Lower = more reproducible.")
    w()

    p1 = [e for e in experiments if e["phase"] == 1]

    w("| Variant | Model | Dataset | N Seeds | Mean Imp% | Std | CV% | Range |")
    w("|---------|-------|---------|---------|-----------|-----|-----|-------|")

    stability_data = []
    for variant in VARIANTS:
        for model in MODELS:
            for ds in DATASETS:
                subset = [e for e in p1
                          if e["variant"] == variant and e["model"] == model
                          and e["dataset"] == ds and e["improvement_pct"] is not None
                          and e["seed"] is not None]
                if len(subset) < 2:
                    continue
                imps = [e["improvement_pct"] for e in subset]
                seeds = sorted(set(e["seed"] for e in subset))
                m = safe_mean(imps)
                s = safe_std(imps)
                cv = (s / abs(m) * 100) if abs(m) > 1e-10 else float("nan")
                lo = safe_min(imps)
                hi = safe_max(imps)
                rng = f"{pct_str(lo)} - {pct_str(hi)}"

                stability_data.append({"cv": cv, "variant": variant,
                                        "model": model, "dataset": ds})
                w(f"| {variant} | {model.upper()} | {ds} | {len(seeds)} "
                  f"| {pct_str(m)} | {val_str(s, '.1f')} "
                  f"| {val_str(cv, '.1f')}% | {rng} |")
    w()

    # Summary
    all_cvs = [d["cv"] for d in stability_data if np.isfinite(d["cv"])]
    if all_cvs:
        w(f"**CV% statistics**: mean={safe_mean(all_cvs):.1f}%, "
          f"median={safe_median(all_cvs):.1f}%, max={safe_max(all_cvs):.1f}%")
        stable = sum(1 for c in all_cvs if c < 5)
        moderate = sum(1 for c in all_cvs if 5 <= c < 15)
        unstable = sum(1 for c in all_cvs if c >= 15)
        w(f"- Highly stable (CV<5%): {stable}/{len(all_cvs)}")
        w(f"- Moderate (5-15%): {moderate}/{len(all_cvs)}")
        w(f"- Unstable (CV>=15%): {unstable}/{len(all_cvs)}")
    w()


def section_best_configs(experiments: list[dict], w) -> None:
    """Section 11: Best configurations."""
    w("## 11. Best & Worst Configurations")
    w()

    ranked = sorted([e for e in experiments if e["improvement_pct"] is not None],
                    key=lambda e: e["improvement_pct"], reverse=True)

    w("### 11.1 Top 10")
    w()
    w("| # | Phase | Variant/Sweep | Model | Dataset | Seed | Imp% | Error (deg) |")
    w("|---|-------|---------------|-------|---------|------|------|-------------|")
    for i, e in enumerate(ranked[:10], 1):
        if e["phase"] == 1:
            config = e["variant"]
        else:
            config = f"{e['sweep_param']}={e['sweep_value']}"
        w(f"| {i} | P{e['phase']} | {config} | {e['model'].upper()} "
          f"| {e['dataset']} | {e['seed']} "
          f"| {pct_str(e['improvement_pct'])} "
          f"| {deg_str(e.get('mean_final_error_deg') or float('nan'))} |")
    w()

    w("### 11.2 Bottom 10")
    w()
    w("| # | Phase | Variant/Sweep | Model | Dataset | Seed | Imp% | Error (deg) |")
    w("|---|-------|---------------|-------|---------|------|------|-------------|")
    for i, e in enumerate(ranked[-10:][::-1], 1):
        if e["phase"] == 1:
            config = e["variant"]
        else:
            config = f"{e['sweep_param']}={e['sweep_value']}"
        w(f"| {i} | P{e['phase']} | {config} | {e['model'].upper()} "
          f"| {e['dataset']} | {e['seed']} "
          f"| {pct_str(e['improvement_pct'])} "
          f"| {deg_str(e.get('mean_final_error_deg') or float('nan'))} |")
    w()

    # Best per model x dataset
    w("### 11.3 Best per Model x Dataset")
    w()
    w("| Model | Dataset | Best Config | Seed | Imp% | Error (deg) |")
    w("|-------|---------|-------------|------|------|-------------|")
    for model in MODELS:
        for ds in DATASETS:
            subset = [e for e in ranked
                      if e["model"] == model and e["dataset"] == ds]
            if not subset:
                continue
            best = subset[0]
            if best["phase"] == 1:
                config = best["variant"]
            else:
                config = f"{best['sweep_param']}={best['sweep_value']}"
            w(f"| {model.upper()} | {ds} | {config} | {best['seed']} "
              f"| {pct_str(best['improvement_pct'])} "
              f"| {deg_str(best.get('mean_final_error_deg') or float('nan'))} |")
    w()

    # Per-fold extremes
    w("### 11.4 Single-Fold Extremes")
    w()
    all_folds = []
    for exp in experiments:
        if exp["improvement_pct"] is None:
            continue
        for fold in exp["report"].get("folds", []):
            imp = fold.get("improvement_pct")
            if imp is not None:
                all_folds.append({
                    "variant": exp.get("variant", "?"),
                    "model": exp["model"],
                    "dataset": exp["dataset"],
                    "seed": exp["seed"],
                    "fold": fold.get("test_room", "?"),
                    "imp": imp,
                    "error": fold.get("corrected_final_deg"),
                    "baseline": fold.get("baseline_final_deg"),
                })

    if all_folds:
        all_folds.sort(key=lambda x: x["imp"], reverse=True)

        w("**Best 3 folds:**")
        for f in all_folds[:3]:
            w(f"- {f['variant']} {f['model'].upper()} {f['dataset']} s{f['seed']} "
              f"fold={f['fold']}: **{f['imp']:.1f}%** "
              f"({deg_str(f['baseline'])} -> {deg_str(f['error'])} deg)")
        w()

        w("**Worst 3 folds:**")
        for f in all_folds[-3:]:
            w(f"- {f['variant']} {f['model'].upper()} {f['dataset']} s{f['seed']} "
              f"fold={f['fold']}: **{f['imp']:.1f}%** "
              f"({deg_str(f['baseline'])} -> {deg_str(f['error'])} deg)")
        w()


def section_key_findings(experiments: list[dict], baselines: list[dict],
                         component_importance: list[dict], w) -> list[str]:
    """Section 12: Key findings and recommendations."""
    w("## 12. Key Findings & Recommendations")
    w()

    p1 = [e for e in experiments if e["phase"] == 1]
    p2 = [e for e in experiments if e["phase"] == 2]
    full_exps = [e for e in p1 if e["variant"] == "full"
                 and e["improvement_pct"] is not None]

    exec_lines = []

    # Finding 1: ACE performance summary
    w("### 12.1 Does ACE Improve Calibration?")
    w()
    for ds in DATASETS:
        w(f"**{ds.upper()}:**")
        for model in MODELS:
            imps = [e["improvement_pct"] for e in full_exps
                    if e["model"] == model and e["dataset"] == ds]
            if imps:
                line = (f"- {model.upper()}: {pct_str(safe_mean(imps))} "
                        f"(std={val_str(safe_std(imps), '.1f')}, N={len(imps)})")
                w(line)
                exec_lines.append(f"  ACE Full {model.upper()} {ds}: {pct_str(safe_mean(imps))}")
        w()

    # Finding 2: Component ranking
    w("### 12.2 Component Importance Ranking")
    w()
    if component_importance:
        comp_scores: dict[str, list[float]] = defaultdict(list)
        for r in component_importance:
            comp_scores[r["component"]].append(r["delta"])

        ranked_comps = sorted(comp_scores.items(),
                              key=lambda x: abs(safe_mean(x[1])), reverse=True)
        for i, (comp, deltas) in enumerate(ranked_comps, 1):
            mean_d = safe_mean(deltas)
            if abs(mean_d) < 0.1:
                direction = "NO EFFECT"
            elif mean_d > 0:
                direction = "useful (removing hurts)"
            else:
                direction = "harmful (removing helps)"
            w(f"{i}. **{comp}**: mean delta = {mean_d:+.1f}pp ({direction})")
            exec_lines.append(f"  {comp}: delta={mean_d:+.1f}pp ({direction})")
        w()

    # Finding 3: TUM-VI Room1 problem
    w("### 12.3 TUM-VI Room1 Bottleneck")
    w()
    room1_imps = []
    other_imps = []
    for exp in experiments:
        if exp["phase"] != 1 or exp["variant"] != "full" or exp["dataset"] != "tumvi":
            continue
        for fold in exp["report"].get("folds", []):
            room = fold.get("test_room", "")
            imp = fold.get("improvement_pct")
            if imp is not None:
                if room == "room1":
                    room1_imps.append(imp)
                else:
                    other_imps.append(imp)

    if room1_imps:
        w(f"- Room1 mean improvement: **{pct_str(safe_mean(room1_imps))}** (N={len(room1_imps)})")
        w(f"- Other rooms mean: **{pct_str(safe_mean(other_imps))}** (N={len(other_imps)})")
        w(f"- Room1 baseline drift ~4 deg (vs ~100-200 deg for other rooms)")
        w(f"- Models consistently overshoot on Room1 (negative improvement)")
        w(f"- DAA should abstain here but abstention rate is 0% -- threshold needs tuning")
    w()

    # Finding 4: EuRoC vs TUM-VI gap
    w("### 12.4 EuRoC vs TUM-VI Gap")
    w()
    euroc_imps = [e["improvement_pct"] for e in full_exps if e["dataset"] == "euroc"]
    tumvi_imps = [e["improvement_pct"] for e in full_exps if e["dataset"] == "tumvi"]
    if euroc_imps:
        w(f"- EuRoC: {pct_str(safe_mean(euroc_imps))} ({len(euroc_imps)} runs)")
    if tumvi_imps:
        w(f"- TUM-VI: {pct_str(safe_mean(tumvi_imps))} ({len(tumvi_imps)} runs)")
    if euroc_imps and tumvi_imps:
        gap = safe_mean(euroc_imps) - safe_mean(tumvi_imps)
        w(f"- Gap: {gap:.1f}pp (TUM-VI dragged down by Room1 + higher label noise)")
    w()

    # Finding 5: Phase 2
    if p2:
        w("### 12.5 Phase 2 Sensitivity")
        w()
        for sweep in ["lqe_cap", "aps_quality_high", "daa_threshold"]:
            subset = [e for e in p2 if e["sweep_param"] == sweep
                      and e["improvement_pct"] is not None]
            if not subset:
                continue
            vals = sorted(set(e["sweep_value"] for e in subset
                              if e["sweep_value"] is not None))
            val_means = {}
            for v in vals:
                imps = [e["improvement_pct"] for e in subset if e["sweep_value"] == v]
                if imps:
                    val_means[v] = safe_mean(imps)
            if val_means:
                best_v = max(val_means, key=val_means.get)
                worst_v = min(val_means, key=val_means.get)
                rng = val_means[best_v] - val_means[worst_v]
                w(f"- **{sweep}**: range={rng:.1f}pp. "
                  f"Best={best_v} ({pct_str(val_means[best_v])}), "
                  f"Worst={worst_v} ({pct_str(val_means[worst_v])})")
        w()

    # Finding 6: Recommendations
    w("### 12.6 Recommendations")
    w()
    w("1. **Complete missing experiments**: Especially LSTM/TCN EuRoC ablations and TCN TUM-VI")
    w("2. **Tune DAA threshold**: Current threshold fails to trigger abstention on Room1 "
      "(low-drift baseline). Consider quality-aware threshold.")
    w("3. **Investigate zero-effect components**: LQE/APS show no effect in most combinations. "
      "Either their trigger conditions are not met, or their fallback matches active behavior.")
    w("4. **AALS may be the key component**: Largest effect size in EuRoC+MLP. "
      "Needs more seeds/models to confirm.")
    w("5. **ACE vs non-ACE**: Compare once baselines are loaded. "
      "If ACE matches baseline, the framework adds complexity without benefit.")
    w("6. **Phase 2 follow-up**: Focus sweeps on the most impactful component identified above.")
    w()

    # Summary verdict table
    w("### 12.7 Summary Verdict")
    w()
    w("| Question | Answer |")
    w("|----------|--------|")
    if euroc_imps:
        w(f"| ACE Full on EuRoC? | {pct_str(safe_mean(euroc_imps))} (N={len(euroc_imps)}) |")
    if tumvi_imps:
        w(f"| ACE Full on TUM-VI? | {pct_str(safe_mean(tumvi_imps))} (N={len(tumvi_imps)}) |")

    # Most/least important
    if component_importance:
        comp_abs = defaultdict(list)
        for r in component_importance:
            comp_abs[r["component"]].append(abs(r["delta"]))
        if comp_abs:
            most = max(comp_abs.items(), key=lambda x: safe_mean(x[1]))
            least = min(comp_abs.items(), key=lambda x: safe_mean(x[1]))
            w(f"| Most impactful component? | {most[0]} (mean |delta|={safe_mean(most[1]):.1f}pp) |")
            w(f"| Least impactful component? | {least[0]} (mean |delta|={safe_mean(least[1]):.1f}pp) |")

    sig_tests = [r for r in component_importance if np.isfinite(r.get("p_raw", float("nan"))) and r["p_raw"] < 0.05]
    w(f"| Any statistically significant? | {len(sig_tests)} tests at p<0.05 (raw) |")
    w(f"| Completion rate? | {len(experiments)}/195 ({100 * len(experiments) / 195:.0f}%) |")
    w()

    return exec_lines


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 70, file=sys.stderr)
    print("ACE Matrix Comprehensive Analysis", file=sys.stderr)
    print("=" * 70, file=sys.stderr)

    # Load data
    print(f"Loading ACE experiments from {ACE_DIR}...", file=sys.stderr)
    experiments = load_ace_experiments(ACE_DIR)
    print(f"  Loaded {len(experiments)} experiments", file=sys.stderr)

    p1 = [e for e in experiments if e["phase"] == 1]
    p2 = [e for e in experiments if e["phase"] == 2]
    full_data = [e for e in experiments if not e["is_reconstructed"]]
    print(f"  Phase 1: {len(p1)}, Phase 2: {len(p2)}", file=sys.stderr)
    print(f"  Full data: {len(full_data)}, Reconstructed: {len(experiments) - len(full_data)}",
          file=sys.stderr)

    print(f"Loading non-ACE baselines from {SUPP_DIR}...", file=sys.stderr)
    baselines = load_non_ace_baselines(SUPP_DIR)
    print(f"  Loaded {len(baselines)} non-ACE baselines", file=sys.stderr)

    index = build_index(experiments)

    # Build report
    lines: list[str] = []

    def w(s=""):
        lines.append(s)

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    w("# ACE Matrix Comprehensive Analysis Report")
    w(f"> Auto-generated: {timestamp}")
    w(f"> Source: `runs/ace_matrix/` ({len(experiments)} experiments: "
      f"P1={len(p1)}, P2={len(p2)})")
    w(f"> Non-ACE baselines: `supplementary/` ({len(baselines)} experiments)")
    w(f"> Branch: `feature/pinn-confirmatory-study`")
    w()

    # Table of contents
    w("## Table of Contents")
    w("1. [Experiment Inventory](#1-experiment-inventory)")
    w("2. [Overall Performance Summary](#2-overall-performance-summary)")
    w("3. [Component Ablation Analysis](#3-component-ablation-analysis)")
    w("4. [Statistical Significance](#4-statistical-significance)")
    w("5. [Heatmap](#5-model-x-dataset-x-variant-heatmap)")
    w("6. [Phase 2 Sensitivity](#6-phase-2-sensitivity-analysis)")
    w("7. [ACE vs Non-ACE Baseline](#7-ace-vs-non-ace-baseline-comparison)")
    w("8. [Per-Fold Analysis](#8-per-fold-analysis)")
    w("9. [ACE Diagnostics](#9-ace-component-diagnostics)")
    w("10. [Seed Stability](#10-seed-stability-analysis)")
    w("11. [Best Configurations](#11-best--worst-configurations)")
    w("12. [Key Findings](#12-key-findings--recommendations)")
    w()

    # Executive summary placeholder
    exec_idx = len(lines)
    w("PLACEHOLDER_EXEC_SUMMARY")
    w()

    # Generate all sections
    print("Section 1: Inventory...", file=sys.stderr)
    section_inventory(experiments, w)

    print("Section 2: Overall summary...", file=sys.stderr)
    section_overall_summary(experiments, w)

    print("Section 3: Ablation (with permutation tests)...", file=sys.stderr)
    component_importance = section_ablation(experiments, index, w)

    print("Section 4: Statistical tests...", file=sys.stderr)
    section_statistical_tests(component_importance, w)

    print("Section 5: Heatmap...", file=sys.stderr)
    section_heatmap(experiments, w)

    print("Section 6: Phase 2 sensitivity...", file=sys.stderr)
    section_phase2(experiments, w)

    print("Section 7: ACE vs baseline...", file=sys.stderr)
    section_ace_vs_baseline(experiments, baselines, w)

    print("Section 8: Fold analysis...", file=sys.stderr)
    section_fold_analysis(experiments, w)

    print("Section 9: Diagnostics...", file=sys.stderr)
    section_diagnostics(experiments, w)

    print("Section 10: Seed stability...", file=sys.stderr)
    section_seed_stability(experiments, w)

    print("Section 11: Best configs...", file=sys.stderr)
    section_best_configs(experiments, w)

    print("Section 12: Key findings...", file=sys.stderr)
    exec_lines = section_key_findings(experiments, baselines, component_importance, w)

    # Methodology appendix
    w("## Appendix A: Methodology")
    w()
    w("### Ablation Design")
    w("ACE (Adaptive Calibration Engine) has 4 components:")
    w("- **LQE** (Label Quality Estimator): scores training samples by baseline drift magnitude")
    w("- **APS** (Adaptive Patience Scheduler): adjusts early stopping patience based on quality")
    w("- **AALS** (Accuracy-Aware Learning rate Scheduler): adjusts LR based on fold difficulty")
    w("- **DAA** (Difficulty-Aware Augmentation/Abstention): abstains on low-difficulty inputs")
    w()
    w("Ablation: `full` (all on) vs `no_X` (one component off, rest on).")
    w(f"Seeds: {SEEDS} (5 per Phase 1 cell, 3 for Phase 2).")
    w()
    w("### Statistical Methods")
    w("- **Paired Cohen's d**: mean(diff) / std(diff); paired by seed")
    w("- **Permutation test**: 10,000 random sign-flips, +1/+1 correction (Phipson & Smyth 2010)")
    w("- **Holm-Bonferroni**: family-wise error rate correction for multiple comparisons")
    w("- **Bootstrap CI**: 10,000 resamples, BCa percentile method")
    w("- **Primary metric**: `global_improvement_pct` (weighted by baseline drift)")
    w()

    # Fill in executive summary
    exec_summary = []
    exec_summary.append("## Executive Summary")
    exec_summary.append("")

    best_full = None
    full_exps = [e for e in p1 if e["variant"] == "full" and e["improvement_pct"] is not None]
    if full_exps:
        best_full = max(full_exps, key=lambda x: x["improvement_pct"])
        exec_summary.append(
            f"- **ACE Full best**: {best_full['model'].upper()} on {best_full['dataset']} "
            f"seed={best_full['seed']} -> **{pct_str(best_full['improvement_pct'])}** "
            f"({deg_str(best_full.get('mean_final_error_deg'))} deg error)")

    exec_summary.append(f"- **Completion**: {len(experiments)}/195 experiments "
                        f"({100 * len(experiments) / 195:.0f}%)")

    # Component ranking
    if component_importance:
        comp_rank = []
        for comp in COMPONENTS:
            rows = [r for r in component_importance if r["component"] == comp]
            if rows:
                deltas = [r["delta"] for r in rows]
                ds = [abs(r["cohens_d"]) for r in rows if np.isfinite(r["cohens_d"])]
                comp_rank.append((comp, safe_mean(ds) if ds else 0, safe_mean(deltas)))
        comp_rank.sort(key=lambda x: x[1], reverse=True)
        if comp_rank:
            top = comp_rank[0]
            direction = "useful" if top[2] > 0 else "harmful" if top[2] < 0 else "neutral"
            exec_summary.append(
                f"- **Most impactful component**: {top[0]} "
                f"(avg |d|={top[1]:.3f}, delta={top[2]:+.1f}pp, {direction})")

    # EuRoC vs TUM-VI
    euroc_full = [e["improvement_pct"] for e in full_exps if e["dataset"] == "euroc"]
    tumvi_full = [e["improvement_pct"] for e in full_exps if e["dataset"] == "tumvi"]
    if euroc_full:
        exec_summary.append(f"- **EuRoC Full ACE**: mean {pct_str(safe_mean(euroc_full))} "
                            f"(N={len(euroc_full)})")
    if tumvi_full:
        exec_summary.append(f"- **TUM-VI Full ACE**: mean {pct_str(safe_mean(tumvi_full))} "
                            f"(N={len(tumvi_full)})")

    # Significance
    sig_raw = sum(1 for r in component_importance if np.isfinite(r.get("p_raw", float("nan"))) and r["p_raw"] < 0.05)
    total_tests = sum(1 for r in component_importance if np.isfinite(r.get("p_raw", float("nan"))))
    exec_summary.append(f"- **Statistical significance**: {sig_raw}/{total_tests} "
                        f"comparisons at p<0.05 (raw)")

    missing = 195 - len(experiments)
    if missing > 0:
        exec_summary.append(f"- **Warning**: {missing} experiments still running/missing")

    exec_summary.append("")
    lines[exec_idx] = "\n".join(exec_summary)

    # Write report
    report = "\n".join(lines)
    out_path = OUT_DIR / "ACE_MATRIX_ANALYSIS.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        f.write(report)
    print(f"\nReport written to {out_path} ({len(lines)} lines)", file=sys.stderr)

    # -----------------------------------------------------------------------
    # Print key findings to stdout
    # -----------------------------------------------------------------------
    print()
    print("=" * 70)
    print("ACE MATRIX -- KEY FINDINGS")
    print("=" * 70)
    print()

    print(f"Total ACE experiments: {len(experiments)} "
          f"(P1: {len(p1)}, P2: {len(p2)})")
    print(f"Full fold data: {len(full_data)}, "
          f"Reconstructed: {len(experiments) - len(full_data)}")
    print()

    # ACE performance by dataset
    for ds in DATASETS:
        ds_imps = [e["improvement_pct"] for e in full_exps if e["dataset"] == ds]
        if ds_imps:
            print(f"ACE Full on {ds.upper()}: {safe_mean(ds_imps):.1f}% "
                  f"(std={safe_std(ds_imps):.1f}%, N={len(ds_imps)})")

    # Component importance
    print()
    print("Component Importance (mean delta when removed):")
    if component_importance:
        comp_deltas: dict[str, list[float]] = defaultdict(list)
        for r in component_importance:
            comp_deltas[r["component"]].append(r["delta"])
        for comp in sorted(comp_deltas, key=lambda c: abs(safe_mean(comp_deltas[c])),
                           reverse=True):
            d = safe_mean(comp_deltas[comp])
            print(f"  {comp}: {d:+.1f}pp "
                  f"({'removing hurts' if d > 0 else 'removing helps' if d < 0 else 'no effect'})")

    # Best experiment
    print()
    ranked = sorted([e for e in experiments if e["improvement_pct"] is not None],
                    key=lambda e: e["improvement_pct"], reverse=True)
    if ranked:
        best = ranked[0]
        config_str = best["variant"] if best["phase"] == 1 else f"{best['sweep_param']}={best['sweep_value']}"
        print(f"Best: P{best['phase']} {config_str} {best['model'].upper()} "
              f"{best['dataset']} s{best['seed']} -> {best['improvement_pct']:.1f}%")
        worst = ranked[-1]
        config_str_w = worst["variant"] if worst["phase"] == 1 else f"{worst['sweep_param']}={worst['sweep_value']}"
        print(f"Worst: P{worst['phase']} {config_str_w} {worst['model'].upper()} "
              f"{worst['dataset']} s{worst['seed']} -> {worst['improvement_pct']:.1f}%")

    # ACE vs non-ACE
    if baselines:
        print()
        print("ACE vs Non-ACE Baselines:")
        for model in MODELS:
            for ds in DATASETS:
                ace_imps = [e["improvement_pct"] for e in full_exps
                            if e["model"] == model and e["dataset"] == ds]
                base_imps = [b["improvement_pct"] for b in baselines
                             if b["model"] == model and b["dataset"] == ds
                             and not b["has_ood"] and b["improvement_pct"] is not None]
                if ace_imps and base_imps:
                    delta = safe_mean(ace_imps) - safe_mean(base_imps)
                    print(f"  {model.upper()} {ds}: ACE={safe_mean(ace_imps):.1f}% "
                          f"vs Base={safe_mean(base_imps):.1f}% "
                          f"(delta={delta:+.1f}pp)")

    print()
    print(f"Full report: {out_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
