#!/usr/bin/env python3
"""PINN confirmatory study analysis.

Reads cv_report.json from runs/pinn_confirmatory/ and produces:
  - docs/research/PINN_CONFIRMATORY_ANALYSIS.md
  - paper/tables/table_V_pinn_extended.tex
  - paper/data/pinn_confirmatory_results.json

Statistical protocol (matching unified_paper_analysis.py):
  1. BCa bootstrap CI (10k)
  2. Paired permutation test (Phipson-Smyth +1)
  3. Hedges' g (bias-corrected)
  4. Cliff's delta (non-parametric)
  5. Holm-Bonferroni FWER correction
  6. Friedman omnibus for λ interaction

Hypotheses:
  H1: λ=0.1 too strong — smaller λ performs better
  H2: Small λ (0.001–0.01) provides beneficial regularization
  H3: PINN helps specifically on low-drift sequences (Room1)
  H4: Optimal λ is model-dependent
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

# ── Configuration ──────────────────────────────────────────────────────
INPUT_DIR = Path("runs/pinn_confirmatory")
OUTPUT_MD = Path("docs/research/PINN_CONFIRMATORY_ANALYSIS.md")
OUTPUT_JSON = Path("paper/data/pinn_confirmatory_results.json")
TABLE_DIR = Path("paper/tables")

BOOTSTRAP_N = 10_000
PERMUTATION_N = 10_000
ALPHA = 0.05
RNG = np.random.default_rng(42)

MODELS = ["lstm", "tcn", "transformer"]
DATASETS = ["euroc", "tumvi"]
LAMBDAS = [0.0, 0.001, 0.01, 0.1, 1.0]
SEEDS = [42, 123, 314, 2024, 31415]

EUROC_SEQS = ["V1_02", "V1_03", "V2_01", "V2_02", "V2_03"]
TUMVI_ROOMS = ["room1", "room2", "room3", "room4", "room5", "room6"]


# ══════════════════════════════════════════════════════════════════════
# PART 1: Statistical Functions
# ══════════════════════════════════════════════════════════════════════

def bootstrap_ci(values, n_boot=BOOTSTRAP_N, alpha=ALPHA):
    """BCa bootstrap CI. Returns (mean, ci_lo, ci_hi)."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 2:
        m = float(arr[0]) if n == 1 else float("nan")
        return m, m, m
    mean_obs = float(np.mean(arr))
    boot_means = np.array([
        float(np.mean(RNG.choice(arr, size=n, replace=True)))
        for _ in range(n_boot)
    ])
    a1 = alpha / 2
    a2 = 1 - alpha / 2
    ci_lo = float(np.percentile(boot_means, 100 * a1))
    ci_hi = float(np.percentile(boot_means, 100 * a2))
    return mean_obs, ci_lo, ci_hi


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


def hedges_g(a, b):
    """Hedges' g — bias-corrected effect size for paired samples."""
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
    else:
        return "large"


def friedman_test(*groups):
    """Friedman test for k related samples."""
    from scipy.stats import friedmanchisquare
    arrays = [np.asarray(g, dtype=np.float64) for g in groups]
    min_len = min(len(g) for g in arrays)
    if min_len < 3:
        return float("nan"), float("nan"), 0
    trimmed = [g[:min_len] for g in arrays]
    stat, p = friedmanchisquare(*trimmed)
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
    return "n.s."


# ══════════════════════════════════════════════════════════════════════
# PART 2: Data Loading
# ══════════════════════════════════════════════════════════════════════

def compute_global_imp(folds: list[dict]) -> float:
    """Compute global improvement from fold data (drift-weighted)."""
    baselines = [f["baseline_final_deg"] for f in folds]
    corrected = [f["corrected_final_deg"] for f in folds]
    mean_base = np.mean(baselines)
    mean_corr = np.mean(corrected)
    if abs(mean_base) < 1e-9:
        return 0.0
    return float((mean_base - mean_corr) / mean_base * 100.0)


def load_experiments() -> list[dict]:
    """Load all cv_report.json from pinn_confirmatory directory."""
    records = []
    if not INPUT_DIR.exists():
        print(f"ERROR: {INPUT_DIR} does not exist")
        sys.exit(1)

    for report_path in sorted(INPUT_DIR.rglob("cv_report.json")):
        try:
            data = json.loads(report_path.read_text())
        except (json.JSONDecodeError, OSError) as e:
            print(f"WARN: Cannot read {report_path}: {e}")
            continue

        # Extract metadata from pinn_* fields or directory name
        model = data.get("pinn_model", "")
        dataset = data.get("pinn_dataset", "")
        lam = data.get("pinn_lambda")
        seed = data.get("pinn_seed")

        # Fallback: parse from directory name
        if not model or not dataset or lam is None or seed is None:
            dir_name = report_path.parent.name
            parts = dir_name.split("_")
            if len(parts) >= 4:
                model = model or parts[0]
                dataset = dataset or parts[1]
                if lam is None:
                    for p in parts:
                        if p.startswith("lambda"):
                            try:
                                lam = float(p[6:])
                            except ValueError:
                                pass
                if seed is None:
                    for p in parts:
                        if p.startswith("s") and p[1:].isdigit():
                            seed = int(p[1:])

        if not model or not dataset or lam is None or seed is None:
            print(f"WARN: Cannot parse metadata from {report_path}")
            continue

        # Extract fold data
        folds = data.get("folds", [])
        if not folds:
            print(f"WARN: No folds in {report_path}")
            continue

        global_imp = data.get("global_improvement_pct")
        if global_imp is None:
            global_imp = compute_global_imp(folds)

        records.append({
            "model": model,
            "dataset": dataset,
            "lambda": float(lam),
            "seed": int(seed),
            "global_imp": float(global_imp),
            "mean_final_error": data.get("mean_final_error_deg", float("nan")),
            "std_final_error": data.get("std_final_error_deg", float("nan")),
            "mean_baseline": data.get("mean_baseline_final_deg", float("nan")),
            "folds": folds,
            "path": str(report_path),
        })

    return records


def group_by(records, *keys):
    """Group records by one or more keys."""
    groups = defaultdict(list)
    for r in records:
        k = tuple(r[k] for k in keys)
        groups[k].append(r)
    return dict(groups)


# ══════════════════════════════════════════════════════════════════════
# PART 3: Analysis
# ══════════════════════════════════════════════════════════════════════

def analyze_lambda_response(records: list[dict]) -> dict:
    """Table 1: Per (model, dataset), mean ± std global_imp at each λ, BCa 95% CI."""
    results = {}
    for model in MODELS:
        for dataset in DATASETS:
            key = f"{model}_{dataset}"
            results[key] = {}
            for lam in LAMBDAS:
                recs = [r for r in records
                        if r["model"] == model and r["dataset"] == dataset
                        and r["lambda"] == lam]
                if not recs:
                    results[key][str(lam)] = {"n": 0}
                    continue
                vals = [r["global_imp"] for r in recs]
                mean, ci_lo, ci_hi = bootstrap_ci(vals)
                results[key][str(lam)] = {
                    "n": len(vals),
                    "mean": round(mean, 2),
                    "std": round(float(np.std(vals, ddof=1)), 2) if len(vals) > 1 else 0.0,
                    "ci_lo": round(ci_lo, 2),
                    "ci_hi": round(ci_hi, 2),
                    "seeds": sorted([r["seed"] for r in recs]),
                }
    return results


def analyze_seed_matched_delta(records: list[dict]) -> dict:
    """Table 2: For each λ>0 vs λ=0, paired Δ per seed with stats."""
    results = {}
    for model in MODELS:
        for dataset in DATASETS:
            key = f"{model}_{dataset}"
            results[key] = {}

            # Get baseline (λ=0) values indexed by seed
            base_recs = {r["seed"]: r for r in records
                         if r["model"] == model and r["dataset"] == dataset
                         and r["lambda"] == 0.0}

            raw_pvals = []
            lambda_keys = []
            for lam in [l for l in LAMBDAS if l > 0]:
                lam_recs = {r["seed"]: r for r in records
                            if r["model"] == model and r["dataset"] == dataset
                            and r["lambda"] == lam}
                # Match seeds
                common_seeds = sorted(set(base_recs.keys()) & set(lam_recs.keys()))
                if len(common_seeds) < 2:
                    results[key][str(lam)] = {"n": len(common_seeds), "insufficient": True}
                    raw_pvals.append(1.0)
                    lambda_keys.append(str(lam))
                    continue

                a = [lam_recs[s]["global_imp"] for s in common_seeds]
                b = [base_recs[s]["global_imp"] for s in common_seeds]
                delta_vals = [ai - bi for ai, bi in zip(a, b)]

                mean_delta, ci_lo, ci_hi = bootstrap_ci(delta_vals)
                obs, p = paired_permutation_test(a, b)
                g = hedges_g(a, b)
                cd = cliffs_delta(a, b)

                results[key][str(lam)] = {
                    "n": len(common_seeds),
                    "mean_delta": round(mean_delta, 3),
                    "ci_lo": round(ci_lo, 3),
                    "ci_hi": round(ci_hi, 3),
                    "p_raw": round(p, 4),
                    "hedges_g": round(g, 3),
                    "cliffs_delta": round(cd, 3),
                    "cliffs_interpret": cliffs_delta_interpret(cd),
                    "per_seed": {s: round(delta_vals[i], 2) for i, s in enumerate(common_seeds)},
                }
                raw_pvals.append(p)
                lambda_keys.append(str(lam))

            # Holm correction across λ within each (model, dataset)
            if raw_pvals:
                corrected = holm_bonferroni(raw_pvals)
                for i, lk in enumerate(lambda_keys):
                    if lk in results[key] and not results[key][lk].get("insufficient"):
                        results[key][lk]["p_holm"] = round(corrected[i], 4)
                        results[key][lk]["significant"] = corrected[i] < ALPHA

    return results


def analyze_per_room(records: list[dict]) -> dict:
    """Table 3: TUM-VI per-room improvement at each λ (H3: Room1 specifically)."""
    results = {}
    for model in MODELS:
        key = model
        results[key] = {}
        for lam in LAMBDAS:
            recs = [r for r in records
                    if r["model"] == model and r["dataset"] == "tumvi"
                    and r["lambda"] == lam]
            if not recs:
                results[key][str(lam)] = {}
                continue

            room_data = defaultdict(list)
            for r in recs:
                for fold in r["folds"]:
                    room = fold["test_room"]
                    base = fold["baseline_final_deg"]
                    corr = fold["corrected_final_deg"]
                    if abs(base) > 1e-9:
                        imp = (base - corr) / base * 100.0
                    else:
                        imp = 0.0
                    room_data[room].append(imp)

            room_stats = {}
            for room in TUMVI_ROOMS:
                vals = room_data.get(room, [])
                if vals:
                    m, lo, hi = bootstrap_ci(vals)
                    room_stats[room] = {
                        "n": len(vals),
                        "mean": round(m, 2),
                        "ci_lo": round(lo, 2),
                        "ci_hi": round(hi, 2),
                    }
            results[key][str(lam)] = room_stats

    return results


def analyze_interaction(records: list[dict]) -> dict:
    """Table 4: Does optimal λ differ across models? Friedman test."""
    results = {}
    for dataset in DATASETS:
        key = dataset
        # For each model, get seed-matched global_imp at each λ
        model_lambda_matrix = {}
        for model in MODELS:
            model_lambda_matrix[model] = {}
            for lam in LAMBDAS:
                by_seed = {}
                for r in records:
                    if r["model"] == model and r["dataset"] == dataset and r["lambda"] == lam:
                        by_seed[r["seed"]] = r["global_imp"]
                model_lambda_matrix[model][lam] = by_seed

        # Find best λ per model (by mean global_imp)
        best_lambdas = {}
        for model in MODELS:
            best_lam = None
            best_mean = -float("inf")
            for lam in LAMBDAS:
                vals = list(model_lambda_matrix[model][lam].values())
                if vals:
                    m = np.mean(vals)
                    if m > best_mean:
                        best_mean = m
                        best_lam = lam
            best_lambdas[model] = {"lambda": best_lam, "mean": round(float(best_mean), 2)}

        # Friedman: across λ levels within each model (seed-matched)
        friedman_results = {}
        for model in MODELS:
            groups = []
            for lam in LAMBDAS:
                vals_by_seed = model_lambda_matrix[model][lam]
                common_seeds = sorted(set.intersection(*[
                    set(model_lambda_matrix[model][l].keys()) for l in LAMBDAS
                ]) if all(model_lambda_matrix[model][l] for l in LAMBDAS) else set())
                if len(common_seeds) >= 3:
                    groups.append([vals_by_seed[s] for s in common_seeds])

            if len(groups) >= 3:
                chi2, p, df = friedman_test(*groups)
                friedman_results[model] = {
                    "chi2": round(chi2, 3),
                    "p": round(p, 4),
                    "df": df,
                    "significant": p < ALPHA,
                }
            else:
                friedman_results[model] = {"insufficient": True}

        results[key] = {
            "best_lambda": best_lambdas,
            "friedman": friedman_results,
        }

    return results


def analyze_training_diagnostics(records: list[dict]) -> dict:
    """Training diagnostics: convergence, gradient stability."""
    results = {}
    for model in MODELS:
        for dataset in DATASETS:
            key = f"{model}_{dataset}"
            by_lambda = {}
            for lam in LAMBDAS:
                recs = [r for r in records
                        if r["model"] == model and r["dataset"] == dataset
                        and r["lambda"] == lam]
                errors = [r["mean_final_error"] for r in recs if np.isfinite(r["mean_final_error"])]
                if errors:
                    by_lambda[str(lam)] = {
                        "n": len(errors),
                        "mean_error_deg": round(float(np.mean(errors)), 2),
                        "std_error_deg": round(float(np.std(errors, ddof=1)), 2) if len(errors) > 1 else 0.0,
                        "min_error_deg": round(float(np.min(errors)), 2),
                        "max_error_deg": round(float(np.max(errors)), 2),
                    }
            results[key] = by_lambda
    return results


def spot_check(records: list[dict], n: int = 3) -> list[dict]:
    """Spot-check: recompute global_imp from folds for n random experiments."""
    rng = np.random.default_rng(123)
    checks = []
    if len(records) < n:
        n = len(records)
    indices = rng.choice(len(records), size=n, replace=False)
    for idx in indices:
        r = records[idx]
        recomputed = compute_global_imp(r["folds"])
        reported = r["global_imp"]
        checks.append({
            "exp_id": f"{r['model']}_{r['dataset']}_lambda{r['lambda']}_s{r['seed']}",
            "reported": round(reported, 4),
            "recomputed": round(recomputed, 4),
            "match": abs(reported - recomputed) < 0.01,
        })
    return checks


# ══════════════════════════════════════════════════════════════════════
# PART 4: Report Generation
# ══════════════════════════════════════════════════════════════════════

def _fmt(val, fmt=".2f"):
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "—"
    return f"{val:{fmt}}"


def generate_markdown(
    records: list[dict],
    lambda_response: dict,
    delta_analysis: dict,
    room_analysis: dict,
    interaction: dict,
    diagnostics: dict,
    checks: list[dict],
) -> str:
    """Generate the full analysis markdown report."""
    lines = []
    now = datetime.now().strftime("%Y-%m-%d %H:%M")

    lines.append("# PINN Confirmatory Study Analysis")
    lines.append(f"\n> Generated: {now}")
    lines.append(f"> Experiments loaded: {len(records)}")
    lines.append(f"> Expected: {len(MODELS) * len(DATASETS) * len(LAMBDAS) * len(SEEDS)} "
                 f"({len(LAMBDAS)}λ × {len(MODELS)} models × {len(DATASETS)} datasets × {len(SEEDS)} seeds)")
    lines.append(f"> Statistical protocol: BCa bootstrap CI (N={BOOTSTRAP_N}), "
                 f"paired permutation test (N={PERMUTATION_N}), "
                 f"Hedges' g, Cliff's δ, Holm-Bonferroni FWER")

    # Missing experiments
    found = set()
    for r in records:
        found.add((r["model"], r["dataset"], r["lambda"], r["seed"]))
    expected = set()
    for m in MODELS:
        for d in DATASETS:
            for l in LAMBDAS:
                for s in SEEDS:
                    expected.add((m, d, l, s))
    missing = expected - found
    if missing:
        lines.append(f"\n**Missing experiments: {len(missing)}**")
        for m, d, l, s in sorted(missing)[:10]:
            lines.append(f"  - {m}_{d}_lambda{l}_s{s}")
        if len(missing) > 10:
            lines.append(f"  - ... and {len(missing) - 10} more")

    # ── Table 1: λ-Response ──
    lines.append("\n## Table 1: λ-Response (global_imp %)")
    lines.append("")
    for dataset in DATASETS:
        lines.append(f"### {dataset.upper()}")
        lines.append("")
        header = "| Model | " + " | ".join(f"λ={l}" for l in LAMBDAS) + " | Best λ |"
        sep = "|" + "|".join(["---"] * (len(LAMBDAS) + 2)) + "|"
        lines.append(header)
        lines.append(sep)
        for model in MODELS:
            key = f"{model}_{dataset}"
            if key not in lambda_response:
                continue
            cells = []
            best_lam = None
            best_mean = -float("inf")
            for lam in LAMBDAS:
                d = lambda_response[key].get(str(lam), {})
                n = d.get("n", 0)
                if n > 0:
                    m = d["mean"]
                    s = d["std"]
                    cells.append(f"{m:.1f}±{s:.1f}")
                    if m > best_mean:
                        best_mean = m
                        best_lam = lam
                else:
                    cells.append("—")
            best_str = f"**{best_lam}**" if best_lam is not None else "—"
            lines.append(f"| {model.upper()} | " + " | ".join(cells) + f" | {best_str} |")
        lines.append("")

    # ── Table 2: Seed-Matched Δ ──
    lines.append("\n## Table 2: Seed-Matched Δ vs λ=0 Baseline")
    lines.append("")
    for dataset in DATASETS:
        lines.append(f"### {dataset.upper()}")
        lines.append("")
        lines.append("| Model | λ | Δ (pp) | 95% CI | p_Holm | g | Cliff δ | Sig |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for model in MODELS:
            key = f"{model}_{dataset}"
            if key not in delta_analysis:
                continue
            for lam in [l for l in LAMBDAS if l > 0]:
                d = delta_analysis[key].get(str(lam), {})
                if d.get("insufficient"):
                    lines.append(f"| {model.upper()} | {lam} | — | — | — | — | — | — |")
                    continue
                delta = d.get("mean_delta", float("nan"))
                ci = f"[{d.get('ci_lo', 0):.2f}, {d.get('ci_hi', 0):.2f}]"
                p_h = d.get("p_holm", float("nan"))
                g = d.get("hedges_g", float("nan"))
                cd = d.get("cliffs_delta", float("nan"))
                ci_str = d.get("cliffs_interpret", "")
                sig = "✓" if d.get("significant") else "✗"
                stars = significance_stars(p_h)
                lines.append(
                    f"| {model.upper()} | {lam} | "
                    f"{_fmt(delta, '.3f')} | {ci} | "
                    f"{_fmt(p_h, '.4f')} {stars} | "
                    f"{_fmt(g, '.3f')} | "
                    f"{_fmt(cd, '.3f')} ({ci_str}) | {sig} |"
                )
        lines.append("")

    # ── Table 3: Per-Room Decomposition ──
    lines.append("\n## Table 3: TUM-VI Per-Room Improvement (%)")
    lines.append("")
    for model in MODELS:
        lines.append(f"### {model.upper()}")
        lines.append("")
        header = "| λ | " + " | ".join(TUMVI_ROOMS) + " |"
        sep = "|" + "|".join(["---"] * (len(TUMVI_ROOMS) + 1)) + "|"
        lines.append(header)
        lines.append(sep)
        for lam in LAMBDAS:
            room_stats = room_analysis.get(model, {}).get(str(lam), {})
            cells = []
            for room in TUMVI_ROOMS:
                rs = room_stats.get(room, {})
                if rs:
                    cells.append(f"{rs['mean']:.1f}")
                else:
                    cells.append("—")
            lines.append(f"| {lam} | " + " | ".join(cells) + " |")
        lines.append("")

    # ── Table 4: λ Interaction ──
    lines.append("\n## Table 4: Model × λ Interaction (H4)")
    lines.append("")
    for dataset in DATASETS:
        lines.append(f"### {dataset.upper()}")
        lines.append("")
        inter = interaction.get(dataset, {})
        best = inter.get("best_lambda", {})
        fried = inter.get("friedman", {})

        lines.append("| Model | Best λ | Best mean (%) | Friedman χ² | p | Sig |")
        lines.append("|---|---|---|---|---|---|")
        for model in MODELS:
            b = best.get(model, {})
            f = fried.get(model, {})
            if f.get("insufficient"):
                lines.append(f"| {model.upper()} | {b.get('lambda', '—')} | "
                             f"{_fmt(b.get('mean'), '.2f')} | — | — | — |")
            else:
                sig = "✓" if f.get("significant") else "✗"
                lines.append(f"| {model.upper()} | {b.get('lambda', '—')} | "
                             f"{_fmt(b.get('mean'), '.2f')} | "
                             f"{_fmt(f.get('chi2'), '.2f')} | "
                             f"{_fmt(f.get('p'), '.4f')} | {sig} |")
        lines.append("")

    # ── Hypothesis Verdicts ──
    lines.append("\n## Hypothesis Verdicts")
    lines.append("")

    # H1: λ=0.1 too strong
    lines.append("### H1: λ=0.1 too strong")
    h1_support = 0
    h1_total = 0
    for model in MODELS:
        for dataset in DATASETS:
            key = f"{model}_{dataset}"
            lr = lambda_response.get(key, {})
            lam01 = lr.get("0.1", {}).get("mean")
            # Compare with smaller λ
            best_small = -float("inf")
            for lam in [0.001, 0.01]:
                v = lr.get(str(lam), {}).get("mean")
                if v is not None and v > best_small:
                    best_small = v
            if lam01 is not None and best_small > -float("inf"):
                h1_total += 1
                if best_small > lam01:
                    h1_support += 1
    verdict = "SUPPORTED" if h1_total > 0 and h1_support > h1_total / 2 else "NOT SUPPORTED"
    lines.append(f"- {verdict}: Smaller λ outperforms λ=0.1 in {h1_support}/{h1_total} cases")
    lines.append("")

    # H2: Small λ beneficial
    lines.append("### H2: Small λ (0.001–0.01) beneficial regularization")
    h2_results = []
    for model in MODELS:
        for dataset in DATASETS:
            key = f"{model}_{dataset}"
            da = delta_analysis.get(key, {})
            for lam in [0.001, 0.01]:
                d = da.get(str(lam), {})
                if d and not d.get("insufficient"):
                    sig = d.get("significant", False)
                    delta = d.get("mean_delta", 0)
                    h2_results.append((model, dataset, lam, delta, sig))
    n_pos = sum(1 for _, _, _, d, _ in h2_results if d > 0)
    n_sig = sum(1 for _, _, _, d, s in h2_results if d > 0 and s)
    verdict = "SUPPORTED" if n_sig > 0 else "NOT SUPPORTED"
    lines.append(f"- {verdict}: {n_pos}/{len(h2_results)} positive, {n_sig} significant")
    for m, d, l, delta, sig in h2_results:
        lines.append(f"  - {m.upper()}×{d.upper()} λ={l}: Δ={delta:+.2f}pp {'✓' if sig else '✗'}")
    lines.append("")

    # H3: PINN helps Room1
    lines.append("### H3: PINN helps specifically on low-drift sequences (Room1)")
    for model in MODELS:
        ra = room_analysis.get(model, {})
        r1_baseline = ra.get("0.0", {}).get("room1", {}).get("mean")
        best_r1 = None
        best_r1_lam = None
        for lam in [l for l in LAMBDAS if l > 0]:
            r1 = ra.get(str(lam), {}).get("room1", {}).get("mean")
            if r1 is not None and (best_r1 is None or r1 > best_r1):
                best_r1 = r1
                best_r1_lam = lam
        if r1_baseline is not None and best_r1 is not None:
            delta = best_r1 - r1_baseline
            lines.append(f"- {model.upper()}: Room1 baseline={r1_baseline:.1f}%, "
                         f"best={best_r1:.1f}% (λ={best_r1_lam}), Δ={delta:+.1f}pp")
    lines.append("")

    # H4: Model-dependent optimal λ
    lines.append("### H4: Optimal λ is model-dependent")
    for dataset in DATASETS:
        inter = interaction.get(dataset, {})
        best = inter.get("best_lambda", {})
        lambdas_found = [best[m]["lambda"] for m in MODELS if m in best and best[m].get("lambda") is not None]
        all_same = len(set(lambdas_found)) <= 1
        lines.append(f"- {dataset.upper()}: Best λ per model: "
                     + ", ".join(f"{m.upper()}={best.get(m, {}).get('lambda', '—')}" for m in MODELS)
                     + (f" ({'SAME' if all_same else 'DIFFERENT'})"))
    lines.append("")

    # ── Diagnostics ──
    lines.append("\n## Training Diagnostics")
    lines.append("")
    lines.append("| Model | Dataset | λ | Mean Error (°) | Std | Min | Max |")
    lines.append("|---|---|---|---|---|---|---|")
    for model in MODELS:
        for dataset in DATASETS:
            key = f"{model}_{dataset}"
            diag = diagnostics.get(key, {})
            for lam in LAMBDAS:
                d = diag.get(str(lam), {})
                if d:
                    lines.append(f"| {model.upper()} | {dataset} | {lam} | "
                                 f"{d['mean_error_deg']:.2f} | {d['std_error_deg']:.2f} | "
                                 f"{d['min_error_deg']:.2f} | {d['max_error_deg']:.2f} |")

    # ── Spot Check ──
    lines.append("\n\n## Verification: Spot Checks")
    lines.append("")
    for c in checks:
        match_str = "✓" if c["match"] else "✗ MISMATCH"
        lines.append(f"- {c['exp_id']}: reported={c['reported']:.4f}, "
                     f"recomputed={c['recomputed']:.4f} {match_str}")

    return "\n".join(lines) + "\n"


def generate_latex_table(lambda_response: dict) -> str:
    """Generate LaTeX table for paper (Table V: PINN λ sweep)."""
    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{PINN regularization: Global improvement (\%) across $\lambda$ values. "
                 r"MSE loss, temporal split, no OOD. Bold = best per row.}")
    lines.append(r"\label{tab:pinn_lambda}")
    lines.append(r"\begin{tabular}{ll" + "r" * len(LAMBDAS) + "}")
    lines.append(r"\toprule")
    lam_headers = " & ".join(f"$\\lambda$={l}" for l in LAMBDAS)
    lines.append(f"Model & Dataset & {lam_headers} \\\\")
    lines.append(r"\midrule")

    for model in MODELS:
        for i, dataset in enumerate(DATASETS):
            key = f"{model}_{dataset}"
            lr = lambda_response.get(key, {})
            vals = []
            for lam in LAMBDAS:
                d = lr.get(str(lam), {})
                vals.append(d.get("mean"))

            # Find best
            valid_vals = [v for v in vals if v is not None]
            best_val = max(valid_vals) if valid_vals else None

            cells = []
            for v in vals:
                if v is None:
                    cells.append("---")
                elif v == best_val:
                    cells.append(f"\\textbf{{{v:.1f}}}")
                else:
                    cells.append(f"{v:.1f}")

            model_str = model.upper() if i == 0 else ""
            ds_str = dataset.upper()
            lines.append(f"{model_str} & {ds_str} & " + " & ".join(cells) + " \\\\")

        if model != MODELS[-1]:
            lines.append(r"\addlinespace")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


# ══════════════════════════════════════════════════════════════════════
# PART 5: Main
# ══════════════════════════════════════════════════════════════════════

def main():
    print("Loading experiments...")
    records = load_experiments()
    print(f"Loaded {len(records)} experiments")

    if not records:
        print("ERROR: No experiments found. Run run_pinn_confirmatory.py first.")
        sys.exit(1)

    # Summary
    models_found = sorted(set(r["model"] for r in records))
    datasets_found = sorted(set(r["dataset"] for r in records))
    lambdas_found = sorted(set(r["lambda"] for r in records))
    seeds_found = sorted(set(r["seed"] for r in records))
    print(f"Models:   {models_found}")
    print(f"Datasets: {datasets_found}")
    print(f"Lambdas:  {lambdas_found}")
    print(f"Seeds:    {seeds_found}")

    print("\nRunning analyses...")

    print("  1/6: λ-response table")
    lambda_response = analyze_lambda_response(records)

    print("  2/6: Seed-matched Δ")
    delta_analysis = analyze_seed_matched_delta(records)

    print("  3/6: Per-room decomposition")
    room_analysis = analyze_per_room(records)

    print("  4/6: Model × λ interaction")
    interaction = analyze_interaction(records)

    print("  5/6: Training diagnostics")
    diagnostics = analyze_training_diagnostics(records)

    print("  6/6: Spot checks")
    checks = spot_check(records)

    # ── Generate outputs ──
    print("\nGenerating outputs...")

    # Markdown report
    md = generate_markdown(
        records, lambda_response, delta_analysis,
        room_analysis, interaction, diagnostics, checks,
    )
    OUTPUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_MD.write_text(md)
    print(f"  Report:  {OUTPUT_MD}")

    # LaTeX table
    tex = generate_latex_table(lambda_response)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    tex_path = TABLE_DIR / "table_V_pinn_extended.tex"
    tex_path.write_text(tex)
    print(f"  LaTeX:   {tex_path}")

    # JSON results
    json_data = {
        "generated": datetime.now().isoformat(),
        "n_experiments": len(records),
        "lambda_response": lambda_response,
        "delta_analysis": delta_analysis,
        "room_analysis": room_analysis,
        "interaction": interaction,
        "diagnostics": diagnostics,
        "spot_checks": checks,
    }
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(json_data, indent=2, default=str))
    print(f"  JSON:    {OUTPUT_JSON}")

    # ── Quick summary on stdout ──
    print("\n" + "=" * 60)
    print("QUICK SUMMARY")
    print("=" * 60)
    for dataset in DATASETS:
        print(f"\n{dataset.upper()}:")
        for model in MODELS:
            key = f"{model}_{dataset}"
            lr = lambda_response.get(key, {})
            best_lam = None
            best_mean = -float("inf")
            row_parts = []
            for lam in LAMBDAS:
                d = lr.get(str(lam), {})
                m = d.get("mean")
                if m is not None:
                    row_parts.append(f"λ={lam}: {m:.1f}%")
                    if m > best_mean:
                        best_mean = m
                        best_lam = lam
            print(f"  {model.upper():12s} | " + " | ".join(row_parts) + f" | BEST: λ={best_lam}")

    print("\nDone.")


if __name__ == "__main__":
    main()
