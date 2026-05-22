#!/usr/bin/env python3
"""Analyze ACE experiment results — statistical comparison + paper figures.

Usage:
    python scripts/analyze_ace_results.py --results-dir runs/ --output docs/research/ace_analysis.md
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_results(results_dir: Path) -> list[dict]:
    """Recursively find and load cv_report.json files."""
    reports = []
    for p in results_dir.rglob("cv_report.json"):
        try:
            with open(p) as f:
                data = json.load(f)
            data["_path"] = str(p)
            reports.append(data)
        except (json.JSONDecodeError, OSError):
            continue
    return reports


def classify_experiment(report: dict) -> dict:
    """Extract key dimensions from a CV report."""
    path = report.get("_path", "")
    # Try to extract from path naming convention
    is_ace = "ace_" in path or report.get("config", {}).get("use_ace", False)
    variant = "baseline"
    if "ace_full" in path:
        variant = "ace_full"
    elif "ace_no_lqe" in path:
        variant = "ace_no_lqe"
    elif "ace_no_aps" in path:
        variant = "ace_no_aps"
    elif "ace_no_aals" in path:
        variant = "ace_no_aals"
    elif "ace_no_daa" in path:
        variant = "ace_no_daa"
    elif is_ace:
        variant = "ace_full"

    return {
        "variant": variant,
        "model_type": report.get("model_type", "unknown"),
        "global_improvement_pct": report.get("global_improvement_pct", 0.0),
        "mean_final_error_deg": report.get("mean_final_error_deg", 999.0),
        "mean_baseline_final_deg": report.get("mean_baseline_final_deg", 0.0),
        "n_folds": report.get("n_folds", 0),
        "folds": report.get("folds", []),
        "path": path,
    }


def compute_paired_stats(
    improvements_a: list[float],
    improvements_b: list[float],
    n_perms: int = 10000,
) -> dict:
    """Compute paired permutation test statistics."""
    a = np.array(improvements_a)
    b = np.array(improvements_b)
    n = min(len(a), len(b))
    if n == 0:
        return {"n": 0, "mean_diff": 0.0, "p_value": 1.0, "cohens_d": 0.0}

    a, b = a[:n], b[:n]
    diffs = a - b
    observed = float(np.mean(diffs))

    # Cohen's d
    std_d = float(np.std(diffs, ddof=1)) if n > 1 else 1.0
    cohens_d = observed / max(std_d, 1e-12)

    # Permutation test (Phipson & Smyth 2010 correction)
    rng = np.random.default_rng(42)
    count = 1  # +1 correction
    for _ in range(n_perms):
        signs = rng.choice([-1, 1], size=n)
        perm_mean = float(np.mean(diffs * signs))
        if perm_mean >= observed:
            count += 1
    p_value = count / (n_perms + 1)

    return {
        "n": n,
        "mean_diff": observed,
        "p_value": p_value,
        "cohens_d": cohens_d,
    }


def generate_markdown_report(
    results: list[dict],
    output_path: Path,
) -> str:
    """Generate analysis markdown report."""
    classified = [classify_experiment(r) for r in results]

    # Group by variant × model × dataset
    groups: dict[str, list[dict]] = defaultdict(list)
    for c in classified:
        key = c["variant"]
        groups[key].append(c)

    lines = [
        "# ACE Experiment Analysis",
        "",
        f"**Total experiments loaded**: {len(results)}",
        "",
        "## Summary by Variant",
        "",
        "| Variant | N | Mean Improvement (%) | Std | Mean Final Error (deg) |",
        "|---------|---|---------------------|-----|----------------------|",
    ]

    variant_improvements = {}
    for variant in sorted(groups):
        exps = groups[variant]
        imps = [e["global_improvement_pct"] for e in exps]
        errs = [e["mean_final_error_deg"] for e in exps]
        n = len(exps)
        mean_imp = float(np.mean(imps)) if imps else 0.0
        std_imp = float(np.std(imps, ddof=1)) if len(imps) > 1 else 0.0
        mean_err = float(np.mean(errs)) if errs else 0.0
        lines.append(
            f"| {variant} | {n} | {mean_imp:.1f} | {std_imp:.1f} | {mean_err:.2f} |"
        )
        variant_improvements[variant] = imps

    # Statistical comparison: ACE-full vs baseline
    if "ace_full" in variant_improvements and "baseline" in variant_improvements:
        lines.extend([
            "",
            "## Statistical Comparison: ACE-full vs Baseline",
            "",
        ])
        stats = compute_paired_stats(
            variant_improvements["ace_full"],
            variant_improvements["baseline"],
        )
        lines.extend([
            f"- **N paired**: {stats['n']}",
            f"- **Mean difference**: {stats['mean_diff']:.2f}%",
            f"- **Cohen's d**: {stats['cohens_d']:.3f}",
            f"- **p-value**: {stats['p_value']:.4f}",
            "",
        ])

    # Ablation table
    ablation_variants = ["ace_no_lqe", "ace_no_aps", "ace_no_aals", "ace_no_daa"]
    if "ace_full" in variant_improvements and any(
        v in variant_improvements for v in ablation_variants
    ):
        lines.extend([
            "## Ablation Analysis",
            "",
            "| ACE−Component | Mean Δ vs Full | Cohen's d | p-value |",
            "|--------------|---------------|-----------|---------|",
        ])
        for abl in ablation_variants:
            if abl not in variant_improvements:
                continue
            stats = compute_paired_stats(
                variant_improvements["ace_full"],
                variant_improvements[abl],
            )
            component = abl.replace("ace_no_", "").upper()
            lines.append(
                f"| ACE−{component} | {stats['mean_diff']:+.2f}% "
                f"| {stats['cohens_d']:.3f} | {stats['p_value']:.4f} |"
            )

    report = "\n".join(lines)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        f.write(report)

    return report


def main():
    parser = argparse.ArgumentParser(description="Analyze ACE experiment results")
    parser.add_argument(
        "--results-dir", type=Path, default=Path("runs"),
        help="Directory to search for cv_report.json files",
    )
    parser.add_argument(
        "--supplementary-dir", type=Path, default=Path("supplementary"),
        help="Additional results directory",
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path("docs/research/ace_analysis.md"),
        help="Output markdown report path",
    )
    args = parser.parse_args()

    results = load_results(args.results_dir)
    if args.supplementary_dir.exists():
        results.extend(load_results(args.supplementary_dir))
    print(f"Loaded {len(results)} experiment results")

    if not results:
        print("No results found. Run experiments first.")
        return

    report = generate_markdown_report(results, args.output)
    print(f"\nReport saved to: {args.output}")
    print(report[:500])


if __name__ == "__main__":
    main()
