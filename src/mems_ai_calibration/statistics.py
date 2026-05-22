"""Statistical utilities for model comparison.

Provides bootstrap confidence intervals and paired permutation tests
for rigorous multi-model comparison on small N (e.g. 5-fold LOSO).

These methods are non-parametric — no distributional assumptions required.
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


def bootstrap_ci(
    values: list[float] | np.ndarray,
    n_bootstrap: int = 10000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute bootstrap confidence interval for the mean.

    Args:
        values: Observed values (e.g. per-fold errors).
        n_bootstrap: Number of bootstrap resamples.
        ci: Confidence level (default 0.95).
        seed: Random seed for reproducibility.

    Returns:
        (mean, ci_lower, ci_upper)
    """
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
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
    mean = float(arr.mean())
    return (mean, lower, upper)


def paired_permutation_test(
    errors_a: list[float] | np.ndarray,
    errors_b: list[float] | np.ndarray,
    n_permutations: int = 10000,
    seed: int = 42,
) -> tuple[float, float]:
    """Two-sided paired permutation test for difference in means.

    Tests H0: mean(errors_a) == mean(errors_b) without distributional
    assumptions. Suitable for small N (e.g. N=5 folds).

    Args:
        errors_a: Per-fold errors for model A.
        errors_b: Per-fold errors for model B.
        n_permutations: Number of random permutations.
        seed: Random seed for reproducibility.

    Returns:
        (observed_diff, p_value) where observed_diff = mean(A) - mean(B)
    """
    a = np.asarray(errors_a, dtype=np.float64)
    b = np.asarray(errors_b, dtype=np.float64)
    if len(a) != len(b):
        msg = f"Arrays must have same length: {len(a)} != {len(b)}"
        raise ValueError(msg)

    n = len(a)
    diffs = a - b

    # C7 fix: Report and handle ties (identical pairs).
    n_ties = int(np.sum(np.abs(diffs) < 1e-15))
    if n_ties > 0:
        logger.info(
            "C7: %d/%d pairs are tied (a[i]==b[i]); these inflate p conservatively",
            n_ties, n,
        )

    observed_diff = float(diffs.mean())

    rng = np.random.default_rng(seed)
    count_extreme = 0
    for _ in range(n_permutations):
        signs = rng.choice([-1, 1], size=n)
        perm_diff = (diffs * signs).mean()
        if abs(perm_diff) >= abs(observed_diff):
            count_extreme += 1

    # C4 fix: +1/+1 correction (Phipson & Smyth, 2010).
    # Prevents p=0.0 which is never valid for a permutation test.
    p_value = float((count_extreme + 1) / (n_permutations + 1))
    logger.debug(
        "C4: permutation test N=%d, observed_diff=%.6f, count_extreme=%d/%d, "
        "p_corrected=%.6f (was %.6f uncorrected)",
        n, observed_diff, count_extreme, n_permutations,
        p_value, count_extreme / n_permutations,
    )
    return (observed_diff, p_value)


def model_comparison_report(
    results: dict[str, list[float]],
    metric_name: str = "final_error_deg",
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> dict:
    """Generate a comprehensive statistical comparison of multiple models.

    Args:
        results: Dict mapping model name to list of per-fold metric values.
        metric_name: Name of the metric being compared.
        n_bootstrap: Number of bootstrap resamples for CI.
        seed: Random seed.

    Returns:
        Dict with per-model stats and pairwise comparisons.
    """
    model_names = sorted(results.keys())
    per_model = {}
    for name in model_names:
        vals = results[name]
        mean, ci_lo, ci_hi = bootstrap_ci(vals, n_bootstrap=n_bootstrap, seed=seed)
        per_model[name] = {
            "mean": mean,
            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "ci_95_lower": ci_lo,
            "ci_95_upper": ci_hi,
            "n_folds": len(vals),
            "values": [float(v) for v in vals],
        }

    pairwise = []
    for i, name_a in enumerate(model_names):
        for name_b in model_names[i + 1 :]:
            vals_a = results[name_a]
            vals_b = results[name_b]
            n_pairs = min(len(vals_a), len(vals_b))
            if n_pairs < 1:
                continue
            # Keep strict paired test behavior while allowing incomplete matrices.
            # We compare on the largest shared prefix when fold counts differ.
            diff, p = paired_permutation_test(
                vals_a[:n_pairs],
                vals_b[:n_pairs],
                n_permutations=n_bootstrap,
                seed=seed,
            )
            pairwise.append({
                "model_a": name_a,
                "model_b": name_b,
                "diff_mean": diff,
                "p_value": p,
                "n_pairs": int(n_pairs),
                "truncated_to_common_length": bool(len(vals_a) != len(vals_b)),
            })

    # C8 fix: Apply Holm-Bonferroni correction for family-wise error rate.
    # With k models and C(k,2) pairwise tests, uncorrected p-values have
    # inflated Type I error (~26.5% for k=4 at alpha=0.05).
    if pairwise:
        n_tests = len(pairwise)
        indexed = sorted(enumerate(pairwise), key=lambda x: x[1]["p_value"])
        prev_adj = 0.0
        for rank, (orig_idx, row) in enumerate(indexed):
            p_adj = min(1.0, row["p_value"] * (n_tests - rank))
            p_adj = max(prev_adj, p_adj)  # monotonicity
            pairwise[orig_idx]["p_value_holm"] = float(p_adj)
            pairwise[orig_idx]["significant_0_05_holm"] = bool(p_adj < 0.05)
            prev_adj = p_adj
        logger.info(
            "C8: Holm correction applied to %d pairwise tests", n_tests,
        )

    # Add raw significance markers (for backward compat)
    for row in pairwise:
        p = row["p_value"]
        row["significance_raw"] = (
            "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
        )
        p_h = row.get("p_value_holm", 1.0)
        row["significance_holm"] = (
            "***" if p_h < 0.001 else "**" if p_h < 0.01 else "*" if p_h < 0.05 else "ns"
        )

    return {
        "metric": metric_name,
        "per_model": per_model,
        "pairwise_tests": pairwise,
    }
