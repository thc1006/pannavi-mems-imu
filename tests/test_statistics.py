"""Tests for statistics module (bootstrap CI + paired permutation tests)."""

from __future__ import annotations

import pytest

from mems_ai_calibration.statistics import (
    bootstrap_ci,
    model_comparison_report,
    paired_permutation_test,
)

# ─── bootstrap_ci tests ────────────────────────────────────────────────


def test_bootstrap_ci_returns_triple():
    mean, lo, hi = bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0])
    assert isinstance(mean, float)
    assert isinstance(lo, float)
    assert isinstance(hi, float)


def test_bootstrap_ci_mean_correct():
    values = [2.0, 4.0, 6.0, 8.0, 10.0]
    mean, _, _ = bootstrap_ci(values)
    assert abs(mean - 6.0) < 1e-10


def test_bootstrap_ci_interval_contains_mean():
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    mean, lo, hi = bootstrap_ci(values)
    assert lo <= mean <= hi


def test_bootstrap_ci_wider_with_more_variance():
    narrow = [5.0, 5.1, 4.9, 5.0, 5.05]
    wide = [1.0, 3.0, 7.0, 10.0, 2.0]
    _, lo_n, hi_n = bootstrap_ci(narrow, seed=42)
    _, lo_w, hi_w = bootstrap_ci(wide, seed=42)
    assert (hi_w - lo_w) > (hi_n - lo_n)


def test_bootstrap_ci_single_value():
    mean, lo, hi = bootstrap_ci([42.0])
    assert mean == 42.0
    assert lo == 42.0
    assert hi == 42.0


def test_bootstrap_ci_reproducible():
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    r1 = bootstrap_ci(values, seed=123)
    r2 = bootstrap_ci(values, seed=123)
    assert r1 == r2


# ─── paired_permutation_test tests ─────────────────────────────────────


def test_permutation_test_identical_arrays():
    a = [1.0, 2.0, 3.0, 4.0, 5.0]
    diff, p = paired_permutation_test(a, a)
    assert abs(diff) < 1e-10
    assert p >= 0.99  # no difference → p ≈ 1.0


def test_permutation_test_clearly_different():
    a = [10.0, 11.0, 12.0, 13.0, 14.0]
    b = [1.0, 2.0, 3.0, 4.0, 5.0]
    diff, p = paired_permutation_test(a, b)
    assert diff > 0  # a > b
    # With only 5 samples, max significance is 2^5 = 32 permutations
    # p can be at most 1/32 ≈ 0.031
    assert p < 0.1


def test_permutation_test_returns_correct_diff():
    a = [3.0, 4.0, 5.0]
    b = [1.0, 2.0, 3.0]
    diff, _ = paired_permutation_test(a, b)
    assert abs(diff - 2.0) < 1e-10


def test_permutation_test_length_mismatch():
    with pytest.raises(ValueError, match="same length"):
        paired_permutation_test([1.0, 2.0], [1.0, 2.0, 3.0])


def test_permutation_test_reproducible():
    a = [1.0, 3.0, 5.0, 7.0, 9.0]
    b = [2.0, 4.0, 4.0, 6.0, 8.0]
    r1 = paired_permutation_test(a, b, seed=42)
    r2 = paired_permutation_test(a, b, seed=42)
    assert r1 == r2


# ─── model_comparison_report tests ─────────────────────────────────────


def test_comparison_report_structure():
    results = {
        "mlp": [5.0, 6.0, 7.0, 8.0, 9.0],
        "lstm": [3.0, 4.0, 5.0, 6.0, 7.0],
    }
    report = model_comparison_report(results)
    assert "metric" in report
    assert "per_model" in report
    assert "pairwise_tests" in report
    assert "mlp" in report["per_model"]
    assert "lstm" in report["per_model"]
    assert len(report["pairwise_tests"]) == 1  # 2 models → 1 pair


def test_comparison_report_three_models():
    results = {
        "mlp": [5.0, 6.0, 7.0],
        "lstm": [3.0, 4.0, 5.0],
        "tcn": [4.0, 5.0, 6.0],
    }
    report = model_comparison_report(results)
    assert len(report["per_model"]) == 3
    # 3 models → C(3,2) = 3 pairs
    assert len(report["pairwise_tests"]) == 3


def test_comparison_report_per_model_fields():
    results = {"mlp": [5.0, 6.0, 7.0, 8.0, 9.0]}
    report = model_comparison_report(results)
    m = report["per_model"]["mlp"]
    assert "mean" in m
    assert "std" in m
    assert "ci_95_lower" in m
    assert "ci_95_upper" in m
    assert "n_folds" in m
    assert m["n_folds"] == 5


def test_comparison_report_significance_levels():
    """Significance labels should be one of ***, **, *, ns."""
    results = {
        "a": [1.0, 2.0, 3.0, 4.0, 5.0],
        "b": [1.0, 2.0, 3.0, 4.0, 5.0],
    }
    report = model_comparison_report(results)
    pair = report["pairwise_tests"][0]
    # C8: raw and Holm-corrected significance markers
    assert pair["significance_raw"] in ("***", "**", "*", "ns")
    assert pair["significance_holm"] in ("***", "**", "*", "ns")
    assert "p_value_holm" in pair
    assert "significant_0_05_holm" in pair


def test_comparison_report_handles_unequal_lengths():
    results = {
        "a": [1.0, 2.0, 3.0],
        "b": [1.5, 2.5],
    }
    report = model_comparison_report(results)
    pair = report["pairwise_tests"][0]
    assert pair["n_pairs"] == 2
    assert pair["truncated_to_common_length"] is True
