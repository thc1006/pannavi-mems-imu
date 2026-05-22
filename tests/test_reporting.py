from __future__ import annotations

import math

import pytest

from mems_ai_calibration.reporting import (
    assess_room_stability,
    compare_cv_reports,
    compare_finetune_reports,
    decide_huber_default,
    summarize_folds,
    summarize_room_splits,
)


def _sample_folds() -> list[dict]:
    return [
        {
            "test_room": "room1",
            "baseline_final_deg": 10.0,
            "corrected_final_deg": 20.0,
            "improvement_pct": -100.0,
        },
        {
            "test_room": "room2",
            "baseline_final_deg": 12.0,
            "corrected_final_deg": 5.0,
            "improvement_pct": 58.3333333333,
        },
        {
            "test_room": "room3",
            "baseline_final_deg": 14.0,
            "corrected_final_deg": 6.0,
            "improvement_pct": 57.1428571429,
        },
    ]


def _sample_folds_six() -> list[dict]:
    return [
        {
            "test_room": "room1",
            "baseline_final_deg": 10.0,
            "corrected_final_deg": 12.0,
            "improvement_pct": -20.0,
        },
        {
            "test_room": "room2",
            "baseline_final_deg": 20.0,
            "corrected_final_deg": 10.0,
            "improvement_pct": 50.0,
        },
        {
            "test_room": "room3",
            "baseline_final_deg": 18.0,
            "corrected_final_deg": 9.0,
            "improvement_pct": 50.0,
        },
        {
            "test_room": "room4",
            "baseline_final_deg": 16.0,
            "corrected_final_deg": 8.0,
            "improvement_pct": 50.0,
        },
        {
            "test_room": "room5",
            "baseline_final_deg": 14.0,
            "corrected_final_deg": 7.0,
            "improvement_pct": 50.0,
        },
        {
            "test_room": "room6",
            "baseline_final_deg": 12.0,
            "corrected_final_deg": 6.0,
            "improvement_pct": 50.0,
        },
    ]


def test_summarize_folds_excludes_room1() -> None:
    summary = summarize_folds(_sample_folds(), exclude_rooms=["room1"])
    assert summary["n_folds"] == 2
    assert summary["mean_final_error_deg"] == pytest.approx(5.5)
    assert summary["mean_baseline_final_deg"] == pytest.approx(13.0)
    assert summary["global_improvement_pct"] == pytest.approx((13.0 - 5.5) / 13.0 * 100.0)
    assert summary["mean_improvement_pct"] == pytest.approx(57.7380952381, rel=1e-3)
    assert summary["std_final_error_deg"] == pytest.approx(math.sqrt(0.5), rel=1e-3)


def test_summarize_folds_output_structure() -> None:
    summary = summarize_folds(_sample_folds())
    assert summary["n_folds"] == 3
    assert summary["rooms"] == ["room1", "room2", "room3"]
    assert {
        "mean_final_error_deg",
        "mean_baseline_final_deg",
        "global_improvement_pct",
        "mean_improvement_pct",
        "improvement_pct_is_legacy_fold_mean",
    }.issubset(summary)


def test_summarize_folds_single_fold() -> None:
    summary = summarize_folds([_sample_folds()[1]])
    assert summary["n_folds"] == 1
    assert summary["std_final_error_deg"] == 0.0
    assert summary["std_improvement_pct"] == 0.0


def test_summarize_folds_case_insensitive_exclusion() -> None:
    summary = summarize_folds(_sample_folds(), exclude_rooms=["Room1"])
    assert summary["n_folds"] == 2
    assert summary["rooms"] == ["room2", "room3"]


def test_summarize_folds_negative_improvement() -> None:
    summary = summarize_folds(_sample_folds())
    assert summary["mean_improvement_pct"] < 20.0


def test_compare_cv_reports_delta() -> None:
    base = {"model_type": "lstm", "folds": _sample_folds()}
    candidate_folds = _sample_folds()
    candidate_folds[1]["corrected_final_deg"] = 4.0
    candidate_folds[2]["corrected_final_deg"] = 5.0
    candidate = {"model_type": "lstm", "folds": candidate_folds}
    report = compare_cv_reports(base, candidate, exclude_rooms=["room1"])
    assert report["delta"]["mean_final_error_deg"] < 0
    assert "global_improvement_pct" in report["delta"]


def test_compare_cv_reports_no_exclusions() -> None:
    base = {"model_type": "lstm", "folds": _sample_folds()}
    candidate = {"model_type": "lstm", "folds": _sample_folds()}
    report = compare_cv_reports(base, candidate)
    assert report["base"]["n_folds"] == 3
    assert report["candidate"]["n_folds"] == 3


def test_compare_cv_reports_multiple_exclusions() -> None:
    base = {"model_type": "lstm", "folds": _sample_folds()}
    candidate = {"model_type": "lstm", "folds": _sample_folds()}
    report = compare_cv_reports(base, candidate, exclude_rooms=["room1", "room2"])
    assert report["base"]["n_folds"] == 1
    assert report["candidate"]["rooms"] == ["room3"]


def test_compare_cv_reports_mismatched_fold_counts_raises() -> None:
    base = {"model_type": "lstm", "folds": _sample_folds()}
    candidate_folds = _sample_folds() + [
        {
            "test_room": "room4",
            "baseline_final_deg": 15.0,
            "corrected_final_deg": 7.0,
            "improvement_pct": 53.3333333333,
        }
    ]
    candidate = {"model_type": "lstm", "folds": candidate_folds}
    with pytest.raises(ValueError, match="fold counts"):
        compare_cv_reports(base, candidate)


def test_compare_cv_reports_output_structure() -> None:
    base = {"model_type": "lstm", "folds": _sample_folds()}
    candidate = {"model_type": "lstm", "folds": _sample_folds()}
    report = compare_cv_reports(base, candidate, exclude_rooms=["room1"])
    assert {"exclude_rooms", "base", "candidate", "delta"}.issubset(report)


def test_decide_huber_default_flags_room1_regression() -> None:
    base = {"model_type": "lstm", "folds": _sample_folds()}
    candidate_folds = _sample_folds()
    candidate_folds[0]["corrected_final_deg"] = 21.0
    candidate = {"model_type": "lstm", "folds": candidate_folds}
    decision = decide_huber_default(base, candidate, room1_max_increase=0.0)
    assert decision["should_enable"] is False


def test_decide_huber_default_accepts_with_tolerance() -> None:
    base = {"model_type": "lstm", "folds": _sample_folds()}
    candidate_folds = _sample_folds()
    candidate_folds[0]["corrected_final_deg"] = 20.5
    candidate_folds[1]["corrected_final_deg"] = 4.5
    candidate_folds[2]["corrected_final_deg"] = 5.5
    candidate = {"model_type": "lstm", "folds": candidate_folds}
    decision = decide_huber_default(base, candidate, room1_max_increase=1.0)
    assert decision["should_enable"] is True


def test_decide_huber_default_raises_when_room1_missing() -> None:
    base = {"model_type": "lstm", "folds": _sample_folds()[1:]}
    candidate = {"model_type": "lstm", "folds": _sample_folds()[1:]}
    with pytest.raises(ValueError, match="Room room1 not found"):
        decide_huber_default(base, candidate)


def test_decide_huber_default_custom_room_name() -> None:
    folds = _sample_folds_six()
    folds[0] = dict(folds[0], test_room="lab1")
    base = {"model_type": "lstm", "folds": folds}
    candidate = {"model_type": "lstm", "folds": folds}
    decision = decide_huber_default(base, candidate, room1_name="lab1")
    assert decision["room1_max_increase"] == 0.0


def test_decide_huber_default_output_structure() -> None:
    base = {"model_type": "lstm", "folds": _sample_folds()}
    candidate = {"model_type": "lstm", "folds": _sample_folds()}
    decision = decide_huber_default(base, candidate)
    assert {"should_enable", "room1_delta_deg", "room2_6_delta_deg"}.issubset(decision)


def test_compare_finetune_reports() -> None:
    base = {"best_val_mse": 0.2, "epochs": 10}
    candidate = {"best_val_mse": 0.1, "epochs": 10}
    report = compare_finetune_reports(base, candidate)
    assert report["relative_improvement_pct"] == pytest.approx(50.0)


def test_compare_finetune_reports_no_improvement() -> None:
    base = {"best_val_mse": 0.2, "epochs": 10}
    candidate = {"best_val_mse": 0.2, "epochs": 10}
    report = compare_finetune_reports(base, candidate)
    assert report["relative_improvement_pct"] == pytest.approx(0.0)


def test_compare_finetune_reports_regression() -> None:
    base = {"best_val_mse": 0.2, "epochs": 10}
    candidate = {"best_val_mse": 0.3, "epochs": 10}
    report = compare_finetune_reports(base, candidate)
    assert report["relative_improvement_pct"] < 0.0


def test_compare_finetune_reports_output_structure() -> None:
    base = {"best_val_mse": 0.2, "epochs": 10}
    candidate = {"best_val_mse": 0.1, "epochs": 10}
    report = compare_finetune_reports(base, candidate)
    assert {"base_best_val_mse", "candidate_best_val_mse", "best_val_mse_delta"}.issubset(
        report
    )


def test_summarize_folds_all_excluded_raises() -> None:
    with pytest.raises(ValueError, match="No folds left"):
        summarize_folds(_sample_folds(), exclude_rooms=["room1", "room2", "room3"])


def test_summarize_folds_missing_keys_raises() -> None:
    bad = _sample_folds()
    bad[0] = dict(bad[0])
    bad[0].pop("corrected_final_deg")
    with pytest.raises(ValueError, match="missing keys"):
        summarize_folds(bad, exclude_rooms=["room1"])


def test_decide_huber_default_boundary() -> None:
    base = {"model_type": "lstm", "folds": _sample_folds()}
    candidate_folds = _sample_folds()
    candidate_folds[0]["corrected_final_deg"] = 20.0
    candidate_folds[1]["corrected_final_deg"] = 4.0
    candidate_folds[2]["corrected_final_deg"] = 5.0
    candidate = {"model_type": "lstm", "folds": candidate_folds}
    decision = decide_huber_default(base, candidate, room1_max_increase=0.0)
    assert decision["should_enable"] is True


def test_decide_huber_default_rejects_room2_6_regression() -> None:
    base = {"model_type": "lstm", "folds": _sample_folds()}
    candidate_folds = _sample_folds()
    candidate_folds[1]["corrected_final_deg"] = 7.0
    candidate_folds[2]["corrected_final_deg"] = 8.0
    candidate = {"model_type": "lstm", "folds": candidate_folds}
    decision = decide_huber_default(base, candidate, room1_max_increase=5.0)
    assert decision["should_enable"] is False


def test_compare_finetune_reports_base_zero_raises() -> None:
    base = {"best_val_mse": 0.0, "epochs": 10}
    candidate = {"best_val_mse": 0.1, "epochs": 10}
    with pytest.raises(ValueError, match="base best_val_mse is 0"):
        compare_finetune_reports(base, candidate)


def test_summarize_room_splits() -> None:
    report = {"model_type": "lstm", "folds": _sample_folds_six()}
    summary = summarize_room_splits(report)
    assert summary["room1"]["test_room"] == "room1"
    assert summary["room2_6"]["n_folds"] == 5


def test_assess_room_stability_thresholds() -> None:
    report = {"model_type": "lstm", "folds": _sample_folds_six()}
    decision = assess_room_stability(
        report,
        room1_max_increase_deg=1.0,
        room2_6_max_std_final_deg=2.0,
        room2_6_max_std_improvement_pct=1.0,
    )
    assert decision["stable"] is False
    assert decision["checks"]["room1_within_limit"] is False
