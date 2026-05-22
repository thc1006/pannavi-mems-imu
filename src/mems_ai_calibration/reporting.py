from __future__ import annotations

from collections.abc import Iterable

import numpy as np

_FOLD_KEYS = {
    "baseline_final_deg",
    "corrected_final_deg",
    "improvement_pct",
    "test_room",
}


def summarize_folds(
    folds: Iterable[dict],
    exclude_rooms: Iterable[str] | None = None,
) -> dict:
    folds_list = list(folds)
    _validate_folds(folds_list)
    exclude = {name.lower() for name in (exclude_rooms or [])}
    selected = [fold for fold in folds_list if fold["test_room"].lower() not in exclude]
    if not selected:
        raise ValueError("No folds left after applying exclude list")

    baseline = np.array([fold["baseline_final_deg"] for fold in selected], dtype=float)
    corrected = np.array([fold["corrected_final_deg"] for fold in selected], dtype=float)
    improvements = np.array([fold["improvement_pct"] for fold in selected], dtype=float)

    std_final = float(np.std(corrected, ddof=1)) if len(corrected) > 1 else 0.0
    std_improve = float(np.std(improvements, ddof=1)) if len(improvements) > 1 else 0.0

    mean_baseline = float(np.mean(baseline))
    mean_final = float(np.mean(corrected))
    global_improvement_pct = 0.0
    if abs(mean_baseline) >= 1e-9:
        global_improvement_pct = float((mean_baseline - mean_final) / mean_baseline * 100.0)

    return {
        "n_folds": len(selected),
        "rooms": [fold["test_room"] for fold in selected],
        "mean_baseline_final_deg": mean_baseline,
        "mean_final_error_deg": mean_final,
        "std_final_error_deg": std_final,
        "global_improvement_pct": global_improvement_pct,
        "mean_improvement_pct": float(np.mean(improvements)),
        "std_improvement_pct": std_improve,
        "improvement_pct_is_legacy_fold_mean": True,
    }


def compare_cv_reports(
    base_report: dict,
    candidate_report: dict,
    exclude_rooms: Iterable[str] | None = None,
) -> dict:
    _validate_report(base_report, "base")
    _validate_report(candidate_report, "candidate")
    if len(base_report["folds"]) != len(candidate_report["folds"]):
        raise ValueError("Base and candidate reports have different fold counts")
    base_summary = summarize_folds(base_report["folds"], exclude_rooms=exclude_rooms)
    candidate_summary = summarize_folds(candidate_report["folds"], exclude_rooms=exclude_rooms)
    delta = {
        "mean_baseline_final_deg": candidate_summary["mean_baseline_final_deg"]
        - base_summary["mean_baseline_final_deg"],
        "mean_final_error_deg": candidate_summary["mean_final_error_deg"]
        - base_summary["mean_final_error_deg"],
        "global_improvement_pct": candidate_summary["global_improvement_pct"]
        - base_summary["global_improvement_pct"],
        "mean_improvement_pct": candidate_summary["mean_improvement_pct"]
        - base_summary["mean_improvement_pct"],
    }
    return {
        "exclude_rooms": list(exclude_rooms or []),
        "base": base_summary,
        "candidate": candidate_summary,
        "delta": delta,
    }


def decide_huber_default(
    base_report: dict,
    candidate_report: dict,
    room1_name: str = "room1",
    room1_max_increase: float = 0.0,
) -> dict:
    _validate_report(base_report, "base")
    _validate_report(candidate_report, "candidate")
    base_room1 = _find_room_fold(base_report, room1_name)
    candidate_room1 = _find_room_fold(candidate_report, room1_name)
    room1_delta = candidate_room1["corrected_final_deg"] - base_room1["corrected_final_deg"]

    base_summary = summarize_folds(base_report["folds"], exclude_rooms=[room1_name])
    candidate_summary = summarize_folds(candidate_report["folds"], exclude_rooms=[room1_name])
    eps = 1e-9
    room2_6_better = candidate_summary["mean_final_error_deg"] < (
        base_summary["mean_final_error_deg"] - eps
    )
    room1_ok = room1_delta <= (room1_max_increase + eps)

    return {
        "should_enable": bool(room2_6_better and room1_ok),
        "room1_delta_deg": float(room1_delta),
        "room2_6_delta_deg": float(
            candidate_summary["mean_final_error_deg"] - base_summary["mean_final_error_deg"]
        ),
        "room1_max_increase": float(room1_max_increase),
    }


def compare_finetune_reports(base_report: dict, candidate_report: dict) -> dict:
    base_mse = float(base_report["best_val_mse"])
    candidate_mse = float(candidate_report["best_val_mse"])
    if base_mse < 0 or candidate_mse < 0:
        raise ValueError(f"Invalid MSE values: base={base_mse}, candidate={candidate_mse}")
    if base_mse == 0:
        raise ValueError("Cannot compare when base best_val_mse is 0")
    delta = candidate_mse - base_mse
    relative = 0.0
    if base_mse > 0:
        relative = (base_mse - candidate_mse) / base_mse * 100.0
    return {
        "base_best_val_mse": base_mse,
        "candidate_best_val_mse": candidate_mse,
        "best_val_mse_delta": delta,
        "relative_improvement_pct": relative,
    }


def summarize_room_splits(report: dict, room1_name: str = "room1") -> dict:
    _validate_report(report, "report")
    room1_fold = _find_room_fold(report, room1_name)
    room2_6_summary = summarize_folds(report["folds"], exclude_rooms=[room1_name])
    return {
        "room1": room1_fold,
        "room2_6": room2_6_summary,
    }


def assess_room_stability(
    report: dict,
    room1_name: str = "room1",
    room1_max_increase_deg: float | None = None,
    room2_6_max_std_final_deg: float | None = None,
    room2_6_max_std_improvement_pct: float | None = None,
) -> dict:
    splits = summarize_room_splits(report, room1_name=room1_name)
    room1 = splits["room1"]
    room2_6 = splits["room2_6"]

    room1_delta = float(room1["corrected_final_deg"] - room1["baseline_final_deg"])
    checks: dict[str, bool] = {}
    if room1_max_increase_deg is not None:
        checks["room1_within_limit"] = room1_delta <= room1_max_increase_deg
    if room2_6_max_std_final_deg is not None:
        checks["room2_6_std_final_within_limit"] = (
            room2_6["std_final_error_deg"] <= room2_6_max_std_final_deg
        )
    if room2_6_max_std_improvement_pct is not None:
        checks["room2_6_std_improvement_within_limit"] = (
            room2_6["std_improvement_pct"] <= room2_6_max_std_improvement_pct
        )

    stable = all(checks.values()) if checks else True
    return {
        "stable": bool(stable),
        "room1_delta_deg": room1_delta,
        "room2_6_std_final_deg": float(room2_6["std_final_error_deg"]),
        "room2_6_std_improvement_pct": float(room2_6["std_improvement_pct"]),
        "checks": checks,
    }


def _find_room_fold(report: dict, room_name: str) -> dict:
    room_lower = room_name.lower()
    for fold in report["folds"]:
        if "test_room" not in fold:
            raise ValueError(f"Fold missing 'test_room': {fold}")
        if fold["test_room"].lower() == room_lower:
            return fold
    raise ValueError(f"Room {room_name} not found in report")


def _validate_report(report: dict, name: str) -> None:
    if "folds" not in report or not report["folds"]:
        raise ValueError(f"{name} report missing folds")
    _validate_folds(report["folds"])


def _validate_folds(folds: Iterable[dict]) -> None:
    for fold in folds:
        missing = _FOLD_KEYS - set(fold.keys())
        if missing:
            raise ValueError(f"Fold missing keys {sorted(missing)}")
