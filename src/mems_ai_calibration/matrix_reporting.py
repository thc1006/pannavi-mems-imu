from __future__ import annotations

import csv
import json
import logging
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from .statistics import paired_permutation_test

logger = logging.getLogger(__name__)


def _utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def _apply_holm_correction(rows: list[dict[str, Any]], p_key: str = "p_value") -> None:
    """In-place Holm-Bonferroni correction for a hypothesis family."""
    if not rows:
        return
    indexed = []
    for i, row in enumerate(rows):
        p = float(row.get(p_key, 1.0))
        indexed.append((i, max(0.0, min(1.0, p))))
    indexed.sort(key=lambda x: x[1])
    m = len(indexed)
    adjusted = [1.0] * m
    prev = 0.0
    for rank, (_, p) in enumerate(indexed):
        # Holm adjusted p for hypothesis at sorted rank.
        p_adj = (m - rank) * p
        p_adj = min(1.0, p_adj)
        # Monotonicity enforcement.
        p_adj = max(prev, p_adj)
        adjusted[rank] = p_adj
        prev = p_adj
    for (rank, (orig_idx, _)) in enumerate(indexed):
        rows[orig_idx]["p_value_holm"] = float(adjusted[rank])
        rows[orig_idx]["significant_0_05_holm"] = bool(adjusted[rank] < 0.05)


def _subset_label(exp: dict[str, Any]) -> str:
    seq = exp.get("sequence_subset")
    if seq:
        return "seq:" + "|".join(seq)
    rooms = exp.get("room_subset")
    if rooms:
        return "room:" + "|".join(rooms)
    return "all"


def _variant_key(exp: dict[str, Any]) -> str:
    return (
        f"{exp['dataset']}|{exp['model_type']}|{exp['loss_fn']}|"
        f"{exp['physics_mode']}|ood{int(bool(exp['ood_enabled']))}|{_subset_label(exp)}"
    )


def aggregate_matrix_report(manifest: dict[str, Any], matrix_dir: Path) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    by_variant: dict[str, list[float]] = defaultdict(list)
    # C5 fix: Use dict keyed by seed for explicit pairing (not manifest order).
    by_pinn_condition: dict[str, dict[str, dict[int, float]]] = defaultdict(
        lambda: {"base": {}, "pinn": {}}
    )
    by_ood_condition: dict[str, dict[str, dict[int, float]]] = defaultdict(
        lambda: {"ood0": {}, "ood1": {}}
    )

    for exp in manifest.get("experiments", []):
        report_path = Path(exp["run_outdir"]) / "cv_report.json"
        if not report_path.exists():
            continue
        payload = json.loads(report_path.read_text(encoding="utf-8"))
        mean_final = float(payload["mean_final_error_deg"])
        mean_baseline = float(payload.get("mean_baseline_final_deg", 0.0))
        global_improve = float(payload.get("global_improvement_pct", 0.0))
        if "global_improvement_pct" not in payload and abs(mean_baseline) >= 1e-9:
            global_improve = float((mean_baseline - mean_final) / mean_baseline * 100.0)
        mean_improve = float(payload.get("mean_improvement_pct", 0.0))
        sign_mismatch = bool((global_improve >= 0.0) != (mean_improve >= 0.0))
        rec = {
            "exp_id": exp["exp_id"],
            "dataset": exp["dataset"],
            "model_type": exp["model_type"],
            "loss_fn": exp["loss_fn"],
            "physics_mode": exp["physics_mode"],
            "ood_enabled": bool(exp["ood_enabled"]),
            "seed": int(exp["seed"]),
            "subset_label": _subset_label(exp),
            "mean_baseline_final_deg": mean_baseline,
            "mean_final_error_deg": mean_final,
            "global_improvement_pct": global_improve,
            "mean_improvement_pct": mean_improve,
            "improvement_sign_mismatch": sign_mismatch,
            "std_final_error_deg": float(payload.get("std_final_error_deg", 0.0)),
            "ci_95_lower": float(payload.get("ci_95_lower", mean_final)),
            "ci_95_upper": float(payload.get("ci_95_upper", mean_final)),
            "n_folds": int(payload.get("n_folds", 0)),
        }
        records.append(rec)

        by_variant[_variant_key(exp)].append(mean_final)

        # C5 fix: key by seed for explicit pairing
        exp_seed = int(exp["seed"])
        pinn_cond = (
            f"{exp['dataset']}|{exp['model_type']}|{exp['loss_fn']}|"
            f"ood{int(bool(exp['ood_enabled']))}|{_subset_label(exp)}"
        )
        pinn_group = "pinn" if exp["physics_mode"] == "pinn" else "base"
        by_pinn_condition[pinn_cond][pinn_group][exp_seed] = mean_final

        ood_cond = (
            f"{exp['dataset']}|{exp['model_type']}|{exp['loss_fn']}|"
            f"{exp['physics_mode']}|{_subset_label(exp)}"
        )
        ood_group = "ood1" if exp["ood_enabled"] else "ood0"
        by_ood_condition[ood_cond][ood_group][exp_seed] = mean_final

    variant_summary = {}
    for key, vals in by_variant.items():
        arr = np.asarray(vals, dtype=np.float64)
        variant_summary[key] = {
            "n_runs": int(len(arr)),
            "mean_final_error_deg": float(arr.mean()),
            "std_final_error_deg": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
            "min_final_error_deg": float(arr.min()),
            "max_final_error_deg": float(arr.max()),
        }

    # C5 fix: pair by matching seeds explicitly
    pinn_effects = []
    for cond, groups in sorted(by_pinn_condition.items()):
        base_by_seed = groups["base"]
        pinn_by_seed = groups["pinn"]
        # Find seeds present in BOTH conditions
        common_seeds = sorted(set(base_by_seed.keys()) & set(pinn_by_seed.keys()))
        if not common_seeds:
            continue
        a = [base_by_seed[s] for s in common_seeds]
        b = [pinn_by_seed[s] for s in common_seeds]
        n_unpaired = (
            len(set(base_by_seed.keys()) - set(pinn_by_seed.keys()))
            + len(set(pinn_by_seed.keys()) - set(base_by_seed.keys()))
        )
        if n_unpaired > 0:
            logger.warning(
                "C5: PINN pairing for %s: %d paired, %d unpaired (dropped)",
                cond, len(common_seeds), n_unpaired,
            )
        diff, p_value = paired_permutation_test(a, b, n_permutations=10000, seed=42)
        pinn_effects.append(
            {
                "condition": cond,
                "n_pairs": len(common_seeds),
                "paired_seeds": common_seeds,
                "mean_base": float(np.mean(a)),
                "mean_pinn": float(np.mean(b)),
                "delta_base_minus_pinn_deg": float(diff),
                "p_value": float(p_value),
            }
        )
    _apply_holm_correction(pinn_effects)

    ood_effects = []
    for cond, groups in sorted(by_ood_condition.items()):
        ood0_by_seed = groups["ood0"]
        ood1_by_seed = groups["ood1"]
        common_seeds = sorted(set(ood0_by_seed.keys()) & set(ood1_by_seed.keys()))
        if not common_seeds:
            continue
        a = [ood0_by_seed[s] for s in common_seeds]
        b = [ood1_by_seed[s] for s in common_seeds]
        n_unpaired = (
            len(set(ood0_by_seed.keys()) - set(ood1_by_seed.keys()))
            + len(set(ood1_by_seed.keys()) - set(ood0_by_seed.keys()))
        )
        if n_unpaired > 0:
            logger.warning(
                "C5: OOD pairing for %s: %d paired, %d unpaired (dropped)",
                cond, len(common_seeds), n_unpaired,
            )
        diff, p_value = paired_permutation_test(a, b, n_permutations=10000, seed=42)
        ood_effects.append(
            {
                "condition": cond,
                "n_pairs": len(common_seeds),
                "paired_seeds": common_seeds,
                "mean_ood0": float(np.mean(a)),
                "mean_ood1": float(np.mean(b)),
                "delta_ood0_minus_ood1_deg": float(diff),
                "p_value": float(p_value),
            }
        )
    _apply_holm_correction(ood_effects)

    best_by_dataset = {}
    for dataset in sorted({rec["dataset"] for rec in records}):
        ds_records = [r for r in records if r["dataset"] == dataset]
        if not ds_records:
            continue
        best = min(ds_records, key=lambda r: r["mean_final_error_deg"])
        best_by_dataset[dataset] = best

    return {
        "generated_at": _utc_now(),
        "matrix_id": manifest.get("matrix_id", ""),
        "n_expected_experiments": int(manifest.get("n_experiments", 0)),
        "n_completed_experiments": int(len(records)),
        "records": records,
        "variant_summary": variant_summary,
        "hypothesis_tests": {
            "pinn_vs_base": pinn_effects,
            "ood_vs_noood": ood_effects,
        },
        "best_by_dataset": best_by_dataset,
    }


def write_matrix_report_artifacts(report: dict[str, Any], matrix_dir: Path) -> None:
    matrix_dir.mkdir(parents=True, exist_ok=True)
    json_path = matrix_dir / "matrix_stats_full.json"
    csv_path = matrix_dir / "matrix_metrics.csv"
    md_path = matrix_dir / "matrix_report.md"

    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    fields = [
        "exp_id",
        "dataset",
        "model_type",
        "loss_fn",
        "physics_mode",
        "ood_enabled",
        "seed",
        "subset_label",
        "mean_baseline_final_deg",
        "mean_final_error_deg",
        "global_improvement_pct",
        "mean_improvement_pct",
        "improvement_sign_mismatch",
        "std_final_error_deg",
        "ci_95_lower",
        "ci_95_upper",
        "n_folds",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for rec in report.get("records", []):
            writer.writerow(rec)

    lines: list[str] = []
    lines.append(f"# Research Matrix Report: {report.get('matrix_id', '')}")
    lines.append("")
    lines.append(f"- Generated at: {report.get('generated_at', '')}")
    lines.append(f"- Completed experiments: {report.get('n_completed_experiments', 0)}")
    lines.append(f"- Expected experiments: {report.get('n_expected_experiments', 0)}")
    mismatches = int(
        sum(1 for rec in report.get("records", []) if bool(rec.get("improvement_sign_mismatch")))
    )
    lines.append(
        "- Improvement metric note:"
        " `global_improvement_pct` is primary; `mean_improvement_pct` is legacy fold-mean."
    )
    lines.append(f"- Legacy/global sign-mismatch runs: {mismatches}")
    lines.append("")
    lines.append("## Best by Dataset (lower mean_final_error_deg is better)")
    lines.append("")
    for dataset, best in sorted(report.get("best_by_dataset", {}).items()):
        lines.append(
            f"- {dataset}: {best['mean_final_error_deg']:.4f} deg "
            f"({best['model_type']}, {best['loss_fn']}, {best['physics_mode']}, "
            f"ood={int(best['ood_enabled'])}, seed={best['seed']}, {best['subset_label']})"
        )
    lines.append("")
    lines.append("## PINN vs Base (delta = base - pinn)")
    lines.append("")
    for row in report.get("hypothesis_tests", {}).get("pinn_vs_base", []):
        sig = int(bool(row.get("significant_0_05_holm", False)))
        lines.append(
            f"- {row['condition']}: delta={row['delta_base_minus_pinn_deg']:.6f} deg, "
            f"p={row['p_value']:.6f}, p_holm={row.get('p_value_holm', 1.0):.6f}, "
            f"sig_holm_0.05={sig}, n={row['n_pairs']}"
        )
    lines.append("")
    lines.append("## OOD vs No-OOD (delta = ood0 - ood1)")
    lines.append("")
    for row in report.get("hypothesis_tests", {}).get("ood_vs_noood", []):
        sig = int(bool(row.get("significant_0_05_holm", False)))
        lines.append(
            f"- {row['condition']}: delta={row['delta_ood0_minus_ood1_deg']:.6f} deg, "
            f"p={row['p_value']:.6f}, p_holm={row.get('p_value_holm', 1.0):.6f}, "
            f"sig_holm_0.05={sig}, n={row['n_pairs']}"
        )
    lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")
