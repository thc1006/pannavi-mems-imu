#!/usr/bin/env python3
"""
Deep analysis — fold-level, per-sequence, cross-seed, distribution shape.
Goes beyond aggregate means to find what the data is ACTUALLY saying.
"""

import json
import hashlib
import math
import re
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats as sp_stats

np.random.seed(42)

SUPPLEMENTARY = Path("supplementary")
TRANSFORMER_DIR = Path("runs/transformer_benchmark")
MODELS = ["mlp", "lstm", "tcn", "transformer"]


# ── Data Loading (same as unified script) ─────────────────────────────

def load_all():
    reports = {}
    for p in sorted(SUPPLEMENTARY.rglob("cv_report.json")):
        data = p.read_bytes()
        sha = hashlib.sha256(data).hexdigest()[:16]
        if sha not in reports:
            reports[sha] = (str(p), json.loads(data))
    if TRANSFORMER_DIR.exists():
        for p in sorted(TRANSFORMER_DIR.rglob("cv_report.json")):
            data = p.read_bytes()
            sha = hashlib.sha256(data).hexdigest()[:16]
            if sha not in reports:
                reports[sha] = (str(p), json.loads(data))
    records = []
    for sha, (path, d) in reports.items():
        r = extract_meta(path, d)
        r["sha"] = sha
        records.append(r)
    return records


def extract_meta(path, d):
    meta = {"path": path}
    dirname = Path(path).parent.name
    full = path.lower()

    if "ace_matrix" in full:
        meta["category"] = "ace"
    elif "huber_delta" in full:
        meta["category"] = "huber_sweep"
    elif "transformer_benchmark" in full:
        meta["category"] = "transformer"
    elif "pinn" in full or "studyB" in path:
        meta["category"] = "pinn"
    elif "studyC" in path:
        meta["category"] = "noise_study"
    else:
        meta["category"] = "main"

    if "model_type" in d:
        meta["model"] = d["model_type"]
    else:
        for m in ["transformer", "lstm", "tcn", "mlp"]:
            if f"_{m}_" in f"_{dirname}_" or dirname.startswith(m) or f"_{m}" in dirname:
                meta["model"] = m
                break

    if "euroc" in full:
        meta["dataset"] = "euroc"
    elif "tumvi" in full or "tum_vi" in full or "tum-vi" in full:
        meta["dataset"] = "tumvi"

    if meta.get("model") == "transformer":
        if "seq50" in full and "small" not in full:
            meta["transformer_variant"] = "seq50"
        elif "small" in full:
            meta["transformer_variant"] = "small"
        else:
            meta["transformer_variant"] = "standard"

    cfg = d.get("config", {})
    if "seed" in cfg:
        meta["seed"] = cfg["seed"]
    tr = cfg.get("train", cfg) if isinstance(cfg.get("train"), dict) else cfg
    loss_val = tr.get("loss_fn") or tr.get("loss") if isinstance(tr, dict) else None
    if loss_val:
        meta["loss"] = loss_val
    if isinstance(tr, dict):
        if "enable_ood_gate" in tr:
            meta["ood"] = bool(tr["enable_ood_gate"])
        elif "use_ood" in tr:
            meta["ood"] = bool(tr["use_ood"])
        if "physics_loss_weight" in tr:
            meta["pinn"] = float(tr["physics_loss_weight"]) > 0
        elif "pinn_weight" in tr:
            meta["pinn"] = float(tr["pinn_weight"]) > 0

    if "seed" not in meta:
        m2 = re.search(r"seed[_]?(\d+)", dirname)
        if m2:
            meta["seed"] = int(m2.group(1))
        else:
            m2 = re.search(r"_s(\d+)$|_s(\d+)_", dirname)
            if m2:
                meta["seed"] = int(m2.group(1) or m2.group(2))

    if "loss" not in meta or meta.get("loss") is None:
        for loss in ["huber", "l1", "mse"]:
            if f"_{loss}_" in f"_{full}_":
                meta["loss"] = loss
                break

    if "ood" not in meta:
        if "_ood0_" in f"_{dirname}_" or dirname.endswith("_ood0"):
            meta["ood"] = False
        elif "_ood1_" in f"_{dirname}_" or dirname.endswith("_ood1"):
            meta["ood"] = True
        elif "noood" in full or "no_ood" in full:
            meta["ood"] = False
        elif "_ood_" in f"_{full}_" or "_ood" in dirname:
            meta["ood"] = True
        else:
            meta["ood"] = False

    if "pinn" not in meta:
        if "_pinn_" in f"_{dirname}_":
            meta["pinn"] = True
        else:
            meta["pinn"] = False

    meta["global_imp"] = d.get("global_improvement_pct")

    folds = d.get("folds", [])
    if folds and isinstance(folds, list) and isinstance(folds[0], dict):
        meta["fold_data"] = folds
        meta["n_folds"] = len(folds)
        if meta["global_imp"] is None:
            tb = sum(f.get("baseline_final_deg", 0) for f in folds)
            te = sum(f.get("corrected_final_deg", 0) for f in folds)
            if tb > 0:
                meta["global_imp"] = (1 - te / tb) * 100
    else:
        meta["fold_data"] = []
        meta["n_folds"] = 0

    return meta


def filt(records, **kwargs):
    result = []
    for r in records:
        ok = True
        for k, v in kwargs.items():
            rv = r.get(k)
            if isinstance(v, (list, tuple)):
                if rv not in v:
                    ok = False; break
            else:
                if rv != v:
                    ok = False; break
        if ok:
            result.append(r)
    return result


def valid_baseline(records):
    return [r for r in records
            if r.get("category") not in ("ace", "noise_study")
            and r.get("global_imp") is not None
            and r.get("n_folds", 0) > 0
            and r.get("model")
            and r.get("dataset")]


def best_per_seed(records):
    by_seed = {}
    for r in records:
        s = r.get("seed")
        if s is None:
            continue
        imp = r.get("global_imp")
        if imp is None:
            continue
        if s not in by_seed or imp > by_seed[s]["global_imp"]:
            by_seed[s] = r
    return list(by_seed.values())


# ══════════════════════════════════════════════════════════════════════
# DEEP ANALYSES
# ══════════════════════════════════════════════════════════════════════

def analysis_1_distribution_shape(valid):
    """Are improvements normally distributed? If not, mean±std is misleading."""
    print("=" * 80)
    print("ANALYSIS 1: Distribution Shape — Is mean±std even valid?")
    print("=" * 80)

    for ds in ["euroc", "tumvi"]:
        ds_label = "EuRoC" if ds == "euroc" else "TUM-VI"
        print(f"\n{'─' * 40} {ds_label} {'─' * 40}")

        for m in MODELS:
            recs = filt(valid, model=m, dataset=ds, pinn=False, ood=False)
            recs = [r for r in recs if r.get("loss") in ("mse", None, "unknown")]
            if m == "transformer":
                recs = [r for r in recs if r.get("transformer_variant", "standard") == "standard"]
            deduped = best_per_seed(recs)
            vals = [r["global_imp"] for r in deduped]
            if len(vals) < 4:
                print(f"  {m.upper()}: N={len(vals)} — too few for normality test")
                continue

            arr = np.array(vals)
            # Shapiro-Wilk normality test
            stat_sw, p_sw = sp_stats.shapiro(arr)
            # Skewness and kurtosis
            skew = float(sp_stats.skew(arr))
            kurt = float(sp_stats.kurtosis(arr))  # excess kurtosis
            median = float(np.median(arr))
            mean = float(np.mean(arr))
            iqr = float(np.percentile(arr, 75) - np.percentile(arr, 25))

            normal = "YES" if p_sw > 0.05 else "NO"
            print(f"  {m.upper()} (N={len(vals)}):")
            print(f"    Mean={mean:.2f}  Median={median:.2f}  Δ(mean-median)={mean-median:+.2f}")
            print(f"    Std={np.std(arr, ddof=1):.2f}  IQR={iqr:.2f}")
            print(f"    Skewness={skew:+.3f}  Kurtosis={kurt:+.3f}")
            print(f"    Shapiro-Wilk: W={stat_sw:.4f}, p={p_sw:.4f} → Normal? {normal}")
            print(f"    Range: [{min(vals):.2f}, {max(vals):.2f}]")
            # Flag if mean-median divergence > 10% of std
            std = np.std(arr, ddof=1)
            if std > 0 and abs(mean - median) / std > 0.3:
                print(f"    ⚠ Mean-median divergence > 0.3σ → median may be more representative")


def analysis_2_per_sequence_euroc(valid):
    """Per-sequence breakdown for EuRoC — which sequences are hard?"""
    print("\n" + "=" * 80)
    print("ANALYSIS 2: EuRoC Per-Sequence Difficulty Map")
    print("=" * 80)

    # Collect fold-level data
    seq_data = defaultdict(lambda: defaultdict(list))  # seq -> model -> [imps]
    seq_baselines = defaultdict(list)  # seq -> [baseline_deg]
    seq_errors = defaultdict(lambda: defaultdict(list))  # seq -> model -> [error_deg]

    for m in MODELS:
        recs = filt(valid, model=m, dataset="euroc", pinn=False, ood=False)
        recs = [r for r in recs if r.get("loss") in ("mse", None, "unknown")]
        if m == "transformer":
            recs = [r for r in recs if r.get("transformer_variant", "standard") == "standard"]
        deduped = best_per_seed(recs)

        for r in deduped:
            for f in r.get("fold_data", []):
                seq = f.get("test_room", "?")
                b = f.get("baseline_final_deg")
                e = f.get("corrected_final_deg")
                if b is not None and e is not None and b > 0:
                    imp = (1 - e / b) * 100
                    seq_data[seq][m].append(imp)
                    seq_errors[seq][m].append(e)
                    seq_baselines[seq].append(b)

    print(f"\n{'Sequence':<10} {'Baseline°':>10} ", end="")
    for m in MODELS:
        print(f"  {'Imp%':>7} {'Err°':>7} {'Std%':>6}", end="")
    print(f"  {'Best':>12} {'Worst':>12} {'Gap':>6}")
    print("─" * 130)

    for seq in sorted(seq_data.keys()):
        base = np.mean(seq_baselines[seq])
        print(f"{seq:<10} {base:>10.1f} ", end="")

        best_model, best_val = "", -999
        worst_model, worst_val = "", 999
        for m in MODELS:
            imps = seq_data[seq].get(m, [])
            errs = seq_errors[seq].get(m, [])
            if imps:
                mi = np.mean(imps)
                me = np.mean(errs)
                si = np.std(imps, ddof=1) if len(imps) > 1 else 0
                print(f"  {mi:>7.2f} {me:>7.2f} {si:>6.2f}", end="")
                if mi > best_val:
                    best_val = mi; best_model = m.upper()
                if mi < worst_val:
                    worst_val = mi; worst_model = m.upper()
            else:
                print(f"  {'---':>7} {'---':>7} {'---':>6}", end="")
        gap = best_val - worst_val if best_val > -999 and worst_val < 999 else 0
        print(f"  {best_model:>12} {worst_model:>12} {gap:>6.2f}pp")

    # Rank consistency: does the same model always win?
    print(f"\nRank consistency across sequences:")
    for m in MODELS:
        ranks = []
        for seq in sorted(seq_data.keys()):
            means = {m2: np.mean(seq_data[seq].get(m2, [0])) for m2 in MODELS if seq_data[seq].get(m2)}
            if m in means and len(means) > 1:
                rank = 1 + sum(1 for v in means.values() if v > means[m])
                ranks.append(rank)
        if ranks:
            print(f"  {m.upper():<12}: mean rank = {np.mean(ranks):.2f}, ranks = {ranks}")


def analysis_3_seed_correlation(valid):
    """Cross-model seed correlation — does a good seed for LSTM also help MLP?"""
    print("\n" + "=" * 80)
    print("ANALYSIS 3: Cross-Model Seed Correlation")
    print("=" * 80)
    print("If correlation is high → performance driven by data split, not model quality")
    print("If correlation is low → models genuinely respond differently to data")

    for ds in ["euroc", "tumvi"]:
        ds_label = "EuRoC" if ds == "euroc" else "TUM-VI"
        print(f"\n{'─' * 40} {ds_label} {'─' * 40}")

        model_seeds = {}
        for m in MODELS:
            recs = filt(valid, model=m, dataset=ds, pinn=False, ood=False)
            recs = [r for r in recs if r.get("loss") in ("mse", None, "unknown")]
            if m == "transformer":
                recs = [r for r in recs if r.get("transformer_variant", "standard") == "standard"]
            deduped = best_per_seed(recs)
            model_seeds[m] = {r["seed"]: r["global_imp"] for r in deduped if r.get("seed")}

        pairs = list(combinations(MODELS, 2))
        print(f"\n{'Pair':<25} {'N common':>8} {'Pearson r':>10} {'p-value':>10} {'Spearman ρ':>10} {'Interpretation':<25}")
        print("─" * 95)

        for ma, mb in pairs:
            common = sorted(set(model_seeds.get(ma, {})) & set(model_seeds.get(mb, {})))
            if len(common) < 4:
                print(f"{ma.upper()+' vs '+mb.upper():<25} {len(common):>8}    insufficient data")
                continue
            a = np.array([model_seeds[ma][s] for s in common])
            b = np.array([model_seeds[mb][s] for s in common])
            r_pearson, p_pearson = sp_stats.pearsonr(a, b)
            r_spearman, p_spearman = sp_stats.spearmanr(a, b)

            if abs(r_pearson) > 0.7:
                interp = "STRONG → split-driven"
            elif abs(r_pearson) > 0.4:
                interp = "MODERATE"
            else:
                interp = "WEAK → model-driven"
            print(f"{ma.upper()+' vs '+mb.upper():<25} {len(common):>8} {r_pearson:>+10.3f} {p_pearson:>10.4f} {r_spearman:>+10.3f}  {interp}")


def analysis_4_ood_decomposition(valid):
    """Decompose OOD benefit: is it ALL from Room1 fallback?"""
    print("\n" + "=" * 80)
    print("ANALYSIS 4: OOD Benefit Decomposition — Room1 vs Rooms 2-6")
    print("=" * 80)
    print("Hypothesis: TUM-VI OOD benefit comes entirely from Room1 fallback")

    for m in MODELS:
        recs_base = filt(valid, model=m, dataset="tumvi", pinn=False, ood=False)
        recs_ood = filt(valid, model=m, dataset="tumvi", pinn=False, ood=True)
        recs_base = [r for r in recs_base if r.get("loss") in ("mse", None, "unknown")]
        recs_ood = [r for r in recs_ood if r.get("loss") in ("mse", None, "unknown")]
        if m == "transformer":
            recs_base = [r for r in recs_base if r.get("transformer_variant", "standard") == "standard"]
            recs_ood = [r for r in recs_ood if r.get("transformer_variant", "standard") == "standard"]

        # Seed-match
        base_by_seed = {r["seed"]: r for r in best_per_seed(recs_base) if r.get("seed")}
        ood_by_seed = {r["seed"]: r for r in best_per_seed(recs_ood) if r.get("seed")}
        common = sorted(set(base_by_seed) & set(ood_by_seed))

        if len(common) < 2:
            continue

        print(f"\n  {m.upper()} (N={len(common)} seed-matched pairs):")

        # Compute global_imp with and without Room1 for both base and OOD
        for label, by_seed in [("Base", base_by_seed), ("OOD", ood_by_seed)]:
            all_imps = []
            noroom1_imps = []
            room1_errors = []
            for s in common:
                r = by_seed[s]
                folds = r.get("fold_data", [])

                # All rooms
                tb_all = sum(f.get("baseline_final_deg", 0) for f in folds)
                te_all = sum(f.get("corrected_final_deg", 0) for f in folds)
                if tb_all > 0:
                    all_imps.append((1 - te_all / tb_all) * 100)

                # Without Room1
                tb_nr = sum(f.get("baseline_final_deg", 0) for f in folds if "room1" not in f.get("test_room", "").lower())
                te_nr = sum(f.get("corrected_final_deg", 0) for f in folds if "room1" not in f.get("test_room", "").lower())
                if tb_nr > 0:
                    noroom1_imps.append((1 - te_nr / tb_nr) * 100)

                # Room1 error
                for f in folds:
                    if "room1" in f.get("test_room", "").lower():
                        room1_errors.append(f.get("corrected_final_deg", 0))

            all_mean = np.mean(all_imps) if all_imps else float("nan")
            nr_mean = np.mean(noroom1_imps) if noroom1_imps else float("nan")
            r1_mean = np.mean(room1_errors) if room1_errors else float("nan")

            print(f"    {label:<5}: All rooms={all_mean:.2f}%  Rooms2-6={nr_mean:.2f}%  Room1 error={r1_mean:.1f}°")

        # Compute the OOD delta for each component
        base_all = []
        ood_all = []
        base_nr = []
        ood_nr = []
        for s in common:
            rb = base_by_seed[s]
            ro = ood_by_seed[s]
            for label, by, out_all, out_nr in [("base", rb, base_all, base_nr), ("ood", ro, ood_all, ood_nr)]:
                folds = by.get("fold_data", [])
                tb = sum(f.get("baseline_final_deg", 0) for f in folds)
                te = sum(f.get("corrected_final_deg", 0) for f in folds)
                if tb > 0:
                    out_all.append((1 - te / tb) * 100)
                tb2 = sum(f.get("baseline_final_deg", 0) for f in folds if "room1" not in f.get("test_room", "").lower())
                te2 = sum(f.get("corrected_final_deg", 0) for f in folds if "room1" not in f.get("test_room", "").lower())
                if tb2 > 0:
                    out_nr.append((1 - te2 / tb2) * 100)

        n = min(len(base_all), len(ood_all))
        if n >= 2:
            delta_all = np.mean(np.array(ood_all[:n]) - np.array(base_all[:n]))
            delta_nr = np.mean(np.array(ood_nr[:n]) - np.array(base_nr[:n]))
            print(f"    Δ(OOD-Base): All rooms={delta_all:+.2f}pp  Rooms2-6={delta_nr:+.2f}pp")
            print(f"    → Room1 accounts for {abs(delta_all - delta_nr):.2f}pp of {abs(delta_all):.2f}pp total")
            if abs(delta_all) > 0.1:
                pct = abs(delta_all - delta_nr) / abs(delta_all) * 100
                print(f"    → Room1 contribution: {pct:.0f}%")


def analysis_5_difficulty_vs_improvement(valid):
    """Does baseline drift predict improvement? (Calibration difficulty curve)"""
    print("\n" + "=" * 80)
    print("ANALYSIS 5: Calibration Difficulty Curve")
    print("=" * 80)
    print("Does higher baseline drift → easier to improve?")

    for ds in ["euroc", "tumvi"]:
        ds_label = "EuRoC" if ds == "euroc" else "TUM-VI"
        print(f"\n{'─' * 40} {ds_label} {'─' * 40}")

        for m in MODELS:
            recs = filt(valid, model=m, dataset=ds, pinn=False, ood=False)
            recs = [r for r in recs if r.get("loss") in ("mse", None, "unknown")]
            if m == "transformer":
                recs = [r for r in recs if r.get("transformer_variant", "standard") == "standard"]
            deduped = best_per_seed(recs)

            baselines = []
            imps = []
            abs_errors = []
            for r in deduped:
                for f in r.get("fold_data", []):
                    b = f.get("baseline_final_deg")
                    e = f.get("corrected_final_deg")
                    if b is not None and e is not None and b > 0:
                        baselines.append(b)
                        imps.append((1 - e / b) * 100)
                        abs_errors.append(e)

            if len(baselines) < 5:
                continue

            arr_b = np.array(baselines)
            arr_i = np.array(imps)
            arr_e = np.array(abs_errors)

            r_imp, p_imp = sp_stats.pearsonr(arr_b, arr_i)
            r_err, p_err = sp_stats.pearsonr(arr_b, arr_e)

            # Bin by baseline magnitude
            low = arr_b < np.percentile(arr_b, 25)
            high = arr_b > np.percentile(arr_b, 75)

            print(f"\n  {m.upper()} (N={len(baselines)} fold-observations):")
            print(f"    Baseline vs Improvement: r={r_imp:+.3f} (p={p_imp:.4f})")
            print(f"    Baseline vs Abs Error:   r={r_err:+.3f} (p={p_err:.4f})")
            if np.any(low) and np.any(high):
                print(f"    Low-drift quartile (baseline<{np.percentile(arr_b, 25):.1f}°): "
                      f"imp={np.mean(arr_i[low]):.1f}%, err={np.mean(arr_e[low]):.1f}°")
                print(f"    High-drift quartile (baseline>{np.percentile(arr_b, 75):.1f}°): "
                      f"imp={np.mean(arr_i[high]):.1f}%, err={np.mean(arr_e[high]):.1f}°")


def analysis_6_capacity_vs_variance(valid):
    """Does model capacity predict variance? (Overfitting diagnostic)"""
    print("\n" + "=" * 80)
    print("ANALYSIS 6: Model Capacity vs Variance (Overfitting Diagnostic)")
    print("=" * 80)

    params = {"mlp": 5571, "lstm": 60548, "tcn": 241252, "transformer": 530947}
    transformer_params = {"standard": 530947, "seq50": 530947, "small": 117000}

    for ds in ["euroc", "tumvi"]:
        ds_label = "EuRoC" if ds == "euroc" else "TUM-VI"
        print(f"\n{'─' * 40} {ds_label} {'─' * 40}")
        print(f"  {'Model':<15} {'Params':>8} {'N':>4} {'Mean%':>8} {'Std%':>8} {'CV%':>8} {'Range':>12} {'Std/Param':>12}")
        print("  " + "─" * 85)

        for m in MODELS:
            recs = filt(valid, model=m, dataset=ds, pinn=False, ood=False)
            recs = [r for r in recs if r.get("loss") in ("mse", None, "unknown")]
            if m == "transformer":
                recs = [r for r in recs if r.get("transformer_variant", "standard") == "standard"]
            deduped = best_per_seed(recs)
            vals = [r["global_imp"] for r in deduped]
            if not vals:
                continue
            mean = np.mean(vals)
            std = np.std(vals, ddof=1) if len(vals) > 1 else 0
            cv = std / abs(mean) * 100 if abs(mean) > 0.01 else float("inf")
            rng = max(vals) - min(vals)
            std_per_param = std / params[m] * 1e6  # std per million params
            print(f"  {m.upper():<15} {params[m]:>8} {len(vals):>4} {mean:>8.2f} {std:>8.2f} {cv:>8.2f} "
                  f"{rng:>12.2f} {std_per_param:>12.4f}")

        # Transformer variants
        print(f"\n  Transformer variants ({ds_label}):")
        for v in ["standard", "seq50", "small"]:
            recs = filt(valid, model="transformer", dataset=ds, pinn=False, ood=False, transformer_variant=v)
            recs = [r for r in recs if r.get("loss") == "huber"]
            deduped = best_per_seed(recs)
            vals = [r["global_imp"] for r in deduped]
            if not vals:
                continue
            mean = np.mean(vals)
            std = np.std(vals, ddof=1) if len(vals) > 1 else 0
            p = transformer_params[v]
            print(f"    {v:<12} ({p:>6} params): N={len(vals)}, mean={mean:.2f}%, std={std:.2f}%")


def analysis_7_loss_x_room_interaction(valid):
    """Loss function × room interaction for TUM-VI TCN anomaly."""
    print("\n" + "=" * 80)
    print("ANALYSIS 7: Loss × Room Interaction (TCN TUM-VI Huber anomaly)")
    print("=" * 80)
    print("TCN TUM-VI: MSE 8.77% → Huber 19.21% (+10.44pp). Where does this come from?")

    for loss in ["mse", "huber"]:
        recs = filt(valid, model="tcn", dataset="tumvi", pinn=False, ood=False, loss=loss)
        deduped = best_per_seed(recs)
        if not deduped:
            continue

        print(f"\n  TCN × {loss.upper()} (N={len(deduped)} seeds):")
        room_data = defaultdict(list)  # room -> [(baseline, error, imp)]
        for r in deduped:
            for f in r.get("fold_data", []):
                room = f.get("test_room", "?")
                b = f.get("baseline_final_deg", 0)
                e = f.get("corrected_final_deg", 0)
                if b > 0:
                    room_data[room].append((b, e, (1 - e / b) * 100))

        print(f"    {'Room':<8} {'N':>4} {'Baseline°':>10} {'Error°':>10} {'Imp%':>8} {'Std%':>8}")
        total_b = total_e = 0
        for room in sorted(room_data.keys()):
            vals = room_data[room]
            baselines = [v[0] for v in vals]
            errors = [v[1] for v in vals]
            imps = [v[2] for v in vals]
            total_b += sum(baselines)
            total_e += sum(errors)
            print(f"    {room:<8} {len(vals):>4} {np.mean(baselines):>10.1f} {np.mean(errors):>10.1f} "
                  f"{np.mean(imps):>8.1f} {np.std(imps, ddof=1) if len(imps)>1 else 0:>8.1f}")

        if total_b > 0:
            print(f"    {'GLOBAL':<8} {'':>4} {'':>10} {'':>10} {(1-total_e/total_b)*100:>8.2f}")

    # Also check MLP and LSTM for comparison
    for m in ["mlp", "lstm"]:
        print(f"\n  {m.upper()} MSE vs Huber on TUM-VI:")
        for loss in ["mse", "huber"]:
            recs = filt(valid, model=m, dataset="tumvi", pinn=False, ood=False, loss=loss)
            deduped = best_per_seed(recs)
            if not deduped:
                continue

            room1_imps = []
            other_imps = []
            for r in deduped:
                for f in r.get("fold_data", []):
                    room = f.get("test_room", "")
                    b = f.get("baseline_final_deg", 0)
                    e = f.get("corrected_final_deg", 0)
                    if b > 0:
                        imp = (1 - e / b) * 100
                        if "room1" in room.lower():
                            room1_imps.append(imp)
                        else:
                            other_imps.append(imp)

            r1 = np.mean(room1_imps) if room1_imps else float("nan")
            other = np.mean(other_imps) if other_imps else float("nan")
            print(f"    {loss.upper():<6}: Room1={r1:+.1f}%  Rooms2-6={other:.1f}%  (N seeds={len(deduped)})")


def analysis_8_outlier_seeds(valid):
    """Which seeds are consistent outliers across models?"""
    print("\n" + "=" * 80)
    print("ANALYSIS 8: Outlier Seed Detection")
    print("=" * 80)

    for ds in ["euroc", "tumvi"]:
        ds_label = "EuRoC" if ds == "euroc" else "TUM-VI"
        print(f"\n{'─' * 40} {ds_label} {'─' * 40}")

        seed_imps = defaultdict(dict)  # seed -> model -> imp
        for m in MODELS:
            recs = filt(valid, model=m, dataset=ds, pinn=False, ood=False)
            recs = [r for r in recs if r.get("loss") in ("mse", None, "unknown")]
            if m == "transformer":
                recs = [r for r in recs if r.get("transformer_variant", "standard") == "standard"]
            deduped = best_per_seed(recs)
            for r in deduped:
                if r.get("seed"):
                    seed_imps[r["seed"]][m] = r["global_imp"]

        # Find seeds with data for multiple models
        multi = {s: d for s, d in seed_imps.items() if len(d) >= 2}
        if not multi:
            continue

        print(f"\n  {'Seed':>8}", end="")
        for m in MODELS:
            print(f" {m.upper():>10}", end="")
        print(f" {'Z-mean':>8}")
        print("  " + "─" * 60)

        # Compute z-scores for each model
        model_stats = {}
        for m in MODELS:
            vals = [d.get(m) for d in multi.values() if m in d]
            if len(vals) >= 2:
                model_stats[m] = (np.mean(vals), np.std(vals, ddof=1))

        seed_z = {}
        for s in sorted(multi.keys()):
            z_scores = []
            print(f"  {s:>8}", end="")
            for m in MODELS:
                v = multi[s].get(m)
                if v is not None and m in model_stats:
                    mu, sig = model_stats[m]
                    z = (v - mu) / sig if sig > 0 else 0
                    z_scores.append(z)
                    flag = " ⚠" if abs(z) > 1.5 else ""
                    print(f" {v:>8.2f}{flag}", end="")
                else:
                    print(f" {'---':>10}", end="")
            z_mean = np.mean(z_scores) if z_scores else float("nan")
            seed_z[s] = z_mean
            flag = " ← OUTLIER" if abs(z_mean) > 1.0 else ""
            print(f" {z_mean:>+8.2f}{flag}")

        # Summary
        best_seed = max(seed_z, key=seed_z.get)
        worst_seed = min(seed_z, key=seed_z.get)
        print(f"\n  Consistently best seed: {best_seed} (z={seed_z[best_seed]:+.2f})")
        print(f"  Consistently worst seed: {worst_seed} (z={seed_z[worst_seed]:+.2f})")


def analysis_9_absolute_error_perspective(valid):
    """Reframe everything in absolute error (degrees) instead of improvement %."""
    print("\n" + "=" * 80)
    print("ANALYSIS 9: Absolute Error Perspective (degrees)")
    print("=" * 80)
    print("Improvement % hides absolute performance. A model at 95% on 180° baseline")
    print("still has 9° error. Is that good enough for navigation?")

    for ds in ["euroc", "tumvi"]:
        ds_label = "EuRoC" if ds == "euroc" else "TUM-VI"
        print(f"\n{'─' * 40} {ds_label} {'─' * 40}")
        print(f"  {'Model':<12} {'N':>4} {'Baseline°':>10} {'Error°':>10} {'Error Std°':>10} {'Best°':>8} {'Worst°':>8} {'Imp%':>8}")
        print("  " + "─" * 80)

        for m in MODELS:
            recs = filt(valid, model=m, dataset=ds, pinn=False, ood=False)
            recs = [r for r in recs if r.get("loss") in ("mse", None, "unknown")]
            if m == "transformer":
                recs = [r for r in recs if r.get("transformer_variant", "standard") == "standard"]
            deduped = best_per_seed(recs)

            all_errors = []
            all_baselines = []
            for r in deduped:
                for f in r.get("fold_data", []):
                    b = f.get("baseline_final_deg")
                    e = f.get("corrected_final_deg")
                    if b is not None and e is not None:
                        all_errors.append(e)
                        all_baselines.append(b)

            if not all_errors:
                continue

            arr_e = np.array(all_errors)
            arr_b = np.array(all_baselines)
            global_imp = (1 - arr_e.sum() / arr_b.sum()) * 100

            print(f"  {m.upper():<12} {len(deduped):>4} {np.mean(arr_b):>10.1f} {np.mean(arr_e):>10.1f} "
                  f"{np.std(arr_e, ddof=1):>10.1f} {np.min(arr_e):>8.1f} {np.max(arr_e):>8.1f} {global_imp:>8.2f}")

        # Navigation context
        if ds == "euroc":
            print(f"\n  Navigation context (EuRoC, ~120s sequences):")
            print(f"  - 1° error over 120s ≈ 0.008°/s drift rate")
            print(f"  - Tactical-grade IMU: < 1°/hr = 0.00028°/s")
            print(f"  - Consumer MEMS (BMI160): ~10-20°/hr = 0.003-0.006°/s")
            print(f"  - Model residual error ~5-10° ≈ 0.04-0.08°/s → still consumer-grade")


def analysis_10_effect_size_consistency(valid):
    """Are effect sizes consistent across seeds, or driven by a few outliers?"""
    print("\n" + "=" * 80)
    print("ANALYSIS 10: Effect Size Stability — Bootstrap Hedges' g distribution")
    print("=" * 80)
    print("If g varies wildly across bootstrap samples, the reported g is unreliable.")

    for ds in ["euroc", "tumvi"]:
        ds_label = "EuRoC" if ds == "euroc" else "TUM-VI"
        print(f"\n{'─' * 40} {ds_label} {'─' * 40}")

        model_seeds = {}
        for m in MODELS:
            recs = filt(valid, model=m, dataset=ds, pinn=False, ood=False)
            recs = [r for r in recs if r.get("loss") in ("mse", None, "unknown")]
            if m == "transformer":
                recs = [r for r in recs if r.get("transformer_variant", "standard") == "standard"]
            deduped = best_per_seed(recs)
            model_seeds[m] = {r["seed"]: r["global_imp"] for r in deduped if r.get("seed")}

        for ma, mb in [("mlp", "lstm"), ("mlp", "tcn"), ("lstm", "tcn")]:
            common = sorted(set(model_seeds.get(ma, {})) & set(model_seeds.get(mb, {})))
            if len(common) < 4:
                continue

            a = np.array([model_seeds[ma][s] for s in common])
            b = np.array([model_seeds[mb][s] for s in common])
            diff = a - b
            n = len(diff)

            # Bootstrap g
            g_boot = []
            for _ in range(5000):
                idx = np.random.choice(n, n, replace=True)
                d = diff[idx]
                sd = np.std(d, ddof=1)
                if sd > 0:
                    g = np.mean(d) / sd * (1 - 3 / (4 * (n - 1) - 1))
                    g_boot.append(g)

            if g_boot:
                g_arr = np.array(g_boot)
                g_obs = np.mean(diff) / np.std(diff, ddof=1) * (1 - 3 / (4 * (n - 1) - 1))
                ci_lo = np.percentile(g_arr, 2.5)
                ci_hi = np.percentile(g_arr, 97.5)
                # Does CI include 0?
                includes_zero = ci_lo <= 0 <= ci_hi
                print(f"  {ma.upper()} vs {mb.upper()} (N={n}): g={g_obs:+.3f}, "
                      f"95% CI=[{ci_lo:+.3f}, {ci_hi:+.3f}], "
                      f"CI includes 0: {'YES → UNRELIABLE' if includes_zero else 'NO → robust'}")


# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════

def main():
    print("Loading data...")
    records = load_all()
    valid = valid_baseline(records)
    print(f"Loaded {len(records)} total, {len(valid)} valid\n")

    analysis_1_distribution_shape(valid)
    analysis_2_per_sequence_euroc(valid)
    analysis_3_seed_correlation(valid)
    analysis_4_ood_decomposition(valid)
    analysis_5_difficulty_vs_improvement(valid)
    analysis_6_capacity_vs_variance(valid)
    analysis_7_loss_x_room_interaction(valid)
    analysis_8_outlier_seeds(valid)
    analysis_9_absolute_error_perspective(valid)
    analysis_10_effect_size_consistency(valid)


if __name__ == "__main__":
    main()
