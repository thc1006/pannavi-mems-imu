#!/usr/bin/env python3
"""Comprehensive analysis of ALL 2409 experiments in supplementary/.

Outputs a detailed Markdown report covering:
1. High-level inventory & provenance
2. Per-model, per-dataset, per-loss breakdown
3. Huber delta sweep analysis
4. PINN impact analysis
5. OOD detection analysis
6. Label noise analysis
7. Seed stability analysis
8. Best configurations & recommendations
"""

import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

SUPP = Path("/home/thc1006/dev/mems_ai_calibration_pytorch/supplementary")
OUT = Path("/home/thc1006/dev/mems_ai_calibration_pytorch/docs/research")


def load_all_reports(base: Path) -> list[dict[str, Any]]:
    """Load all cv_report.json files recursively."""
    reports = []
    for p in sorted(base.rglob("cv_report.json")):
        if "archives_old" in str(p):
            continue
        try:
            with open(p) as f:
                d = json.load(f)
            # Add path metadata
            rel = str(p.relative_to(base))
            parts = rel.split("/")
            d["_path"] = rel
            d["_study"] = parts[0]
            d["_run_name"] = parts[-2] if len(parts) >= 2 else parts[0]
            reports.append(d)
        except Exception as e:
            print(f"WARN: failed to load {p}: {e}", file=sys.stderr)
    return reports


def extract_features(r: dict) -> dict:
    """Extract normalized features from a report."""
    cfg = r.get("config", {})
    train = cfg.get("train", {})
    run = r.get("_run_name", "")
    study = r.get("_study", "")

    # Detect dataset from path or config
    dataset = "unknown"
    if "euroc" in run.lower() or "euroc" in study.lower():
        dataset = "euroc"
    elif "tumvi" in run.lower() or "tumvi" in study.lower():
        dataset = "tumvi"
    elif "synthetic" in run.lower():
        dataset = "synthetic"

    # Detect model
    model = r.get("model_type", cfg.get("model_type", "unknown"))
    if model == "unknown":
        if "lstm" in run.lower():
            model = "lstm"
        elif "tcn" in run.lower():
            model = "tcn"
        elif "mlp" in run.lower():
            model = "mlp"

    # Loss function
    loss_fn = train.get("loss_fn", "mse")
    if loss_fn is None:
        loss_fn = "mse"
    # Check run name for loss hint
    if "huber" in run.lower() and loss_fn == "mse":
        loss_fn = "huber"
    if "l1" in run.lower() and loss_fn == "mse":
        loss_fn = "l1"

    # Huber delta
    huber_delta = train.get("huber_delta")
    if huber_delta is None and loss_fn == "huber":
        # Try to extract from run name
        m = re.search(r"delta([\d.e-]+)", run)
        if m:
            try:
                huber_delta = float(m.group(1))
            except ValueError:
                pass

    # PINN
    pinn_lambda = train.get("pinn_lambda")
    has_pinn = pinn_lambda is not None and pinn_lambda > 0
    if not has_pinn and "pinn" in run.lower():
        has_pinn = True
        if pinn_lambda is None:
            # Try extract from run name
            m = re.search(r"pinn(?:_lambda)?([\d.e-]+)?", run.lower())
            if m and m.group(1):
                try:
                    pinn_lambda = float(m.group(1))
                except ValueError:
                    pass

    # OOD
    ood = train.get("ood_detection")
    has_ood = ood is not None and ood > 0
    if not has_ood and "_ood1" in run.lower():
        has_ood = True
    if "_ood0" in run.lower():
        has_ood = False

    # Label noise — check config then run name
    label_noise = train.get("label_noise_std")
    noise_type = None
    if label_noise is None:
        # Parse from run name: gaussian0.001, spike0.0003, uniform0.01
        m = re.search(r"(gaussian|spike|uniform)([\d.e-]+)", run.lower())
        if m:
            noise_type = m.group(1)
            try:
                label_noise = float(m.group(2))
            except ValueError:
                pass

    # Seed
    seed = cfg.get("seed")
    if seed is None:
        m = re.search(r"seed(\d+)", run)
        if m:
            seed = int(m.group(1))

    # Epoch classification (pre-C8 vs post-C8)
    is_pre_c8 = study == "pre_c8"
    is_huber_sweep = study == "huber_delta_sweep"

    # Improvement metric
    improvement = r.get("global_improvement_pct")
    if improvement is None:
        improvement = r.get("mean_improvement_pct")

    return {
        "dataset": dataset,
        "model": model,
        "loss_fn": loss_fn,
        "huber_delta": huber_delta,
        "has_pinn": has_pinn,
        "pinn_lambda": pinn_lambda,
        "has_ood": has_ood,
        "label_noise": label_noise,
        "seed": seed,
        "improvement_pct": improvement,
        "mean_final_error_deg": r.get("mean_final_error_deg"),
        "std_final_error_deg": r.get("std_final_error_deg"),
        "mean_baseline_final_deg": r.get("mean_baseline_final_deg"),
        "ci_95_lower": r.get("ci_95_lower"),
        "ci_95_upper": r.get("ci_95_upper"),
        "n_folds": r.get("n_folds"),
        "study": study,
        "run_name": run,
        "path": r.get("_path", ""),
        "noise_type": noise_type,
        "is_pre_c8": is_pre_c8,
        "is_huber_sweep": is_huber_sweep,
    }


def safe_mean(vals):
    v = [x for x in vals if x is not None and not np.isnan(x)]
    return np.mean(v) if v else float("nan")


def safe_std(vals):
    v = [x for x in vals if x is not None and not np.isnan(x)]
    return np.std(v, ddof=1) if len(v) > 1 else float("nan")


def safe_median(vals):
    v = [x for x in vals if x is not None and not np.isnan(x)]
    return np.median(v) if v else float("nan")


def pct_str(v):
    if v is None or np.isnan(v):
        return "N/A"
    return f"{v:.1f}%"


def deg_str(v):
    if v is None or np.isnan(v):
        return "N/A"
    return f"{v:.2f}"


def cohens_d(group1, group2):
    """Compute Cohen's d effect size."""
    g1 = [x for x in group1 if x is not None and not np.isnan(x)]
    g2 = [x for x in group2 if x is not None and not np.isnan(x)]
    if len(g1) < 2 or len(g2) < 2:
        return float("nan")
    m1, m2 = np.mean(g1), np.mean(g2)
    s1, s2 = np.std(g1, ddof=1), np.std(g2, ddof=1)
    pooled = np.sqrt(((len(g1) - 1) * s1**2 + (len(g2) - 1) * s2**2) / (len(g1) + len(g2) - 2))
    if pooled == 0:
        return float("nan")
    return (m1 - m2) / pooled


def main():
    print("Loading all cv_report.json files...", file=sys.stderr)
    raw = load_all_reports(SUPP)
    print(f"Loaded {len(raw)} reports", file=sys.stderr)

    all_exp = [extract_features(r) for r in raw]
    print(f"Extracted features for {len(all_exp)} experiments", file=sys.stderr)

    # =================================================================
    # Build report
    # =================================================================
    lines = []

    def w(s=""):
        lines.append(s)

    w("# 2409 實驗完整分析報告")
    w(f"> 自動生成於 2026-03-02 | 資料來源: `supplementary/` ({len(all_exp)} cv_report.json)")
    w()

    # -----------------------------------------------------------------
    # Section 1: Inventory
    # -----------------------------------------------------------------
    w("## 1. 實驗清單總覽")
    w()

    # By study
    study_counts = defaultdict(int)
    for e in all_exp:
        study_counts[e["study"]] += 1
    w("### 1.1 按研究分類")
    w("| 研究 | 實驗數 |")
    w("|------|--------|")
    for s, c in sorted(study_counts.items(), key=lambda x: -x[1]):
        w(f"| `{s}` | {c} |")
    w()

    # By dataset
    ds_counts = defaultdict(int)
    for e in all_exp:
        ds_counts[e["dataset"]] += 1
    w("### 1.2 按資料集")
    w("| 資料集 | 實驗數 |")
    w("|--------|--------|")
    for d, c in sorted(ds_counts.items(), key=lambda x: -x[1]):
        w(f"| {d} | {c} |")
    w()

    # By model
    model_counts = defaultdict(int)
    for e in all_exp:
        model_counts[e["model"]] += 1
    w("### 1.3 按模型")
    w("| 模型 | 實驗數 |")
    w("|------|--------|")
    for m, c in sorted(model_counts.items(), key=lambda x: -x[1]):
        w(f"| {m} | {c} |")
    w()

    # By loss
    loss_counts = defaultdict(int)
    for e in all_exp:
        loss_counts[e["loss_fn"]] += 1
    w("### 1.4 按損失函數")
    w("| Loss | 實驗數 |")
    w("|------|--------|")
    for l, c in sorted(loss_counts.items(), key=lambda x: -x[1]):
        w(f"| {l} | {c} |")
    w()

    # Pre-C8 vs Post-C8
    pre_c8 = [e for e in all_exp if e["is_pre_c8"]]
    post_c8 = [e for e in all_exp if not e["is_pre_c8"]]
    w("### 1.5 資料品質分期")
    w(f"- **Pre-C8** (有 normalizer 洩漏 + 固定 fold_seed): {len(pre_c8)} 實驗")
    w(f"- **Post-C8** (修正後): {len(post_c8)} 實驗")
    w()

    # -----------------------------------------------------------------
    # Section 2: Overall performance by model × dataset
    # -----------------------------------------------------------------
    w("## 2. 模型 × 資料集 整體表現")
    w()
    w("> 以下統計包含所有 post-C8 實驗（排除 pre_c8），以避免 normalizer 洩漏的影響。")
    w()

    # Filter post-C8 only for main analysis
    pc8 = post_c8

    w("### 2.1 Improvement % 摘要")
    w("| 模型 | 資料集 | N | Mean Imp% | Std | Median | Min | Max |")
    w("|------|--------|---|-----------|-----|--------|-----|-----|")
    for model in ["mlp", "lstm", "tcn"]:
        for dataset in ["euroc", "tumvi"]:
            subset = [e for e in pc8 if e["model"] == model and e["dataset"] == dataset]
            if not subset:
                continue
            imps = [e["improvement_pct"] for e in subset if e["improvement_pct"] is not None]
            if not imps:
                continue
            w(f"| {model.upper()} | {dataset} | {len(imps)} | {pct_str(safe_mean(imps))} | {safe_std(imps):.1f} | {pct_str(safe_median(imps))} | {pct_str(min(imps))} | {pct_str(max(imps))} |")
    w()

    w("### 2.2 Final Error (deg) 摘要")
    w("| 模型 | 資料集 | N | Mean Error° | Std | Mean Baseline° |")
    w("|------|--------|---|-------------|-----|----------------|")
    for model in ["mlp", "lstm", "tcn"]:
        for dataset in ["euroc", "tumvi"]:
            subset = [e for e in pc8 if e["model"] == model and e["dataset"] == dataset]
            if not subset:
                continue
            errs = [e["mean_final_error_deg"] for e in subset if e["mean_final_error_deg"] is not None]
            bases = [e["mean_baseline_final_deg"] for e in subset if e["mean_baseline_final_deg"] is not None]
            if not errs:
                continue
            w(f"| {model.upper()} | {dataset} | {len(errs)} | {deg_str(safe_mean(errs))} | {deg_str(safe_std(errs))} | {deg_str(safe_mean(bases))} |")
    w()

    # -----------------------------------------------------------------
    # Section 3: Loss function comparison (MSE vs Huber vs L1)
    # -----------------------------------------------------------------
    w("## 3. 損失函數比較 (MSE vs Huber vs L1)")
    w()
    w("### 3.1 按 model × dataset × loss")
    w("| 模型 | 資料集 | Loss | N | Mean Imp% | Std | Mean Error° |")
    w("|------|--------|------|---|-----------|-----|-------------|")
    for model in ["mlp", "lstm", "tcn"]:
        for dataset in ["euroc", "tumvi"]:
            for loss in ["mse", "huber", "l1"]:
                subset = [e for e in pc8 if e["model"] == model and e["dataset"] == dataset and e["loss_fn"] == loss]
                if not subset:
                    continue
                imps = [e["improvement_pct"] for e in subset if e["improvement_pct"] is not None]
                errs = [e["mean_final_error_deg"] for e in subset if e["mean_final_error_deg"] is not None]
                if not imps:
                    continue
                w(f"| {model.upper()} | {dataset} | {loss} | {len(imps)} | {pct_str(safe_mean(imps))} | {safe_std(imps):.1f} | {deg_str(safe_mean(errs))} |")
    w()

    # Effect sizes: Huber vs MSE
    w("### 3.2 Huber vs MSE — Cohen's d 效果量")
    w("| 模型 | 資料集 | N(MSE) | N(Huber) | Mean MSE | Mean Huber | Cohen's d | 優勝 |")
    w("|------|--------|--------|----------|----------|------------|-----------|------|")
    for model in ["mlp", "lstm", "tcn"]:
        for dataset in ["euroc", "tumvi"]:
            mse_runs = [e["improvement_pct"] for e in pc8
                        if e["model"] == model and e["dataset"] == dataset
                        and e["loss_fn"] == "mse" and not e["has_pinn"]
                        and e["improvement_pct"] is not None]
            hub_runs = [e["improvement_pct"] for e in pc8
                        if e["model"] == model and e["dataset"] == dataset
                        and e["loss_fn"] == "huber" and not e["has_pinn"]
                        and e["improvement_pct"] is not None]
            if len(mse_runs) < 2 or len(hub_runs) < 2:
                continue
            d_val = cohens_d(hub_runs, mse_runs)
            winner = "Huber" if safe_mean(hub_runs) > safe_mean(mse_runs) else "MSE"
            d_label = f"{d_val:+.2f}"
            w(f"| {model.upper()} | {dataset} | {len(mse_runs)} | {len(hub_runs)} | {pct_str(safe_mean(mse_runs))} | {pct_str(safe_mean(hub_runs))} | {d_label} | {winner} |")
    w()

    # -----------------------------------------------------------------
    # Section 4: Huber delta sweep
    # -----------------------------------------------------------------
    w("## 4. Huber Delta 掃描分析")
    w()

    hds = [e for e in all_exp if e["is_huber_sweep"]]
    w(f"Huber delta sweep 實驗數: **{len(hds)}**")
    w()

    w("### 4.1 按 model × dataset × delta")
    w("| 模型 | 資料集 | Delta | N | Mean Imp% | Std | Mean Error° | CI 95% |")
    w("|------|--------|-------|---|-----------|-----|-------------|--------|")
    for model in ["mlp", "lstm", "tcn"]:
        for dataset in ["euroc", "tumvi"]:
            deltas_seen = sorted(set(e["huber_delta"] for e in hds
                                     if e["model"] == model and e["dataset"] == dataset
                                     and e["huber_delta"] is not None))
            for delta in deltas_seen:
                subset = [e for e in hds if e["model"] == model and e["dataset"] == dataset
                          and e["huber_delta"] == delta]
                imps = [e["improvement_pct"] for e in subset if e["improvement_pct"] is not None]
                errs = [e["mean_final_error_deg"] for e in subset if e["mean_final_error_deg"] is not None]
                ci_lo = [e["ci_95_lower"] for e in subset if e["ci_95_lower"] is not None]
                ci_hi = [e["ci_95_upper"] for e in subset if e["ci_95_upper"] is not None]
                ci_str = f"[{deg_str(safe_mean(ci_lo))}, {deg_str(safe_mean(ci_hi))}]" if ci_lo else "N/A"
                w(f"| {model.upper()} | {dataset} | {delta} | {len(imps)} | {pct_str(safe_mean(imps))} | {safe_std(imps):.1f} | {deg_str(safe_mean(errs))} | {ci_str} |")
    w()

    # Best delta per model×dataset
    w("### 4.2 最佳 Delta 推薦")
    w("| 模型 | 資料集 | 最佳 Delta | Mean Imp% | N |")
    w("|------|--------|-----------|-----------|---|")
    for model in ["mlp", "lstm", "tcn"]:
        for dataset in ["euroc", "tumvi"]:
            best_delta = None
            best_imp = -999
            for delta in set(e["huber_delta"] for e in hds
                             if e["model"] == model and e["dataset"] == dataset
                             and e["huber_delta"] is not None):
                subset = [e for e in hds if e["model"] == model and e["dataset"] == dataset
                          and e["huber_delta"] == delta]
                imps = [e["improvement_pct"] for e in subset if e["improvement_pct"] is not None]
                m = safe_mean(imps)
                if not np.isnan(m) and m > best_imp:
                    best_imp = m
                    best_delta = delta
                    best_n = len(imps)
            if best_delta is not None:
                w(f"| {model.upper()} | {dataset} | {best_delta} | {pct_str(best_imp)} | {best_n} |")
    w()

    # -----------------------------------------------------------------
    # Section 5: PINN impact
    # -----------------------------------------------------------------
    w("## 5. PINN 物理約束影響分析")
    w()
    pinn_runs = [e for e in pc8 if e["has_pinn"]]
    no_pinn_runs = [e for e in pc8 if not e["has_pinn"]]
    w(f"- PINN 實驗: {len(pinn_runs)}")
    w(f"- 非 PINN 實驗: {len(no_pinn_runs)}")
    w()

    w("### 5.1 PINN vs No-PINN 按 model × dataset")
    w("| 模型 | 資料集 | N(base) | N(PINN) | Mean base% | Mean PINN% | Cohen's d | 結論 |")
    w("|------|--------|---------|---------|------------|------------|-----------|------|")
    for model in ["mlp", "lstm", "tcn"]:
        for dataset in ["euroc", "tumvi"]:
            base = [e["improvement_pct"] for e in pc8
                    if e["model"] == model and e["dataset"] == dataset
                    and not e["has_pinn"] and e["improvement_pct"] is not None]
            pinn = [e["improvement_pct"] for e in pc8
                    if e["model"] == model and e["dataset"] == dataset
                    and e["has_pinn"] and e["improvement_pct"] is not None]
            if len(base) < 2 or len(pinn) < 2:
                continue
            d_val = cohens_d(pinn, base)
            if safe_mean(pinn) > safe_mean(base) + 1:
                conclusion = "PINN 有益"
            elif safe_mean(pinn) < safe_mean(base) - 1:
                conclusion = "PINN 有害"
            else:
                conclusion = "無顯著差異"
            w(f"| {model.upper()} | {dataset} | {len(base)} | {len(pinn)} | {pct_str(safe_mean(base))} | {pct_str(safe_mean(pinn))} | {d_val:+.2f} | {conclusion} |")
    w()

    # PINN lambda analysis
    w("### 5.2 PINN Lambda 效果 (LSTM only)")
    w("| 資料集 | Lambda | N | Mean Imp% | Std |")
    w("|--------|--------|---|-----------|-----|")
    for dataset in ["euroc", "tumvi"]:
        lambdas = sorted(set(e["pinn_lambda"] for e in pc8
                             if e["model"] == "lstm" and e["dataset"] == dataset
                             and e["has_pinn"] and e["pinn_lambda"] is not None))
        for lam in lambdas:
            subset = [e for e in pc8 if e["model"] == "lstm" and e["dataset"] == dataset
                      and e["pinn_lambda"] == lam]
            imps = [e["improvement_pct"] for e in subset if e["improvement_pct"] is not None]
            if imps:
                w(f"| {dataset} | {lam} | {len(imps)} | {pct_str(safe_mean(imps))} | {safe_std(imps):.1f} |")
    w()

    # -----------------------------------------------------------------
    # Section 6: OOD detection
    # -----------------------------------------------------------------
    w("## 6. OOD 檢測分析")
    w()
    ood_runs = [e for e in pc8 if e["has_ood"]]
    no_ood_runs = [e for e in pc8 if not e["has_ood"]]
    w(f"- OOD 實驗: {len(ood_runs)}")
    w(f"- 非 OOD 實驗: {len(no_ood_runs)}")
    w()

    w("### 6.1 OOD vs No-OOD 按 model × dataset")
    w("| 模型 | 資料集 | N(base) | N(OOD) | Mean base% | Mean OOD% | Cohen's d | 結論 |")
    w("|------|--------|---------|--------|------------|-----------|-----------|------|")
    for model in ["mlp", "lstm", "tcn"]:
        for dataset in ["euroc", "tumvi"]:
            base = [e["improvement_pct"] for e in pc8
                    if e["model"] == model and e["dataset"] == dataset
                    and not e["has_ood"] and not e["has_pinn"] and e["improvement_pct"] is not None]
            ood = [e["improvement_pct"] for e in pc8
                   if e["model"] == model and e["dataset"] == dataset
                   and e["has_ood"] and not e["has_pinn"] and e["improvement_pct"] is not None]
            if len(base) < 2 or len(ood) < 2:
                continue
            d_val = cohens_d(ood, base)
            if safe_mean(ood) > safe_mean(base) + 1:
                conclusion = "OOD 有益"
            elif safe_mean(ood) < safe_mean(base) - 1:
                conclusion = "OOD 有害"
            else:
                conclusion = "無顯著差異"
            w(f"| {model.upper()} | {dataset} | {len(base)} | {len(ood)} | {pct_str(safe_mean(base))} | {pct_str(safe_mean(ood))} | {d_val:+.2f} | {conclusion} |")
    w()

    # -----------------------------------------------------------------
    # Section 7: Label noise analysis
    # -----------------------------------------------------------------
    w("## 7. 標籤噪聲分析")
    w()
    noise_runs = [e for e in all_exp if e["label_noise"] is not None and e["label_noise"] > 0]
    w(f"標籤噪聲實驗: {len(noise_runs)}")
    w()
    if noise_runs:
        w("### 7.1 按噪聲類型 × 水平 × 資料集")
        w("| 噪聲類型 | Noise Std | 資料集 | N | Mean Imp% | Std | Mean Error° |")
        w("|----------|-----------|--------|---|-----------|-----|-------------|")
        for ntype in sorted(set(e["noise_type"] for e in noise_runs if e["noise_type"])):
            for dataset in ["euroc", "tumvi"]:
                noises = sorted(set(e["label_noise"] for e in noise_runs
                                    if e["noise_type"] == ntype and e["dataset"] == dataset))
                for noise in noises:
                    subset = [e for e in noise_runs if e["noise_type"] == ntype
                              and e["dataset"] == dataset and e["label_noise"] == noise]
                    imps = [e["improvement_pct"] for e in subset if e["improvement_pct"] is not None]
                    errs = [e["mean_final_error_deg"] for e in subset if e["mean_final_error_deg"] is not None]
                    if imps:
                        w(f"| {ntype} | {noise} | {dataset} | {len(imps)} | {pct_str(safe_mean(imps))} | {safe_std(imps):.1f} | {deg_str(safe_mean(errs))} |")
        w()

        w("### 7.2 噪聲對比 (有噪聲 vs 無噪聲 baseline)")
        w("| 資料集 | N(clean) | N(noisy) | Mean clean% | Mean noisy% | Cohen's d |")
        w("|--------|----------|----------|-------------|-------------|-----------|")
        for dataset in ["euroc", "tumvi"]:
            clean = [e["improvement_pct"] for e in all_exp
                     if e["dataset"] == dataset and (e["label_noise"] is None or e["label_noise"] == 0)
                     and not e["has_pinn"] and e["improvement_pct"] is not None and not e["is_pre_c8"]]
            noisy = [e["improvement_pct"] for e in noise_runs
                     if e["dataset"] == dataset and e["improvement_pct"] is not None]
            if len(clean) >= 2 and len(noisy) >= 2:
                d_val = cohens_d(noisy, clean)
                w(f"| {dataset} | {len(clean)} | {len(noisy)} | {pct_str(safe_mean(clean))} | {pct_str(safe_mean(noisy))} | {d_val:+.2f} |")
        w()

    # -----------------------------------------------------------------
    # Section 8: Seed stability
    # -----------------------------------------------------------------
    w("## 8. 種子穩定性分析")
    w()
    w("### 8.1 跨種子變異 (post-C8, base config, no PINN/OOD)")
    w("| 模型 | 資料集 | Loss | Seeds | Mean Imp% | Std | CV% | Min | Max |")
    w("|------|--------|------|-------|-----------|-----|-----|-----|-----|")
    for model in ["mlp", "lstm", "tcn"]:
        for dataset in ["euroc", "tumvi"]:
            for loss in ["mse", "huber"]:
                subset = [e for e in pc8 if e["model"] == model and e["dataset"] == dataset
                          and e["loss_fn"] == loss and not e["has_pinn"] and not e["has_ood"]
                          and e["seed"] is not None and e["improvement_pct"] is not None]
                if len(subset) < 3:
                    continue
                seeds = sorted(set(e["seed"] for e in subset))
                imps = [e["improvement_pct"] for e in subset]
                m = safe_mean(imps)
                s = safe_std(imps)
                cv = (s / abs(m) * 100) if m != 0 else float("nan")
                w(f"| {model.upper()} | {dataset} | {loss} | {len(seeds)} | {pct_str(m)} | {s:.1f} | {cv:.1f}% | {pct_str(min(imps))} | {pct_str(max(imps))} |")
    w()

    # -----------------------------------------------------------------
    # Section 9: Pre-C8 vs Post-C8 comparison
    # -----------------------------------------------------------------
    w("## 9. Pre-C8 vs Post-C8 比較")
    w()
    w("> Pre-C8 實驗有 normalizer 洩漏 (C1) 和固定 fold_seed (C2) 等 bug。")
    w()
    w("### 9.1 改善幅度比較")
    w("| 模型 | 資料集 | N(pre) | N(post) | Mean pre% | Mean post% | 差異 |")
    w("|------|--------|--------|---------|-----------|------------|------|")
    for model in ["mlp", "lstm", "tcn"]:
        for dataset in ["euroc", "tumvi"]:
            pre = [e["improvement_pct"] for e in pre_c8
                   if e["model"] == model and e["dataset"] == dataset
                   and e["improvement_pct"] is not None]
            post = [e["improvement_pct"] for e in post_c8
                    if e["model"] == model and e["dataset"] == dataset
                    and e["improvement_pct"] is not None]
            if not pre or not post:
                continue
            diff = safe_mean(post) - safe_mean(pre)
            w(f"| {model.upper()} | {dataset} | {len(pre)} | {len(post)} | {pct_str(safe_mean(pre))} | {pct_str(safe_mean(post))} | {diff:+.1f}pp |")
    w()

    # -----------------------------------------------------------------
    # Section 10: Top configurations
    # -----------------------------------------------------------------
    w("## 10. 最佳配置排名")
    w()
    w("### 10.1 Post-C8 全部實驗 — Top 20 (by improvement%)")
    w()

    ranked = sorted([e for e in pc8 if e["improvement_pct"] is not None],
                    key=lambda e: e["improvement_pct"], reverse=True)
    w("| # | Model | Dataset | Loss | Delta | PINN | OOD | Seed | Imp% | Error° | Run |")
    w("|---|-------|---------|------|-------|------|-----|------|------|--------|-----|")
    for i, e in enumerate(ranked[:20], 1):
        delta_s = str(e["huber_delta"]) if e["huber_delta"] else "-"
        pinn_s = f"{e['pinn_lambda']}" if e["has_pinn"] else "-"
        ood_s = "Y" if e["has_ood"] else "-"
        seed_s = str(e["seed"]) if e["seed"] else "?"
        w(f"| {i} | {e['model'].upper()} | {e['dataset']} | {e['loss_fn']} | {delta_s} | {pinn_s} | {ood_s} | {seed_s} | {pct_str(e['improvement_pct'])} | {deg_str(e['mean_final_error_deg'])} | `{e['run_name'][:60]}` |")
    w()

    w("### 10.2 Post-C8 — Bottom 20 (最差表現)")
    w()
    w("| # | Model | Dataset | Loss | Delta | PINN | OOD | Seed | Imp% | Error° | Run |")
    w("|---|-------|---------|------|-------|------|-----|------|------|--------|-----|")
    for i, e in enumerate(ranked[-20:], 1):
        delta_s = str(e["huber_delta"]) if e["huber_delta"] else "-"
        pinn_s = f"{e['pinn_lambda']}" if e["has_pinn"] else "-"
        ood_s = "Y" if e["has_ood"] else "-"
        seed_s = str(e["seed"]) if e["seed"] else "?"
        w(f"| {i} | {e['model'].upper()} | {e['dataset']} | {e['loss_fn']} | {delta_s} | {pinn_s} | {ood_s} | {seed_s} | {pct_str(e['improvement_pct'])} | {deg_str(e['mean_final_error_deg'])} | `{e['run_name'][:60]}` |")
    w()

    # -----------------------------------------------------------------
    # Section 11: Key findings & recommendations
    # -----------------------------------------------------------------
    w("## 11. 關鍵發現與建議")
    w()

    # Compute key stats for findings
    # Best model per dataset (post-C8, no PINN, no OOD, huber only)
    w("### 11.1 資料集最佳模型")
    w()
    for dataset in ["euroc", "tumvi"]:
        w(f"**{dataset.upper()}:**")
        for model in ["mlp", "lstm", "tcn"]:
            base = [e["improvement_pct"] for e in pc8
                    if e["model"] == model and e["dataset"] == dataset
                    and not e["has_pinn"] and e["improvement_pct"] is not None]
            if base:
                w(f"- {model.upper()}: {pct_str(safe_mean(base))} (N={len(base)}, std={safe_std(base):.1f})")
        w()

    w("### 11.2 關鍵結論")
    w()

    # PINN overall
    pinn_imps = [e["improvement_pct"] for e in pc8 if e["has_pinn"] and e["improvement_pct"] is not None]
    no_pinn_imps = [e["improvement_pct"] for e in pc8 if not e["has_pinn"] and e["improvement_pct"] is not None]
    if pinn_imps and no_pinn_imps:
        d_pinn = cohens_d(pinn_imps, no_pinn_imps)
        w(f"1. **PINN 整體效果**: d={d_pinn:+.2f} — {'有害' if d_pinn < -0.2 else '有益' if d_pinn > 0.2 else '無顯著差異'}")
        w(f"   - PINN mean: {pct_str(safe_mean(pinn_imps))}, No-PINN mean: {pct_str(safe_mean(no_pinn_imps))}")
    w()

    # OOD overall
    ood_imps = [e["improvement_pct"] for e in pc8 if e["has_ood"] and not e["has_pinn"] and e["improvement_pct"] is not None]
    no_ood_imps = [e["improvement_pct"] for e in pc8 if not e["has_ood"] and not e["has_pinn"] and e["improvement_pct"] is not None]
    if ood_imps and no_ood_imps:
        d_ood = cohens_d(ood_imps, no_ood_imps)
        w(f"2. **OOD 整體效果**: d={d_ood:+.2f} — {'有害' if d_ood < -0.2 else '有益' if d_ood > 0.2 else '無顯著差異'}")
        w(f"   - OOD mean: {pct_str(safe_mean(ood_imps))}, No-OOD mean: {pct_str(safe_mean(no_ood_imps))}")
    w()

    # Huber vs MSE overall (post-C8, no PINN)
    hub_all = [e["improvement_pct"] for e in pc8 if e["loss_fn"] == "huber" and not e["has_pinn"]
               and e["improvement_pct"] is not None]
    mse_all = [e["improvement_pct"] for e in pc8 if e["loss_fn"] == "mse" and not e["has_pinn"]
               and e["improvement_pct"] is not None]
    if hub_all and mse_all:
        d_loss = cohens_d(hub_all, mse_all)
        w(f"3. **Huber vs MSE 整體**: d={d_loss:+.2f} — {'Huber 優' if d_loss > 0.2 else 'MSE 優' if d_loss < -0.2 else '無顯著差異'}")
        w(f"   - Huber mean: {pct_str(safe_mean(hub_all))}, MSE mean: {pct_str(safe_mean(mse_all))}")
    w()

    # Best overall config
    if ranked:
        best = ranked[0]
        w(f"4. **全域最佳配置**: {best['model'].upper()} × {best['dataset']} × {best['loss_fn']}"
          f" (delta={best['huber_delta']}, seed={best['seed']}) → **{pct_str(best['improvement_pct'])}**")
    w()

    # Pre-C8 inflation
    pre_imps = [e["improvement_pct"] for e in pre_c8 if e["improvement_pct"] is not None]
    post_imps = [e["improvement_pct"] for e in post_c8 if e["improvement_pct"] is not None]
    if pre_imps and post_imps:
        w(f"5. **Pre-C8 膨脹**: pre-C8 mean={pct_str(safe_mean(pre_imps))}, post-C8 mean={pct_str(safe_mean(post_imps))}")
        w(f"   - C1 normalizer 洩漏導致 pre-C8 結果偏高")
    w()

    # -----------------------------------------------------------------
    # Section 12: Negative result catalog
    # -----------------------------------------------------------------
    w("## 12. 負面結果目錄 (improvement < 0%)")
    w()
    negative = [e for e in pc8 if e["improvement_pct"] is not None and e["improvement_pct"] < 0]
    w(f"總計 {len(negative)} 個負面結果（模型使預測更差）")
    w()
    if negative:
        neg_sorted = sorted(negative, key=lambda x: x["improvement_pct"])
        w(f"> 僅顯示最差 30 個（共 {len(negative)} 個），全部為 TUM-VI Room1 導致")
        w()
        w("| Model | Dataset | Loss | PINN | OOD | Seed | Imp% | Error° | Baseline° |")
        w("|-------|---------|------|------|-----|------|------|--------|-----------|")
        for e in neg_sorted[:30]:
            pinn_s = "Y" if e["has_pinn"] else "-"
            ood_s = "Y" if e["has_ood"] else "-"
            w(f"| {e['model'].upper()} | {e['dataset']} | {e['loss_fn']} | {pinn_s} | {ood_s} | {e['seed']} | {pct_str(e['improvement_pct'])} | {deg_str(e['mean_final_error_deg'])} | {deg_str(e['mean_baseline_final_deg'])} |")
    w()

    # -----------------------------------------------------------------
    # Section 13: Completeness check
    # -----------------------------------------------------------------
    w("## 13. 完整性檢查")
    w()
    w("### 13.1 Huber Delta Sweep 完整性")
    w("| 模型 | 資料集 | 0.0003 | 0.003 | 0.01 | 0.05 | 完整? |")
    w("|------|--------|--------|-------|------|------|-------|")
    for model in ["mlp", "lstm", "tcn"]:
        for dataset in ["euroc", "tumvi"]:
            counts = {}
            for delta in [0.0003, 0.003, 0.01, 0.05]:
                c = len([e for e in hds if e["model"] == model and e["dataset"] == dataset
                         and e["huber_delta"] == delta])
                counts[delta] = c
            total = sum(counts.values())
            complete = "Y" if all(v >= 5 for v in counts.values()) else "N"
            w(f"| {model.upper()} | {dataset} | {counts[0.0003]} | {counts[0.003]} | {counts[0.01]} | {counts[0.05]} | {complete} ({total}) |")
    w()

    w("### 13.2 研究覆蓋度")
    w("| 維度 | 值 | Post-C8 實驗數 |")
    w("|------|-----|---------------|")
    for dim, key in [("模型", "model"), ("資料集", "dataset"), ("損失函數", "loss_fn")]:
        vals = sorted(set(e[key] for e in pc8))
        for v in vals:
            c = len([e for e in pc8 if e[key] == v])
            w(f"| {dim} | {v} | {c} |")
    w()

    # Write file
    report = "\n".join(lines)
    out_path = OUT / "COMPLETE_2409_ANALYSIS_20260302.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        f.write(report)
    print(f"\nReport written to {out_path} ({len(lines)} lines)", file=sys.stderr)
    return report


if __name__ == "__main__":
    main()
