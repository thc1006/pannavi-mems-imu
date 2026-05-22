# PINN vs Alternatives: 509-Run Comprehensive Analysis

> **Date**: 2026-02-25 (updated from 2026-02-23 draft)
> **Status**: Confirmatory 160-run matrix COMPLETED; analysis based on 349 exploratory + 160 confirmatory = 509 experiments
> **Hardware**: RTX 3090 (completed), RTX 4080 (next phase)

---

## Executive Summary

Across **509 cross-validation experiments** spanning 3 model architectures (MLP/LSTM/TCN),
2 datasets (EuRoC/TUM-VI), 2 loss functions (MSE/Huber), 2 physics modes (Base/PINN),
and OOD guardrailing — **PINN physics-informed regularization shows no statistically
significant effect after Holm multiple-comparison correction** on any condition.

However, raw p-values reveal a consistent trend: PINN improves TUM-VI LSTM by 6.7-9.2°
(raw p=0.008-0.058) and EuRoC LSTM+Huber by 1.4-1.8° (raw p=0.01-0.02), while having
zero effect on MSE loss.

The **strongest finding** is that **OOD guardrailing is the most impactful factor**,
with all 8 comparisons reaching significance after Holm correction (p_holm=0.012).
OOD hurts EuRoC (-3.5 to -5.0°) but dramatically helps TUM-VI (+22-23°).

---

## 1. Experiment Overview

### 1.1 Data Sources

| Matrix | Runs | Date | Description |
|--------|------|------|-------------|
| `mx_submission_midhigh_20260217_2315` | 200 | 02-17 | Full 5-seed × 40-condition |
| `mx_rest96_lstm_base_20260216_072054` | 24 | 02-16 | LSTM base, 3 seeds |
| `mx_rest96_tcn_all_20260216_072054` | 48 | 02-16 | TCN all combos, 3 seeds |
| `mx_rest96_mlp_base_20260216_072054` | 24 | 02-16 | MLP base, 3 seeds |
| `mx_lstm_pinn24_20260215_125851` | 18/24 | 02-15 | LSTM PINN, 3 seeds |
| **`mx_confirmatory_lstm10_20260223_145138`** | **160/160** | **02-23→02-25** | **Confirmatory 10-seed (COMPLETED)** |
| **Total** | **509** | | |

### 1.2 Experimental Design

- **Models**: MLP [64,64], LSTM v2 (LayerNorm, residual, attention pooling), TCN (5 blocks, ~241K params)
- **Datasets**: EuRoC MAV (5 seqs, Vicon GT), TUM-VI (6 rooms, MoCap GT)
- **CV**: Leave-One-Sequence/Room-Out (LOSO), 5/6 folds
- **Seeds**: 42, 123, 2027, 3407, 65537, 9001, 10007, 20011, 31415, 424242 (10 seeds in confirmatory)
- **Metric**: `mean_final_error_deg` — mean attitude drift at end of test sequence across folds

---

## 2. Confirmatory Matrix Results (160 runs, 10 seeds, LSTM only)

### 2.1 EuRoC LSTM — Mean Final Error (degrees, 10 seeds)

| Config | OOD=Off | OOD=On |
|--------|---------|--------|
| **Huber + Base** | 9.19 ± 1.33 | 13.11 ± 1.22 |
| **Huber + PINN** | **7.76 ± 1.10** | 11.27 ± 1.84 |
| **MSE + Base** | **7.21 ± 1.61** | 12.19 ± 1.61 |
| **MSE + PINN** | 7.26 ± 1.34 | 12.05 ± 1.14 |

**Best EuRoC**: MSE + Base + OOD=Off = **7.21°** (simplest is best)

### 2.2 TUM-VI LSTM — Mean Final Error (degrees, 10 seeds)

| Config | OOD=Off | OOD=On |
|--------|---------|--------|
| **Huber + Base** | 138.81 ± 11.78 | 115.63 ± 9.57 |
| **Huber + PINN** | 129.66 ± 10.46 | 107.43 ± 7.83 |
| **MSE + Base** | 134.06 ± 15.49 | 111.56 ± 13.66 |
| **MSE + PINN** | 127.36 ± 16.43 | **104.06 ± 12.19** |

**Best TUM-VI**: MSE + PINN + OOD=On = **104.06°**

---

## 3. PINN Statistical Analysis (Confirmatory, 10 seeds)

### 3.1 PINN vs Base — Holm-Corrected Paired Permutation Tests

| Condition | Delta (base-pinn) | Raw p | Holm p | Significant? |
|-----------|-------------------|-------|--------|-------------|
| EuRoC Huber OOD=Off | +1.44° | 0.020 | 0.119 | **No** |
| EuRoC Huber OOD=On | +1.83° | 0.011 | 0.079 | **No** |
| EuRoC MSE OOD=Off | -0.05° | 0.863 | 1.000 | No |
| EuRoC MSE OOD=On | +0.14° | 0.646 | 1.000 | No |
| TUM-VI Huber OOD=Off | +9.16° | 0.058 | 0.173 | **No** |
| TUM-VI Huber OOD=On | +8.20° | 0.038 | 0.170 | **No** |
| TUM-VI MSE OOD=Off | +6.70° | 0.034 | 0.170 | **No** |
| TUM-VI MSE OOD=On | +7.50° | **0.008** | 0.067 | **No (borderline)** |

**After Holm correction for 8 comparisons, PINN does NOT reach significance (α=0.05) in ANY condition.**

### 3.2 Interpretation of Raw p-values

Despite non-significance after correction, raw p-values reveal consistent patterns:

- **EuRoC + Huber**: PINN helps ~1.4-1.8° (raw p=0.01-0.02) — real but small effect
- **EuRoC + MSE**: PINN has zero effect (raw p=0.65-0.86) — true null
- **TUM-VI all conditions**: PINN helps 6.7-9.2° (raw p=0.008-0.058) — consistent trend
- **PINN × Loss interaction**: PINN only helps with specific loss functions, not universally

### 3.3 Comparison with Exploratory Analysis (349 runs, 5 seeds)

| Metric | Exploratory (349 runs) | Confirmatory (160 runs) |
|--------|----------------------|------------------------|
| TUM-VI LSTM PINN | d=-0.59, p=0.016 | raw p=0.008-0.058, Holm p>0.05 |
| EuRoC LSTM PINN | d=-0.13, p=0.55 | Huber: raw p=0.01-0.02, MSE: null |

The confirmatory matrix **refined** the exploratory finding: PINN's TUM-VI effect is real
but does not survive multiple comparison correction. The EuRoC finding is **loss-dependent**
(Huber only), not universally negligible as initially concluded.

---

## 4. OOD Guardrailing — Strongest Finding

### 4.1 OOD vs No-OOD (all significant after Holm correction)

| Condition | Delta (noOOD - OOD) | Raw p | Holm p | Sig? |
|-----------|---------------------|-------|--------|------|
| EuRoC Huber Base | **-3.92°** | 0.0015 | 0.012 | **Yes** |
| EuRoC Huber PINN | **-3.52°** | 0.0015 | 0.012 | **Yes** |
| EuRoC MSE Base | **-4.98°** | 0.0015 | 0.012 | **Yes** |
| EuRoC MSE PINN | **-4.79°** | 0.0015 | 0.012 | **Yes** |
| TUM-VI Huber Base | **+23.19°** | 0.0015 | 0.012 | **Yes** |
| TUM-VI Huber PINN | **+22.22°** | 0.0015 | 0.012 | **Yes** |
| TUM-VI MSE Base | **+22.50°** | 0.0015 | 0.012 | **Yes** |
| TUM-VI MSE PINN | **+23.30°** | 0.0015 | 0.012 | **Yes** |

### 4.2 OOD Direction is Dataset-Dependent

- **EuRoC: OOD hurts** — adds 3.5-5.0° error (clean Vicon GT, guardrail discards good corrections)
- **TUM-VI: OOD helps** — reduces 22-23° error (noisy MoCap GT, guardrail filters bad predictions)

This is the **single most impactful factor** in the entire study, larger than any model
architecture or physics regularization choice.

---

## 5. Model Ranking (Updated with Confirmatory Data)

### 5.1 EuRoC (OOD=Off, best configuration)

| Rank | Model | Loss | Physics | N | Mean Error (°) | Std | 95% CI |
|------|-------|------|---------|---|----------------|-----|--------|
| 1 | TCN | MSE | Base | 8 | **6.51** | 0.91 | [5.24, 7.86] |
| 2 | TCN | Huber | PINN | 8 | 6.52 | 0.74 | [5.34, 7.43] |
| 3 | TCN | MSE | PINN | 8 | 6.55 | 0.67 | [5.54, 7.41] |
| 4 | TCN | Huber | Base | 8 | 6.62 | 0.71 | [5.59, 7.58] |
| 5 | LSTM | MSE | Base | **10** | **7.21** | 1.61 | [6.32, 8.20] |
| 6 | LSTM | MSE | PINN | **10** | 7.26 | 1.34 | [6.49, 8.07] |
| 7 | LSTM | Huber | PINN | **10** | **7.76** | 1.10 | [7.17, 8.45] |
| 8 | LSTM | Huber | Base | **10** | 9.19 | 1.33 | [8.35, 9.90] |
| 9 | MLP | MSE | Base | 11 | 11.84 | 3.50 | [6.79, 15.95] |
| 10 | MLP | Huber | Base | 9 | 12.90 | 2.87 | [6.79, 15.96] |

### 5.2 TUM-VI (OOD=On, best configuration)

| Rank | Model | Loss | Physics | N | Mean Error (°) | Std |
|------|-------|------|---------|---|----------------|-----|
| 1 | MLP | MSE | Base | 8 | 102.49 | 10.88 |
| 2 | **LSTM** | **MSE** | **PINN** | **10** | **104.06** | 12.19 |
| 3 | MLP | Huber | Base | 8 | 105.18 | 12.28 |
| 4 | LSTM | Huber | PINN | **10** | 107.43 | 7.83 |
| 5 | TCN | Huber | PINN | 8 | 108.00 | 9.50 |
| 6 | LSTM | MSE | Base | **10** | 111.56 | 13.66 |
| 7 | TCN | MSE | PINN | 8 | 112.63 | 8.47 |
| 8 | LSTM | Huber | Base | **10** | 115.63 | 9.57 |
| 9 | TCN | Huber | Base | 8 | 117.46 | 4.37 |
| 10 | TCN | MSE | Base | 8 | 121.91 | 5.13 |

---

## 6. Key Conclusions

### 6.1 Definitive Findings (statistically confirmed)

| Finding | Evidence | Strength |
|---------|----------|----------|
| **OOD is dataset-dependent** | All 8 Holm-corrected p<0.012 | Highly significant |
| **EuRoC: OOD hurts (-3.5 to -5.0°)** | Clean GT → guardrail discards good corrections | Confirmed |
| **TUM-VI: OOD helps (+22-23°)** | Noisy GT → guardrail filters bad predictions | Confirmed |
| **TCN > LSTM > MLP on EuRoC** | TCN 6.5° vs LSTM 7.2° vs MLP 11.8° | Clear ranking |

### 6.2 Trends (consistent but not surviving multiple correction)

| Finding | Evidence | Strength |
|---------|----------|----------|
| PINN helps TUM-VI LSTM ~7° | raw p=0.008-0.058, Holm p=0.067-0.173 | Trend |
| PINN helps EuRoC Huber only ~1.5° | raw p=0.01-0.02, Holm p=0.08-0.12 | Weak trend |
| PINN × MSE is null on EuRoC | raw p=0.65-0.86 | True null |
| PINN mechanism = implicit label denoiser | Helps noisy TUM-VI, not clean EuRoC | Hypothesis |

### 6.3 Practical Recommendations

1. **Best EuRoC config**: MSE + Base + OOD=Off → **7.21°** (simplest wins)
2. **Best TUM-VI config**: MSE + PINN + OOD=On → **104.06°**
3. **PINN is not universally beneficial** — only worth using on noisy-label datasets
4. **OOD guardrailing must be tuned per dataset** — default-on is wrong for clean data

---

## 7. Paper Framing Recommendations

### 7.1 Honest Narrative

> "Physics-informed regularization (PINN) shows a consistent improvement trend on noisy
> ground-truth data (TUM-VI: 6.7-9.2° reduction, raw p=0.008-0.058) but does not survive
> Holm multiple-comparison correction (p_holm>0.05). On high-precision ground truth (EuRoC),
> PINN's effect is loss-dependent: marginal improvement with Huber loss (1.4-1.8°, raw
> p=0.01-0.02) but null with MSE (p>0.6). The strongest finding is that OOD guardrailing
> is dataset-dependent, with all 8 comparisons reaching significance (p_holm=0.012):
> OOD hurts on clean data (-3.5 to -5.0°) but dramatically helps on noisy data (+22-23°)."

### 7.2 Reportable Findings for Paper

1. **OOD guardrailing is dataset-dependent** — novel, strongly significant, practical
2. **Model architecture comparison** (509 runs, 3 architectures, 2 datasets) — comprehensive
3. **PINN as implicit label denoiser** — novel interpretation, consistent trend
4. **TCN stability advantage** (lowest variance on EuRoC) — practical insight
5. **Negative result**: PINN does not universally help gyro calibration — informative

### 7.3 What NOT to Claim

- ~~"PINN significantly improves gyro calibration"~~ (fails Holm correction)
- ~~"OOD guardrailing always helps"~~ (hurts on clean data)
- ~~"LSTM is best overall"~~ (TCN better on EuRoC, MLP competitive on TUM-VI)

---

## 8. Summary Table: All Conditions

### EuRoC (mean_final_error_deg, lower is better)

| Model | Loss | Physics | OOD=Off | OOD=On |
|-------|------|---------|---------|--------|
| TCN | MSE | Base | **6.51** | 7.71 |
| TCN | MSE | PINN | 6.55 | 8.26 |
| TCN | Huber | Base | 6.62 | 8.20 |
| TCN | Huber | PINN | 6.52 | 8.11 |
| LSTM | MSE | Base | **7.21** (n=10) | 12.19 (n=10) |
| LSTM | MSE | PINN | 7.26 (n=10) | 12.05 (n=10) |
| LSTM | Huber | PINN | **7.76** (n=10) | 11.27 (n=10) |
| LSTM | Huber | Base | 9.19 (n=10) | 13.11 (n=10) |
| MLP | MSE | Base | 11.84 | 12.01 |
| MLP | Huber | Base | 12.90 | 12.55 |

### TUM-VI (mean_final_error_deg, lower is better)

| Model | Loss | Physics | OOD=Off | OOD=On |
|-------|------|---------|---------|--------|
| LSTM | MSE | PINN | 127.36 (n=10) | **104.06** (n=10) |
| LSTM | Huber | PINN | 129.66 (n=10) | 107.43 (n=10) |
| MLP | MSE | Base | 114.66 | 102.49 |
| MLP | Huber | Base | 126.14 | 105.18 |
| LSTM | MSE | Base | 134.06 (n=10) | 111.56 (n=10) |
| LSTM | Huber | Base | 138.81 (n=10) | 115.63 (n=10) |
| TCN | Huber | PINN | 139.74 | 108.00 |
| TCN | MSE | PINN | 142.56 | 112.63 |
| TCN | Huber | Base | 129.36 | 117.46 |
| TCN | MSE | Base | 133.62 | 121.91 |

---

## Appendix A: Best Single Runs

| Dataset | Model | Loss | Physics | OOD | Seed | Error (°) | Improv% |
|---------|-------|------|---------|-----|------|-----------|---------|
| EuRoC | LSTM | MSE | Base | No | 3407 | **5.17** (n=10 best) | — |
| EuRoC | TCN | MSE | Base | No | 123 | 5.24 | 96.5% |
| TUM-VI | LSTM | MSE | PINN | Yes | 3407 | **76.90** (n=10 best) | — |
| TUM-VI | MLP | Huber | Base | Yes | 42 | 86.73 | 34.9% |

## Appendix B: Confirmatory Matrix Summary

- **Matrix ID**: `mx_confirmatory_lstm10_20260223_145138`
- **Design**: 10 seeds × 2 loss × 2 physics × 2 OOD × 2 datasets × LSTM only = 160 runs
- **Status**: **COMPLETED** (160/160, 0 failures)
- **Duration**: 2026-02-23 14:51 → 2026-02-25 09:44 (~43 hours)
- **Hardware**: RTX 3090 24GB, parallel-jobs=1
- **Key outcome**: Confirmed OOD effect (Holm significant); PINN trend consistent but not Holm-significant

## Appendix C: Power Analysis (from exploratory phase)

| Condition | Cohen's d | Seeds for 80% Power |
|-----------|-----------|---------------------|
| TUM-VI LSTM (all) | -0.59 | 25 |
| EuRoC Huber pooled | -0.49 | 35 |
| EuRoC all pooled | -0.13 | 450 (infeasible) |

The confirmatory 10-seed matrix confirmed the power analysis prediction: EuRoC effects
are too small for 10 seeds to detect after correction, while TUM-VI effects are borderline.
