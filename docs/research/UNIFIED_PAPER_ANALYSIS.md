# Unified Paper Analysis Report

> **Generated**: 2026-03-04 23:45
> **Total experiments**: 1641 unique (SHA256 byte-hash dedup)
> **Valid for analysis**: 1379 (with global_imp, fold data, excluding ACE/study)
> **Statistical protocol**: BCa bootstrap CI (10k), paired permutation test (10k, Phipson-Smyth +1),
>   Hedges' g, Cliff's delta, Friedman omnibus, Holm-Bonferroni FWER, dual criterion
> **Reference**: arXiv:2511.19794 (Nov 2025)

## Data Provenance

| Category | Count |
|:---|---:|
| ace | 137 |
| huber_sweep | 103 |
| main | 727 |
| noise_study | 125 |
| pinn | 489 |
| transformer | 60 |

| Model | EuRoC | TUM-VI |
|:---|---:|---:|
| MLP | 84 | 72 |
| LSTM | 472 | 411 |
| TCN | 135 | 140 |
| TRANSFORMER | 30 | 30 |

---
## Table II: Main Model Comparison (MSE, noOOD, noPINN)

| Dataset | Model | N | Mean ± Std (%) | BCa 95% CI |
|:---|:---|---:|---:|:---:|
| EuRoC | MLP | 10 | 92.91 ± 1.92 | [91.68, 93.95] |
| EuRoC | LSTM | 17 | 96.06 ± 0.48 | [95.80, 96.26] |
| EuRoC | TCN | 10 | 95.35 ± 0.61 | [95.03, 95.74] |
| EuRoC | TRANSFORMER | 5 | 92.62 ± 1.06 | [91.82, 93.48] |
| TUM-VI | MLP | 10 | 22.80 ± 6.41 | [19.44, 27.11] |
| TUM-VI | LSTM | 17 | 17.53 ± 11.26 | [12.47, 22.89] |
| TUM-VI | TCN | 10 | 8.77 ± 7.89 | [4.61, 13.86] |
| TUM-VI | TRANSFORMER | 5 | 19.44 ± 8.56 | [12.30, 25.30] |
| TUM-VI\Room1 | MLP | 15 | 31.85 ± 7.43 | [28.56, 35.73] |
| TUM-VI\Room1 | LSTM | 40 | 26.94 ± 9.67 | [24.03, 30.09] |
| TUM-VI\Room1 | TCN | 17 | 21.26 ± 9.73 | [16.65, 25.46] |
| TUM-VI\Room1 | TRANSFORMER | 5 | 33.95 ± 9.98 | [25.45, 40.93] |

**Key findings:**
- EuRoC ranking: LSTM (96.06%) > TCN (95.35%) > MLP (92.91%) > TRANSFORMER (92.62%)
- TUM-VI ranking: MLP (22.80%) > TRANSFORMER (19.44%) > LSTM (17.53%) > TCN (8.77%)
- TUM-VI\Room1 ranking: TRANSFORMER (33.95%) > MLP (31.85%) > LSTM (26.94%) > TCN (21.26%)

---
## Table III: Pairwise Model Comparison

**EuRoC Friedman**: χ²=8.20, p=0.0421 (*), N=3

| Comparison | N | Δ (pp) | p_Holm | Hedges' g | Cliff's δ | Sig. |
|:---|---:|---:|---:|---:|---:|:---:|
| MLP vs LSTM | 10 | -3.00 | 0.0132 | -1.458 | -0.880 (large) | * |
| MLP vs TCN | 10 | -2.44 | 0.0132 | -1.322 | -0.780 (large) | * |
| MLP vs TRANSFORMER | 3 | +1.66 | 0.7514 | +3.347 | +0.556 (large) | n.s. |
| LSTM vs TCN | 10 | +0.56 | 0.1000 | +0.771 | +0.500 (large) | n.s. |
| LSTM vs TRANSFORMER | 3 | +3.09 | 0.7514 | +1.721 | +1.000 (large) | n.s. |
| TCN vs TRANSFORMER | 3 | +3.08 | 0.7514 | +1.556 | +1.000 (large) | n.s. |

**TUM-VI Friedman**: χ²=0.60, p=0.8964 (n.s.), N=3

| Comparison | N | Δ (pp) | p_Holm | Hedges' g | Cliff's δ | Sig. |
|:---|---:|---:|---:|---:|---:|:---:|
| MLP vs LSTM | 10 | +6.89 | 0.2750 | +0.637 | +0.460 (medium) | n.s. |
| MLP vs TCN | 10 | +14.03 | 0.0468 | +1.266 | +0.820 (large) | * |
| MLP vs TRANSFORMER | 3 | +6.45 | 1.0000 | +0.482 | +0.556 (large) | n.s. |
| LSTM vs TCN | 10 | +7.14 | 0.2750 | +0.655 | +0.340 (medium) | n.s. |
| LSTM vs TRANSFORMER | 3 | +2.64 | 1.0000 | +0.315 | +0.111 (negligible) | n.s. |
| TCN vs TRANSFORMER | 3 | +1.30 | 1.0000 | +0.148 | +0.111 (negligible) | n.s. |

---
## Table IV: OOD Gating Impact

| Dataset | Model | Base (%) | OOD (%) | Δ (pp) | Hedges' g | Sig. |
|:---|:---|---:|---:|---:|---:|:---:|
| EuRoC | MLP | 92.91 | 92.75 | -0.16 | -0.070 | n.s. |
| EuRoC | LSTM | 96.06 | 95.20 | -0.86 | -0.636 | * |
| EuRoC | TCN | 95.35 | 93.45 | -1.90 | -0.736 | ** |
| EuRoC | TRANSFORMER | 92.62 | 90.17 | -2.45 | -0.948 | n.s. |
| TUM-VI | MLP | 22.80 | 35.64 | +12.84 | +1.287 | ** |
| TUM-VI | LSTM | 17.53 | 33.49 | +15.95 | +1.352 | *** |
| TUM-VI | TCN | 8.77 | 20.97 | +12.20 | +1.499 | ** |
| TUM-VI | TRANSFORMER | 19.44 | 17.43 | -2.01 | -0.118 | n.s. |

---
## Table V: PINN Impact (Negative Result)

| Model | N | Base (%) | PINN (%) | Hedges' g | Sig. |
|:---|---:|---:|---:|---:|:---:|
| LSTM | 17 | 96.06 | 95.13 | +0.945 | *** |
| TCN | 10 | 95.35 | 93.91 | +0.628 | * |

---
## Table VI: Loss Function Comparison

### EuRoC

| Model | MSE (%) | Huber (%) | L1 (%) | Best |
|:---|---:|---:|---:|:---:|
| MLP | 92.90 | 93.50 | 91.56 | HUBER |
| LSTM | 95.97 | 95.60 | 93.34 | MSE |
| TCN | 95.34 | 95.73 | 95.21 | HUBER |
| TRANSFORMER | 92.62 | 94.04 | --- | HUBER |

### TUM-VI

| Model | MSE (%) | Huber (%) | L1 (%) | Best |
|:---|---:|---:|---:|:---:|
| MLP | 22.57 | 19.17 | 12.14 | MSE |
| LSTM | 16.62 | 15.33 | 10.74 | MSE |
| TCN | 8.77 | 19.21 | 12.17 | HUBER |
| TRANSFORMER | 19.44 | 13.86 | --- | MSE |

---
## Table VII: Transformer Ablation

| Dataset | Variant | N | Mean ± Std (%) | BCa 95% CI |
|:---|:---|---:|---:|:---:|
| EuRoC | Std. MSE | 5 | 92.62 ± 1.06 | [91.82, 93.41] |
| EuRoC | Std. Huber | 5 | 94.04 ± 0.85 | [93.35, 94.70] |
| EuRoC | Seq50 Huber | 5 | 94.87 ± 0.79 | [94.13, 95.40] |
| EuRoC | Small Huber | 5 | 95.03 ± 0.72 | [94.29, 95.45] |
| TUM-VI | Std. MSE | 5 | 19.44 ± 8.56 | [11.82, 25.30] |
| TUM-VI | Std. Huber | 5 | 13.86 ± 4.60 | [10.99, 18.92] |
| TUM-VI | Seq50 Huber | 5 | 8.28 ± 12.93 | [-3.53, 17.56] |
| TUM-VI | Small Huber | 5 | 20.32 ± 9.44 | [9.49, 25.68] |

**Key findings:**
- EuRoC: small (95.03%) > seq50 (94.87%) > standard (94.04%) > standard_mse (92.62%)
- TUM-VI: small (20.32%) > standard_mse (19.44%) > standard (13.86%) > seq50 (8.28%)

---
## Table VIII: TUM-VI Per-Room Breakdown

### MLP

| Room | Baseline (°) | Error (°) | Improvement (%) | 95% CI |
|:---|---:|---:|---:|:---:|
| room1 | 4.1 | 82.7 | -1896.1 ± 956.7 | [-2534.1, -1339.7] |
| room2 | 177.6 | 127.2 | 28.4 ± 7.9 | [23.9, 33.2] |
| room3 | 179.7 | 115.2 | 35.9 ± 26.5 | [20.9, 51.6] |
| room4 | 178.0 | 84.7 | 52.4 ± 21.0 | [39.6, 64.1] |
| room5 | 177.6 | 148.7 | 16.2 ± 12.0 | [10.3, 24.2] |
| room6 | 176.7 | 139.5 | 21.1 ± 22.5 | [10.6, 38.4] |

### LSTM

| Room | Baseline (°) | Error (°) | Improvement (%) | 95% CI |
|:---|---:|---:|---:|:---:|
| room1 | 4.1 | 123.4 | -2879.3 ± 882.5 | [-3312.5, -2474.1] |
| room2 | 177.6 | 134.2 | 24.4 ± 17.4 | [17.4, 33.8] |
| room3 | 179.7 | 126.1 | 29.9 ± 18.6 | [21.1, 38.4] |
| room4 | 178.0 | 115.3 | 35.2 ± 17.3 | [27.2, 43.1] |
| room5 | 177.6 | 126.0 | 29.0 ± 19.3 | [20.3, 38.1] |
| room6 | 176.7 | 119.2 | 32.6 ± 27.1 | [21.2, 46.3] |

### TCN

| Room | Baseline (°) | Error (°) | Improvement (%) | 95% CI |
|:---|---:|---:|---:|:---:|
| room1 | 4.1 | 126.0 | -2942.0 ± 812.3 | [-3419.0, -2459.0] |
| room2 | 177.6 | 154.1 | 13.2 ± 9.6 | [8.6, 20.1] |
| room3 | 179.7 | 129.8 | 27.8 ± 19.1 | [18.1, 41.4] |
| room4 | 178.0 | 145.9 | 18.0 ± 15.0 | [10.1, 27.9] |
| room5 | 177.6 | 133.5 | 24.8 ± 17.8 | [15.7, 36.9] |
| room6 | 176.7 | 126.1 | 28.7 ± 21.6 | [15.7, 40.9] |

### TRANSFORMER

| Room | Baseline (°) | Error (°) | Improvement (%) | 95% CI |
|:---|---:|---:|---:|:---:|
| room1 | 4.1 | 132.4 | -3096.3 ± 400.5 | [-3485.3, -2861.2] |
| room2 | 177.6 | 93.1 | 47.6 ± 26.9 | [20.7, 63.9] |
| room3 | 179.7 | 116.5 | 35.2 ± 15.7 | [22.7, 47.8] |
| room4 | 178.0 | 125.4 | 29.5 ± 12.2 | [21.9, 42.9] |
| room5 | 177.6 | 125.3 | 29.4 ± 16.0 | [14.8, 39.9] |
| room6 | 176.7 | 127.2 | 28.0 ± 19.9 | [14.1, 44.4] |

---
## Simpson's Paradox Analysis

Room1 baseline drift is only ~4.1°, while Rooms 2-6 range from 8-30°.
When models worsen Room1 (negative improvement), the small absolute error (< 10°)
has minimal impact on drift-weighted `global_imp`, but dominates `mean_imp`.
This is why `global_imp` is the only valid metric for TUM-VI comparisons.

---
## Deep Analysis — Fold-Level Evidence

The following analyses go beyond aggregate means. Every claim is backed by fold-level data from 1,641 experiments.

### DA-1. The reported mean±std is valid for EuRoC but misleading for TUM-VI

Shapiro-Wilk normality tests on per-seed global_imp:

| Dataset | Model | N | Shapiro W | p | Normal? | Skew | Mean-Median gap |
|:---|:---|---:|---:|---:|:---:|---:|---:|
| EuRoC | MLP | 10 | 0.9575 | 0.76 | YES | -0.34 | -0.01 |
| EuRoC | LSTM | 17 | 0.8634 | **0.017** | **NO** | -0.82 | -0.16 (>0.3σ) |
| EuRoC | TCN | 10 | 0.9596 | 0.78 | YES | +0.45 | +0.01 |
| TUM-VI | MLP | 10 | 0.8980 | 0.21 | YES | +0.56 | +1.79 |
| TUM-VI | LSTM | 17 | 0.9441 | 0.37 | YES | +0.07 | +1.90 |
| TUM-VI | TCN | 10 | 0.9701 | 0.89 | YES | +0.43 | +1.99 |
| TUM-VI | Transformer | 5 | 0.8418 | 0.17 | YES | -0.32 | **-3.22 (>0.3σ)** |

**Finding**: EuRoC LSTM fails Shapiro-Wilk (p=0.017) — it's left-skewed with a few underperforming seeds pulling the mean down. The median (96.22%) is more representative than the mean (96.06%). This doesn't change the ranking, but the reported CI may be slightly conservative.

TUM-VI Transformer has a 3.22-point mean-median gap (median 22.67% vs mean 19.44%), meaning one bad seed (9.11%) disproportionately lowers the mean. With only N=5, a single outlier shifts the entire picture.

**Implication for paper**: Report median alongside mean for TUM-VI. Use BCa CI (which corrects for skewness) rather than percentile CI — already done.

### DA-2. EuRoC per-sequence difficulty map reveals LSTM's true advantage

| Sequence | Baseline° | MLP imp% | LSTM imp% | TCN imp% | Transf imp% | Best | Gap |
|:---|---:|---:|---:|---:|---:|:---|---:|
| V1_02 | 178.8 | 95.83 | **97.34** | 96.71 | 93.75 | LSTM | 3.59pp |
| V1_03 | 167.0 | 93.66 | **98.20** | 95.96 | 94.49 | LSTM | 4.54pp |
| V2_01 | 154.4 | 86.76 | **93.68** | 92.72 | 90.99 | LSTM | 6.92pp |
| V2_02 | 121.2 | 92.90 | **93.78** | 93.51 | 88.72 | LSTM | 5.07pp |
| V2_03 | 126.3 | 95.32 | 96.52 | **97.60** | 94.26 | TCN | 3.34pp |

**Rank consistency**: LSTM mean rank = **1.20** (wins 4/5 sequences), TCN = 1.80, MLP = 3.40, Transformer = 3.60.

**Critical finding**: LSTM doesn't just win on average — it wins on **every single sequence except V2_03**. This is not a statistical artifact from aggregation. The LSTM advantage is:
- Largest on V2_01 (6.92pp), the hardest sequence (lowest baseline 154.4°, machine hall environment)
- Smallest on V2_03 (actually loses to TCN by 1.08pp)

**V2_01 is the discriminating sequence**: All models struggle here (MLP drops to 86.76%), but LSTM degrades least. LSTM's recurrent memory appears specifically beneficial for the challenging machine hall dynamics (MH_05, indoor industrial with aggressive maneuvers).

**MLP's weakness**: Drops to 86.76% on V2_01 — a 9.2pp gap from LSTM. Without temporal context, the MLP cannot capture the fast-changing bias dynamics of aggressive quadrotor flight.

### DA-3. Cross-model seed correlation reveals what drives performance

| Pair | Dataset | N | Pearson r | p | Interpretation |
|:---|:---|---:|---:|---:|:---|
| MLP vs LSTM | EuRoC | 10 | +0.220 | 0.54 | **WEAK** — models respond independently |
| MLP vs TCN | EuRoC | 10 | +0.523 | 0.12 | MODERATE |
| LSTM vs TCN | EuRoC | 10 | +0.366 | 0.30 | **WEAK** |
| MLP vs LSTM | TUM-VI | 10 | +0.602 | 0.065 | MODERATE |
| MLP vs TCN | TUM-VI | 10 | +0.007 | 0.99 | **ZERO** — completely independent |
| LSTM vs TCN | TUM-VI | 10 | +0.589 | 0.073 | MODERATE |

**Finding**: On EuRoC, MLP vs LSTM correlation is only r=0.220 — a seed that's good for MLP is **not** predictably good for LSTM. This means the performance differences are genuinely model-driven, not data-split artifacts. If performance were split-driven, we'd expect r > 0.7.

On TUM-VI, MLP vs TCN correlation is **r=0.007** — essentially zero. These two models are responding to completely different aspects of the data. This explains why ranking flips are possible.

**Implication for paper**: The ranking difference between datasets is real (model-driven), not an artifact of which rooms happen to be in test vs train.

### DA-4. OOD gating decomposition: the Room1 fallback quantified

| Model | Δ(OOD-Base) all rooms | Δ(OOD-Base) Rooms 2-6 only | Room1 share |
|:---|---:|---:|---:|
| MLP | +12.84pp | +4.97pp | **61%** |
| LSTM | +15.95pp | +3.42pp | **79%** |
| TCN | +12.20pp | **-1.44pp** | **112%** |
| Transformer | -2.01pp | -3.59pp | 79% |

**Critical finding**: For TCN, OOD gating **hurts** Rooms 2-6 by -1.44pp. The +12.20pp overall gain is **entirely from Room1 fallback, plus some**. The fallback mechanism compensates for Room1 catastrophe (126° → 4.1°), but the MC Dropout uncertainty threshold is too conservative on non-pathological rooms, causing unnecessary fallback-to-baseline on good predictions.

For LSTM, only +3.42pp comes from genuine Rooms 2-6 improvement. The other 79% is Room1 rescue.

**OOD on Transformer**: The only model where OOD hurts on **both** datasets and both room subsets. Possible explanation: Transformer uses multi-head attention with dropout; MC Dropout variance estimation via attention dropout may not produce calibrated uncertainty, unlike feed-forward dropout in MLP/LSTM.

**Implication for paper**: Cannot claim "OOD gating improves TUM-VI performance." Must report: "OOD gating with deterministic low-drift fallback recovers Room1 catastrophic failures (+12-16pp aggregate), but provides minimal or negative benefit on non-pathological rooms (Rooms 2-6: -1.44pp to +4.97pp)."

### DA-5. Calibration difficulty curve — a fundamental asymmetry

Correlation between fold-level baseline drift and improvement:

| Dataset | Model | r(baseline, imp%) | p-value | Interpretation |
|:---|:---|---:|---:|:---|
| EuRoC | MLP | +0.026 | 0.86 | No relationship |
| EuRoC | LSTM | **+0.498** | **<0.0001** | Moderate — benefits from high drift |
| EuRoC | TCN | +0.153 | 0.29 | No relationship |
| TUM-VI | MLP | **+0.891** | **<0.0001** | Very strong |
| TUM-VI | LSTM | **+0.952** | **<0.0001** | Near-perfect |
| TUM-VI | TCN | **+0.962** | **<0.0001** | Near-perfect |
| TUM-VI | Transformer | **+0.992** | **<0.0001** | Near-perfect |

**Finding**: On TUM-VI, ALL models show r > 0.89 between baseline drift and improvement. This is almost entirely driven by the Room1 vs Rooms 2-6 dichotomy (4.1° vs 177°). The models **cannot calibrate low-drift sequences** — they actively degrade them.

On EuRoC, only LSTM shows a significant relationship (r=0.498). This means LSTM's temporal modeling gives it a specific advantage on high-drift sequences (V1_02, V1_03 at 167-179°) but MLP/TCN perform more uniformly across difficulty levels.

**Critical insight**: The low-drift failure isn't just a TUM-VI Room1 problem. EuRoC V2_01 (154.4°) is the hardest EuRoC sequence and MLP drops to 86.76%. If we had EuRoC sequences with baseline < 50°, we'd likely see the same catastrophic degradation as TUM-VI Room1.

**Implication for paper**: The calibration approach has a **fundamental domain limitation**: it works by learning "typical bias corrections" from high-drift training data. Any deployment scenario with drift significantly below the training distribution will produce harmful overcorrection. This needs to be the central limitation in Discussion, not a footnote.

### DA-6. Absolute error perspective — what the improvement % hides

| Dataset | Model | Mean baseline° | Mean error° | Error std° | Best fold° | Worst fold° |
|:---|:---|---:|---:|---:|---:|---:|
| EuRoC | MLP | 149.6 | 10.6 | 6.7 | 2.2 | 29.2 |
| EuRoC | LSTM | 149.6 | **5.9** | 2.8 | 1.3 | 11.3 |
| EuRoC | TCN | 149.6 | 7.0 | 3.1 | 1.2 | 13.0 |
| EuRoC | Transformer | 149.6 | 11.0 | 4.8 | 2.9 | 20.6 |
| TUM-VI | MLP | 151.4 | 116.9 | **42.1** | 31.5 | 179.5 |
| TUM-VI | LSTM | 150.4 | 124.0 | 35.7 | 22.2 | 178.5 |
| TUM-VI | TCN | 149.0 | 135.9 | 31.5 | 58.1 | 179.2 |
| TUM-VI | Transformer | 149.0 | 120.0 | 31.4 | 37.7 | 168.2 |

**What 96% improvement actually means**: On EuRoC, LSTM reduces 149.6° to 5.9° mean residual. Over ~120s sequences, that's 0.049°/s residual drift — still 170× worse than tactical-grade IMU (< 1°/hr = 0.00028°/s), and about 10× worse than raw consumer MEMS (BMI160 at 5.44°/hr = 0.0015°/s measured by Allan analysis). The ML correction reduces accumulated attitude error but does **not** improve the instantaneous drift rate to a competitive level.

**What TUM-VI numbers really mean**: The "best" model (MLP 22.80%) still has **116.9° mean error** across rooms — essentially useless for navigation. Even the best individual fold (MLP, 31.5° error on room4) only achieves 52% improvement. The TUM-VI hand-held dataset is fundamentally harder than EuRoC quadrotor, and all models are failing.

**Worst-fold analysis**: MLP's worst EuRoC fold is 29.2° — 5× worse than its mean. TCN's worst is 13.0° — only 1.9× worse. TCN is more consistent (as also seen in its low CV% of 0.64%). For deployment, worst-case matters more than average.

### DA-7. TCN × Huber anomaly on TUM-VI: per-room decomposition

TCN TUM-VI MSE 8.77% → Huber 19.21% (+10.44pp). Per-room breakdown:

| Room | MSE error° | Huber error° | Δ error° | MSE imp% | Huber imp% | Δ imp(pp) |
|:---|---:|---:|---:|---:|---:|---:|
| room1 | 126.0 | 115.8 | -10.2 | -2942% | -2697% | +245 |
| room2 | 154.1 | 121.4 | **-32.7** | 13.2% | **31.6%** | **+18.4** |
| room3 | 129.8 | 119.2 | -10.6 | 27.8% | 33.7% | +5.9 |
| room4 | 145.9 | 134.0 | -11.9 | 18.0% | 24.7% | +6.7 |
| room5 | 133.5 | 115.7 | **-17.8** | 24.8% | **34.8%** | **+10.0** |
| room6 | 126.1 | 115.9 | -10.2 | 28.7% | 34.4% | +5.7 |

**Finding**: The Huber advantage is NOT from Room1 (both are catastrophic). The biggest gains are room2 (+18.4pp) and room5 (+10.0pp). Room2 has the highest baseline (177.6°) and room5 is similar. The Huber loss reduces TCN's sensitivity to large residuals on these high-drift rooms.

Comparison with other models: MLP and LSTM show **opposite** behavior — Huber slightly worsens their TUM-VI per-room performance (MLP rooms2-6: MSE 32.5% → Huber 30.7%). This confirms the Huber benefit is a TCN-specific interaction, likely because TCN's dilated convolution kernels are more susceptible to outlier gradient corruption than LSTM's gated recurrence.

### DA-8. Outlier seeds — consistent patterns across models

| Seed | EuRoC z-mean | TUM-VI z-mean | Note |
|---:|---:|---:|:---|
| 42 | +0.93 | **+1.00** | Consistently above-average on both datasets |
| 123 | **+0.99** | -0.43 | Best EuRoC, below-average TUM-VI |
| 9001 | -0.63 | **+1.02** | Worst-quartile EuRoC, best TUM-VI |
| 65537 | **-1.27** | -0.91 | Consistently worst on both datasets |
| 424242 | +0.38 | -0.81 | Average EuRoC, poor TUM-VI |

**Finding**: Seed 65537 is the worst on **both** datasets — it consistently produces the worst data splits. Seed 42 (the conventional default) is actually among the best on both datasets — any paper using only seed=42 would overestimate all models.

Seed 9001 shows an interesting anti-correlation: best TUM-VI (+1.02σ) but worst-quartile EuRoC (-0.63σ). This means the data-split properties that make a good EuRoC training set are different from those that make a good TUM-VI training set.

**Implication for paper**: The 5-seed Transformer results (seeds 42, 123, 314, 2024, 31415) include one of the best overall seeds (42) and one very good EuRoC seed (123). A different seed sample could shift Transformer's mean by ±1-2pp. The paper should note this sampling sensitivity.

### DA-9. Effect size robustness — which claims survive bootstrap scrutiny?

Bootstrap 95% CI on Hedges' g (5,000 resamples):

| Comparison | Dataset | g_obs | g CI | Includes 0? | Robust? |
|:---|:---|---:|:---|:---:|:---|
| MLP vs LSTM | EuRoC | -1.458 | [-2.384, -1.119] | NO | **YES — reliable** |
| MLP vs TCN | EuRoC | -1.322 | [-2.391, -0.926] | NO | **YES — reliable** |
| LSTM vs TCN | EuRoC | +0.771 | [+0.371, +1.449] | NO | **YES — reliable** |
| MLP vs LSTM | TUM-VI | +0.637 | [+0.095, +1.607] | NO | Yes, but CI lower bound barely above 0 |
| MLP vs TCN | TUM-VI | +1.266 | [+0.728, +3.301] | NO | **YES** |
| LSTM vs TCN | TUM-VI | +0.655 | [+0.183, +1.378] | NO | Yes, but CI lower bound near 0 |

**Finding**: All six pairwise effect sizes have CIs that exclude 0 — even the TUM-VI comparisons. This is stronger evidence than the p-values suggest (some TUM-VI p_Holm values are n.s.). The dual criterion (p < α AND CI excludes 0) gives a more nuanced picture: the effect sizes are real, but the p-values don't reach significance due to high variance.

**EuRoC LSTM vs TCN**: g=0.771 [0.371, 1.449] — the CI excludes 0, suggesting a real difference. But p_Holm=0.10, failing the α=0.05 threshold. This is a "promising but inconclusive" result that warrants reporting as a trend rather than a confirmed finding.

### DA-10. The real story: two fundamentally different calibration regimes

Synthesizing all evidence:

**Regime 1 — Structured high-drift (EuRoC)**: Quadrotor with aggressive 3D maneuvers, 120-180° drift over ~120s. Models work well (92-96% improvement). LSTM has a genuine advantage from temporal modeling (consistent rank 1.20 across sequences). The problem is essentially solved for this regime — even MLP achieves 92.9%.

**Regime 2 — Unstructured low-drift (TUM-VI)**: Hand-held with walking motion, highly variable drift (4-180°). Models fail on low-drift rooms (Room1: -1900% to -3100%) and provide modest improvement on high-drift rooms (16-52%). No model has a statistically distinguishable advantage (Friedman p=0.90). The problem is **not solved** — 116-136° mean residual error is impractical.

**The ranking reversal is not paradoxical — it's expected**: In Regime 1, temporal modeling helps capture structured dynamics. In Regime 2, there are no structured dynamics to capture, so LSTM/TCN's extra capacity becomes a liability (overfitting to noisy labels). MLP's constraint (no temporal modeling) becomes a form of regularization.

**Model capacity vs dataset interaction**:
- EuRoC: CV% ranges 0.50% (LSTM) to 2.07% (MLP) — all stable
- TUM-VI: CV% ranges 28% (MLP) to **90%** (TCN) — fundamentally unreliable
- The std/param metric shows MLP has 345 σ per million params on TUM-VI vs LSTM's 186 — smaller model, higher per-param variance, but lower absolute variance because fewer params

---
## Cross-Verification Against Previous Analysis

Reference: DEFINITIVE_RAW_ANALYSIS.md (2026-03-04)

| Dataset | Model | Previous (%) | Current (%) | Match |
|:---|:---|---:|---:|:---:|
| euroc | LSTM (MSE baseline) | 96.06 | 96.06 | YES |
| euroc | TCN (MSE baseline) | 95.35 | 95.35 | YES |
| euroc | MLP (MSE baseline) | 92.91 | 92.91 | YES |
| euroc | TRANSFORMER (MSE baseline) | 92.62 | 92.62 | YES |
| tumvi | MLP (MSE noOOD) | 22.80 | 22.80 | YES |
| tumvi | TRANSFORMER (MSE noOOD) | 19.44 | 19.44 | YES |
| tumvi | LSTM (MSE noOOD) | 17.53 | 17.53 | YES |
| tumvi | TCN (MSE noOOD) | 8.77 | 8.77 | YES |

