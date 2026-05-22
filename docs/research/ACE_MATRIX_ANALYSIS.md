# ACE Matrix Comprehensive Analysis Report
> Auto-generated: 2026-03-03 23:25
> Source: `runs/ace_matrix/` (173 experiments: P1=128, P2=45)
> Non-ACE baselines: `supplementary/` (251 experiments)
> Branch: `feature/pinn-confirmatory-study`

## Table of Contents
1. [Experiment Inventory](#1-experiment-inventory)
2. [Overall Performance Summary](#2-overall-performance-summary)
3. [Component Ablation Analysis](#3-component-ablation-analysis)
4. [Statistical Significance](#4-statistical-significance)
5. [Heatmap](#5-model-x-dataset-x-variant-heatmap)
6. [Phase 2 Sensitivity](#6-phase-2-sensitivity-analysis)
7. [ACE vs Non-ACE Baseline](#7-ace-vs-non-ace-baseline-comparison)
8. [Per-Fold Analysis](#8-per-fold-analysis)
9. [ACE Diagnostics](#9-ace-component-diagnostics)
10. [Seed Stability](#10-seed-stability-analysis)
11. [Best Configurations](#11-best--worst-configurations)
12. [Key Findings](#12-key-findings--recommendations)

## Executive Summary

- **ACE Full best**: TCN on euroc seed=314 -> **95.4%** (6.80 deg error)
- **Completion**: 173/195 experiments (89%)
- **Most impactful component**: DAA (avg |d|=0.338, delta=+24.5pp, useful)
- **EuRoC Full ACE**: mean 93.3% (N=15)
- **TUM-VI Full ACE**: mean -83.4% (N=13)
- **Statistical significance**: 0/20 comparisons at p<0.05 (raw)
- **Warning**: 22 experiments still running/missing


## 1. Experiment Inventory

- **Total experiments**: 173
  - Phase 1 (ablation): 128
  - Phase 2 (sensitivity): 45
- **Data quality**: 80 full reports (with fold data), 93 reconstructed from logs (summary only)

### 1.1 By Model
| Model | Phase 1 | Phase 2 | Total |
|-------|---------|---------|-------|
| MLP | 50 | 0 | 50 |
| LSTM | 49 | 45 | 94 |
| TCN | 29 | 0 | 29 |

### 1.2 By Dataset
| Dataset | Phase 1 | Phase 2 | Total |
|---------|---------|---------|-------|
| euroc | 75 | 45 | 120 |
| tumvi | 53 | 0 | 53 |

### 1.3 Phase 1 Completeness Matrix (seeds per cell, expected=5)

| Variant | MLP/euroc | MLP/tumvi | LSTM/euroc | LSTM/tumvi | TCN/euroc | TCN/tumvi |
|---------|------------|------------|------------|------------|------------|------------|
| full | **5/5** | **5/5** | **5/5** | **5/5** | **5/5** | 3/5 |
| no_lqe | **5/5** | **5/5** | **5/5** | **5/5** | **5/5** | 0/5 |
| no_aps | **5/5** | **5/5** | **5/5** | **5/5** | **5/5** | 0/5 |
| no_aals | **5/5** | **5/5** | **5/5** | **5/5** | **5/5** | 0/5 |
| no_daa | **5/5** | **5/5** | **5/5** | 4/5 | **5/5** | 1/5 |

**Completeness**: 128/150 (85%)

### 1.4 Phase 2 Sensitivity Sweeps
| Sweep | Values | Seeds | N |
|-------|--------|-------|---|
| lqe_cap | [20.0, 50.0, 100.0, 150.0, 200.0] | [42, 123, 314] | 15 |
| aps_quality_high | [0.5, 0.6, 0.7, 0.8, 0.9] | [42, 123, 314] | 15 |
| daa_threshold | [0.1, 0.2, 0.3, 0.4, 0.5] | [42, 123, 314] | 15 |

### 1.5 Seeds used: [42, 123, 314, 2024, 31415]

## 2. Overall Performance Summary

### 2.1 ACE Full (all components enabled)

| Model | Dataset | N | Mean Imp% | Std | Median | 95% Bootstrap CI | Mean Error (deg) |
|-------|---------|---|-----------|-----|--------|------------------|------------------|
| MLP | euroc | 5 | 94.6% | 0.8 | 95.0% | [93.9%, 95.2%] | 8.15 |
| MLP | tumvi | 5 | 13.6% | 5.3 | 14.5% | [9.8%, 17.6%] | 128.63 |
| LSTM | euroc | 5 | 91.3% | 0.8 | 91.3% | [90.7%, 91.9%] | 12.84 |
| LSTM | tumvi | 5 | 13.7% | 12.1 | 13.1% | [3.5%, 22.6%] | 128.53 |
| TCN | euroc | 5 | 94.0% | 1.8 | 95.2% | [92.5%, 95.3%] | 9.14 |
| TCN | tumvi | 3 | -406.9% | 241.1 | -489.2% | [-596.1%, -135.4%] | 128.17 |

### 2.2 All Variants Summary

| Variant | Model | Dataset | N | Mean Imp% | Std | Mean Error (deg) |
|---------|-------|---------|---|-----------|-----|------------------|
| full | MLP | euroc | 5 | 94.6% | 0.8 | 8.15 |
| full | MLP | tumvi | 5 | 13.6% | 5.3 | 128.63 |
| full | LSTM | euroc | 5 | 91.3% | 0.8 | 12.84 |
| full | LSTM | tumvi | 5 | 13.7% | 12.1 | 128.53 |
| full | TCN | euroc | 5 | 94.0% | 1.8 | 9.14 |
| full | TCN | tumvi | 3 | -406.9% | 241.1 | 128.17 |
| no_lqe | MLP | euroc | 5 | 94.6% | 0.8 | 8.15 |
| no_lqe | MLP | tumvi | 5 | 19.0% | 5.7 | 120.59 |
| no_lqe | LSTM | euroc | 5 | 91.3% | 0.8 | 12.84 |
| no_lqe | LSTM | tumvi | 5 | 13.7% | 12.1 | 128.53 |
| no_lqe | TCN | euroc | 5 | 93.9% | 1.9 | 9.08 |
| no_aps | MLP | euroc | 5 | 94.6% | 0.8 | 8.15 |
| no_aps | MLP | tumvi | 5 | 16.9% | 6.4 | 123.82 |
| no_aps | LSTM | euroc | 5 | 91.3% | 0.8 | 12.84 |
| no_aps | LSTM | tumvi | 5 | 13.7% | 12.1 | 128.53 |
| no_aps | TCN | euroc | 5 | 93.7% | 2.2 | 9.72 |
| no_aals | MLP | euroc | 5 | 90.6% | 3.1 | 13.99 |
| no_aals | MLP | tumvi | 5 | 11.9% | 10.3 | 131.20 |
| no_aals | LSTM | euroc | 5 | 91.3% | 0.8 | 12.84 |
| no_aals | LSTM | tumvi | 5 | 13.7% | 12.1 | 128.53 |
| no_aals | TCN | euroc | 5 | 94.0% | 1.7 | 9.20 |
| no_daa | MLP | euroc | 5 | 94.6% | 0.8 | 8.15 |
| no_daa | MLP | tumvi | 5 | 16.9% | 6.4 | 123.82 |
| no_daa | LSTM | euroc | 5 | 91.3% | 0.8 | 12.84 |
| no_daa | LSTM | tumvi | 4 | -294.2% | 344.9 | 139.24 |
| no_daa | TCN | euroc | 5 | 93.9% | 1.5 | 9.34 |
| no_daa | TCN | tumvi | 1 | 18.6% | N/A | 121.30 |

## 3. Component Ablation Analysis

> Compares `full` ACE (all 4 components) vs each single-component removal.
> Positive delta = removing the component **hurts** performance = component is useful.
> Negative delta = removing the component **helps** = component is harmful.

### 3.1 LQE (`no_lqe`)

| Model | Dataset | N pairs | Full Mean% | Ablated Mean% | Delta (pp) | Cohen's d | Effect | p-value |
|-------|---------|---------|------------|---------------|------------|-----------|--------|---------|
| MLP | euroc | 5 | 94.6% | 94.6% | +0.0 | +0.00 | negligible | 1.0000 |
| MLP | tumvi | 5 | 13.6% | 19.0% | -5.4 | -0.85 | large | 0.2492 |
| LSTM | euroc | 5 | 91.3% | 91.3% | +0.0 | +0.00 | negligible | 1.0000 |
| LSTM | tumvi | 5 | 13.7% | 13.7% | +0.0 | +0.00 | negligible | 1.0000 |
| TCN | euroc | 5 | 94.0% | 93.9% | +0.1 | +0.63 | medium | 0.1832 |

### 3.2 APS (`no_aps`)

| Model | Dataset | N pairs | Full Mean% | Ablated Mean% | Delta (pp) | Cohen's d | Effect | p-value |
|-------|---------|---------|------------|---------------|------------|-----------|--------|---------|
| MLP | euroc | 5 | 94.6% | 94.6% | +0.0 | +0.00 | negligible | 1.0000 |
| MLP | tumvi | 5 | 13.6% | 16.9% | -3.2 | -0.36 | small | 0.4381 |
| LSTM | euroc | 5 | 91.3% | 91.3% | +0.0 | +0.00 | negligible | 1.0000 |
| LSTM | tumvi | 5 | 13.7% | 13.7% | +0.0 | +0.00 | negligible | 1.0000 |
| TCN | euroc | 5 | 94.0% | 93.7% | +0.4 | +0.60 | medium | 0.2436 |

### 3.3 AALS (`no_aals`)

| Model | Dataset | N pairs | Full Mean% | Ablated Mean% | Delta (pp) | Cohen's d | Effect | p-value |
|-------|---------|---------|------------|---------------|------------|-----------|--------|---------|
| MLP | euroc | 5 | 94.6% | 90.6% | +3.9 | +1.39 | very large | 0.0610 |
| MLP | tumvi | 5 | 13.6% | 11.9% | +1.7 | +0.11 | negligible | 0.8106 |
| LSTM | euroc | 5 | 91.3% | 91.3% | +0.0 | +0.00 | negligible | 1.0000 |
| LSTM | tumvi | 5 | 13.7% | 13.7% | +0.0 | +0.00 | negligible | 1.0000 |
| TCN | euroc | 5 | 94.0% | 94.0% | +0.0 | +0.15 | negligible | 1.0000 |

### 3.4 DAA (`no_daa`)

| Model | Dataset | N pairs | Full Mean% | Ablated Mean% | Delta (pp) | Cohen's d | Effect | p-value |
|-------|---------|---------|------------|---------------|------------|-----------|--------|---------|
| MLP | euroc | 5 | 94.6% | 94.6% | +0.0 | +0.00 | negligible | 1.0000 |
| MLP | tumvi | 5 | 13.6% | 16.9% | -3.2 | -0.36 | small | 0.4381 |
| LSTM | euroc | 5 | 91.3% | 91.3% | +0.0 | +0.00 | negligible | 1.0000 |
| LSTM | tumvi | 4 | 10.1% | -294.2% | +304.3 | +0.90 | large | 0.1203 |
| TCN | euroc | 5 | 94.0% | 93.9% | +0.1 | +0.44 | small | 0.3733 |
| TCN | tumvi | 1 | -135.4% | 18.6% | -154.0 | N/A | N/A | N<3 |

### 3.5 Component Importance Ranking

> Ranked by mean |Cohen's d| across all model/dataset combinations.

| Rank | Component | Mean |d| | Mean Delta (pp) | Direction | +/- Combos | Verdict |
|------|-----------|---------|-----------------|-----------|------------|---------|
| 1 | **DAA** | 0.338 | +24.5 | removing hurts | 2+ / 2- | USEFUL |
| 2 | **AALS** | 0.330 | +1.1 | removing hurts | 2+ / 0- | USEFUL |
| 3 | **LQE** | 0.296 | -1.1 | removing helps | 1+ / 1- | HARMFUL |
| 4 | **APS** | 0.191 | -0.6 | removing helps | 1+ / 1- | MARGINAL |

## 4. Statistical Significance

> Seed-matched paired permutation tests (10,000 permutations).
> Phipson & Smyth (2010) +1/+1 correction. Holm-Bonferroni family-wise correction.

Total paired comparisons: **20**

| Component | Model | Dataset | N pairs | Delta (pp) | Cohen's d | p (raw) | p (Holm) | Sig |
|-----------|-------|---------|---------|------------|-----------|---------|----------|-----|
| LQE | MLP | euroc | 5 | +0.0 | +0.00 | 1.0000 | 1.0000 | ns |
| LQE | MLP | tumvi | 5 | -5.4 | -0.85 | 0.2492 | 1.0000 | ns |
| LQE | LSTM | euroc | 5 | +0.0 | +0.00 | 1.0000 | 1.0000 | ns |
| LQE | LSTM | tumvi | 5 | +0.0 | +0.00 | 1.0000 | 1.0000 | ns |
| LQE | TCN | euroc | 5 | +0.1 | +0.63 | 0.1832 | 1.0000 | ns |
| APS | MLP | euroc | 5 | +0.0 | +0.00 | 1.0000 | 1.0000 | ns |
| APS | MLP | tumvi | 5 | -3.2 | -0.36 | 0.4381 | 1.0000 | ns |
| APS | LSTM | euroc | 5 | +0.0 | +0.00 | 1.0000 | 1.0000 | ns |
| APS | LSTM | tumvi | 5 | +0.0 | +0.00 | 1.0000 | 1.0000 | ns |
| APS | TCN | euroc | 5 | +0.4 | +0.60 | 0.2436 | 1.0000 | ns |
| AALS | MLP | euroc | 5 | +3.9 | +1.39 | 0.0610 | 1.0000 | ns |
| AALS | MLP | tumvi | 5 | +1.7 | +0.11 | 0.8106 | 1.0000 | ns |
| AALS | LSTM | euroc | 5 | +0.0 | +0.00 | 1.0000 | 1.0000 | ns |
| AALS | LSTM | tumvi | 5 | +0.0 | +0.00 | 1.0000 | 1.0000 | ns |
| AALS | TCN | euroc | 5 | +0.0 | +0.15 | 1.0000 | 1.0000 | ns |
| DAA | MLP | euroc | 5 | +0.0 | +0.00 | 1.0000 | 1.0000 | ns |
| DAA | MLP | tumvi | 5 | -3.2 | -0.36 | 0.4381 | 1.0000 | ns |
| DAA | LSTM | euroc | 5 | +0.0 | +0.00 | 1.0000 | 1.0000 | ns |
| DAA | LSTM | tumvi | 4 | +304.3 | +0.90 | 0.1203 | 1.0000 | ns |
| DAA | TCN | euroc | 5 | +0.1 | +0.44 | 0.3733 | 1.0000 | ns |

- Significant (raw p < 0.05): 0/20
- Significant (Holm-corrected p < 0.05): 0/20

**No significant differences detected. All ACE components have negligible or no impact at current sample size.**

### 4.1 Per-Fold Paired Tests (higher statistical power)

> Using fold-level pairing (same seed + same fold) across experiments with full fold data.

*Per-fold tests require matching fold structure. See Section 8 for fold-level analysis.*

## 5. Model x Dataset x Variant Heatmap

> Mean improvement % across all seeds per cell. Higher is better.

### 5.1 EUROC — Improvement %

| Variant | MLP | LSTM | TCN |
|---------|-----|------|-----|
| full | 94.6% | 91.3% | 94.0% |
| no_lqe | 94.6% | 91.3% | 93.9% |
| no_aps | 94.6% | 91.3% | 93.7% |
| no_aals | 90.6% | 91.3% | 94.0% |
| no_daa | 94.6% | 91.3% | 93.9% |

### 5.2 TUMVI — Improvement %

| Variant | MLP | LSTM | TCN |
|---------|-----|------|-----|
| full | 13.6% | 13.7% | -406.9% |
| no_lqe | 19.0% | 13.7% | - |
| no_aps | 16.9% | 13.7% | - |
| no_aals | 11.9% | 13.7% | - |
| no_daa | 16.9% | -294.2% | 18.6% |

### 5.3 EUROC — Mean Final Error (deg)

| Variant | MLP | LSTM | TCN |
|---------|-----|------|-----|
| full | 8.15 | 12.84 | 9.14 |
| no_lqe | 8.15 | 12.84 | 9.08 |
| no_aps | 8.15 | 12.84 | 9.72 |
| no_aals | 13.99 | 12.84 | 9.20 |
| no_daa | 8.15 | 12.84 | 9.34 |

### 5.4 TUMVI — Mean Final Error (deg)

| Variant | MLP | LSTM | TCN |
|---------|-----|------|-----|
| full | 128.63 | 128.53 | 128.17 |
| no_lqe | 120.59 | 128.53 | - |
| no_aps | 123.82 | 128.53 | - |
| no_aals | 131.20 | 128.53 | - |
| no_daa | 123.82 | 139.24 | 121.30 |

## 6. Phase 2 Sensitivity Analysis

> Phase 2 sweeps key ACE parameters on LSTM x EuRoC (strongest combination).
> 3 seeds per value (42, 123, 314).

### 6.1 lqe_cap
> LQE Cap: baseline drift (deg) mapping to quality=1.0 (default=100)

| Value | N | Mean Imp% | Std | Median | Mean Error (deg) | 95% CI |
|-------|---|-----------|-----|--------|------------------|--------|
| 20.0 | 3 | 90.4% | 1.0 | 90.9% | 14.00 | [89.2%, 91.0%] |
| 50.0 | 3 | 90.4% | 1.0 | 90.9% | 14.00 | [89.2%, 91.0%] |
| 100.0 | 3 | 90.4% | 1.0 | 90.9% | 14.00 | [89.2%, 91.0%] |
| 150.0 | 3 | 90.4% | 1.0 | 90.9% | 14.00 | [89.2%, 91.0%] |
| 200.0 | 3 | 90.4% | 1.0 | 90.9% | 14.00 | [89.2%, 91.0%] |

**Best lqe_cap**: 20.0 (mean 90.4%)
  vs Phase 1 full default (LSTM EuRoC): 91.3% -> delta = -1.0pp
  Sensitivity range: 0.0pp across tested values

### 6.2 aps_quality_high
> APS Quality High: threshold above which patience is extended (default=0.7)

| Value | N | Mean Imp% | Std | Median | Mean Error (deg) | 95% CI |
|-------|---|-----------|-----|--------|------------------|--------|
| 0.5 | 3 | 90.4% | 1.0 | 90.9% | 14.00 | [89.2%, 91.0%] |
| 0.6 | 3 | 90.4% | 1.0 | 90.9% | 14.00 | [89.2%, 91.0%] |
| 0.7 | 3 | 90.4% | 1.0 | 90.9% | 14.00 | [89.2%, 91.0%] |
| 0.8 | 3 | 90.4% | 1.0 | 90.9% | 14.00 | [89.2%, 91.0%] |
| 0.9 | 3 | 90.4% | 1.0 | 90.9% | 14.00 | [89.2%, 91.0%] |

**Best aps_quality_high**: 0.5 (mean 90.4%)
  vs Phase 1 full default (LSTM EuRoC): 91.3% -> delta = -1.0pp
  Sensitivity range: 0.0pp across tested values

### 6.3 daa_threshold
> DAA Threshold: difficulty below which model abstains (default=0.3)

| Value | N | Mean Imp% | Std | Median | Mean Error (deg) | 95% CI |
|-------|---|-----------|-----|--------|------------------|--------|
| 0.1 | 3 | 90.4% | 1.0 | 90.9% | 14.00 | [89.2%, 91.0%] |
| 0.2 | 3 | 90.4% | 1.0 | 90.9% | 14.00 | [89.2%, 91.0%] |
| 0.3 | 3 | 90.4% | 1.0 | 90.9% | 14.00 | [89.2%, 91.0%] |
| 0.4 | 3 | 90.4% | 1.0 | 90.9% | 14.00 | [89.2%, 91.0%] |
| 0.5 | 3 | 90.6% | 1.1 | 91.1% | 13.99 | [89.4%, 91.4%] |

**Best daa_threshold**: 0.5 (mean 90.6%)
  vs Phase 1 full default (LSTM EuRoC): 91.3% -> delta = -0.7pp
  Sensitivity range: 0.3pp across tested values

## 7. ACE vs Non-ACE Baseline Comparison

> Compares ACE `full` experiments against non-ACE baselines from `supplementary/`.
> Non-ACE baselines: post-C8 gap_fill + research_matrix (Huber/MSE, no OOD, no PINN).

### 7.1 Non-ACE Baseline Summary
| Model | Dataset | N | Mean Imp% | Std | Loss Mix |
|-------|---------|---|-----------|-----|----------|
| LSTM | euroc | 48 | 95.0% | 1.7 | huber, l1, mse |
| LSTM | tumvi | 41 | -298.9% | 269.7 | huber, l1, mse |
| MLP | euroc | 15 | 92.4% | 2.2 | huber, l1, mse |
| MLP | tumvi | 10 | -221.1% | 260.9 | huber, l1, mse |
| TCN | euroc | 11 | 95.5% | 0.5 | huber, l1, mse |
| TCN | tumvi | 11 | -239.4% | 250.2 | huber, l1, mse |

### 7.2 ACE Full vs Non-ACE

| Model | Dataset | N(ACE) | N(Base) | ACE Mean% | Base Mean% | Delta (pp) | Cohen's d | Verdict |
|-------|---------|--------|---------|-----------|------------|------------|-----------|---------|
| MLP | euroc | 5 | 15 | 94.6% | 92.4% | +2.2 | +1.12 | ACE better |
| MLP | tumvi | 5 | 10 | 13.6% | -221.1% | +234.8 | +1.08 | ACE better |
| LSTM | euroc | 5 | 48 | 91.3% | 95.0% | -3.7 | -2.29 | Baseline better |
| LSTM | tumvi | 5 | 41 | 13.7% | -298.9% | +312.7 | +1.22 | ACE better |
| TCN | euroc | 5 | 11 | 94.0% | 95.5% | -1.5 | -1.44 | Baseline better |
| TCN | tumvi | 3 | 11 | -406.9% | -239.4% | -167.5 | -0.67 | Baseline better |

### 7.3 Seed-Matched Paired Comparison

| Model | Dataset | N pairs | Seeds | ACE% | Base% | Diff (pp) | p (Holm) | Sig |
|-------|---------|---------|-------|------|-------|-----------|----------|-----|
| MLP | euroc | 3 | [42, 123, 31415] | 94.1% | 94.0% | +0.1 | 1.0000 | ns |
| MLP | tumvi | 3 | [42, 123, 31415] | 17.0% | -260.8% | +277.7 | 1.0000 | ns |
| LSTM | euroc | 3 | [42, 123, 31415] | 90.8% | 96.5% | -5.7 | 1.0000 | ns |
| LSTM | tumvi | 3 | [42, 123, 31415] | 18.2% | -133.1% | +151.3 | 1.0000 | ns |
| TCN | euroc | 3 | [42, 123, 31415] | 93.9% | 96.0% | -2.1 | 1.0000 | ns |

## 8. Per-Fold Analysis

> For `full` ACE variant, statistics per test fold (sequence).
> Identifies difficult sequences (e.g. TUM-VI room1).

### 8.1 EUROC

| Model | Fold | N | Mean Imp% | Std | Min | Max | Mean Error (deg) | Mean Baseline (deg) |
|-------|------|---|-----------|-----|-----|-----|------------------|---------------------|
| MLP | V1_02 | 5 | 96.5% | 0.8 | 95.9% | 97.5% | 6.24 | 178.82 |
| MLP | V1_03 | 5 | 94.9% | 0.2 | 94.7% | 95.1% | 8.59 | 167.04 |
| MLP | V2_01 | 5 | 89.4% | 2.7 | 85.6% | 91.5% | 16.35 | 154.44 |
| MLP | V2_02 | 5 | 94.9% | 0.5 | 94.3% | 95.6% | 6.16 | 121.23 |
| MLP | V2_03 | 5 | 97.3% | 0.9 | 95.9% | 98.1% | 3.41 | 126.28 |

### 8.2 TUMVI

| Model | Fold | N | Mean Imp% | Std | Min | Max | Mean Error (deg) | Mean Baseline (deg) |
|-------|------|---|-----------|-----|-----|-----|------------------|---------------------|
| MLP | room1 | 5 | -3293.3% | 488.4 | -3922.4% | -2617.3% | 140.57 | 4.14 |
| MLP | room2 | 5 | 22.7% | 21.3 | 0.6% | 53.6% | 137.24 | 177.59 |
| MLP | room3 | 5 | 22.2% | 12.0 | 11.7% | 42.3% | 139.85 | 179.71 |
| MLP | room4 | 5 | 47.1% | 14.8 | 25.2% | 62.5% | 94.16 | 178.02 |
| MLP | room5 | 5 | 30.5% | 17.8 | 10.9% | 49.4% | 123.49 | 177.56 |
| MLP | room6 | 5 | 22.8% | 13.6 | 12.9% | 45.7% | 136.49 | 176.74 |
| LSTM | room1 | 5 | -3623.8% | 733.0 | -4051.1% | -2320.1% | 154.26 | 4.14 |
| LSTM | room2 | 5 | 23.6% | 22.8 | 6.3% | 62.6% | 135.76 | 177.59 |
| LSTM | room3 | 5 | 31.3% | 12.0 | 16.4% | 46.1% | 123.51 | 179.71 |
| LSTM | room4 | 5 | 33.2% | 11.5 | 15.1% | 46.9% | 118.88 | 178.02 |
| LSTM | room5 | 5 | 22.3% | 12.2 | 7.7% | 41.6% | 138.01 | 177.56 |
| LSTM | room6 | 5 | 43.0% | 25.0 | 4.1% | 60.7% | 100.75 | 176.74 |

## 9. ACE Component Diagnostics

### 9.1 LQE Quality Scores

> quality_score = min(1, baseline_drift / cap). Higher = better labels for ML.

| Model | Dataset | N folds | Mean Quality | Std | Min | Max |
|-------|---------|---------|-------------|-----|-----|-----|
| MLP | euroc | 25 | 1.000 | 0.000 | 1.000 | 1.000 |
| MLP | tumvi | 30 | 0.833 | 0.000 | 0.833 | 0.833 |
| LSTM | tumvi | 30 | 0.833 | 0.000 | 0.833 | 0.833 |

### 9.2 DAA Difficulty & Abstention

| Model | Dataset | N folds | Mean Difficulty | Abstention Rate | Abstained Folds |
|-------|---------|---------|-----------------|-----------------|-----------------|
| MLP | euroc | 25 | 1.0000 | 0.0% | 0/25 |
| MLP | tumvi | 30 | 1.0000 | 0.0% | 0/30 |
| LSTM | tumvi | 30 | 1.0000 | 0.0% | 0/30 |

### 9.3 OOD Detection Rates (full variant only)

| Model | Dataset | N folds | Mean OOD Rate | Std | Max |
|-------|---------|---------|---------------|-----|-----|
| MLP | euroc | 25 | 7.0% | 3.6% | 13.0% |
| MLP | tumvi | 30 | 5.5% | 5.9% | 18.7% |
| LSTM | tumvi | 30 | 4.8% | 2.9% | 12.2% |

## 10. Seed Stability Analysis

> CV = std/|mean| x 100%. Lower = more reproducible.

| Variant | Model | Dataset | N Seeds | Mean Imp% | Std | CV% | Range |
|---------|-------|---------|---------|-----------|-----|-----|-------|
| full | MLP | euroc | 5 | 94.6% | 0.8 | 0.9% | 93.6% - 95.3% |
| full | MLP | tumvi | 5 | 13.6% | 5.3 | 38.6% | 8.5% - 21.3% |
| full | LSTM | euroc | 5 | 91.3% | 0.8 | 0.8% | 90.4% - 92.3% |
| full | LSTM | tumvi | 5 | 13.7% | 12.1 | 88.3% | -4.9% - 28.4% |
| full | TCN | euroc | 5 | 94.0% | 1.8 | 1.9% | 91.4% - 95.4% |
| full | TCN | tumvi | 3 | -406.9% | 241.1 | 59.3% | -596.1% - -135.4% |
| no_lqe | MLP | euroc | 5 | 94.6% | 0.8 | 0.9% | 93.6% - 95.3% |
| no_lqe | MLP | tumvi | 5 | 19.0% | 5.7 | 29.7% | 11.5% - 25.6% |
| no_lqe | LSTM | euroc | 5 | 91.3% | 0.8 | 0.8% | 90.4% - 92.3% |
| no_lqe | LSTM | tumvi | 5 | 13.7% | 12.1 | 88.3% | -4.9% - 28.4% |
| no_lqe | TCN | euroc | 5 | 93.9% | 1.9 | 2.0% | 91.0% - 95.3% |
| no_aps | MLP | euroc | 5 | 94.6% | 0.8 | 0.9% | 93.6% - 95.3% |
| no_aps | MLP | tumvi | 5 | 16.9% | 6.4 | 37.9% | 11.5% - 25.6% |
| no_aps | LSTM | euroc | 5 | 91.3% | 0.8 | 0.8% | 90.4% - 92.3% |
| no_aps | LSTM | tumvi | 5 | 13.7% | 12.1 | 88.3% | -4.9% - 28.4% |
| no_aps | TCN | euroc | 5 | 93.7% | 2.2 | 2.4% | 90.0% - 95.1% |
| no_aals | MLP | euroc | 5 | 90.6% | 3.1 | 3.4% | 86.0% - 93.8% |
| no_aals | MLP | tumvi | 5 | 11.9% | 10.3 | 86.2% | 2.0% - 26.5% |
| no_aals | LSTM | euroc | 5 | 91.3% | 0.8 | 0.8% | 90.4% - 92.3% |
| no_aals | LSTM | tumvi | 5 | 13.7% | 12.1 | 88.3% | -4.9% - 28.4% |
| no_aals | TCN | euroc | 5 | 94.0% | 1.7 | 1.8% | 91.4% - 95.3% |
| no_daa | MLP | euroc | 5 | 94.6% | 0.8 | 0.9% | 93.6% - 95.3% |
| no_daa | MLP | tumvi | 5 | 16.9% | 6.4 | 37.9% | 11.5% - 25.6% |
| no_daa | LSTM | euroc | 5 | 91.3% | 0.8 | 0.8% | 90.4% - 92.3% |
| no_daa | LSTM | tumvi | 4 | -294.2% | 344.9 | 117.2% | -636.2% - 3.3% |
| no_daa | TCN | euroc | 5 | 93.9% | 1.5 | 1.6% | 91.7% - 95.1% |

**CV% statistics**: mean=30.0%, median=2.2%, max=117.2%
- Highly stable (CV<5%): 15/26
- Moderate (5-15%): 0/26
- Unstable (CV>=15%): 11/26

## 11. Best & Worst Configurations

### 11.1 Top 10

| # | Phase | Variant/Sweep | Model | Dataset | Seed | Imp% | Error (deg) |
|---|-------|---------------|-------|---------|------|------|-------------|
| 1 | P1 | full | TCN | euroc | 314 | 95.4% | 6.80 |
| 2 | P1 | no_aals | TCN | euroc | 42 | 95.3% | 7.10 |
| 3 | P1 | no_lqe | TCN | euroc | 314 | 95.3% | 7.00 |
| 4 | P1 | no_lqe | TCN | euroc | 42 | 95.3% | 7.10 |
| 5 | P1 | full | MLP | euroc | 314 | 95.3% | 7.06 |
| 6 | P1 | no_aps | MLP | euroc | 314 | 95.3% | 7.06 |
| 7 | P1 | no_daa | MLP | euroc | 314 | 95.3% | 7.06 |
| 8 | P1 | no_lqe | MLP | euroc | 314 | 95.3% | 7.06 |
| 9 | P1 | full | MLP | euroc | 2024 | 95.2% | 7.16 |
| 10 | P1 | no_aps | MLP | euroc | 2024 | 95.2% | 7.16 |

### 11.2 Bottom 10

| # | Phase | Variant/Sweep | Model | Dataset | Seed | Imp% | Error (deg) |
|---|-------|---------------|-------|---------|------|------|-------------|
| 1 | P1 | no_daa | LSTM | tumvi | 31415 | -636.2% | 122.20 |
| 2 | P1 | full | TCN | tumvi | 123 | -596.1% | 130.50 |
| 3 | P1 | no_daa | LSTM | tumvi | 314 | -546.3% | 145.20 |
| 4 | P1 | full | TCN | tumvi | 314 | -489.2% | 135.40 |
| 5 | P1 | full | TCN | tumvi | 42 | -135.4% | 118.60 |
| 6 | P1 | no_lqe | LSTM | tumvi | 314 | -4.9% | 156.20 |
| 7 | P1 | no_aps | LSTM | tumvi | 314 | -4.9% | 156.20 |
| 8 | P1 | no_aals | LSTM | tumvi | 314 | -4.9% | 156.20 |
| 9 | P1 | full | LSTM | tumvi | 314 | -4.9% | 156.20 |
| 10 | P1 | no_aals | MLP | tumvi | 42 | 2.0% | 145.96 |

### 11.3 Best per Model x Dataset

| Model | Dataset | Best Config | Seed | Imp% | Error (deg) |
|-------|---------|-------------|------|------|-------------|
| MLP | euroc | full | 314 | 95.3% | 7.06 |
| MLP | tumvi | no_aals | 314 | 26.5% | 109.48 |
| LSTM | euroc | full | 2024 | 92.3% | 11.70 |
| LSTM | tumvi | full | 42 | 28.4% | 106.68 |
| TCN | euroc | full | 314 | 95.4% | 6.80 |
| TCN | tumvi | no_daa | 42 | 18.6% | 121.30 |

### 11.4 Single-Fold Extremes

**Best 3 folds:**
- no_aps TCN euroc s123 fold=V1_02: **98.7%** (178.82 -> 2.26 deg)
- no_aps TCN euroc s42 fold=V2_03: **98.4%** (126.28 -> 2.00 deg)
- no_lqe TCN euroc s2024 fold=V1_02: **98.4%** (178.82 -> 2.93 deg)

**Worst 3 folds:**
- no_lqe LSTM tumvi s42 fold=room1: **-4051.1%** (4.14 -> 171.96 deg)
- no_daa TCN tumvi s42 fold=room1: **-4196.8%** (4.14 -> 177.99 deg)
- no_daa LSTM tumvi s2024 fold=room1: **-4232.9%** (4.14 -> 179.49 deg)

## 12. Key Findings & Recommendations

### 12.1 Does ACE Improve Calibration?

**EUROC:**
- MLP: 94.6% (std=0.8, N=5)
- LSTM: 91.3% (std=0.8, N=5)
- TCN: 94.0% (std=1.8, N=5)

**TUMVI:**
- MLP: 13.6% (std=5.3, N=5)
- LSTM: 13.7% (std=12.1, N=5)
- TCN: -406.9% (std=241.1, N=3)

### 12.2 Component Importance Ranking

1. **DAA**: mean delta = +24.5pp (useful (removing hurts))
2. **AALS**: mean delta = +1.1pp (useful (removing hurts))
3. **LQE**: mean delta = -1.1pp (harmful (removing helps))
4. **APS**: mean delta = -0.6pp (harmful (removing helps))

### 12.3 TUM-VI Room1 Bottleneck

- Room1 mean improvement: **-3458.6%** (N=10)
- Other rooms mean: **29.9%** (N=50)
- Room1 baseline drift ~4 deg (vs ~100-200 deg for other rooms)
- Models consistently overshoot on Room1 (negative improvement)
- DAA should abstain here but abstention rate is 0% -- threshold needs tuning

### 12.4 EuRoC vs TUM-VI Gap

- EuRoC: 93.3% (15 runs)
- TUM-VI: -83.4% (13 runs)
- Gap: 176.7pp (TUM-VI dragged down by Room1 + higher label noise)

### 12.5 Phase 2 Sensitivity

- **lqe_cap**: range=0.0pp. Best=20.0 (90.4%), Worst=20.0 (90.4%)
- **aps_quality_high**: range=0.0pp. Best=0.5 (90.4%), Worst=0.5 (90.4%)
- **daa_threshold**: range=0.3pp. Best=0.5 (90.6%), Worst=0.1 (90.4%)

### 12.6 Recommendations

1. **Complete missing experiments**: Especially LSTM/TCN EuRoC ablations and TCN TUM-VI
2. **Tune DAA threshold**: Current threshold fails to trigger abstention on Room1 (low-drift baseline). Consider quality-aware threshold.
3. **Investigate zero-effect components**: LQE/APS show no effect in most combinations. Either their trigger conditions are not met, or their fallback matches active behavior.
4. **AALS may be the key component**: Largest effect size in EuRoC+MLP. Needs more seeds/models to confirm.
5. **ACE vs non-ACE**: Compare once baselines are loaded. If ACE matches baseline, the framework adds complexity without benefit.
6. **Phase 2 follow-up**: Focus sweeps on the most impactful component identified above.

### 12.7 Summary Verdict

| Question | Answer |
|----------|--------|
| ACE Full on EuRoC? | 93.3% (N=15) |
| ACE Full on TUM-VI? | -83.4% (N=13) |
| Most impactful component? | DAA (mean |delta|=76.9pp) |
| Least impactful component? | APS (mean |delta|=0.7pp) |
| Any statistically significant? | 0 tests at p<0.05 (raw) |
| Completion rate? | 173/195 (89%) |

## Appendix A: Methodology

### Ablation Design
ACE (Adaptive Calibration Engine) has 4 components:
- **LQE** (Label Quality Estimator): scores training samples by baseline drift magnitude
- **APS** (Adaptive Patience Scheduler): adjusts early stopping patience based on quality
- **AALS** (Accuracy-Aware Learning rate Scheduler): adjusts LR based on fold difficulty
- **DAA** (Difficulty-Aware Augmentation/Abstention): abstains on low-difficulty inputs

Ablation: `full` (all on) vs `no_X` (one component off, rest on).
Seeds: [42, 123, 314, 2024, 31415] (5 per Phase 1 cell, 3 for Phase 2).

### Statistical Methods
- **Paired Cohen's d**: mean(diff) / std(diff); paired by seed
- **Permutation test**: 10,000 random sign-flips, +1/+1 correction (Phipson & Smyth 2010)
- **Holm-Bonferroni**: family-wise error rate correction for multiple comparisons
- **Bootstrap CI**: 10,000 resamples, BCa percentile method
- **Primary metric**: `global_improvement_pct` (weighted by baseline drift)
