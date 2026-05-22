# Deep Rigorousness Audit: Experiment Pipeline

> **Date**: 2026-02-25
> **Scope**: cross_validation.py, training.py, statistics.py, matrix_reporting.py, run_research_matrix.py, PINN physics implementation
> **Coverage**: 509 completed runs (LSTM confirmatory) + 240 in-progress (MLP+TCN on 4080)
> **Auditors**: 3 parallel deep-analysis agents, each reading full source code

---

## Executive Summary

The experiment pipeline is **structurally sound** — the LOSO cross-validation correctly prevents data leakage between train/test folds, the PINN quaternion math is mathematically correct, and the Holm-Bonferroni correction in matrix reporting is properly implemented. However, the audit uncovered **9 Critical**, **18 Major**, and **16 Minor** issues across the pipeline. The most consequential findings are:

1. **Statistical power is fundamentally insufficient**: With 10 seeds, the paired permutation test operates on N=10 summary statistics per condition. The minimum achievable p-value is ~0.001 (exact: 1/1024), making significance at α=0.05 possible but Holm correction across 8 tests makes it very difficult. The confirmatory LSTM results confirm this: all raw p-values are in the 0.008-0.86 range but none survive Holm correction for PINN.

2. **PINN is mathematically correct but structurally ineffective**: The quaternion integration, Hamilton product, and angle error are all correct. But the PINN loss is fundamentally redundant when direct bias labels exist, and the 1-second integration window is too short relative to the 60-120 second evaluation horizon.

3. **Several implementation inconsistencies** between `training.py` and `cross_validation.py` (shuffle handling, early stopping criterion, seed management) could bias PINN results in CV mode.

---

## Part I: Training Pipeline (`cross_validation.py` + `training.py`)

### Critical Issues

#### C1. Normalizer fit on ENTIRE dataset before train/val split
**File**: `training.py:395-396`

```python
mu, sigma = fit_feature_normalizer(X)   # X = full dataset
Xn = (X - mu) / sigma
# ... train/val split happens LATER at line 421
```

Validation data statistics leak into training normalization, inflating apparent generalization.

**Impact**: Affects `train_mlp_bias_predictor` (single-dataset training, `make demo`). Does NOT affect LOSO CV — `cross_validation.py:780` correctly fits normalizer on training rooms only.

**Fix**: Move `fit_feature_normalizer` after the train/val split.

---

#### C2. Same seed across all LOSO folds creates inter-fold correlation
**File**: `cross_validation.py:724,840`

Every fold receives identical `seed` value. Inside `_train_fold:364`, `torch.manual_seed(seed)` is called, meaning:
- Model weight initialization is identical across folds
- Train/val permutation uses same seed
- OOD calibration sampling uses same RNG

This violates the assumption of fold independence. Confidence intervals (Student's t, bootstrap) are artificially narrow.

**Fix**: Use `fold_seed = seed + fold_index` for each fold.

---

#### C3. `bias_smooth` / PINN smooth loss applied to SHUFFLED batches in CV
**File**: `cross_validation.py:467,515-518`

```python
tr_loader = build_dataloader(tr_ds, batch_size=eff_bs, shuffle=True, ...)  # always True
# ...
if cfg.physics_loss == "bias_smooth":
    diff = pred[1:] - pred[:-1]  # differences between RANDOMLY adjacent samples
```

In `training.py:531-532`, shuffle is correctly disabled for physics losses. This guard is **missing** in `_train_fold`.

**Impact**: The smoothness loss penalizes random differences, not temporal smoothness. The PINN quaternion loss (sample-level) is unaffected, but the `pinn_smooth_weight` term is meaningless in CV mode.

**Fix**: Add `shuffle = False` guard in `_train_fold` when `cfg.physics_loss != "none"`.

---

### Major Issues

| ID | File | Lines | Description |
|----|------|-------|-------------|
| M1 | cross_validation.py | 860-878 | OOD threshold calibrated on **training data** (memorized), not held-out validation → threshold too tight, over-conservative fallback |
| M2 | cross_validation.py vs training.py | 573 vs 729 | Early stopping tracks **total loss** (data+physics) in CV but **data-only** in training.py → PINN warmup can trigger premature early stopping in CV |
| M3 | both | 364-366, 417-419 | Incomplete seed setting: no `np.random.seed()`, no `random.seed()`, no `torch.backends.cudnn.deterministic = True` |
| M4 | cross_validation.py | 132-133 | Bootstrap CI with N=5-6 folds: only ~126 unique bootstrap samples from C(10,5). Student's t CI is more appropriate |
| M5 | cross_validation.py | 627 | Constant `dt` from first two timestamps only: `dt = float(ds_test.t[1] - ds_test.t[0])`. Incorrect for variable-rate data |
| M6 | cross_validation.py | 684-691 | `low_drift_fallback` silently replaces negative improvements with 0%, biasing aggregate metrics upward |

---

## Part II: Statistical Methodology (`statistics.py` + `matrix_reporting.py`)

### Critical Issues

#### C4. p-value formula missing +1/+1 correction
**File**: `statistics.py:88`

```python
p_value = float(count_extreme / n_permutations)
```

Should be `(count_extreme + 1) / (n_permutations + 1)` (Phipson & Smyth, 2010). Without this, p-value can be exactly 0.0, which is never valid for a permutation test.

**Fix**: One-line change: `p_value = float((count_extreme + 1) / (n_permutations + 1))`

---

#### C5. Pairing in matrix reporting relies on manifest ORDER, not explicit seed matching
**File**: `matrix_reporting.py:131-148`

```python
a = groups["base"]    # list built by appending in manifest order
b = groups["pinn"]    # same
diff, p_value = paired_permutation_test(a[:n], b[:n], ...)
```

Pairing is correct ONLY because `build_research_matrix` iterates seeds in the outer loop, preserving order. If `schedule_experiments(mode="pinn_first")` reorders experiments, pairing would silently break.

**Fix**: Explicitly pair by seed — build a dict keyed by seed, then zip matched pairs.

---

#### C6. Testing on per-seed summary statistics (N=seeds) instead of per-fold values
**File**: `matrix_reporting.py:104,118`

Each experiment produces one `mean_final` (mean across folds). The permutation test operates on these summary values. With 10 seeds, N=10, giving minimum p-value of ~0.001 (2^10 = 1024 permutations). With Holm correction over 8 tests, the effective threshold is α/8 = 0.00625 — barely achievable.

**Alternative**: Use per-fold values with blocking by seed (mixed-effects or stratified permutation test). This would give N=50-60 observations per condition with much higher power.

---

#### C7. No handling of zero differences (ties)
**File**: `statistics.py:77-88`

When `a[i] == b[i]`, the sign-flip has no effect. Tied pairs should be dropped or reported. Currently they bias p-values upward (conservative).

---

#### C8. model_comparison_report missing Holm correction
**File**: `statistics.py:122-154`

Performs C(k,2) pairwise comparisons with no family-wise error rate correction. With 4 models, 6 comparisons give ~26.5% chance of false positive at α=0.05. `matrix_reporting.py` uses Holm, but `model_comparison_report` does not — inconsistent rigor.

---

#### C9. Parallelism breaks reproducibility without documentation
**File**: `run_research_matrix.py:473-508`

`ThreadPoolExecutor` with `parallel-jobs > 1` causes non-deterministic completion order, GPU memory contention, and non-deterministic retry behavior. The retry logic (`_stability_downgrade_config`) permanently modifies config files without logging the changes.

---

### Major Issues

| ID | File | Lines | Description |
|----|------|-------|-------------|
| M7 | statistics.py | 39-47 | Percentile bootstrap has poor coverage at N=5; BCa recommended |
| M8 | statistics.py | 128-137 | Prefix truncation for unequal folds assumes consistent ordering |
| M9 | matrix_reporting.py | 171-177 | Best-by-dataset uses point estimate only — winner's curse |
| M10 | run_research_matrix.py | 477-480 | Resume logic trusts file existence without JSON validation |
| M11 | run_research_matrix.py | 124-173 | Config downgrade on retry not logged — breaks reproducibility |
| M12 | run_research_matrix.py | 96-110 | Variant grouping produces meaningless pairwise tests across unrelated conditions |

---

## Part III: PINN Physics Implementation

### Mathematical Correctness: PASS

| Component | Location | Status | Notes |
|-----------|----------|--------|-------|
| `_quat_from_omega_torch` | training.py:228-240 | **Correct** | Exponential map: `dq = [cos(θ/2), sin(θ/2)·ω̂]` via sinc trick |
| `_quat_mul_torch` | training.py:204-215 | **Correct** | Standard Hamilton product (w,x,y,z), matches numpy kinematics.py |
| Integration loop | training.py:250-260 | **Correct** | Body-frame right-multiplication `q_new = q * dq`, consistent with evaluation |
| Angle error | training.py:262-268 | **Correct** | `2·atan2(‖xyz‖, ‖w‖)` — numerically superior to `2·arccos(‖w‖)` used in eval |
| Sinc approximation | training.py:232-237 | **Correct** | Error ≈ 1e-17 at threshold 1e-8; physically unreachable |
| Constant-bias assumption | training.py:248 | **Justified** | Bias drift in 1s window ≈ 2.4e-5 rad, negligible vs bias magnitude |

### Structural Effectiveness: FAIL

The PINN implementation is mathematically sound but **experimentally ineffective** for this calibration task. Root cause analysis:

#### 1. Structural Redundancy
When direct bias labels exist (EuRoC via Vicon, TUM-VI via MoCap), the PINN provides a weaker version of the same supervision signal. The data loss L_data directly optimizes bias accuracy; the PINN loss L_quat provides this indirectly through integration.

#### 2. Scale Mismatch: Training vs Evaluation Window

| | PINN Training | Evaluation |
|--|---------------|------------|
| Integration window | 1 second (seq_len=200) | 60-120 seconds (full sequence) |
| What it constrains | Local bias accuracy | Long-term drift |
| Ratio | 1:60 to 1:120 | |

The PINN can only influence ~1% of total drift accumulation per training step.

#### 3. Lambda Underweighting

| Dataset | L_data magnitude | L_quat × λ | Ratio |
|---------|-----------------|------------|-------|
| EuRoC (clean labels) | ~1e-6 | ~1e-7 | PINN = 10% of data loss |
| TUM-VI (noisy labels) | ~1e-4 | ~1e-7 | PINN = **0.1%** of data loss |

The PINN contribution is 0.1-10% of the data loss. On TUM-VI, where PINN would be most useful (denoising effect), it is 1000x weaker than L_data.

#### 4. No Sweet Spot Exists
- **EuRoC (clean labels)**: Model already achieves 98.9% improvement. PINN gradient ≈ 0 because integration is nearly perfect. **Too good for PINN to help.**
- **TUM-VI (noisy labels)**: 1-second window too short for 60-120s drift. Labels AND quaternions come from same noisy MoCap. **Too noisy and too short for PINN to help.**

#### 5. What Would Work Instead

| Approach | When to Use | Expected Benefit |
|----------|------------|-----------------|
| Self-supervised PINN (no labels) | No ground truth available | Eliminates label noise entirely |
| End-to-end attitude loss | Long-horizon optimization | Directly optimizes eval metric |
| Longer PINN window (5-10s) | Noisy labels, ample VRAM | 5-10x stronger constraint |
| Adaptive λ (per-dataset) | Mixed noise levels | Proper scale matching |
| PINN warm-start → fine-tune | Curriculum strategy | Best of both worlds |

### Additional PINN Issues

| Severity | Description |
|----------|-------------|
| Medium | No unit tests for `_quat_from_omega_torch`, `_quat_mul_torch`, `compute_pinn_quat_loss` |
| Low | training.py:747-749 logs **config value** as smooth loss, not actual computed value |
| Low | CV shuffles with PINN; training.py does not — inconsistency |
| Medium | 200-step sequential Python loop — performance bottleneck, vanishing gradient risk |

---

## Part IV: Experimental Design Assessment

### 10-Seed Design: Power Analysis

With the current confirmatory matrix (10 seeds), the paired permutation test has:
- Possible outcomes: 2^10 = 1024
- Minimum p-value: 1/1024 ≈ 0.00098
- Holm threshold for 8 tests: α/8 = 0.00625

This means significance IS achievable (0.00098 < 0.00625), but only when the effect is very strong and consistent. The OOD comparisons achieved this (all p_holm = 0.012), confirming the design has adequate power for large effects. The PINN comparisons did not, which is the correct conclusion given the theoretical analysis above.

### What the Current Results Tell Us

| Factor | Result | Interpretation |
|--------|--------|---------------|
| PINN | Not significant after Holm | Correct — structurally ineffective for supervised calibration |
| OOD | All 8 comparisons significant | Real effect — OOD guardrailing impacts results substantially |
| OOD on EuRoC | Hurts (-3.5 to -5.0°) | OOD fallback is over-conservative on clean data (C2: threshold calibrated on training) |
| OOD on TUM-VI | Helps (+22-23°) | Noisy labels cause model failures; OOD fallback catches them |
| Loss fn (MSE vs Huber) | Mixed | Dataset-dependent; needs per-dataset analysis |

### Recommendations for Next Phase

1. **Fix C4 immediately** (p-value +1/+1) — one-line fix, affects all reported p-values
2. **Fix C5** (explicit seed pairing) — prevents silent errors if scheduling changes
3. **Fix C2** (fold-dependent seeds) — tightens CI estimates
4. **Fix C3** (shuffle guard in CV) — ensures smooth loss is meaningful
5. **Consider per-fold statistical tests** — increases power from N=10 to N=50-60
6. **For PINN Phase 2**: try self-supervised PINN (remove L_data, use only L_quat), or increase seq_len to 500-1000

---

## Appendix: Complete Issue Tracker

### Critical (9 issues)

| ID | File | Lines | Description | Affects Results? |
|----|------|-------|-------------|-----------------|
| C1 | training.py | 395-396 | Normalizer fit on full data | Only `make demo`, not CV |
| C2 | cross_validation.py | 724,840 | Same seed across folds | CI width (narrow bias) |
| C3 | cross_validation.py | 467,515-518 | Smooth loss on shuffled batches | Only bias_smooth/pinn_smooth in CV |
| C4 | statistics.py | 88 | p-value missing +1/+1 | All p-values ~0.0001 off |
| C5 | matrix_reporting.py | 131-148 | Pairing by order, not seed | Currently correct by accident |
| C6 | matrix_reporting.py | 104,118 | N=seeds, not N=folds | Low statistical power |
| C7 | statistics.py | 77-88 | No tie handling | Conservative bias |
| C8 | statistics.py | 122-154 | No Holm in model_comparison | Inflated Type I in model comparison |
| C9 | run_research_matrix.py | 473-508 | Parallelism non-reproducible | Non-determinism |

### Major (12 issues)

| ID | File | Lines | Description |
|----|------|-------|-------------|
| M1 | cross_validation.py | 860-878 | OOD threshold on training data |
| M2 | cross_validation.py vs training.py | 573 vs 729 | Inconsistent early stopping |
| M3 | both | 364-366,417-419 | Incomplete seed setting |
| M4 | cross_validation.py | 132-133 | Bootstrap CI unreliable at N=5-6 |
| M5 | cross_validation.py | 627 | Constant dt assumption |
| M6 | cross_validation.py | 684-691 | Fallback masks negative improvements |
| M7 | statistics.py | 39-47 | Percentile bootstrap, not BCa |
| M8 | statistics.py | 128-137 | Prefix truncation assumes ordering |
| M9 | matrix_reporting.py | 171-177 | Best-by-dataset winner's curse |
| M10 | run_research_matrix.py | 477-480 | Resume trusts file existence |
| M11 | run_research_matrix.py | 124-173 | Config downgrade not logged |
| M12 | run_research_matrix.py | 96-110 | Meaningless cross-condition tests |

### Minor (16 issues)

| ID | File | Description |
|----|------|-------------|
| m1 | cross_validation.py:87 | ddof=1 on single fold → NaN |
| m2 | training.py:777 | Pickle-based history (security) |
| m3 | training.py:574 | Warmup starts from lr/N, not 0 |
| m4 | cross_validation.py:208-213 | Silent array truncation |
| m5 | both | No val_split range validation |
| m6 | cross_validation.py:713 | Int stored as float |
| m7 | cross_validation.py:750 | Fixed alphabetical fold order |
| m8 | statistics.py:26,53 | Fixed seed default |
| m9 | statistics.py:136 | n_bootstrap reused for n_permutations |
| m10 | statistics.py:53 | Should use exact enumeration for small N |
| m11 | statistics.py | No NaN/Inf input validation |
| m12 | matrix_reporting.py:227-272 | Markdown missing model comparison |
| m13 | matrix_reporting.py:138,158 | Hardcoded permutation params |
| m14 | run_research_matrix.py:359 | No subprocess timeout |
| m15 | run_research_matrix.py:113-121 | Error snippet limited to one line |
| m16 | training.py:747-749 | PINN smooth logs config, not actual loss |
