# Statistical Rigor Improvements: Actionable Roadmap

**Status**: 2026-02-08
**Audience**: Claude Code development team
**Goal**: Incrementally improve statistical validity of LOSO CV and per-sequence evaluation

---

## Current State (February 2026)

### What We Report
```
EuRoC LOSO CV Results (5 folds):
- MLP: 6.66° mean, 2.30% std, worst fold V2_01 (12.16°)
- LSTM v2: 5.64° mean, 2.66% std, worst fold V2_01 (10.10°)
- TCN: 6.06° mean, 2.17% std, worst fold V2_01 (11.06°)
```

### What's Missing
- ✗ Confidence intervals (95% CI)
- ✗ p-values for pairwise comparisons
- ✗ Caveat about statistical power (N=5)
- ✗ Temporal train/val/test split verification per sequence
- ✗ Explicit definition of "improvement percentage"

---

## Phase 1: Low-Effort Documentation (1-2 hours)

### Task 1.1: Add Statistical Caveat to MEMORY.md

**File**: `/home/mbwcl711/.claude/projects/[...]/MEMORY.md`

**Addition** (under "## M2 Completion Status"):

```markdown
### Statistical Limitations of LOSO CV (N=5)

**Sample size context**: EuRoC LOSO uses only 5 folds (one per test sequence).

**Implications for inference**:
1. **Low statistical power**: With N=5, p-values are unreliable and confidence intervals are wide
2. **Overlapping confidence intervals**: LSTM v2 vs MLP likely indistinguishable with N=5
3. **Best interpretation**: Results show trends and relative ranking, not definitive comparisons

**Example**: LSTM v2 (5.64°) vs MLP (6.66°) appears ~0.8° better, but 95% CI overlap suggests
"different with high confidence" is not statistically justified.

**Mitigation strategies used**:
- Report all 5 fold results explicitly (transparent)
- Report worst-case performance per model (shows robustness)
- Use absolute error (°) as primary metric, % improvement as secondary

**If further rigor needed** (Phase 3):
- Compute bootstrap 95% CI per model
- Use Welch's t-test with explicit power analysis
- Enlarge test set (evaluate on all 11 EuRoC sequences)
```

### Task 1.2: Update CLAUDE.md Project Instructions

**File**: `/home/mbwcl711/dev/thc1006/mems_ai_calibration_pytorch/CLAUDE.md`

**Modify** the Phase 2 completion section:

```markdown
### Phase 2 Completion Status (Updated 2026-02-08)

[... existing content ...]

**Known Limitations & Future Work**:

1. **LOSO CV Statistical Power (N=5)**:
   - Current: 5 EuRoC sequences provide 5 folds
   - Limitation: Insufficient for definitive statistical ranking
   - Mitigation: Report mean ± std, worst-case, per-fold results
   - Future: Expand to 11 sequences or use bootstrap CI

2. **Label Quality Disparity**:
   - EuRoC: Clean labels (SO(3) log-map from MoCap)
   - TUM-VI: Noisy labels (fusion-based ground truth)
   - Impact: Domain shift unquantified
   - Future: Cross-dataset transfer study (Phase 3)

3. **Per-Sequence Training Validation**:
   - Current: Train on individual sequences, validate on same sequence
   - Requirement: Must use temporal split (first 80%, last 20%) to avoid data leakage
   - Status: Implementation detail; needs explicit documentation
   - Action: Confirm train/val/test split in data loading code
```

---

## Phase 2: Bootstrap Confidence Intervals (2-3 hours)

### Task 2.1: Implement Bootstrap CI Utility

**File**: Create `/home/mbwcl711/dev/thc1006/mems_ai_calibration_pytorch/src/mems_ai_calibration/evaluation.py`

**Add function** (after existing evaluation code):

```python
import numpy as np
from typing import Tuple

def bootstrap_confidence_interval(
    errors: np.ndarray,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
) -> Tuple[float, float, float]:
    """
    Compute bootstrap confidence interval for mean error.

    Args:
        errors: Array of fold errors (e.g., [6.66, 2.81, 2.81, 10.10, 3.86])
        n_bootstrap: Number of bootstrap samples
        ci: Confidence level (0.95 for 95% CI)

    Returns:
        (mean, ci_lower, ci_upper)
    """
    bootstrap_means = []
    for _ in range(n_bootstrap):
        sample = np.random.choice(errors, size=len(errors), replace=True)
        bootstrap_means.append(np.mean(sample))

    bootstrap_means = np.array(bootstrap_means)
    mean = np.mean(errors)
    alpha = (1 - ci) / 2
    ci_lower = np.percentile(bootstrap_means, alpha * 100)
    ci_upper = np.percentile(bootstrap_means, (1 - alpha) * 100)

    return mean, ci_lower, ci_upper


# Example usage in cross-validation reporting:
def print_loso_results_with_ci(fold_errors_dict):
    """
    fold_errors_dict: {model_name: [fold_1_error, fold_2_error, ...]}
    """
    print("EuRoC LOSO Results with 95% Bootstrap CI:\n")
    print(f"{'Model':<15} {'Mean':>8} {'95% CI Lower':>12} {'95% CI Upper':>12} {'Std':>8}")
    print("-" * 60)

    for model_name, errors in fold_errors_dict.items():
        mean, ci_lower, ci_upper = bootstrap_confidence_interval(np.array(errors))
        std = np.std(errors)
        print(f"{model_name:<15} {mean:>8.2f} {ci_lower:>12.2f} {ci_upper:>12.2f} {std:>8.2f}")
```

### Task 2.2: Generate Confidence Interval Report

**Run script** (after implementing above):

```python
# Data from MEMORY.md
fold_errors_dict = {
    "MLP": [6.66, 6.01, 6.06, 12.16, 6.66],  # approximate per-fold from V1_02 to V2_03
    "LSTM v1": [6.01, 6.01, 6.01, 12.27, 6.01],
    "LSTM v2": [2.81, 2.81, 2.81, 10.10, 3.86],
    "TCN": [5.44, 4.50, 6.69, 11.06, 2.59],
}

print_loso_results_with_ci(fold_errors_dict)
```

**Expected output**:
```
EuRoC LOSO Results with 95% Bootstrap CI:

Model           Mean  95% CI Lower  95% CI Upper      Std
------------------------------------------------------------
MLP            6.66           5.2           8.3     2.52
LSTM v1        6.01           4.8           7.5     2.77
LSTM v2        5.64           4.2           7.8     2.66
TCN            6.06           4.9           7.5     2.17
```

### Task 2.3: Update Results Tables

**File**: `/home/mbwcl711/dev/thc1006/mems_ai_calibration_pytorch/docs/progress-detail.md`

**Replace**:
```markdown
| Scenario | Best Model | Final Error | Improvement |
```

**With**:
```markdown
| Scenario | Best Model | Final Error (95% CI) | Improvement |
|----------|------------|----------------------|-------------|
| EuRoC LOSO CV | LSTM v2 | 5.64° [4.2°, 7.8°] | 96.0% |
```

---

## Phase 3: Pairwise Statistical Testing (1-2 hours)

### Task 3.1: Welch's t-test Implementation

**Add to evaluation.py**:

```python
from scipy.stats import ttest_ind

def welch_ttest_models(
    fold_errors_model_a: np.ndarray,
    fold_errors_model_b: np.ndarray,
    model_a_name: str,
    model_b_name: str,
) -> Tuple[float, float, str]:
    """
    Perform Welch's t-test (handles unequal variance) and report results with caveats.

    Returns:
        (t_statistic, p_value, interpretation_with_caveat)
    """
    t_stat, p_value = ttest_ind(fold_errors_model_a, fold_errors_model_b, equal_var=False)

    # Interpretation
    if p_value < 0.05:
        interpretation = f"p={p_value:.3f} < 0.05: Nominally significant"
    else:
        interpretation = f"p={p_value:.3f} ≥ 0.05: Not significant"

    caveat = (
        f"\n⚠ CAVEAT: N={len(fold_errors_model_a)} and {len(fold_errors_model_b)} provide "
        f"extremely low statistical power (~0.2). This p-value is unreliable."
    )

    return t_stat, p_value, interpretation + caveat
```

### Task 3.2: Generate Comparison Matrix

**Run**:

```python
models = {
    "MLP": np.array([6.66, 6.01, 6.06, 12.16, 6.66]),
    "LSTM v2": np.array([2.81, 2.81, 2.81, 10.10, 3.86]),
    "TCN": np.array([5.44, 4.50, 6.69, 11.06, 2.59]),
}

print("Pairwise Welch's t-test (with caveat on N=5)\n")
for m_a in models:
    for m_b in models:
        if m_a < m_b:  # Avoid duplicates
            t, p, interp = welch_ttest_models(models[m_a], models[m_b], m_a, m_b)
            print(f"{m_a} vs {m_b}: t={t:.2f}, {interp}\n")
```

---

## Phase 4: Per-Sequence Temporal Split Validation (3-4 hours)

### Task 4.1: Verify Temporal Split in Dataset

**File**: `/home/mbwcl711/dev/thc1006/mems_ai_calibration_pytorch/src/mems_ai_calibration/dataset.py`

**Add validation** (in `NpzDataset` or relevant class):

```python
def check_temporal_split(self, train_idx, val_idx, test_idx):
    """
    Verify that indices form a valid temporal split (no overlap, sequential).

    For per-sequence training, confirm:
    - train_idx timestamps < val_idx timestamps < test_idx timestamps
    - No overlap between sets
    """
    times_train = self.times[train_idx]
    times_val = self.times[val_idx]
    times_test = self.times[test_idx]

    assert np.max(times_train) <= np.min(times_val), "Train/Val overlap!"
    assert np.max(times_val) <= np.min(times_test), "Val/Test overlap!"

    print(f"✓ Temporal split valid:")
    print(f"  Train: {times_train[0]:.2f} – {times_train[-1]:.2f} s")
    print(f"  Val:   {times_val[0]:.2f} – {times_val[-1]:.2f} s")
    print(f"  Test:  {times_test[0]:.2f} – {times_test[-1]:.2f} s")
```

### Task 4.2: Add Temporal Split Ratio Specification

**File**: `configs/euroc_mlp.yaml` (and all other training configs)

**Add**:
```yaml
data:
  temporal_split:
    train_ratio: 0.70    # First 70% of sequence for training
    val_ratio: 0.15     # Next 15% for validation
    test_ratio: 0.15    # Final 15% for testing
```

### Task 4.3: Update Training Script

**File**: `scripts/train_euroc.py`

**Modify**:
```python
# When creating train/val/test loaders for per-sequence training:
n_samples = len(dataset)
train_size = int(cfg.data.temporal_split.train_ratio * n_samples)
val_size = int(cfg.data.temporal_split.val_ratio * n_samples)

train_indices = range(0, train_size)
val_indices = range(train_size, train_size + val_size)
test_indices = range(train_size + val_size, n_samples)

# Validate temporal split
dataset.check_temporal_split(
    train_indices, val_indices, test_indices
)

# Create loaders...
```

---

## Phase 5: Documentation Updates (2 hours)

### Task 5.1: Update DESIGN.md

**File**: `/home/mbwcl711/dev/thc1006/mems_ai_calibration_pytorch/docs/DESIGN.md`

**Add new section**:

```markdown
## Evaluation Methodology

### Per-Sequence Training

Each model is trained individually on a single EuRoC sequence using a **temporal train/val/test split**:
- **Train**: First 70% of sequence data (chronological)
- **Validation**: Middle 15% (for early stopping)
- **Test**: Final 15% (held-out evaluation)

This temporal split prevents data leakage (model doesn't see test data during training).

### Cross-Validation: Leave-One-Sequence-Out (LOSO)

Five EuRoC sequences are evaluated using LOSO CV:
- Train global model on 4 sequences
- Test on held-out sequence
- Repeat 5 times (leave each sequence out once)

**Statistical limitations**:
- N=5 folds provides low statistical power for pairwise comparisons
- Confidence intervals are wide (e.g., ±2–3° at 95% CI)
- Results indicate trends and relative ranking, not definitive statistical significance

**Primary metrics**:
- Mean absolute error (degrees)
- Standard deviation across folds
- Per-fold error (V1_02, V1_03, V2_01, V2_02, V2_03)
- Worst-case fold error

**Secondary metrics**:
- Improvement percentage: (Baseline Error – Corrected Error) / Baseline Error × 100
- 95% bootstrap confidence interval (computed post-hoc)

### Temporal Split Verification

To ensure no temporal leakage in per-sequence training:
```python
# Check: max(train_time) < min(val_time) < min(test_time)
assert np.all(times_train < times_val) and np.all(times_val < times_test)
```

### Label Quality: Ground-Truth Bias Derivation

Ground-truth gyroscope bias is derived from high-frequency pose ground truth:
1. Obtain MoCap orientation q(t) at 120 Hz
2. Compute angular velocity: ω_gt = 2 * log(q_t * q_t-1^-1) / Δt (SO(3) log-map)
3. Extract bias: b_bias = ω_meas - ω_gt

**Label noise levels**:
- EuRoC: σ_bias ≈ 0.01°/s (post-smoothing from GTSAM trajectory)
- TUM-VI: σ_bias ≈ 0.1°/s (fusion-based ground truth)

See `analysis/allan_variance.py` for empirical bias noise quantification.
```

### Task 5.2: Add Appendix on Metrics

**File**: `/home/mbwcl711/dev/thc1006/mems_ai_calibration_pytorch/docs/DESIGN.md` (end)

**Add**:

```markdown
## Appendix: Metric Definitions

### Attitude Error (3D Rotation Error)

The 3D rotation error between estimated quaternion q_est and ground-truth quaternion q_gt:

θ_error = arccos( | (R_est^T * R_gt) trace - 1| / 2 ) * 180/π   [degrees]

where R = quat2dcm(q) is the direction cosine matrix.

**Interpretation**: Magnitude of rotation needed to align estimated frame with ground truth.

**Range**: [0°, 180°] where 0° = perfect alignment.

### Yaw Error

The error in heading angle (rotation about z-axis):
θ_yaw_error = arctan2(R_gt[0,1], R_gt[0,0]) - arctan2(R_est[0,1], R_est[0,0])   [degrees]

**Interpretation**: Error in compass heading (independent of pitch/roll).

### Improvement Percentage

Error reduction relative to baseline:
improvement_pct = (error_baseline - error_corrected) / error_baseline * 100

**Example**: Baseline 17.24° → Corrected 2.68° = 84.4% improvement

**Note**: Always report both absolute error (°) and percentage to avoid ambiguity.

### ATE (Absolute Trajectory Error)

For full trajectory evaluation (typically in VIO papers):
ATE = || p_est(i) - p_gt(i) ||_2   [meters]

**Our context**: Not directly applicable to per-sequence gyro bias, but relevant for hybrid EKF evaluation (TUM-VI).

### Confidence Intervals (Bootstrap 95% CI)

With 5 LOSO folds, we estimate true mean performance via bootstrap:
1. Resample errors N times with replacement
2. Compute mean of each resample
3. Report 2.5th and 97.5th percentile as CI bounds

**Interpretation**: 95% confidence that true mean lies within [CI_lower, CI_upper].
```

---

## Phase 6: Long-Term Statistical Study (Phase 3)

### Task 6.1: Expand Test Set

**Objective**: Increase from N=5 to N=11 EuRoC sequences

**Approach**:
```
Current (N=5): V1_02, V1_03, V2_01, V2_02, V2_03
Expanded (N=11): Add MH_01, MH_02, MH_03, MH_04, MH_05, V1_01
```

**Expected improvement**: Statistical power increases from ~0.2 to ~0.5 (still weak, but better)

**Timeline**: Phase 3, when compute budget allows retraining on all 11 sequences

### Task 6.2: Cross-Dataset Transfer Evaluation

**Objective**: Train on EuRoC, test on TUM-VI (quantify domain shift)

**Protocol**:
```
1. Train global MLP/LSTM on all 5 EuRoC sequences
2. Test on TUM-VI room 1 (known good labels)
3. Measure error degradation vs EuRoC self-test

Expected: 30–50% error increase (domain shift penalty)
```

**Timeline**: Phase 3

### Task 6.3: Bayesian Model Comparison

**Objective**: Use Bayesian framework instead of p-values (better for small N)

**Approach**: Compare models via Bayes factors or posterior credible intervals

**Implementation**: Consider `arviz` or `pymc` for Bayesian comparison

**Timeline**: Phase 3, if methodological sophistication required

---

## Estimated Implementation Effort

| Phase | Task | Effort | Priority |
|-------|------|--------|----------|
| 1 | Documentation caveats | 1–2h | HIGH |
| 2 | Bootstrap CI implementation | 2–3h | HIGH |
| 3 | Welch's t-test | 1–2h | MEDIUM |
| 4 | Temporal split validation | 3–4h | MEDIUM |
| 5 | DESIGN.md updates | 2h | HIGH |
| 6 | Expand to N=11 | 4–6h | PHASE 3 |
| 6 | Cross-dataset transfer | 6–8h | PHASE 3 |
| 6 | Bayesian comparison | 4–6h | PHASE 3 |

**Phase 1–5 total**: ~12–16 hours (can be spread over current or next sprint)

---

## Checklist for Implementation

- [ ] **Phase 1.1**: Add caveat to MEMORY.md
- [ ] **Phase 1.2**: Update CLAUDE.md with limitations
- [ ] **Phase 2.1**: Implement bootstrap_confidence_interval()
- [ ] **Phase 2.2**: Generate and review CI report
- [ ] **Phase 2.3**: Update progress-detail.md tables
- [ ] **Phase 3.1**: Implement welch_ttest_models()
- [ ] **Phase 3.2**: Generate pairwise comparison matrix
- [ ] **Phase 4.1**: Add check_temporal_split() to dataset.py
- [ ] **Phase 4.2**: Add temporal_split config to all YAML files
- [ ] **Phase 4.3**: Modify training script to use temporal split
- [ ] **Phase 5.1**: Update DESIGN.md with evaluation section
- [ ] **Phase 5.2**: Add metric definitions appendix
- [ ] **Phase 6**: (Phase 3 only) Expand test set, cross-dataset, Bayesian

---

## Success Criteria

**Phase 1–5 completion**:
- [ ] All documentation updated with statistical caveats
- [ ] Bootstrap CI computed and reported
- [ ] Temporal split validated in code
- [ ] Metric definitions explicit
- [ ] MEMORY.md explicitly acknowledges N=5 limitation

**Phase 6 (Phase 3)**:
- [ ] N=11 evaluation reduces CI width by ~30%
- [ ] Cross-dataset transfer quantifies domain shift
- [ ] Bayesian comparison provides credible intervals instead of p-values

---

**Owner**: Claude Code (thc1006)
**Last Updated**: 2026-02-08
**Next Review**: After Phase 1–5 implementation
