# Cross-Validation Quick Reference for IMU Time-Series (One-Page Cheat Sheet)

## TL;DR: What to Do

| Question | Answer |
|----------|--------|
| **Which CV strategy?** | Leave-one-room-out (LOSO) for TUM-VI |
| **How many folds?** | 6 (one per room) |
| **How to prevent leakage?** | Extract windows **after** splitting, not before |
| **How to normalize?** | Fit StandardScaler on **all** training data combined |
| **What to report?** | Mean ± std of error across 6 folds + per-fold table |
| **How to detect leakage?** | Compare LOSO vs shuffled k-fold; should be similar |
| **LSTM special considerations?** | Use post-split sequence generation + forward-chaining if within-room split |
| **How to measure domain shift?** | Train on room 1, test on rooms 2–6; compute gap per room |

---

## Validation Code Skeleton

```python
from sklearn.preprocessing import StandardScaler
import numpy as np

# 1. LOSO loop
results = []
for test_room in [1, 2, 3, 4, 5, 6]:
    train_rooms = [r for r in [1,2,3,4,5,6] if r != test_room]

    # 2. Load data
    train_omega = np.concatenate([load_room(r)['omega_meas'] for r in train_rooms])
    test_omega = load_room(test_room)['omega_meas']

    # 3. Fit scaler on TRAINING ONLY
    scaler = StandardScaler()
    scaler.fit(train_omega)

    # 4. Normalize
    train_omega_norm = scaler.transform(train_omega)
    test_omega_norm = scaler.transform(test_omega)

    # 5. Extract windows AFTER normalization
    train_windows = extract_windows(train_omega_norm)
    test_windows = extract_windows(test_omega_norm)

    # 6. Train & evaluate
    model.fit(train_windows, train_labels)
    error = model.evaluate(test_windows, test_labels)

    results.append(error)

# 7. Report
print(f"Final Error: {np.mean(results):.3f} ± {np.std(results):.3f} deg")
```

---

## Window Extraction: Right vs Wrong

```python
# WRONG: Leaky (extracts before split)
windows = []
for i in range(len(data) - window_size):
    windows.append(data[i:i+window_size])
train_wins, test_wins = train_test_split(windows)

# RIGHT: No leakage (extracts after split)
train_data, test_data = split_by_room()
train_windows = [train_data[i:i+window_size] for i ...]
test_windows = [test_data[i:i+window_size] for i ...]
```

---

## Normalization: Global vs Per-Sequence

```python
# Global (RECOMMENDED)
scaler.fit(np.concatenate([train_data[i] for i in all_train]))
train_norm = scaler.transform(train_data)
test_norm = scaler.transform(test_data)

# Per-sequence (NOT recommended for IMU)
# → unstable on small sequences
# → not deployment-friendly
```

---

## Reporting Checklist

- [ ] Report **mean ± std** of primary metric across folds
- [ ] Include **per-fold table** with room IDs
- [ ] Add **95% confidence interval** (use `scipy.stats.t.interval`)
- [ ] Compute and report **RMSE Gain** (should be <5%)
- [ ] Optional: **generalization gap** (train on room 1, test on 2–6)
- [ ] Show **per-fold results** are consistent (low std = robust)

---

## Quick Metrics Formulas

```python
import numpy as np
from scipy import stats

metrics = [rmse_fold_1, rmse_fold_2, ..., rmse_fold_6]

mean = np.mean(metrics)
std = np.std(metrics)
se = stats.sem(metrics)
ci_95 = stats.t.interval(0.95, len(metrics)-1, loc=mean, scale=se)

print(f"Mean:     {mean:.3f}")
print(f"Std:      {std:.3f}")
print(f"95% CI:   [{ci_95[0]:.3f}, {ci_95[1]:.3f}]")

# Improvement over baseline
baseline = 17.24  # degrees
improvement_pct = 100 * (baseline - mean) / baseline
print(f"Improvement: {improvement_pct:.1f}%")
```

---

## LSTM Special Handling

```python
# Post-split sequence generation (critical!)
for train_rooms, test_room in loso_cv():
    train_data = load_and_normalize(train_rooms)
    test_data = load_and_normalize(test_room)

    # Create sequences AFTER split
    train_seq = create_sequences(train_data, seq_len=30)
    test_seq = create_sequences(test_data, seq_len=30)

    # Feed to LSTM
    lstm.fit(train_seq, ...)
    loss = lstm.evaluate(test_seq, ...)

# Buffer zone (if splitting within room)
# Gap between train and test = 5–10 seconds of samples
train_end = 10000
gap = 1500  # ~7.5 seconds at 200 Hz
test_start = train_end + gap
```

---

## Detecting Leakage

```python
# Compare LOSO vs shuffled k-fold
loso_errors = [...]       # From LOSO CV
kfold_errors = [...]      # From 5-fold CV with shuffle=True

leakage_ratio = np.mean(kfold_errors) / np.mean(loso_errors)
print(f"Leakage ratio (kfold/loso): {leakage_ratio:.2f}")
# If < 1.05: OK (less than 5% difference)
# If > 1.10: WARNING (likely leakage in k-fold)
```

---

## Generalization Gap Analysis (Bonus)

```python
# Train on room 1 only
model = train(room_1_data)

# Evaluate on each room
gaps = {}
for room in [1, 2, 3, 4, 5, 6]:
    error = evaluate(model, room_data)
    gaps[room] = error

# Compute gap
for room in [2, 3, 4, 5, 6]:
    gap = gaps[room] - gaps[1]  # Relative to room 1
    print(f"Room {room}: +{gap:.2f}° generalization gap")
```

---

## Common Mistakes to Avoid

| Mistake | Impact | Fix |
|---------|--------|-----|
| Shuffle within sequences | 10–20% optimistic error | Use LOSO or forward-chaining |
| Fit scaler on test data | 3–10% optimistic error | Fit on train only |
| Extract windows before split | 5–15% optimistic error | Extract after split |
| No per-fold reporting | Can't assess variance | Show all 6 fold errors |
| Use k-fold for time-series | 5–20% optimistic | Use temporal CV (LOSO, forward-chain) |
| Forget normalizer statistics | Deployment fails | Save scaler.mean_ and scaler.scale_ |

---

## Config Template (YAML)

```yaml
# cv_config.yaml
cv:
  strategy: "leave_one_room_out"
  rooms: [1, 2, 3, 4, 5, 6]
  window_size: 30
  stride: 5

preprocessing:
  normalizer: "standard_scaler"
  fit_on: "train_only"  # Critical!

reporting:
  per_fold: true
  metrics: ["final_error", "rms_error", "improvement_pct", "rmse_gain"]
  confidence_level: 0.95
```

---

## References (Fast Links)

- [Rob Hyndman Time Series CV](https://robjhyndman.com/hyndsight/tscv/)
- [Forecasting: Principles & Practice (Free Online)](https://otexts.com/fpp3/tscv.html)
- [arXiv:2512.06932 - Hidden Leaks in LSTM Evaluation](https://arxiv.org/abs/2512.06932)
- [arXiv:2409.00488 - Rapid Gyro Calibration (2024)](https://arxiv.org/abs/2409.00488)

---

**Print & post next to your desk!** Last updated: 2026-02-07
