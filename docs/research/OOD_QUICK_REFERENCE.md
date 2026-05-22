# OOD Detection Quick Reference (2025-2026)

**For MEMS AI Calibration PyTorch Project**
**Date**: 2026-02-07

---

## TL;DR: 3 Key Findings

1. **Your dropout_p=0.05 is TOO LOW** → Change to 0.15-0.25
2. **MC Dropout needs 5-10 samples for 200 Hz** → Budget: ~0.5-1 ms on DGX Spark
3. **Conformal Prediction is best for Phase 2** → Guarantees coverage on real data

---

## Quick Decision Tree

```
Are you in Phase 1 (MLP only)?
├─ YES → Use MC Dropout (5-10 samples, p=0.15)
└─ NO → Are you retraining?
    ├─ YES → Use SNGP or Conformal Prediction
    └─ NO → Use Conformal Prediction (post-hoc)
```

---

## MC Dropout Cheat Sheet

**Recommended Config:**
```yaml
model:
  dropout_p: 0.15  # NOT 0.05!

evaluation:
  mc_samples: 10         # 5-10 range is fine
  ood_threshold_pctl: 95 # 95th percentile of in-dist std
```

**Code Template:**
```python
def predict_with_ood(model, x, n_mc=10):
    model.train()  # Keep dropout on
    with torch.no_grad():
        preds = [model(x) for _ in range(n_mc)]
    mean = torch.stack(preds).mean(dim=0)
    std = torch.stack(preds).std(dim=0)
    is_ood = std > threshold
    return mean, std, is_ood
```

---

## Alternatives Comparison (Ranked)

| Method | Phases | Single-Pass? | Complexity | Coverage Guarantee? |
|--------|--------|------------|----------|-------------------|
| **MC Dropout** | 1-2 | No | Low | No |
| **Conformal Pred** | 2+ | No | Medium | **YES** |
| **SNGP** | 2+ (retrain) | Yes | Medium | No |
| **Mahalanobis++** | 1-2 | Yes | Low | No |
| **Deep Evidential** | 2+ (retrain) | Yes | High | No |

---

## Soft Fallback Template (Phase 2)

```python
# Blend ML + EKF prediction
ml_pred, ml_std = predict_with_ood(model, x, n_mc=10)
ekf_pred = ekf.predict()

# Compute trust from uncertainty
trust = torch.sigmoid(-5 * (ml_std - threshold))
final_pred = trust * ml_pred + (1 - trust) * ekf_pred

ekf.update(imu_meas, bias=final_pred)
```

**Why soft blending?**
- Smooth transition (no discontinuities)
- EKF naturally increases variance when trust is low
- Proven in 2025+ hybrid ML+physics papers

---

## IMU-Specific OOD (What to Monitor)

**Primary triggers:**
1. **Temperature** (~1.3 mg/°C gyro bias drift)
2. **Sensor degradation** (long-term bias ramp)
3. **Vibration environment** (platform-specific noise)

**Validation plan:**
```python
# Create synthetic temperature OOD
ood = tumvi_room1.copy()
ood['omega_meas'] += 0.0013 * 20  # Simulate 20°C shift

# Measure detection performance
auroc = roc_auc_score(labels, ood_scores)
print(f"AUROC (temp OOD): {auroc:.3f}")  # Target: >0.80
```

---

## Phase-by-Phase Roadmap

### Phase 1 (Current MLP)
- [ ] Increase `dropout_p: 0.05` → `0.15`
- [ ] Verify MC Dropout uncertainty (std correlation with error > 0.5)
- [ ] Set OOD threshold at 95th percentile
- [ ] Test on synthetic OOD (different data distribution)

### Phase 2 (LSTM + TUM-VI)
- [ ] Implement conformal prediction (post-hoc)
- [ ] Add Mahalanobis distance (combine with MC std)
- [ ] Implement soft fallback in hybrid_eskf.py
- [ ] Create temperature-shift OOD validation
- [ ] Measure AUROC on real data domain shift

### Phase 3 (Optional: Foundation Model)
- [ ] Evaluate TartanIMU (inherits pre-training robustness)
- [ ] Apply conformal prediction post-hoc
- [ ] Benchmark vs. Phase 2 approaches

---

## Common Pitfalls (2025-2026)

❌ **Too-low dropout** (0.05) → Overconfident uncertainty
✓ **Optimal range** (0.15-0.25) → Balanced uncertainty

❌ **Hard switching** → Transients in hybrid systems
✓ **Soft blending** → Smooth graceful fallback

❌ **Ignoring calibration** → MC Dropout variance ≠ true prediction error
✓ **Post-hoc calibration** → ECE < 0.1

❌ **No IMU-specific validation** → May fail on thermal drift
✓ **Synthetic OOD splits** → Measure AUROC on temperature/vibration shifts

---

## Key Papers (2025-2026)

**Must Read (Phase 1-2):**
- [Rate-In: Adaptive Dropout Rates (CVPR 2025)](https://openaccess.thecvf.com/content/CVPR2025/papers/Zeevi_Rate-In_Information-Driven_Adaptive_Dropout_Rates_for_Improved_Inference-Time_Uncertainty_Estimation_CVPR_2025_paper.pdf)
- [Conformal Prediction with NN Regression (July 2025)](https://arxiv.org/abs/2507.20272)
- [Mahalanobis++ (2025)](https://arxiv.org/html/2505.18032v1)

**Nice to Have (Phase 2-3):**
- [SNGP (TensorFlow)](https://www.tensorflow.org/tutorials/understanding/sngp)
- [iPINNER: Physics + EnKF (May 2025)](https://hf.co/papers/2506.00731)
- [Learnable Conformal Abstention (Feb 2025)](https://hf.co/papers/2502.06884)

---

## Glossary

- **MC Dropout**: Multiple forward passes with dropout enabled for stochastic uncertainty
- **SNGP**: Spectral-Normalized Gaussian Process; distance-aware, single-pass UQ
- **Conformal Prediction**: Distribution-free UQ with coverage guarantees
- **OOD**: Out-of-Distribution; data far from training distribution
- **Soft fallback**: Gradual trust degradation based on uncertainty
- **Hard switching**: Binary switch between ML and physics model

---

**Last Updated**: 2026-02-07
**For questions**: See `docs/OOD_DETECTION_RESEARCH.md` (full deep dive)
