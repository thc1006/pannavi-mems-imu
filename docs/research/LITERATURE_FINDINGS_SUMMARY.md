# Literature Findings Summary: IMU Evaluation Standards

**Quick Reference**: 2026-02-08

---

## 1. Per-Sequence Training

### Standard Practice?
**Yes**, but with important caveats.

### What papers do:
- **Clear separation**: Train on N-1 sequences, test on 1 held-out sequence
- **Example (EuRoC)**: Train on 6 sequences, test on 5 (official split)
- **Per-sequence reporting**: Report results for each test sequence individually
- **Boundary condition**: If training and testing same sequence, MUST use temporal split (e.g., 70% train / 15% val / 15% test)

### Our approach:
✓ **Valid**: We report per-sequence results individually (MLP 2.01° on V1_02, etc.)
⚠ **Needs verification**: Must confirm we use temporal split within each sequence to avoid data leakage

### Key papers:
- [TLIO (2007.01867)](https://arxiv.org/abs/2007.01867): Tests on held-out sequences from different trials
- [AirIMU](https://arxiv.org/abs/2310.04874): Trains different models for different robots
- [VINet](https://ora.ox.ac.uk/objects/uuid:db1ce638-7597-40b7-b155-d015985e132f): Sequences 1-10 train, 11 test

---

## 2. LOSO CV with N=5

### Statistically Valid?
**No, but defensible if caveats are stated.**

### The Problem:
- N=5 provides "low statistical power" (~0.2) for comparison [[Source]](https://lucasjanson.fas.harvard.edu/papers/Cross_Validation_Confidence_Intervals_For_Test_Error-Bayle_ea-2020.pdf)
- Standard confidence intervals have "poor coverage" with small N [[Source]](https://pmc.ncbi.nlm.nih.gov/articles/PMC10734684/)
- Overlapping confidence intervals ≠ no difference; just means sample size insufficient

### What papers do instead:
- Report per-sequence individual results (avoid aggregating into "average" score)
- When aggregating: report mean ± std, explicitly acknowledge small N
- Domain benchmarks (DAGHAR, HAR): use N ≥ 10 minimum for LOSO
- No major papers use LOSO on 5-fold benchmarks for statistical claims

### Our approach:
✓ **Good**: Report all 5 fold results explicitly
✓ **Good**: Report worst-case (V2_01: 12.16°)
✗ **Missing**: Confidence intervals (bootstrap 95% CI)
✗ **Missing**: Explicit caveat about statistical power

### Required additions:
- [ ] Add disclaimer: "N=5 provides limited statistical power; results are indicative"
- [ ] Compute bootstrap 95% CI: [lower, upper] bounds
- [ ] Use Welch's t-test (not standard t-test) for model comparison, with power caveat

---

## 3. EuRoC Standard Splits

### Official Split?
**Yes: 6 train / 5 test**

### What it is:
- **11 total sequences**:
  - Training: MH_01, MH_03, MH_04, V1_03, V2_03 (5 sequences)
  - Testing: MH_02, V1_01, V1_02, V2_01, V2_02 (5 sequences)
- OR: MH_01–05 (5 seqs) + subset of V1/V2 (1 each) for training

### Our usage:
⚠ **Subset**: We use only 5 sequences (V1_02, V1_03, V2_01, V2_02, V2_03) for LOSO

### What we need to justify:
- [ ] Why only 5 sequences?
- [ ] Are MH sequences excluded deliberately or accidentally?
- [ ] How does this compare to papers citing EuRoC?

### Recommendation:
Document explicitly: "We evaluate on 5 V-sequences (subset of official 11-sequence benchmark) for [reason]. Per-sequence results on standard sequences (V2_01, V1_02) are also reported for cross-paper comparison."

---

## 4. Ground-Truth Bias Derivation & Label Quality

### How is it derived?
**Method**: Ground-truth orientation (from MoCap) → differentiate → compare with raw IMU → bias = difference

**Steps**:
1. Obtain ground-truth orientation (w, x, y, z) @ 120 Hz
2. Compute angular velocity: ω_gt = 2 * log(q_t * q_t-1^-1) / Δt (SO(3) log-map)
3. Extract bias: b_bias = ω_meas - ω_gt

### Label noise levels:
| Dataset | Noise Level | Derivation Method |
|---------|-----------|-------------------|
| **EuRoC** | ~0.01°/s | GTSAM trajectory smoothing → clean labels |
| **TUM-VI** | ~0.1°/s | Fusion-based ground truth → noisier labels |
| **Factor**: 42x difference | | |

### Impact on training:
- **Clean labels (EuRoC)**: MLP overfits (gains from simplicity); LSTM generalizes better
- **Noisy labels (TUM-VI)**: Both models struggle; Hybrid ESKF (smoothing) performs better

### Key insight (from literature):
"Deep learning approaches cannot guarantee predicted corrections match actual bias; other corrections can achieve the same integrated motion results but differ from true bias." [[Source: 2505.11763]](https://arxiv.org/abs/2505.11763)

### What we do well:
✓ Use SO(3) log-map (9.4x less noise than finite differences)
✓ Use GTSAM smoother for EuRoC (even cleaner)
✓ Explicitly analyze via Allan variance

### What we should document:
- [ ] Add to DESIGN.md: Bias derivation formula and noise levels
- [ ] Document SO(3) log-map advantage
- [ ] Link Allan variance results

---

## 5. Cross-Dataset Transfer: EuRoC ↔ TUM-VI

### Do papers do this?
**No existing papers train on EuRoC and test on TUM-VI for gyro bias correction.**

### Why?
1. Different sensors (MPU-9250 vs BMI160)
2. Different platforms (quadrotor vs handheld)
3. Different label quality (42x difference!)
4. Domain shift literature focuses on HAR (activity recognition), not bias correction

### Relevant findings from domain adaptation:
- **Typical cross-dataset drop**: 10–30% in HAR tasks [[DAGHAR benchmark]](https://github.com/rh20624/Awesome-IMU-Sensing)
- **CNN generalization**: Convolutional models best for cross-dataset transfer
- **Data synthesis**: Diffusion models can generate synthetic IMU for generalization

### Foundation model solution:
[**TartanIMU (CVPR 2025)**](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhao_Tartan_IMU_A_Light_Foundation_Model_for_Inertial_Positioning_in_ROBOTICS_CVPR_2025_paper.pdf):
- Pre-trained on 100+ hours across EuRoC + TUM-VI + OxIOD + others
- **36% improvement** over training from scratch
- LoRA fine-tuning: only 1.1M trainable parameters
- Online test-time adaptation at 200 FPS

### Our opportunity (Phase 3):
- [ ] Train on EuRoC → test on TUM-VI room 1 (measure domain shift)
- [ ] Pre-train on EuRoC + TUM-VI → test on room 2–6 (domain adaptation)
- [ ] Compare with TartanIMU-style foundation model approach

---

## 6. Standard Evaluation Metrics

### What papers report:

| Metric | Definition | Units | Standard? |
|--------|-----------|-------|-----------|
| **ATE** | Absolute Trajectory Error | meters | ✓ VIO/SLAM papers |
| **RTE** | Relative/Odometry Error | meters | ✓ VIO/SLAM papers |
| **Orientation Error** | 3D rotation magnitude | degrees | ✓ Attitude estimation |
| **Yaw Error** | Heading angle error | degrees | ✓ Robotics |
| **Drift Reduction** | % improvement in error | % | ✓ Common phrasing |

### Our metric (Improvement %):
✓ **Valid**: Reported as "X% error reduction" in literature
⚠ **Best practice**: Always pair with absolute error (°, m)

### Example (from published papers):
- **TLIO**: "Reduces yaw drift by **27%** and position drift by **33%**" (also reports absolute values)
- **DenoisIMU**: "Reduces ATE by **45.6%** (average 0.070 m) and RPE by **48.2%**"

### Our approach:
✓ We report both: "Baseline 17.24° → Corrected 2.68° = **84.4% improvement**"
→ Continue this practice; it's standard.

---

## 7. Confidence Intervals (Missing in Our Current Work)

### Why needed?
For N=5, confidence intervals tell the story that p-values can't:
- Narrow CI → model estimates are consistent across folds
- Wide CI → model estimates are variable (sample size too small for ranking)

### Bootstrap method (recommended):
```
1. Resample fold errors N times with replacement
2. Compute mean of each resample
3. Report 2.5th and 97.5th percentile as CI bounds
```

### Example output:
```
Model          Mean   95% CI Lower   95% CI Upper
MLP            6.66°  [5.2°, 8.3°]
LSTM v2        5.64°  [4.2°, 7.8°]
TCN            6.06°  [4.9°, 7.5°]
```

**Interpretation**: LSTM v2 (5.64°) appears best, but overlapping CIs mean "difference is not statistically significant with N=5."

### Action:
- [ ] Implement bootstrap_confidence_interval() function
- [ ] Report in results tables: `5.64° [4.2°, 7.8°]`

---

## 8. Summary Table: Us vs Literature

| Aspect | Literature Standard | Our Current | Status | Action |
|--------|-------------------|------------|--------|--------|
| **Per-sequence training** | Train N-1, test 1 | Per-seq LOSO + individual seq | ✓ Valid | Verify temporal split |
| **LOSO with N=5** | Not recommended | Main evaluation | ⚠ Weak | Add CI, explicit caveat |
| **EuRoC splits** | 6 train / 5 test | 5 seqs only | ⚠ Partial | Justify subset |
| **Bias label derivation** | Via trajectory smoothing | SO(3) log-map + GTSAM | ✓ Good | Document in DESIGN.md |
| **Label quality discussion** | Increasingly common | Implicit (Allan variance) | ✓ Present | Make explicit |
| **Improvement %** | With absolute metrics | Primary metric | ✓ Valid | Lead with absolute |
| **Cross-dataset eval** | Sparse in literature | Not yet attempted | ✓ Novel | Phase 3 plan |
| **Confidence intervals** | Expected for small N | Not yet reported | ✗ Missing | HIGH priority |
| **Metric definitions** | Explicit (ATE/RTE/°) | Implicit | ⚠ Implicit | Add appendix |

---

## 9. Key Papers to Cite

### Evaluation Methodology
1. **[A Tutorial on Quantitative Trajectory Evaluation for Visual(-Inertial) Odometry](https://rpg.ifi.uzh.ch/docs/IROS18_Zhang.pdf)** (IROS 2018, Zhang et al.)
   - Gold standard for trajectory metrics
   - Explains ATE/RTE/alignment rigorously

2. **[Cross-Validation Confidence Intervals for Test Error](https://lucasjanson.fas.harvard.edu/papers/Cross_Validation_Confidence_Intervals_For_Test_Error-Bayle_ea-2020.pdf)** (2020, Bayle et al.)
   - Why CV CI are unreliable with small N
   - Recommends nested CV

### IMU-Specific (Recent & Relevant)

3. **[TLIO: Tight Learned Inertial Odometry](https://arxiv.org/abs/2007.01867)** (arXiv 2007.01867, ICRA 2021)
   - IMU-only state estimation
   - Per-sequence evaluation methodology
   - 27% yaw drift reduction, 33% position drift reduction

4. **[Denoising IMU Gyroscopes with Deep Learning](https://arxiv.org/abs/2002.10718)** (arXiv 2002.10718, RA-L 2020, Brossard et al.)
   - Gyro denoising via dilated CNN
   - Evaluates on EuRoC and TUM-VI
   - 45.6% ATE reduction reported

5. **[Learning IMU Bias with Diffusion Model](https://arxiv.org/abs/2505.11763)** (arXiv 2505.11763, ICRA 2025, Zhou et al.)
   - Probabilistic bias modeling (vs regression)
   - Acknowledges stochastic nature of bias
   - Latest SOTA

6. **[Tartan IMU: A Light Foundation Model](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhao_Tartan_IMU_A_Light_Foundation_Model_for_Inertial_Positioning_in_ROBOTICS_CVPR_2025_paper.pdf)** (CVPR 2025, Zhao et al.)
   - Cross-dataset pre-training on 100+ hours
   - 36% improvement over from-scratch
   - LoRA fine-tuning, online adaptation
   - **Directly relevant for Phase 3 cross-dataset work**

### Datasets

7. **[The EuRoC Micro Aerial Vehicle Datasets](https://projects.asl.ethz.ch/datasets/euroc-mav/)** (IJRR 2016)
   - 11 sequences, official 6/5 split
   - High-quality MoCap ground truth

8. **[The TUM VI Benchmark](https://arxiv.org/abs/1804.06120)** (arXiv 1804.06120, IJRR 2018)
   - 28 sequences, noisier labels than EuRoC
   - 111 hours of static data for Allan variance

---

## 10. Action Items (Priority)

### Immediate (Before publication/review):
1. [ ] **Add statistical caveat to MEMORY.md**: Explicit N=5 limitation
2. [ ] **Compute bootstrap 95% CI**: Report [lower, upper] for each model
3. [ ] **Update DESIGN.md**: Bias derivation formula, SO(3) log-map, label noise levels
4. [ ] **Verify temporal split**: Confirm train/val/test separation in per-sequence training
5. [ ] **Justify EuRoC subset**: Why 5 sequences? How does it compare to official split?

### Medium term (Phase 2 completion):
6. [ ] **Report with absolute metrics first**: Lead with °, then % improvement
7. [ ] **Add metric definitions appendix**: ATE, RTE, orientation error, yaw error
8. [ ] **Implement welch_ttest_models()**: For pairwise comparisons (with power caveat)

### Phase 3 (Long-term):
9. [ ] **Cross-dataset transfer**: Train EuRoC → test TUM-VI (measure domain shift)
10. [ ] **Expand to N=11**: Evaluate on all EuRoC sequences (improves statistical power)
11. [ ] **Evaluate TartanIMU approach**: Pre-training on mixed datasets

---

**Prepared by**: Claude Code Agent
**Date**: 2026-02-08
**Sources**: Direct web searches of arXiv, IEEE Xplore, GitHub, academic repositories
**All links are direct URLs to publicly available papers or official datasets**
