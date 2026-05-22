# EuRoC MAV Research Summary (2026)

This directory contains comprehensive research on using the EuRoC MAV dataset for IMU bias estimation and calibration, based on the latest 2025-2026 publications and best practices.

## Documents in This Collection

### 1. **EUROC_BEST_PRACTICES.md** (Comprehensive Reference)
- **Purpose**: Detailed technical reference on all aspects of EuRoC
- **Audience**: Researchers implementing EuRoC for supervised bias learning
- **Contents**:
  - Ground truth bias quality and noise levels
  - IMU-body extrinsic (T_BS) analysis
  - Quaternion interpolation (SLERP vs linear)
  - Known problematic sequences (V1_01, MH_04, MH_05)
  - Cross-dataset training (EuRoC + TUM-VI)
  - Recent ML papers (IPNet, TartanIMU, NGC-Net)
  - Practical recommendations for your project
  - Download links and extraction procedures

### 2. **EUROC_QUICK_REFERENCE.md** (Fast Lookup)
- **Purpose**: Quick answers to 12 common questions
- **Audience**: Developers implementing EuRoC data loading
- **Contents**:
  - Q&A format for rapid reference
  - Decision trees (which sequences to use)
  - Code snippets (SLERP interpolation, bias extraction)
  - Checklist before publishing results
  - Performance expectations on single vs cross-dataset training

### 3. **examples/euroc_data_loading.py** (Functional Reference)
- **Purpose**: Production-ready code for EuRoC data loading
- **Audience**: Practitioners integrating EuRoC into pipelines
- **Features**:
  - `EuRoCDataLoader` class with all best practices
  - Proper quaternion interpolation (SLERP) to IMU rate
  - Timestamp alignment validation
  - Bias label extraction
  - Sequence health checks (warns about problematic sequences)
  - Example workflow demonstrating full pipeline

---

## Key Findings at a Glance

### Ground Truth Quality ⚠️
- EuRoC biases are **not** raw ground truth, but **estimated via batch optimization** (GTSAM + Vicon/Leica)
- **Uncertainty**: ±0.001–0.01 rad/s gyroscope, ±0.01–0.05 m/s² accelerometer (from Vicon sensor noise)
- **Good sequences**: V1_02_medium, V1_03_difficult (full 6-DoF Vicon)
- **Problematic**: V1_01_easy (orientation needs recomputation), MH_04/MH_05 (exposure + position-only)

### IMU-Body Transform ✓
- **Effectively identity**: EuRoC defines body frame ≈ IMU frame
- **No extrinsic calibration needed** for bias estimation
- ADIS16448 factory-aligned to drone body axes

### Interpolation Strategy
- **Quaternions**: Use **SLERP** (scipy.spatial.transform.Slerp) → error < 0.1° at 200 Hz
- **Position/velocity**: Linear interpolation sufficient
- **Timestamps**: Always use timestamps, not frame indices; watch for clock drift

### Label Generation
- **vicon2gt** (standard): Batch optimization of full 15-DoF IMU state given Vicon poses
- **Iterative optimization** (IPNet approach): Refine biases using VIO estimates as priors
- **Treat biases as weak labels** (Huber loss, not MSE) due to inherent noise

### Cross-Dataset Generalization 🎯
- **Single-dataset (EuRoC only)**: Works well on EuRoC, 50% drop on real world
- **EuRoC + TUM-VI**: Improves cross-dataset performance by 46–48% (IPNet 2025)
- **Foundation models** (TartanIMU): Pre-trained on 100+ hrs, multiple platforms → generalizes better

### Recent Supervised Learning Papers (2025-2026)

| Paper | Method | Datasets | Key Result | Citation |
|-------|--------|----------|-----------|----------|
| **IPNet** (RAL 2025) | GRU + attention, non-recursive | EuRoC + TUM-VI + custom | 46% ATE improve, 48% RPE | arXiv:2503.12527 |
| **TartanIMU** (CVPR 2025) | Velocity prediction, online adaptation | 100+ hrs diverse | 36% ATE improvement, 200 FPS | CVPR 2025 |
| **NGC-Net** (2024) | TCN for gyro correction | Low-cost sensors | Robust to domain shift | RNGC-VIWO |
| **Rapid Gyro Calib** (arXiv Sept 2024) | CNN for stationary bias | 186.6 hrs, 4 brands | 89% calibration time reduction | arXiv:2409.00488 |

---

## Research Questions Answered

| Q | A | Reference |
|---|---|-----------|
| How reliable are EuRoC bias labels? | Moderate (~1–2% noise from Vicon); treat as weak labels | EUROC_BEST_PRACTICES.md § 1.2–1.4 |
| Is T_BS identity? | Yes, effectively. EuRoC body frame ≈ IMU frame. | EUROC_BEST_PRACTICES.md § 2 |
| SLERP vs linear interpolation? | SLERP for quaternions (error < 0.1°), linear for position. | EUROC_QUICK_REFERENCE.md Q3 |
| Which sequences to use? | V1_02, V1_03 (good). Avoid V1_01, MH_04, MH_05. | EUROC_BEST_PRACTICES.md § 4 |
| How to generate bias labels? | vicon2gt (standard) or iterative optimization (IPNet). | EUROC_BEST_PRACTICES.md § 6.1 |
| Cross-dataset training? | EuRoC + TUM-VI works; reduces overfitting. IPNet: 46% improvement. | EUROC_BEST_PRACTICES.md § 5 |
| Real-world generalization? | EuRoC alone: 50% drop. Foundation models better. | EUROC_BEST_PRACTICES.md § 8 |
| Download link 2026? | robotics.ethz.ch/~asl-datasets/ijrr_euroc_mav_dataset/ | EUROC_QUICK_REFERENCE.md Q9 |

---

## File Hierarchy

```
docs/
├── README_EUROC_RESEARCH.md          ← You are here
├── EUROC_BEST_PRACTICES.md           ← Full technical reference
├── EUROC_QUICK_REFERENCE.md          ← Fast Q&A lookup
└── ...

examples/
└── euroc_data_loading.py             ← Production-ready code

src/mems_ai_calibration/
└── (Your MLP/LSTM models here)

tests/
└── test_euroc_loader.py              ← (To be added)
```

---

## Usage Recommendations by User Type

### 👨‍💻 Developers: "I'm implementing EuRoC data loading"
1. Read: **EUROC_QUICK_REFERENCE.md** (Q1–Q5)
2. Copy: **examples/euroc_data_loading.py**
3. Integrate into your pipeline (validate timestamps, use SLERP)
4. Validate: Run example workflow; check alignment plots

### 📊 Researchers: "I'm training a bias estimation model"
1. Read: **EUROC_BEST_PRACTICES.md** (§ 1, 6, 7)
2. Understand: Ground truth quality, label generation, loss functions
3. Design: EuRoC V1_02/V1_03 + TUM-VI training split
4. Reference: Compare to IPNet (arXiv:2503.12527) baseline
5. Report: Checklist in EUROC_QUICK_REFERENCE.md § Q12

### 📚 PhD Students: "I want comprehensive background"
1. Start: **EUROC_BEST_PRACTICES.md** (read in full)
2. Deep dive: Sections 1–7 (GT quality, interpolation, recent work)
3. Code: **examples/euroc_data_loading.py** (understand implementation)
4. Papers: Follow citations in § 10 (vicon2gt, IPNet, TartanIMU)
5. Thesis: Write your own § 8 recommendations based on your specific problem

---

## Implementation Checklist

- [ ] **Understand EuRoC GT limitations**: Not ground truth, but batch-optimized estimates
- [ ] **Choose sequences carefully**: V1_02, V1_03 for training; V1_01, MH_04/05 only if re-optimized
- [ ] **Implement SLERP interpolation**: Use scipy.spatial.transform.Slerp for quaternions
- [ ] **Validate timestamps**: Check clock sync between IMU and GT (should be < 10 ms offset)
- [ ] **Generate bias labels**: Use vicon2gt or iterative optimization; treat as weak labels
- [ ] **Plan cross-dataset training**: Include TUM-VI from Phase 2 onwards
- [ ] **Report metrics**: MSE(bias), ATE, RPE-RMSE, cross-dataset performance
- [ ] **Cite baselines**: vicon2gt, IPNet (arXiv:2503.12527), TartanIMU (CVPR 2025)
- [ ] **Test on real world**: Expect 30–50% drop from EuRoC-only training

---

## Known Limitations & Future Work

### Current Limitations
1. **EuRoC biases are small**: Calibrated drones (0.005–0.02 rad/s) vs real low-cost (1–5 rad/s)
   - **Mitigation**: Use foundation models or synthetic bias augmentation
2. **Limited platform diversity**: Only quadrotor in EuRoC; TUM-VI is handheld
   - **Mitigation**: Add ground vehicle, legged robot data (Phase 3)
3. **No temperature drift in EuRoC**: All indoor, climate-controlled
   - **Mitigation**: Synthetic temperature variation, real outdoor testing
4. **No dynamic range imaging**: EuRoC has exposure inconsistencies
   - **Mitigation**: TUM-VI has photometric calibration; use for camera-IMU sync

### Future Research Directions
1. **Foundation models + LoRA** (TartanIMU approach): Pre-train on 100+ hrs, fine-tune for domain
2. **Test-time adaptation**: Continuously learn biases during deployment (TartanIMU feature)
3. **Uncertainty quantification**: Output bias + confidence, not just point estimate
4. **Neural ODEs on Lie groups**: Model continuous bias dynamics (RSS 2025 work)
5. **Self-supervised learning**: PINN losses without ground truth biases

---

## Citation Guide

If using this research for your project, cite:

### Dataset (Original)
```bibtex
@article{burri2016euroc,
  title={The EuRoC micro aerial vehicle datasets},
  author={Burri, Michael and Nikolic, Janosch and Gohl, Pascal and others},
  journal={The International Journal of Robotics Research},
  year={2016}
}
```

### Ground Truth Generation (vicon2gt)
```bibtex
@techreport{geneva2020vicon2gt,
  title={vicon2gt: Derivations and Analysis},
  author={Geneva, Patrick and Huang, Guoquan},
  institution={University of Delaware},
  year={2020}
}
```

### Recent Supervised Learning (IPNet, 2025)
```bibtex
@article{altawaitan2025imu,
  title={A Plug-and-Play Learning-based IMU Bias Factor for Robust VIO},
  author={Altawaitan, et al.},
  journal={IEEE Robotics and Automation Letters},
  year={2025}
}
```

### Foundation Model (TartanIMU, CVPR 2025)
```bibtex
@inproceedings{zhao2025tartanimu,
  title={Tartan IMU: A Light Foundation Model for Inertial Positioning in Robotics},
  author={Zhao, Shibo and Zhou, Sifan and Blanchard, Raphael and others},
  booktitle={IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year={2025}
}
```

---

## Contact & Questions

- **For EuRoC dataset issues**: [ETH ASL](https://projects.asl.ethz.ch/datasets/euroc-mav/)
- **For vicon2gt**: [GitHub rpng/vicon2gt](https://github.com/rpng/vicon2gt)
- **For IPNet paper**: Check arXiv:2503.12527
- **For TartanIMU**: [CVPR 2025 Papers](https://openaccess.thecvf.com/content/CVPR2025/)

---

**Document version**: 1.0
**Last updated**: 2026-02-07
**Status**: Comprehensive review of 2025-2026 EuRoC research completed
**Next review**: 2026-Q3 (check for ICCV 2026 submissions on IMU bias learning)
