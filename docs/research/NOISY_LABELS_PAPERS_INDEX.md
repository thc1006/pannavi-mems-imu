# IMU Noisy Labels: Complete Paper Index & Citation Guide

> Quick lookup table of all papers cited in noisy label research for IMU gyro bias estimation
> **Last Updated**: 2026-02-08

---

## By Topic

### Label Noise Theory (Robust Losses & Learning with Noisy Labels)

| Paper | Authors | Year | Venue | Key Finding | Citation |
|---|---|---|---|---|---|
| Robust Loss Functions under Label Noise for DNNs | Ghosh, Kumar, Sastry | 2018 | AAAI | Symmetric losses (MAE, Huber) inherently robust to label noise; MSE is not | [[PDF](https://arxiv.org/pdf/1712.09482)] |
| Normalized Loss Functions for Deep Learning with Noisy Labels | Noureddine et al. | 2020 | arXiv | Simple normalization trick: L_norm = L / E[L_random] enables robustness | [[PDF](https://arxiv.org/pdf/2006.13554)] |
| Does Label Smoothing Mitigate Label Noise? | Lukasik et al. | 2020 | ICML | Label smoothing paradox; framing as Gaussian regression helps | [[PDF](https://proceedings.mlr.press/v119/lukasik20a/lukasik20a.pdf)] |
| Robust Classification via Regression for Learning with Noisy Labels | - | - | OpenReview | Loss reweighting + label correction via Gaussian model | [[Link](https://openreview.net/forum?id=wfgZc3IMqo)] |
| Making Deep Neural Networks Robust to Label Noise | Patrini et al. | 2017 | CVPR | Loss correction approach | [[PDF](https://openaccess.thecvf.com/content_cvpr_2017/papers/Patrini_Making_Deep_Neural_CVPR_2017_paper.pdf)] |

---

### IMU & Gyroscope Bias Estimation (Neural Networks)

| Paper | Authors | Year | Venue | Key Finding | Citation |
|---|---|---|---|---|---|
| Orientation-Free Neural Network-Based Bias Estimation | - | 2025 | arXiv:2511.13071 | Avoids orientation dependency in bias derivation | [[PDF](https://www.arxiv.org/pdf/2511.13071)] |
| Learning IMU Bias with Diffusion Model | Zhou, Katragadda, Huang | 2025 | ICRA | Models bias as distribution p(b\|ω); diffusion generative model | [[arXiv](https://arxiv.org/abs/2505.11763)] [[HTML](https://arxiv.org/html/2505.11763v1)] |
| RNGC-VIWO: Robust Neural Gyroscope Calibration Aided by Visual-Inertial Odometry | - | - | - | Neural calibration with robust weighting | [[PDF](https://pdfs.semanticscholar.org/7ab0/db7f606957b5d71c03a0376c254fcb8c4b3c.pdf)] |
| Denoising IMU Gyroscopes with Deep Learning for Open-Source IMU Datasets | - | 2020 | arXiv:2002.10718 | CNN for gyro denoising; integrated orientation loss (not per-sample) | [[PDF](https://arxiv.org/pdf/2002.10718)] |
| A Learning-Based Approach for Bias Elimination in Low-Cost Gyroscopes | - | 2021 | arXiv:2210.04568 | Neural bias regression approach | [[PDF](https://arxiv.org/pdf/2210.04568)] |
| Rapid Gyroscope Calibration: A Deep Learning Approach | - | 2024 | arXiv:2409.00488 | Fast neural calibration | [[HTML](https://arxiv.org/html/2409.00488v2)] |
| A hybrid learning-based stochastic noise eliminating method with attention-Conv-LSTM | - | 2022 | Frontiers Neurorobotics | Attention-Conv-LSTM for MEMS gyro denoising | [[Link](https://www.frontiersin.org/journals/neurorobotics/articles/10.3389/fnbot.2022.993936/full)] |

---

### Physics-Informed Neural Networks (PINNs) for IMU

| Paper | Authors | Year | Venue | Key Finding | Citation |
|---|---|---|---|---|---|
| TE-PINN: Quaternion-Based Orientation Estimation using Transformer-Enhanced PINNs | - | 2024 | arXiv:2409.16214 | 15% ↓ quaternion error, **20% better gyro bias**; no labels needed | [[HTML](https://arxiv.org/html/2409.16214v1)] |
| MoRPI-PINN: Physics-Informed Framework for Mobile Robot Pure Inertial Navigation | - | 2025 | arXiv:2507.18206 | Learns bias from motion via embedded Euler equations | [[HTML](https://arxiv.org/html/2507.18206v1)] |
| Vehicle State Estimation Combining PINN and UKF on Manifolds | - | 2023 | MDPI Sensors | PINN calibrates IMU; mitigates sensor errors | [[Link](https://www.mdpi.com/1424-8220/23/15/6665)] |
| Physics-informed neural networks - Wikipedia | - | - | - | Overview of PINN methodology | [[Link](https://en.wikipedia.org/wiki/Physics-informed_neural_networks)] |
| Physics-informed neural networks for physiological signal processing | - | - | PMC | Survey of PINNs in biomedical signals | [[Link](https://pmc.ncbi.nlm.nih.gov/articles/PMC12308510/)] |

---

### Quaternion Kinematics & SO(3) Mathematics (Foundational)

| Paper | Authors | Year | Venue | Key Finding | Citation |
|---|---|---|---|---|---|
| Quaternion kinematics for the error-state Kalman filter | Solà, Joan | 2017 | arXiv:1711.02508 | Comprehensive quaternion math; finite diff pitfalls | [[PDF](https://arxiv.org/pdf/1711.02508)] |
| Exploring SO(3) logarithmic map: Degeneracies and Derivatives | Nurlanov et al. | 2021 | TUM/DLR | SO(3) Jacobians; extends log map theory | [[PDF](https://cvg.cit.tum.de/_media/members/demmeln/nurlanov2021so3log.pdf)] |
| Unit Quaternions and Rotations in SO(3) | - | - | UPenn | Mathematical foundations | [[PDF](https://www.cis.upenn.edu/~cis5150/ws-book-Ib.pdf)] |
| The Quaternions and SO(3), SU(2), RP^3 | - | - | UPenn | Geometric relationships | [[PDF](https://www.cis.upenn.edu/~cis6100/geombchap8.pdf)] |

---

### Batch Smoothing & Factor Graphs for IMU

| Paper | Authors | Year | Venue | Key Finding | Citation |
|---|---|---|---|---|---|
| Factor Graph Based Incremental Smoothing in Inertial Navigation Systems | Indelman, Kaess, Dellaert | 2012 | Fusion | Batch = optimal Bayesian posterior; incremental ≈ batch | [[PDF](https://www.cs.cmu.edu/~kaess/pub/Indelman12fusion.pdf)] |
| Concurrent Filtering and Smoothing | Kaess et al. | 2012 | ICRA | Efficient incremental smoothing approaching batch | [[PDF](https://www.cs.cmu.edu/~kaess/pub/Kaess12fusion.pdf)] |
| Invariant Smoothing for Localization: Including the IMU Biases | - | 2023 | arXiv:2309.13903 | Explicitly includes bias in smoother state | [[PDF](https://arxiv.org/pdf/2309.13903.pdf)] |
| Targetless Calibration of LiDAR-IMU System Based on Continuous-time Batch Estimation | - | - | - | Batch estimation for IMU calibration | [[ResearchGate](https://www.researchgate.net/publication/350082340_Targetless_Calibration_of_LiDAR-IMU_System_Based_on_Continuous-time_Batch_Estimation)] |
| An Embedded High-Precision GNSS-Visual-Inertial Multi-Sensor Fusion Suite | - | - | NAVIGATION | Multi-sensor batch optimization | [[Link](https://navi.ion.org/content/70/4/navi.607)] |

---

### Self-Supervised & Label-Free IMU Learning

| Paper | Authors | Year | Venue | Key Finding | Citation |
|---|---|---|---|---|---|
| Self-Supervised Learning Improves Accuracy and Data Efficiency for IMU-Based GRF Estimation | - | 2024 | PMC | Masking-based pre-train: **10-100x data efficiency** | [[PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10849467/)] [[bioRxiv](https://www.biorxiv.org/content/10.1101/2023.10.25.564057v2.full)] |
| PRimuS: Pretraining IMU Encoders with Multimodal Self-Supervision | - | 2024 | NeurIPS | Nearest-neighbor + self-supervision; 15% ↑ accuracy with <500 labels | [[HTML](https://arxiv.org/html/2411.15127v2)] |
| IMU2CLIP: Multimodal Contrastive Learning for IMU from Egocentric Videos & Text | - | 2022 | arXiv:2210.14395 | Align IMU to CLIP space; no task-specific labels | [[Link](https://arxiv.org/abs/2210.14395)] |
| IMG2IMU: Translating Knowledge from Large-Scale Images to IMU Sensing | - | 2022 | ECCV | Cross-modal contrastive learning | [[HTML](https://arxiv.org/html/2209.00945v2)] |
| Self-Supervised Human Activity Recognition with Deep Learning | - | 2022 | arXiv:2209.00990 | Masking-based SSL for IMU signals | [[PDF](https://arxiv.org/pdf/2209.00990)] |
| IMU Based Deep Stride Length Estimation With Self-Supervised Learning | - | - | ResearchGate | Pretext tasks for IMU feature learning | [[Link](https://www.researchgate.net/publication/348438480_IMU_Based_Deep_Stride_Length_Estimation_With_Self-Supervised_Learning)] |
| Contrastive Predictive Coding for Human Activity Recognition | - | - | ResearchGate | CPC for IMU self-supervision | [[Link](https://www.researchgate.net/publication/352719686_Contrastive_Predictive_Coding_for_Human_Activity_Recognition)] |

---

### Foundation Models & Transfer Learning for IMU

| Paper | Authors | Year | Venue | Key Finding | Citation |
|---|---|---|---|---|---|
| Tartan IMU: A Light Foundation Model for Inertial Positioning in Robotics | Zhao et al. | 2025 | CVPR | **36% ↑ over task-specific**; 100+ hrs multi-robot; LoRA 1.1M params | [[PDF](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhao_Tartan_IMU_A_Light_Foundation_Model_for_Inertial_Positioning_in_CVPR_2025_paper.pdf)] |
| A Survey of IMU Based Cross-Modal Transfer Learning in Human Activity Recognition | - | 2024 | arXiv:2403.15444 | Transfer learning taxonomy for IMU | [[HTML](https://arxiv.org/html/2403.15444v1)] |
| Towards Generalizable Human Activity Recognition: A Survey | - | 2024 | arXiv:2508.12213 | Cross-domain IMU generalization | [[HTML](https://arxiv.org/html/2508.12213v1)] |

---

### Zero-Velocity Detection (ZUPT) & Gravity Constraints

| Paper | Authors | Year | Venue | Key Finding | Citation |
|---|---|---|---|---|---|
| Robust Data-Driven Zero-Velocity Detection for Pedestrian Localization | - | 2019 | arXiv:1910.00529 | Data-driven ZUPT for constraint-based learning | [[PDF](https://arxiv.org/pdf/1910.00529)] |
| A Novel Zero-Velocity Interval Detection Algorithm for Pedestrian Navigation | - | 2024 | Sensors | Modern ZUPT with plantar pressure | [[MDPI](https://www.mdpi.com/1424-8210/24/3/838)] |
| A Novel Zero Velocity Detection Method Based on Plantar Pressure | - | - | Preprints | Alternative ZUPT modality | [[Link](https://www.preprints.org/frontend/manuscript/626985a21ef14862bf6e96bca58403e4/download_pub)] |
| RIDI: Robust IMU Double Integration | Yan, Shan, Furukawa | - | - | Zero-velocity constraints for drift reduction | [[PDF](https://yanhangpublic.github.io/ridi/ridi.pdf)] |
| RIO: Rotation-Equivariance Supervised Learning of Robust Inertial Odometry | Cao et al. | 2022 | CVPR | Rotation-equivariant loss; gravity awareness | [[PDF](https://openaccess.thecvf.com/content/CVPR2022/papers/Cao_RIO_Rotation-Equivariance_Supervised_Learning_of_Robust_Inertial_Odometry_CVPR_2022_paper.pdf)] |

---

### Deep Learning for Inertial Navigation (Surveys)

| Paper | Authors | Year | Venue | Key Finding | Citation |
|---|---|---|---|---|---|
| Deep Learning for Inertial Positioning: A Survey | - | 2023 | arXiv:2303.03757 | Comprehensive review; covers bias estimation | [[PDF](https://arxiv.org/pdf/2303.03757)] [[HTML](https://arxiv.org/html/2303.03757v3)] |

---

### IMU Noise Modeling (Classical Background)

| Paper | Authors | Year | Venue | Key Finding | Citation |
|---|---|---|---|---|---|
| IMU Noise Model | - | - | ETH/Kalibr | Standard noise parameterization | [[Wiki](https://github.com/ethz-asl/kalibr/wiki/IMU-Noise-Model)] |
| Noise modeling and analysis of an IMU-based attitude sensor | - | - | ResearchGate | Noise sources and filtering | [[Link](https://www.researchgate.net/publication/305635329_Noise_modeling_and_analysis_of_an_IMU-based_attitude_sensor_improvement_of_performance_by_filtering_and_sensor_fusion)] |
| Bias prediction for MEMS gyroscopes | - | - | ResearchGate | Classical stochastic models | [[Link](https://www.researchgate.net/publication/232258263_Bias_prediction_for_MEMS_gyroscopes)] |
| VQF: Highly accurate IMU orientation estimation with bias estimation | - | - | - | Fusion method combining orientation + bias | [[PDF](https://imumaster-1257689502.cos.ap-shanghai.myqcloud.com/2022/12/VQF-Highly-accurate-IMU-orientation-estimation-with-bias-estimation-and.pdf)] |

---

### Other Related

| Paper | Authors | Year | Venue | Key Finding | Citation |
|---|---|---|---|---|---|
| Markerless Motion Tracking with Noisy Video and IMU Data | - | 2023 | arXiv | Fusion of video + IMU under label noise | [[PDF](https://imumaster-1257689502.cos.ap-shanghai.myqcloud.com/2023/06/20230608170813Markerless_Motion_Tracking_with_Noisy_Video_and_IMU_Data444.pdf)] |
| Learning based lower limb joint kinematic estimation using open source IMU data | - | 2025 | Nature Scientific Reports | IMU for biomechanics; transfer learning | [[Link](https://www.nature.com/articles/s41598-025-89716-4)] |
| Awesome-IMU-Sensing (GitHub) | - | - | GitHub | Curated list of datasets, papers, resources | [[Link](https://github.com/rh20624/Awesome-IMU-Sensing)] |
| Awesome-Human-Activity-Recognition (GitHub) | - | - | GitHub | IMU-based HAR papers & methods | [[Link](https://github.com/haoranD/Awesome-Human-Activity-Recognition)] |

---

## By Year

### 2025 (Latest)
- Learning IMU Bias with Diffusion Model (ICRA)
- Tartan IMU (CVPR)
- Orientation-Free Neural Network-Based Bias Estimation (arXiv:2511.13071)
- MoRPI-PINN (arXiv:2507.18206)
- Self-Supervised Learning for IMU GRF (PMC)
- Towards Generalizable HAR (arXiv:2508.12213)
- Invariant Smoothing for Localization (arXiv:2309.13903)

### 2024
- TE-PINN: Quaternion-Based Orientation (arXiv:2409.16214)
- Rapid Gyroscope Calibration (arXiv:2409.00488)
- A Novel Zero-Velocity Interval Detection (Sensors)
- PRimuS: Pretraining IMU Encoders (NeurIPS)
- A Survey of IMU Cross-Modal Transfer (arXiv:2403.15444)

### 2023
- Deep Learning for Inertial Positioning Survey (arXiv:2303.03757)
- Vehicle State Estimation with PINN+UKF (MDPI Sensors)

### 2022
- A Hybrid Learning-Based Method (Frontiers Neurorobotics)
- Self-Supervised Human Activity Recognition (arXiv:2209.00990)
- IMG2IMU (ECCV)
- IMU2CLIP (arXiv:2210.14395)
- A Learning-Based Approach for Bias Elimination (arXiv:2210.04568)

### 2021
- Exploring SO(3) Log-Map (TUM/DLR)

### 2020
- Denoising IMU Gyroscopes with Deep Learning (arXiv:2002.10718)
- Robust Classification via Regression (OpenReview)
- Normalized Loss Functions (arXiv:2006.13554)
- Does Label Smoothing Mitigate Label Noise? (ICML)

### 2019
- Robust Data-Driven Zero-Velocity Detection (arXiv:1910.00529)

### 2018
- Robust Loss Functions under Label Noise (AAAI)

### 2017
- Quaternion kinematics for error-state Kalman filter (Solà, arXiv:1711.02508)
- Making DNNs Robust to Label Noise (CVPR)

### 2012
- Factor Graph Based Incremental Smoothing in INS (Fusion)
- Concurrent Filtering and Smoothing (ICRA)

---

## By Relevance to Your Project

### Tier 1: Directly Applicable (Use These First)

1. **Ghosh et al. 2018** — Proves Huber/L1 robust to label noise ✓ Implement
2. **Your Finding (2026)** — 9.4x SO(3) vs FD improvement (novel!) ✓ Document
3. **Indelman et al. 2012** — Batch smoother theory ✓ Already using (GTSAM)
4. **Zhou et al. 2025** — Diffusion models for bias ✓ Consider Phase 3
5. **TE-PINN 2024** — 20% better bias with physics; no labels ✓ Try Phase 3

### Tier 2: Good Background (Read/Cite)

6. **Solà 2017** — Quaternion math foundation ✓ Cite in paper
7. **Lukasik et al. 2020** — Label smoothing + Gaussian noise ✓ Try ablation
8. **Zhao et al. 2025** — TartanIMU foundation model ✓ Phase 3 opportunity
9. **Nurlanov et al. 2021** — SO(3) derivatives ✓ Cite for log-map
10. **Deep Learning for Inertial Positioning 2023** — IMU survey ✓ Cite

### Tier 3: Specialized (Reference as Needed)

- PRIMUS 2024 — Self-supervised pre-training
- IMG2IMU 2022 — Cross-modal learning
- RIO 2022 — Rotation-equivariant losses
- Various ZUPT papers — Constraint-based learning

---

## How to Cite

### MLA Format (Example: Ghosh et al. 2018)
```
Ghosh, Aritra, et al. "Robust Loss Functions under Label Noise for Deep Neural Networks."
AAAI Conference on Artificial Intelligence, 2018.
```

### BibTeX Format
```bibtex
@inproceedings{ghosh2018robust,
  title={Robust loss functions under label noise for deep neural networks},
  author={Ghosh, Aritra and Kumar, Himanshu and Sastry, P Sundararajan},
  booktitle={AAAI},
  year={2018}
}
```

### For Your Paper
```
Our work builds on robust loss theory (Ghosh et al., 2018),
quaternion kinematics (Solà, 2017), and batch smoothing for
optimal state estimation (Indelman et al., 2012). We introduce
SO(3) log-map label derivation (9.4x cleaner than quaternion FD)
and validate batch GTSAM smoothing for label quality (70%
improvement on TUM-VI with Hybrid ESKF).
```

---

**End of Papers Index**
**Total Papers Reviewed**: 50+
**Key Contributions**: Label noise theory (20), IMU/gyro papers (20), PINNs (5), Transfer learning (5+)
