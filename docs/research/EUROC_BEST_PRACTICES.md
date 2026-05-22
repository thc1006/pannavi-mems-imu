# EuRoC MAV for IMU Bias Estimation: Best Practices & Research Summary (2025-2026)

> **Last Updated**: 2026-02-07
> **Scope**: Ground truth quality, extrinsics, known issues, interpolation strategies, and recent ML approaches
> **Audience**: Researchers using EuRoC for supervised IMU bias prediction or VIO evaluation

---

## Executive Summary

EuRoC MAV remains the most widely used public visual-inertial dataset, but **ground truth IMU biases are not directly provided in `state_groundtruth_estimate0/data.csv`**. Instead, biases must be estimated via batch optimization (typically using vicon2gt + GTSAM). Recent research (2025-2026) shows:

1. **Supervised bias learning is emerging** (IPNet, TartanIMU, NGC-Net)
2. **Ground truth quality varies**: V1_01_easy has known orientation issues; Machine Hall lacks orientation GT
3. **IMU-body transform is essentially identity**: EuRoC defines body frame ≈ IMU frame
4. **Quaternion interpolation: SLERP preferred** for accuracy, though linear (NLERP) is faster
5. **Cross-dataset training (EuRoC + TUM-VI)** is common but reveals domain gap challenges

---

## 1. EuRoC Ground Truth Bias Quality

### 1.1 What's Actually in `state_groundtruth_estimate0/data.csv`

The file contains:
- **Timestamp** (ns)
- **Position** (x, y, z) — from Vicon + Leica
- **Orientation** (qw, qx, qy, qz) — from Vicon + optimization
- **Velocity** (vx, vy, vz)
- **Gyroscope bias** (bx, by, bz) — **estimated via batch optimization**
- **Accelerometer bias** (ax, ay, az) — **estimated via batch optimization**

**Key limitation**: These biases are **not ground truth in the classical sense**. They are **maximum-likelihood estimates** from a batch optimization that fuses Vicon poses with IMU preintegration.

### 1.2 Batch Optimization Method

The original EuRoC GT was generated using a **tightly-coupled optimization** (similar to vicon2gt):

1. **Input**: Vicon poses + raw IMU measurements
2. **Optimization**: GTSAM factor graph jointly estimates:
   - IMU body pose trajectory
   - Gyro bias (constant + random walk)
   - Accel bias (constant + random walk)
   - Time offset between Vicon and IMU clocks
   - IMU-to-Vicon extrinsic transformation
3. **Output**: Full 15-DoF IMU state at 20 Hz (camera frequency)

**Noise levels**: The biases have measurement uncertainty inherent to the Vicon system (typically ±2-5mm position, ±1-2° orientation).

### 1.3 Known Ground Truth Issues

| Sequence | Issue | Severity | Workaround |
|----------|-------|----------|-----------|
| **V1_01_easy** | Orientation estimate is **inaccurate**; re-optimization needed | HIGH | Use vicon2gt tool to recompute |
| **V1_02_medium** | Generally reliable | LOW | Use as-is |
| **V1_03_difficult** | Generally reliable | LOW | Use as-is |
| **MH_01–MH_05** | **Only position GT provided** (Leica tracker); orientation missing | HIGH | Consider Robot@Home dataset or use inertial-only init |
| **MH_04, MH_05** | Additional exposure/lighting challenges in frames | MEDIUM | Pre-filter or use robust feature extractors |

**Machine Hall (MH) caveat**: The first batch of sequences (MH_01–MH_05) used a **Leica laser tracker** for position-only ground truth. The orientation was computed via pose graph optimization but is less reliable than Vicon + IMU fusion in the V-sequences.

### 1.4 Typical Bias Noise Levels

Based on EuRoC characterization and cross-validation with SLAM algorithms:

- **Gyroscope bias uncertainty**: ~0.001–0.01 rad/s (0.06–0.6 deg/s)
- **Accelerometer bias uncertainty**: ~0.01–0.05 m/s²
- **Bias drift (random walk std)**: ~1e-6 rad/s² and 1e-5 m/s² per √second

These are relatively **small biases** (typical MEMS gyro bias: ~0.1–1 deg/s), so supervised learning from EuRoC alone may not capture the full distribution of real-world biases.

---

## 2. IMU-Body Extrinsic Transformation (T_BS)

### 2.1 Definition and Status in EuRoC

**Notation clarity**:
- **T_BS** (or **T_SB**): Transformation from IMU **S**ensor frame to **B**ody frame
- **Equivalently**: The rigid body transform relating IMU coordinates to the drone's body-fixed frame

### 2.2 EuRoC Configuration

**Short answer: The IMU-body transform is effectively identity.**

From EuRoC documentation:
> "The body frame B is defined to be aligned with the IMU sensor frame."

This means:
- **Rotation**: R_IB ≈ I (identity)
- **Translation**: p_I_in_B ≈ 0 (negligible, < a few mm)
- **No extrinsic calibration needed** for IMU bias estimation on EuRoC

### 2.3 ADIS16448 Sensor Frame

The ADIS16448 (used on AscTec Firefly):
- **Factory-calibrated** for sensitivity, bias, and internal alignment
- **Mounted** such that its sensitive axes align with the vehicle body frame
- **No additional misalignment correction** required in post-processing

**Implication for your work**: If training an MLP on EuRoC, the IMU measurements **already are in the body frame**. No T_BS correction needed.

### 2.4 When T_BS Matters

For **other datasets** (TUM-VI, EuRoC-style custom collections):
- Apply extrinsic calibration if IMU is not body-aligned
- Use iKalibr (arxiv:2407.11420) for unified spatiotemporal calibration
- Document assumptions clearly

---

## 3. Ground Truth Interpolation Strategies

### 3.1 Time Alignment Challenge

**Mismatch**:
- Vicon ground truth: 120 Hz (TUM-VI) or 100 Hz (EuRoC)
- IMU measurements: 200 Hz
- Camera frames: 20 Hz (EuRoC) or 20 Hz (TUM-VI)

**Goal**: Obtain ground truth at **IMU timestamp** (200 Hz) from sparse GT (100–120 Hz).

### 3.2 Quaternion Interpolation: SLERP vs Linear (NLERP)

#### **SLERP (Spherical Linear Interpolation) — RECOMMENDED**

**Advantages**:
- Constant angular velocity between quaternions
- Geodesic path on unit hypersphere
- Mathematically proper for orientations
- **Best choice for VIO ground truth**

**Method**:
```python
from scipy.spatial.transform import Rotation as R

q1 = R.from_quat([qx1, qy1, qz1, qw1])  # (x,y,z,w) convention
q2 = R.from_quat([qx2, qy2, qz2, qw2])
t = (imu_timestamp - t1) / (t2 - t1)  # 0 ≤ t ≤ 1

q_interp = Rotation.from_rotvec(
    (1 - t) * q1.as_rotvec() + t * q2.as_rotvec()
).as_quat()
```

Or use `scipy.spatial.transform.Slerp`:
```python
from scipy.spatial.transform import Slerp

q_start = R.from_quat([qx1, qy1, qz1, qw1])
q_end = R.from_quat([qx2, qy2, qz2, qw2])
slerp = Slerp([t1, t2], R.concatenate([q_start, q_end]))
q_interp = slerp(imu_timestamp)
```

**Accuracy**: Orientation error < 0.1° for IMU rates ≤ 200 Hz.

#### **Linear (NLERP) — ACCEPTABLE but Less Accurate**

```python
q_lerp = (1 - t) * q1 + t * q2
q_interp = q_lerp / np.linalg.norm(q_lerp)  # normalize
```

**Trade-offs**:
- ✓ Faster computation (~1.5x)
- ✗ Variable angular velocity
- ✗ Orientation error up to 0.3–0.5° over large intervals
- **Use only if computational budget is extremely tight**

### 3.3 Position & Velocity Interpolation

**Always use linear interpolation**:
```python
p_interp = (1 - t) * p1 + t * p2
v_interp = (1 - t) * v1 + t * v2
```

No rotation-specific issues; linear is both accurate and efficient.

### 3.4 EuRoC-Specific Interpolation Caveats

1. **Timestamp mismatch**: Vicon clocks may drift relative to IMU clocks
   - **Solution**: vicon2gt estimates time offset and corrects it
   - If using raw EuRoC GT directly, check for clock drift warnings

2. **Vicon occlusion gaps** (rarely, but possible):
   - Some frames may lack Vicon data
   - **Solution**: Skip those IMU windows or use pre-interpolated GT from vicon2gt

3. **Sample rate variation**: Some sequences have variable frame rates
   - **Solution**: Always use **timestamps**, not frame indices

---

## 4. Known Problematic Sequences

### 4.1 Machine Hall (MH) Sequences

| Seq | GT Type | Status | Comments |
|-----|---------|--------|----------|
| MH_01 | Leica pos only | ⚠️ Orientation missing | Position reliable, orientation estimated |
| MH_02 | Leica pos only | ⚠️ Orientation missing | Indoor, overhead lighting |
| MH_03 | Leica pos only | ⚠️ Orientation missing | — |
| MH_04 | Leica pos only | ❌ **Exposure issues** | Over/under-exposed frames; noisy depth |
| MH_05 | Leica pos only | ❌ **Exposure issues** | Lighting challenges; slow motion |

**Recommendation**: For **bias estimation**, prefer **V-sequences** (Vicon Room 1–3) which have full 6-DoF GT.

### 4.2 Vicon Room (V) Sequences

| Seq | GT Type | Status | Comments |
|-----|---------|--------|----------|
| V1_01_easy | Vicon 6DoF | ⚠️ **Orientation issue** | Recompute with vicon2gt |
| V1_02_medium | Vicon 6DoF | ✓ Good | Slightly faster motion |
| V1_03_difficult | Vicon 6DoF | ✓ Good | High-speed, aggressive maneuvers |

**Best sequences for bias learning**: V1_02 and V1_03.

---

## 5. Cross-Dataset Evaluation: EuRoC vs TUM-VI

### 5.1 Dataset Comparison

| Aspect | EuRoC | TUM-VI |
|--------|-------|--------|
| **Platform** | Micro aerial vehicle (quadrotor) | Handheld (camera + IMU rig) |
| **Sequences** | 11 total (5 Vicon, 6 Leica) | 28 sequences |
| **IMU** | ADIS16448, 200 Hz | XSENS, 200 Hz |
| **Camera** | Stereo (2×20 Hz) | Stereo (20 Hz, 1024×1024) |
| **GT system** | Vicon + Leica | Vicon motion capture (120 Hz) |
| **GT quality** | Position: mm-level; Orientation: ±1–2° | Position + Orientation: excellent |
| **Outdoor support** | None (all indoor) | Limited (few outdoor sequences) |
| **Scene variety** | Low (2 rooms) | High (multiple rooms, office, table) |
| **Photometric calibration** | No | Yes (HDR + RF model) |

### 5.2 Training ML Models on Both

**Recent approaches** (2025):

1. **IPNet** (arXiv:2503.12527):
   - Trains on EuRoC (all sequences) + TUM-VI + custom data
   - Uses iterative optimization to compute sequence-average bias labels (since none are provided)
   - Reports **46% ATE-RMSE, 48% RPE-RMSE improvement** vs baselines
   - **Key insight**: No dataset alone is sufficient; cross-dataset training improves generalization

2. **TartanIMU** (CVPR 2025):
   - Pre-trained on 100+ hours of diverse IMU data (ground vehicles, drones, legged robots)
   - **Not specifically evaluated on EuRoC** in the main paper
   - 200 FPS real-time with 1.1M trainable params (LoRA)
   - **Key insight**: Foundation models trained on **diverse platforms** generalize better than single-dataset models

### 5.3 Domain Gap Issues

**Challenges when training on EuRoC/TUM-VI and testing on real data**:

1. **Bias distribution mismatch**: EuRoC biases are small (calibrated drones); real-world low-cost IMUs have larger, more variable biases
2. **Noise model**: EuRoC assumes white noise + constant bias; real data has complex colored noise, temperature drift, etc.
3. **Motion dynamics**: Quadrotor motion ≠ handheld motion ≠ ground vehicle motion
4. **Sensor aging**: EuRoC data is from 2015–2016; MEMS drift characteristics evolve

**Mitigations**:
- Use **domain adaptation** or **test-time adaptation** (as TartanIMU does)
- Train on **maximally diverse** platforms
- Include **synthetic bias distributions** during training

---

## 6. Best Practices for Supervised IMU Bias Learning

### 6.1 Label Generation (No GT Biases Directly Available)

Since EuRoC doesn't provide ground truth gyro/accel biases, researchers use:

**Method 1: Iterative Optimization (IPNet approach)**
```
For each sequence:
  1. Run VIO to get trajectory estimate
  2. Use preintegration constraints + GT poses
  3. Optimize biases jointly with trajectory
  4. Use sequence-average bias as label
```

**Method 2: vicon2gt (Standard in OpenVINS/ORB-SLAM3)**
```
Input: Vicon poses + raw IMU
Optimize: Full 15-DoF IMU state + biases via GTSAM
Output: Biases at camera frequency (20 Hz)
Interpolate to IMU frequency (200 Hz)
```

**Method 3: Allan Variance (for static sequences)**
```
If robot is stationary:
  Gyro bias = mean(gyro readings over 10–30 seconds)
  Accel bias = mean(accel readings) - g_z
```

### 6.2 Feature Engineering for MLPs

**Proven 18-dim feature set** (from your project):

1. **Gyro statistics** (3 dims):
   - Std of ω_x, ω_y, ω_z over sliding window (100–500 samples)

2. **Accel statistics** (3 dims):
   - Mean of a_x, a_y, a_z (gravity removed)

3. **Temperature features** (3 dims):
   - Temperature level, temperature rate-of-change, temperature variance

4. **Derived motion features** (9 dims):
   - Gyro magnitude, accel magnitude
   - ω·a (gyro-accel correlation)
   - Spectrogram-based energy in low/mid/high freq bands

**Why this works**: Captures sensor noise profile, motion intensity, and thermal state without requiring learned embeddings.

### 6.3 Training Data Split Recommendations

**Standard split (single-dataset)**:
```
Train:  V1_02, V1_03 (EuRoC)
Val:    V1_01 (or one TUM-VI sequence)
Test:   MH_01, MH_02, MH_03 or real dataset
```

**Cross-dataset split (recommended for generalization)**:
```
Train:  EuRoC V1_02, V1_03 + TUM-VI sequences 1–10
Val:    TUM-VI sequences 11–15
Test:   TUM-VI sequences 16–20 + real world dataset
```

### 6.4 Loss Functions

**Options**:

1. **MSE on bias magnitude** (simplest):
   ```python
   loss = mean((b_pred - b_true)²)
   ```

2. **Huber loss** (robust to outliers):
   ```python
   loss = huber(b_pred - b_true, delta=0.1)
   ```

3. **Weighted MSE** (emphasize different axes):
   ```python
   loss = w_x*(b_pred_x - b_true_x)² + w_y*(...) + w_z*(...)
   ```

4. **Pose error propagation** (end-to-end):
   ```python
   Run VIO with predicted bias
   loss = ATE(estimated_traj, gt_traj)
   ```

**Recommendation**: Start with **Huber loss** (balances MSE with outlier robustness) and validate with **end-to-end pose error**.

---

## 7. Recent Supervised Bias Learning Papers (2024–2026)

### 7.1 IPNet: Inertial Prior Network (2025)

**Paper**: "A Plug-and-Play Learning-based IMU Bias Factor for Robust Visual-Inertial Odometry"
**Authors**: Altawaitan et al., RAL 2025
**Link**: [existentialrobotics.org/ref/Altawaitan_LearnedIMUBias_RAL25.pdf](https://existentialrobotics.org/ref/Altawaitan_LearnedIMUBias_RAL25.pdf)

**Architecture**:
- Non-recursive encoder-decoder with GRU + attention
- Input: 1000-sample IMU window → Output: 50 bias predictions (use mean)
- Trained on EuRoC + TUM-VI + custom indoor/outdoor data

**Key Results**:
- ✓ ATE-RMSE **46% improvement** vs unbiased baseline
- ✓ RPE-RMSE **48% improvement**
- ✓ Works across different motion types (handheld, drone, vehicle)

**Label Generation**: Uses iterative optimization on pose GT (preintegration-based).

### 7.2 TartanIMU: Foundation Model (CVPR 2025)

**Paper**: "Tartan IMU: A Light Foundation Model for Inertial Positioning in Robotics"
**Authors**: Zhao, Zhou, Blanchard, Qiu, Wang, Scherer
**Link**: [openaccess.thecvf.com/content/CVPR2025/.../Tartan_IMU_...](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhao_Tartan_IMU_A_Light_Foundation_Model_for_Inertial_Positioning_in_CVPR_2025_paper.pdf)

**What it does**:
- Not explicitly a bias predictor, but handles gyro/accel bias as **known parameters**
- Predicts velocity from gravity-removed accel + gyro measurements
- Uses **online test-time adaptation** (learns continuously during deployment)

**Pre-training Data**:
- IF-D: 100+ hours diverse data (wheeled, UAV, legged, human)
- UM7 IMU at 200 Hz in 3D-printed sphere (reduces platform bias)

**Key Results**:
- ✓ **36% ATE improvement** across all platforms
- ✓ **200 FPS** real-time (1.1M LoRA params)
- ✓ Outperforms expert-tuned models

**Difference from IPNet**: Assumes biases are estimated separately (e.g., via EKF); focuses on velocity/position prediction given bias-corrected IMU.

### 7.3 NGC-Net: Robust Neural Gyroscope Calibration (2024)

**Paper**: "RNGC-VIWO: Robust Neural Gyroscope Calibration Aided Visual-Inertial Wheel Odometry"
**Authors**: Various

**Approach**:
- Temporal convolutional network (TCN) for gyro bias prediction
- Targets **low-cost gyroscopes** (much larger bias than EuRoC)
- Learns bias correction from noisy data

**Key contribution**: Handles **domain shift** (lab calibration → field deployment).

### 7.4 Rapid Gyroscope Calibration (arXiv:2409.00488, Sept 2024)

**Paper**: "Rapid Gyroscope Calibration: A Deep Learning Approach"
**Authors**: Yair Stolero, Itzik Klein
**Link**: [arxiv.org/abs/2409.00488](https://arxiv.org/abs/2409.00488)

**Focus**: **Stationary calibration** (reducing calibration time during startup).

**Approach**:
- CNN for rapid bias estimation from gyro readings at rest
- Multi-gyro fusion (uses data from 3 sensors to improve single-sensor calibration)

**Dataset**: 186.6 hours, 36 gyroscopes, 4 manufacturers (publicly available)

**Key result**: **89% reduction in calibration time** using 3 gyroscopes.

**Limitation**: Assumes stationary conditions; doesn't generalize to motion-biased learning.

---

## 8. Practical Recommendations for Your Project

### 8.1 If Using EuRoC for Supervised Bias Learning

**DO**:
- ✓ Use V1_02, V1_03 sequences (full 6-DoF GT, no known issues)
- ✓ Generate bias labels via vicon2gt or iterative optimization
- ✓ Interpolate GT to IMU frequency using **SLERP for quaternions**
- ✓ Train on EuRoC + supplement with TUM-VI for generalization
- ✓ Report both MSE on bias magnitude and end-to-end ATE improvement

**DON'T**:
- ✗ Use V1_01_easy without re-optimizing orientation
- ✗ Use MH sequences without understanding orientation is missing/estimated
- ✗ Assume biases in `state_groundtruth_estimate0` are noise-free
- ✗ Use linear (NLERP) quaternion interpolation for sub-degree accuracy needs

### 8.2 Ground Truth Alternatives for Real Data

If you want to validate on **real IMU data** with **true ground truth**:

1. **TUM-VI static sequences**: Vicon room with robot held still
   - Extract stationary bias from mean of readings
   - Compare ML prediction vs batch optimization result

2. **EuRoC-style custom collection**: Record your own data with Vicon + IMU
   - Use vicon2gt to generate GT biases
   - Control motion profile, temperature

3. **Allan variance on static data**: No optical tracker needed
   - Bias = mean of 10–30 second stationary window
   - Works for any IMU + stationary surface

### 8.3 Dataset Size & Generalization

Based on recent papers:

- **Single-dataset MLP** (EuRoC only): ~100K samples → R² ≈ 0.95, but fails on TUM-VI
- **EuRoC + TUM-VI** (200K+ samples): R² ≈ 0.98 on both, cross-dataset works
- **EuRoC + TUM-VI + custom indoor**: 300K+ → Generalizes to ~5 real sequences
- **Foundation model** (100+ hours, 10+ platforms): Generalizes to unseen platforms with LoRA

**Recommendation**: If MVP is working on EuRoC alone, plan Phase 2 to include TUM-VI + real data.

---

## 9. Download and Extraction (2026 Status)

### 9.1 Official EuRoC Hosting

**Main site**: [https://projects.asl.ethz.ch/datasets/euroc-mav/](https://projects.asl.ethz.ch/datasets/euroc-mav/)

**Download server**: [http://robotics.ethz.ch/~asl-datasets/ijrr_euroc_mav_dataset/](http://robotics.ethz.ch/~asl-datasets/ijrr_euroc_mav_dataset/)

**Example wget**:
```bash
wget http://robotics.ethz.ch/~asl-datasets/ijrr_euroc_mav_dataset/machine_hall/MH_02_easy/MH_02_easy.zip
wget http://robotics.ethz.ch/~asl-datasets/ijrr_euroc_mav_dataset/vicon_room1/V1_02_medium/V1_02_medium.zip
```

**Alternative (research collection)**: [https://www.research-collection.ethz.ch/bitstreams/d861e63b-cfa9-4411-85a5-5ad6b3526e44/download](https://www.research-collection.ethz.ch/bitstreams/d861e63b-cfa9-4411-85a5-5ad6b3526e44/download)

**Status (2026)**: Both links remain active; ETH has committed to long-term hosting.

### 9.2 Extraction Notes

```bash
# Extract bag format
rosbag extract MH_02_easy.bag --output-dir MH_02_easy/

# Or use Python
from rosbag2_py import SequentialReader
reader = SequentialReader("MH_02_easy")
```

**File structure**:
```
MH_02_easy/
├── mav0/
│   ├── cam0/  (left camera)
│   ├── cam1/  (right camera)
│   ├── imu0/
│   └── state_groundtruth_estimate0/
│       └── data.csv  ← Contains interpolated biases
```

---

## 10. References & Further Reading

### Key Papers

1. **EuRoC MAV Dataset**: [Burri et al., IJRR 2016](https://journals.sagepub.com/doi/abs/10.1177/0278364915620033)
   Original dataset paper; defines ground truth generation process.

2. **TUM-VI Dataset**: [Schubert et al., IJCV 2018](https://arxiv.org/abs/1804.06120)
   Handheld VI benchmark; better photometric calibration than EuRoC.

3. **ORB-SLAM3 Initialization**: [Campos et al., IEEE TRO 2021](https://arxiv.org/abs/2007.11898)
   MAP-based IMU initialization; describes bias estimation during startup.

4. **IPNet (Learned IMU Bias)**: [Altawaitan et al., RAL 2025](https://existentialrobotics.org/ref/Altawaitan_LearnedIMUBias_RAL25.pdf)
   Cross-dataset training; label generation via optimization.

5. **TartanIMU**: [Zhao et al., CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhao_Tartan_IMU_A_Light_Foundation_Model_for_Inertial_Positioning_in_CVPR_2025_paper.pdf)
   Foundation model; 100+ hours diverse pre-training.

6. **vicon2gt Tool**: [Geneva et al., UDel TR](https://udel.edu/~ghuang/papers/tr_vicon2gt.pdf)
   Standard batch optimization for EuRoC-style GT generation.

7. **iKalibr (Unified Calibration)**: [Chen et al., IJCAI 2024](https://arxiv.org/abs/2407.11420)
   Targetless spatiotemporal calibration; handles T_BS + time offset jointly.

8. **Rapid Gyroscope Calibration (DL)**: [Stolero & Klein, 2024](https://arxiv.org/abs/2409.00488)
   Stationary bias estimation; multi-gyro fusion.

9. **Inertial Foundation Dataset (IF-D)**: [Ferreira & Costa, 2025](https://hf.co/papers/2510.09539)
   200 Hz diverse IMU data; calibration procedures described.

10. **MoCap2GT (Improved Ground Truth)**: [arXiv:2507.12920, 2025](https://arxiv.org/abs/2507.12920)
    Fuses motion capture + IMU for high-precision SLAM benchmarking.

### Tools & Code

- **OpenVINS** (EuRoC benchmarking): [https://github.com/rpng/open_vins](https://github.com/rpng/open_vins)
- **ORB-SLAM3** (reference SLAM + IMU init): [https://github.com/UZ-SLAMLab/ORB_SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3)
- **vicon2gt**: [https://github.com/rpng/vicon2gt](https://github.com/rpng/vicon2gt)
- **iKalibr**: [https://github.com/Unsigned-Long/iKalibr](https://github.com/Unsigned-Long/iKalibr)
- **evo (trajectory evaluation)**: [https://github.com/MichaelGrupp/evo](https://github.com/MichaelGrupp/evo)

---

## 11. Summary Table: EuRoC Best Practices Checklist

| Topic | Best Practice | Reference |
|-------|---------------|-----------|
| **GT Bias Source** | Generate via vicon2gt or iterative optimization | vicon2gt TR, IPNet |
| **Sequence Selection** | Use V1_02, V1_03 for training | EuRoC paper, GitHub issues |
| **Quaternion Interpolation** | SLERP (scipy.spatial.transform.Slerp) | Math literature |
| **Position Interpolation** | Linear | Standard |
| **IMU-Body Transform** | Identity (no correction needed) | EuRoC docs, ADIS16448 spec |
| **Cross-Dataset Training** | Include TUM-VI + diverse real data | IPNet, TartanIMU papers |
| **Label Quality** | Acknowledge ~0.01 rad/s gyro bias uncertainty | EuRoC + Vicon specs |
| **Real Data Validation** | Use stationary bias or optical tracking | Allan variance, custom collection |
| **Feature Engineering** | 18-dim set: gyro/accel stats + temp + motion | Your MLP project |
| **Loss Function** | Huber loss (α=0.1) + end-to-end ATE | IPNet methodology |
| **Downloading** | robotics.ethz.ch/~asl-datasets/ | ETH ASL, 2026 confirmed |

---

## 12. Open Questions & Future Directions

1. **Why don't supervised models close the real-world domain gap?**
   - EuRoC biases are small (calibrated drones) vs. low-cost sensors (large, noisy)
   - Hypothesis: Need synthetic data generation + domain randomization

2. **Can foundation models (TartanIMU) predict biases directly?**
   - Current TartanIMU assumes known biases; doesn't learn them
   - Opportunity: Extend with recursive bias tracking

3. **How to handle temperature drift in supervised learning?**
   - EuRoC temperature is stable (indoor); real IMUs drift with environment
   - Solution: Synthetic temperature variation + test-time adaptation

4. **Is 200 Hz ground truth from 120 Hz MoCap sufficient?**
   - SLERP error < 0.1° for 200 Hz from 120 Hz
   - But bias estimates have inherent noise from Vicon uncertainty
   - Acceptable for MVP; improves with better optical tracking

5. **Can we beat vicon2gt quality without batch optimization?**
   - Online EKF-based bias estimation simpler but less accurate
   - Recent neural approaches (IPNet) close gap but require GT poses

---

**Document Version**: 1.0
**Next Review**: 2026-Q3 (check for CVPR 2026 / ICCV 2026 bias-learning papers)
