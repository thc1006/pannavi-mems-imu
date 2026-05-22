# EuRoC Quick Reference: Bias Estimation & Ground Truth (2026)

> For fast lookup when implementing EuRoC data loading / evaluation

---

## Q1: How reliable are EuRoC gyro/accel biases in `state_groundtruth_estimate0/data.csv`?

**A**: Moderately reliable, but not "ground truth" in classical sense.

- **Source**: Batch optimization fusing Vicon poses + IMU preintegration via GTSAM
- **Uncertainty**: ±0.001–0.01 rad/s gyro, ±0.01–0.05 m/s² accel (from Vicon sensor noise)
- **Issues**:
  - V1_01_easy: orientation estimate is **inaccurate** → use vicon2gt to recompute
  - MH_01–MH_05: **no orientation GT** (Leica position only) → estimated from graph
- **Recommendation**: Use **V1_02, V1_03 only** for supervised bias training. Accept inherent noise (~1–2% bias uncertainty).

---

## Q2: Is T_BS (IMU-body transform) identity or not?

**A**: **Effectively identity**. EuRoC defines body frame ≈ IMU frame (< few mm misalignment).

- No extrinsic calibration needed
- ADIS16448 is factory-aligned to Firefly body axes
- **Action**: Apply IMU measurements directly; don't transform

---

## Q3: Best way to interpolate GT state (100 Hz MoCap → 200 Hz IMU)?

**A**: **SLERP for quaternions, linear for position/velocity**.

**Python**:
```python
from scipy.spatial.transform import Slerp
import numpy as np

# Input: (N,) timestamps, (N,4) quaternions [qx, qy, qz, qw]
t_mocap = gt_df['#timestamp'].values / 1e9  # to seconds
q_mocap = gt_df[['q_x_IMU', 'q_y_IMU', 'q_z_IMU', 'q_w_IMU']].values

slerp = Slerp(t_mocap, R.from_quat(q_mocap))

# Interpolate to IMU times
t_imu = imu_df['timestamp'].values / 1e9
q_interp = slerp(t_imu).as_quat()  # shape (M, 4) in [x,y,z,w]

# Position, velocity: use linear
p_interp = np.interp(t_imu, t_mocap, gt_df[['p_x', 'p_y', 'p_z']].values, axis=0)
v_interp = np.interp(t_imu, t_mocap, gt_df[['v_x', 'v_y', 'v_z']].values, axis=0)
```

**Accuracy**: Orientation error < 0.1° for 200 Hz from 120 Hz.

---

## Q4: Any sequences to avoid?

**A**: Yes.

| Seq | Avoid? | Reason |
|-----|--------|--------|
| V1_01_easy | ⚠️ Use cautiously | Orientation needs vicon2gt recomputation |
| V1_02_medium | ✓ Good | Use as-is |
| V1_03_difficult | ✓ Good | Use as-is |
| MH_01–MH_03 | ⚠️ Position only | No orientation GT; OK for position eval, not recommended for pose/bias |
| MH_04–MH_05 | ❌ Skip | Exposure issues + position-only GT |

**For bias training**: **Stick to V1_02, V1_03**.

---

## Q5: Cross-dataset training: EuRoC + TUM-VI. How to combine?

**A**: Works well; reduces overfitting.

**Setup**:
```
Train:  EuRoC (V1_02, V1_03) + TUM-VI room sequences
Val:    TUM-VI intermediate sequences
Test:   TUM-VI held-out + real world
```

**Caveat**: EuRoC biases are small (calibrated drone ~0.01 rad/s); TUM-VI slightly larger. **Don't mix without normalizing or weighting.**

**2025 paper (IPNet)**: Trains on both, achieves 46% ATE improvement. Use this as reference.

---

## Q6: Ground truth interpolation — timestamps can drift?

**A**: Yes, slightly.

- Vicon clock vs IMU clock: potential millisecond offsets
- **vicon2gt** estimates and corrects this automatically (time_offset parameter)
- **If using raw EuRoC GT directly**: Check for clock sync warnings; consider time-aligning before interpolation

**Safest approach**: Use **timestamps directly** (not frame indices) and validate sync with a plot:
```python
import matplotlib.pyplot as plt

fig, (ax1, ax2) = plt.subplots(2, 1)
ax1.plot(t_imu, omega_x_imu, label='IMU gyro X')
ax1.plot(t_mocap, omega_from_quat_rate_x, label='From quat rate')
ax1.legend()
ax1.set_title("Gyro alignment check")

ax2.plot(t_imu - t_imu[0], 'b-', label='IMU time')
ax2.plot(t_mocap - t_mocap[0], 'r--', label='MoCap time')
ax2.legend()
ax2.set_title("Clock sync")
plt.show()
```

---

## Q7: How to generate bias labels if not provided?

**A**: Two main methods:

### Method A: vicon2gt (Standard)
```bash
# Requires ROS bag + Vicon poses
git clone https://github.com/rpng/vicon2gt
cd vicon2gt && mkdir build && cd build && cmake .. && make
./vicon2gt_main --bag_file MH_02_easy.bag --output groundtruth.txt
```

Outputs: Full 15-DoF IMU state at camera frequency. Interpolate/resample to IMU rate.

### Method B: Iterative Optimization (IPNet approach)
```python
# 1. Run VIO → estimate trajectory
# 2. Use preintegration + GT poses to optimize biases

from gtsam import *
graph = NonlinearFactorGraph()

# Add IMU preintegration factors
for t in range(n_keyframes - 1):
    params = imuintegration_params(...)  # noise model
    preint_imu = ImuFactor(...)
    graph.add(preint_imu)

    # Pose prior from visual SLAM
    graph.add(PriorFactorPose3(key, pose_slam, noise_pose))

# Optimize bias as free variable
result = LevenbergMarquardtOptimizer(graph, initial_values).optimize()
bias_optimized = result.atVector(Key_bias)  # (6,) vector
```

**Recommendation**: Use vicon2gt for consistency; it's battle-tested by OpenVINS/ORB-SLAM3 communities.

---

## Q8: Should I use the provided bias values as weak labels or strong labels?

**A**: **Treat as weak labels** due to inherent noise (±1–2% uncertainty from Vicon).

**Training implications**:

```python
# Option 1: Huber loss (robust to outliers)
loss = torch.nn.HuberLoss(delta=0.01)(pred_bias, gt_bias)

# Option 2: MSE with lower weight on uncertain samples
uncertainty = torch.tensor([0.01, 0.01, 0.01, ...])  # per-sequence
weight = 1.0 / (1.0 + uncertainty)
loss = (weight * (pred_bias - gt_bias)**2).mean()

# Option 3: End-to-end VIO loss (preferred, if you have VIO code)
traj_est = run_vio(imu_meas, pred_bias)
loss = pose_error(traj_est, gt_poses)  # ATE or pose graph error
```

**Recent papers use Option 3** (end-to-end) because it's more robust to label noise.

---

## Q9: What's the download link (2026)?

**A**: Official ETH ASL hosting (confirmed active 2026):

```bash
# Main portal
https://projects.asl.ethz.ch/datasets/euroc-mav/

# Direct download
http://robotics.ethz.ch/~asl-datasets/ijrr_euroc_mav_dataset/

# Example:
wget http://robotics.ethz.ch/~asl-datasets/ijrr_euroc_mav_dataset/vicon_room1/V1_02_medium/V1_02_medium.zip
unzip V1_02_medium.zip
# → V1_02_medium/mav0/{cam0, cam1, imu0, state_groundtruth_estimate0}
```

**Extract**:
```python
import json
import pandas as pd

# IMU measurements
imu = pd.read_csv('V1_02_medium/mav0/imu0/data.csv')
# Columns: timestamp, w_x, w_y, w_z, a_x, a_y, a_z

# Ground truth (with biases)
gt = pd.read_csv('V1_02_medium/mav0/state_groundtruth_estimate0/data.csv')
# Columns: timestamp, p_RS_R_x, ..., q_RS_w, v_RS_R_x, ...,
#          b_w_RS_S_x, b_w_RS_S_y, b_w_RS_S_z,
#          b_a_RS_S_x, b_a_RS_S_y, b_a_RS_S_z

# Camera poses
cam0_calib = json.load(open('V1_02_medium/mav0/cam0/camera.json'))
# T_cam0_imu: camera-to-IMU extrinsic (identity for EuRoC in practice)
```

---

## Q10: Recent papers on supervised bias learning — what should I cite?

**A**: Top 2025–2026 work:

1. **IPNet** (arXiv:2503.12527, RAL 2025)
   - "A Plug-and-Play Learning-based IMU Bias Factor for Robust VIO"
   - Non-recursive GRU + attention, trained on EuRoC + TUM-VI
   - **46% ATE improvement**, end-to-end loss
   - → **Cite for label generation & cross-dataset training**

2. **TartanIMU** (CVPR 2025)
   - "A Light Foundation Model for Inertial Positioning"
   - 100+ hrs pre-training, test-time adaptation, 200 FPS
   - Doesn't predict bias directly but outperforms specialist models
   - → **Cite for foundation model motivation & real-world generalization**

3. **vicon2gt** (UDel TR)
   - Standard batch optimization for EuRoC-style GT
   - Used by OpenVINS, ORB-SLAM3
   - → **Cite for bias label generation**

**Comparison to your MLP**:
- Your MLP: 18-dim features → simple 2-layer, works on synthetic
- IPNet: temporal (GRU), cross-dataset, end-to-end loss
- TartanIMU: foundation model, unseen platforms, online adaptation

**Position**: Your MLP is reasonable MVP on synthetic; IPNet/TartanIMU are Phase 2/3 directions.

---

## Q11: If I train only on EuRoC synthetic, will it work on real EuRoC data?

**A**: Partially. Expect 30–50% performance drop.

**Why**:
- Synthetic assumes white noise; real EuRoC has colored noise + stable bias
- Your synthetic data can be made to match EuRoC better with proper noise model

**To improve**:
1. Add temperature drift to synthetic (linear + nonlinear terms)
2. Use actual EuRoC statistics to calibrate synthetic noise model
3. Include EuRoC V1_02 / V1_03 in training (even small amount helps)
4. Use domain randomization: vary noise std over ±20% during training

---

## Q12: What's the typical gyroscope bias magnitude in EuRoC?

**A**: Small.

| Stat | Value |
|------|-------|
| Mean bias | 0.005–0.02 rad/s (0.3–1.2 deg/s) |
| Std across sequences | ±0.003 rad/s |
| Max bias (outliers) | 0.05 rad/s (3 deg/s) |

**For comparison**: Low-cost IMU (e.g., BMI160) typically 1–5 deg/s bias.

**Implication**: Your synthetic noise model should generate **smaller biases** than real-world low-cost sensors. If training on EuRoC alone, expect poor generalization to noisier real IMUs.

---

## Checklist: Before Publishing EuRoC Results

- [ ] Using V1_02 / V1_03 (not V1_01 or MH sequences)
- [ ] Ground truth interpolated via SLERP (not linear) for quaternions
- [ ] Timestamps validated for clock sync (plot overlay)
- [ ] Bias labels generated via vicon2gt or iterative optimization
- [ ] Biases treated as weak labels (Huber loss or end-to-end)
- [ ] Cross-dataset generalization tested (EuRoC → TUM-VI or real data)
- [ ] No data leakage (train/val/test splits don't overlap temporally)
- [ ] Reported metrics: MSE(bias), ATE, RPE-RMSE, cross-dataset ATE
- [ ] Citation of vicon2gt + IPNet/TartanIMU as baselines
- [ ] Ablation: single-dataset vs cross-dataset performance

---

**Last checked**: 2026-02-07
**Source**: ETH ASL, arXiv 2503.12527 (IPNet), CVPR 2025 (TartanIMU), GitHub issues (vicon2gt, OpenVINS)
