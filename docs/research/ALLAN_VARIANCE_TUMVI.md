# Allan Variance Analysis for TUM-VI BMI160 Gyroscope

> **Last Updated**: 2026-02-07
> **Status**: Research complete, ready for implementation
> **Sources**: IEEE standards, MEMS characterization literature, allantools docs, 4 research agents

---

## Executive Summary

**Goal**: Characterize TUM-VI's BMI160 gyroscope noise using Allan variance on the 111-hour static dataset.

**Key Discovery**: TUM-VI includes a **111-hour static IMU recording** (`calib-imu-static2`, 27.55GB ROS bag) at 200Hz — ideal for complete Allan variance characterization including ARW, Bias Instability, and Rate Random Walk.

**Why This Matters**:
1. Allan-derived parameters validate what ML is actually learning (bias instability vs noise)
2. Allan parameters can tune Hybrid ESKF process noise (physics-informed, no manual tuning)
3. Pre/post-ML Allan comparison proves ML learns structured bias, not just smoothing

---

## 1. Allan Variance Fundamentals

### Variance Types

| Type | Clusters | Use Case | Recommendation |
|------|----------|----------|----------------|
| **AVAR** (Standard) | Non-overlapping | Simple, original IEEE | Baseline |
| **OAVAR** (Overlapping) | Overlapping, K=N-2n+1 | Better confidence | **Recommended** |
| **MAVAR** (Modified) | Variable bandwidth | White/flicker phase separation | Advanced |
| **Hadamard** | 3-sample differences | Insensitive to linear drift | Tactical-grade+ only |

For consumer MEMS (BMI160): **OAVAR is sufficient and recommended**.

### Log-Log Slope Interpretation

| Noise Type | Slope | Read at τ | Physical Meaning | Units |
|------------|-------|-----------|------------------|-------|
| Quantization | -1 | Short τ | ADC resolution | LSB |
| **Angle Random Walk (ARW)** | **-1/2** | **τ=1s** | White noise on angular rate | °/√hr or rad/√s |
| **Bias Instability (BI)** | **0** | minimum | Flicker noise (1/f) | °/hr or rad/s |
| **Rate Random Walk (RRW)** | **+1/2** | **τ=3s** | Brownian motion of bias | °/√hr³ |
| Rate Ramp | +1 | Long τ | Systematic drift | °/hr² |

### Expected Allan Deviation Curve (Consumer MEMS)

```
log σ_allan
    |
    |  \         Quantization (slope -1)
    |    \___
    |        \___ ARW (slope -1/2)
    |            \
    |             \________ BI minimum (slope 0, τ ~ 10-100s)
    |                   ___/
    |              ____/  RRW (slope +1/2)
    |         ____/
    |________________________  log τ
   0.01   0.1    1    10   100  1000 (seconds)
```

---

## 2. Parameter Extraction

### Angle Random Walk (ARW)
```python
N = allan_dev[tau == 1.0]  # Value at τ = 1 second
# Physical: short-term noise floor, error grows as √t
# ML impact: sets LOWER BOUND on improvement (white noise is unpredictable)
```

### Bias Instability (BI)
```python
B = np.min(allan_dev)
tau_BI = tau[np.argmin(allan_dev)]
# Physical: best achievable stability (1/f flicker noise)
# ML impact: THIS IS WHAT ML PREDICTS — the structured drift component
```

### Rate Random Walk (RRW)
```python
K = allan_dev[tau == 3.0] * np.sqrt(3)
# Physical: bias changes over time (random walk)
# ML impact: justifies LSTM/TCN over MLP (temporal dependency)
```

---

## 3. TUM-VI Static Data

### Available Sequences

| Sequence | Type | Duration | Suitable for AV? |
|----------|------|----------|-------------------|
| room1-6 | Handheld motion | 111-144s | **No** (violates stationarity) |
| **calib-imu-static2** | **Static** | **111 hours** | **Yes — ideal** |

**Critical**: Room sequences are NOT suitable for Allan variance (motion violates stationarity assumption). Must use the dedicated 111-hour static recording.

### Static Dataset Details
- **Name**: `calib-imu-static2` (from TUM-VI dataset page)
- **Size**: ~27.55 GB ROS bag
- **Samples**: 111 × 3600 × 200 = **79,920,000 samples**
- **Sensor**: Bosch BMI160 (consumer-grade MEMS)
- **Columns**: timestamp, gyro_xyz, accel_xyz, temperature
- **Sampling**: 200 Hz

### Minimum Data Duration Rules

| Parameter | Minimum | Recommended | TUM-VI 111hr |
|-----------|---------|-------------|--------------|
| ARW | 10-30s | 1-2 min | Yes |
| BI (τ_BI~100s) | 17 min | 2.8 hr | **Yes** |
| RRW | 1 hour | 3+ hours | **Yes** |

---

## 4. BMI160 Expected Parameters

### From Datasheet & Literature

| Parameter | Expected (Consumer MEMS) | ADIS16448 (Industrial, for reference) |
|-----------|--------------------------|---------------------------------------|
| ARW | ~0.1 °/√hr (0.0017 °/√s) | 0.011 °/√hr (10x better) |
| BI | ~10-20 °/hr (0.003-0.006 rad/s) | ~6 °/hr |
| RRW | ~0.01 °/√hr³ | — |

**Note**: TUM-VI paper does NOT specify BMI160 Allan parameters — empirical measurement from imu-static is critical.

### IMU Grade Comparison

| Grade | ARW (°/√hr) | BI (°/hr) | τ_BI (s) | Cost | Example |
|-------|-------------|-----------|----------|------|---------|
| **Consumer** | 0.05-0.3 | 10-50 | 10-100 | $10-50 | **BMI160** |
| Industrial | 0.01-0.05 | 1-10 | 50-500 | $100-500 | **ADIS16448** |
| Tactical | 0.001-0.01 | 0.1-1 | 100-1000 | $1k-10k | HG1700 |
| Navigation | 0.0001-0.001 | 0.001-0.1 | 1000-10000 | $10k-100k+ | LN-200 |

---

## 5. Implementation Plan

### Phase 1: Characterize BMI160 (1-2 days)

**Step 1**: Download TUM-VI imu-static sequence
```bash
# Download from TUM-VI dataset page
wget https://cvg.cit.tum.de/data/datasets/visual-inertial-dataset/imu-static.zip
# Or use calib-imu-static2 ROS bag
```

**Step 2**: Convert to NPZ format (extend existing `converters/tumvi.py`)
```bash
uv run python scripts/convert_tumvi_static.py --input data/tumvi_static/ --output data/tumvi_imu_static.npz
```

**Step 3**: Run Allan variance analysis
```python
import allantools
import numpy as np

data = np.load('data/tumvi_imu_static.npz')
omega = data['omega_meas']  # (N, 3) rad/s
rate = 200.0

results = {}
for i, axis in enumerate(['x', 'y', 'z']):
    tau, adev, adeverr, n = allantools.oadev(
        omega[:, i], rate=rate, data_type='freq', taus='octave'
    )
    N_arw = adev[np.argmin(np.abs(tau - 1.0))]
    B_bi = np.min(adev)
    tau_bi = tau[np.argmin(adev)]
    K_rrw = adev[np.argmin(np.abs(tau - 3.0))] * np.sqrt(3)
    results[axis] = {'N': N_arw, 'B': B_bi, 'tau_BI': tau_bi, 'K': K_rrw}
```

**Step 4**: Generate Allan deviation plots (per-axis, log-log)

### Phase 2: Validate ML Against Allan Variance (1 day)

**Key experiment**: Compare Allan variance of raw vs ML-corrected residuals

```python
# Raw
tau, adev_raw = allantools.oadev(omega_raw[:, 0], rate=200)
B_raw = np.min(adev_raw)

# ML-corrected
omega_corrected = omega_raw - bias_pred
tau, adev_corr = allantools.oadev(omega_corrected[:, 0], rate=200)
B_corr = np.min(adev_corr)

improvement_bi = (B_raw - B_corr) / B_raw * 100
```

**Success criteria**:
- BI improvement >50% (matches 35-70% attitude drift improvement)
- ARW region (τ<1s) unchanged → ML learns structured bias, not just smoothing
- RRW region not degraded

**Interpretation**:
- BI improves, ARW unchanged → ML learning structured bias (correct)
- Both improve equally → Suspicious, possible overfitting
- BI worsens → ML adding noise (wrong architecture)

### Phase 3: Allan-Informed ESKF Tuning (1 day)

```python
# From Allan variance analysis
N_arw = results['x']['N']  # rad/√s
K_rrw = results['x']['K']  # rad/s^(3/2)
dt = 1/200

# Physics-informed process noise
gyro_noise_std = N_arw * np.sqrt(dt)
bias_noise_std = K_rrw * np.sqrt(dt/3)

# Use in HybridESKF
eskf = HybridESKF(
    gyro_noise_std=gyro_noise_std,
    accel_noise_std=50.0,  # Suppress accel on handheld
    bias_noise_std=bias_noise_std,
    ml_bias_noise_std=0.01
)
```

**Benefits**: Physics-informed, reproducible, no manual tuning.

### Phase 4: Allan Parameters as ML Features (Optional, 2-3 days)

Add pre-computed Allan params as context features:
```python
features_enhanced = np.concatenate([
    features,           # Original 18D
    N_arw_xyz,          # 3D (sensor noise floor)
    B_bi_xyz,           # 3D (expected bias drift rate)
    K_rrw_xyz,          # 3D (bias random walk intensity)
])  # 27D total
```

Main benefit: enables **transfer learning across different IMU units**.

---

## 6. Connection to ML Pipeline

### What ML Can and Cannot Improve

| Noise Component | Can ML Help? | Why? |
|-----------------|-------------|------|
| **ARW** (white noise) | **No** | Unpredictable by definition |
| **BI** (flicker/1/f) | **Yes — this is what ML predicts** | Structured, learnable |
| **RRW** (random walk) | **Partially** | LSTM/TCN can track temporal drift |
| Temperature drift | **Yes** | Systematic, strong correlation |

### Allan Variance as ESKF Process Noise

**Current approach**: Hand-tuned `gyro_noise_std`, `bias_noise_std`
**Allan-informed approach**: Derive from measured N (ARW) and K (RRW)

Benefits:
- Grounded in sensor physics
- Reproducible across datasets
- No manual parameter sweep needed
- Reference: "Conservative Estimation of Inertial Sensor Errors Using Allan Variance Data" (NAVIGATION journal)

### Multi-Axis Analysis

TUM-VI study found **X and Z axes noisier than Y** (PubMed:32867167). Per-axis analysis recommended:
```python
for axis in ['x', 'y', 'z']:
    tau, adev = allantools.oadev(gyro[:, axis], rate=200, data_type='freq')
    # Extract N, B, K per axis
```

---

## 7. Dependencies

### Required Package
```bash
uv add allantools
```

### Key API
```python
import allantools

# Overlapping Allan Deviation (recommended)
(tau, adev, adeverr, n) = allantools.oadev(
    data,           # 1D array (rad/s for gyro)
    rate=200.0,     # Sampling rate (Hz)
    data_type='freq',  # 'freq' for angular rate, 'phase' for oscillators
    taus='octave'   # Log-spaced tau values
)

# Confidence intervals via chi-squared distribution
# Built into allantools via Greenhall's EDF algorithm
```

### Alternative: allantoolkit (enhanced fork)
- gitlab.io/amv213/allantoolkit
- Enhanced confidence intervals, modern API

---

## 8. References

### Standards
- IEEE Std 647-2006: Laser gyro test procedure
- IEEE Std 952-2020: Fiber optic gyro specification
- NIST SP 1065: Handbook of Frequency Stability Analysis (W.J. Riley)

### Key Papers
- [Strapdown INS — MEMS Gyro Allan Variance](https://doi.org/10.3390/s20174841) (Sensors 2020)
- [Conservative Estimation of Inertial Sensor Errors](https://navi.ion.org/content/70/3/navi.563) (NAVIGATION)
- [TUM-VI Benchmark paper](https://arxiv.org/pdf/1804.06120) (arXiv:1804.06120)
- [ADIS16448 Datasheet](https://www.analog.com/media/en/technical-documentation/data-sheets/adis16448.pdf)
- [BMI160 Datasheet](https://www.mouser.com/datasheet/2/783/BST-BMI160-DS000-1509569.pdf)

### Implementation Guides
- [MATLAB Inertial Sensor Noise Analysis](https://www.mathworks.com/help/nav/ug/inertial-sensor-noise-analysis-using-allan-variance.html)
- [Michael Wrona: Gyro Noise and Allan Deviation](https://mwrona.com/posts/gyro-noise-analysis/)
- [AllanTools Python Library](https://allantools.readthedocs.io/en/latest/)
- [All About Circuits: Intro to Allan Variance](https://www.allaboutcircuits.com/technical-articles/intro-to-allan-variance-analysis-non-overlapping-and-overlapping-allan-variance/)
- [STMicro: Noise Analysis in MEMS Sensors](https://www.mouser.lt/pdfDocs/dt0064-noise-analysis-and-identification-in-mems-sensors-allan-time-hadamard-overlapping-modified-total-variance-stmicr-2.pdf)

### Advanced
- [Hadamard Variance](http://www.wriley.com/paper4ht.htm) (W.J. Riley)
- [How Allan Variance Configures KF Process Noise](https://daischsensor.com/how-can-allan-variance-analysis-be-used-to-model-imu-noise-and-configure-kalman-filter-process-noise/)
