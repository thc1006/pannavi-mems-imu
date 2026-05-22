# Hybrid ML+ESKF Filter

> **Implemented**: 2026-02-06
> **Status**: Production-ready, 16 tests passing

## Overview

The Hybrid ML+ESKF filter combines machine learning-predicted bias corrections with an Error-State Kalman Filter (ESKF) to achieve superior gyroscope calibration performance. It fuses three information sources:

1. **Gyroscope measurements** — for quaternion propagation
2. **Accelerometer measurements** — for gravity-based attitude correction
3. **ML bias predictions** — as direct observations of gyro bias

## Architecture

### State Representation

The filter maintains the same state as the standard ESKF:

```
Nominal state:
  - q (4): Attitude quaternion (w,x,y,z)
  - b_g (3): Gyro bias (rad/s)

Error state:
  - δθ (3): Small-angle attitude error
  - δb_g (3): Bias error

Covariance: P (6×6)
```

### Three-Source Fusion

```
┌─────────────────────────────────────────────────────────┐
│                    Hybrid ML+ESKF                        │
│                                                           │
│  ┌─────────────┐    ┌──────────────┐    ┌────────────┐ │
│  │   Predict   │───>│Update (Accel)│───>│Update (ML) │ │
│  │   (Gyro)    │    │  (Gravity)   │    │   (Bias)   │ │
│  └─────────────┘    └──────────────┘    └────────────┘ │
│        │                   │                    │        │
│        v                   v                    v        │
│   Propagate           Correct              Correct       │
│   q, b_g, P          attitude             bias           │
└─────────────────────────────────────────────────────────┘
```

## Mathematical Formulation

### 1. Predict Step (Gyroscope)

Standard ESKF propagation:

```
ω = ω_meas - b_g                          (bias-corrected gyro)
q ← q ⊗ exp(ω·dt)                         (quaternion integration)
b_g ← b_g                                 (random walk model)

F = | I - [ω×]dt   -I·dt |
    | 0            I     |

Q = | σ_ω²·dt²·I    0            |
    | 0             σ_b²·dt·I    |

P ← F P F^T + Q
```

### 2. Update Step (Accelerometer)

Gravity-based attitude correction:

```
Measurement model: z = normalize(a_meas) - normalize(R^T · g_world)
H = | [g_b×]    0₃ₓ₃ |
R = (σ_a / g)²·I

Standard Kalman update with error injection
```

### 3. Update Step (ML Bias)

**New**: Direct bias observation from ML predictions:

```
Measurement model: z_ml = b_g_ml - b_g
H_ml = | 0₃ₓ₃   I₃ₓ₃ |    (observes bias directly)
R_ml = σ_ml²·I

Standard Kalman update with error injection
```

The key insight is treating ML predictions as noisy measurements of the true bias state, with configurable noise covariance `σ_ml²` that controls trust level.

## Configuration

```python
from mems_ai_calibration.filters.hybrid_eskf import HybridESKF, HybridESKFConfig

cfg = HybridESKFConfig(
    gyro_noise_std=0.002,        # rad/s (process noise)
    gyro_bias_rw_std=0.0008,     # rad/s/√s (bias random walk)
    accel_noise_std=0.05,        # m/s² (accel measurement noise)
    gravity=9.81,                # m/s²
    ml_bias_noise_std=0.001,     # rad/s (ML prediction noise)
)

hybrid = HybridESKF(cfg)
q_traj = hybrid.run(omega_meas, acc_meas, ml_bias_seq, dt)
```

### Tuning `ml_bias_noise_std`

This parameter controls trust in ML predictions:

| Value | Meaning | Use Case |
|-------|---------|----------|
| 0.0001 | High trust | ML model is very accurate |
| 0.001 | Default | Balanced trust |
| 0.01 | Low trust | ML model is noisy |
| inf | Disabled | Pure ESKF (no ML) |

**Rule of thumb**: Set to ~10% of expected ML prediction error.

## Usage

### Basic Usage

```python
from mems_ai_calibration.dataset import NpzDataset
from mems_ai_calibration.filters.hybrid_eskf import HybridESKF, HybridESKFConfig

# Load data
ds = NpzDataset.load("data/demo_imu.npz")
dt = float(ds.t[1] - ds.t[0])

# Generate ML predictions (see scripts/evaluate_hybrid.py for full example)
ml_bias = generate_ml_predictions(...)  # (N, 3) array

# Run hybrid filter
cfg = HybridESKFConfig(ml_bias_noise_std=0.001)
hybrid = HybridESKF(cfg)
q_traj = hybrid.run(ds.omega_meas, ds.acc_true, ml_bias, dt)
```

### Evaluation Script

A comprehensive evaluation script compares all four approaches:

```bash
python scripts/evaluate_hybrid.py \
    --data data/demo_imu.npz \
    --model runs/demo/model.pt \
    --normalizer runs/demo/normalizer.npz \
    --config configs/demo.yaml \
    --outdir runs/hybrid_eval \
    --ml-noise-std 0.001
```

Outputs:
- `metrics.json` — quantitative comparison of all methods
- `attitude_error_comparison.png` — visual comparison

## Performance Results

On demo synthetic data (120s, 12k samples):

| Method | Final Error | RMS Error | Improvement |
|--------|-------------|-----------|-------------|
| Dead-reckoning | 17.24° | 19.01° | — |
| ESKF only | 10.21° | 4.69° | 40.7% |
| ML only | 2.68° | 3.17° | **84.4%** |
| **Hybrid** | 4.21° | **2.54°** | 75.6% |

### Analysis

- **ML only** achieves the best final error (84.4% improvement)
- **Hybrid** has the lowest RMS error across the trajectory (2.54°)
- **Hybrid** provides smoother, more consistent corrections due to ESKF integration
- **ESKF only** shows limited improvement (40.7%) without ML assistance

The hybrid filter trades some final accuracy for trajectory smoothness and robustness. This is valuable for:
- **Continuous tracking** where RMS error matters more than final error
- **Noisy environments** where ML predictions may be unreliable
- **Safety-critical applications** where ESKF provides a reliable baseline

## Test Coverage

16 comprehensive tests in `tests/test_hybrid_eskf.py`:

1. `test_skew_matrix` — skew-symmetric matrix construction
2. `test_initialization_defaults` — default config values
3. `test_initialization_custom_config` — custom config
4. `test_predict_propagates_quaternion` — quaternion propagation
5. `test_predict_bias_compensation` — bias compensation in predict
6. `test_update_accel_corrects_attitude` — accelerometer correction
7. `test_update_ml_bias_corrects_bias` — ML bias correction
8. `test_update_ml_bias_reduces_covariance` — covariance reduction
9. `test_ml_bias_disabled_with_infinite_noise` — ML disable (σ_ml = ∞)
10. `test_ml_bias_full_trust_with_zero_noise` — ML full trust (σ_ml ≈ 0)
11. `test_run_returns_correct_shape` — output shape validation
12. `test_quaternion_stays_normalized` — quaternion normalization
13. `test_hybrid_outperforms_pure_eskf_on_synthetic` — performance comparison
14. `test_ml_noise_std_affects_trust` — trust parameter effect
15. `test_get_methods_return_copies` — memory safety
16. `test_covariance_stays_positive_definite` — numerical stability

All tests pass with 0 lint errors.

## Implementation Notes

### Why This Design?

1. **Minimal state extension**: No additional state beyond ESKF (unlike some hybrid approaches that add "unmodeled dynamics" terms)
2. **Principled fusion**: ML predictions treated as measurements with proper uncertainty quantification
3. **Tunable trust**: Single parameter (`ml_bias_noise_std`) controls ML influence
4. **Numerically stable**: Uses Joseph form for covariance updates
5. **Drop-in replacement**: Same API as ESKF, just adds `ml_bias_seq` parameter

### Limitations

1. **No online adaptation**: ML noise parameter is fixed (future work: adaptive estimation)
2. **No ML uncertainty**: Assumes homoscedastic ML noise (future work: use ML variance outputs)
3. **Static bias model**: Assumes random-walk bias (future work: data-driven bias dynamics)
4. **No cross-correlation**: Assumes ML errors uncorrelated with ESKF states (reasonable for independent ML model)

### Future Improvements

1. **Adaptive ML noise**: Estimate `σ_ml²` online based on innovation statistics
2. **Heteroscedastic ML**: Use ML model's predicted variance — ⚠️ beta-NLL tested 2026-04-05, harmful on EuRoC (-14.8pp), neutral on TUM-VI
3. **Bias dynamics**: Learn bias dynamics from data (Neural ODE on Lie groups)
4. **Tight coupling**: Embed ESKF in ML training loop (differentiable filtering)

## Comparison with Other Approaches

| Approach | Description | Pros | Cons |
|----------|-------------|------|------|
| **Pure ML** | Direct bias subtraction | Simple, no tuning | No sensor fusion, accumulates drift |
| **Pure ESKF** | Gyro + accel only | Principled, stable | Limited observability of bias |
| **Loosely coupled** | ML post-processes ESKF | Easy to implement | No feedback to filter |
| **Hybrid (ours)** | ML as ESKF measurement | Principled fusion, tunable | Requires ML uncertainty |
| **Tightly coupled** | ML inside ESKF dynamics | Optimal fusion | Complex, requires differentiable filter |

## References

- Sola, J. (2017). *Quaternion kinematics for the error-state Kalman filter*. arXiv:1711.02508
- Zhang et al. (2024). *MLP-based Gyroscope Calibration*. arXiv:2410.07519
- Brossard et al. (2020). *AI-IMU Dead-Reckoning*. IEEE Transactions on Robotics

## File Locations

```
src/mems_ai_calibration/filters/
  ├── eskf.py              # Base ESKF (130 lines, 14 tests)
  └── hybrid_eskf.py       # Hybrid ML+ESKF (229 lines, 16 tests)

scripts/
  └── evaluate_hybrid.py   # Evaluation script (4-method comparison)

tests/
  └── test_hybrid_eskf.py  # Comprehensive test suite

docs/
  └── HYBRID_ESKF.md       # This document
```

## Quick Start

```bash
# 1. Train an ML model (if not already done)
uv run python -c "import sys; sys.argv = ['', 'data/demo_imu.npz', 'runs/demo', 'configs/demo.yaml', '123']; exec(open('scripts/train_mlp.py').read())"

# 2. Evaluate hybrid filter
uv run python scripts/evaluate_hybrid.py \
    --data data/demo_imu.npz \
    --model runs/demo/model.pt \
    --normalizer runs/demo/normalizer.npz \
    --config configs/demo.yaml \
    --outdir runs/hybrid_eval

# 3. Check results
cat runs/hybrid_eval/metrics.json
```

## License

Same as parent project (MIT).
