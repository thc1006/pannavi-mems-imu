# TUM-VI Dataset Integration

## Overview

The TUM-VI dataset converter allows you to convert real-world IMU data from the TUM Visual-Inertial Dataset into the `NpzDataset` format used by this project.

## TUM-VI Dataset

**Source**: [https://cvg.cit.tum.de/data/datasets/visual-inertial-dataset](https://cvg.cit.tum.de/data/datasets/visual-inertial-dataset)

**Alternative**: [https://github.com/BahMoh/TUMVI-IMU-only-Dataset-room1-to-room6](https://github.com/BahMoh/TUMVI-IMU-only-Dataset-room1-to-room6)

### Dataset Characteristics

- **IMU Rate**: 200 Hz (gyroscope + accelerometer)
- **MoCap Rate**: 120 Hz (position + orientation as quaternion)
- **Total Sequences**: 28 sequences
- **Best Coverage**: "room" sequences (room1-room6) have best MoCap coverage
- **Coordinate Frames**: IMU body frame; MoCap provides poses in world frame

### Data Files

Each sequence contains:
```
dataset-room1_512_16/
└── mav0/
    ├── imu0/
    │   └── data.csv     # IMU measurements (gyro + accel)
    └── mocap0/
        └── data.csv     # MoCap ground truth (position + quaternion)
```

## Converting Data

### Basic Usage

```bash
# Download and extract TUM-VI sequence to data/tumvi_raw/
# Then convert:
uv run python scripts/convert_tumvi.py \
    --sequence room1 \
    --tumvi-dir data/tumvi_raw/ \
    --out data/tumvi_room1.npz
```

### Command-Line Arguments

- `--sequence`: Sequence name (e.g., "room1", "room2", ..., "room6")
- `--tumvi-dir`: Directory containing raw TUM-VI data (default: `data/tumvi_raw/`)
- `--out`: Output NPZ path
- `--savgol-window`: Savitzky-Golay window length for omega computation (default: 31)
- `--savgol-order`: Savitzky-Golay polynomial order (default: 3)

### Example

```bash
# Convert room1 sequence
uv run python scripts/convert_tumvi.py \
    --sequence room1 \
    --out data/tumvi_room1.npz

# Convert with custom smoothing parameters
uv run python scripts/convert_tumvi.py \
    --sequence room2 \
    --out data/tumvi_room2.npz \
    --savgol-window 41 \
    --savgol-order 3
```

## Technical Details

### Computing omega_true from MoCap

TUM-VI does not provide ground-truth angular velocity directly. We compute it from the MoCap quaternion time series using quaternion kinematics:

```
ω = 2 · q̇ · q*
```

where:
- `q̇` is the time derivative of the quaternion
- `q*` is the quaternion conjugate
- `ω` is the angular velocity in body frame

### Savitzky-Golay Smoothing

**Critical**: Simple finite differences amplify noise 10-100x. We use Savitzky-Golay filtering before differentiation.

**Default parameters**:
- Window length: 31 samples (at 200 Hz ≈ 155ms)
- Polynomial order: 3

This smooths the quaternion before computing the derivative, dramatically reducing noise while preserving the underlying motion dynamics.

### Processing Steps

1. Load IMU data (200 Hz): gyroscope + accelerometer measurements
2. Load MoCap data (120 Hz): position + quaternion ground truth
3. Interpolate MoCap quaternions to IMU timestamps using SLERP (Spherical Linear Interpolation)
4. Apply Savitzky-Golay smoothing to interpolated quaternions
5. Compute time derivative using central differences
6. Apply quaternion kinematics formula: `ω = 2 · q̇ · q*`
7. Extract vector part [ωx, ωy, ωz] as angular velocity

### Data Contract Mapping

| NpzDataset Field | TUM-VI Source | Notes |
|------------------|---------------|-------|
| `t` | IMU timestamps | Nanoseconds → seconds, **clipped to MoCap time range** |
| `omega_true` | Computed from MoCap quaternions | Savitzky-Golay + `ω = 2·q̇·q*` |
| `omega_meas` | IMU gyroscope | Direct from IMU data |
| `acc_true` | **Negated** IMU accelerometer | TUM-VI uses specific force `[0,0,+g]`; project uses `[0,0,-g]` |
| `temp` | None | Constant 25.0°C placeholder |
| `quat_true` | MoCap quaternions | SLERP interpolated to IMU rate |
| `bias_true` | `omega_meas - omega_true` | **Pseudo-bias** — noisy, see Limitations |

### Converter Details

The converter (`converters/tumvi.py`) performs these steps:

1. **Time clipping**: IMU timestamps extend beyond MoCap coverage. The converter clips IMU data to `[t_mocap_min, t_mocap_max]` before interpolation.
2. **SLERP interpolation**: MoCap quaternions (120 Hz) are interpolated to IMU timestamps (200 Hz) using scipy's Slerp.
3. **Accelerometer negation**: `acc_true = -accel_meas`. TUM-VI records specific force (accelerometer output = [0,0,+g] at rest), while the project convention uses the gravity vector (acc_true = [0,0,-g] at rest, matching the synthetic data generator).
4. **Pseudo-bias computation**: `bias_true = omega_meas - omega_true`. This captures all systematic errors (bias + scale + misalignment + g-sensitivity), but is extremely noisy because `omega_true` is derived from MoCap differentiation.

### Limitations

1. **Pseudo-bias noise is extremely high**: The `bias_true` labels have std ≈ 1.4 rad/s, while actual gyro bias is ≈ 0.01 rad/s (100x signal-to-noise problem). This is because `omega_true` from MoCap quaternion differentiation amplifies noise. **All supervised learning approaches fail on raw converter output** (MLP: -981%, LSTM: -1052% improvement).

2. **Mitigation: GTSAM batch smoother**: Use `scripts/smooth_tumvi.py` to apply factor-graph smoothing before training. This fuses MoCap priors with gyro between-factors via Levenberg-Marquardt optimization, producing much cleaner `omega_true` and `bias_true` labels.

3. **No temperature data**: TUM-VI does not include temperature measurements. We use a constant 25°C placeholder. Temperature-dependent bias models cannot be validated.

4. **Acceleration ground truth**: `acc_true` is the negated measured acceleration (not independent ground truth). Accelerometer calibration cannot be validated.

5. **MoCap coverage**: "room" sequences (room1-room6) have the best MoCap coverage. Other sequences may have gaps.

## Using Converted Data

After conversion, you can use the NPZ file like synthetic data:

```python
from mems_ai_calibration.dataset import NpzDataset

# Load converted TUM-VI data
dataset = NpzDataset.load("data/tumvi_room1.npz")

# Use with existing pipeline
from mems_ai_calibration.dataset import build_features_and_labels
X, y = build_features_and_labels(dataset, window=50, smooth=0.1)

# Train model
# ... (same as synthetic data workflow)
```

## Validation

The converter includes comprehensive tests that verify:

1. **SLERP interpolation**: Quaternions are correctly interpolated
2. **Omega computation**: Angular velocity is correctly derived from quaternions
3. **Constant rotation**: Recovers constant omega from synthetic constant rotation
4. **Stationary case**: Returns zero omega for stationary quaternions
5. **Output contract**: All NpzDataset fields are present and correctly shaped
6. **Unit norm preservation**: Interpolated quaternions remain unit quaternions

Run tests:
```bash
uv run pytest tests/test_tumvi_converter.py -v
```

## Recommended Sequences

All six "room" sequences have been downloaded, converted, and registered in `dataset_manifest.json`:

| Sequence | Samples | Duration | acc_z_mean | Notes |
|----------|---------|----------|------------|-------|
| **room1** | 28,116 | 141.0s | -9.76 | Primary test sequence |
| **room2** | 28,722 | 144.1s | -9.65 | |
| **room3** | 28,116 | 141.0s | -9.62 | |
| **room4** | 22,204 | 111.4s | -8.95 | Most dynamic motion |
| **room5** | 28,375 | 142.3s | -9.25 | |
| **room6** | 26,084 | 130.8s | -9.54 | |

For GTSAM-smoothed versions, run:
```bash
for i in 1 2 3 4 5 6; do
  uv run python scripts/smooth_tumvi.py \
    --input data/tumvi_room${i}.npz \
    --output data/tumvi_room${i}_gtsam.npz
done
```

## References

- [TUM-VI Dataset Paper](https://vision.in.tum.de/research/vslam/vi-database)
- [Savitzky-Golay Filter](https://en.wikipedia.org/wiki/Savitzky%E2%80%93Golay_filter)
- [Quaternion Kinematics](https://www.ashwinnarayan.com/post/how-to-integrate-quaternions/)
- [SLERP](https://en.wikipedia.org/wiki/Slerp)

## Citation

If you use TUM-VI data in your research, please cite:

```bibtex
@article{schubert2018tumvi,
  title={The TUM VI Benchmark for Evaluating Visual-Inertial Odometry},
  author={Schubert, David and Goll, Thore and Demmel, Nikolaus and Usenko, Vladyslav and St{\"u}ckler, J{\"o}rg and Cremers, Daniel},
  journal={arXiv preprint arXiv:1804.06120},
  year={2018}
}
```
