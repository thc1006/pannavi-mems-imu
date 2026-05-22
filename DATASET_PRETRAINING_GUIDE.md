# Dataset Pretraining Guide

## Available Datasets Summary

### ✅ EuRoC MAV Dataset (5 sequences)
**Status**: All available with clean ground truth  
**Naming Convention**: `euroc_V{version}_{sequence}.npz`  
**Sample Rate**: 200 Hz (dt = 5.00 ms)  
**Total Duration**: 530.4 seconds (~8.8 minutes)  
**Total Samples**: 106,095

| Dataset Name | Samples | Duration | File Size |
|--------------|---------|----------|-----------|
| euroc_V1_02.npz | 16,701 | 83.5s | 1.10 MB |
| euroc_V1_03.npz | 20,932 | 104.7s | 1.39 MB |
| euroc_V2_01.npz | 22,401 | 112.0s | 1.45 MB |
| euroc_V2_02.npz | 23,091 | 115.4s | 1.53 MB |
| euroc_V2_03.npz | 22,970 | 114.8s | 1.53 MB |

**Data Keys**: `t`, `omega_true`, `omega_meas`, `acc_true`, `temp`, `quat_true`, `bias_true`

**Characteristics**:
- ✅ Clean, high-quality ground truth from motion capture system
- ✅ Well-suited for initial training and baseline models
- ✅ Used in all existing multi-dataset configs
- ✅ Recommended for pretraining foundation models

---

### ✅ TUM-VI Dataset (6 sequences, 2 versions)

#### Version 1: Original Ground Truth
**Status**: All available  
**Naming Convention**: `tumvi_room{1-6}.npz`  
**Sample Rate**: ~200 Hz (dt = 5.02 ms)  
**Total Duration**: 810.6 seconds (~13.5 minutes)  
**Total Samples**: 161,617

| Dataset Name | Samples | Duration | File Size |
|--------------|---------|----------|-----------|
| tumvi_room1.npz | 28,116 | 141.0s | 3.31 MB |
| tumvi_room2.npz | 28,722 | 144.1s | 3.36 MB |
| tumvi_room3.npz | 28,116 | 141.0s | 3.29 MB |
| tumvi_room4.npz | 22,204 | 111.4s | 2.60 MB |
| tumvi_room5.npz | 28,375 | 142.3s | 3.36 MB |
| tumvi_room6.npz | 26,084 | 130.8s | 3.05 MB |

#### Version 2: GTSAM Refined (⭐ **RECOMMENDED FOR TRAINING**)
**Status**: All available  
**Naming Convention**: `tumvi_room{1-6}_gtsam.npz`  
**Sample Rate**: ~200 Hz (dt = 5.02 ms)  
**Total Duration**: 810.6 seconds (~13.5 minutes)  
**Total Samples**: 161,617

| Dataset Name | Samples | Duration | File Size |
|--------------|---------|----------|-----------|
| tumvi_room1_gtsam.npz | 28,116 | 141.0s | 3.32 MB |
| tumvi_room2_gtsam.npz | 28,722 | 144.1s | 3.37 MB |
| tumvi_room3_gtsam.npz | 28,116 | 141.0s | 3.30 MB |
| tumvi_room4_gtsam.npz | 22,204 | 111.4s | 2.61 MB |
| tumvi_room5_gtsam.npz | 28,375 | 142.3s | 3.37 MB |
| tumvi_room6_gtsam.npz | 26,084 | 130.8s | 3.06 MB |

**Characteristics**:
- ⚠️ Original version has noisier ground truth (visual odometry drift)
- ✅ GTSAM version refined with factor graph optimization
- ⭐ **GTSAM version strongly recommended for training** (better label quality)
- ✅ Provides more diverse motion patterns than EuRoC
- ✅ Larger dataset size (3x more data than EuRoC)

---

## Combined Dataset Statistics

| Combination | Total Samples | Total Duration | Description |
|-------------|---------------|----------------|-------------|
| **EuRoC only** | 106,095 | 530.4s (~8.8 min) | Cleanest labels, baseline |
| **EuRoC + TUM-VI (original)** | 267,712 | 1341.0s (~22.4 min) | Mixed label quality |
| **EuRoC + TUM-VI (GTSAM)** | 267,712 | 1341.0s (~22.4 min) | ⭐ **Recommended** |
| **TUM-VI (GTSAM) only** | 161,617 | 810.6s (~13.5 min) | More diverse, larger |

---

## Existing Multi-Dataset Configurations

### 1. `configs/multi_euroc_mlp.yaml`
- **Model**: MLP  
- **Datasets**: All 5 EuRoC sequences  
- **Purpose**: Simple baseline with clean labels  
- **Training**: batch_size=512, MSE loss, no scheduler

### 2. `configs/multi_euroc_lstm.yaml`
- **Model**: LSTM v2 (with attention, residual, layer norm)  
- **Datasets**: All 5 EuRoC sequences  
- **Purpose**: Sequential learning with clean labels  
- **Training**: batch_size=64, AdamW + scheduler, MSE loss

### 3. `configs/multi_euroc_tcn.yaml`
- **Model**: TCN (Temporal Convolutional Network)  
- **Datasets**: All 5 EuRoC sequences  
- **Purpose**: Convolutional temporal modeling  
- **Training**: batch_size=64, AdamW + scheduler, MSE loss

### 4. `configs/multi_euroc_tumvi.yaml` ⭐
- **Model**: LSTM  
- **Datasets**: All 5 EuRoC + tumvi_room1_gtsam  
- **Purpose**: Combined training with weighted sampling  
- **Training**: batch_size=64, AdamW + scheduler, Huber loss  
- **Note**: TUM-VI weighted at 0.5 to account for noisier labels

---

## Recommended Dataset Lists for Pretraining

### Option 1: Conservative (EuRoC Only) ✅
**Best for**: Initial testing, baseline models, clean signal learning

```yaml
datasets:
  - name: euroc_V1_02
    path: data/euroc_V1_02.npz
    source: euroc
    weight: 1.0
  - name: euroc_V1_03
    path: data/euroc_V1_03.npz
    source: euroc
    weight: 1.0
  - name: euroc_V2_01
    path: data/euroc_V2_01.npz
    source: euroc
    weight: 1.0
  - name: euroc_V2_02
    path: data/euroc_V2_02.npz
    source: euroc
    weight: 1.0
  - name: euroc_V2_03
    path: data/euroc_V2_03.npz
    source: euroc
    weight: 1.0
```

**Glob Pattern**: `data/euroc_V*.npz`

---

### Option 2: Maximum Data (EuRoC + All TUM-VI GTSAM) ⭐ **RECOMMENDED**
**Best for**: Foundation model pretraining, maximum diversity, robust generalization

```yaml
datasets:
  # EuRoC (clean ground truth)
  - name: euroc_V1_02
    path: data/euroc_V1_02.npz
    source: euroc
    weight: 1.0
  - name: euroc_V1_03
    path: data/euroc_V1_03.npz
    source: euroc
    weight: 1.0
  - name: euroc_V2_01
    path: data/euroc_V2_01.npz
    source: euroc
    weight: 1.0
  - name: euroc_V2_02
    path: data/euroc_V2_02.npz
    source: euroc
    weight: 1.0
  - name: euroc_V2_03
    path: data/euroc_V2_03.npz
    source: euroc
    weight: 1.0
  
  # TUM-VI GTSAM (refined ground truth)
  - name: tumvi_room1_gtsam
    path: data/tumvi_room1_gtsam.npz
    source: tumvi
    weight: 0.75  # Slightly down-weight due to remaining noise
  - name: tumvi_room2_gtsam
    path: data/tumvi_room2_gtsam.npz
    source: tumvi
    weight: 0.75
  - name: tumvi_room3_gtsam
    path: data/tumvi_room3_gtsam.npz
    source: tumvi
    weight: 0.75
  - name: tumvi_room4_gtsam
    path: data/tumvi_room4_gtsam.npz
    source: tumvi
    weight: 0.75
  - name: tumvi_room5_gtsam
    path: data/tumvi_room5_gtsam.npz
    source: tumvi
    weight: 0.75
  - name: tumvi_room6_gtsam
    path: data/tumvi_room6_gtsam.npz
    source: tumvi
    weight: 0.75
```

**Glob Patterns**:
- EuRoC: `data/euroc_V*.npz`
- TUM-VI GTSAM: `data/tumvi_*_gtsam.npz`
- Combined: `data/euroc_V*.npz` + `data/tumvi_*_gtsam.npz`

---

### Option 3: TUM-VI Only (GTSAM)
**Best for**: Focused training on diverse motions, larger dataset size

```yaml
datasets:
  - name: tumvi_room1_gtsam
    path: data/tumvi_room1_gtsam.npz
    source: tumvi
    weight: 1.0
  - name: tumvi_room2_gtsam
    path: data/tumvi_room2_gtsam.npz
    source: tumvi
    weight: 1.0
  - name: tumvi_room3_gtsam
    path: data/tumvi_room3_gtsam.npz
    source: tumvi
    weight: 1.0
  - name: tumvi_room4_gtsam
    path: data/tumvi_room4_gtsam.npz
    source: tumvi
    weight: 1.0
  - name: tumvi_room5_gtsam
    path: data/tumvi_room5_gtsam.npz
    source: tumvi
    weight: 1.0
  - name: tumvi_room6_gtsam
    path: data/tumvi_room6_gtsam.npz
    source: tumvi
    weight: 1.0
```

**Glob Pattern**: `data/tumvi_*_gtsam.npz`

---

### Option 4: Hybrid Strategy (Split by Training Phase)
**Best for**: Progressive training with label quality awareness

**Phase 1 - Initial Training (Clean Labels)**:
```yaml
datasets:
  - EuRoC only (all 5 sequences)
```

**Phase 2 - Fine-tuning (Add Diverse Data)**:
```yaml
datasets:
  - EuRoC (weight: 1.0)
  - TUM-VI GTSAM room1-3 (weight: 0.75)
```

**Phase 3 - Full Pretraining**:
```yaml
datasets:
  - EuRoC (weight: 1.0)
  - TUM-VI GTSAM all rooms (weight: 0.75)
```

---

## Key Recommendations

### ✅ DO
1. **Use GTSAM-refined TUM-VI datasets** (`*_gtsam.npz`) for training
2. **Apply weights 0.75-0.8 for TUM-VI** to account for label noise
3. **Start with EuRoC-only** for baseline and validation
4. **Use combined EuRoC + TUM-VI GTSAM** for foundation model pretraining
5. **Leverage glob patterns** for easy dataset loading: `data/euroc_*.npz`, `data/tumvi_*_gtsam.npz`

### ❌ AVOID
1. **Don't use original TUM-VI** (`tumvi_room*.npz`) - use GTSAM versions instead
2. **Don't give equal weight** to EuRoC and TUM-VI - label quality differs
3. **Don't skip EuRoC** - it provides the cleanest ground truth for learning
4. **Don't use tumvi_static_imu.npz** for motion bias prediction (static data only)

---

## Dataset Manifest

All datasets are registered in `data/dataset_manifest.json` with metadata:
- `name`: Dataset identifier
- `path`: Relative path to .npz file
- `source`: Origin (euroc/tumvi/synthetic)
- `sha256`: File hash for verification
- `n_samples`: Total number of samples
- `duration_s`: Sequence duration in seconds
- `dt_s`: Sample time interval
- `has_bias_true`: Whether true bias labels are available

**Note**: Only TUM-VI sequences are currently in the manifest. EuRoC datasets exist but are not yet registered.

---

## Quick Reference Commands

### List all EuRoC datasets:
```bash
ls -1 data/euroc_*.npz
```

### List all TUM-VI GTSAM datasets:
```bash
ls -1 data/tumvi_*_gtsam.npz
```

### Verify dataset integrity:
```bash
uv run python -c "
import numpy as np
import sys
try:
    data = np.load('data/euroc_V1_02.npz')
    assert all(k in data.keys() for k in ['t', 'bias_true', 'omega_meas'])
    print('✓ Dataset valid')
except Exception as e:
    print(f'✗ Dataset invalid: {e}')
    sys.exit(1)
"
```

### Count total samples across datasets:
```bash
uv run python -c "
import numpy as np
import glob
total = sum(len(np.load(f)['t']) for f in glob.glob('data/euroc_*.npz'))
print(f'Total EuRoC samples: {total:,}')
"
```

---

## Training Configuration Template

```yaml
# Foundation model pretraining config
seed: 42

model_type: lstm  # or mlp, tcn

# Dataset specifications with recommended weights
datasets:
  # EuRoC sequences (clean labels)
  - {name: euroc_V1_02, path: data/euroc_V1_02.npz, source: euroc, weight: 1.0}
  - {name: euroc_V1_03, path: data/euroc_V1_03.npz, source: euroc, weight: 1.0}
  - {name: euroc_V2_01, path: data/euroc_V2_01.npz, source: euroc, weight: 1.0}
  - {name: euroc_V2_02, path: data/euroc_V2_02.npz, source: euroc, weight: 1.0}
  - {name: euroc_V2_03, path: data/euroc_V2_03.npz, source: euroc, weight: 1.0}
  
  # TUM-VI GTSAM sequences (refined labels, weighted)
  - {name: tumvi_room1_gtsam, path: data/tumvi_room1_gtsam.npz, source: tumvi, weight: 0.75}
  - {name: tumvi_room2_gtsam, path: data/tumvi_room2_gtsam.npz, source: tumvi, weight: 0.75}
  - {name: tumvi_room3_gtsam, path: data/tumvi_room3_gtsam.npz, source: tumvi, weight: 0.75}
  - {name: tumvi_room4_gtsam, path: data/tumvi_room4_gtsam.npz, source: tumvi, weight: 0.75}
  - {name: tumvi_room5_gtsam, path: data/tumvi_room5_gtsam.npz, source: tumvi, weight: 0.75}
  - {name: tumvi_room6_gtsam, path: data/tumvi_room6_gtsam.npz, source: tumvi, weight: 0.75}

train:
  batch_size: 64
  lr: 0.001
  epochs: 100
  val_split: 0.2
  optimizer_type: adamw
  weight_decay: 1.0e-4
  gradient_clip: 1.0
  use_scheduler: true
  warmup_epochs: 10
  early_stopping_patience: 15
  loss_fn: huber
  huber_delta: 0.005
  temporal_split: false
```

---

**Last Updated**: 2026-02-08  
**Total Available Datasets**: 17 files (5 EuRoC + 6 TUM-VI + 6 TUM-VI GTSAM)  
**Recommended for Pretraining**: 11 files (5 EuRoC + 6 TUM-VI GTSAM)
