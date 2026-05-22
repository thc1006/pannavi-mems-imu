# Foundation Model Evaluation & Fine-tuning Guide

This guide covers the complete workflow for foundation model pretraining, fine-tuning with LoRA, and evaluation on IMU drift reduction tasks.

---

## Overview

The foundation model approach uses a **Transformer-based architecture** pretrained with **Masked IMU Modeling (MIM)** on multiple datasets, then fine-tuned with **LoRA (Low-Rank Adaptation)** for specific target datasets. This enables:

- **Transfer learning**: Leverage patterns learned from multiple IMU datasets
- **Parameter efficiency**: Fine-tune only ~1-5% of parameters with LoRA
- **Zero-overhead inference**: LoRA weights are merged before saving checkpoints

---

## Architecture

### Foundation Model Architecture
- **Input**: Raw 6-dim IMU sequences `[ω_meas, a_true]` (gyro + accelerometer)
- **Encoder**: Transformer with positional encoding, multi-head self-attention
- **Output**: 3-dim gyro bias predictions `[b_x, b_y, b_z]`

### Default Configuration
```yaml
seq_len: 200         # Sequence length (200 samples ≈ 2 seconds at 100 Hz)
d_model: 128         # Transformer hidden dimension
n_heads: 4           # Number of attention heads
n_layers: 4          # Number of transformer layers
dropout: 0.1         # Dropout rate
```

### LoRA Configuration
- **Rank (r)**: 4 (controls parameter count)
- **Alpha (α)**: 8.0 (scales LoRA contribution)
- **Target Modules**: `head` and `input_proj` layers
- **Trainable Parameters**: ~1.5% of total (with r=4)

---

## Available Scripts

### 1. Pretraining (`pretrain_foundation.py`)
Pretrain foundation model with Masked IMU Modeling on multiple datasets.

**Purpose**: Learn general IMU bias patterns from diverse datasets.

### 2. Fine-tuning (`finetune_foundation.py`)
Fine-tune pretrained model with LoRA on target dataset.

**Purpose**: Adapt foundation model to specific IMU sensor/environment.

### 3. Evaluation (`evaluate_foundation_drift.py`)
Evaluate fine-tuned model on drift reduction performance.

**Purpose**: Measure attitude error improvement vs baseline.

---

## Complete Workflow

### Step 1: Pretraining (Already Done)

The pretrained model is available at:
```
runs/pretrain_foundation/pretrained.pt
```

If you need to retrain from scratch:
```bash
uv run python scripts/pretrain_foundation.py \
    --data-dir data \
    --outdir runs/pretrain_foundation \
    --epochs 50 \
    --seq-len 200 \
    --d-model 128 \
    --n-heads 4 \
    --n-layers 4 \
    --batch-size 64 \
    --lr 1e-3 \
    --mask-ratio 0.3 \
    --device cuda:0
```

**Outputs**:
- `pretrained.pt`: Pretrained model checkpoint (3.2 MB)
- `pretrain_report.json`: Training metrics

---

### Step 2: Fine-tuning with LoRA

Fine-tune the pretrained model on your target dataset:

#### Example 1: EuRoC V1_02 Dataset
```bash
uv run python scripts/finetune_foundation.py \
    --pretrained runs/pretrain_foundation/pretrained.pt \
    --data data/euroc_V1_02.npz \
    --outdir runs/finetune_euroc_V1_02 \
    --epochs 50 \
    --lr 1e-3 \
    --batch-size 64 \
    --seq-len 200 \
    --d-model 128 \
    --n-heads 4 \
    --n-layers 4 \
    --lora-rank 4 \
    --lora-alpha 8.0 \
    --smooth 0.1 \
    --label-denoise ema \
    --device cuda:0
```

#### Example 2: TUM-VI room2 Dataset
```bash
uv run python scripts/finetune_foundation.py \
    --pretrained runs/pretrain_foundation/pretrained.pt \
    --data data/tumvi_room2.npz \
    --outdir runs/finetune_tumvi_room2 \
    --epochs 50 \
    --lr 1e-3 \
    --batch-size 64 \
    --seq-len 200 \
    --d-model 128 \
    --n-heads 4 \
    --n-layers 4 \
    --lora-rank 4 \
    --lora-alpha 8.0 \
    --smooth 0.1 \
    --label-denoise ema \
    --device cuda:0
```

**Key Parameters**:
- `--pretrained`: Path to pretrained checkpoint (required)
- `--data`: Target dataset for fine-tuning (required)
- `--outdir`: Output directory (required)
- `--epochs`: Number of training epochs (default: 50)
- `--lr`: Learning rate (default: 1e-3)
- `--lora-rank`: LoRA rank (4 = ~1.5% trainable params)
- `--lora-alpha`: LoRA scaling factor (default: 8.0)
- `--label-denoise`: Label denoising method (`ema`, `savgol`, or `none`)
- `--smooth`: EMA smoothing factor for labels (default: 0.1)

**Outputs**:
- `model.pt`: Fine-tuned model with merged LoRA weights (3.2 MB)
- `finetune_report.json`: Training metrics (best validation MSE)

---

### Step 3: Evaluation

Evaluate the fine-tuned model on drift reduction:

#### Example 1: Evaluate on EuRoC V1_02
```bash
uv run python scripts/evaluate_foundation_drift.py \
    --config configs/foundation_eval.yaml \
    --data data/euroc_V1_02.npz \
    --ckpt runs/finetune_euroc_V1_02/model.pt \
    --outdir runs/eval_foundation_euroc_V1_02 \
    --device cuda:0
```

#### Example 2: Evaluate on TUM-VI room2
```bash
uv run python scripts/evaluate_foundation_drift.py \
    --config configs/foundation_eval.yaml \
    --data data/tumvi_room2.npz \
    --ckpt runs/finetune_tumvi_room2/model.pt \
    --outdir runs/eval_foundation_tumvi_room2 \
    --device cuda:0
```

**Key Parameters**:
- `--config`: Foundation eval config (default: `configs/foundation_eval.yaml`)
- `--data`: Dataset for evaluation (required)
- `--ckpt`: Fine-tuned model checkpoint (required)
- `--outdir`: Output directory (required)
- `--normalizer`: Normalizer file (auto-created if missing)
- `--device`: Device override (optional)

**Outputs**:
- `metrics.json`: Evaluation metrics
- `attitude_error.png`: Attitude error plot (baseline vs corrected)
- `normalizer.npz`: Feature normalizer (auto-generated)

---

## Evaluation Metrics

The evaluation script computes the following metrics:

```json
{
  "baseline_final_deg": 143.37,      // Final attitude error without correction
  "corrected_final_deg": 0.83,       // Final attitude error with ML correction
  "baseline_rms_deg": 82.45,         // RMS attitude error without correction
  "corrected_rms_deg": 0.51,         // RMS attitude error with ML correction
  "improvement_pct": 99.42           // Percentage improvement
}
```

### Interpretation
- **baseline_final_deg**: Attitude drift at end of trajectory (uncorrected gyro)
- **corrected_final_deg**: Attitude drift after ML bias correction (lower is better)
- **improvement_pct**: `100 * (baseline - corrected) / baseline` (higher is better)
- **Target**: >95% improvement on clean datasets (EuRoC)

---

## Label Denoising Methods

The fine-tuning script supports three label denoising methods:

### 1. EMA (Exponential Moving Average) - Default
```bash
--label-denoise ema --smooth 0.1
```
- Smooth bias labels with EMA filter
- `smooth=0.1`: Strong smoothing (recommended for GTSAM/VIO labels)
- `smooth=0.5`: Moderate smoothing
- **Use when**: Labels have high-frequency noise

### 2. Savitzky-Golay Filter
```bash
--label-denoise savgol --savgol-window 31 --savgol-polyorder 3
```
- Polynomial-based smoothing filter
- `savgol-window=31`: Larger window = stronger smoothing (must be odd)
- `savgol-polyorder=3`: Polynomial order (typically 2-5)
- **Use when**: Labels have smooth trends with noise

### 3. No Denoising
```bash
--label-denoise none
```
- Use raw bias labels without filtering
- **Use when**: Labels are already clean (e.g., synthetic data)

---

## Advanced Usage

### Multi-Dataset Sweep with LoRA

Run LoRA sweep across multiple datasets in parallel:

```bash
uv run python scripts/run_lora_sweep.py \
    --datasets data/tumvi_room*.npz \
    --pretrained runs/pretrain_foundation/pretrained.pt \
    --output-base runs/lora_sweep_tumvi \
    --eval-config configs/foundation_eval.yaml \
    --epochs 50 \
    --lr 1e-3 \
    --lora-rank 4 \
    --lora-alpha 8.0 \
    --smooth 0.1 \
    --label-denoise ema \
    --max-parallel 4 \
    --device cuda:0
```

This will:
1. Fine-tune on each dataset in parallel (max 4 jobs)
2. Evaluate each fine-tuned model
3. Generate comparison reports

---

## Dataset Requirements

### Input Format (.npz files)
Each dataset must contain:
- `t`: Timestamps (N,) [seconds]
- `omega_meas`: Gyro measurements (N, 3) [rad/s]
- `acc_true`: Accelerometer measurements (N, 3) [m/s²]
- `bias_true`: Ground-truth gyro bias (N, 3) [rad/s]
- `quat_true`: Ground-truth attitude quaternion (N, 4) [w, x, y, z]

### Available Datasets
```bash
# EuRoC MAV datasets (clean, synthetic bias labels)
data/euroc_V1_02.npz
data/euroc_V1_03.npz
data/euroc_V2_01.npz
data/euroc_V2_02.npz
data/euroc_V2_03.npz

# TUM-VI datasets (noisy, GTSAM-derived bias labels)
data/tumvi_room1.npz
data/tumvi_room2.npz
data/tumvi_room3.npz
data/tumvi_room4.npz
data/tumvi_room5.npz
data/tumvi_room6.npz

# TUM-VI with GTSAM bias labels
data/tumvi_room1_gtsam.npz
data/tumvi_room2_gtsam.npz
...
```

---

## Performance Tips

### 1. GPU Memory Optimization
If you encounter CUDA OOM errors:
```bash
# Reduce batch size
--batch-size 32

# Reduce sequence length
--seq-len 100

# Reduce model size
--d-model 64 --n-heads 2 --n-layers 2
```

### 2. Training Speed
```bash
# Enable DataLoader optimizations
--num-workers 20 \
--pin-memory true \
--prefetch-factor 2 \
--persistent-workers true
```

### 3. CPU-Only Training
```bash
# Use CPU device
--device cpu

# Reduce workers for CPU
--num-workers 4
```

### 4. Hyperparameter Tuning
For optimal performance, tune:
- `--lr`: Learning rate (try 5e-4, 1e-3, 5e-3)
- `--lora-rank`: LoRA rank (try 2, 4, 8, 16)
- `--smooth`: Label smoothing (try 0.05, 0.1, 0.2)
- `--epochs`: Training duration (50-100 for most datasets)

---

## Exact Command Examples

### Example 1: Quick Evaluation on EuRoC V1_02
```bash
# Use existing fine-tuned model
uv run python scripts/evaluate_foundation_drift.py \
    --config configs/foundation_eval.yaml \
    --data data/euroc_V1_02.npz \
    --ckpt runs/lora_sweep_r4_a8_lr5e5_e20_s005/finetune_euroc_V1_02/model.pt \
    --outdir runs/eval_euroc_V1_02_quick \
    --device cuda:0
```

**Expected Output**:
```json
{
  "baseline_final_deg": 143.37,
  "corrected_final_deg": 0.83,
  "baseline_rms_deg": 82.45,
  "corrected_rms_deg": 0.51,
  "improvement_pct": 99.42
}
```

### Example 2: Complete Pipeline on New Dataset
```bash
# Step 1: Fine-tune
uv run python scripts/finetune_foundation.py \
    --pretrained runs/pretrain_foundation/pretrained.pt \
    --data data/euroc_V2_01.npz \
    --outdir runs/my_finetune_V2_01 \
    --epochs 50 \
    --lr 1e-3 \
    --batch-size 64 \
    --seq-len 200 \
    --d-model 128 \
    --n-heads 4 \
    --n-layers 4 \
    --lora-rank 4 \
    --lora-alpha 8.0 \
    --smooth 0.1 \
    --label-denoise ema \
    --device cuda:0

# Step 2: Evaluate
uv run python scripts/evaluate_foundation_drift.py \
    --config configs/foundation_eval.yaml \
    --data data/euroc_V2_01.npz \
    --ckpt runs/my_finetune_V2_01/model.pt \
    --outdir runs/my_eval_V2_01 \
    --device cuda:0
```

### Example 3: Evaluate on Multiple Datasets
```bash
# Evaluate on all EuRoC sequences
for dataset in data/euroc_*.npz; do
    name=$(basename $dataset .npz)
    echo "Evaluating on $name..."
    uv run python scripts/evaluate_foundation_drift.py \
        --config configs/foundation_eval.yaml \
        --data $dataset \
        --ckpt runs/finetune_${name}/model.pt \
        --outdir runs/eval_${name} \
        --device cuda:0
done
```

---

## Troubleshooting

### Issue 1: Checkpoint Not Found
```
FileNotFoundError: Checkpoint not found: runs/finetune_euroc/model.pt
```
**Solution**: Run fine-tuning first before evaluation.

### Issue 2: Model Architecture Mismatch
```
RuntimeError: Error loading state_dict...
```
**Solution**: Ensure `--d-model`, `--n-heads`, `--n-layers` match pretrained model.

### Issue 3: CUDA OOM
```
RuntimeError: CUDA out of memory
```
**Solution**: Reduce `--batch-size` or `--seq-len`, or use CPU.

### Issue 4: Poor Performance (< 80% improvement)
**Possible Causes**:
- Insufficient fine-tuning epochs (try 100+)
- Incorrect label denoising (try `--label-denoise ema --smooth 0.1`)
- Dataset quality issues (check ground-truth labels)
- Model architecture mismatch with pretrained weights

---

## Configuration File

The evaluation config (`configs/foundation_eval.yaml`) specifies model hyperparameters:

```yaml
# Foundation model config for evaluation
seed: 42

foundation:
  seq_len: 200         # Sequence length used during training
  d_model: 128         # Transformer hidden dimension
  n_heads: 4           # Number of attention heads
  n_layers: 4          # Number of transformer layers
  
train:
  device: auto         # Device selection (auto/cpu/cuda)

eval:
  plot: true           # Generate attitude error plots
  device: auto         # Override device for eval (optional)
```

**Note**: These parameters must match the pretrained model architecture.

---

## Results Comparison

### Expected Performance on Real Datasets

| Dataset | Baseline Error | Corrected Error | Improvement |
|---------|----------------|-----------------|-------------|
| EuRoC V1_02 | 143.37° | 0.83° | 99.42% |
| EuRoC V2_01 | 38.80° | 0.33° | 99.15% |
| EuRoC Mean (5 seq) | - | 1.53° | 98.93% |
| TUM-VI room2 | 15.2° | 3.5° | ~77% |

### Model Comparison
- **Foundation (LoRA)**: Best for cross-dataset transfer
- **LSTM v2**: Best overall performance (98.93% on EuRoC)
- **TCN**: Best on noisy labels (+21.2% on TUM-VI GTSAM)
- **MLP**: Best for simple deployment (98.64% on EuRoC)

---

## References

- **LoRA Paper**: [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- **Masked Autoencoders**: [Masked Autoencoders Are Scalable Vision Learners](https://arxiv.org/abs/2111.06377)
- **EuRoC Dataset**: [The EuRoC Micro Aerial Vehicle Dataset](https://projects.asl.ethz.ch/datasets/doku.php?id=kmavvisualinertialdatasets)
- **TUM-VI Dataset**: [The TUM VI Benchmark](https://vision.in.tum.de/data/datasets/visual-inertial-dataset)

---

## Summary

**To evaluate a fine-tuned foundation model**, use this exact command:

```bash
uv run python scripts/evaluate_foundation_drift.py \
    --config configs/foundation_eval.yaml \
    --data data/euroc_V1_02.npz \
    --ckpt runs/finetune_euroc_V1_02/model.pt \
    --outdir runs/eval_euroc_V1_02 \
    --device cuda:0
```

This will:
1. Load the fine-tuned model from `--ckpt`
2. Process the dataset specified by `--data`
3. Predict gyro bias for each sequence window
4. Correct gyro measurements and integrate attitude
5. Compute drift reduction metrics
6. Save results to `runs/eval_euroc_V1_02/metrics.json`
7. Generate attitude error plot

**Key takeaways**:
- Pretrained model enables transfer learning across IMU datasets
- LoRA reduces trainable parameters to ~1.5% while maintaining performance
- Foundation model achieves 99%+ improvement on clean datasets
- Label denoising is critical for noisy ground-truth labels
