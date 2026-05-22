# TartanIMU Integration Report

## 🔍 Search Results Summary

### TartanIMU References Found

**Key Files:**
- `src/mems_ai_calibration/pretrain.py` - Masked IMU Modeling implementation inspired by TartanIMU
- `scripts/pretrain_foundation.py` - Pretraining script
- `scripts/finetune_foundation.py` - LoRA fine-tuning script
- `scripts/evaluate_foundation_drift.py` - Evaluation script
- `README.md`, `docs/ROADMAP.md` - Documentation mentioning TartanIMU

### TartanIMU Dataset Information

**Source:** HuggingFace Hub  
**Dataset URL:** https://huggingface.co/datasets/raphael-blanchard/TartanIMU  
**Paper:** TartanIMU (CVPR 2025)  
**Performance:** +36% improvement with Foundation Model + LoRA  

**Status:** ⚠️ **NOT YET EVALUATED** (listed in Phase 3 remaining tasks)

---

## 📂 Available Pretrained Weights

### Local Model Checkpoints

**Location Pattern:** `runs/*/model.pt`

**Available Models:**
```
runs/lora_sweep_r4_a8_lr5e5_e20_s005/finetune_tumvi_room*/model.pt
runs/exp_huber_tumvi/{lstm,mlp,tcn}_{mse,huber*}/model.pt
runs/cv_euroc_{lstm,mlp,tcn}/*/model.pt
runs/cv_tumvi_{lstm,mlp}/*/model.pt
```

**No TartanIMU pretrained weights found locally** - needs download from HuggingFace

---

## 🚀 Evaluation Commands

### 1. Pretrain Foundation Model (from scratch)

```bash
# Basic pretraining on local data
uv run python scripts/pretrain_foundation.py \
    --data-dir data \
    --outdir runs/pretrain_foundation \
    --epochs 50 \
    --lr 1e-3 \
    --batch-size 64 \
    --seq-len 200 \
    --d-model 128 \
    --n-heads 4 \
    --n-layers 4 \
    --mask-ratio 0.15 \
    --num-workers 20
```

**Output:** `runs/pretrain_foundation/pretrained.pt`

### 2. Fine-tune with LoRA

```bash
# Fine-tune pretrained model on specific dataset
uv run python scripts/finetune_foundation.py \
    --pretrained runs/pretrain_foundation/pretrained.pt \
    --data data/euroc_V1_02.npz \
    --outdir runs/finetune_euroc_V1_02 \
    --epochs 50 \
    --lr 1e-3 \
    --batch-size 64 \
    --seq-len 200 \
    --lora-rank 4 \
    --lora-alpha 8.0 \
    --label-denoise ema \
    --num-workers 20
```

**Label Denoising Options:**
- `--label-denoise ema` (default, exponential moving average)
- `--label-denoise savgol` (Savitzky-Golay filter)
- `--label-denoise none` (no denoising)

**Output:** `runs/finetune_euroc_V1_02/model.pt`

### 3. Evaluate Foundation Model

```bash
# Evaluate fine-tuned model on drift reduction
uv run python scripts/evaluate_foundation_drift.py \
    --config configs/foundation_eval.yaml \
    --data data/euroc_V1_02.npz \
    --ckpt runs/finetune_euroc_V1_02/model.pt \
    --outdir runs/eval_foundation_euroc \
    --device auto
```

**Output Files:**
- `runs/eval_foundation_euroc/metrics.json`
- Attitude error plots (if enabled in config)

### 4. Compare Models

```bash
# Compare multiple models statistically
uv run python scripts/compare_models.py \
    --baseline runs/baseline/metrics.json \
    --model1 runs/finetune_euroc/metrics.json \
    --model2 runs/other_model/metrics.json
```

---

## 📊 Available Datasets

**Local datasets in `data/`:**

**EuRoC MAV:**
- `euroc_V1_02.npz` (1.2 MB)
- `euroc_V1_03.npz` (1.4 MB)
- `euroc_V2_01.npz` (1.5 MB)
- `euroc_V2_02.npz` (1.6 MB)
- `euroc_V2_03.npz` (1.6 MB)

**TUM-VI:**
- `tumvi_room1.npz` (3.4 MB)
- `tumvi_room2.npz` (3.4 MB)
- `tumvi_room1_gtsam.npz` (3.4 MB) - GTSAM-smoothed labels
- `tumvi_room2_gtsam.npz` (3.4 MB)

---

## 🛠️ Makefile Shortcuts

### Quick Demo
```bash
make demo              # Generate data + train + eval
make gen               # Generate synthetic IMU data only
make train             # Train MLP bias predictor
make eval              # Evaluate trained model
```

### Custom Paths
```bash
make demo DATA=data/custom.npz RUN=runs/custom CFG=configs/custom.yaml
```

### Testing & Linting
```bash
make test              # Run pytest
make lint              # Run ruff linting
```

---

## 🔑 Key Configuration Files

### Foundation Model Config
**File:** `configs/foundation_eval.yaml`
```yaml
seed: 42
foundation:
  seq_len: 200
  d_model: 128
  n_heads: 4
  n_layers: 4
train:
  device: auto
eval:
  plot: true
  device: auto
```

### Other Configs Available
- `configs/demo.yaml` - Demo MLP
- `configs/demo_lstm.yaml` - Demo LSTM
- `configs/euroc_mlp.yaml` - EuRoC MLP
- `configs/euroc_lstm.yaml` - EuRoC LSTM
- `configs/euroc_tcn.yaml` - EuRoC TCN
- `configs/tumvi_*.yaml` - TUM-VI variants
- `configs/multi_euroc_*.yaml` - Multi-dataset

---

## 📝 Implementation Details

### Foundation Model Architecture
- **Input:** 6-dim IMU (omega_meas[3], acc_true[3])
- **Encoder:** Transformer with [CLS] token, SDPA, pre-norm
- **Pretraining:** Masked IMU Modeling (15% masking)
- **Fine-tuning:** LoRA (rank 4, alpha 8.0)
- **Parameters:** ~241K-1.1M depending on config

### Masked IMU Pretraining
**Method:** Masked IMU Modeling (MIM)
- Randomly masks 15% of timesteps
- Trains model to predict original raw IMU values
- Inspired by BERT (masked language modeling) and MAE (masked autoencoders)

### LoRA Configuration
- **Target modules:** `["head", "input_proj"]`
- **Default rank:** 4
- **Default alpha:** 8.0
- **Zero-overhead merge** before saving for inference

---

## 🎯 Next Steps to Use TartanIMU

### Option 1: Download TartanIMU Pretrained Weights
```bash
# Install huggingface-hub if needed
pip install huggingface-hub

# Download TartanIMU dataset/weights
# (Requires implementing download script)
```

**Then evaluate:**
```bash
uv run python scripts/evaluate_foundation_drift.py \
    --config configs/foundation_eval.yaml \
    --data data/euroc_V1_02.npz \
    --ckpt path/to/tartanimu_weights.pt \
    --outdir runs/eval_tartanimu_euroc
```

### Option 2: Pretrain on Local Multi-Dataset
```bash
# Combine EuRoC + TUM-VI for pretraining
uv run python scripts/pretrain_foundation.py \
    --data-dir data \
    --outdir runs/pretrain_multi_dataset \
    --epochs 100 \
    --batch-size 128
```

### Option 3: Use Existing Trained Models
```bash
# Evaluate existing LoRA fine-tuned models
uv run python scripts/evaluate_foundation_drift.py \
    --config configs/foundation_eval.yaml \
    --data data/tumvi_room1.npz \
    --ckpt runs/lora_sweep_r4_a8_lr5e5_e20_s005/finetune_tumvi_room2/model.pt \
    --outdir runs/eval_existing_lora
```

---

## 📚 References

**Papers Cited:**
- TartanIMU (CVPR 2025) - Multi-dataset IMU pretraining
- BERT (Devlin et al. 2019) - Masked language modeling
- MAE (He et al. 2022) - Masked autoencoders
- arXiv:2410.07519 - MLP Bias Predictor (R²=0.9998)
- denoise-imu-gyro (RAL 2021) - LSTM/TCN denoising

**Dataset Sources:**
- TartanIMU: https://huggingface.co/datasets/raphael-blanchard/TartanIMU
- TUM-VI: https://cvg.cit.tum.de/data/datasets/visual-inertial-dataset
- EuRoC: https://projects.asl.ethz.ch/datasets/doku.php?id=kmavvisualinertialdatasets

---

## ⚠️ Current Status

**✅ Completed:**
- Foundation model architecture (IMUTransformerEncoder)
- Masked pretraining infrastructure (15% masking)
- LoRA framework with zero-overhead merge
- Multi-dataset pretraining support
- Evaluation scripts

**⏳ Remaining (Phase 3):**
- **TartanIMU pretrained weights evaluation** ← YOU ARE HERE
- Multi-dataset pretraining validation
- ONNX/TensorRT export for edge deployment
- Knowledge distillation
- Self-supervised PINN loss

