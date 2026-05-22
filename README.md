# MEMS AI Calibration (PyTorch)

End-to-end AI-powered MEMS gyroscope calibration with pure software validation.

**Current Status**: Paper Complete (2,811 experiments, 8 pages IEEE, N=17 single-GPU validated)

**TLDR**: Train PyTorch models (MLP/LSTM/TCN/Transformer) to predict gyroscope bias, correct IMU measurements, and reduce attitude drift by up to 96% on real datasets. Our N=17 study shows dataset quality explains 97% of variance — not architecture choice.

---

## Quick Start (5 minutes)

### Prerequisites

- Python 3.10+ (3.12 recommended)
- CPU-only supported (GPU optional for faster training)
- [uv](https://docs.astral.sh/uv/) package manager (10-100x faster than pip)

### Installation

```bash
# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone and setup
git clone https://github.com/thc1006/pannavi-mems-imu.git
cd pannavi-mems-imu
uv venv .venv --python 3.12
uv sync
```

### Run Demo

```bash
# One-line demo (generates synthetic IMU, trains MLP, evaluates drift)
PY="uv run python" make demo
```

**Output**:
- `data/demo_imu.npz`: Synthetic IMU dataset (120s trajectory)
- `runs/demo/model.pt`: Trained MLP bias predictor
- `runs/demo/metrics.json`: Performance metrics (84.4% improvement)
- `runs/demo/attitude_error.png`: Attitude error plot

---

## Key Results

### Unified Baseline (N=17 seeds, single-GPU, unsmoothed labels)

**EuRoC** (clean labels, Friedman χ²=32.29, p<0.001):

| # | Model | Improvement | 95% CI | Params |
|---|-------|-------------|--------|--------|
| 1 | **TCN** | 96.19 ± 0.19% | [96.1, 96.3] | 241K |
| 2 | LSTM | 95.80 ± 0.32% | [95.6, 96.0] | 60.5K |
| 3 | Transformer | 95.63 ± 0.48% | [95.4, 95.9] | 531K |
| 4 | MLP | 95.26 ± 0.26% | [95.1, 95.4] | 5.6K |

**TUM-VI** (noisy labels, Friedman χ²=12.04, p=0.007):

| # | Model | Improvement | 95% CI |
|---|-------|-------------|--------|
| 1 | **LSTM** | 21.57 ± 6.72% | [18.4, 24.8] |
| 2 | Transformer | 15.99 ± 12.18% | [10.2, 21.8] |
| 3 | TCN | 14.68 ± 10.46% | [9.7, 19.6] |
| 4 | MLP | 11.08 ± 7.09% | [7.7, 14.5] |

### Statistical Analysis

- **Variance decomposition**: Dataset explains **97.03%**, model architecture only **0.23%**
- **EuRoC**: 5/6 pairwise differences significant (Nemenyi CD=1.14)
- **TUM-VI**: Only LSTM--MLP significant; #2-#4 indistinguishable
- **Iso-parameter**: Architecture diff < 1pp when capacity equalized (5K/60K tiers)
- SO(3) log-map quaternion differentiation: 9.4x noise reduction vs finite difference

---

## Architecture

This repository implements a complete AI calibration pipeline with multiple model architectures and evaluation frameworks.

### Implemented Models

1. **MLP** (Multi-Layer Perceptron) — 5,571 params
   - Architecture: [64, 64] hidden layers, 18-dim features
   - N=17: EuRoC 95.26%, TUM-VI 11.08%
   - Best for: Simple calibration, embedded deployment

2. **LSTM** (Bidirectional LSTM with enhancements) — 60,548 params
   - Architecture: BiLSTM with LayerNorm, Residual, Attention pooling
   - N=17: EuRoC 95.80%, **TUM-VI 21.57% (best)**
   - Best for: Noisy-label temporal bias prediction

3. **TCN** (Temporal Convolutional Network) — 241,252 params
   - Architecture: 5 blocks, dilated convolutions, RF=125
   - N=17: **EuRoC 96.19% (best)**, TUM-VI 14.68%
   - Best for: Clean-label tasks, highest consistency (lowest std)

4. **Transformer** (IMU Transformer Encoder) — 530,947 params
   - Architecture: [CLS] token, SDPA, pre-norm, 4 heads
   - N=17: EuRoC 95.63%, TUM-VI 15.99%
   - Best for: Moderate complexity, good EuRoC/TUM-VI balance

### Hybrid Estimation

- **ESKF** (Error-State Kalman Filter): Physics-based baseline
- **Hybrid ML+ESKF**: Combines ML bias prediction with ESKF smoothing
- Performance: +70.5% on TUM-VI (best on noisy labels)

### Safety Features

- **OOD Detection**: MC Dropout ensemble + Mahalanobis distance
- **Soft Fallback**: Graceful degradation under distribution shift
- **Allan Variance**: IMU characterization (ARW, BI, RRW)

---

## Repository Structure

```
mems_ai_calibration_pytorch/
├── src/mems_ai_calibration/
│   ├── models/                   # Model architectures
│   │   ├── mlp.py                # MLP bias predictor
│   │   ├── lstm.py               # BiLSTM v1 + v2
│   │   ├── tcn.py                # Temporal Convolutional Network
│   │   ├── lora.py               # Low-rank adaptation framework
│   │   └── foundation.py         # IMU Transformer encoder
│   ├── filters/                  # State estimators
│   │   ├── eskf.py               # Error-State Kalman Filter
│   │   └── hybrid_eskf.py        # Hybrid ML+ESKF
│   ├── converters/               # Dataset adapters
│   │   ├── tumvi.py              # TUM-VI dataset converter
│   │   └── euroc.py              # EuRoC MAV dataset converter
│   ├── analysis/                 # Evaluation tools
│   │   ├── allan.py              # Allan variance analysis
│   │   └── robustness.py         # Multi-config robustness sweep
│   ├── dataset.py                # NPZ data contract + feature builder
│   ├── training.py               # Unified training pipeline
│   ├── evaluation.py             # Drift evaluation + plotting
│   ├── ood.py                    # OOD detection + soft fallback
│   ├── statistics.py             # Bootstrap CI, permutation tests
│   ├── multi_dataset.py          # Anti-leakage multi-dataset loader
│   ├── lr_finder.py              # Learning rate range test
│   └── pretrain.py               # Masked IMU pretraining
├── scripts/                      # Experiment orchestrators
│   ├── train_mlp_bias_predictor.py
│   ├── evaluate_drift.py
│   ├── cross_validate_euroc.py
│   ├── cross_validate_tumvi.py
│   ├── experiment_huber_tumvi.py
│   ├── experiment_multi_euroc.py
│   ├── compare_models_statistical.py
│   └── summarize_phase25.py
├── configs/                      # YAML configurations
│   ├── demo.yaml
│   ├── euroc_*.yaml              # EuRoC configs (MLP/LSTM/TCN)
│   ├── tumvi_*.yaml              # TUM-VI configs
│   └── multi_euroc_*.yaml        # Multi-dataset configs
├── docs/                         # Documentation
│   ├── DESIGN.md                 # System design and assumptions
│   ├── DATASETS.md               # Dataset documentation
│   ├── ROADMAP.md                # Development roadmap
│   ├── CODE_REVIEW_PHASE25.md    # Code quality review
│   ├── EXPERIMENT_TRACKING.md    # Experiment tracking design
│   └── RESEARCH/                 # Research findings
│       ├── BENCHMARK_PHASE2.md
│       ├── HUBER_LOSS_STUDY.md
│       └── ALLAN_VARIANCE_TUMVI.md
├── paper/                         # IEEE paper (LaTeX)
│   ├── main.tex                   # Main paper (8 pages)
│   ├── sec_*.tex                  # Paper sections
│   ├── tables/                    # LaTeX tables
│   ├── figures/                   # Paper figures (3)
│   └── N17_EXHAUSTIVE_ANALYSIS.md # N=17 deep analysis
├── supplementary/                 # Experiment archives
│   ├── INVENTORY.csv              # All experiments inventory
│   └── full_inventory_2410.csv    # Full 2,770 unique experiments
├── docs/tron_plan/                # TRON µT-Cal plan (3 pages A4)
├── tests/                         # Test suite (370 tests)
└── data/                          # Datasets (excluded from git)
    ├── demo_imu.npz              # Demo synthetic dataset
    ├── euroc_*.npz               # EuRoC MAV sequences (5)
    └── tumvi_*.npz               # TUM-VI room sequences (6)
```

---

## Development Roadmap

### Phase 1: MVP ✅
MLP bias predictor on synthetic data. 84.4% improvement baseline.

### Phase 2: Multi-Architecture + Real Data ✅
4 model architectures (MLP/LSTM/TCN/Transformer), 2 real datasets (EuRoC/TUM-VI), Hybrid ESKF, OOD detection, GTSAM smoother, Allan variance, LOSO cross-validation. 284 tests.

### Phase 2.5: Training Infrastructure ✅
Configurable loss, statistical tests, multi-dataset loader, LoRA, TensorRT, LR finder, IMU Transformer. 370 tests.

### Paper ✅
IEEE 8-page paper with 2,811 experiments across 4 architectures, 2 datasets, 17 seeds, single-GPU per seed. 45 references. Strategy A: unsmoothed labels on RTX 3090/4080.

### Phase 3: Next Steps (Informed by Paper)
Paper conclusion: **label quality is the bottleneck** (97% variance), not architecture (<1%).
- ~~Room1 mitigation (beta-NLL)~~ — ❌ verified harmful (EuRoC -14.8pp, TUM-VI -2.2pp)
- Self-distillation (GTSAM teacher → raw student)
- Noise-robust loss (Rockafellian / ConFrag)
- Edge deployment (STM32N6570-DK via µT-Cal)

---

## Real Dataset Support

### TUM-VI Visual-Inertial Dataset

- 6 room sequences (handheld, ~50s each)
- 111.4 hours static calibration data
- 200 Hz BMI160 IMU, 120 Hz MoCap ground truth
- SO(3) log-map quaternion differentiation (9.4x noise reduction)

**Download**: https://cvg.cit.tum.de/data/datasets/visual-inertial-dataset

### EuRoC MAV Dataset

- 5 sequences (quadrotor, varying difficulty)
- 200 Hz ADIS16448 IMU, Laser/MoCap fusion
- Clean ground truth labels (42x less noise than TUM-VI)

**Download**: https://projects.asl.ethz.ch/datasets/doku.php?id=kmavvisualinertialdatasets

---

## Testing

```bash
# Run all tests (370 tests, ~15s)
uv run pytest

# Run specific test module
uv run pytest tests/test_lstm.py

# Code quality checks
uv run ruff check .
```

**Test Coverage**: 370 tests across 25+ modules
- Core: dataset, training, evaluation, kinematics
- Models: MLP, LSTM, TCN, LoRA, foundation
- Filters: ESKF, hybrid
- Analysis: Allan, robustness, statistics, OOD
- Infrastructure: multi-dataset, LR finder, cross-validation

---

## Key Findings (Paper Contributions)

### 1. Dataset Quality Dominates Architecture Choice

N=17 single-GPU study: dataset explains **97.03%** of variance, model architecture only **0.23%**. The D×M interaction (0.20%) is negligible.

### 2. Rankings Reverse Between Datasets

EuRoC (clean labels): TCN > LSTM > Trans > MLP. TUM-VI (noisy labels): LSTM > Trans > TCN > MLP. Preprocessing choice (unsmoothed vs EMA) can reverse TUM-VI rankings entirely.

### 3. PINN SO(3) Regularization — Inconclusive

Shuffle confound explains 87.2% of observed PINN harm. Pure PINN effect is +1.22pp (slightly positive). Needs shuffle-controlled re-run to confirm.

### 4. Room1 Pathology

136/136 experiments produce negative improvement on TUM-VI room1. Corrected drift 87--126° from 4.1° baseline. Room1 is concept drift (label shift), not input-space OOD.

### 5. Small Samples Mislead

N=5 → N=17 reversed TUM-VI #2 ranking and revealed lucky seed bias. EuRoC significant pairs increased from 1/6 to 5/6.

---

## Hardware Requirements

### Development

- CPU: Any modern x86_64 or ARM64
- RAM: 8GB minimum, 16GB recommended
- GPU: Optional (CUDA 11.8+ or ROCm 5.4+)

### Tested Platforms

- Ubuntu 24.04 LTS (x86_64, aarch64)
- NVIDIA DGX Spark (GB10, CUDA 13.0, 128GB UMA)
- macOS 14+ (Apple Silicon)

---

## External Integration (Future)

### AODT (Automotive Over-the-air Device Test)

- ClickHouse SQL interface for CIR/CFR features
- H5 I/Q dump processing for radio-assisted calibration
- See: docs/AODT_INTEGRATION.md (Gate C - requires access)

### Sionna RT (Ray Tracing)

- Differentiable channel impulse response generation
- Radio map-assisted dead reckoning
- See: docs/SIONNA_INTEGRATION.md (Gate B)

### Isaac Sim (Physics Simulation)

- IMU sensor simulation with realistic noise models
- Filter width and sensor period tuning
- See: docs/ISAACSIM_INTEGRATION.md

---

## Citation

If you use this repository in your research, please cite:

```bibtex
@software{mems_ai_calibration_2026,
  title = {MEMS AI Calibration: Deep Learning for Gyroscope Bias Prediction},
  author = {THC1006},
  year = {2026},
  url = {https://github.com/thc1006/mems_ai_calibration_pytorch},
  note = {2,811 experiments, 4 architectures, N=17 single-GPU validated}
}
```

---

## License

MIT License - See LICENSE file for details.

---

## Acknowledgments

- TUM-VI Dataset: Technical University of Munich
- EuRoC Dataset: ETH Zurich ASL
- SO(3) Differentiation: Inspired by GTSAM navigation library
- Statistical Methods: Bootstrap CI implementation based on scipy.stats
