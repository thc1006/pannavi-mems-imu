# MEMS AI Calibration — Research Documentation Master Index

**Last Updated**: 2026-02-07
**Total Research Files**: 26 documents (~544 KB)
**Papers Cited**: 60+ (2019-2026)
**Coverage**: LSTM/RNN, TCN, Mamba/SSM, Transformer, Training, CV, EuRoC, OOD

---

## Quick Navigation

| I need to... | Start here |
|---|---|
| Understand LSTM SOTA for IMU | [Topic 1: LSTM/RNN Architecture](#topic-1-lstmrnn-architecture-sota) |
| Compare TCN vs Mamba vs Transformer | [Topic 2: Alternative Architectures](#topic-2-alternative-architectures-tcnmambatransformer) |
| Set up training pipeline properly | [Topic 3: Training Best Practices](#topic-3-training-best-practices) |
| Implement cross-validation correctly | [Topic 4: Cross-Validation](#topic-4-cross-validation) |
| Work with EuRoC dataset | [Topic 5: EuRoC MAV](#topic-5-euroc-mav-dataset) |
| Add OOD detection | [Topic 6: OOD Detection](#topic-6-ood-detection) |
| Survey HuggingFace / SOTA landscape | [Topic 7: SOTA Landscape](#topic-7-sota-landscape--huggingface) |
| Find a specific paper or citation | [Topic 8: Sources & Bibliography](#topic-8-sources--bibliography) |

---

## Topic 1: LSTM/RNN Architecture SOTA

> **13 papers** analyzed (TartanIMU, AirIMU, RoNIN, CTIN, iMoT, MambaIO, M2EIT, Attention-Conv-LSTM, denoise-imu-gyro, TinyGC-Net, Diffusion Bias, ALiMU, Hybrid CNN-LSTM)

| File | Size | Description |
|------|------|-------------|
| [`LSTM_RNN_SOTA_RESEARCH_2024-2026.md`](research/LSTM_RNN_SOTA_RESEARCH_2024-2026.md) | 39 KB | **Main reference** — 完整 13 篇論文架構與超參數規格 |
| [`ARCHITECTURE_COMPARISON_TABLE.md`](research/ARCHITECTURE_COMPARISON_TABLE.md) | 15 KB | **Quick lookup** — 所有架構並排比較表 |
| [`IMPLEMENTATION_EXAMPLES.md`](research/IMPLEMENTATION_EXAMPLES.md) | 28 KB | **Code patterns** — RoNIN/Attention-Conv-LSTM/MambaIO/TinyGC-Net 實作範例 |
| [`IMPLEMENTATION_SNIPPETS.md`](research/IMPLEMENTATION_SNIPPETS.md) | 22 KB | **Solutions** — LSTM failure mode 修復（Huber loss、gradient clipping、LayerNorm 等）|

### Key Numbers (LSTM/RNN)

| Paper | Architecture | Task | Improvement | Key Params |
|-------|-------------|------|-------------|------------|
| TartanIMU (CVPR 2025) | ResNet + LSTM + LoRA | Inertial positioning | 36% ATE | 1.1M trainable, 200 FPS |
| AirIMU (ICCV 2023) | LSTM + physics | Uncertainty propagation | 2x vs EKF | 256 hidden, NLL loss |
| RoNIN (ICRA 2020) | LSTM × 2 | Velocity prediction | Baseline ref | batch=72, LR=3e-4, 300 epochs |
| Attention-Conv-LSTM (2024) | Conv + LSTM + Attention | Gyro denoising | 57% | 3 conv layers, 128 LSTM |
| denoise-imu-gyro (RAL 2020) | Dilated CNN | Open-loop attitude | 23.4% | dilation=[1,2,4,8], 1D conv |
| TinyGC-Net (2024) | Depthwise separable CNN | MCU calibration | >LSTM | **180 params**, R²=0.9998 |

---

## Topic 2: Alternative Architectures (TCN/Mamba/Transformer)

> **TCN, Mamba/SSM, Transformer** — 完整文獻回顧與實作模板

| File | Size | Description |
|------|------|-------------|
| [`IMU_ARCHITECTURE_RESEARCH_2026.md`](research/IMU_ARCHITECTURE_RESEARCH_2026.md) | 35 KB | **完整文獻回顧** — 40+ 論文，TCN/Mamba/Transformer 深度分析 |
| [`ARCHITECTURE_IMPLEMENTATION_GUIDE.md`](research/ARCHITECTURE_IMPLEMENTATION_GUIDE.md) | 22 KB | **Code templates** — TCN/Mamba/Transformer 可直接使用的 PyTorch 程式碼 |
| [`RESEARCH_FINDINGS_SUMMARY.md`](research/RESEARCH_FINDINGS_SUMMARY.md) | 14 KB | **Executive summary** — 8 個關鍵發現 + 決策點 + 實作路線圖 |

### Architecture Selection Decision Tree

```
IF synthetic_data_only → MLP or TCN (fast iteration)
IF edge_deployment (MCU) → TinyGC-Net (180 params) or Mamba (100K)
IF multi_modal_fusion (acc+gyro+temp) → Transformer (multi-head attention)
IF cross_platform_generalization → Foundation Model (TartanIMU)
IF inference_latency < 10ms → TCN or Mamba
IF sequence_length > 10K → Mamba (linear O(N))
```

### Key Comparison

| Architecture | Params | Training Speed | Latency | Maturity |
|---|---|---|---|---|
| TCN | 100K-1M | 2-3x vs LSTM | 5-10 ms | High (2024-2025 proven) |
| Mamba/SSM | 100-200K | ~LSTM | 5-20 ms | Medium (arXiv only, no CVPR) |
| Transformer | 3-5M | 0.5x vs LSTM | 20-100 ms | High (CTIN AAAI 2022) |

---

## Topic 3: Training Best Practices

> **Production-grade** ML training pipeline — loss function、LR schedule、augmentation、regularization

| File | Size | Description |
|------|------|-------------|
| [`PRODUCTION_TRAINING_PRACTICES.md`](research/PRODUCTION_TRAINING_PRACTICES.md) | 24 KB | **Pipeline guide** — 完整訓練流程最佳實踐 |
| [`TRAINING_HYPERPARAMETERS_REFERENCE.md`](research/TRAINING_HYPERPARAMETERS_REFERENCE.md) | 24 KB | **Hyperparameter ref** — PyTorch code templates + 推薦數值 |

### Recommended Hyperparameters (Research Consensus)

| Parameter | Recommended | Source |
|-----------|------------|--------|
| Optimizer | AdamW (weight_decay=1e-4) | Multiple papers |
| Learning rate | 3e-4 (LSTM), 1e-3 (MLP) | RoNIN, TartanIMU |
| LR scheduler | Cosine + linear warmup (5-10 epochs) | PyTorch best practice |
| Gradient clipping | 1.0 (L2 norm) | RoNIN, AirIMU |
| Dropout | 0.2-0.3 (variational for RNN) | Gal & Ghahramani 2016 |
| Normalization | LayerNorm (NOT BatchNorm for RNN) | Ba et al. 2016 |
| Epochs | 150-300 | RoNIN (300), CTIN (200) |
| Early stopping | patience=10-20 | Standard |
| Batch size | 64-128 | RoNIN (72) |
| Sequence length | 100-200 (0.5-1.0s @ 200Hz) | RoNIN, TartanIMU |
| Loss function | Huber (delta=1.0) or MSE+NLL | AirIMU (NLL), denoise-imu-gyro |

---

## Topic 4: Cross-Validation

> **LOSO (Leave-One-Sequence-Out)** — data leakage 防範、報告標準、TUM-VI 專用指南

| File | Size | Description |
|------|------|-------------|
| [`CROSS_VALIDATION_BEST_PRACTICES.md`](research/CROSS_VALIDATION_BEST_PRACTICES.md) | 29 KB | **Main guide** — 完整 LOSO-CV 實作指南（含 code） |
| [`CV_QUICK_REFERENCE.md`](research/CV_QUICK_REFERENCE.md) | 6 KB | **Cheat sheet** — 一頁速查表（可列印） |
| [`README_CV_RESEARCH.md`](research/README_CV_RESEARCH.md) | 15 KB | **Navigation** — 文件導覽 |
| [`RESEARCH_MATRIX_2024_2026.md`](research/RESEARCH_MATRIX_2024_2026.md) | 16 KB | **Literature matrix** — 40+ 論文分類與比較 |

### Golden Rules

1. **LOSO + Post-Split + Global Norm** = 安全的交叉驗證
2. **Report Mean +/- Std + 95% CI** = 可發表的結果
3. **Measure Generalization Gap** = 理解 domain shift

### Key Citation: arXiv:2512.06932 (Dec 2025)
> 10-fold CV exhibits RMSE Gain up to 20.5%; 2-way split < 5%. Leakage is the #1 silent killer.

---

## Topic 5: EuRoC MAV Dataset

> **ADIS16448 @ 200Hz** — Vicon GT bias (columns 11-16)、數據處理、最佳實踐

| File | Size | Description |
|------|------|-------------|
| [`EUROC_BEST_PRACTICES.md`](research/EUROC_BEST_PRACTICES.md) | 25 KB | **完整指南** — EuRoC 數據格式、處理流程、常見陷阱 |
| [`EUROC_QUICK_REFERENCE.md`](research/EUROC_QUICK_REFERENCE.md) | 10 KB | **Quick reference** — 序列列表、數據 schema、常用指令 |
| [`README_EUROC_RESEARCH.md`](research/README_EUROC_RESEARCH.md) | 10 KB | **Navigation** — EuRoC 研究文件導覽 |

### EuRoC Key Facts

- 5 Vicon room sequences used: V1_02, V1_03, V2_01, V2_02, V2_03
- GT bias from Vicon state_groundtruth (columns 11-16), std ~0.033 rad/s
- **42x cleaner** than TUM-VI pseudo-bias labels
- MLP achieves **98%+** improvement, LSTM achieves **99.7%**

---

## Topic 6: OOD Detection

> **MC Dropout + Soft OOD** — uncertainty quantification、variance-modulated ESKF

| File | Size | Description |
|------|------|-------------|
| [`OOD_DETECTION_RESEARCH.md`](research/OOD_DETECTION_RESEARCH.md) | 42 KB | **完整研究** — MC Dropout、ensemble、spectral methods |
| [`OOD_QUICK_REFERENCE.md`](research/OOD_QUICK_REFERENCE.md) | 5 KB | **Quick reference** — 實作速查 |

### Key Insight
- **Hard OOD fallback (hold-last/zero-bias)**: HARMFUL — bias discontinuity corrupts integration
- **Soft OOD (variance → noise_std scaling)**: WORKS — best synthetic result (2.22°, 87.1%)

---

## Topic 7: SOTA Landscape & HuggingFace

> **Foundation models, Mamba, diffusion** — HuggingFace 資源、SOTA 全景

| File | Size | Description |
|------|------|-------------|
| [`RESEARCH_FINDINGS.md`](research/RESEARCH_FINDINGS.md) | 25 KB | **HuggingFace research** — 模型、資料集、論文搜尋結果 |
| [`SOTA_COMPARISON_TABLE.md`](research/SOTA_COMPARISON_TABLE.md) | 13 KB | **SOTA comparison** — 全架構 TRL/性能/適用場景比較 |

### Technology Readiness

| Technology | TRL | Status |
|---|---|---|
| MLP Bias Predictor | 6-7 | 學術驗證充分 |
| LSTM/TCN | 5-6 | 研究成熟 |
| Hybrid ML+EKF | 6 | 航太界無飛行遺產 |
| Foundation Model + LoRA | 5 | TartanIMU (CVPR 2025) |
| Mamba SSM | 4 | MambaIO (Nov 2025) |
| Commercial on-chip ML IMU | 7-8 | STMicro ISPU 已量產 |

---

## Topic 8: Sources & Bibliography

> **60+ papers** — 完整引用、BibTeX、arXiv 連結

| File | Size | Description |
|------|------|-------------|
| [`SOURCES.md`](research/SOURCES.md) | 14 KB | **Full bibliography** — BibTeX 格式引用 |
| [`RESEARCH_SUMMARY.md`](research/RESEARCH_SUMMARY.md) | 18 KB | **Overview** — 高層次總結 |
| [`README_RESEARCH_2026.md`](research/README_RESEARCH_2026.md) | 12 KB | **Overview** — 2026 研究總覽 |
| [`IMU_RESEARCH_INDEX.md`](research/IMU_RESEARCH_INDEX.md) | 12 KB | **Architecture index** — 架構分類索引 |
| [`RESEARCH_INDEX.md`](research/RESEARCH_INDEX.md) | 15 KB | **General index** — 通用研究索引 |

### Most-Cited Papers in This Project

| # | Paper | Venue | arXiv | Key Contribution |
|---|---|---|---|---|
| 1 | TartanIMU | CVPR 2025 | — | Foundation model, 36% ATE improvement |
| 2 | AirIMU | ICCV 2023 | — | Hybrid data-driven + kinematics |
| 3 | RoNIN | ICRA 2020 | — | LSTM baseline, batch=72, 300 epochs |
| 4 | denoise-imu-gyro | RAL 2020 | 2002.10718 | Dilated CNN, 23.4% improvement |
| 5 | CTIN | AAAI 2022 | — | Transformer + multi-head attention |
| 6 | MambaIO | arXiv 2025 | 2511.15645 | Mamba SSM, 8-15% ATE |
| 7 | TinyGC-Net | arXiv 2024 | 2403.02618 | 180 params, MCU deployment |
| 8 | Hidden Leaks (CV) | arXiv 2025 | 2512.06932 | RMSE Gain 20.5% from leakage |
| 9 | Rapid Gyro Calibration | arXiv 2024 | 2409.00488 | LeakyReLU CNN, 186.6 hrs data |
| 10 | iMoT | AAAI 2024 | — | Encoder-decoder, query particles |

---

## File Structure

```
docs/
├── INDEX.md                      ← THIS FILE (Master Index)
├── DESIGN.md                     ← 數學設計與座標系
├── ROADMAP.md                    ← 開發路線圖
├── LSTM_IMPLEMENTATION.md        ← LSTM 實作說明
├── HYBRID_ESKF.md                ← Hybrid ML+ESKF 設計
├── HYBRID_QUICK_START.md         ← Hybrid 快速開始
├── REGISTRY.md                   ← Dataset registry
├── TUMVI_INTEGRATION.md          ← TUM-VI 資料整合
├── RESOURCES.md                  ← 外部資源連結
├── AODT_INTEGRATION.md           ← AODT 整合（Phase 3）
├── ISAACSIM_INTEGRATION.md       ← Isaac Sim 整合（Phase 3）
├── SIONNA_INTEGRATION.md         ← Sionna 整合（Phase 3）
│
└── research/                     ← 所有研究調研文件（544 KB, 26 files）
    ├── LSTM_RNN_SOTA_RESEARCH_2024-2026.md    ← [Topic 1] Main LSTM review
    ├── ARCHITECTURE_COMPARISON_TABLE.md        ← [Topic 1] Side-by-side tables
    ├── IMPLEMENTATION_EXAMPLES.md              ← [Topic 1] Code from papers
    ├── IMPLEMENTATION_SNIPPETS.md              ← [Topic 1] Failure mode fixes
    ├── IMU_ARCHITECTURE_RESEARCH_2026.md       ← [Topic 2] TCN/Mamba/Transformer
    ├── ARCHITECTURE_IMPLEMENTATION_GUIDE.md    ← [Topic 2] Code templates
    ├── RESEARCH_FINDINGS_SUMMARY.md            ← [Topic 2] Executive summary
    ├── PRODUCTION_TRAINING_PRACTICES.md        ← [Topic 3] Training pipeline
    ├── TRAINING_HYPERPARAMETERS_REFERENCE.md   ← [Topic 3] Hyperparameters
    ├── CROSS_VALIDATION_BEST_PRACTICES.md      ← [Topic 4] LOSO-CV guide
    ├── CV_QUICK_REFERENCE.md                   ← [Topic 4] Cheat sheet
    ├── README_CV_RESEARCH.md                   ← [Topic 4] Navigation
    ├── RESEARCH_MATRIX_2024_2026.md            ← [Topic 4] Literature matrix
    ├── EUROC_BEST_PRACTICES.md                 ← [Topic 5] EuRoC guide
    ├── EUROC_QUICK_REFERENCE.md                ← [Topic 5] EuRoC quick ref
    ├── README_EUROC_RESEARCH.md                ← [Topic 5] EuRoC navigation
    ├── OOD_DETECTION_RESEARCH.md               ← [Topic 6] OOD research
    ├── OOD_QUICK_REFERENCE.md                  ← [Topic 6] OOD quick ref
    ├── RESEARCH_FINDINGS.md                    ← [Topic 7] HuggingFace research
    ├── SOTA_COMPARISON_TABLE.md                ← [Topic 7] SOTA comparison
    ├── SOURCES.md                              ← [Topic 8] Full bibliography
    ├── RESEARCH_SUMMARY.md                     ← [Topic 8] Overview
    ├── README_RESEARCH_2026.md                 ← [Topic 8] 2026 overview
    ├── IMU_RESEARCH_INDEX.md                   ← [Topic 8] Architecture index
    └── RESEARCH_INDEX.md                       ← [Topic 8] General index
```

---

## Reading Order (Recommended)

### 快速了解（30 min）
1. [`RESEARCH_FINDINGS_SUMMARY.md`](research/RESEARCH_FINDINGS_SUMMARY.md) — 8 個關鍵發現
2. [`CV_QUICK_REFERENCE.md`](research/CV_QUICK_REFERENCE.md) — CV 速查
3. [`SOTA_COMPARISON_TABLE.md`](research/SOTA_COMPARISON_TABLE.md) — SOTA 全景

### 深度研究（2-3 hours）
1. [`LSTM_RNN_SOTA_RESEARCH_2024-2026.md`](research/LSTM_RNN_SOTA_RESEARCH_2024-2026.md) — 13 篇論文
2. [`IMU_ARCHITECTURE_RESEARCH_2026.md`](research/IMU_ARCHITECTURE_RESEARCH_2026.md) — TCN/Mamba/Transformer
3. [`PRODUCTION_TRAINING_PRACTICES.md`](research/PRODUCTION_TRAINING_PRACTICES.md) — 訓練流程
4. [`TRAINING_HYPERPARAMETERS_REFERENCE.md`](research/TRAINING_HYPERPARAMETERS_REFERENCE.md) — 超參數

### 實作參考（按需查閱）
- [`IMPLEMENTATION_EXAMPLES.md`](research/IMPLEMENTATION_EXAMPLES.md) — 論文程式碼
- [`ARCHITECTURE_IMPLEMENTATION_GUIDE.md`](research/ARCHITECTURE_IMPLEMENTATION_GUIDE.md) — 架構模板
- [`IMPLEMENTATION_SNIPPETS.md`](research/IMPLEMENTATION_SNIPPETS.md) — 修復模式

---

**Document Status**: Complete — 8 topics, 26 files, 544 KB, 60+ papers
**Last Updated**: 2026-02-07
