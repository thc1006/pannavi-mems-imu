# ADR-003: Phase 3+ Self-Supervised & Foundation Strategy

## Status
Accepted (2026-03-19)

## Context

### 已完成工作
本 repo 累計 **2,811 paper experiments + 3,306 supplementary experiments + Phase 3 ~78 experiments**。
Paper（8 pages IEEE, N=17 single-GPU validated）已完成，核心發現：

1. **Dataset/label quality 解釋 97.03% variance**，model architecture 僅 0.23%
2. **PINN SO(3) regularization 待確認**（390+76 experiments; shuffle confound 87.2%）
3. **Small-corpus MIM pretrain（22 min）有害**：scratch > pretrained_full > pretrained_lora
4. **Label denoising（EMA/Savgol）on raw TUM-VI 有害**：raw_none 20.40% 最佳
5. TUM-VI 21.57% (LSTM) improvement 是瓶頸（vs EuRoC 96%），root cause 是 label noise

### Phase 3 WI-1~6 結論（2026-03-19）

| WI | 結果 | 教訓 |
|----|------|------|
| WI-1 Demo Fix | 72.96% (≥70% PASS) | epochs 8→80 足矣 |
| WI-2 Pretrain DataLoader | ✅ 5 tests | IMUSequenceDataset 完成 |
| WI-3 Foundation Pretrain | best_loss=0.0245 | 42.5s on 3090 |
| WI-4 Foundation Finetune | scratch >> pretrained | **22 min 語料不足，需 ≥10 hours** |
| WI-5 Gravity Loss | ✅ 7 tests | 實作完成，**尚未在真實資料評估** |
| WI-6 Label Ablation | raw_none 最佳 | denoising 有害，GTSAM 過度約束 |

### 2025-2026 文獻調研（60+ 篇）

**最關鍵發現**：

| 論文 | 會議 | 核心洞見 |
|------|------|---------|
| **MoE-Gyro** | NeurIPS 2025 | Self-supervised dual-branch + FFT 增強，BI 降低 98.4%，**無需 GT labels** |
| **PiDR** | Klein 2026 | 用 strapdown INS 運動方程（非幾何約束）做 physics loss，**解釋了我們 PINN 失敗的原因** |
| **EqNIO** | ICLR 2025 | 重力等變內建於架構（canonical frame mapping），非 loss term |
| **TartanIMU** | CVPR 2025 | 100+ 小時跨平台預訓練，+36% ATE，LoRA 200 FPS |
| **PRIMUS** | ICASSP 2025 | 單模態自監督會 collapse（10-15%），需多模態對齊，**10% data（~35h）足夠** |
| **IONext** | 2025 | 純 CNN 打敗 Transformer（獨立驗證我們 TCN > Trans） |
| **Diffusion-Bias** | ICRA 2025 | TCN encoder + conditional diffusion denoiser，EuRoC PRMSE 0.0475 |
| **LaMAria** | ICCV 2025 | 63 seq 1kHz IMU + cm-accuracy GT，新大規模資料集 |

**PINN 失敗根因**：
- 我們用 **幾何約束**（quaternion norm ||q||=1）→ trivially satisfiable，提供 0 有用梯度
- PiDR 用 **動力學約束**（strapdown INS EOM via auto-diff on collocation points）→ 74% 改善
- TransIMU SO(3) loss 有效是因為約束 **output rotation** on SO(3) manifold，不同於我們的 input regularizer

## Decision

### 採用方案：三軌並行 + GPU 分散式執行

```
Track A: Self-Supervised（繞過 label noise 瓶頸）
  ├── P3-A: MoE-Gyro style denoising
  ├── P3-B: Gravity loss real-data evaluation  ← 已有程式碼
  └── P3-E: PiDR strapdown INS loss

Track B: Foundation + Transfer（更大語料 + 更好遷移）
  ├── P3-D: TartanIMU weights + LoRA fine-tune
  ├── P3-F: EqNIO gravity-equivariant architecture
  └── P3-G: Expand pretrain corpus (OxIOD + LaMAria)

Track C: Deployment（邊緣推理 + TRON 競賽）
  ├── P3-C: ONNX export + INT8 verification
  └── P3-TRON: µT-Cal on STM32N6570-DK
```

### GPU 分配原則

| GPU | VRAM | 角色 | 理由 |
|-----|------|------|------|
| **3090** (local, 24GB) | 24GB | 開發主機 + 中型實驗 | 本機開發環境，interactive debugging |
| **5080** (16GB) | 16GB | 輕量 self-supervised | 記憶體較小，適合 MoE-Gyro（小模型）+ ONNX |
| **5090** (32GB) | 32GB | 大模型 + Foundation | 記憶體最大，TartanIMU LoRA + PiDR + 大語料 |

---

## 具體工作項目

### Tier 1：即刻啟動（Week 1-3）

#### P3-B: Gravity Loss 真實資料評估 → 3090
**優先級最高**：程式碼已寫好，只需跑實驗。

- 在 EuRoC (5-fold LOSO) + TUM-VI (6-fold LOSO) 上評估
- Config: `physics_loss="gravity"`, `gravity_loss_weight` sweep [0.01, 0.1, 0.5, 1.0]
- 4 weights × 2 datasets × 1 seed = 8 experiments（快速探索）
- 若有效 → 擴展至 5 seeds × 4 arch
- **預估時間**：2-4 小時（3090）
- **成功標準**：TUM-VI global_imp > 21.57%（超過 LSTM baseline）

#### P3-A: MoE-Gyro Self-Supervised Denoising → 5080
**最有前景的 self-supervised 方法**。

實作步驟：
1. Clone MoE-Gyro（github.com/2002-Pan/Moe-Gyro）研究其架構
2. 實作 dual-branch complementary masking（時域 + 頻域）
3. FFT-based data augmentation
4. 在 EuRoC + TUM-VI 上 self-supervised 訓練
5. 下游 bias estimation 評估

新檔案：
- `src/mems_ai_calibration/models/moe_gyro.py` — 架構
- `src/mems_ai_calibration/losses/self_supervised.py` — contrastive loss
- `scripts/run_moe_gyro.py` — 訓練腳本
- `tests/test_moe_gyro.py` — 測試

**預估時間**：1-2 週開發 + 1 天訓練
**成功標準**：TUM-VI 改善 > 30%（無需 GT labels）

#### P3-C: ONNX Export + INT8 → 5080 (空閒時)
**WI-7 延續**，用 5080 空閒時段跑。

1. Export TCN (EuRoC best) → ONNX
2. ONNX Runtime 推理驗證（max_abs_diff < 1e-5）
3. INT8 量化 + 精度驗證
4. 延遲量測（100 iterations）

新檔案：
- `scripts/export_best_model.py`
- `tests/test_onnx_export.py`

**預估時間**：0.5 天
**成功標準**：ONNX roundtrip max_abs_diff < 1e-5

### Tier 2：接續進行（Week 3-6）

#### P3-E: PiDR Strapdown INS Loss → 5090
**修正版 PINN**：用動力學方程（非幾何約束）。

核心區別：
```
❌ 我們的 PINN: L = ||q|| - 1  (trivially satisfied)
✅ PiDR:        L = ||ṡ - f(s, u_corrected)||²  (strapdown INS EOM)
```

實作步驟：
1. Differentiable strapdown INS integration (PyTorch)
2. Collocation-point physics residual
3. `physics_loss="pidr"` 整合至 training.py
4. Sweep: `pidr_loss_weight` [0.01, 0.1, 0.5]

新檔案：
- `src/mems_ai_calibration/losses/pidr.py` — strapdown INS loss
- `tests/test_pidr_loss.py`

**預估時間**：1 週開發 + 2 天實驗
**成功標準**：EuRoC > 95%，TUM-VI > 20%

#### P3-D: TartanIMU LoRA → 5090
**用 100+ 小時語料的預訓練模型**（vs 我們 22 min 失敗）。

1. 從 HuggingFace 下載 TartanIMU pretrained weights
2. Adapter: input_dim 對齊（TartanIMU 可能是不同 dim）
3. LoRA fine-tune (rank=4, alpha=8) on EuRoC + TUM-VI
4. 與 scratch transformer 比較

**預估時間**：1 週（含 weight 對齊調試）
**成功標準**：TUM-VI > scratch transformer (32.84%)
**5090 理由**：模型大（TartanIMU ~10M params），需 32GB VRAM

#### P3-F: EqNIO Gravity-Equivariant Architecture → 3090
**架構層面創新**：重力等變性內建。

1. 研究 EqNIO（github.com/RoyinaJayanth/EqNIO）
2. 提取 canonical frame mapping + equivariant layer 概念
3. 在我們的 MLP/TCN 上加 gravity-equivariant wrapper
4. LOSO CV 比較

**預估時間**：2 週（研究 + 實作）
**成功標準**：TUM-VI 改善 > 25%（超過 LSTM 21.57%）

### Tier 3：長期方向（Week 6+）

#### P3-G: 擴展預訓練語料
- OxIOD（158 seq, 42.5km）+ LaMAria（63 seq, 1kHz）+ RIDI
- 目標：≥10 hours（PRIMUS 論文建議的最低門檻）
- 重新跑 Foundation pretrain → LoRA fine-tune

#### P3-H: Diffusion-Based Bias Denoiser
- 參考 ICRA 2025 Zhou et al.
- TCN encoder + conditional diffusion (DDIM 25 steps)
- 生成式方法處理 label noise

#### P3-I: Knowledge Distillation
- EuRoC TCN (teacher, 95%) → 小型 MLP (student)
- Cross-dataset transfer: EuRoC teacher → TUM-VI student

### TRON Track（Deadline 2026-09-30）
- µT-Cal: MLP on STM32N6570-DK + µT-Kernel 3.0
- STM32N6 NPU: 600 GOPS INT8
- STEdgeAI CLI: ONNX → INT8 C code
- **依賴 P3-C (ONNX export)**

---

## GPU 任務分配總表

```
Week 1-3:
  3090 (local):  P3-B gravity loss eval (2-4h)
                 P3-F EqNIO research (ongoing)
  5080:          P3-A MoE-Gyro development + training
                 P3-C ONNX export (0.5 day)
  5090:          (standby for Tier 2, or assist P3-A if 5080 OOM)

Week 3-6:
  3090:          P3-F EqNIO implementation + eval
  5080:          P3-A MoE-Gyro continued / P3-C ONNX INT8
  5090:          P3-E PiDR INS loss + P3-D TartanIMU LoRA

Week 6+:
  All GPUs:      P3-G corpus expansion pretrain
                 P3-H Diffusion / P3-I Distillation
```

## SSH 連線 Quick Reference

```bash
# 5090 (32GB)
ssh 5090  # 或 ssh -p 5090 user@140.113.213.49
cd ~/w && source env/bin/activate
TORCHDYNAMO_DISABLE=1 nohup python scripts/xxx.py >> log_xxx.txt 2>&1 &

# 5080 (16GB)
ssh 5080  # internal workstation
TORCHDYNAMO_DISABLE=1 nohup python scripts/xxx.py >> log_xxx.txt 2>&1 &

# 3090 (local, 24GB)
TORCHDYNAMO_DISABLE=1 python scripts/xxx.py
```

## Consequences

### 正面
- **三軌並行**：Self-supervised (A,B,E) + Foundation (D,F,G) + Deployment (C,TRON) 分散風險
- **GPU 利用率最大化**：3 GPU 同時工作，互不阻塞
- **快速驗證**：P3-B（gravity loss eval）可在數小時內完成
- **科學貢獻**：若 MoE-Gyro 或 PiDR 有效，可作為 paper 續篇

### 負面 / 風險
- MoE-Gyro 是 denoising 而非 bias estimation，需適配
- TartanIMU weights 可能不公開或 input format 不相容
- PiDR strapdown INS 需要加速度計（已有 `acc_true`），但 numerical stability 存疑
- 5080 只有 16GB，大模型可能 OOM（fallback: 用 3090 或 5090）

### 決策不追求
- ⚠️ PINN SO(3) quaternion norm（shuffle confound 87.2%；控制後 +1.22pp，待 shuffle=ON 確認）
- ❌ 小語料 MIM pretrain（22 min 太少，需 ≥10h）
- ❌ Label denoising on raw data（破壞 bias dynamics）
- ❌ 更大模型（iso-parameter 已證實 architecture diff < 1pp）
- ❌ Mamba SSM（當前 MambaIO 改善僅 8-15%，且 deployment 複雜）
