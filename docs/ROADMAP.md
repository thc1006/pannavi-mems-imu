# Roadmap (updated 2026-03-24)

> 本路線圖最初基於 12 個平行研究代理的交叉驗證結果。Phase 1/2/2.5 已全部完成，
> Paper 已完成（2,811 experiments, 8 pages IEEE, Strategy A: single-GPU, unsmoothed labels）。

---

## Current State (2026-03-24)

| Phase | Status | Key Deliverable |
|-------|--------|----------------|
| **Phase 1** (MVP) | ✅ Complete | MLP 84.4% on synthetic |
| **Phase 2** (Multi-arch) | ✅ Complete | 4 arch, 2 datasets, Hybrid ESKF, 284 tests |
| **Phase 2.5** (Infrastructure) | ✅ Complete | Loss/Stats/LoRA/Foundation/TensorRT, 370 tests |
| **Paper** | ✅ Revised | IEEE 8 pages, 2,811 experiments, N=17 single-GPU, unsmoothed labels |
| **TRON Contest** | ✅ Complete | µT-Cal plan (STM32N6570-DK + µT-Kernel 3.0) |
| **Phase 3** (In Progress) | WI-1~6 done | Foundation model eval, label ablation, physics loss all harmful |

### Paper Key Results (N=17, Strategy A: single-GPU, unsmoothed labels)

**EuRoC** (Friedman χ²=32.29, p<0.001): TCN 96.19% > LSTM 95.80% > Trans 95.63% > MLP 95.26%
**TUM-VI** (Friedman χ²=12.04, p=0.007): LSTM 21.57% > Trans 15.99% > TCN 14.68% > MLP 11.08%
**Variance**: Dataset 97.03%, Model 0.23%

### Experiment Inventory (2,811 paper + 3,306 supplementary)

| Component | Count |
|-----------|-------|
| Unified baseline (4 arch × 2 datasets × 2 features × 17 seeds) | 272 |
| Legacy unified baseline (5090+NANO5, EMA labels) | 2,039 |
| PINN confirmatory (SO(3) regularization) | 390 |
| Closed-loop ESKF evaluation | 100 |
| Iso-parameter comparison (5K + 60K tiers) | 30 |
| Raw-input ablation (7-dim raw IMU) | 40 |
| **Paper total (SHA-256 deduplicated)** | **2,811** |

---

## Milestones 概覽（原始規劃，M0-M2 已完成）

| Milestone | 時程 | 核心交付 | Gate | Status |
|-----------|------|---------|------|--------|
| **M0** | 0-2 月 | CI/CD + 資料契約定版 + 評估 harness | A | ✅ Complete |
| **M1** | 2-7 月 | Baseline EKF + MLP vs LSTM + TUM-VI 驗證 | A | ✅ Complete |
| **M2** | 7-18 月 | Hybrid ML+EKF + OOD/UQ + robustness | A | ✅ Complete |
| **M3** | 18-24 月 | Sionna RT 外部約束（**探索性**） | B | Deferred |
| **M4** | 24-30 月 | AODT 大規模資料 pipeline（**有條件**） | C | Deferred |
| **M5** | 24-36 月 | Sim2Real + Foundation Model + 嵌入式 | — | Planned |

---

## 重大風險摘要（交叉驗證發現）

| # | 風險 | 影響 | 緩解 |
|---|------|------|------|
| 1 | **Sionna RT 用於 IMU 校正是未經驗證的推測性概念** — 文獻中無人實際這樣做過 | M3 前提不成立 | M3 降級為「探索性」；無 RF 專家則只做 data generator |
| 2 | **AODT 仍為 Early Access**（NGC 門控），需 48GB+ vRAM 後端 GPU | M4 可能無法啟動 | Contingency：Orekit + 合成 I/Q 替代 |
| 3 | **TUM-VI omega_true 來自 MoCap 四元數微分**，噪聲放大 10-100x | 評估指標可能不可靠 | Savitzky-Golay 濾波 + 聚焦低頻 bias/drift |
| 4 | **EuRoC 無溫度資料** | 溫漂模型無法驗證 | 優先用 TUM-VI（有溫度），EuRoC 用常數占位 |
| 5 | **M2 時程過於激進**（原 6 個月） | hybrid + OOD 做不完 | 延長至 11 個月（7-18 月） |
| 6 | **diff-rt-calibration 最後 commit 2024-07-22**，Sionna 1.0 移除關鍵 API | 可微分校準不可直接用 | 需自行移植至 Sionna 1.0+ DrJit/Mitsuba 3 後端 |
| 7 | **航太認證 (DO-178C) 無 ML 規範** | 3 年結束於 TRL 6，認證另需 2-3 年 | 定位為研究/原型，非飛行產品 |

---

## 進度追蹤

### 完成里程碑時間線

| 日期 | 里程碑 | 關鍵成就 |
|------|--------|---------|
| 2026-02-06 | M1 Complete | MLP 84.4%, ESKF, TUM-VI 轉換, 141 tests |
| 2026-02-07 | M2 Complete | LSTM v2, EuRoC, Hybrid ESKF +70.5%, SO(3) log-map 9.4x, 284 tests |
| 2026-02-08 | Phase 2.5 Complete | TCN, Loss/Stats/LoRA/Foundation/TensorRT, 370 tests |
| 2026-03-06 | N=17 Unified Baseline | Legacy: 2,039 experiments, cross-GPU (5090+NANO5) |
| 2026-03-10 | PINN Confirmatory | 390 experiments, shuffle confound discovered |
| 2026-03-13 | Paper Draft | 8 pages, AI 潤飾 Round 1 |
| 2026-03-16 | Paper AI Polish | Round 2, 頁數壓縮 9→8 |
| 2026-03-18 | Reviewer Response | Closed-loop ESKF, iso-parameter, raw-input ablation |
| 2026-03-18 | TRON Contest | µT-Cal plan completed (3 pages A4) |
| 2026-03-19 | Phase 3 WI-1~6 | Foundation finetune, label ablation, gravity loss |
| 2026-03-22 | Strategy A N=17 | 272 experiments, single-GPU, unsmoothed labels |
| 2026-03-23 | Deep Analysis | 3,306 supp experiments, 2 bugs fixed, PINN reclassified |

### N=17 統一基準結果（Strategy A: single-GPU, unsmoothed labels）

**EuRoC** (Friedman χ²=32.29, p<0.001):
- TCN 96.19±0.19% > LSTM 95.80±0.32% > Trans 95.63±0.48% > MLP 95.26±0.26%
- Nemenyi: TCN>MLP*, TCN>Trans*, LSTM>MLP*; Permutation: 5/6 significant

**TUM-VI** (Friedman χ²=12.04, p=0.007):
- LSTM 21.57±6.72% > Trans 15.99±12.18% > TCN 14.68±10.46% > MLP 11.08±7.09%
- Nemenyi: only LSTM>MLP significant; #2-#4 indistinguishable

### PINN 確認性研究（inconclusive — shuffle confound）
- 390+76 experiments across multiple GPUs
- Shuffle confound explains **87.2%** of observed harm
- Pure PINN effect (shuffle=OFF constant): **+1.22pp** (slightly positive)
- Needs shuffle=ON re-run to confirm

### Phase 3 基礎設施就緒清單

- [x] LoRA 低秩適配框架（零開銷推理）
- [x] 多資料集訓練基礎設施（防跨資料集洩漏）
- [x] IMU Transformer 編碼器（SDPA, [CLS] token）
- [x] 遮蔽自監督預訓練（15% masking）
- [x] 可配置 Loss Function（MSE/Huber/L1）
- [x] 統計檢定（Bootstrap CI, 配對排列檢定）
- [x] LR Finder（Leslie Smith 方法）
- [x] TensorRT 匯出支援（optional）
- [x] TCN 時序卷積網路
- [x] 370 tests 全過，Ruff lint 0 errors

### Phase 3 任務狀態（2026-03-20 更新）

**已完成（WI-1~6 + physics loss real-data eval）**：
- [x] WI-1: Demo regression fix — 72.96% improvement (≥70% threshold)
- [x] WI-2: Pretrain DataLoader (IMUSequenceDataset)
- [x] WI-3: Foundation Model pretrain — MIM 15% masking, best_loss=0.024543
- [x] WI-4: Foundation finetune three-way comparison (scratch/LoRA/full)
- [x] WI-5: Self-supervised gravity loss — implemented, **real-data eval: HARMFUL**
- [x] WI-6: Label quality ablation — 5 conditions on TUM-VI
- [x] PiDR strapdown INS loss — 3 bugs fixed, real-data eval: **still harmful**
- [x] Gravity loss real-data eval — **catastrophic on EuRoC, unreliable on TUM-VI**

**關鍵發現**：
- Small-corpus pretrain (11 seq) **有害**：scratch > full > LoRA on both datasets
- Raw labels WITHOUT denoising **最佳** (20.40%) — EMA/Savgol destroy signal
- Scratch transformer beats paper MLP on TUM-VI: 32.84%
- **PiDR/Gravity 已驗證無效；PINN 待確認（shuffle confound 87.2%）**
- **發現**: 所有實驗使用次優 label config (gtsam_ema)，raw_none 更好 +2.7pp

**待執行（按因果鏈排序）**：
- [x] Strategy A: ✅ COMPLETED 2026-03-22（272 experiments, N=17, unsmoothed labels）
- [x] Strategy B: ❌ beta-NLL verified harmful（EuRoC -14.8pp, TUM-VI -2.2pp; 40 exp, 2026-04-05）
- [ ] Strategy B2: Self-distillation（GTSAM teacher → raw student, +5~15pp potential）
- [x] PINN Re-run: ❌ PINN v2 confirmed harmful（LSTM -0.43pp, TCN -0.87pp; 136 exp, 2026-04-04）
- [ ] Strategy C: Label noise 容忍（Rockafellian / ConFrag / RC-Mixup, +1~5pp）
- [ ] Strategy D: Data augmentation（rotation + RC-Mixup, +1~3pp）
- [ ] WI-7: ONNX export（straightforward, deferred）

**已驗證無效（不再追求）**：
- [x] ~~PINN SO(3) regularization~~（待確認 — shuffle confound 87.2%，pure effect +1.22pp）
- [x] ~~PiDR strapdown INS loss~~（3-bug fix 後仍然有害）
- [x] ~~Gravity-alignment self-supervised loss~~（EuRoC 災難性，TUM-VI 不穩定）
- [x] ~~Huber loss~~（gradient clipping 阻礙 bias magnitude 學習）
- [x] ~~更大模型~~（iso-parameter 顯示 < 1pp difference）
- [x] ~~Small-corpus MIM pretrain~~（11 seq hurts both datasets）
- [x] ~~Label denoising on raw TUM-VI~~（EMA/Savgol destroy signal）
- [x] ~~LoRA on small-corpus pretrain~~（cannot rescue bad pretraining）

**Deferred**（低優先，缺乏 RF 專家/資源）：
- [ ] Neural ODE on Lie groups（RSS 2025）
- [ ] Sionna RT integration（M3, 無 RF 專家）
- [ ] AODT integration（M4, Early Access 門控）

---

## M0: Foundations & Contracts (0-2 月)

**狀態**：接近完成

### 待完成

- [ ] 評估 harness 擴充：Allan deviation、multi-config robustness suite

### 已完成

- [x] NPZ 資料契約 (CLAUDE.md)
- [x] `make demo` pipeline (gen → train → eval)
- [x] MLP [64,64] bias predictor (84.4% attitude drift improvement, seed=123, reproducible)
- [x] 223 tests 覆蓋 19 modules (kinematics, imu_error_models, dataset, mlp, training, evaluation, manifest, eskf, tumvi_converter, lstm, registry, allan, hybrid_eskf, gtsam_smoother, cross_validation, euroc_converter, ood, gtsam_tumvi_pipeline, smoke)
- [x] Ruff lint (`make lint`)
- [x] uv 虛擬環境 + DGX Spark cu130 配置
- [x] GitHub Issue Templates (feature_request, experiment, bug_report)
- [x] Milestones M0-M5 + Labels (type/comp/prio/gate) 建立完成
- [x] GitHub Actions CI (`astral-sh/setup-uv@v5`, Python 3.12, CPU pipeline)
- [x] pre-commit hooks (ruff check + ruff-format + standard hooks)
- [x] Model artifact metadata (manifest.json 含 git_sha/hardware/config/data sha256/metrics)
- [x] Artifact archiving system (make experiment, 時間戳目錄, config.yaml snapshot)

---

## M1: Baselines + Multi-Architecture (2-7 月)

> 範圍經交叉驗證後縮減：先做 MLP vs LSTM（不做 TCN/Mamba），先用 TUM-VI（不做 EuRoC）。

### 核心任務

- [x] Baseline ESKF 實作：最小狀態 `x = [q, b_g]`（7 元素，不含 scale factors）
  - 已完成 `src/mems_ai_calibration/filters/eskf.py`（130 行, 14 tests）
  - 含 predict/update/run，Joseph-form covariance reset
  - 生產化可用 [AHRS](https://github.com/Mayitzin/ahrs)（694 stars，2025-10 仍維護，`pip install ahrs`）
  - PyTorch 可微分版：[TorchFilter](https://github.com/stanford-iprl-lab/torchfilter)（164 stars，為 hybrid 準備）
  - Scale factors 由 MLP 處理（不放入 EKF 狀態）
- [x] 多架構模型框架：**MLP vs LSTM**
  - LSTM: `src/mems_ai_calibration/models/lstm.py`（BiasLSTM, 11 tests）
  - training.py 支援 `model_type: mlp|lstm`，config-driven 選擇
  - 合成資料比較：MLP 84.4% vs **LSTM 96.4%** improvement
  - Mamba/TCN 推遲至 M2
- [x] TUM-VI 資料集轉換器 + room1 資料
  - 已完成 `converters/tumvi.py` + `scripts/convert_tumvi.py`（8 tests）
  - omega_true: 四元數運動學 `ω = 2·q̇·q*` + Savitzky-Golay（window=31, order=3）
  - room1 已下載轉換：28,116 samples, 141s, 199.4Hz (`data/tumvi_room1.npz`)
  - **已完成**：room1-room6 全部下載轉換（含 accel negation + time clipping 修正）
- [x] Allan variance 分析工具
  - `src/mems_ai_calibration/analysis/allan.py`（10 tests）
  - 提取 ARW, bias instability, tau_BI
  - **待完成**：在 TUM-VI 靜態序列上執行（需下載靜態資料集）
- [x] Dataset registry (`dataset_manifest.json`)
  - `src/mems_ai_calibration/registry.py`（14 tests）
  - 自動掃描 `data/` 目錄，生成 `dataset_manifest.json`
- [x] TUM-VI 上 MLP vs LSTM 比較（結果：**所有監督式方法失敗**，見下方分析）

### 驗收指標

- 在 TUM-VI room 序列上，MLP vs LSTM 有公平對比報表
- ESKF baseline 在固定 seed 下 RMSE 變動 < 1%
- Allan variance 報表產出噪聲參數（ARW, bias instability）

### 已知陷阱

- TUM-VI 是 VIO 資料集，軌跡為相機特徵優化（非 IMU 特化）
- MoCap 120Hz → 200Hz IMU 需要插值對齊
- ROS bag 解析：建議用預轉換格式或 `rosbag` Python 庫（不需完整 ROS 安裝）
- EuRoC 有不同座標系（IMU/cam0/cam1/world），需查 `sensor.yaml` 外參

### TUM-VI 監督式學習失敗分析（2026-02-06）

**根本原因**：pseudo-bias 標籤 `bias_true = omega_meas - omega_true` 噪聲極高（std ≈ 1.4 rad/s），而真實 gyro bias 僅 ≈ 0.01 rad/s。MLP/LSTM 學到的是噪聲而非 bias。

| 方法 | Final Error | Improvement | 備註 |
|------|-----------|-------------|------|
| Baseline (dead reckoning) | 7.0° | — | |
| MLP (smooth=0.05) | 132.1° | -1787% | |
| LSTM (smooth=0.05) | 80.7° | -1052% | |
| MLP (smooth=0.005) | 75.7° | -981% | 更強平滑仍不夠 |
| Transfer learning MLP | 124.8° | -1683% | 合成 pretrain |
| Transfer learning LSTM | 47.3° | -576% | 合成 pretrain |
| ESKF only | 6.18° final / 80° RMS | oscillating | 純物理方法 |

**緩解策略**：

1. **GTSAM batch smoother**（已實作 `smoothing/gtsam_smoother.py`）：用 factor graph 融合 MoCap prior + gyro between factors，產生更乾淨的 omega_true
2. **Self-supervised loss**（Phase 3）：SSPINNpose 等方法不需要 GT 標籤
3. **Foundation model**（Phase 3）：TartanIMU 預訓練 + LoRA，繞過標籤問題

---

## M2: AI Calibration v1 + Robustness (7-18 月)

> 時程從原先 6 個月延長至 **11 個月**（交叉驗證後判定原時程過於激進）。

### 核心任務

- [x] MLP → EKF hybrid plug-in（learned bias → measurement update）
  - `src/mems_ai_calibration/filters/hybrid_eskf.py`（229 行, 16 tests）
  - 三源融合：gyro + accel + ML-predicted bias
  - 可配置 ML 信任度（`ml_bias_noise_std`）
  - 合成資料：75.6% improvement, best RMS (2.54°)
- [x] GTSAM batch smoother（解決 TUM-VI 標籤噪聲問題）
  - `src/mems_ai_calibration/smoothing/gtsam_smoother.py`（11 tests）
  - Factor graph：Rot3 priors + gyro between-factors + LM optimizer
  - `scripts/smooth_tumvi.py` CLI 工具
  - **待驗證**：在 GTSAM 平滑後的 TUM-VI 上重跑 MLP vs LSTM
- [x] OOD 偵測 + fallback 策略
  - `src/mems_ai_calibration/ood.py`（25 tests）
  - **MC Dropout (T=20)**：stochastic forward passes，`correction=0` 避免 n=1 NaN
  - **Hard fallback** (hold-last → zero-bias)：HARMFUL on real data — integration error from bias discontinuity
  - **Soft OOD** (variance → noise_std scaling)：**WORKS** — per-timestep trust modulation in hybrid ESKF
  - `HybridESKF.run()` 新增 `ml_noise_std_seq` 參數支援 per-timestep 信任度
  - 合成資料最佳結果：**2.22° (87.1%)** — Soft OOD + Hybrid
  - 新發現：**AirIMU (2023)** 可微分協方差傳播器，IMU-GPS 融合改善 10x
  - 新發現：**Learned IMU Bias with Diffusion Model (2025-05)** 用條件擴散模型預測 bias 分佈
- [x] 不確定度量化（output bias + variance）
  - MC Dropout predictive variance 作為 epistemic uncertainty
  - `compute_ood_threshold()` 用驗證集 percentile 自動校準
- [ ] Robustness suite（溫度/振動/飽和/時間漂移）pass/fail 門檻
  - 「嚴苛設定」= 參數 sweep（temp/noise/bias drift），不需新模擬器
- [x] EuRoC 資料集轉換器 + 全 Vicon 序列評估
  - `src/mems_ai_calibration/converters/euroc.py`（14 tests）
  - **關鍵優勢**：GT bias 直接來自 Vicon 狀態估計（columns 11-16），不需 pseudo-bias
  - SO(3) log-map omega（scipy，無 GTSAM 依賴）
  - CLI: `scripts/convert_euroc.py`，configs: `configs/euroc_{mlp,lstm}.yaml`
  - **注意**：EuRoC 無溫度資料，`temp` 欄位用 25°C 常數占位
  - 座標系轉換：GT poses 從 world frame 轉到 IMU body frame
  - ETH 主站（robotics.ethz.ch）不可用，改用 ETH Research Collection bitstream
  - **已完成**：5 序列轉換 + MLP 全評估 + LSTM V1_02 評估（見下方結果表）
- [x] Cross-room validation (LOSO)
  - `src/mems_ai_calibration/cross_validation.py`（17 tests）
  - Anti-leakage: per-room feature extraction, train-only normalization
  - **發現極端 domain shift**：room1 (0.002 rad/s bias) vs rooms 2-6 (0.08-0.91 rad/s)
### EuRoC MLP 評估結果（2026-02-07）

GT bias std ≈ 0.033 rad/s（42x cleaner than TUM-VI pseudo-bias），使監督式學習高度有效。

| Sequence | Baseline | MLP Corrected | Improvement | RMS |
|----------|----------|---------------|-------------|-----|
| V1_02_medium | 178.82° | 2.02° | 98.87% | 0.95° |
| V1_03_difficult | 167.04° | 2.83° | 98.30% | 2.16° |
| V2_01_easy | 154.44° | 1.27° | 99.18% | 1.08° |
| V2_02_medium | 121.23° | 2.07° | 98.29% | 1.64° |
| V2_03_difficult | 126.28° | 1.85° | 98.54% | 0.89° |

LSTM on V1_02: **0.55° final, 0.28° RMS, 99.69% improvement**

**Key insight**: EuRoC 的 GT bias 品質遠優於 TUM-VI pseudo-bias，MLP 即可達 98%+ improvement。這確認了 TUM-VI 失敗的根因是標籤噪聲而非模型能力。

- [ ] 多架構擴充（TCN / Mamba，如時間允許）
  - 頻率分解預處理（wavelet/Laplacian，從 M1 移入）
- [ ] 模型導出（ONNX / TorchScript）
- [ ] 失效模式清單 (FMEDA-lite) — 至少 10 個模式 + 自動測試

### 驗收指標（Gate A 門檻）

- 3 種以上嚴苛合成設定下，AI 校正相對 baseline **穩定提升**
- OOD 條件下系統能降低信任/回退 physics baseline
  - TPR > 80%（偵測 80% OOD 樣本）
  - FPR < 10%（ID 資料誤報率）
  - 回退後 attitude error ≤ 2x baseline
- 至少在 TUM-VI 上驗證（EuRoC 為加分項）
- 評估全自動（CLI 一行跑完），可重現（seed + artifact version）

---

## M3: Sionna RT Integration (18-24 月) — Gate B

> **降級為探索性任務**。交叉驗證確認：「CIR 特徵用於 IMU 校正」是未經驗證的推測性概念，
> 文獻中無人實際這樣做過。此 milestone 需要 RF 領域專家參與。

### 前提條件（GO/NO-GO 決策點：第 16 個月）

- [ ] 團隊是否有 RF/無線通訊專業知識？（無則降級為 Plan B）
- [ ] Sionna 1.0+ 可微分校準是否已有社群成功移植？（追蹤 GitHub forks）
- [ ] 是否找到 CIR 特徵與 IMU drift 相關性的理論或實驗證據？

### Plan A：完整 Sionna RT 整合（需 RF 專家）

- [ ] Sionna RT adapter：scene + mobility → CIR feature dataset (NPZ contract)
- [ ] Sionna 1.0+ API 移植（DrJit/Mitsuba 3 後端）
  - `scene.scattering_pattern_callable` 和 `scene.radio_material_callable` **已移除**
  - 需參考 Sionna 1.0 developer guide 重寫材料梯度邏輯
- [ ] Estimator fuse RF constraint（measurement update + graceful degradation）
- [ ] 可微分校準 PoC

### Plan B：Sionna RT 僅作為資料產生器（無 RF 專家時）

- [ ] 用 Sionna RT 產生 CIR/CFR 資料（不做可微分校準）
- [ ] 抽取低維特徵（delay spread, SNR, AoA）作為額外輸入
- [ ] 評估是否對 bias 預測有改善（可能沒有）

### Plan C：替代方案

- **Mitsuba 3 直接使用**：比 Sionna RT 更成熟，同 DrJit 後端，更好的文檔
- **5G/UWB + IMU 融合**：已有成熟方案（標準 EKF 感測器融合），不需可微分 RT

### Gate B 門檻

- Sionna RT 產出的外部觀測與姿態/位置/速度一致
- RF 可用時誤差下降；不可用時不會把結果弄爆
- 可微分校準 demo 至少跑通一個案例

> **事實修正**：`NVlabs/diff-rt-calibration` 最後 commit 為 **2024-07-22**（非先前記錄的 2023-11），
> 但仍與 Sionna 1.0+ 不相容。GitHub Issue #794 於 2025-03-31 被鎖定。
> Sionna 1.0 (2025-03-18) 是從 TensorFlow 到 DrJit/Mitsuba 3 的**完全重寫**，
> 現支援 NumPy/PyTorch/TF/JAX 多後端。

---

## M4: AODT Integration (24-30 月) — Gate C

> **有條件執行**。AODT 在 2026-02 仍為 Early Access（NGC 門控），需追蹤可用性。

### 前提條件（GO/NO-GO 決策點：第 22 個月）

- [ ] AODT 是否已公開可用？（追蹤 NGC + NVIDIA 公告）
- [ ] 硬體需求是否可滿足？（需 48GB+ vRAM 後端 GPU：A6000/A100/H100）
- [ ] DGX Spark UMA 架構是否被 AODT 支援？（未確認）

### Plan A：AODT 可用

- [ ] AODT headless runner：YAML → ClickHouse → dataset builder
- [ ] Rx I/Q feature extractor：H5 → power/phase noise features
- [ ] 時間同步 contract（IMU + RF timeline 對齊）
- [ ] 多來源 dataset builder（純 IMU / Sionna RT / AODT 統一輸入）

### Plan B：AODT 不可用（Contingency）

- [ ] 用 [Orekit](https://www.orekit.org/)（開源軌道傳播器）模擬衛星軌跡
- [ ] 合成 I/Q 資料產生器（基於簡化通道模型）
- [ ] 與 IMU 資料對齊，測試多來源 pipeline

### Gate C 門檻

- headless YAML 一鍵跑 scenario，結果進 ClickHouse 並可用 SQL 拉回 pipeline
- H5 I/Q 特徵提取正常運作
- 資料契約支援多來源，主 pipeline 無需修改

> **現況**：AODT 1.4.0 文件存在，但存取需 NGC API key + Aerial-OV-Digital-Twin 組織權限。
> 安裝需求：前端 1 GPU 12GB+，後端 1 GPU 48GB+（SM 80/86/89/90）。

---

## M5: Sim2Real + HIL + Deployment (24-36 月)

> M5 與 M4 可部分平行。Foundation Model 使用 TartanIMU 預訓練 + LoRA，**不從零訓練**。

### 核心任務

- [ ] COTS IMU 資料擷取工具 (raw log → NPZ contract)
- [ ] Thermal drift test harness (溫控箱 sweep)
- [x] Foundation Model + LoRA 評估 ← **Phase 3 已完成，結論：小語料預訓練有害**
  - 11 sequences pretrain → scratch 95.97% > full 95.57% > LoRA 93.45% (EuRoC)
  - TUM-VI 更慘: scratch 32.84% > LoRA 15.50% > full 1.53%
  - **需要 TartanIMU 級別 (100+ hours) 語料才有意義**
- [x] ~~Self-supervised gravity loss~~ ← **Phase 3 WI-5: VERIFIED HARMFUL**
  - `losses/gravity.py`：短窗口旋轉積分 + 重力對齊 + 靜態過濾
  - 7 tests pass, real-data eval: catastrophic on EuRoC, unreliable on TUM-VI
- [ ] Neural ODE on Lie groups 實驗 (RSS 2025)
- [ ] Knowledge distillation → ONNX/TensorRT 邊緣部署
- [ ] 嵌入式推論 benchmark (200Hz, latency < X ms, RAM < Y MB)

### 驗收指標

- 在 TUM-VI 上達到 SOTA 競爭力
- 嵌入式推論通過延遲/記憶體門檻
- 可交付 SDK（含 model card、API doc、integration guide）

---

## 戰略風險與決策點

### 技能需求矩陣

| 技能 | M0-M1 | M2 | M3 | M4 | M5 |
|------|-------|----|----|----|----|
| ML (PyTorch) | 必要 | 必要 | 需要 | 需要 | 必要 |
| 導航/濾波 (Lie algebra, EKF) | 需要 | 必要 | 需要 | — | 需要 |
| RF/無線通訊 | — | — | **必要** | 需要 | — |
| 嵌入式系統 | — | — | — | — | 需要 |

> **關鍵決策**：如果團隊無 RF 專家，M3 應降級或跳過。M3+M4 同時成功對 2-3 人團隊不現實。

### 商業定位

- **ISPU/SmartEdgeML 競爭**：$10-20 晶片 vs 自研方案 → 定位在航太利基（ISPU 無太空認證）
- **認證差距**：DO-178C 無 ML 規範 → 3 年結束於 TRL 6，認證另需 2-3 年 + $1M+
- **價值主張**：用 $5K MEMS IMU + ML 校正達到 $25K 級精度

### Compute 預算（M0-M2 約 500-2000 GPU-hours）

| 任務 | 預估 GPU-hours |
|------|---------------|
| 合成資料生成 | ~10 |
| MLP 訓練 (100 experiments) | ~10 |
| LSTM 訓練 (50 experiments) | ~50 |
| Hyperparameter search | 3-10x 以上 |
| **DGX Spark 足夠**（M0-M2） | 是 |
| Foundation Model 從零訓練 | **需雲端 GPU（不推薦）** |

### 論文進度

| 時間點 | 目標 | Status |
|--------|------|--------|
| 2026-03 | IEEE 8-page paper (2,811 experiments) | ✅ Revised |
| M5 完成 | Journal paper 或 PhD thesis | Planned |

---

## 技術成熟度參考（N=17 驗證後）

| 技術 | TRL | 關鍵論文/產品 |
|------|-----|--------------|
| MLP Bias Predictor | 6-7 | **N=17**: EuRoC 95.26%, TUM-VI 11.08% |
| LSTM | 5-6 | **N=17**: EuRoC 95.80%, TUM-VI 21.57% (best) |
| TCN | 5-6 | **N=17**: EuRoC 96.19% (best), TUM-VI 14.68% |
| Transformer | 5 | **N=17**: EuRoC 95.63%, TUM-VI 15.99% |
| PINN SO(3) | ⚠️ | Shuffle confound 87.2%; pure effect +1.22pp; needs re-run |
| Hybrid ML+EKF | 6 | arXiv:2211.04517; **無航太飛行遺產** |
| Foundation Model + LoRA | 5 | TartanIMU +36%; **our small-corpus: harmful** |
| Mamba SSM | 4 | MambaIO (arXiv:2511.15645) +8-15% |
| Neural ODE on Lie groups | 3 | RSS 2025 (arXiv:2504.09495) |
| Commercial on-chip ML IMU | 7-8 | STMicro ISPU, TDK SmartEdgeML |

---

## ESKF 實作推薦路線

| 階段 | 方案 | 複雜度 |
|------|------|--------|
| MVP（2-4 週） | 自行實作最小 ESKF from [Cookie Robotics](https://cookierobotics.com/073/) | 低（~200 行） |
| 整合 MLP | `eskf.predict(gyro_meas - mlp_bias, acc_meas)` | 低 |
| 生產化 | 遷移至 [AHRS](https://github.com/Mayitzin/ahrs)（694 stars, pip install） | 低-中 |
| 可微分 hybrid | 使用 [TorchFilter](https://github.com/stanford-iprl-lab/torchfilter)（end-to-end 學 Q/R） | 中 |
| 離線驗證（可選） | [GTSAM](https://github.com/borglab/gtsam) factor graph smoothing | 高 |

> **關鍵論文**：Joan Solà — [Quaternion kinematics for the error-state Kalman filter](https://arxiv.org/abs/1711.02508)

---

## Labels 命名規則

```
type:epic, type:feature, type:bug, type:experiment, type:chore
comp:data, comp:sim, comp:model, comp:filter, comp:eval, comp:infra, comp:docs
prio:P0, prio:P1, prio:P2
gate:A, gate:B, gate:C
risk:low, risk:med, risk:high
```

---

## 資料契約

主格式為 **NPZ**（`data/*.npz`），keys：

| Key | Shape | Unit | 說明 | 真實資料集注意 |
|-----|-------|------|------|--------------|
| `t` | (N,) | seconds | 時間戳 | — |
| `omega_true` | (N,3) | rad/s | 真值角速度 | **來自四元數微分，非直接量測** |
| `omega_meas` | (N,3) | rad/s | 量測角速度 | — |
| `acc_true` | (N,3) | m/s^2 | 真值加速度 | — |
| `temp` | (N,) | degC | 溫度 | EuRoC 無此欄位，用 25°C 常數 |
| `quat_true` | (N,4) | (w,x,y,z) | 真值四元數 | 來自 MoCap，120Hz 需插值至 200Hz |

> **omega_true 警告**：真實資料集（TUM-VI, EuRoC）的 omega_true 來自 MoCap 四元數的數值微分。
> 微分會放大噪聲 10-100x。必須使用正確的四元數運動學公式 `ω = 2·q̇·q*` 搭配
> Savitzky-Golay 或低通濾波。評估時應聚焦低頻 bias/drift 指標而非高頻噪聲。

Model artifact metadata (`runs/*/model_card.json`)：

```json
{
  "model_name": "mlp_bias_predictor_v1",
  "git_sha": "<auto>",
  "dataset_id": "<from manifest>",
  "train_config": {"seed": 123, "lr": 1e-3, "epochs": 8},
  "metrics": {"attitude_rmse_deg": 0.8, "improvement_pct": 77.7},
  "export_formats": ["pt"],
  "framework": "pytorch",
  "hardware": "DGX Spark GB10"
}
```
