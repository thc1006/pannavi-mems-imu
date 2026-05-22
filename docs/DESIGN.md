# Design notes (MVP)

本文件用「第一性原理」方式描述：

1. **漂移（drift）從哪來？**
2. **哪些誤差是可被軟體辨識/補償？哪些需要硬體/物理設計？**
3. **AI/非線性數值法如何嵌入傳統濾波器而不是取代它**

---

## 1) MEMS gyro 的主誤差項（最小集合）

以下把量測模型寫成：

\[
\omega_m(t) = A\,\omega_t(t) + b(t) + b_T(T(t)) + b_g(a(t)) + n(t)
\]

* `A`：scale + misalignment（3×3）
* `b(t)`：bias random-walk（慢變）
* `b_T`：溫漂
* `b_g`：g-sensitivity（加速度耦合）
* `n(t)`：白噪聲 (ARW)

---

## 2) 為什麼「只靠 AI」會撞牆？

你可以用 AI 把 **系統性誤差（A,b,b_T,b_g）** 抓得很準；但仍會遇到：

* **白噪聲 (ARW) 的資訊理論極限**：同一時間點你無法知道「真值」與「噪聲」的拆分，只能靠積分平均。
* **外部可觀測性不足**：沒有 star tracker / GNSS / magnetometer / vision，純慣性（strapdown）本來就是發散的。
* **Domain shift**：不同任務的溫度、震動、辐射、老化會讓模型失準。

所以實務上最常見的做法是：

> AI 補償「未建模/非線性項」，但仍要依賴濾波器與外部量測閉環校正。

---

## 3) 本 repo 的 MVP 作法

* 用合成 IMU + 可控誤差項產生資料（`scripts/generate_synthetic_imu.py`）
* 建特徵（window mean/std、溫度/差分、acc mean）
* 以 MLP 學 `bias_true = omega_meas - omega_true` 的「可預測部分」
* 在評估階段把 `omega_corr = omega_meas - bias_hat` 再做 quaternion integration

---

## 4) SOTA 技術景觀（2026-02 交叉驗證）

> 以下數據經過 6 個獨立研究代理的交叉驗證，標註了可信度等級。

### 關鍵開源專案

| 專案 | GitHub Stars | 架構 | 用途 |
|------|-------------|------|------|
| [ai-imu-dr](https://github.com/mbrossar/ai-imu-dr) | 946 | NN + Kalman filter | 輪式車輛 dead-reckoning |
| [denoise-imu-gyro](https://github.com/mbrossar/denoise-imu-gyro) | 396 | Dilated CNN（無 RNN） | 開迴路 gyro 去噪，在姿態估計上競爭 VIO |
| [TLIO](https://github.com/CathIAS/TLIO) | 363 | 1D ResNet18 + stochastic cloning EKF | 行人慣性里程計 + 不確定度 |
| [TartanIMU](https://superodometry.com/tartanimu) | CVPR 2025 | Foundation model + LoRA (1.1M params) | 跨平台 IMU 定位，比從頭訓練好 36% |

### 關鍵發現（交叉驗證確認）

1. **MLP 在校正任務上仍具競爭力**（R²=0.9998，arXiv:2410.07519）
2. **TinyGC-Net（180 params）在 MCU 上勝過 LSTM**（AOE 1.60° vs 9.46°，arXiv:2403.02618）
3. **不同任務的數據不可混用**：HAR (89-99% accuracy)、導航 (A-KIT +35%)、去噪、校正是不同任務
4. **Mamba 在 IMU 任務上改善 8-15%**（非原先聲稱的 30-45%；MambaIO arXiv:2511.15645）
5. **航太界尚無 hybrid ML+EKF 飛行遺產**；傳統 EKF 仍是唯一在軌驗證方案
6. **商業 on-chip ML IMU 已存在**：STMicro ISPU（ISM330IS）、TDK SmartEdgeML（ICM-456xx）

### 標準評測資料集

| 資料集 | IMU 頻率 | Ground Truth | 特色 |
|--------|---------|-------------|------|
| TUM-VI | 200 Hz | MoCap 120 Hz | 28 序列 + 111h 靜態序列 |
| EuRoC MAV | 200 Hz | Laser/MoCap | 11 序列，quadrotor |
| OxIOD | 多種 | MoCap | 158 序列, 42.5 km, 4 裝置 |

---

## 5) 擴充路線（交叉驗證後更新）

### Route A：Hybrid filter（首推，TRL 6）

把 MLP 當成 EKF/UKF 的一個「非線性誤差觀測器」，而不是直接輸出最終姿態。

* state: `x = [q, b_g, s_g, ...]`
* process: random-walk + temp model
* measurement: star tracker / GNSS / magnetometer / vision
* AI: 預測 `Δb_g` 或 `unmodeled_term`，餵進 filter 的 correction step
* 參考：Deep IMU Bias Inference (arXiv:2211.04517) — LSTM/Transformer + factor graph, 15% drift reduction

> **重要**：航太界目前尚無 hybrid ML+EKF 的在軌部署案例。Safran STIM (~200 units flying) 使用傳統校正。

### Route B：Self-supervised / physics-informed（TRL 3-4）

把「物理一致性」當 loss，減少對標註真值的依賴。

* SSPINNpose (arXiv:2506.11786)：自監督 PINN，無需 ground truth labels
* MoRPI-PINN (arXiv:2507.18206)：比傳統 INS 改善 94%，比純數據驅動改善 85%
* TE-PINN (arXiv:2409.16214)：嵌入四元數運動學與剛體動力學
* 2026-02-10：新增 bias smoothness 物理正則（`physics_loss=bias_smooth`，需 `temporal_split=True`）

### Route C：Foundation Model + LoRA（TRL 5，**新增**）

* TartanIMU (CVPR 2025)：100+ 小時多平台 IMU 預訓練
* LoRA 微調只需 1.1M trainable params
* 支持 200 FPS 即時 test-time adaptation（持續學習）
* 比 task-specific 模型好 36%
* [HuggingFace 資料集](https://huggingface.co/datasets/raphael-blanchard/TartanIMU)

### Route D：Neural ODE on Lie groups（TRL 3，**新增**）

* RSS 2025 (arXiv:2504.09495)：在矩陣 Lie group 上用 Neural ODE 建模連續偏置動力學
* 只需 pose ground truth，不需要 bias ground truth
* 挑戰離散 MLP 預測方法 — 連續動力學可能更好地捕捉 bias drift

### Route E：On-board continual learning

重點是 **safety & guardrails**：避免模型在軌道上崩壞。

* TIC (SIGGRAPH 2025, arXiv:2506.10580)：首次打破「絕對靜止假設」的 Transformer IMU 校正器
* Meta-learning (EAAI 2024)：一個校正樣本即可適應新感測器
* 頻率分解（MambaIO, M2EIT, OT-Mamba 的共識技術）

---

## 6) 你們可以直接改的物理層（但仍用軟體驗證）

雖然你們目前要走純軟體，但第一性原理下，真正限制會回到：

* ARW / bias instability：取決於 resonator/Q、封裝應力、讀出電路噪聲
* 溫控與熱梯度：影響 scale factor、bias drift
* 振動整流 (vibration rectification) 與 g-sensitivity

即便不改硬體，你們也能先在資料與模型上「假設」某些設計改良，測試 mission-level 的收益（trade study）。
