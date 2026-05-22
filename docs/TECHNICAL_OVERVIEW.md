# MEMS 陀螺儀 AI 校正系統 — 技術文件

> **版本**: 2026-02-08（Phase 2 完成）
> **作者**: THC1006 研究團隊
> **平台**: NVIDIA DGX Spark GB10 (aarch64, CUDA 13.0, 128GB UMA)
> **框架**: PyTorch 2.10 + GTSAM 4.3a1 + NumPy 2.4

---

## 1. 系統定位

本專案是一套**純軟體** MEMS 陀螺儀偏置（gyro bias）校正管線，透過機器學習模型預測隨時間變化的陀螺儀偏置，並在姿態積分前將其補償，從而大幅降低姿態漂移。

### 1.1 核心問題

消費級 MEMS 陀螺儀存在多種誤差來源：

| 誤差類型 | 數學模型 | 物理來源 |
|----------|---------|---------|
| 常數偏置 (constant bias) | $b_0$ | 製程殘餘應力 |
| 隨機遊走 (bias random walk) | $\dot{b} = w_b,\ w_b \sim \mathcal{N}(0, \sigma_{rw}^2)$ | 電子噪音、溫度微擾 |
| 溫度漂移 (temp drift) | $b_T = \alpha (T - T_0)$ | 矽晶格熱膨脹 |
| g 敏感偏置 | $b_g = \kappa \cdot a / g$ | 科氏力耦合 |
| 刻度因子誤差 | $S = \text{diag}(1 + s_i \times 10^{-6})$ | 彈性結構非理想 |
| 軸間耦合 | $M = I + [\delta]_\times$ | 安裝傾斜 |
| 白噪音 | $n \sim \mathcal{N}(0, \sigma_n^2)$ | 熱噪音 |

量化等級：

```
消費級 (手機)：  10–20 °/hr 偏置不穩定度
工業級 (無人機)：  1–5 °/hr
戰術級 (軍用)：   0.5–5 °/hr
導航級 (航太)：   < 0.01 °/hr（光纖陀螺，$50k–$500k/顆）
```

### 1.2 本系統的做法

```
原始 IMU 量測 ω_meas → [ML 模型] → 預測偏置 b̂ → 校正 ω_corr = ω_meas − b̂ → 姿態積分
```

**不需要任何自製硬體**。所有資料來自合成產生或公開學術資料集。

---

## 2. 系統架構總覽

```
┌──────────────────────────────────────────────────────────────────┐
│                        資料層 (Data Layer)                        │
├──────────────┬──────────────────┬────────────────────────────────┤
│  合成資料產生  │  EuRoC MAV 轉換  │  TUM-VI 轉換 + GTSAM 平滑     │
│ (imu_error_  │ (converters/     │ (converters/tumvi.py +          │
│  models.py)  │  euroc.py)       │  smoothing/gtsam_smoother.py)   │
└──────┬───────┴────────┬─────────┴──────────┬─────────────────────┘
       │                │                    │
       ▼                ▼                    ▼
    NpzDataset (統一資料格式：t, omega_true, omega_meas, acc_true, temp, quat_true, bias_true)
       │
       ▼
┌──────────────────────────────────────────────────────────────────┐
│                      特徵工程 (Feature Engineering)               │
│  build_features_and_labels() → 18 維基礎特徵（可加 Laplacian/外部特徵） │
│  build_sequences() → (N, seq_len, D) 時序視窗（LSTM/TCN 用）      │
└──────┬───────────────────────────────────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────────────────────────────────┐
│                      模型層 (Model Layer)                         │
├────────────────┬───────────────────┬─────────────────────────────┤
│  MLP [64,64]   │  BiasLSTM v1/v2   │  BiasTCN (5 blocks)        │
│ (models/mlp.py)│ (models/lstm.py)  │ (models/tcn.py)            │
└────────────────┴───────────────────┴─────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────────────────────────────────┐
│                      訓練管線 (Training Pipeline)                 │
│  train_mlp_bias_predictor() — MSE 損失、AdamW/Adam               │
│  cosine annealing LR、gradient clip、early stopping              │
│  輸出：model.pt + normalizer.npz                                  │
└──────┬───────────────────────────────────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────────────────────────────────┐
│                      評估 / 濾波器層                               │
├────────────────┬───────────────────┬─────────────────────────────┤
│ 直接評估        │ ESKF 濾波器       │ Hybrid ML+ESKF             │
│ evaluate_drift()│ (filters/eskf.py) │ (filters/hybrid_eskf.py)   │
│ 四元數積分      │ 加速度計修正       │ 三源融合：陀螺+加速+ML偏置  │
└────────────────┴───────────────────┴─────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────────────────────────────────┐
│                      進階功能                                      │
├────────────────┬───────────────────┬─────────────────────────────┤
│ OOD 偵測        │ Cross-Validation  │ 模型匯出                    │
│ MC Dropout     │ LOSO 跨序列驗證    │ ONNX / TorchScript         │
│ Soft/Hard OOD  │ (cross_validation │ (export.py)                │
│ (ood.py)       │  .py)             │                             │
└────────────────┴───────────────────┴─────────────────────────────┘
```

---

## 3. 資料管線

### 3.1 統一資料格式 (`NpzDataset`)

所有資料（合成或真實）都轉換為統一的 `.npz` 格式：

```python
@dataclass
class NpzDataset:
    t: np.ndarray           # (N,)   時間戳（秒）
    omega_true: np.ndarray  # (N,3)  真實角速度（rad/s）
    omega_meas: np.ndarray  # (N,3)  量測角速度（含偏置+噪音）
    acc_true: np.ndarray    # (N,3)  加速度計量測（m/s²，body frame 重力向量）
    temp: np.ndarray        # (N,)   溫度（°C）
    quat_true: np.ndarray   # (N,4)  真實姿態四元數（w,x,y,z）
    bias_true: np.ndarray   # (N,3)  真實陀螺儀偏置（rad/s）= omega_meas − omega_true
```

### 3.2 合成資料產生 (`imu_error_models.py`)

完整模擬 7 類 MEMS 陀螺儀誤差：

```
omega_meas = M · S · omega_true + b_0 + b_rw(t) + b_T(T) + b_g(a) + n(t)
```

其中：
- `M = I + [misalign]×`：軸間耦合矩陣
- `S = diag(1 + scale_ppm × 10⁻⁶)`：刻度因子
- `b_0`：初始常數偏置
- `b_rw(t)`：偏置隨機遊走（Wiener 過程）
- `b_T(T) = α(T − T₀)`：溫度漂移
- `b_g(a) = κ · a/g`：g 敏感偏置
- `n(t) ∼ N(0, σ²)`：白噪音

姿態真值透過四元數積分產生，加速度計量測為 body frame 下的旋轉重力向量加高斯噪音。

**配置範例** (`configs/demo.yaml`)：
```yaml
imu_error:
  gyro:
    bias0_rad_s: [0.01, -0.015, 0.005]
    bias_rw_std_rad_s_sqrtHz: [0.0008, 0.0008, 0.0008]
    scale_ppm: [300.0, -200.0, 150.0]
    misalign_mrad: [1.0, -0.5, 0.8]
    g_sens_rad_s_per_g: [0.003, 0.003, 0.003]
    temp_coeff_rad_s_per_c: [0.0006, -0.0004, 0.0003]
    white_noise_std_rad_s: 0.002
```

### 3.3 EuRoC MAV 資料集 (`converters/euroc.py`)

- **來源**: ETH Zurich 公開資料集（11 序列，四旋翼飛行器）
- **IMU**: ADIS16448（近戰術級，200 Hz）
- **真值**: Vicon 動捕系統 → Leica 雷射追蹤器融合
- **偏置標籤**: 直接從 Vicon 融合輸出的欄位 11–13 讀取（非衍生計算）
- **標籤品質**: σ ≈ 0.01°/s（極乾淨）
- **使用序列**: V1_02, V1_03, V2_01, V2_02, V2_03（共 5 序列用於訓練與評估）

### 3.4 TUM-VI 資料集 (`converters/tumvi.py` + `smoothing/gtsam_smoother.py`)

- **來源**: TUM 公開資料集（28 動態序列 + 111 小時靜態序列）
- **IMU**: Bosch BMI160（消費級，200 Hz）
- **真值**: OptiTrack 動捕系統
- **偏置標籤**: 需透過 GTSAM 因子圖平滑器推算（見 §6）
- **標籤品質**: σ ≈ 0.1°/s（比 EuRoC 差 ~42 倍）
- **關鍵發現**: TUM-VI 加速度計需取反（`acc_true = −accel_meas`）

### 3.5 Allan 變異數分析

使用 TUM-VI 靜態序列 `dataset-calib-imu-static2`（111.4 小時、79.96M 樣本）分析 BMI160 噪音特性：

| 參數 | 值 | 說明 |
|------|-----|------|
| ARW (角隨機遊走) | 0.254 °/√hr | 白噪音等效 |
| BI (偏置不穩定度) | 5.44 °/hr @ τ≈110s | 優於典型消費級 10–20 °/hr |
| RRW (速率隨機遊走) | 9.43×10⁻⁵ rad/s^(3/2) | 長期漂移特性 |

---

## 4. 特徵工程

### 4.1 特徵向量（18 維）

對每個時間步 $k$，在長度為 $W$ 的滑動視窗上擷取：

| 特徵 | 維度 | 說明 |
|------|------|------|
| `omega_meas[k]` | 3 | 當前角速度量測 |
| `mean(omega[k-W+1:k+1])` | 3 | 視窗內角速度平均 |
| `std(omega[k-W+1:k+1])` | 3 | 視窗內角速度標準差 |
| `d_omega = omega[k] − omega[k-1]` | 3 | 角速度差分（動態指標） |
| `mean(acc[k-W+1:k+1])` | 3 | 視窗內加速度平均（重力方向） |
| `temp[k]` | 1 | 當前溫度 |
| `mean(temp[k-W+1:k+1])` | 1 | 視窗內溫度平均 |
| `d_temp = temp[k] − temp[k-1]` | 1 | 溫度變化率 |
| **合計** | **18** | |

### 4.2 標籤平滑

標籤 $y_k$ 為偏置真值的 EMA（指數移動平均）平滑結果：

$$y_k = (1 - \alpha) \cdot y_{k-1} + \alpha \cdot \text{bias\_true}_k$$

預設 $\alpha = 0.1$。目的是讓 MLP 專注於系統性偏置趨勢，而非追蹤白噪音。

### 4.3 特徵正規化

```python
mu = X_train.mean(axis=0)      # (18,)
sigma = X_train.std(axis=0)     # (18,)，< 1e-8 的設為 1.0
X_norm = (X - mu) / sigma
```

正規化參數僅在訓練集上計算，驗證集及測試集使用相同的 `mu`, `sigma`。

### 4.4 時序視窗建構（LSTM/TCN 用）

```python
def build_sequences(X, Y, seq_len):
    # X: (N, 18), Y: (N, 3)
    # 輸出: X_seq: (N-seq_len+1, seq_len, 18), Y_seq: (N-seq_len+1, 3)
    # 每個序列的標籤取最後一個時間步
```

---

## 5. 模型架構

### 5.1 MLP — 多層感知器

```
輸入 (18) → Linear(18, 64) → ReLU → Dropout(0.05)
         → Linear(64, 64) → ReLU → Dropout(0.05)
         → Linear(64, 3) → 輸出 (3)
```

- **參數量**: ~4.5K
- **定位**: MVP baseline，逐時間步獨立預測

### 5.2 BiasLSTM — 長短期記憶網路

**v1（基礎版）**：
```
輸入 (batch, seq_len, 18) → LSTM(18, 64, layers=2, dropout=0.1)
                          → 取最後時間步 → Dropout → Linear(64, 3)
```

**v2（增強版）**：
```
輸入 (batch, seq_len, 18) → [Input Dropout]
                          → LSTM(18, 64, layers=2, dropout=0.2)
                          → LayerNorm(64)
                          → + Residual(Linear(18→64)(x))
                          → AttentionPooling(64, 64)
                          → Dropout(0.2)
                          → Linear(64, 3)
```

v2 新增功能：
- **LayerNorm**: 穩定訓練梯度（Ba et al. 2016）
- **殘差連接**: 輸入特徵直接投影加到 LSTM 輸出
- **注意力池化**: 軟注意力替代取最後時間步，2 層 MLP 計算權重
- **參數量**: ~21K (v1) / ~25K (v2)

### 5.3 BiasTCN — 時序卷積網路

```
輸入 (batch, seq_len, 18) → 轉置 → (batch, 18, seq_len)
  → TemporalBlock(18→32,  d=1)    ← WeightNorm + SpatialDropout + 殘差
  → TemporalBlock(32→64,  d=2)
  → TemporalBlock(64→64,  d=4)
  → TemporalBlock(64→128, d=8)
  → TemporalBlock(128→128, d=16)
  → 轉置 → (batch, seq_len, 128)
  → AttentionPooling(128, 64)
  → Linear(128, 3)
```

每個 `TemporalBlock` 包含：
```
Conv1d(in, out, k=3, dilation=d) → WeightNorm → ReLU → SpatialDropout
→ Conv1d(out, out, k=3, dilation=d) → WeightNorm → ReLU → SpatialDropout
→ + 殘差（1×1 Conv 調整維度）
```

- **感受野**: RF = 1 + 2(k−1)(2^L − 1) = 1 + 4 × 31 = **125 時間步** @ 200Hz = 0.625 秒
- **參數量**: ~241K（WeightNorm 使卷積參數倍增：存 weight_g + weight_v）
- **SpatialDropout**: 丟棄整個通道而非個別元素，適合時序卷積

---

## 6. GTSAM 因子圖平滑器

用於從 TUM-VI 的 MoCap 資料推算乾淨的偏置標籤。

### 6.1 因子圖結構

對每個時間步 $k$，建立兩類因子：

1. **PriorFactor<Rot3>**: MoCap 四元數先驗（σ ≈ 0.5°）
2. **BetweenFactor<Rot3>**: 陀螺儀積分的相對旋轉

```
R₀ ──Between──▶ R₁ ──Between──▶ R₂ ──Between──▶ ...
│                │                │
MoCap Prior     MoCap Prior     MoCap Prior
```

### 6.2 SO(3) Log-Map 微分

從平滑後的旋轉矩陣推算角速度：

$$\omega_k = \frac{\text{Log}(R_{k-1}^T \cdot R_k)}{\Delta t}$$

相較於四元數有限差分（σ ≈ 0.5°），SO(3) log-map 降噪 **9.4 倍**（σ ≈ 0.053°）。

### 6.3 偏置推算

$$\text{bias\_estimate}_k = \omega_{\text{gyro},k} - \omega_{\text{smooth},k}$$

---

## 7. 訓練管線

### 7.1 流程

```
NpzDataset → build_features_and_labels(window=W) → (X, Y)
           → fit_feature_normalizer(X_train) → (mu, sigma)
           → normalize → [build_sequences(seq_len)] → 訓練/驗證切分
           → 建立模型 → MSELoss + Optimizer → 訓練迴圈
           → 儲存 model.pt + normalizer.npz
```

### 7.2 訓練配置

| 參數 | MLP (demo) | LSTM v2 (EuRoC) | TCN (EuRoC) |
|------|-----------|-----------------|-------------|
| window | 25 | 50 | 50 |
| seq_len | — | 200 | 200 |
| batch_size | 512 | 64 | 64 |
| learning rate | 1e-3 | 1e-3 | 1e-3 |
| epochs | 8 | 200 | 200 |
| optimizer | Adam | AdamW (wd=1e-4) | AdamW (wd=1e-4) |
| scheduler | — | Cosine (warmup=20) | Cosine (warmup=20) |
| gradient clip | — | 1.0 | 1.0 |
| early stopping | — | patience=15 | patience=15 |
| dropout | 0.05 | 0.2 | 0.2 |

### 7.3 損失函數

$$\mathcal{L} = \text{MSE}(\hat{b}, b_{\text{true}}) = \frac{1}{N} \sum_{i=1}^{N} \|\hat{b}_i - b_i\|^2$$

---

## 8. 評估方法

### 8.1 姿態漂移評估 (`evaluation.py`)

```python
# 1. ML 模型預測偏置
bias_hat = model(X_normalized)

# 2. 校正角速度
omega_corr = omega_meas − bias_hat

# 3. 四元數積分
q_baseline = integrate_quat(omega_meas, dt, q0)    # 未校正
q_corrected = integrate_quat(omega_corr, dt, q0)    # ML 校正

# 4. 計算姿態誤差
error_baseline = quat_angle_error(q_baseline, q_true)   # 2·arccos(|w|)
error_corrected = quat_angle_error(q_corrected, q_true)

# 5. 評估指標
improvement = 100 × (baseline_final − corrected_final) / baseline_final
```

### 8.2 四元數積分

使用指數映射（exponential map）：

$$q_{k+1} = q_k \otimes \Delta q_k, \quad \Delta q_k = \exp\left(\frac{\omega_k \Delta t}{2}\right)$$

其中 $\Delta q = [\cos(\theta/2),\ \hat{n}\sin(\theta/2)]$，$\theta = \|\omega\|\Delta t$。

### 8.3 角度誤差

$$e_k = 2 \arccos(|w_{err}|), \quad q_{err} = q_{est} \otimes q_{true}^*$$

---

## 9. 濾波器架構

### 9.1 Error-State Kalman Filter (ESKF)

標準教科書 ESKF，狀態空間：

- **名義狀態**: $q$ (4), $b_g$ (3)
- **誤差狀態**: $\delta\theta$ (3), $\delta b_g$ (3)
- **協方差**: $P$ (6×6)

**預測步**（陀螺儀驅動）：
$$q_{k+1} = q_k \otimes \Delta q(\omega_{meas} - b_g, \Delta t)$$
$$F = \begin{bmatrix} I - [\omega]_\times \Delta t & -I\Delta t \\ 0 & I \end{bmatrix}, \quad P_{k+1} = FPF^T + Q$$

**更新步**（加速度計重力觀測）：
$$z = \frac{a_{meas}}{\|a_{meas}\|} - \frac{g_b}{\|g_b\|}$$
$$H = \begin{bmatrix} [g_b]_\times & 0 \end{bmatrix}, \quad K = PH^T(HPH^T + R)^{-1}$$

使用 Joseph 形式更新協方差確保數值穩定。

### 9.2 Hybrid ML+ESKF

在標準 ESKF 基礎上新增第三個量測更新源：

```
每個時間步：
  1. predict(omega_meas)      — 陀螺儀積分
  2. update_accel(acc_meas)   — 加速度計重力修正
  3. update_ml_bias(bias_ml)  — ML 偏置觀測（新增）
```

ML 偏置觀測模型：

$$z_{ml} = b_g + v_{ml}, \quad v_{ml} \sim \mathcal{N}(0, R_{ml})$$
$$H_{ml} = \begin{bmatrix} 0_{3\times3} & I_{3\times3} \end{bmatrix}$$

`ml_bias_noise_std` 控制對 ML 的信任程度：
- 值越小 → 越信任 ML（預設 0.001 rad/s）
- 值為 `inf` → 完全忽略 ML 預測

**關鍵洞見**: Hybrid 的主要價值在於**偏置平滑**（random-walk model），而非加速度計修正。在手持/飛行場景下，加速度計修正反而有害（需設 `accel_noise_std ≥ 50` 來抑制）。

---

## 10. OOD 偵測（分佈外偵測）

基於 MC Dropout（Gal & Ghahramani 2016）：

### 10.1 原理

```python
# 推論時保持 Dropout 開啟，做 T 次隨機前向傳遞
for t in range(T):
    preds[t] = model(x)  # dropout 隨機遮蔽不同神經元

mean = preds.mean(dim=0)     # MC 均值
var  = preds.var(dim=0)      # MC 方差 = 認識不確定性 (epistemic uncertainty)
```

### 10.2 Hard OOD 策略

```
if var > threshold:
    if 在 grace period 內: 保持上一個有效預測
    else: 回退為零偏置 (zero fallback)
```

### 10.3 Soft OOD 策略（推薦）

不做硬切換，而是依 MC 方差動態調整 Hybrid ESKF 中 ML 更新的噪音標準差：

$$\sigma_{ml}(k) = \sigma_{base} \times \left(1 + s \times \frac{\text{var}(k)}{\text{median}(\text{var})}\right)$$

方差高時自動降低對 ML 的信任度，避免硬切換造成的偏置不連續。

---

## 11. 交叉驗證

### 11.1 Leave-One-Sequence-Out (LOSO)

```
EuRoC 5 序列：V1_02, V1_03, V2_01, V2_02, V2_03
每輪留出 1 序列做測試，用其餘 4 序列訓練
重複 5 次，報告均值 ± 標準差
```

**防洩漏機制**：正規化器（normalizer）僅在訓練集上 fit，避免測試集資訊洩漏。

---

## 12. 實驗結果

### 12.1 EuRoC 逐序列訓練（Per-Sequence, 200 Hz）

| 序列 | MLP | LSTM v1 | LSTM v2 | TCN |
|------|-----|---------|---------|-----|
| V1_02 | 2.02° (98.87%) | 0.55° (99.69%) | 0.56° (99.69%) | 0.62° (99.65%) |
| V1_03 | 2.83° (98.30%) | 2.83° (98.31%) | 2.62° (98.43%) | 2.82° (98.31%) |
| V2_01 | 1.27° (99.18%) | 1.09° (99.29%) | 0.83° (99.46%) | 1.29° (99.16%) |
| V2_02 | 2.07° (98.29%) | 1.81° (98.51%) | 1.66° (98.63%) | 1.63° (98.65%) |
| V2_03 | 1.85° (98.54%) | 1.79° (98.59%) | 1.96° (98.45%) | 2.07° (98.36%) |
| **均值** | **2.01° (98.64%)** | **1.61° (98.88%)** | **1.53° (98.93%)** | **1.69° (98.83%)** |

> 文獻參照：DenoisIMU（Brossard 2020, dilated CNN）在 EuRoC 的均值方向誤差為 1.56°。本系統 LSTM v2 達到 1.53°，具 SOTA 競爭力。

### 12.2 EuRoC LOSO 交叉驗證

| 模型 | 均值改善 | 標準差 | 均值誤差 | 最差 fold |
|------|---------|--------|---------|----------|
| MLP | 95.57% | 2.30% | 6.66° | V2_01 (12.16°) |
| LSTM v1 | 95.94% | 2.77% | 6.01° | V2_01 (12.27°) |
| LSTM v2 | **96.01%** | 2.66% | **5.64°** | V2_01 (10.10°) |
| TCN | 95.92% | **2.17%** | 6.06° | V2_01 (11.06°) |

### 12.3 TUM-VI room1（GTSAM 平滑標籤）

| 模型 | 最終誤差 | 改善幅度 |
|------|---------|---------|
| Hybrid ML+ESKF (MLP) | **2.06°** | **70.5%** |
| MLP only | 4.51° | 35.5% |
| LSTM v1 only | 4.32° | 38.3% |
| TCN only | 4.08° | 1.4% |

### 12.4 合成資料

| 模型 | 改善幅度 | 說明 |
|------|---------|------|
| MLP | 84.4% | 17.24° → 2.68° (seed=123) |
| LSTM v1 | 96.4% | 最佳合成結果 |

---

## 13. 模型匯出

支援兩種格式用於部署：

```python
# ONNX 匯出
torch.onnx.export(model, dummy_input, "model.onnx")

# TorchScript 匯出
scripted = torch.jit.script(model)
scripted.save("model_scripted.pt")
```

---

## 14. 關鍵洞見與已知限制

### 14.1 已驗證的洞見

1. **標籤品質決定一切**: EuRoC GT bias（42× cleaner）→ 98%+ 改善；TUM-VI 原始標籤 → 災難性結果
2. **SO(3) log-map 遠優於四元數有限差分**: 9.4× 降噪
3. **Hybrid 的價值在偏置平滑**: random-walk 模型，不是加速度計修正
4. **Hard OOD 回退有害**: 偏置不連續破壞積分；應使用 soft OOD
5. **LSTM v2 在乾淨資料上僅邊際改善**: 注意力+LayerNorm 對泛化略有幫助，但在逐序列訓練中改善有限
6. **TCN 一致性最高**: LOSO 標準差最低（2.17%），但均值不如 LSTM v2
7. **複雜模型在雜訊標籤上過擬合**: LSTM v2 和 TCN 在 TUM-VI 表現劣於簡單的 v1

### 14.2 已知限制

- **無真實硬體驗證**: 所有結果基於公開資料集
- **無溫度瞬態測試**: 溫度特徵僅在合成正弦波上驗證
- **逐序列訓練**: Per-sequence 是業界標準做法，但泛化能力有限
- **N=5 統計功效不足**: LOSO 交叉驗證需補充 bootstrap 信賴區間
- **無跨資料集遷移**: 未測試 EuRoC 訓練 → TUM-VI 測試

---

## 15. 目錄結構

```
mems_ai_calibration_pytorch/
├── src/mems_ai_calibration/
│   ├── dataset.py              # NpzDataset + 特徵工程
│   ├── training.py             # 訓練管線（MLP/LSTM/TCN）
│   ├── evaluation.py           # 姿態漂移評估
│   ├── cross_validation.py     # LOSO 交叉驗證
│   ├── kinematics.py           # 四元數運算、積分、誤差
│   ├── imu_error_models.py     # 合成 IMU 誤差模型
│   ├── ood.py                  # MC Dropout OOD 偵測
│   ├── export.py               # ONNX/TorchScript 匯出
│   ├── registry.py             # 資料集登錄與管理
│   ├── robustness.py           # 穩健性掃描
│   ├── manifest.py             # 實驗 manifest 記錄
│   ├── models/
│   │   ├── mlp.py              # MLP 模型
│   │   ├── lstm.py             # BiasLSTM v1/v2 + AttentionPooling
│   │   └── tcn.py              # BiasTCN + SpatialDropout
│   ├── filters/
│   │   ├── eskf.py             # Error-State Kalman Filter
│   │   └── hybrid_eskf.py      # Hybrid ML+ESKF（三源融合）
│   ├── smoothing/
│   │   └── gtsam_smoother.py   # GTSAM 因子圖批次平滑器
│   ├── converters/
│   │   ├── euroc.py            # EuRoC MAV → NpzDataset
│   │   └── tumvi.py            # TUM-VI → NpzDataset
│   └── analysis/
│       └── allan.py            # Allan 變異數分析
├── configs/                     # YAML 配置檔
├── scripts/                     # 執行腳本
├── tests/                       # 284 個測試
├── data/                        # 資料檔案（.npz）
└── runs/                        # 訓練產物
```

---

## 16. 快速上手

```bash
# 安裝依賴
uv sync

# 執行一鍵 demo（合成資料 + MLP）
PY="uv run python" make demo

# 執行全部測試
uv run pytest -q              # 284 tests

# 程式碼風格檢查
uv run ruff check .           # 0 errors

# 帶時間戳的實驗
PY="uv run python" make experiment
```

---

## 附錄 A：數學符號表

| 符號 | 說明 | 單位 |
|------|------|------|
| $\omega$ | 角速度 | rad/s |
| $b_g$ | 陀螺儀偏置 | rad/s |
| $q$ | 姿態四元數 (w,x,y,z) | — |
| $\Delta t$ | 取樣間隔 | s |
| $P$ | 誤差狀態協方差 | — |
| $K$ | 卡爾曼增益 | — |
| $\sigma_{rw}$ | 偏置隨機遊走標準差 | rad/s/√Hz |
| ARW | 角隨機遊走 | °/√hr |
| BI | 偏置不穩定度 | °/hr |

## 附錄 B：資料格式對照

| 欄位 | 型別 | 形狀 | 說明 |
|------|------|------|------|
| `t` | float64 | (N,) | 時間戳（秒） |
| `omega_true` | float64 | (N,3) | 真實角速度 |
| `omega_meas` | float64 | (N,3) | 量測角速度（含偏置） |
| `acc_true` | float64 | (N,3) | body frame 重力向量 |
| `temp` | float64 | (N,) | 溫度 |
| `quat_true` | float64 | (N,4) | 真實姿態四元數 |
| `bias_true` | float64 | (N,3) | 陀螺儀偏置 |
