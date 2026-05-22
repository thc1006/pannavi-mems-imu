# ADR-002: LSTM + PINN 物理損失訓練計畫

## Status
In Progress (2026-02-15) — v2（深度審查修訂版；資料下載/轉檔與日誌基礎已完成）

## Context

### 動機
目前本 repo 的物理正則化僅有 `bias_smooth`（相鄰時間步 bias 差值的 L2 範數），這是一個**零階**約束，只確保 bias 預測不會劇烈跳動。然而，IMU 校正問題蘊含豐富的物理結構（四元數運動學、旋轉體動力學、溫度模型、誤差模型結構），這些都未被利用。

### 參考論文

**主要參考**:
- [Physics-informed neural network for predicting orbital parameters of LEO satellites using TLE dataset](https://www.sciencedirect.com/science/article/pii/S0273117726000414) (Advances in Space Research, 2026)
  - LSTM 骨幹 + 軌道力學物理約束
  - 關鍵結果：PINN 比 baseline LSTM 改善 59.5%（傾角）和 59.1%（平近點角）
  - 位置/速度誤差分別降低 87%/70%（IRIDIUM 7）和 50%/72%（ORBCOMM FM26）
  - **方法論可遷移**：將軌道力學約束替換為旋轉運動學約束

**輔助參考**:
- [TE-PINN](https://arxiv.org/abs/2409.16214) (2024): 四元數運動學 + 剛體動力學作為 PINN 約束，Euler 角誤差降低 36.84%
- [MoRPI-PINN](https://arxiv.org/abs/2507.18206) (2025): `L_total = λ_data·L_data + λ_init·L_init + λ_phys·L_phys`，比純數據驅動改善 85%
- [SSPINNpose](https://openreview.net/forum?id=eTWRCiMQ1z) (ICLR 2025): 自監督 PINN，無需 ground truth

### 現有基礎設施

| 元件 | 位置 | 狀態 |
|------|------|------|
| BiasLSTM v2 | `models/lstm.py` | 已完成（LayerNorm, residual, attention pooling） |
| 物理損失框架 | `training.py:175-184` | 僅 `bias_smooth`，需大幅擴充 |
| 四元數運動學 | `kinematics.py` | NumPy 實作，需 PyTorch 可微分版 |
| IMU 誤差模型 | `imu_error_models.py` | NumPy 模擬器，需提取物理常數 |
| 態度積分+評估 | `evaluation.py` | NumPy，PINN 需 autograd 版 |
| TrainConfig | `training.py:26-103` | 已有 `physics_loss`/`physics_loss_weight` 欄位 |
| 資料契約 | `dataset.py` | NPZ 包含 `t, omega_true/meas, acc_true, temp, quat_true, bias_true` |
| 日誌系統 | `physics/pinn_logger.py`, `training.py` | 已有 `PINNTrainingLogger` + `EpochMetrics` + `training.log/pinn_history.json`；仍需補齊 PINN 專屬 loss 分解欄位 |

### 2026-02-15 資料狀態快照（與本 ADR 相關）

- EuRoC Vicon Room 1/2 已完成下載（約 12GB）：`data/euroc_raw_downloads/vicon_room1.zip`, `data/euroc_raw_downloads/vicon_room2.zip`
- EuRoC 五序列已完成轉檔並註冊到 dataset manifest：
  - `data/euroc_V1_02.npz`
  - `data/euroc_V1_03.npz`
  - `data/euroc_V2_01.npz`
  - `data/euroc_V2_02.npz`
  - `data/euroc_V2_03.npz`
- 路徑處理已修正：
  - sequence symlink 改為絕對路徑，避免 broken link
  - pipeline 會自動解開序列內層 zip（`{seq}.zip`），確保 `mav0/imu0/data.csv` 存在

### 現有訓練管線的已知缺陷（PINN 前置條件）

| # | 缺陷 | 影響 | 嚴重度 |
|---|------|------|--------|
| D1 | `history.npy` 仍以 `train_mse`/`val_mse` 為主；雖已加入 `train_loss_*` 欄位，但尚未完整對齊 PINN 多項 loss | PINN 各 loss term 的離線分析仍不完整 | 中 |
| D2 | 無 `dt`（取樣間隔）在訓練管線中傳遞 | L_quat 需要精確 dt 做積分 | 高 |
| D3 | 已有梯度範數監控與記錄（`PINNTrainingLogger`），但尚未加入 PINN-specific 告警規則（如 loss 比值/梯度衝突） | PINN 診斷能力尚未完整 | 中 |
| D4 | DataLoader 只傳 `(X, Y)` 二元組 | PINN 需要額外的物理量 | 高 |
| D5 | Python logging 已導入（`training.log`），但目前主要覆蓋 baseline + `bias_smooth` 流程 | PINN 細項追蹤仍需擴充 | 低 |

---

## Decision

### 總體架構：三層物理損失 + 結構化日誌

```
L_total = L_data + λ_quat·L_quat + λ_smooth·L_smooth + λ_temp·L_temp
           ↑          ↑                ↑                    ↑
       Huber MSE   四元數積分      bias 時序平滑          溫度模型
       (已有)     一致性(新)       (已有,強化)           一致性(新)

                    ┌──────────────────┐
                    │  PINNLogger      │ ← 新增！所有 loss term + 梯度 + 超參數
                    └──────────────────┘
```

每一層的物理意義與數學定義如下：

---

### L1: `L_data` — 資料驅動損失（已有）

```
L_data = HuberLoss(b_pred, b_true, δ)
```

- 在乾淨標籤（合成、EuRoC）使用 MSE
- 在雜訊標籤（TUM-VI GTSAM）使用 Huber（δ=0.001 已驗證）
- **不修改**，維持現有行為

---

### L2: `L_quat` — 四元數積分一致性損失（新增，核心）

**物理動機**：校正後的角速度 `ω_corr = ω_meas - b_pred` 積分所得的姿態應趨近 ground truth。

**數學定義**：

```
給定序列 {ω_meas[t], b_pred[t], q_true[t]}，t = 0..T-1:

1. 校正角速度：
   ω_corr[t] = ω_meas[t] - b_pred[t]

2. 差分四元數（exponential map）：
   θ = |ω_corr[t]| · dt
   axis = ω_corr[t] / max(|ω_corr[t]|, ε)
   dq[t] = [cos(θ/2), sin(θ/2) · axis]

   ※ 小角度近似（θ < 1e-7）：dq ≈ [1, ω·dt/2]

3. 累積積分：
   q_pred[0] = q_true[0]   （已知初始條件）
   q_pred[t+1] = q_pred[t] ⊗ dq[t]
   q_pred[t+1] = q_pred[t+1] / |q_pred[t+1]|  （單位約束）

4. 角度誤差（使用 atan2 避免 arccos 梯度問題）：
   q_err[t] = q_pred[t] ⊗ conj(q_true[t])
   θ_err[t] = 2 · atan2(‖q_err[t].xyz‖, |q_err[t].w|)
   ※ 不使用 arccos！arccos 在 |w|→1 時梯度→∞
   ※ 不使用 asin！asin 在 |x|→1 時也有相同問題
   ※ atan2 較 arccos/asin 穩定；但在少數點（如 w=0 且使用 |w|）仍可能不可微

5. 損失：
   L_quat = (1/T) · Σ_t θ_err[t]²
```

#### ⚠️ 關鍵設計問題 #1：LSTM 輸出維度不匹配

**問題**：BiasLSTM v2 輸出 `(batch, 3)` — 每個序列只預測**一個** bias。但 L_quat 需要**每個時間步**的 bias 來進行積分。

**解決方案（三選一）**：

| 方案 | 修改量 | 物理正確性 | 推薦 |
|------|--------|-----------|------|
| A. 假設 segment 內 bias 恆定 | 無 | 低（bias 實際在變） | Sprint 3 快速驗證 |
| B. 用 LSTM 全時間步輸出 | 中（移除 pooling，改用 per-timestep fc） | 高 | Sprint 4 精緻版 |
| C. 線性內插 segment 端點 bias | 低 | 中 | 折衷方案 |

**建議**：Sprint 3 先用方案 A（恆定 bias）快速驗證 L_quat 是否有效。若有效，Sprint 4 切換到方案 B。

**方案 B 的 LSTM 修改**（`BiasLSTM` forward 需新增 `return_sequence` 模式）：
```python
def forward(self, x, return_sequence=False):
    lstm_out, _ = self.lstm(x)          # (batch, seq_len, hidden)
    lstm_out = self.layer_norm(lstm_out)
    if return_sequence:
        # 每個時間步都產出 bias 預測
        return self.fc(self.output_drop(lstm_out))  # (batch, seq_len, 3)
    # 原有行為：pooling → single prediction
    pooled = self.pool(lstm_out) if self.cfg.pooling == "attention" else lstm_out[:, -1]
    return self.fc(self.output_drop(pooled))  # (batch, 3)
```

#### ⚠️ 關鍵設計問題 #2：分段積分與 batch 的對齊

**問題**：LSTM 輸入是重疊滑動窗口（`build_sequences`），每個 sample 是獨立的 `(seq_len, D)` 序列。`shuffle=False` 時，batch 內的 sample 是時間連續的，但 sample 之間有 `seq_len-1` 步的重疊。

**分段積分不能直接用 batch sample 做**，因為：
- sample[0] 對應 t=0..seq_len
- sample[1] 對應 t=1..seq_len+1
- 它們不是「接續」的，而是「重疊」的

**正確做法**：
```
L_quat 不在 batch level 做積分。
而是在每個 sample 的 seq_len 內部做積分。

方案 A（恆定 bias）：
  對每個 sample i:
    b_i = model(X[i])                          # (3,)
    ω_corr = ω_meas_raw[i, :, :] - b_i        # (seq_len, 3)
    q_integrated = integrate(ω_corr, dt, q_true[i, 0])  # (seq_len, 4)
    L_quat_i = mean(angle_error(q_integrated, q_true[i])²)

方案 B（per-timestep bias）：
  對每個 sample i:
    b_seq_i = model(X[i], return_sequence=True)  # (seq_len, 3)
    ω_corr = ω_meas_raw[i, :, :] - b_seq_i      # (seq_len, 3)
    q_integrated = integrate(ω_corr, dt, q_true[i, 0])
    L_quat_i = mean(angle_error(q_integrated, q_true[i])²)
```

這意味著 **PINNDataset 需要提供 per-sample 的完整 `quat_true` 序列 `(N, seq_len, 4)`**，而不僅是端點 `(N, 4)`。

#### ⚠️ 關鍵設計問題 #3：quat_from_omega_torch 的數值穩定性

`quat_from_omega` 涉及 `sin(θ/2) / ‖ω‖` 的計算。當 `‖ω‖→0`（裝置靜止時常見），分子分母同時趨零。

**解決**：
```python
def quat_from_omega_torch(omega: Tensor, dt: float) -> Tensor:
    norm = torch.norm(omega, dim=-1, keepdim=True)  # (..., 1)
    theta = norm * dt
    half = theta * 0.5

    # 穩定版：用 sinc 避免 0/0
    # sin(θ/2) / ‖ω‖ = sin(θ/2) / (θ/dt) = dt * sin(θ/2) / θ = dt/2 * sinc(θ/2/π)
    # 但 torch.sinc(x) = sin(πx)/(πx)，所以：
    # sin(half) / norm = dt * sin(half) / theta
    #                  = (dt/2) * (sin(half) / half)  when half ≠ 0

    # 安全除法：
    safe_half = torch.where(half.abs() < 1e-8, torch.ones_like(half), half)
    sinc_half = torch.where(
        half.abs() < 1e-8,
        torch.ones_like(half),  # lim sin(x)/x = 1
        torch.sin(safe_half) / safe_half
    )
    vec = omega * (0.5 * dt * sinc_half / torch.clamp(norm, min=1e-12)) * norm
    # 化簡：vec = omega * (dt/2) * sinc_half  （因為 norm 在分子分母抵消）
    vec = omega * (0.5 * dt) * sinc_half  # (..., 3) ← 正確！
    w = torch.cos(half)                    # (..., 1)
    return torch.cat([w, vec], dim=-1)     # (..., 4)
```

---

### L3: `L_smooth` — Bias 時序平滑損失（強化現有）

**物理動機**：Bias 是 random walk 過程，其變化率（drift rate）有界。

**現有實作**（`training.py:179-183`）：
```python
diff = pred[1:] - pred[:-1]
L_smooth = mean(diff * diff)
```

**強化方案**：增加二階平滑（曲率約束）

```
# 一階：drift rate
L_smooth_1 = (1/T) · Σ_t |b[t+1] - b[t]|²

# 二階：drift acceleration（新增）
L_smooth_2 = (1/T) · Σ_t |b[t+2] - 2·b[t+1] + b[t]|²

L_smooth = L_smooth_1 + α_2 · L_smooth_2
```

**物理約束**：drift rate 上界來自 Allan variance 分析結果：
- TUM-VI BMI160: BI = 5.44 °/hr → σ_drift ≈ 1.51e-3 °/s
- 可用此作為 L_smooth 的 normalizing constant

**注意**：L_smooth 不應依賴 batch 邊界。建議先在完整時間序列（或完整 fold）上計算，再切分成 batch；若只能 batch 內計算，需明確忽略跨 batch 差分，並在報告標註其對 batch size 敏感。

---

### L4: `L_temp` — 溫度-Bias 一致性損失（新增）

#### ⚠️ 關鍵設計問題 #4：原始 L_temp 公式有缺陷

**原始方案**（v1 ADR）：per-batch 線性回歸殘差。

**問題**：
1. 最小化殘差 = 強迫所有 bias 由溫度解釋 → 壓制 random walk、g-sensitivity 等非溫度成分
2. Per-batch 回歸的 `c_T` 不穩定（小 batch 雜訊大）
3. 若溫度無變化（ΔT≈0），回歸退化

**修正方案（v2）**：改用**溫度敏感度平滑性約束**

```
物理假設：∂b/∂T 應該是空間/時間平滑的（不應劇烈變化）

1. 局部溫度敏感度（只在 ΔT 足夠大時計算）：
   s[t] = (b[t+1] - b[t]) / (T[t+1] - T[t])    where |ΔT| > ε_temp

2. 損失：溫度敏感度的時間變異性
   L_temp = var(s)  = (1/K) · Σ_k (s[k] - mean(s))²

   其中 K 是滿足 |ΔT| > ε_temp 的有效時間步數量
```

**優點**：
- 不強迫 bias = f(T)，只要求溫度效應是穩定的
- 自動跳過恆溫時段（|ΔT| < ε_temp）
- 物理上合理：溫度係數 c_T 是材料屬性，短期內應恆定

**ε_temp 建議值**：
- 合成（swing=8°C, 120s）：ε_temp = 0.01°C（dt=0.01s, 溫度變化 ~0.02°C/step）
- TUM-VI/EuRoC（恆溫）：自動 disabled（幾乎所有 ΔT < ε_temp）

---

### 損失量級歸一化（新增章節）

#### ⚠️ 關鍵設計問題 #5：各 Loss 量級差異巨大

| Loss | 單位 | 典型量級（訓練初期） | 典型量級（收斂後） |
|------|------|---------------------|-------------------|
| L_data | (rad/s)² | 1e-4 ~ 1e-3 | 1e-6 ~ 1e-5 |
| L_quat | rad² | 0.01 ~ 1.0 | 1e-4 ~ 1e-3 |
| L_smooth | (rad/s)² | 1e-8 ~ 1e-6 | 1e-10 ~ 1e-8 |
| L_temp | (rad/s/°C)² | 視資料而定 | 視資料而定 |

若直接 `λ_quat=0.1`，L_quat 可能在初期主導總損失達 100 倍以上，壓制 L_data 的學習。

**歸一化策略**：

```python
# 在 warmup 結束時（epoch = warmup_epochs），記錄各項 loss 的 EMA：
L_data_ema = exponential_moving_average(L_data_values, alpha=0.1)
L_quat_ema = exponential_moving_average(L_quat_values, alpha=0.1)
L_smooth_ema = ...

# 之後每個 epoch，用 reference scale 歸一化：
L_total = L_data + λ_quat * (L_data_ema / L_quat_ema) * L_quat
                 + λ_smooth * (L_data_ema / L_smooth_ema) * L_smooth
                 + ...
```

此策略確保 `λ=1.0` 表示「此物理項與 data loss 等權」。

---

### 超參數建議

| 參數 | 建議值 | 來源/理由 |
|------|--------|-----------|
| λ_quat | 0.1 ~ 1.0 | **歸一化後**；1.0 = 與 L_data 等權 |
| λ_smooth | 0.01 ~ 0.1 | **歸一化後**；已有驗證（Phase 2.5）|
| λ_temp | 0.01 ~ 0.1 | **歸一化後**；輔助約束 |
| N_seg | = seq_len | 直接用 LSTM 的 seq_len；時間長度為 `seq_len * dt`（例：200 步在 200Hz 為 1s，在 100Hz 為 2s）|
| α_2 | 0.1 | 二階平滑權重（相對一階） |
| ε_temp | 0.01 °C | 溫度差異門檻 |

**自適應權重啟動策略**：
```
epoch < warmup_epochs:  L_total = L_data
epoch ≥ warmup_epochs:  物理損失逐步引入（線性 ramp-up 5 epochs）

λ_i(epoch) = λ_i * clamp((epoch - warmup_epochs) / 5, 0, 1)
```

---

## 結構化日誌系統設計（新增章節）

### ⚠️ 關鍵設計問題 #6：現有管線無日誌

現狀：
- `training.py` 僅用 `tqdm` 顯示進度條
- `history` 只存 `{"epoch", "train_mse", "val_mse"}`
- 無法追蹤個別 loss term、梯度範數、學習率、early stopping 狀態
- 出問題時幾乎無從 debug

### PINNLogger 設計

**新增檔案**：`src/mems_ai_calibration/physics/pinn_logger.py`

```python
import logging
from dataclasses import dataclass, field
from pathlib import Path
import json
import torch

logger = logging.getLogger("mems_ai_calibration.pinn")

@dataclass
class EpochMetrics:
    """單一 epoch 的完整指標。"""
    epoch: int
    lr: float

    # 各 loss term（train）
    train_loss_total: float
    train_loss_data: float

    # 各 loss term（val）
    val_loss_total: float
    val_loss_data: float

    # 其餘欄位用預設值（避免 dataclass non-default/default 順序錯誤）
    train_loss_quat: float = 0.0
    train_loss_smooth: float = 0.0
    train_loss_temp: float = 0.0
    val_loss_quat: float = 0.0
    val_loss_smooth: float = 0.0
    val_loss_temp: float = 0.0

    # 梯度監控
    grad_norm_total: float = 0.0
    grad_norm_max_param: str = ""
    grad_norm_max_value: float = 0.0

    # 物理約束品質
    mean_attitude_error_deg: float = 0.0   # L_quat 對應的物理量
    bias_drift_rate_deg_s: float = 0.0     # L_smooth 對應的物理量
    temp_sensitivity_std: float = 0.0       # L_temp 對應的物理量

    # 訓練狀態
    patience_counter: int = 0
    is_best: bool = False
    physics_warmup_active: bool = False

class PINNTrainingLogger:
    """結構化日誌，支援 JSON 檔案 + Python logging + 可選 TensorBoard。"""

    def __init__(self, outdir: Path, enable_tensorboard: bool = False):
        self.outdir = outdir
        self.history: list[EpochMetrics] = []
        self.outdir.mkdir(parents=True, exist_ok=True)

        # Python logging
        handler = logging.FileHandler(outdir / "training.log")
        handler.setFormatter(logging.Formatter(
            "%(asctime)s %(levelname)s %(message)s"
        ))
        # 避免重複 addHandler（例如多次呼叫 train）
        if not logger.handlers:
            logger.addHandler(handler)
        logger.setLevel(logging.DEBUG)

        # Optional TensorBoard
        self.writer = None
        if enable_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.writer = SummaryWriter(log_dir=str(outdir / "tb"))
            except ImportError:
                logger.warning("TensorBoard not available")

    def log_epoch(self, metrics: EpochMetrics) -> None:
        self.history.append(metrics)

        # 人類可讀日誌
        logger.info(
            f"E{metrics.epoch:03d} | "
            f"lr={metrics.lr:.2e} | "
            f"loss={metrics.train_loss_total:.6f} "
            f"(data={metrics.train_loss_data:.6f} "
            f"quat={metrics.train_loss_quat:.6f} "
            f"smooth={metrics.train_loss_smooth:.6f} "
            f"temp={metrics.train_loss_temp:.6f}) | "
            f"val={metrics.val_loss_total:.6f} | "
            f"grad={metrics.grad_norm_total:.4f} | "
            f"{'*BEST*' if metrics.is_best else ''}"
        )

        # 異常檢測
        if metrics.grad_norm_total > 10.0:
            logger.warning(
                f"E{metrics.epoch}: 梯度範數過大 ({metrics.grad_norm_total:.2f})，"
                f"最大參數: {metrics.grad_norm_max_param}"
            )
        if metrics.train_loss_quat > 0 and metrics.train_loss_quat > 10 * metrics.train_loss_data:
            logger.warning(
                f"E{metrics.epoch}: L_quat ({metrics.train_loss_quat:.6f}) "
                f"遠大於 L_data ({metrics.train_loss_data:.6f})，"
                f"考慮降低 λ_quat 或啟用歸一化"
            )

        # TensorBoard
        if self.writer:
            e = metrics.epoch
            self.writer.add_scalar("loss/total", metrics.train_loss_total, e)
            self.writer.add_scalar("loss/data", metrics.train_loss_data, e)
            self.writer.add_scalar("loss/quat", metrics.train_loss_quat, e)
            self.writer.add_scalar("loss/smooth", metrics.train_loss_smooth, e)
            self.writer.add_scalar("loss/temp", metrics.train_loss_temp, e)
            self.writer.add_scalar("val/total", metrics.val_loss_total, e)
            self.writer.add_scalar("grad/norm", metrics.grad_norm_total, e)
            self.writer.add_scalar("lr", metrics.lr, e)
            self.writer.add_scalar("physics/attitude_err_deg",
                                   metrics.mean_attitude_error_deg, e)

    def log_batch(self, epoch: int, batch_idx: int, losses: dict[str, float]) -> None:
        """每 N 個 batch 記錄一次（避免日誌過大）。"""
        logger.debug(
            f"E{epoch:03d} B{batch_idx:04d} | "
            + " ".join(f"{k}={v:.6f}" for k, v in losses.items())
        )

    def save(self) -> None:
        """將完整 history 存為 JSON。"""
        records = [vars(m) for m in self.history]
        (self.outdir / "pinn_history.json").write_text(
            json.dumps(records, indent=2, ensure_ascii=False),
            encoding="utf-8"
        )
        if self.writer:
            self.writer.close()

    def compute_grad_stats(self, model: torch.nn.Module) -> tuple[float, str, float]:
        """計算梯度範數統計。"""
        total_norm = 0.0
        max_norm = 0.0
        max_name = ""
        for name, p in model.named_parameters():
            if p.grad is not None:
                param_norm = p.grad.data.norm(2).item()
                total_norm += param_norm ** 2
                if param_norm > max_norm:
                    max_norm = param_norm
                    max_name = name
        total_norm = total_norm ** 0.5
        return total_norm, max_name, max_norm
```

### 梯度監控要記錄的關鍵項目

| 指標 | 來源 | 告警門檻 |
|------|------|----------|
| `grad_norm_total` | `torch.nn.utils.clip_grad_norm_` 回傳值 | > 10.0 |
| `grad_norm_max_param` | 梯度最大的參數名稱 | — |
| `L_quat / L_data` ratio | 損失比例 | > 10x |
| `train_loss` 連續上升 3 epochs | 過擬合/不穩定 | 觸發 auto-reduce λ |
| `val_loss_data` 上升但 `val_loss_quat` 下降 | 物理約束壓制泛化 | 調低 λ_quat |

---

## 實作計畫

### Sprint 0: 日誌基礎設施（前置條件，在 Sprint 1 之前）

**新增檔案**：`src/mems_ai_calibration/physics/__init__.py`, `pinn_logger.py`

**修改 `training.py`**：
- 在訓練迴圈中加入 per-loss-term 追蹤
- `history` 格式從 `{"epoch", "train_mse", "val_mse"}` 擴充為完整 `EpochMetrics`
- 加入 `logging.getLogger(__name__)` 取代現有 `print`/`tqdm`
- **向下相容**：非 PINN 模式下仍輸出簡化日誌

**修改 `TrainConfig`**：
```python
# 新增
pinn_dt: float = 0.0           # 取樣間隔（秒）；0 = 自動從資料推算
enable_tensorboard: bool = False
log_every_n_batches: int = 50   # batch 級別日誌頻率
```

---

### Sprint 1: PyTorch 可微分四元數模組

**新增檔案**：`src/mems_ai_calibration/physics/quat_torch.py`

```python
def quat_mul_torch(q1: Tensor, q2: Tensor) -> Tensor: ...
def quat_conj_torch(q: Tensor) -> Tensor: ...
def quat_normalize_torch(q: Tensor, eps: float = 1e-12) -> Tensor: ...
def quat_from_omega_torch(omega: Tensor, dt: float) -> Tensor: ...
def integrate_quat_segment_torch(omega: Tensor, dt: float, q0: Tensor) -> Tensor: ...
def quat_angle_error_torch(q_est: Tensor, q_true: Tensor) -> Tensor: ...
```

**關鍵實作細節**：

1. **角度誤差用 `atan2`**（見 L2 章節；較穩定但非處處光滑）：
```python
def quat_angle_error_torch(q_est, q_true):
    q_err = quat_mul_torch(q_est, quat_conj_torch(q_true))
    w = q_err[..., 0:1]        # (..., 1)
    xyz = q_err[..., 1:4]      # (..., 3)
    xyz_norm = torch.norm(xyz, dim=-1, keepdim=True)  # (..., 1)
    return 2.0 * torch.atan2(xyz_norm, w.abs()).squeeze(-1)  # (...)
```

2. **小角度安全的 `quat_from_omega`**（見 L2 #3 章節）

3. **integrate_quat_segment_torch 必須是 for-loop**（sequential dependency）：
```python
def integrate_quat_segment_torch(omega, dt, q0):
    """
    omega: (T, 3)
    q0: (4,)
    Returns: (T+1, 4) — 包含 q0
    """
    T = omega.shape[0]
    qs = [q0]
    for t in range(T):
        dq = quat_from_omega_torch(omega[t], dt)
        q_next = quat_mul_torch(qs[-1], dq)
        q_next = quat_normalize_torch(q_next)
        qs.append(q_next)
    return torch.stack(qs, dim=0)  # (T+1, 4)
```

4. **batch 化**：外層用 `vmap` 或手動 batch loop + `torch.utils.checkpoint`

**驗證**：
- 與 NumPy 版 kinematics.py 輸出數值一致（atol=1e-6）
- `torch.autograd.gradcheck` 通過
- 特殊 case：ω=0（靜止）、ω 極大（快速旋轉）、dt 極小

**測試**：~15 個 unit tests

---

### Sprint 2: 擴充物理損失模組 + PINN Dataset

**新增檔案**：`src/mems_ai_calibration/physics/pinn_losses.py`

```python
@dataclass
class PINNLossConfig:
    quat_weight: float = 0.0
    smooth_weight: float = 0.0
    smooth_order: int = 1
    smooth_alpha2: float = 0.1
    temp_weight: float = 0.0
    temp_epsilon: float = 0.01   # °C，溫度差異門檻
    seg_len: int = 100
    warmup_epochs: int = 10
    normalize_losses: bool = True # 損失量級歸一化
    quat_mode: str = "constant"  # "constant" | "sequence" | "interpolate"

def compute_quat_loss(
    bias_pred: Tensor,          # (batch, 3) 或 (batch, seq_len, 3)
    omega_meas_raw: Tensor,     # (batch, seq_len, 3)
    quat_true_seq: Tensor,      # (batch, seq_len+1, 4) ← 注意！需要完整序列
    dt: float,
    mode: str = "constant",
) -> tuple[Tensor, float]:
    """回傳 (loss, mean_error_deg) 用於日誌。"""
    ...

def compute_smooth_loss(
    bias_pred: Tensor,           # (batch, 3) — 連續 sample
    order: int = 1,
    alpha2: float = 0.1,
) -> Tensor: ...

def compute_temp_loss(
    bias_pred: Tensor,           # (batch, 3)
    temp: Tensor,                # (batch,)
    epsilon: float = 0.01,
) -> Tensor: ...
```

**新增 Dataset**：`src/mems_ai_calibration/physics/pinn_dataset.py`

```python
class PINNSequenceBuilder:
    """擴充 build_sequences()，同時建構 PINN 所需的物理量。"""

    @staticmethod
    def build(
        ds: NpzDataset,
        X_norm: np.ndarray,   # (N, D) 正規化後的特徵
        Y: np.ndarray,        # (N, 3) labels
        seq_len: int,
    ) -> dict[str, np.ndarray]:
        """回傳 dict：
        - X_seq: (M, seq_len, D)
        - Y_seq: (M, 3)
        - omega_meas_seq: (M, seq_len, 3)    ← 原始 ω_meas
        - quat_true_seq: (M, seq_len+1, 4)   ← 完整 q_true 序列（含初始）
        - temp_seq: (M,)                       ← 最後時間步溫度
        - dt: float
        """
        ...
```

#### ⚠️ 關鍵設計問題 #7：`quat_true_seq` 的對齊

`build_features_and_labels` 從 `window-1` 開始（前 `window-1` 步用於計算 window features）。`build_sequences` 再取 `seq_len` 步。所以 sample `i` 對應的原始時間步是：

```
feature 索引: i .. i+seq_len-1
原始時間索引: (i + window-1) .. (i + window-1 + seq_len-1)
所以 omega_meas_raw[i] = ds.omega_meas[i+window-1 : i+window-1+seq_len]
     quat_true_seq[i]  = ds.quat_true[i+window-1 : i+window-1+seq_len+1]
```

**必須仔細處理索引對齊，否則物理損失完全無效**。建議：
- 在 `PINNSequenceBuilder.build()` 中加入 sanity check
- 驗證方式：用 NumPy 積分 quat，與 L_quat 的 PyTorch 版比較

**修改 `TrainConfig`**：
```python
# PINN 相關（所有預設 = 關閉，向下相容）
physics_loss: str = "none"      # "none" | "bias_smooth" | "pinn"
pinn_quat_weight: float = 0.0
pinn_smooth_weight: float = 0.0
pinn_smooth_order: int = 1
pinn_smooth_alpha2: float = 0.1
pinn_temp_weight: float = 0.0
pinn_temp_epsilon: float = 0.01
pinn_seg_len: int = 100
pinn_warmup_epochs: int = 10
pinn_normalize_losses: bool = True
pinn_quat_mode: str = "constant"   # "constant" | "sequence"
pinn_dt: float = 0.0               # 0 = auto-detect from data
enable_tensorboard: bool = False
log_every_n_batches: int = 50
```

**測試**：~25 個 unit tests（各損失函數 × 各模式 × edge case）

---

### Sprint 3: LSTM-PINN 訓練整合

**修改 `training.py`**：

```python
# 訓練迴圈的核心修改（概念性 diff）：

# 建立 PINN dataset（需要額外物理量）
# 重要：先做時間切分，再各自 build_sequences，避免 train/val 重疊序列洩漏
if cfg.physics_loss == "pinn":
    pinn_data = PINNSequenceBuilder.build(ds, Xn, Y, cfg.seq_len)
    tr_ds = PINNDataset(
        X=pinn_data["X_seq"][:n_train],
        Y=pinn_data["Y_seq"][:n_train],
        omega_meas=pinn_data["omega_meas_seq"][:n_train],
        quat_true=pinn_data["quat_true_seq"][:n_train],
        temp=pinn_data["temp_seq"][:n_train],
    )
    dt = pinn_data["dt"]
else:
    # 現有行為不變
    tr_ds = TensorDataset(X_tr_tensor, Y_tr_tensor)

# 訓練迴圈
for epoch in range(cfg.epochs):
    model.train()
    batch_losses = defaultdict(list)

    for batch in tr_loader:
        if cfg.physics_loss == "pinn":
            xb, yb, omega_b, quat_b, temp_b = batch
        else:
            xb, yb = batch

        pred = model(xb.to(device))
        loss_data = loss_fn(pred, yb.to(device))

        loss_phys = torch.tensor(0.0, device=device)
        phys_breakdown = {}
        if cfg.physics_loss == "pinn" and epoch >= cfg.pinn_warmup_epochs:
            loss_phys, phys_breakdown = compute_pinn_loss(
                bias_pred=pred,
                omega_meas=omega_b.to(device),
                quat_true=quat_b.to(device),
                temp=temp_b.to(device),
                dt=dt,
                cfg=pinn_cfg,
                current_epoch=epoch,
            )

        loss_total = loss_data + loss_phys
        ...

        # 日誌
        batch_losses["data"].append(loss_data.item())
        batch_losses["total"].append(loss_total.item())
        for k, v in phys_breakdown.items():
            batch_losses[k].append(v)

    # Epoch-level 日誌
    pinn_logger.log_epoch(EpochMetrics(
        epoch=epoch,
        train_loss_total=mean(batch_losses["total"]),
        train_loss_data=mean(batch_losses["data"]),
        train_loss_quat=mean(batch_losses.get("quat", [0])),
        ...
    ))
```

**configs/euroc_lstm_pinn.yaml** 範例：
```yaml
model_type: lstm
seq_len: 200
lstm_hidden: 64
lstm_layers: 2
lstm_use_layer_norm: true
lstm_use_residual: true
lstm_pooling: attention

loss_fn: huber
huber_delta: 0.001

physics_loss: pinn
pinn_quat_weight: 0.1
pinn_smooth_weight: 0.01
pinn_smooth_order: 2
pinn_temp_weight: 0.0         # EuRoC 恆溫，關閉
pinn_seg_len: 200
pinn_warmup_epochs: 10
pinn_normalize_losses: true
pinn_quat_mode: constant      # Sprint 3 用 constant，Sprint 4 可切 sequence

temporal_split: true
enable_tensorboard: true
```

**資料流架構**（LSTM-PINN v2，修正版）：

```
NpzDataset
    │
    ├──► build_features_and_labels() ──► X(N,18), Y(N,3)
    │
    ├──► PINNSequenceBuilder.build()
    │       ├──► X_seq (M, seq_len, 18)
    │       ├──► Y_seq (M, 3)
    │       ├──► omega_meas_seq (M, seq_len, 3)    ← RAW, 未正規化
    │       ├──► quat_true_seq (M, seq_len+1, 4)   ← 完整序列
    │       ├──► temp_seq (M,)
    │       └──► dt (float)
    │
    ▼
PINNDataset(X_seq, Y_seq, omega_meas_seq, quat_true_seq, temp_seq)
    │
    ▼
DataLoader(shuffle=False, batch_size=512)
    │
    ▼
┌────────────────┐
│  BiasLSTM v2   │──► b_pred (batch, 3)
│                │    ┌─────────────────────────────────────────┐
│  (未來可選)    │──► │ b_pred_seq (batch, seq_len, 3) [方案B] │
└────────────────┘    └─────────────────────────────────────────┘
    │
    ├──► L_data = Huber(b_pred, Y_seq)
    │
    ├──► L_quat = quat_integration_loss(b_pred, omega_meas_seq, quat_true_seq, dt)
    │
    ├──► L_smooth = smooth_loss(b_pred_consecutive_in_batch)
    │
    ├──► L_temp = temp_sensitivity_smoothness(b_pred, temp_seq)
    │
    └──► L_total = L_data + Σ(λ_i * normalized(L_i))
              │
              ▼
         PINNLogger.log_epoch(all metrics)
              │
              ▼
         pinn_history.json + training.log + tb/
```

---

### Sprint 4: 實驗驗證（Ablation Study）

**Ablation 矩陣**（基於 EuRoC 5 序列 per-seq CV）：

| 實驗 | L_data | L_quat | L_smooth | L_temp | quat_mode | 預期效果 |
|------|--------|--------|----------|--------|-----------|----------|
| A. Baseline LSTM v2 | Huber | ✗ | ✗ | ✗ | — | 98.93%（已知） |
| B. + smooth only | Huber | ✗ | 0.01 | ✗ | — | ~99.0% |
| C. + quat (constant) | Huber | 0.1 | ✗ | ✗ | constant | **核心驗證** |
| D. + quat + smooth | Huber | 0.1 | 0.01 | ✗ | constant | 最穩定 |
| E. + quat (sequence) | Huber | 0.1 | 0.01 | ✗ | sequence | 物理精確版 |
| F. Full PINN (synthetic) | MSE | 0.1 | 0.01 | 0.01 | constant | 含溫度 |
| G. λ_quat sweep | Huber | 0.01~10 | ✗ | ✗ | constant | 敏感度 |

**TUM-VI 驗證**（room1-6 LOSO CV）：
- 核心假說：L_quat 提供正則化，解決 LSTM v2 在 TUM-VI 的過擬合（-17.3%）
- 對照組：baseline LSTM v2（原 configs）
- 統計：permutation test, bootstrap CI

**報告指標**（全部由 PINNLogger 自動記錄）：
- 各 loss term 收斂曲線
- 梯度範數趨勢
- L_quat/L_data 比值
- 物理量：attitude error (deg), bias drift rate (°/s)
- λ 敏感度熱力圖
- 統計顯著性

---

### Sprint 5: 自監督 PINN 模式（可選）

#### ⚠️ 關鍵設計問題 #8：自監督模式的 trivial solution

**問題**：若只有 `L_quat + L_smooth`，模型可能學到 `b_pred = ω_meas`（預測 bias = 全部量測值 → 校正後 ω = 0 → 完美靜止 → q 不變 → 完美匹配 q_true[0]？）

**不對**——因為 q_true 在變化（裝置在旋轉），所以 q_pred = q_true[0]（常數）會有大誤差。但模型仍可能學到次優解。

**額外約束防止 collapse**：
```
L_self = λ_quat · L_quat
       + λ_smooth · L_smooth
       + λ_mag · L_magnitude    ← 新增：bias 量級不應過大
       + λ_temp · L_temp

L_magnitude = max(0, mean(|b_pred|) - b_max)²
# b_max = 0.1 rad/s（典型 MEMS bias 上界）
```

---

## 實作優先序

```
Sprint 0 ──► Sprint 1 ──► Sprint 2 ──► Sprint 3 ──► Sprint 4
(Logger)    (quat_torch)  (PINN loss)   (整合)      (ablation)
                                            │
                                            ▼
                                      Sprint 5（可選）
                                      (self-supervised)
```

---

## 深度風險分析（15 項）

### 風險 1: 四元數積分梯度消失/爆炸（嚴重度：高）
- **問題**：sequential integration 是長度為 seq_len 的 chain rule，梯度衰減為 O(seq_len) 或發散
- **量化**：seq_len=200 + dt=0.005 → 200 步 chain；若每步梯度衰減 0.99x → 200 步後 ≈ 0.13x
- **緩解**：
  - 用 `torch.utils.checkpoint` 每 50 步做 checkpoint（省記憶體，不改梯度）
  - 若梯度 < 1e-8 → logger 告警，自動降低 seg_len
  - **降級方案**：改用 local quat loss（只看 1~3 步），完全避免長序列問題

### 風險 2: 損失量級不匹配（嚴重度：高）
- **問題**：L_quat 初期可能比 L_data 大 1000x
- **緩解**：歸一化策略（見上文）+ warmup + logger 自動告警

### 風險 3: LSTM 輸出 vs PINN 輸入的維度不匹配（嚴重度：高）
- **問題**：BiasLSTM 輸出 (batch, 3) 但 L_quat 需要 per-timestep bias
- **緩解**：Sprint 3 用 constant bias mode；Sprint 4 加入 `return_sequence`

### 風險 4: PINNDataset 索引對齊錯誤（嚴重度：高）
- **問題**：window offset + seq_len offset 的二重偏移極易出錯；另外若先 build_sequences 再切 train/val，會產生重疊序列洩漏
- **緩解**：
  - 必須有 sanity check：PyTorch 積分 vs NumPy 積分一致
  - 單元測試覆蓋所有 edge case（window=1, seq_len=1, seq_len=N）
  - 資料切分順序固定為：`split raw timeline -> build features -> build sequences`（train/val 各自處理）

### 風險 5: 訓練速度嚴重下降（嚴重度：中）
- **問題**：for-loop 積分不可向量化
- **量化**：batch=512, seq_len=200 → 512×200 = 102,400 次 quat_mul
- **緩解**：
  - sample-level 平行化（每個 sample 的積分獨立，可用 batch 操作）
  - 只在 1/K 的 batch 計算 L_quat（`pinn_quat_every_n_batches`）
  - 若 > 3x 慢 → 降級為 local quat loss

### 風險 6: L_temp 在恆溫資料集無效（嚴重度：低）
- **問題**：EuRoC/TUM-VI 溫度幾乎不變 → ΔT < ε_temp → L_temp = 0
- **緩解**：自動 disabled；只在合成資料上驗證

### 風險 7: 自監督 trivial solution（嚴重度：中）
- **問題**：見 Sprint 5 章節
- **緩解**：L_magnitude 約束 + bias 分佈先驗

### 風險 8: Early stopping 基準不明確（嚴重度：中）
- **問題**：validation loss 是否包含 PINN 項？
- **決定**：
  - **Early stopping 只看 val_loss_data**（純泛化指標）
  - **Model selection（best checkpoint）也只看 val_loss_data**
  - 物理損失是正則化，不應影響模型選擇
  - Logger 同時記錄 val_loss_total 以供分析

### 風險 9: 現有 370+ 測試回歸（嚴重度：中）
- **問題**：修改 training.py 可能破壞現有路徑
- **緩解**：
  - 所有 PINN 功能預設關閉
  - 新增 config 欄位有 default values
  - CI 跑 `pytest` 全套
  - `make demo` 不用 PINN

### 風險 10: YAML config 向下相容（嚴重度：低）
- **問題**：`train_mlp_bias_predictor.py` 手動從 YAML 提取欄位
- **緩解**：使用 `cfg.get("pinn_quat_weight", 0.0)` pattern（已有前例）

### 風險 11: dt 不一致（嚴重度：高）
- **問題**：不同資料集 dt 不同（合成 0.01s，TUM-VI/EuRoC 0.005s），但 dt 未在 training pipeline 中傳遞
- **緩解**：
  - `PINNSequenceBuilder.build()` 自動從 `ds.t` 推算
  - 加入 sanity check：用 `median(diff(ds.t))` 推算 dt，並以 `rtol=1e-3, atol=1e-5` 比對
  - dt 存入 manifest

### 風險 12: GPU 記憶體不足（嚴重度：中）
- **問題**：PINN 需要額外存 omega_meas_seq (M, 200, 3) + quat_true_seq (M, 201, 4)
- **量化**：M=10000, seq_len=200 → omega: 24MB, quat: 32MB → 總增 ~56MB
- **緩解**：仍在 GPU VRAM 預算內（DGX Spark 128GB）；若不夠，on-the-fly 計算

### 風險 13: double 精度需求（嚴重度：中）
- **問題**：四元數積分在 float32 下可能累積數值誤差
- **量化**：200 步積分，float32 ε ≈ 1e-7 → 200 步 ≈ 2e-5 誤差（可接受）
- **緩解**：quat_normalize 每步做；若不夠→ L_quat 內部用 float64

### 風險 14: Huber + PINN 的交互作用（嚴重度：中）
- **問題**：Huber loss 對大誤差截斷梯度，但 PINN loss 可能推向大誤差方向
- **緩解**：logger 監控 L_data 和 L_quat 的梯度方向是否衝突（cosine similarity < 0）

### 風險 15: 論文域遷移的有效性未驗證（嚴重度：中）
- **問題**：參考論文是軌道力學 PINN，不是 IMU 校正。物理約束的結構不同
- **緩解**：TE-PINN 和 MoRPI-PINN 已在 IMU 場景驗證 PINN 有效；本 ADR 用的是 IMU-specific 物理約束（四元數運動學），不是照搬軌道力學

---

## Alternatives Considered

### Alternative A: 直接用 Neural ODE 替代 LSTM
- **優點**：連續動力學，更符合 bias drift 的物理本質
- **缺點**：TRL 3，實作複雜度高，需要 `torchdiffeq` 依賴
- **結論**：待 LSTM-PINN 驗證後再考慮（Phase 3+）

### Alternative B: 僅用 L_smooth（不做四元數積分）
- **優點**：簡單，無梯度風險
- **缺點**：已在 Phase 2.5 驗證，改善有限；無法利用姿態 ground truth
- **結論**：L_smooth 是必要條件，但不充分；L_quat 是本 ADR 的核心新增

### Alternative C: End-to-end 態度預測（不預測 bias）
- **優點**：直接優化最終指標
- **缺點**：失去 bias 的物理可解釋性，無法與 ESKF 整合
- **結論**：與 Hybrid ML+ESKF 的設計哲學衝突，不採用

### Alternative D: Transformer + PINN（替代 LSTM）
- **優點**：Foundation model 已在 repo 中
- **缺點**：需先驗證 PINN 概念有效性；Transformer 的 PINN 整合更複雜
- **結論**：Sprint 4 若 LSTM-PINN 成功，Sprint 5+ 可遷移至 Transformer

### Alternative E: Wandb/MLflow 替代自建 Logger
- **優點**：功能完整、UI 好
- **缺點**：增加外部依賴；本專案追求 minimal dependency
- **結論**：先用 JSON + Python logging + 可選 TensorBoard；未來可加 Wandb adapter

---

## Success Criteria

### 最低可接受標準（Must Have）
1. PyTorch 四元數模組與 NumPy 版數值一致（atol < 1e-6）
2. PINN 損失可透過 YAML 配置啟用/關閉
3. `make demo` 和所有 370+ 測試不受影響
4. EuRoC per-seq CV 上，LSTM-PINN（實驗 D）≥ baseline LSTM v2（98.93%）
5. **PINNLogger 記錄完整的 per-loss-term 指標**（新增）
6. **索引對齊通過 sanity check**（新增）

### 目標標準（Should Have）
7. EuRoC improvement > 99.0%（當前 98.93%）
8. TUM-VI LOSO CV 上，LSTM-PINN 解決 v2 過擬合問題（目前 -17.3% → 至少 +10%）
9. Ablation study 完整，各物理損失項貢獻清晰
10. λ 敏感度分析完成
11. 梯度範數全程 < 10.0（無爆炸）

### 延伸標準（Nice to Have）
12. 自監督 PINN 模式可用（無需 bias ground truth）
13. 統計顯著性確認（permutation test p < 0.05）
14. TensorBoard 視覺化

---

## References

1. Physics-informed neural network for predicting orbital parameters of LEO satellites using TLE dataset. *Advances in Space Research*, 2026. [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S0273117726000414)
2. TE-PINN: Quaternion-Based Orientation Estimation using Transformer-Enhanced PINNs. arXiv:2409.16214, 2024. [arXiv](https://arxiv.org/abs/2409.16214)
3. MoRPI-PINN: A Physics-Informed Framework for Mobile Robot Pure Inertial Navigation. arXiv:2507.18206, 2025. [arXiv](https://arxiv.org/abs/2507.18206)
4. SSPINNpose: A Self-Supervised PINN for Inertial Pose and Dynamics Estimations. ICLR 2025. [OpenReview](https://openreview.net/forum?id=eTWRCiMQ1z)
5. Physics-Informed Neural Networks for Satellite State Estimation. arXiv:2403.19736, 2024. [arXiv](https://arxiv.org/abs/2403.19736)
6. ADR-001: Phase 3 Next Steps and Future Direction. 本 repo `docs/adr/ADR-001-next-steps.md`.
7. TUM-VI BMI160 Allan Variance Analysis. 本 repo `docs/ALLAN_VARIANCE_ANALYSIS.md`.

---

## 附錄 A：深度審查發現的問題清單

| # | 問題 | 嚴重度 | 影響的 Sprint | v1 ADR 狀態 | v2 修正 |
|---|------|--------|--------------|-------------|---------|
| 1 | 無結構化日誌系統 | 高 | 全部 | 未提及 | 新增 Sprint 0 + PINNLogger |
| 2 | LSTM 輸出 (batch,3) vs L_quat 需要 per-timestep bias | 高 | Sprint 2-3 | 未發現 | 新增 constant/sequence 兩模式 |
| 3 | arccos 梯度爆炸的替代方案 (asin) 同樣有問題 | 高 | Sprint 1 | 建議 asin | 改用 atan2 |
| 4 | L_temp 公式會壓制非溫度 bias 成分 | 高 | Sprint 2 | 線性回歸殘差 | 改用溫度敏感度平滑性 |
| 5 | 各 loss 量級差 1000x 以上 | 高 | Sprint 2-3 | 僅提及「normalize」 | 新增 EMA 歸一化策略 |
| 6 | dt 未在訓練管線中傳遞 | 高 | Sprint 2-3 | 未提及 | 新增 pinn_dt + 自動推算 |
| 7 | PINNDataset 索引二重偏移極易出錯 | 高 | Sprint 2 | 未詳述 | 新增 sanity check + 詳細索引公式 |
| 8 | 自監督 trivial solution 風險 | 中 | Sprint 5 | 未提及 | 新增 L_magnitude 約束 |
| 9 | Early stopping 基準不明確 | 中 | Sprint 3 | 未提及 | 決定只看 val_loss_data |
| 10 | 分段積分與重疊序列不兼容 | 中 | Sprint 2-3 | 假設 batch 連續 | 改為 sample 內部積分 |
| 11 | 訓練速度量化不足 | 中 | Sprint 3 | 模糊 | 新增量化估算（102K quat_mul） |
| 12 | float32 數值誤差 | 中 | Sprint 1 | 未提及 | 新增每步 normalize + 可選 float64 |
| 13 | Huber + PINN 梯度方向衝突 | 中 | Sprint 3-4 | 未提及 | Logger 監控 cosine similarity |
| 14 | quat_from_omega 小角度數值問題 | 中 | Sprint 1 | 部分提及 | 新增 sinc 安全版 |
| 15 | history 格式只有 train_mse/val_mse | 低→中 | Sprint 0 | 未提及 | 擴充為 EpochMetrics |
