# C3: PINN Shuffle Bug 技術報告

> **日期**: 2026-02-26
> **狀態**: 已修復 (commit `992e3c4`)
> **嚴重度**: Critical — 使所有 PINN 實驗的物理正則化完全失效
> **發現來源**: Deep Rigorousness Audit (`DEEP_RIGOROUSNESS_AUDIT_20260225.md`)

---

## 1. Bug 描述

### 問題

`cross_validation.py` 中 `_train_fold()` 的訓練 DataLoader **無條件使用 `shuffle=True`**，
即使啟用了需要時序順序的物理約束 loss（`bias_smooth` 或 `pinn`）。

### 受影響的代碼（修復前）

```python
# cross_validation.py, _train_fold(), line ~321 (commit bd81338)
tr_loader = build_dataloader(
    tr_ds,
    batch_size=eff_bs,
    shuffle=True,       # ← 始終 shuffle，不管 physics_loss 設定
    ...
)
```

### 修復後

```python
# cross_validation.py, _train_fold() (commit 992e3c4)
use_shuffle = cfg.physics_loss == "none"
tr_loader = build_dataloader(
    tr_ds,
    batch_size=eff_bs,
    shuffle=use_shuffle,  # ← 有物理 loss 時自動關閉 shuffle
    ...
)
```

---

## 2. 為什麼這是嚴重問題

### 2.1 PINN 的物理假設

本專案的 PINN loss 有兩個組件，**都依賴時序順序**：

#### (a) Quaternion Integration Consistency Loss

```python
# training.py:246-271
def compute_pinn_quat_loss(bias_pred, omega_meas_seq, quat_true_seq, dt):
    # 從 t=0 開始，用預測的 bias 校正 omega，逐步積分四元數
    for t in range(seq_len):
        dq = quat_from_omega(omega_corr[:, t, :], dt)
        q = normalize(q * dq)  # q_{t+1} = q_t ⊗ Δq(ω_corrected, dt)
    # 比較積分結果與 ground truth
    loss = mean(angle_error(q_pred, q_true)²)
```

此 loss 要求 batch 內的序列維持正確的時間順序，因為它沿時間軸積分旋轉。

#### (b) Bias Smooth Regularization

```python
# cross_validation.py:529-530, 535-536
diff = pred[1:] - pred[:-1]        # 相鄰樣本的預測差異
loss += weight * mean(diff * diff)  # 懲罰相鄰預測的跳變
```

此 loss 的物理假設：gyro bias 在短時間內（相鄰樣本間）應該平滑變化。

### 2.2 Shuffle 如何破壞這些假設

當 `shuffle=True` 時，DataLoader 隨機排列 batch 內的樣本順序：

```
原始時序:  [t=0.01, t=0.02, t=0.03, t=0.04, t=0.05]
Shuffle 後: [t=0.04, t=0.01, t=0.05, t=0.02, t=0.03]
```

**對 bias_smooth 的影響：**

```
pred[1:] - pred[:-1] 本應計算:
  正確: bias(t=0.02) - bias(t=0.01)  → 物理上合理的小變化
  實際: bias(t=0.01) - bias(t=0.04)  → 隨機兩點的差異，無物理意義
```

這讓 smooth loss 退化為一個**意外的弱 L2 正則化**：它不再強制時間平滑性，
而是懲罰「任意兩個隨機時間點的預測差異」，等價於推動所有預測趨向同一個值。

**對 PINN quaternion loss 的影響：**

對 LSTM/TCN 等序列模型，輸入是滑動窗口序列 `(B, T, features)`，
shuffle 打亂的是 batch 維度 B（不同序列之間的順序），
而序列內部的時間步（T 維度）仍然保持正確。因此 quaternion integration loss
在序列模型上受 shuffle 影響較小——**但 smooth loss 仍然受影響**，
因為它計算的是 batch 維度上 `pred[i+1] - pred[i]` 的差異。

### 2.3 量化影響估計

| 模式 | smooth loss 計算 | 實際意義 |
|------|-----------------|---------|
| `shuffle=False`（正確） | `bias(t+Δt) - bias(t)` | 懲罰時間上的跳變 |
| `shuffle=True`（Bug） | `bias(t_random_a) - bias(t_random_b)` | 懲罰任意兩點差異（弱 L2） |

由於 bias 預測值在不同時間點之間的變異本身就不大（典型 std ~ 1e-4 rad/s），
shuffle 後的 smooth loss 梯度量級可能只有正確版本的 **10-50%**，
且方向與物理約束無關。

---

## 3. 影響範圍

### 3.1 受影響的實驗

| 實驗集 | 機器 | Physics Mode | 受影響 | 說明 |
|--------|------|-------------|--------|------|
| `mx_confirmatory_lstm10` (160 runs) | 3090 | pinn + base | **PINN runs 受影響** | 舊代碼，shuffle=True |
| `mx_4080_aggressive` | 4080 | pinn + base | **PINN runs 受影響** | 舊代碼 |
| `mx_submission_midhigh` (200 runs) | 4080 | pinn + base | **PINN runs 受影響** | 舊代碼 |
| Spark Study A (60 runs) | DGX Spark | OOD only, no PINN | **不受影響** | 無物理 loss |
| Spark Study B (100 runs) | DGX Spark | PINN lambda sweep | **全部受影響** | 舊代碼，shuffle=True |
| `mx_bugfix_*` (120 runs) | 3090/4080-0/4080-1 | pinn + base | **已修復** | commit 992e3c4 |

### 3.2 不受影響的實驗

- **所有 `physics_mode=none` (base) 的實驗**：無物理 loss，shuffle 不影響
- **所有 OOD-only 實驗**：OOD 不涉及物理 loss
- **Spark Study A** (OOD percentile sweep)：無 PINN
- **Spark Study C** (Label noise)：無 PINN

### 3.3 對先前分析的影響

PINN Comprehensive Analysis (`PINN_COMPREHENSIVE_ANALYSIS_20260223.md`) 中的 349 runs：
- **PINN 在 EuRoC 上無效** (d=-0.13, p=0.55) — 部分原因可能是 C3 bug
- **PINN 在 TUM-VI LSTM 上顯著** (d=-0.59, p=0.016) — 可能是意外的弱 L2 正則化效果
- 修復後需要重新驗證這些結論

---

## 4. 修復細節

### Commit

```
992e3c4 Fix 8 critical statistical and training bugs from deep rigorousness audit
```

### 變更

```diff
- tr_loader = build_dataloader(
-     tr_ds, batch_size=eff_bs, shuffle=True, ...
- )
+ use_shuffle = cfg.physics_loss == "none"
+ if not use_shuffle:
+     logger.info("C3: shuffle disabled for physics_loss=%s", cfg.physics_loss)
+ tr_loader = build_dataloader(
+     tr_ds, batch_size=eff_bs, shuffle=use_shuffle, ...
+ )
```

### 設計決策

- **不用 `shuffle=False` for all**：對無物理 loss 的 base 實驗，shuffle 是標準做法，
  有助於 SGD 收斂和泛化
- **條件判斷基於 `cfg.physics_loss`**：明確地只在有物理約束時關閉 shuffle
- **添加 logging**：方便追蹤哪些 fold 使用了 shuffle=False

### 潛在 trade-off

關閉 shuffle 可能導致：
- 訓練初期梯度估計更不穩定（batch 來自連續時間段，不如 shuffle 多樣）
- 每個 epoch 的 batch 組成固定（可透過 epoch-level 重新切割 batch 邊界緩解）

但這是正確的做法：物理約束的正確性 > SGD 的便利性。

---

## 5. 驗證計劃

修復後的 120 runs bugfix matrix 正在三台 GPU 上執行：

| 機器 | 矩陣 | 包含 PINN | 狀態 |
|------|------|----------|------|
| 3090 | `mx_bugfix_tcnpinn_euroc_20260226` | ✅ TCN PINN | 進行中 |
| 4080-0 | `mx_bugfix_mlptcn_base_20260226` | ❌ base only | 進行中 |
| 4080-1 | `mx_bugfix_tcnpinn_tumvi_20260226` | ✅ TCN PINN | 進行中 |

完成後將與舊 PINN 結果做配對比較，預期：
1. PINN smooth loss 的梯度方向更一致
2. PINN 效果（如果真實存在）應該更顯著
3. 如果修復後 PINN 仍然無效，則說明 PINN 本身在此任務上確實不適用

---

## 6. 給 Spark Study B 的建議

Spark 上正在跑的 Study B（PINN lambda sweep, 1/100 complete）使用舊代碼，
所有 PINN 結果都會帶有 C3 bug。建議：

1. **Kill Study B**
2. **同步 commit 992e3c4 到 Spark**
3. **重啟 Study B**（有 checkpoint 機制，但需清除已完成的 1 個受污染結果）

---

## 附錄：相關 Bug

| Bug ID | 問題 | 與 C3 的關係 |
|--------|------|-------------|
| C1 | Normalizer 資料洩漏 | 獨立問題，不影響 PINN |
| C2 | 同 seed 跨 fold | 獨立問題 |
| C4 | p-value 校正 | 後處理，不影響訓練 |
| C5 | 配對比較順序 | 後處理，不影響訓練 |
