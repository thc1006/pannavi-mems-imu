# Sionna RT integration (optional)

你們如果要做「AI 校正」而不只是在合成 IMU 上自嗨，Sionna RT 很有價值，因為它提供：

* 以 3D scene + materials 產生空間一致的 CIR/CFR
* 甚至能做 **differentiable calibration**：把材料參數/散射等當作可訓練參數，用量測來反推

## 兩個你們可直接拿來用的路線

### A) 先把 Sionna RT 當成「資料產生器」

1. 用 RT 生成 CIR/CFR time series（對齊 UE motion）
2. 抽成低維特徵（同 `docs/AODT_INTEGRATION.md`）
3. 併入 bias predictor 的 inputs（`preprocess.extra_features_path`）

### B) 把 RT 當成「可微分約束」

如果你們的最終目標是 INS/定位/追蹤閉環，那可把以下變數視為可訓練：

* IMU bias / scale / misalignment
* scene material params（或簡化版的 pathloss/scattering params）

然後讓 loss 同時包含：

* IMU propagation consistency（姿態漂移小）
* RT-predicted vs observed channel feature mismatch（例如 delay spread/snr 等）

這樣做的好處：你不是用 ML「硬猜」，而是把 ML 用在 **非線性系統辨識**。

## 相容性警告（2026-02 交叉驗證）

> **NVlabs/diff-rt-calibration** 自 2024 年 7 月起已停止維護（最後 commit: 2024-07-22），
> 且與 Sionna 1.0+ API 不相容（見 [GitHub Issue #794](https://github.com/NVlabs/sionna/issues/794)）。
>
> 影響：
> * 路線 B) 的 end-to-end differentiable calibration **不能直接用** diff-rt-calibration repo
> * 需自行將校正邏輯移植至 Sionna 1.0+ 的新 API
> * Sionna RT 本身（射線追蹤 + CIR/CFR 生成）仍可正常使用
>
> 建議：
> * MVP 階段只走路線 A)（資料產生器），避免踩 API 斷裂問題
> * 若需可微分校正，評估直接用 Sionna 1.0+ 的 `sionna.rt` 模組重寫

## Practical note

* MVP 階段：先走 A)，先把 external features 串起來
* 進階階段：再走 B)，但需注意 diff-rt-calibration 的相容性問題（見上方警告）
