# AODT integration (optional)

這份 repo 的核心 demo **不依賴 AODT**；但如果你們要「沒有硬體也能接近真實任務」，AODT 很適合用來產出 **可重現、可控、帶有物理意義的外部觀測**。

## 你們最可能用到的兩條路

### 1) ClickHouse SQL（CIR/CFR/metadata）

AODT 會把模擬資料存到 ClickHouse。官方 docs 在 *Additional Information* 裡列了 database schemas 與讀取 sample 的 Python 範例（包含 CIR/CFR）。

你們的做法可以是：

* 從 `cirs` / `cfrs` 等表抽出**低維、可解釋**特徵：
  - delay spread / mean delay / strongest path power
  - K-factor-like proxy（dominant path vs diffuse）
  - coherence bandwidth proxy
* 把這些特徵當作 bias predictor 的外生條件（例如用小 MLP/FiLM conditioning）

> 在「IMU-only 的漂移」難以被純 ML 完全辨識時，這類外部特徵能提供可觀測性：例如 RF/視覺/幾何場景特徵可用來判斷當前運動模式與溫度條件，降低不可辨識性。

### 2) H5 Rx I/Q dump（slot-by-slot waveform）

AODT 在 RAN simulation mode 下，如果在 `config_ran.json` 指定 RX FT filename，就會把每個 slot 的 I/Q samples 存成 H5，官方文件也提供了 `h5py` 讀取範例。

你們可以把 I/Q 轉成：

* SNR / channel estimate quality
* per-slot synchronization residual
* 或者直接訓練一個「環境/干擾狀態辨識器」，再餵給 IMU bias predictor

## 在本 repo 內怎麼接？（建議最小步驟）

1. 把外部特徵轉成時間序列（對齊 IMU 的 `t`）：
   - 以 slot index 對應到 `t` 區間，做平均/插值
2. 在 `src/mems_ai_calibration/dataset.py` 內：
   - 擴充 `build_features_and_labels(..., extra_features=None)`
   - 把 extra features concat 到 feature vector
3. 更新 `configs/demo.yaml`：
   - 新增 `preprocess.extra_features_path`（.npy/.npz）
   - 若用 .npz，設定 `preprocess.extra_features_key`（預設 `extra_features`）

## 附：ClickHouse 連線小抄

本 repo 提供 `docker/docker-compose.yml` 可以起一個 ClickHouse（開發/測試用）。
真正接 AODT 的 ClickHouse 時，只要把 host/port/dbname 改成你們的 AODT 後端即可。
