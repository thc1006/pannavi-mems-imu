# Resources (curated)

> 這份清單偏向「實作導向」與「可落地」，把你們要的資料來源、數位孿生、可微分 RT 與 agent skills 連到官方來源。

## Claude / Agent skills

* Skill authoring best practices（SKILL.md 的 YAML frontmatter 規格、命名限制、描述欄位要求）
  - https://docs.claude.com/en/docs/agents-and-tools/agent-skills/best-practices

## NVIDIA Aerial Omniverse Digital Twin (AODT)

* AODT 1.1 Overview（組件包含 ClickHouse；結果以 SQL DB 儲存）
  - https://docs.nvidia.com/aerial/archive/aerial-dt/1.1/text/overview.html
* Additional Information（Database schemas；CIR/CFR sample extraction scripts；Rx I/Q dump H5 讀取示例）
  - https://docs.nvidia.com/aerial/aerial-dt/text/additional_info.html
* Installation notes（ClickHouse persistent storage；含 S3 持久化說明）
  - https://docs.nvidia.com/aerial/aerial-dt/text/installation.html

## Sionna / Sionna RT / Differentiable RT

* Sionna (包含 Sionna RT 連結與安裝說明)
  - https://github.com/NVlabs/sionna
* Sionna RT / Differentiable Ray Tracing 實驗 repo（diff-rt）
  - https://github.com/NVlabs/diff-rt
* Learning Radio Environments by Differentiable Ray Tracing（校正材料參數/散射等的範例 repo）
  - https://github.com/NVlabs/diff-rt-calibration

## Isaac Sim（IMU sensor）

* IMU Sensor（最新文件頁；含 sensor period / filter width / Python snippet）
  - https://docs.isaacsim.omniverse.nvidia.com/latest/sensors/isaacsim_sensors_physics_imu.html
* Isaac Sim 4.5 IMU Sensor（若你們 lab 版本較舊）
  - https://docs.isaacsim.omniverse.nvidia.com/4.5.0/sensors/isaacsim_sensors_physics_imu.html

---

## 開源 IMU+ML 專案（交叉驗證，2026-02）

| 專案 | Stars | 架構 | 用途 | 備註 |
|------|-------|------|------|------|
| [ai-imu-dr](https://github.com/mbrossar/ai-imu-dr) | 946 | NN + Kalman filter | 輪式車輛 dead-reckoning | RAL 2020 |
| [denoise-imu-gyro](https://github.com/mbrossar/denoise-imu-gyro) | 396 | Dilated CNN（無 RNN） | 開迴路 gyro 去噪 | RAL 2021 |
| [TLIO](https://github.com/CathIAS/TLIO) | 363 | 1D ResNet18 + stochastic cloning EKF | 行人慣性里程計 | 含不確定度 |
| [TartanIMU](https://superodometry.com/tartanimu) | CVPR 2025 | Foundation model + LoRA (1.1M params) | 跨平台 IMU 定位 | 比從頭訓練好 36% |

## 標準評測資料集

| 資料集 | IMU 頻率 | Ground Truth | 特色 |
|--------|---------|-------------|------|
| [TUM-VI](https://cvg.cit.tum.de/data/datasets/visual-inertial-dataset) | 200 Hz | MoCap 120 Hz | 28 序列 + 111h 靜態 |
| [EuRoC MAV](https://projects.asl.ethz.ch/datasets/doku.php?id=kmavvisualinertialdatasets) | 200 Hz | Laser/MoCap | 11 序列，quadrotor |
| [OxIOD](http://deepio.cs.ox.ac.uk/) | 多種 | MoCap | 158 序列, 42.5 km, 4 裝置 |
| [TartanIMU dataset](https://huggingface.co/datasets/raphael-blanchard/TartanIMU) | 多種 | 多種 | 100+ 小時，多平台 |

## 關鍵論文（2024-2025，交叉驗證確認）

* **MLP 校正仍具競爭力**：R²=0.9998（arXiv:2410.07519, 2024）
* **TinyGC-Net**：180 params，MCU 上勝過 LSTM，AOE 1.60° vs 9.46°（arXiv:2403.02618, 2024）
* **Deep IMU Bias Inference**：LSTM/Transformer + factor graph, 15% drift reduction（arXiv:2211.04517）
* **SSPINNpose**：自監督 PINN，無需 ground truth（arXiv:2506.11786, 2025）
* **MoRPI-PINN**：比傳統 INS 改善 94%（arXiv:2507.18206, 2025）
* **TartanIMU**：Foundation model + LoRA，CVPR 2025
* **Neural ODE on Lie groups**：RSS 2025（arXiv:2504.09495）
* **TIC**：Transformer IMU 校正器，打破靜止假設，SIGGRAPH 2025（arXiv:2506.10580）
* **MambaIO**：Mamba 在 IMU 任務上改善 8-15%（arXiv:2511.15645, 2025）

## 商業 on-chip ML IMU

* **STMicro ISPU**：ISM330IS 系列，晶片上跑 ML 推理
* **TDK SmartEdgeML**：ICM-456xx 系列，邊緣 ML 校正

## Sionna RT 相容性警告

> **NVlabs/diff-rt-calibration** 自 2023-11 起已停止維護，且與 Sionna 1.0+ 不相容（見 [GitHub Issue #794](https://github.com/NVlabs/sionna/issues/794)）。
> 若要使用可微分 RT 校正功能，需自行移植至 Sionna 1.0+ API。

---

## 建議讀物（校正與誤差分解）

你們若要把「純 ML」做得可靠，通常需要把以下概念補齊（本 repo 的 `docs/DESIGN.md` 也以此為骨架）：

* Allan variance / noise density / bias instability / random walk
* Temperature drift（溫漂）
* Misalignment / scale factors
* g-sensitivity（加速度耦合到陀螺偏置）
* 以 error-state EKF/UKF 做 online 融合（AI 做 bias/參數估計；濾波器做狀態一致性）