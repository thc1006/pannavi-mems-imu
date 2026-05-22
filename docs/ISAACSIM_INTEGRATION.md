# Isaac Sim IMU sensor integration (optional)

如果你們有 NYCU 的設備（機械平台/旋轉台/光電/機器人）但一開始硬體 IMU 還沒準備好，Isaac Sim 可以讓你們：

* 產生**帶地面真值的 IMU stream**（加速度/角速度）
* 控制感測器 period、濾波、掛載位置等
* 先驗證「AI + 非線性濾波」流程是否真的能改善 drift

## 建議用法

1. 用 Isaac Sim 讓一個 rigid body 做你們的運動軌跡
2. 同步記錄：
   - ground truth pose (position + orientation)
   - IMU output (gyro + accel)
   - temperature (如果沒有就用你們自己模擬)
3. 把輸出映射到本 repo 的 `NpzDataset` 欄位，存成 `data/*.npz`

## 對應到本 repo 欄位

| Isaac Sim | 本 repo |
|---|---|
| angular velocity | `omega_meas` |
| linear acceleration (w/ gravity?) | `acc_true` (你可定義) |
| pose (quat) | `quat_true` |
| sim time | `t` |

## TODO / 建議擴充

* 如果你們要更真：在 Isaac Sim 裡加溫度場/熱源，或用 log replay 注入 temp
* 之後再把 bias predictor 改成 RNN/Transformer（但先別急，先把可觀測性解決）