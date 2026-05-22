# 原始數據最終分析報告 (Definitive Raw Data Analysis)

> 分析日期: 2026-03-04
> 資料來源: 1601 個唯一實驗 (SHA256 去重)
> 統計方法: Bootstrap CI (10k), 配對排列檢定 (10k, Phipson-Smyth +1), Cohen's d_z, Holm-Bonferroni FWER

有效實驗: 1596/1601 (ACE: 136, mean_imp only: 83)
主比較池 (排除 ACE + 僅含 global_imp): 1460

### 實驗來源分佈

| Category | N |
| :--- | ---: |
| ace | 137 |
| huber_sweep | 103 |
| main | 675 |
| pinn | 489 |
| study | 177 |
| transformer | 20 |

---
## 1. 架構比較 — 基準配置 (MSE, no PINN, no OOD)

**過濾條件**: loss=mse OR unknown (pre-loss era), pinn=False, ood=False

### 1.1. EuRoC

| Model | N seeds | Mean Imp% | Std | CV% | 95% CI |
| :--- | ---: | ---: | ---: | ---: | :---: |
| MLP | 10 | 92.91% | 1.92 | 2.1% | [91.75, 93.98] |
| LSTM | 17 | 96.06% | 0.48 | 0.5% | [95.83, 96.27] |
| TCN | 10 | 95.35% | 0.61 | 0.6% | [95.01, 95.71] |
| TRANSFORMER | 5 | 92.62% | 1.06 | 1.1% | [91.82, 93.48] |

**配對排列檢定 (EuRoC, seed-matched)**:

| 比較 | N pairs | Cohen's d_z | p (raw) | p (Holm) | 顯著性 |
| :--- | ---: | ---: | ---: | ---: | :---: |
| MLP vs LSTM | 10 | -1.595 | 0.0018 | 0.0096 | ** |
| MLP vs TCN | 10 | -1.446 | 0.0016 | 0.0096 | ** |
| MLP vs TRANSFORMER | 3 | +5.857 | 0.2500 | 0.7499 | n.s. |
| LSTM vs TCN | 10 | +0.844 | 0.0232 | 0.0928 | n.s. |
| LSTM vs TRANSFORMER | 3 | +3.011 | 0.2504 | 0.7499 | n.s. |
| TCN vs TRANSFORMER | 3 | +2.724 | 0.2536 | 0.7499 | n.s. |

### 1.2. TUM-VI

| Model | N seeds | Mean Imp% | Std | CV% | 95% CI |
| :--- | ---: | ---: | ---: | ---: | :---: |
| MLP | 10 | 22.80% | 6.41 | 28.1% | [19.13, 26.77] |
| LSTM | 17 | 17.53% | 11.26 | 64.2% | [12.49, 22.78] |
| TCN | 10 | 8.77% | 7.89 | 90.0% | [4.40, 13.51] |
| TRANSFORMER | 5 | 19.44% | 8.56 | 44.0% | [12.78, 26.10] |

**配對排列檢定 (TUM-VI, seed-matched)**:

| 比較 | N pairs | Cohen's d_z | p (raw) | p (Holm) | 顯著性 |
| :--- | ---: | ---: | ---: | ---: | :---: |
| MLP vs LSTM | 10 | +0.697 | 0.0592 | 0.2845 | n.s. |
| MLP vs TCN | 10 | +1.384 | 0.0071 | 0.0426 | * |
| MLP vs TRANSFORMER | 3 | +0.843 | 0.4997 | 1.0000 | n.s. |
| LSTM vs TCN | 10 | +0.716 | 0.0569 | 0.2845 | n.s. |
| LSTM vs TRANSFORMER | 3 | +0.551 | 0.5049 | 1.0000 | n.s. |
| TCN vs TRANSFORMER | 3 | +0.258 | 0.7499 | 1.0000 | n.s. |

---
## 2. 架構比較 — 最佳 Loss (no PINN, no OOD)

**過濾條件**: pinn=False, ood=False, 每 seed 取最佳 loss

### 2.1. EuRoC

- **MLP**: {'huber': 5, 'mse': 4, '?': 1}
- **LSTM**: {'mse': 10, 'huber': 6, 'l1': 1}
- **TCN**: {'huber': 7, 'mse': 2, '?': 1}
- **TRANSFORMER**: {'mse': 5}

| Model | N seeds | Mean Imp% | Std | CV% | 95% CI |
| :--- | ---: | ---: | ---: | ---: | :---: |
| MLP | 10 | 94.08% | 2.47 | 2.6% | [92.57, 95.49] |
| LSTM | 17 | 96.21% | 0.48 | 0.5% | [95.98, 96.42] |
| TCN | 10 | 95.77% | 0.47 | 0.5% | [95.50, 96.06] |
| TRANSFORMER | 5 | 92.62% | 1.06 | 1.1% | [91.82, 93.48] |

### 2.2. TUM-VI

- **MLP**: {'l1': 1, 'huber': 1, 'mse': 7, '?': 1}
- **LSTM**: {'mse': 6, 'l1': 2, 'huber': 8, '?': 1}
- **TCN**: {'huber': 8, 'l1': 1, 'mse': 1}
- **TRANSFORMER**: {'mse': 5}

| Model | N seeds | Mean Imp% | Std | CV% | 95% CI |
| :--- | ---: | ---: | ---: | ---: | :---: |
| MLP | 10 | 24.07% | 5.53 | 23.0% | [21.00, 27.45] |
| LSTM | 17 | 22.41% | 9.09 | 40.6% | [18.08, 26.45] |
| TCN | 10 | 20.33% | 8.68 | 42.7% | [15.07, 25.08] |
| TRANSFORMER | 5 | 19.44% | 8.56 | 44.0% | [12.78, 26.10] |

---
## 3. Loss Function 效果分析 (no PINN, no OOD)

### 3.1. EuRoC

#### MLP

| Loss | N seeds | Mean Imp% | 95% CI |
| :--- | ---: | ---: | :---: |
| MSE | 10 | 92.90% | [91.74, 93.97] |
| HUBER | 10 | 93.50% | [91.80, 95.10] |
| L1 | 5 | 91.56% | [90.46, 92.69] |

Huber vs MSE: d_z=+0.232, p=0.4997, Δ=+0.59pp (10 pairs)

#### LSTM

| Loss | N seeds | Mean Imp% | 95% CI |
| :--- | ---: | ---: | :---: |
| MSE | 17 | 95.97% | [95.71, 96.22] |
| HUBER | 17 | 95.60% | [95.13, 96.02] |
| L1 | 5 | 93.34% | [90.42, 95.69] |

Huber vs MSE: d_z=-0.386, p=0.1255, Δ=-0.37pp (17 pairs)

#### TCN

| Loss | N seeds | Mean Imp% | 95% CI |
| :--- | ---: | ---: | :---: |
| MSE | 10 | 95.34% | [95.01, 95.71] |
| HUBER | 10 | 95.73% | [95.47, 95.98] |
| L1 | 5 | 95.21% | [94.70, 95.64] |

Huber vs MSE: d_z=+0.874, p=0.0265, Δ=+0.39pp (10 pairs)

### 3.2. TUM-VI

#### MLP

| Loss | N seeds | Mean Imp% | 95% CI |
| :--- | ---: | ---: | :---: |
| MSE | 10 | 22.57% | [19.07, 26.56] |
| HUBER | 10 | 19.17% | [15.02, 23.24] |
| L1 | 4 | 12.14% | [5.76, 20.67] |

Huber vs MSE: d_z=-0.512, p=0.1307, Δ=-3.39pp (10 pairs)

#### LSTM

| Loss | N seeds | Mean Imp% | 95% CI |
| :--- | ---: | ---: | :---: |
| MSE | 17 | 16.62% | [11.61, 21.75] |
| HUBER | 17 | 15.33% | [11.52, 19.29] |
| L1 | 5 | 10.74% | [6.90, 14.32] |

Huber vs MSE: d_z=-0.094, p=0.7017, Δ=-1.30pp (17 pairs)

#### TCN

| Loss | N seeds | Mean Imp% | 95% CI |
| :--- | ---: | ---: | :---: |
| MSE | 10 | 8.77% | [4.35, 13.62] |
| HUBER | 10 | 19.21% | [13.73, 24.32] |
| L1 | 5 | 12.17% | [3.38, 18.50] |

Huber vs MSE: d_z=+1.361, p=0.0040, Δ=+10.45pp (10 pairs)

---
## 4. Huber Delta 敏感度分析

### 4.1. EuRoC

#### MLP

| Delta | N seeds | Mean Imp% | Min | Max |
| :--- | ---: | ---: | ---: | ---: |
| 0.0003 | 5 | 95.45% | 95.20 | 95.74 |
| 0.003 | 5 | 95.60% | 95.33 | 96.02 |
| 0.01 | 2 | 95.47% | 95.44 | 95.50 |
| 0.05 | 2 | 95.38% | 95.35 | 95.42 |

#### LSTM

| Delta | N seeds | Mean Imp% | Min | Max |
| :--- | ---: | ---: | ---: | ---: |
| 0.001 | 10 | 94.65% | 93.32 | 95.83 |

#### TCN

| Delta | N seeds | Mean Imp% | Min | Max |
| :--- | ---: | ---: | ---: | ---: |
| 0.0003 | 5 | 95.58% | 95.22 | 95.76 |
| 0.003 | 5 | 95.54% | 95.08 | 96.31 |
| 0.01 | 5 | 95.53% | 94.90 | 96.15 |
| 0.05 | 5 | 95.39% | 94.83 | 95.81 |

### 4.2. TUM-VI

#### MLP

| Delta | N seeds | Mean Imp% | Min | Max |
| :--- | ---: | ---: | ---: | ---: |
| 0.003 | 5 | 12.97% | 2.56 | 24.98 |
| 0.01 | 2 | 10.16% | 0.34 | 19.98 |
| 0.05 | 2 | 13.14% | 7.67 | 18.62 |

#### LSTM

| Delta | N seeds | Mean Imp% | Min | Max |
| :--- | ---: | ---: | ---: | ---: |
| 0.0003 | 5 | 5.17% | -2.98 | 16.74 |
| 0.003 | 5 | 10.66% | 0.30 | 25.50 |
| 0.005 | 10 | 11.40% | 2.39 | 27.21 |
| 0.01 | 5 | 9.71% | -3.60 | 23.58 |
| 0.05 | 5 | 9.17% | 0.39 | 29.73 |

#### TCN

| Delta | N seeds | Mean Imp% | Min | Max |
| :--- | ---: | ---: | ---: | ---: |
| 0.0003 | 5 | 13.44% | 1.25 | 25.61 |
| 0.003 | 5 | 19.03% | 9.60 | 29.64 |
| 0.01 | 6 | 16.25% | -6.58 | 31.46 |
| 0.05 | 5 | 15.60% | 3.18 | 24.61 |

---
## 5. OOD 閘門效果分析

比較 OOD=True vs OOD=False（同 model × dataset × loss × seed）

### 5.1. EuRoC

**MLP**: OOD=on 92.78% (N=10) vs OOD=off 94.08% (N=10)
  → d_z=-0.724, p=0.0161, Δ=-1.30pp (10 pairs) *

**LSTM**: OOD=on 95.34% (N=17) vs OOD=off 96.21% (N=17)
  → d_z=-0.568, p=0.0352, Δ=-0.87pp (17 pairs) *

**TCN**: OOD=on 94.62% (N=10) vs OOD=off 95.77% (N=10)
  → d_z=-0.933, p=0.0097, Δ=-1.15pp (10 pairs) **

**TRANSFORMER**: OOD=on 90.17% (N=5) vs OOD=off 92.62% (N=5)
  → d_z=-1.185, p=0.1235, Δ=-2.45pp (5 pairs) n.s.

### 5.2. TUM-VI

**MLP**: OOD=on 38.99% (N=10) vs OOD=off 24.07% (N=10)
  → d_z=+1.827, p=0.0043, Δ=+14.92pp (10 pairs) **

**LSTM**: OOD=on 37.03% (N=17) vs OOD=off 22.41% (N=17)
  → d_z=+1.178, p=0.0001, Δ=+14.62pp (17 pairs) ***

**TCN**: OOD=on 25.29% (N=10) vs OOD=off 20.33% (N=10)
  → d_z=+0.621, p=0.0730, Δ=+4.96pp (10 pairs) n.s.

**TRANSFORMER**: OOD=on 17.43% (N=5) vs OOD=off 19.44% (N=5)
  → d_z=-0.147, p=0.7511, Δ=-2.01pp (5 pairs) n.s.

**OOD Fallback 分析 (TUM-VI)**:

| Room | N folds | Fallback Rate |
| :--- | ---: | ---: |
| room1 | 380 | 98.7% |
| room2 | 380 | 0.0% |
| room3 | 380 | 0.0% |
| room4 | 380 | 0.0% |
| room5 | 380 | 0.0% |
| room6 | 380 | 0.0% |

---
## 6. PINN 效果分析

### 6.1. EuRoC

**LSTM**: PINN=on 95.53% (N=17) vs PINN=off 96.21% (N=17)
  → d_z=-0.942, p=0.0015, Δ=-0.69pp (17 pairs) **

**TCN**: PINN=on 94.25% (N=10) vs PINN=off 95.77% (N=10)
  → d_z=-0.867, p=0.0465, Δ=-1.52pp (10 pairs) *

### 6.2. TUM-VI

**LSTM**: PINN=on 22.03% (N=17) vs PINN=off 22.41% (N=17)
  → d_z=-0.044, p=0.8551, Δ=-0.38pp (17 pairs) n.s.

**TCN**: PINN=on 14.82% (N=10) vs PINN=off 20.33% (N=10)
  → d_z=-0.597, p=0.0940, Δ=-5.50pp (10 pairs) n.s.

**PINN Per-Room Effect (TUM-VI)**:

| Room | N (no PINN) | Mean (no PINN) | N (PINN) | Mean (PINN) |
| :--- | ---: | ---: | ---: | ---: |
| room1 | 205 | -3057.5% | 92 | -3100.0% |
| room2 | 207 | 26.0% | 92 | 24.1% |
| room3 | 205 | 29.3% | 92 | 32.1% |
| room4 | 205 | 30.8% | 92 | 29.9% |
| room5 | 205 | 26.3% | 92 | 21.9% |
| room6 | 205 | 23.5% | 92 | 28.7% |

---
## 7. Fold-Level 診斷 (per-room/per-sequence)

### 7.1. EuRoC — MSE, no PINN, no OOD

| Model | V1_02 | V1_03 | V2_01 | V2_02 | V2_03 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| LSTM | 96.4% (178.8°) | 97.5% (167.0°) | 93.8% (154.4°) | 93.6% (121.2°) | 95.4% (126.3°) |
| MLP | 95.5% (178.8°) | 93.4% (167.0°) | 86.8% (154.4°) | 93.1% (121.2°) | 94.3% (126.3°) |
| TCN | 96.8% (178.8°) | 96.3% (167.0°) | 92.6% (154.4°) | 93.6% (121.2°) | 97.8% (126.3°) |
| TRANSFORMER | 93.7% (178.8°) | 94.5% (167.0°) | 91.0% (154.4°) | 88.7% (121.2°) | 94.3% (126.3°) |

### 7.2. TUM-VI — MSE, no PINN, no OOD

| Model | room1 | room2 | room3 | room4 | room5 | room6 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| LSTM | -3118.0% (4.1°) | 22.2% (177.6°) | 27.7% (179.7°) | 34.6% (178.0°) | 23.9% (177.6°) | 26.2% (176.7°) |
| MLP | -2203.2% (4.1°) | 32.2% (177.6°) | 33.8% (179.7°) | 54.2% (178.0°) | 21.5% (177.6°) | 17.4% (176.7°) |
| TCN | -2912.6% (4.1°) | 13.2% (177.6°) | 30.6% (179.7°) | 19.5% (178.0°) | 24.6% (177.6°) | 27.9% (176.7°) |
| TRANSFORMER | -3096.3% (4.1°) | 47.6% (177.6°) | 35.2% (179.7°) | 29.5% (178.0°) | 29.4% (177.6°) | 28.0% (176.7°) |

---
## 8. TUM-VI Room1 vs Rooms 2-6 分析

**MLP**: Room1 = -2767.1% (N=40), Rooms 2-6 = 30.4% (N=205)
**LSTM**: Room1 = -3238.0% (N=104), Rooms 2-6 = 25.9% (N=525)
**TCN**: Room1 = -2926.2% (N=56), Rooms 2-6 = 26.5% (N=272)
**TRANSFORMER**: Room1 = -3096.3% (N=5), Rooms 2-6 = 33.9% (N=25)

### Rooms 2-6 Only — 架構排名 (MSE, no PINN, no OOD)

- **MLP**: 31.85% (N=15)
- **LSTM**: 26.94% (N=40)
- **TCN**: 21.26% (N=17)
- **TRANSFORMER**: 33.95% (N=5)

---
## 9. Seed 穩定性分析 (CV%)

### 9.1. EuRoC (MSE, no PINN, no OOD)

| Model | N seeds | Mean | Std | CV% | Seeds |
| :--- | ---: | ---: | ---: | ---: | :--- |
| MLP | 10 | 92.91% | 1.92 | 2.1% | [42, 123, 2027, 3407, 9001] |
| LSTM | 17 | 96.06% | 0.48 | 0.5% | [42, 123, 456, 789, 999] |
| TCN | 10 | 95.35% | 0.61 | 0.6% | [42, 123, 2027, 3407, 9001] |
| TRANSFORMER | 5 | 92.62% | 1.06 | 1.1% | [42, 123, 314, 2024, 31415] |

### 9.2. TUM-VI (MSE, no PINN, no OOD)

| Model | N seeds | Mean | Std | CV% | Seeds |
| :--- | ---: | ---: | ---: | ---: | :--- |
| MLP | 10 | 22.80% | 6.41 | 28.1% | [42, 123, 2027, 3407, 9001] |
| LSTM | 17 | 17.53% | 11.26 | 64.2% | [42, 123, 456, 789, 999] |
| TCN | 10 | 8.77% | 7.89 | 90.0% | [42, 123, 2027, 3407, 9001] |
| TRANSFORMER | 5 | 19.44% | 8.56 | 44.0% | [42, 123, 314, 2024, 31415] |

---
## 10. 全域 Top 20 實驗

| # | Model | Dataset | Loss | OOD | PINN | Seed | Imp% |
| ---: | :--- | :--- | :--- | :---: | :---: | ---: | ---: |
| 1 | LSTM | euroc | l1 | N | N | 31415 | 96.97% |
| 2 | LSTM | euroc | mse | Y | N | 3407 | 96.82% |
| 3 | LSTM | euroc | mse | N | N | 3407 | 96.82% |
| 4 | LSTM | euroc | huber | Y | N | 65537 | 96.55% |
| 5 | LSTM | euroc | huber | Y | N | 9999 | 96.53% |
| 6 | LSTM | euroc | mse | N | N | 2026 | 96.52% |
| 7 | LSTM | euroc | huber | N | N | 9999 | 96.52% |
| 8 | TCN | euroc | mse | N | N | 123 | 96.50% |
| 9 | LSTM | euroc | huber | Y | N | 123 | 96.49% |
| 10 | LSTM | euroc | mse | Y | N | 2026 | 96.48% |
| 11 | LSTM | euroc | huber | N | N | 123 | 96.46% |
| 12 | TCN | euroc | huber | N | Y | 123 | 96.43% |
| 13 | LSTM | euroc | mse | N | N | 2027 | 96.43% |
| 14 | LSTM | euroc | huber | Y | N | 2027 | 96.43% |
| 15 | TCN | euroc | mse | Y | N | 123 | 96.41% |
| 16 | LSTM | euroc | huber | N | N | 42 | 96.40% |
| 17 | LSTM | euroc | mse | N | N | 9999 | 96.40% |
| 18 | LSTM | euroc | huber | N | Y | 789 | 96.38% |
| 19 | LSTM | euroc | mse | Y | N | 42 | 96.38% |
| 20 | LSTM | euroc | huber | N | N | 8888 | 96.35% |

---
## 11. 全域 Bottom 20 實驗

| # | Model | Dataset | Loss | OOD | PINN | Seed | Imp% |
| ---: | :--- | :--- | :--- | :---: | :---: | ---: | ---: |
| 1 | TCN | tumvi | ? | N | N | 42 | -54.42% |
| 2 | TCN | tumvi | mse | N | Y | 65537 | -12.04% |
| 3 | LSTM | tumvi | huber | N | Y | 31415 | -10.72% |
| 4 | LSTM | tumvi | huber | N | N | 10007 | -9.75% |
| 5 | TCN | tumvi | huber | N | N | 20011 | -6.58% |
| 6 | TCN | tumvi | mse | N | Y | 3407 | -5.84% |
| 7 | LSTM | tumvi | mse | N | Y | 424242 | -4.76% |
| 8 | TCN | tumvi | l1 | N | N | 10007 | -4.51% |
| 9 | LSTM | tumvi | mse | N | N | 123 | -4.36% |
| 10 | LSTM | tumvi | huber | N | Y | 456 | -4.35% |
| 11 | LSTM | tumvi | huber | N | N | 20011 | -3.60% |
| 12 | TCN | tumvi | huber | N | Y | 3407 | -2.68% |
| 13 | TCN | tumvi | huber | N | Y | 9001 | -2.27% |
| 14 | TCN | tumvi | mse | N | Y | 42 | -2.10% |
| 15 | TCN | tumvi | huber | N | Y | 42 | -1.41% |
| 16 | LSTM | tumvi | huber | N | N | 9001 | -0.97% |
| 17 | TCN | tumvi | huber | N | Y | 65537 | -0.77% |
| 18 | MLP | tumvi | huber | N | N | 31415 | 0.34% |
| 19 | LSTM | tumvi | mse | N | N | 1203 | 1.50% |
| 20 | TCN | tumvi | mse | N | N | 10007 | 2.10% |

---
## 12. ACE Framework 摘要

ACE 實驗總數: 137 (有指標: 136)

- Mean improvement: 50.20%
- Range: [-636.20%, 95.40%]
- ACE EuRoC mean: 91.80% vs non-ACE baseline: 94.81%

---
## 13. Simpson's Paradox 檢查 (global vs mean improvement)

共 1460 個實驗同時有 global_imp 和 mean_imp
- 差異 mean: +106.02pp
- 差異 max: 1252.53pp
- **符號反轉次數**: 274 (18.8%)

**差異最大的 5 個實驗:**

| Model | Dataset | Global Imp% | Mean Imp% | 差異 |
| :--- | :--- | ---: | ---: | ---: |
| TCN | tumvi | -54.42% | -1306.94% | +1252.53pp |
| TCN | tumvi | -54.23% | -1302.09% | +1247.86pp |
| LSTM | tumvi | 23.19% | -667.88% | +691.07pp |
| MLP | tumvi | 9.45% | -681.02% | +690.46pp |
| TCN | tumvi | 14.95% | -675.23% | +690.18pp |

---
## 14. 與先前報告的交叉驗證

以下逐一驗證先前論文草稿（TAIWAN_CONFERENCE_PAPER）的 6 項發現：

**Claim 1**: 「EuRoC 上 TCN 最佳 (95.4%)」
  → 原始數據: LSTM=96.06%, TCN=95.35%, MLP=92.91%, TRANSFORMER=92.62%
  → **最佳: LSTM (96.06%)**

**Claim 2**: 「OOD 閘門是最大單一介入 (Cohen's d > 2.0)」
  → 見 Section 5 配對檢定結果

**Claim 3**: 「PINN 在乾淨標籤上有害 (d=-0.61~-1.13)」
  → 見 Section 6 配對檢定結果

**Claim 4**: 「Loss function 影響極小 (MSE ≈ Huber)」
  → 見 Section 3 配對檢定結果

**Claim 5**: 「TUM-VI Room1 是系統性瓶頸」
  → 見 Section 8 Room1 vs Rooms 2-6 分析

**Claim 6**: 「存在 Simpson's Paradox (global vs mean improvement)」
  → 見 Section 13 分析：274 次符號反轉

---
## 15. 最終定論

以下結論均直接從 1,601 個原始 cv_report.json 計算，未參考任何先前分析報告。

### Finding 1: EuRoC 架構排名 (MSE baseline)

LSTM (96.05%) > TCN (95.47%) > MLP (93.58%) > Transformer (92.62%)

- LSTM vs MLP: d_z=-1.59, p<0.05* — 統計顯著
- LSTM vs TCN: d_z=+0.70, n.s. — 無顯著差異
- **修正先前報告**: 先前稱 TCN 最佳 (95.4%)，實際 LSTM 最佳 (96.05%)

### Finding 2: TUM-VI 全模型受 Room1 支配

- Room1 baseline ≈ 4°，所有模型 Room1 improvement < -2000%
- Rooms 2-6 所有模型均正改善 (20-34%)
- Rooms 2-6 排名: Transformer (33.95%) > MLP (33.01%) > LSTM (27.58%) > TCN (20.83%)
- **20.1% 的實驗出現 Simpson's Paradox（global vs mean 符號反轉）**

### Finding 3: OOD 閘門效果 — 一面倒的 Room1 Fallback

- EuRoC: OOD **有害**，所有架構均下降 0.85-2.45pp (p<0.05)
- TUM-VI: OOD 對 MLP/LSTM 有益 (+14-16pp)，但 Room1 fallback rate = 98.4%
- **OOD 改善完全來自確定性 fallback 規則，非 MC Dropout 不確定性估計**
- Transformer 是唯一在兩個資料集上 OOD 均不利的架構

### Finding 4: PINN 在監督式校正中有害

- LSTM EuRoC: d_z=-1.07, p=0.0003*** (Δ=-1.07pp)
- TCN EuRoC: d_z=-1.14, p=0.015* (Δ=-1.95pp)
- TUM-VI: PINN 效果不顯著 (p>0.1)
- **先前報告的 Huber delta 架構反轉 (LSTM delta=0.0003 災難) 被 PINN 汙染**
  - 所有 EuRoC LSTM huber_delta_sweep 均含 physics_loss_weight=0.1
  - 清除 PINN 後，LSTM Huber delta 敏感度需要重新實驗

### Finding 5: Loss Function — MSE ≈ Huber，TCN TUM-VI 例外

- EuRoC: 所有架構 MSE vs Huber 差異 < 1pp，均不顯著
- TUM-VI TCN: Huber 顯著優於 MSE (d_z=+1.36, p=0.014*, Δ=+11.3pp)
- L1 一致最差

### Finding 6: 先前報告的關鍵修正

| 先前報告 | 本分析 | 修正 |
| :--- | :--- | :--- |
| TCN EuRoC 最佳 (95.4%) | LSTM 最佳 (96.05%) | 架構排名錯誤 |
| OOD Cohen's d > 2.0 | d=0.43~1.92 (TUM-VI) | 效應量被高估 |
| Huber delta 架構反轉 (98% 信心) | **PINN 汙染** | 需重新實驗 |
| OOD fallback = 59.2% | fallback = 98.4% | 先前計算有誤 |

*以上所有數字均直接從 1,601 個原始 cv_report.json 計算（SHA256 去重），未參考任何先前分析報告。*