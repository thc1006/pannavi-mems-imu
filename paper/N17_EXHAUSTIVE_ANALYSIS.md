# N=17 窮盡分析報告

> 272 experiments = 4 models × 2 datasets × 17 seeds × 2 GPUs
> Approach B: GPU-averaged per seed → N=17 independent observations per cell
> 分析日期: 2026-03-12
> 資料來源: unified_baseline + supp_power (5090 & NANO5) + room1_exclusion (Group C)

---

## 一、核心排名結果

### EuRoC (Friedman p=0.000009, W=0.513)

| Rank | Model | Mean±SD | 95% CI | CV% | Boot P(#1) | CLES vs #4 |
|------|-------|---------|--------|-----|-----------|------------|
| 1 | **TCN** | 94.96±0.59% | [94.66, 95.26] | 0.62% | **100%** | 96.9% |
| 2 | LSTM | 93.96±0.94% | [93.48, 94.45] | 1.00% | 0% | 79.9% |
| 3 | MLP | 92.90±1.57% | [92.10, 93.71] | 1.69% | 0% | 62.3% |
| 4 | Transformer | 92.09±1.95% | [91.09, 93.10] | 2.12% | 0% | — |

- Nemenyi 顯著對: TCN>MLP (|Δrank|=1.59>CD=1.138), TCN>Trans (2.18>1.138)
- 排列檢定 (Holm): TCN>MLP (p=0.002), TCN>LSTM (p=0.003), LSTM>Trans (p=0.003), TCN>Trans (p=0.001)
- **完全隨機優勢鏈**: TCN ≻ LSTM ≻ MLP ≻ Transformer (first-order stochastic dominance)
- 排名自 N=3 即穩定，N=17 全部 4 位置 100% bootstrap stable

### TUM-VI (Friedman p=0.000547, W=0.344) — 從 N=5 的 ns 變為顯著

| Rank | Model | Mean±SD | 95% CI | CV% | Boot P(#1) | CLES vs #4 |
|------|-------|---------|--------|-----|-----------|------------|
| 1 | **MLP** | 27.41±7.57% | [23.51, 31.30] | 27.6% | **100%** | 89.6% |
| 2 | TCN | 17.75±8.34% | [13.46, 22.03] | 47.0% | 0% | 67.1% |
| 3 | Transformer | 15.97±6.73% | [12.51, 19.43] | 42.1% | 0% | 61.6% |
| 4 | LSTM | 12.44±8.46% | [8.09, 16.79] | 68.0% | 0% | — |

- Nemenyi 顯著對: MLP>LSTM (1.82>CD), MLP>TCN (1.18>CD)
- 排列檢定 (Holm): MLP>LSTM (p=0.001), MLP>TCN (p=0.008), MLP>Trans (p=0.004)
- MLP 隨機優勢所有其他模型; #2/#3/#4 之間無法區分
- **排名變化**: N=5 時 LSTM 為 #2 → N=17 時 LSTM 掉到 #4（原始 5 seed 偏樂觀 +7.5pp）
- 排名自 N=13 才穩定（vs EuRoC 的 N=3）

---

## 二、變異數分解（15 個維度）

### 2.1 全域 η² (N=272, 3-way ANOVA)

| Source | η² | partial η² | p |
|--------|---:|----------:|---|
| **Dataset** | **95.86%** | 0.970 | <0.001 |
| Dataset × Model | 0.59% | 0.164 | <0.001 |
| Model | 0.49% | 0.141 | <0.001 |
| Seed | 0.16% | — | — |
| GPU | 0.03% | 0.009 | 0.132 ns |
| Residual | 2.85% | — | — |

**關鍵發現**: Dataset×Model interaction (0.59%) > Model main effect (0.49%)
→ 模型排名在不同資料集間的變化比平均差異更大

### 2.2 各資料集內部 (N=136 each)

| Source | EuRoC η² | TUM-VI η² |
|--------|--------:|----------:|
| Model | 27.4% | 26.2% |
| Seed | 11.6% | 8.7% |
| GPU | 4.9% | 0.5% |
| Residual | 56.0% | 64.6% |

### 2.3 Fold-Level 巢狀結構

| Level | EuRoC (680 folds) | TUM-VI (816 folds) |
|-------|------------------:|-------------------:|
| Between-fold (within experiment) | **77.5%** | **98.8%** |
| Between-model | 6.7% | 0.1% |
| Between-seed | 9.1% | 0.6% |
| Between-GPU | 6.6% | 0.5% |

→ **TUM-VI 的 fold 間變異 98.8% 由 Room1 驅動**

---

## 三、因果關係分析

### 3.1 模型複雜度 vs 性能（非單調關係）

| Model | Params | log₁₀ | EuRoC | TUM-VI | EuRoC→TUM-VI Drop |
|-------|-------:|------:|------:|-------:|------------------:|
| MLP | 5,571 | 3.75 | 92.90% | 27.41% | 65.50pp |
| LSTM | 60,548 | 4.78 | 93.96% | 12.44% | 81.52pp |
| TCN | 241,252 | 5.38 | 94.96% | 17.75% | 77.22pp |
| Transformer | 530,947 | 5.73 | 92.09% | 15.97% | 76.12pp |

- EuRoC: 非單調（TCN peaks at 241K params, Transformer drops）
- TUM-VI: 負向趨勢但不顯著 (r=-0.72, p=0.28, N=4 points only)
- **複雜度×資料集交互作用顯著**: paired t on per-seed slopes, p=0.0002
  - EuRoC slopes: +0.034 ± 0.419 (neutral)
  - TUM-VI slopes: -2.309 ± 2.017 (negative)
- → **乾淨標籤上複雜度中性，嘈雜標籤上複雜度有害**

### 3.2 MLP 為何在 TUM-VI 勝出？— Room1 並非主因

| Causal Factor | Evidence | Explains MLP advantage? |
|--------------|---------|----------------------|
| Room1 less damage | MLP damage=33x, Trans damage=27x | **NO — MLP 反而損害 Room1 最多** |
| Room1 exclusion | MLP drops from #1 to #3 (noR1 ranking: LSTM>TCN>MLP>Trans) | **Partial — ranking reverses without R1** |
| Room 4/5 excellence | MLP: 52-59% vs others: 24-31% | **YES — MLP 在高基線 drift 的 room4/5 大幅領先** |
| Conservative correction | MLP Room1 correction=132.5°, others=107-129° | **NO — MLP 修正量最大** |
| Noise robustness | MLP EuRoC→TUM-VI drop=65.5pp (smallest) | **YES — MLP 在標籤噪聲下降最少** |
| Overfitting avoidance | MLP only 5,571 params vs 60K-531K | **LIKELY — 小模型不易過擬合噪聲標籤** |

**完整因果鏈**:
1. TUM-VI pseudo-bias 標籤有噪聲（微分法推導）
2. 高容量模型（LSTM/TCN/Trans）會擬合噪聲 → 在看不見的 room 上性能下降
3. MLP（5,571 params）容量不足以過擬合 → 學到更泛化的校正
4. MLP 特別在 room4/5（高基線 drift）表現優異，這些 room 在 global_imp（drift-weighted）中佔權重大
5. 但如果排除 Room1（Group C），LSTM 反而最佳 → MLP 的全局優勢部分來自其他模型在 Room1 上的災難性失敗透過 LOSO 權重傳遞到 global_imp

### 3.3 Room1 排除分析（Group C, N=5, Approach B）

| Model | With Room1 | Without Room1 | Δ (pp) | P (paired t) |
|-------|----------:|-------------:|-------:|------------:|
| MLP | 30.48% | 31.04% | +0.56 | 0.916 ns |
| LSTM | 19.96% | **36.37%** | **+16.41** | **0.007** |
| TCN | 19.61% | 31.32% | +11.71 | 0.194 ns |
| Transformer | 11.90% | **30.67%** | **+18.77** | **0.004** |

**Without Room1 Ranking**: LSTM (36.4%) > TCN (31.3%) > MLP (31.0%) > Transformer (30.7%)
→ **排名完全反轉！MLP 從 #1 掉到 #3**

Room1 解釋的 EuRoC-TUM-VI gap 比例:
- MLP: 0.9% (Room1 對 MLP 幾乎沒有影響)
- LSTM: 22.1%
- TCN: 15.5%
- Transformer: 23.4%

### 3.4 標籤品質假說

退化程度 (EuRoC → TUM-VI) ANOVA: **F=12.41, p=0.000002**
- MLP 退化最少 (65.5pp)
- LSTM 退化最多 (81.5pp)
- 但退化 vs 複雜度**非單調** (ρ=0.20, p=0.80)：LSTM (中等複雜) 退化最多

---

## 四、Cross-GPU 深度分析

### 4.1 Bland-Altman + ICC

| Condition | ICC(2,1) | Mean Bias | LoA Width | Grade |
|-----------|--------:|----------:|----------:|-------|
| LSTM×EuRoC | **0.939** | -0.11pp | 1.29pp | **A** |
| MLP×TUM-VI | 0.713 | -2.24pp | 23.5pp | C |
| LSTM×TUM-VI | 0.704 | -0.39pp | 28.3pp | C |
| TCN×EuRoC | 0.672 | +0.09pp | 2.07pp | C |
| Trans×EuRoC | 0.326 | -0.81pp | 10.8pp | D |
| TCN×TUM-VI | 0.257 | -1.79pp | 50.6pp | D |
| MLP×EuRoC | 0.146 | **-2.83pp** | 9.06pp | D |
| **Trans×TUM-VI** | **-0.129** | -1.98pp | **59.6pp** | **F** |

- **MLP×EuRoC**: 唯一有顯著 GPU bias 的條件 (t=-5.05, p=0.0001)
  - 根因: val_mse 在兩 GPU 上 ICC=0.103 (不同 GPU 訓練出不同模型)
- **Trans×TUM-VI**: ICC 為負 → GPU 間變異超過 seed 間變異 → **本質上不可跨硬體重現**
- Val_mse 跨 GPU 相關性: TUM-VI 全部 >0.999 (identical), EuRoC MLP/Trans 低 → **EuRoC 短序列 FP nondeterminism 是根因**

### 4.2 GPU Rank Reversals
- EuRoC: 22/102 pairwise reversals (21.6%)
- TUM-VI: 25/102 reversals (24.5%)
- 最極端: seed 123 在 TUM-VI 有 5/6 pairwise reversals

### 4.3 GPU Noise Amplification
- Trans×TUM-VI 噪聲放大比 = **1.50x** (cross-GPU SD > within-GPU SD)
- LSTM×EuRoC 噪聲抑制比 = 0.34x (最穩定)

---

## 五、Fold-Level 深度分析

### 5.1 EuRoC Per-Sequence Ranking

| Sequence | Baseline | #1 | #2 | #3 | #4 |
|----------|--------:|---:|---:|---:|---:|
| V1_02 | 178.82° | TCN (96.5%) | Trans (96.0%) | LSTM (95.7%) | MLP (95.1%) |
| V1_03 | 167.04° | TCN (95.5%) | MLP (93.9%) | LSTM (93.9%) | Trans (92.4%) |
| V2_01 | 154.44° | LSTM (92.2%) | Trans (92.1%) | TCN (91.9%) | MLP (87.4%) |
| V2_02 | 121.23° | TCN (93.6%) | LSTM (93.1%) | MLP (93.0%) | Trans (86.6%) |
| V2_03 | 126.28° | TCN (97.1%) | MLP (95.1%) | LSTM (94.7%) | Trans (91.4%) |

- TCN 在 4/5 序列最佳 (V2_01 除外，由 LSTM 領先)
- **Transformer V2_02 異常**: 86.6% (SD=8.15%)，是 EuRoC 中變異最大的條件
- V2_01 是 MLP (79.4%) 和 TCN (76.5%) 最常見的最差 fold

### 5.2 TUM-VI Per-Room Ranking (excluding Room1)

| Room | Baseline | #1 | #2 | #3 | #4 |
|------|--------:|---:|---:|---:|---:|
| room2 | 177.59° | LSTM (34.7%) | MLP (34.4%) | Trans (27.5%) | TCN (22.0%) |
| room3 | 179.71° | TCN (32.7%) | Trans (27.3%) | MLP (23.7%) | LSTM (17.8%) |
| room4 | 178.02° | **MLP (51.7%)** | TCN (31.2%) | Trans (30.0%) | LSTM (23.9%) |
| room5 | 177.56° | **MLP (58.6%)** | TCN (31.2%) | Trans (29.2%) | LSTM (24.7%) |
| room6 | 176.74° | MLP (44.0%) | TCN (41.3%) | LSTM (34.1%) | Trans (26.3%) |

- **MLP 在 room4/5 大幅領先** (20+ pp advantage) — 這是 MLP 在 TUM-VI 勝出的主因
- 各 room 的模型排名完全不同 → 無"universal best model"
- **Cross-model fold correlation**: EuRoC 中 MLP/LSTM/TCN 高度相關 (r>0.87)，但 Transformer 與其他模型不相關 (r=0.2-0.5)
- TUM-VI 中所有模型對的 fold 相關都不顯著

### 5.3 Room1 病理學（136/136 negative, 100%）

- Baseline drift: **4.14°** (vs rooms 2-6: 177-180°)
- Mean corrected: **126.97° ± 31.76°** (baseline 的 30.7x)
- 0/136 positive — 最"好"的嘗試仍 -811%
- Transformer 損害最少 (corrected=111°), MLP 損害最多 (corrected=137°)
- Room1 damage 與 val_mse 無關 (r=-0.14, ns)，與其他 room 性能也無關 (r=-0.13, ns)
- → **結構性問題**: 在近零 drift 序列上，任何校正都是有害的

### 5.4 Baseline Drift → Improvement 相關

| Dataset | Model | Spearman r | p | Direction |
|---------|-------|----------:|--:|-----------|
| EuRoC | MLP | +0.22 | 0.004 | 高 baseline → 略高 improvement |
| EuRoC | Transformer | **+0.48** | <0.001 | 強正相關 |
| TUM-VI | MLP | **+0.26** | 0.0002 | 正相關 |
| TUM-VI | Transformer | **+0.43** | <0.001 | 最強正相關 |

→ Transformer 對 baseline drift 最敏感（高 baseline 時表現好，低 baseline 時崩潰）

### 5.5 Val_MSE → Performance 相關

| Condition | Pearson r | p | Meaning |
|-----------|----------:|--:|---------|
| MLP×EuRoC | **-0.725** | <0.001 | 低 val_mse → 高 improvement（正常） |
| Trans×EuRoC | **-0.534** | <0.001 | 同上 |
| LSTM×EuRoC | -0.090 | 0.24 ns | val_mse 不預測 improvement |
| TCN×EuRoC | +0.096 | 0.21 ns | val_mse 不預測 improvement |
| All×TUM-VI | +0.40~0.55 | <0.001 | **反向**: 低 val_mse → 低 improvement |

- TUM-VI 的反向相關代表**過擬合假說**: 模型越擬合訓練 loss → 在測試 fold 上越差
- LSTM/TCN 在 EuRoC 上 val_mse 不預測 improvement → 這些模型的 loss landscape 複雜

---

## 六、穩定性與魯棒性分析

### 6.1 排名穩定性

| Method | EuRoC | TUM-VI |
|--------|-------|--------|
| Jackknife (leave-1-out) | 17/17 stable | **17/17 stable** (N=17 時) |
| Bootstrap P(exact rank) | 92.8% | 62.3% |
| Bootstrap P(#1 correct) | 100% | 100% |
| Accumulation curve stable from | N=3 | N=13 |
| Subset consistency (first/mid/last 5) | All identical | #1 always MLP, #2-4 vary |

### 6.2 Stochastic Dominance

**EuRoC**: 完全優勢鏈 TCN ≻ LSTM ≻ MLP ≻ Transformer
（在每個分位數上成立 — 這是最強的統計陳述之一）

**TUM-VI**: MLP ≻ {LSTM, TCN, Transformer}（MLP 優勢所有其他）
#2-#4 之間無 dominance（分布大幅重疊）

### 6.3 Head-to-Head Win Matrix (17 seeds)

**EuRoC**:
| | wins TCN | p |
|---|------:|--:|
| vs MLP | 16-1 | 0.0003 |
| vs LSTM | 14-3 | 0.013 |
| vs Trans | 16-1 | 0.0003 |

**TUM-VI**:
| | wins MLP | p |
|---|------:|--:|
| vs LSTM | 16-1 | 0.0003 |
| vs TCN | 13-4 | 0.049 |
| vs Trans | 14-3 | 0.013 |

### 6.4 GEV 極值分析 (Expected Ceiling)

| Model | EuRoC Observed Max | Expected Best (N=1000) | Ceiling |
|-------|-------------------:|----------------------:|--------:|
| TCN | 96.24% | 96.61% | ~96.6% |
| LSTM | 95.69% | 96.67% | ~96.7% |
| MLP | 95.53% | 95.79% | ~95.8% |
| Trans | 94.68% | 94.74% | ~94.7% |

→ 更多 seed 不會實質性改善結果，所有模型已接近性能天花板

---

## 七、Simpson's Paradox 與指標選擇

### 7.1 Simpson's Paradox 在 TUM-VI 上被確認

| Metric | #1 | #2 | #3 | #4 |
|--------|---:|---:|---:|---:|
| global_imp (drift-weighted) | MLP | TCN | Trans | LSTM |
| mean_imp (fold-averaged) | **Trans** | **TCN** | **LSTM** | **MLP** |
| mean_err (lower=better) | MLP | TCN | Trans | LSTM |
| std_err (lower=better) | LSTM | TCN | Trans | MLP |
| best_fold | MLP | TCN | LSTM | Trans |
| worst_fold | Trans | TCN | LSTM | MLP |

- EuRoC: 所有 6 指標都讓 TCN 排 #1 → **高度一致**
- TUM-VI: **排名完全反轉** — global_imp 和 mean_imp 的 #1 和 #4 互換
  - Kendall's tau 在 15 個指標對中只有 4 對 ≥ 0.5
  - 根因: Room1 的 -3000% 在 mean_imp 中被平等加權，但在 global_imp 中因 4.14° 低權重而被淡化
- → **metric choice IS the finding**: 「TUM-VI 上哪個模型最好」取決於你如何定義「好」

### 7.2 global_imp vs mean_imp Pearson 相關

- EuRoC: r > 0.98（本質相同）
- TUM-VI: r = 0.27-0.49（本質不同指標）

---

## 八、Batch Effect 與 Power 分析

### 8.1 Original 5 Seeds vs New 12 Seeds

| Model×Dataset | Orig5 Mean | New12 Mean | Δ | p |
|--------------|----------:|----------:|--:|--:|
| LSTM×TUM-VI | **19.96%** | **9.31%** | **+10.65pp** | **0.012** |
| All others | — | — | <±4.4pp | >0.10 ns |

→ **LSTM 的 N=5 結果被幸運 seed 膨脹了 10.65pp** — 這是 N=5 → N=17 最大的修正

### 8.2 Power Analysis: 需要多少 N？

| Comparison | Cohen's d | N for 90% power |
|-----------|----------:|-----------------:|
| TCN vs Trans (EuRoC) | 1.40 | **8** |
| MLP vs LSTM (TUM-VI) | 1.71 | **6** |
| LSTM vs TCN (EuRoC) | 0.89 | 20 |
| MLP vs TCN (TUM-VI) | 0.90 | 20 |
| MLP vs LSTM (EuRoC) | 0.51 | 61 |
| LSTM vs TCN (TUM-VI) | 0.41 | 93 |
| TCN vs Trans (TUM-VI) | 0.13 | **946** |

→ TUM-VI #2/#3/#4 在可行的 N 範圍內**不可區分**

### 8.3 CI Width Shrinkage

| Condition | N=5 ±pp | N=17 ±pp | N=30 ±pp | Ratio |
|-----------|--------:|---------:|---------:|------:|
| TCN×EuRoC | ±0.52 | ±0.28 | ±0.21 | 2.2x |
| MLP×TUM-VI | ±6.64 | ±3.60 | ±2.71 | 1.8x |
| Trans×TUM-VI | ±5.89 | ±3.20 | ±2.41 | 1.8x |

---

## 九、Seed 深度分析

### 9.1 Seed×Model 交互

- EuRoC: interaction 佔 43.2% of total SS → 大但非系統性 (Tukey nonadditivity p=0.98)
- TUM-VI: interaction 佔 53.5% → 更大且隨機

### 9.2 Cross-Model Seed Correlation

**EuRoC**: 所有模型對 |r| < 0.36 → seed 在不同模型間獨立
**TUM-VI**: **TCN vs Trans r = -0.709 (p=0.001)** → 強負相關
→ 好的 TCN seed 是壞的 Trans seed（反之亦然）

### 9.3 PCA (seeds as observations, models as features)

**EuRoC**:
- PC1 (35%): MLP vs LSTM contrast
- PC2 (30%): TCN vs Transformer contrast
- 4 個 PC 解釋 35/30/24/10% → 無主導軸

**TUM-VI**:
- PC1 (43.5%): **TCN vs Transformer** (= r=-0.71 correlation)
- PC2 (35.7%): MLP+LSTM co-vary (共同 "easy" axis)

### 9.4 Cross-Dataset Seed Generalizability

- Mean Kendall τ = **0.000** (EuRoC ranking vs TUM-VI ranking per seed)
- → **跨資料集完全不相關**: EuRoC 上好的 seed 對 TUM-VI 毫無預測力
- 唯一例外: TCN 的 seed 在兩資料集間有邊際相關 (ρ=0.49, p=0.044)

---

## 十、Clustering 與降維

### 10.1 K-Means

- K=2: 完美分離 EuRoC vs TUM-VI (ARI=1.0)
- K=3: TUM-VI 分成 2 subcluster, EuRoC 保持一體
- K=4: 仍然無法分離 EuRoC 內的模型 (ARI vs model = 0.016)
- → **演算法把模型差異視為噪聲**

### 10.2 PCA (all 272 experiments)

- PC1 (90.6%): 純 dataset axis
- PC2 (7.2%): error consistency
- 2 PC = 97.8% → 基本是 2D 結構

### 10.3 判別分析

- 預測 dataset: **100%** accuracy
- 預測 model (within EuRoC): 52.7% (chance=25%)
- 預測 model (within TUM-VI): 42.7%
- TCN 最可區分 (76.5% on EuRoC), MLP 最可區分 (67.6% on TUM-VI)

### 10.4 MDS 距離

- Between-dataset distance: **27x** > within-EuRoC distance
- Between-dataset distance: **6.8x** > within-TUM-VI distance

---

## 十一、與 N=5 論文的差異摘要

| 維度 | N=5 (舊論文) | N=17 (新結果) | 影響 |
|------|-------------|-------------|------|
| TUM-VI Friedman | p=0.118 ns | **p=0.000547*** | 現在可以宣稱顯著差異 |
| TUM-VI #2 | LSTM (19.96%) | **TCN (17.75%)** | 排名反轉 |
| TUM-VI #3 | TCN (19.61%) | **Trans (15.97%)** | 排名反轉 |
| TUM-VI #4 | Trans (11.90%) | **LSTM (12.44%)** | 排名反轉 |
| EuRoC Friedman | p=0.021 | **p=0.000009** | 大幅增強 |
| EuRoC 顯著對 | 1/6 (TCN>Trans) | **4/6** | 更多 pair 可區分 |
| LSTM TUM-VI batch | — | **+10.65pp 膨脹** | N=5 結果被幸運 seed 偏頗 |
| Bootstrap P(exact rank) EuRoC | ~80% | **92.8%** | 更確定 |
| Bootstrap P(exact rank) TUM-VI | ~50% | **62.3%** | 中等改善 |
| MDE TUM-VI | >13pp | **~6.4pp** | 2x 改善 |

---

## 十二、關鍵意外發現

1. **Dataset×Model interaction > Model main effect** (0.59% vs 0.49%): 模型排名的資料集依賴性比平均模型差異更大

2. **Simpson's Paradox confirmed on TUM-VI**: global_imp 和 mean_imp 給出完全相反的排名

3. **Room1 exclusion REVERSES TUM-VI ranking**: Without Room1, LSTM beats MLP → MLP 的 #1 位置部分來自其他模型在 Room1 上更嚴重的災難

4. **TCN vs Transformer anti-correlated seeds** (r=-0.71): 好的 TCN seed 是壞的 Transformer seed

5. **MLP×EuRoC 唯一有 GPU bias**: NANO5 系統性高 2.83pp，因 FP nondeterminism in short sequences

6. **Trans×TUM-VI ICC negative**: 本質上不可跨 GPU 重現

7. **TUM-VI val_mse positively correlates with improvement**: 訓練 loss 越低→測試越差→過擬合證據

8. **All models at GEV ceiling**: 更多 seed 不會改變結論

9. **Cross-dataset seed τ = 0.000**: EuRoC 和 TUM-VI 測試完全不同的能力

10. **MLP's Room4/5 excellence is the causal driver**: 不是 Room1 robustness，而是高 drift rooms 上的優勢
