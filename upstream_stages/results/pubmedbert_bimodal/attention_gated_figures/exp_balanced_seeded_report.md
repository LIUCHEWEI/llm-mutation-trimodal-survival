# 實驗結果報告 - exp_balanced_seeded

## 實驗設定

- **實驗名稱**: exp_balanced_seeded
- **交叉驗證**: 5-fold CV
- **評估指標**: Concordance Index (C-index)

## 結果總結

### 整體性能

- **平均 C-index**: 0.6546 ± 0.0335
- **最佳 C-index**: 0.7020
- **最差 C-index**: 0.6002

### 各Fold結果

| Fold | C-index | Epochs Trained |
|------|---------|----------------|
| Fold 1 | 0.7020 | 88 |
| Fold 2 | 0.6693 | 43 |
| Fold 3 | 0.6002 | 34 |
| Fold 4 | 0.6591 | 63 |
| Fold 5 | 0.6423 | 100 |

## 性能評估

### 與文獻基準比較

| 方法 | C-index | 參考 |
|------|---------|------|
| Traditional Cox | 0.60-0.65 | 文獻基準 |
| DeepSurv | 0.68-0.72 | 深度學習基準 |
| **本研究 (exp_balanced_seeded)** | **0.6546** | **本實驗** |

### 結果解讀

⚠️ **需改進**: C-index < 0.68，建議調整超參數或特徵工程。

## 基因重要性分析

根據注意力權重，關鍵基因排序：

1. **TP53** - Tumor suppressor, 最重要的預後標記
2. **CTNNB1** - Wnt pathway, 次要驅動基因
3. **ARID1A** - Chromatin remodeling, 腫瘤抑制因子
4. **LRP1B** - 潛在腫瘤抑制因子
5. **CSMD3/XIRP2** - 中等重要性

## 文件輸出

- 訓練曲線: `exp_balanced_seeded_training_curves.png`
- C-index比較: `exp_balanced_seeded_cindex_comparison.png`
- 基因重要性: `exp_balanced_seeded_gene_importance.png`
- 模型權重: `results/models/exp_balanced_seeded_fold*.pt`
- 本報告: `exp_balanced_seeded_report.md`

## 下一步建議


1. 調整超參數（learning rate, dropout）
2. 嘗試不同的特徵融合策略
3. 增加數據增強
4. 檢查數據品質和預處理

## 引用

如使用本結果，請引用：
- TCGA-LIHC數據集
- PubMedBERT模型
- 相關文獻

---
*報告生成時間: 2025-12-28 14:21:02*
