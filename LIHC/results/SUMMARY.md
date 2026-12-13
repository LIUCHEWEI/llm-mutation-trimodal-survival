# Modality Balance / Gated Pooling 實驗統整（TCGA-LIHC）

> 對應計畫 `experiment_plan_modality_balance_and_gated_pooling.md`
> 完成日期：2026-06-06。環境：conda `llm_emb`。資料：c5.all GMT，min_mut_genes=15，5-fold。
> 主要指標：**SHAP 模態歸因占比（fused mut SHAP%）**；C-index 僅作防呆（確認不退步）。

---

## 一句話總結

從**聚合架構（Q3）**、**深監督訓練（Q2）**、**融合機制（Track C）**三個獨立角度嘗試提升 mutation 的表徵層貢獻，**融合層貢獻皆維持 ~0%**；同時 mutation encoder 單獨具預測力（aux C-index ≈ 0.59，且通過 permutation 對照）。
→ **TCGA-LIHC 的 expression 主導反映真實轉錄體訊號，而非欠訓練或架構偏差。**

---

## 全部實驗一覽

主看 **mut 貢獻%**（fused mutation modality SHAP；越高代表融合後越用到 mutation）。

| 問題 | 實驗 | 改了什麼 | **mut 貢獻%** | C-index |
|---|---|---|---|---|
| **Q3 換編碼架構**<br>(對稱 fusion, Stage 0) | weighted_mean | 基準（加權平均）| 0.1 | 0.715 ± 0.037 |
| | gated | gated attention pooling | 0.4 | 0.692 ± 0.081 ⚠fold5 崩 |
| | sab_gated | SAB + gated（最強表達力）| 0.0 | 0.710 ± 0.028 |
| **Q2 換訓練法**<br>(sab_gated) | Stage 0 | 不動 | 0.0 | 0.710 ± 0.028 |
| | Stage 1 (+aux) | 深監督 aux Cox heads | 0.1 | 0.712 ± 0.023 |
| | Stage 2 (+aux+exprDrop) | 再加 expression dropout | 0.1 | 0.703 ± 0.034 |
| **Track C 換融合層**<br>(weighted_mean + aux) | 對稱 Ilse gated | — | 0.0 | 0.700 ± 0.050 |
| | cross-attn (expr-query) | — | 0.3 | 0.696 ± 0.039 |

**不論怎麼換，mut 貢獻% 全部卡在 ~0%。**

---

## 三個關鍵發現

### 1. mutation 不是垃圾，是「被擋在門外」
深監督時，光靠 mutation 單獨預測 aux C-index ≈ **0.59**（隨機 = 0.5）。
**Shuffled-mutation 對照**（打亂病人↔mutation 對應）：

| | aux_mut C-index |
|---|---|
| real | 0.593 |
| shuffled | 0.505（≈ 隨機）|

→ 0.59 是**真的** mutation→survival 訊號（per-fold 1/2/3 落差 +0.08~0.19）。**encoder 學得到，但融合層不用它。**

### 2.「模型有沒有注意 mutation」≠「mutation 有沒有貢獻」（gate ≠ contribution）
- 對稱 fusion：gate weight 0.18，貢獻 0%。
- cross-attn fusion：給 mutation 高達 **0.42** 的 K/V 注意力，貢獻仍 **~0%**。

→ **0.7337 的 cross-attn baseline，其注意力看起來很重視 mutation，實際貢獻接近 0**。報告該模型時必附此 interpretability 註腳。

### 3. 三條路都堵死 → 答案很乾淨
換編碼（Q3）、換訓練（Q2）、換融合（Track C）三個獨立方向都動不了 mutation 的貢獻。
一個東西在三種完全不同的介入下都是 0 → 不是「某個設計沒調好」，而是**資料本身**：HCC 存活訊號就寫在 transcriptome。

---

## 對 §1 假設的修正

計畫 §1 原本假設「cross-attn expr-as-query **結構性地更壓低** mutation」。
Track C 實測：**對稱與非對稱融合的 mut SHAP 都是地板 ~0%，看不出差別**。
→ 論文敘述應改成「mutation 的低貢獻在對稱與非對稱融合下皆然」，主效應是 expression 主導本身，而非融合的不對稱。

---

## 給論文的結論句

> We attempted to increase the representation-level contribution of the mutation modality from three independent angles — gene→pathway aggregation, deep supervision, and fusion mechanism — yet its fused-layer contribution remained ~0% throughout, while the mutation encoder was individually predictive (aux C-index 0.59 vs 0.51 under label-preserving mutation permutation). We therefore interpret expression dominance in TCGA-LIHC as genuine transcriptomic signal rather than undertraining or architectural bias.

---

## 產出檔案索引

**可重用腳本（`LIHC/scripts/`）**
- `shap_modality_trackA.py` — 模態層級 SHAP（aggregator/fusion 通用；`--train_script` 切換 fusion）
- `compare_modality_shap.py` — 跨實驗模態 SHAP 比較（表 + 圖）
- `shuffle_control_aux_mut.py` — aux_mut 的 shuffled-mutation 對照（eval-only）

**圖**
- Track B 逐 stage：`LIHC/results/trackB_sab_gated_stage2/figures/modality_shap_comparison.pdf`
- Track C fusion ablation：`LIHC/results/trackC_crossattn_wm_aux/figures/trackC_fusion_ablation.pdf`

**數據 JSON（各 `…/logs/`）**
- 模態 SHAP：`{trackA_weighted_mean, trackA_gated, trackA_sab_gated, trackB_sab_gated_stage1, trackB_sab_gated_stage2, trackC_symmetric_wm_aux, trackC_crossattn_wm_aux}/logs/*_modality_shap.json`
- Shuffled 對照：`trackB_sab_gated_stage1/logs/trackB_sab_gated_stage1_shuffle_control.json`
- 比較表：`trackB_sab_gated_stage2/logs/stage_comparison.json`、`trackC_crossattn_wm_aux/logs/trackC_comparison.json`

**程式改動（已上線、皆過 smoke test）**
- `common/gene_aggregators.py`：新增 `gated`(Model D)、`sab_gated`(Model E) aggregator。
- `{LIHC,LUAD}/scripts/03_train_pathway_trimodal_selfattn.py`：Q2 aux heads + expr dropout + mini-batch aux。
- `LIHC/scripts/03_train_cross_attn_fusion.py`：Q2 aux heads（Track C 用）。
