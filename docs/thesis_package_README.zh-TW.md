> **Note:** This is the original thesis-package README, kept for its detailed per-file documentation. In this public repo, per-fold SHAP CSVs, per-fold curve plots, model checkpoints, KEGG GMT files and most MSigDB collections were removed; server paths are now read from `$DATA_ROOT`. See the top-level README.

# 學位論文專用彙整包（thesis_package）

---

## 目錄結構

```
thesis_package/
├── common/                    # 兩個癌種共用的編碼器模組
├── pathway_db/                # 路徑（功能性基因集）資料庫 GMT
├── LIHC/{scripts,data,results}
├── LUAD/{scripts,data,results}
└── upstream_stages/{code,results}   # 論文前段章節、程式碼位於其他專案者
```

**體積約 540 MB**（`LIHC/results` 359 MB、`LUAD/results` 104 MB、`pathway_db` 42 MB，其餘為資料表與程式碼）。

> 4 份突變嵌入 NPZ（合計約 4.9 GB）**未納入本包**，改以文件說明其產生方式，見
> 〈[突變嵌入 NPZ 的產生方式](#突變嵌入-npz-的產生方式本包未附檔)〉。

---

## 執行環境

以下為本研究實際使用的軟硬體版本。

### 作業系統與硬體

| 項目 | 版本／規格 |
|---|---|
| 作業系統 | Ubuntu 22.04.5 LTS（Jammy Jellyfish），核心 Linux 5.15.0-186-generic，x86_64 |
| CPU | Intel Xeon Silver 4310 @ 2.10 GHz，24 執行緒 |
| 記憶體 | 125 GB |
| GPU | 2 × NVIDIA RTX A6000（48 GB）、2 × NVIDIA GeForce RTX 3090（24 GB） |
| NVIDIA 驅動 | 580.173.02 |

> **GPU 編號注意**：PyTorch 預設以效能排序（FASTEST_FIRST），因此 `--gpu 0` / `--gpu 1` 對應
> **A6000**，`--gpu 2` / `--gpu 3` 對應 **3090**；`nvidia-smi` 依 PCI bus 排序，編號與此**不同**
> （nvidia-smi 的 0 與 3 才是 3090）。腳本中的 `cuda:N` 一律指 PyTorch 的編號。

### 程式語言與套件

以 Anaconda（conda 4.12.0）管理環境，共兩個主要環境：

| 環境 | 用途 | Python | 主要套件版本 |
|---|---|---|---|
| **`surv1`** | 三模態訓練、模態消融、評估繪圖 | 3.9.21 | torch 2.4.1+cu118（CUDA 11.8、cuDNN 9.1.0）、numpy 1.26.3、pandas 2.2.3、scikit-learn 1.6.1、lifelines 0.30.0、matplotlib 3.9.4、scipy 1.13.1、xgboost 2.1.4 |
| **`llm_emb`** | 向量聚合器（`sa_gated` 等）訓練、SHAP 分析、OpenAI 嵌入產生 | 3.10.19 | torch 2.5.1+cu121（CUDA 12.1、cuDNN 9.1.0）、numpy 2.2.6、pandas 2.3.3、scikit-learn 1.7.2、lifelines 0.30.0、matplotlib 3.10.8、scipy 1.15.3、shap 0.49.1、openai 2.15.0、pyarrow 23.0.1 |

Gemini 嵌入對照實驗另於 `torch_2.6` 環境執行（Python 3.9.21、google-generativeai 0.8.6）。

> `surv1` 未安裝 `shap`、`openai` 與 `pyarrow`，因此 SHAP 分析、嵌入產生與 parquet→NPZ 轉換
> 需在 `llm_emb` 下執行。

### 程式編輯器

| 工具 | 版本 |
|---|---|
| Visual Studio Code（Remote-SSH，遠端伺服器端 vscode-server） | 1.134.0（開發期間歷經 1.127.0 → 1.134.0） |
| Cursor（同為 VS Code 衍生版，部分開發階段使用） | 3.6.31（開發期間歷經 2.4.21 → 3.6.31） |

### 網路伺服器

**無。** 本研究全部以本機／伺服器端的命令列批次執行，不含任何 Web 服務、API 服務端或資料庫伺服器。
唯一的對外網路存取是產生突變嵌入時呼叫 OpenAI 與 Google 的雲端嵌入 API（屬用戶端呼叫，非自建伺服器）。

---

## `common/` — 共用編碼器模組

| 檔案 | 用途 |
|---|---|
| `pathway_encoders.py` | 全專案的核心。`build_pathway_masks()` 讀 GMT、依 `min_mut_genes`（預設 15）篩出有效路徑並建立稀疏 gene→pathway 遮罩與成員索引矩陣；`MutationPathwayEncoder` 把 `[B,1000,1024]` 的 LLM 突變嵌入編成 `[B,128]`；`ExpressionPathwayEncoder` 把 `[B,1000]` 表現量編成 `[B,128]`；`PathwaySelfAttentionPooling` 負責路徑**之間**的多頭自注意力與池化。 |
| `gene_aggregators.py` | 路徑**之內**把成員基因彙整成路徑表徵的可替換模組，共 6 種：`weighted_mean`（稀疏加權平均，預設）、`pma`、`sab_mean`、`sab_pma`、`gated`、`sa_gated`、`sab_gated`。由 `MutationPathwayEncoder(aggregation=...)` 選用，對應訓練腳本的 `--mut_aggregation`。 |

## `pathway_db/` — 路徑資料庫

存放各家功能性基因集的 GMT 檔，訓練時以 `--gmt` 指定，是模型注入生物學先驗的來源。

| 檔案 | 用途 |
|---|---|
| `msigdb/c5.all.v2026.1.Hs.symbols.gmt` | **主模型使用**。GO（BP/MF/CC）+ HPO，16,283 個基因集，套 `min_mut_genes=15` 後突變分支剩 1,828 條有效路徑。 |
| `msigdb/c2.cp.reactome.v2026.1.Hs.symbols.gmt` | 路徑資料庫對照組（Reactome）。 |
| `msigdb/c2.cgp.*`、`c2.cp.*`、`c6.all.*`、`h.all.*`、`c1/c3/c4/c7/c8.all.*` | 資料庫結構可行性篩選的候選集合，供涵蓋度分析腳本掃描。 |
| `msigdb/c2.cp.kegg_legacy.v2026.1.Hs.entrez.gmt` | KEGG Legacy。**注意此檔為 Entrez ID 版**，與其他 symbol 版不同，直接餵入會比對不到基因，需先轉換。 |
| `kegg_medicus_2026_converted.gmt` | 前期 352 基因框架使用的 KEGG Medicus；在 1,000 基因規模下無任何基因集能通過 ≥15 門檻。 |
| `20230205_kegg_hsa.gmt` | 更早期母專案的 KEGG，僅供追溯。 |

---

## `LIHC/` — 主要分析癌種（肝癌，358 病患 / 122 事件）

### `LIHC/data/`

| 檔案 | 用途 |
|---|---|
| `LIHC_mutation_clinical_1000genes.csv` | 主資料表。358 位病患 ×（臨床共變量 + 1,000 基因 × 4 項突變屬性）。臨床欄含 5 個類別特徵（Sex、AJCC Stage/T/N/M）與 5 個數值特徵（Diagnosis Age、TMB、**pTMB**、purity、ploidy），以及存活結局 `OS_time` / `OS_event`。 |
| `TCGA-LIHC_filtered_1000genes_intersection.csv` | 表現量模態輸入。RNA-seq `log2(FPKM+1)`，依 MAD 選出的 1,000 個高變異基因；訓練時在各 fold 內以訓練集均值／標準差標準化。 |
| `top1000_mutation_genes.txt` | 突變模態的基因清單，依「帶 persistent 突變的病患數」由多到少排序取前 1,000。訓練腳本在 module level 載入此檔，**與表現量的基因清單彼此獨立**。 |
| ~~`gene_embeddings_1000genes.npz`~~（未附檔） | **主模型使用的突變嵌入**。以 OpenAI `text-embedding-3-large` 對每位病患每個基因的結構化提示編碼，`[358, 1000, 1024]`，以 patient_id 為鍵。 |
| ~~`gene_embeddings_1000genes_no_persistence.npz`~~（未附檔） | 消融用。提示中移除 PERSISTENCE 欄位後重新產生的嵌入，用來驗證持續性語意的貢獻。 |
| ~~`gene_embeddings_1000genes_gemini.npz`~~（未附檔） | 對照用。改以 Gemini `gemini-embedding-001`（輸出維度截斷至 1024）產生，其餘設定完全相同，用來比較嵌入模型的選擇。 |

> 三份 NPZ 因體積（各 1.2–1.3 GB）未納入本包，產生方式見
> 〈[突變嵌入 NPZ 的產生方式](#突變嵌入-npz-的產生方式本包未附檔)〉。

### `LIHC/scripts/`

**資料準備**

| 腳本 | 用途 |
|---|---|
| `01_expand_mutation_features.py` | 掃描全部 LIHC 基因，計算每個基因的 persistent 突變病患覆蓋率，排序取前 1,000 產生基因清單與展開後的突變特徵表。 |
| `02_generate_gene_embeddings.py` | 把每個 (病患, 基因) 的突變狀態寫成結構化提示（PERSISTENCE / CLONALITY / MULTIPLICITY 欄位），呼叫 OpenAI 嵌入 API，輸出 parquet。需 `OPENAI_API_KEY`。移除 PERSISTENCE 欄位重跑即產生 no-persistence 消融資料。 |
| `02b_generate_gene_embeddings_gemini.py` | 同上但改用 Gemini API，供嵌入模型對照。需 `GOOGLE_API_KEY`。 |
| `00_prepare_embeddings.py` | 把嵌入 parquet 轉成以 patient_id 為鍵的 NPZ（訓練時直接 memory-map 讀取），`--verify` 會核對筆數與維度。 |

**訓練**

| 腳本 | 用途 |
|---|---|
| `03_train_pathway_trimodal_selfattn.py` | **主訓練腳本**。定義 `ClinicalEncoder`、`IlseGatedAttentionFusion`、`TrimodalCoxModel`、Cox PH 損失與分層交叉驗證迴圈；三模態以對稱的 Ilse 門控注意力融合。全部超參數走 argparse。 |
| `03_train_cross_attn_fusion.py` | 非對稱融合版本：以**表現量為 query**，向突變與臨床模態查詢互補資訊，融合後仍以表現量為基底（殘差連接）。另支援 `--fusion_mode symmetric`（三模態輪流當 query）。 |
| `03_train_stitched_fusion.py` | 分階段訓練（凍結拼接）。載入三個各自單模態訓練好的 encoder、**凍結權重**，只訓練上層的交叉注意力融合與 risk head。目的是排除模態間梯度競爭，觀察突變表徵在不受壓抑時的貢獻。 |
| `03_train_stitched_gated_fusion.py` | 同上，但融合頭換成 Ilse 門控注意力，用來確認觀察到的現象不是特定融合設計造成的。 |
| `ablation_train_unimodal.py` | 單模態訓練（`--modality mut/expr/clin`）。同時是分階段拼接的第一階段（產生凍結用的 encoder checkpoint），以及突變模態能力上限分析的主力。支援 `--fold_subset` 把 5 折拆到多張 GPU 平行跑。 |
| `ablation_train_bimodal.py` | 雙模態訓練（Expr+Clin / Expr+Mut / Mut+Clin），用來驗證三模態的必要性。 |
| `run_sa_gated_dropout.sh` | 驅動腳本：把 `sa_gated` 聚合的突變單模態 5 折拆成兩張 GPU（folds 1-3 / 4-5）並行，跑完自動合併並產出評估圖，用於正則化強度掃描。 |
| `merge_fold_parts.py` | 把 `--fold_subset` 模式下多張 GPU 產生的 part JSON 合併回標準的 `{exp}_results.json` 並重畫摘要圖。 |

**評估與可解釋性**

| 腳本 | 用途 |
|---|---|
| `04_evaluate_results.py` | 讀訓練輸出的 results JSON，產出 4 份 PDF（交叉驗證摘要、C-index 曲線、loss 曲線、gate 統計）與 bootstrap 信賴區間。 |
| `shap_analysis.py` | 門控模型的完整 SHAP：模態層級、臨床特徵層級、表現量／突變的基因與路徑層級，逐 fold 計算後彙總。 |
| `shap_analysis_cross_attn.py` | 同上，針對交叉注意力模型，用於確認貢獻格局不隨融合架構改變。 |
| `shap_analysis_stitched.py` | 針對分階段凍結拼接模型的內部層級 SHAP（臨床／表現量／突變的基因與路徑）。 |
| `shap_modality_stitched.py`、`shap_modality_stitched_gated.py` | 只算分階段模型的**模態層級**歸因占比，比完整版快很多。 |

**輔助分析**

| 腳本 | 用途 |
|---|---|
| `pathway_gene_coverage_panel_t35.py` | 以「1,000 個輸入基因為宇集、交集 ≥15、原始 symbol 比對」的條件，比較各候選資料庫能保留多少有效基因集、覆蓋多少輸入基因，作為選定主模型路徑先驗的依據。 |
| `pathway_gene_coverage_stats.py` | 更寬的版本：不套交集門檻，在全人類 protein-coding / 有非同義突變 / 有 persistent 突變三個基因層次上，對各 MSigDB collection 做 membership 分布與 greedy set-cover 飽和分析，用來確認資料庫差異來自註解涵蓋能力本身而非門檻設定。 |
| `pathway_coverage_analysis.py` | 針對 C5，計算要幾條路徑才能涵蓋 X% 的 persistent 突變基因（greedy set cover）。 |
| `plot_top50_persistent_coverage.py` | 畫出 top-50 基因的 persistent 突變病患覆蓋率長條圖，說明基因清單的挑選依據與其長尾特性。 |

### `LIHC/results/`

各目錄結構為 `logs/`（JSON 與訓練 log）、`figures/`（PDF）；SHAP 目錄則為 `fold_1..5/` 與 `aggregated/`。

| 目錄 | 內容 |
|---|---|
| `c5all_cos_v14/` | **門控注意力主模型**（C-index 0.7308）。其中 `ablation/` 放模態消融（3 單模態 + 3 雙模態）與去除持續性語意的消融結果。 |
| `cross_attn_expr_query_h4/` | 交叉注意力主模型（0.7337，表現量為 query、4 heads）。 |
| `c5all_cos_v14_gemini/` | 只把嵌入換成 Gemini 的對照（0.7111）。 |
| `trimodal_reactome_1000g_v1/` | 路徑資料庫換成 Reactome 的對照（0.6993）；同目錄另存早期 `c5all_cos_v2..v14` 系列的超參數探索 log。 |
| `sa_gated_dropout_tuning/` | 突變單模態的正則化掃描（`do0.0` / `do0.0_ln` / `do0.05` / `do0.05_ln` / `do0.1`），論證 ~0.64 的天花板來自訊號稀疏而非模型容量。 |
| `stitched_gated_do0ln_c5all/`、`stitched_B_do0ln_c5all/` | 分階段凍結拼接（門控 0.6950 / 交叉 0.7069），含其模態與內部層級 SHAP。 |
| `shap_results/`、`shap_results_cross_attn/`、`shap_results_joint/` | 端到端模型的 SHAP 輸出（門控／交叉／統一 gene+pathway 視角）。 |
| `pathway_gene_coverage/`、`pathway_coverage_analysis/`、`gene_coverage/` | 上述三支輔助分析腳本的報告、CSV 與圖。 |
| `SUMMARY.md` | 模態平衡受控介入（換聚合架構／換訓練法／換融合層）的總結：三條路都動不了突變的融合層貢獻。 |

---

## `LUAD/` — 跨癌種擴展（肺腺癌，481 病患 / 169 事件）

### `LUAD/data/`

| 檔案 | 用途 |
|---|---|
| `LUAD_mutation_clinical_1000genes.csv` | 主資料表，欄位定義與 LIHC 版相同。 |
| `LUAD_expression_1000genes_intersection.csv` | 表現量輸入，同樣依 MAD 選前 1,000 高變異基因。 |
| `top1000_mutation_genes_luad.txt` | LUAD 的突變基因清單，**與 LIHC 的清單不同**，依 LUAD 自身的 persistent 突變覆蓋率重新排序產生。 |
| `luad_expression_top1000_genes.txt`、`luad_expression_all_mad.csv` | 表現量基因的挑選依據：全基因的 MAD 值與挑選後清單。 |
| `LUAD_patient_pTMB.csv` | 每位病患的 TMB / pTMB / 各類持續性突變計數，由 pTMB pipeline 產出後併入主資料表。 |
| ~~`gene_embeddings_luad.npz`~~（未附檔） | LUAD 的突變 LLM 嵌入 `[481, 1000, 1024]`。因體積（1.1 GB）未納入本包，產生方式見〈[突變嵌入 NPZ 的產生方式](#突變嵌入-npz-的產生方式本包未附檔)〉。 |

### `LUAD/scripts/`

| 腳本 | 用途 |
|---|---|
| `build_luad_mutation_clinical.py` | 由 MC3 突變註解、cBioPortal 臨床資料與 pTMB 表組出 LUAD 主資料表，並取三模態病患交集。 |
| `build_luad_expression.py` | 由原始 STAR FPKM 矩陣計算各基因 MAD、選出前 1,000 高變異基因，輸出表現量 CSV。 |
| `02_generate_gene_embeddings_luad.py` | LUAD 版突變嵌入產生（與 LIHC 相同的提示格式與模型）。 |
| `00_prepare_embeddings.py` | parquet → NPZ，與 LIHC 版相同。 |
| `03_train_pathway_trimodal_selfattn.py`、`03_train_cross_attn_fusion.py` | 與 LIHC 同一套訓練腳本，僅預設基因清單不同。LUAD 在自己的資料上重新訓練，**不移植 LIHC 的權重**。 |
| `04_evaluate_results.py` | 評估與繪圖，與 LIHC 版相同。 |
| `shap_analysis_luad_crossattn.py` | LUAD 的完整 SHAP。 |
| `shap_modality_cross_attn.py` | 只算模態層級歸因占比。 |

### `LUAD/results/`

| 目錄 | 內容 |
|---|---|
| `luad_crossattn_seed7/` | 5 折**門控注意力**結果（0.6897）。⚠️ 目錄名有 `crossattn` 但內容其實是門控——其 results JSON 的 `fusion_type` 為 `trimodal_selfatt_ilse_gated_attn`。為保留出處未改名。 |
| `luad_expr_query_wm_bs16/` | 5 折**交叉注意力**結果（0.6888），含其模態層級 SHAP。 |
| `shap_results_luad_crossattn_seed7/` | 上述門控模型的完整 SHAP 輸出。 |

---

## `upstream_stages/` — 程式碼位於其他專案的前段階段

論文前幾章的實驗是在別的專案資料夾完成的，此處放它們的程式碼與輕量結果拷貝。

| 子目錄 | 用途 | 原始位置 |
|---|---|---|
| `ptmb_pipeline/` | **pTMB（持續性突變負荷）計算流程**。由 MC3 MAF + ABSOLUTE 拷貝數／純度算出每個突變的 VAF、多重性與克隆性，分類為單拷貝／多拷貝持續性突變與易流失突變，加總得 pTMB。`compute_pTMB_strategyMin.py` 是最終採用的主設定（策略 Min + Clopper-Pearson 精確二項區間 + 全部非同義突變）；`compute_pTMB_strategy{A,B}*` 與 `comprehensive_strategy_eval.py`、`compare_missense_vs_all.py`、`plot_correlation_*.py` 是策略選擇與對外部參考值交叉驗證用的比較工具。 | `$DATA_ROOT/pTMB_pipeline/` |
| `preliminary_ml/` | **前期傳統機器學習探索**。`XGBoost_survival.py`（Cox 目標函數 + Optuna 調參）與 `MLP_DeepSurv.py`（階段式遞進 MLP 存活網路），輸入為臨床共變量加突變衍生特徵，用來在投入深度框架前先確認持續性相關特徵確實帶有預後訊號。 | `$DATA_ROOT/Thesis/chapter4_assets/` |
| `pubmedbert_bimodal/` | **早期編碼器式語言模型探索**。以 PubMedBERT 把基因的自然語言描述編碼為向量，再與臨床特徵做門控融合，比較「基因數值 vs 文字嵌入 vs 兩者」的增益。這條路線效能未突破臨床基準，是後來改採生成式 LLM 嵌入的原因。 | `$DATA_ROOT/gene_embeddings_survival/` |
| `trimodal_352gene_kegg/` | **352 基因 KEGG Medicus 概念驗證**。本框架的前身：較小的基因規模與路徑先驗，含完整的單／雙／三模態消融。驗證了路徑結構三模態架構可行，之後才擴展到 1,000 基因 + MSigDB C5。 | `$DATA_ROOT/trimodel_self_attn_pathway_emb_gatedattn/` |

各子目錄下的 `results/` 為對應階段的結果素材（JSON / CSV / PDF / docx）。

---

## 突變嵌入 NPZ 的產生方式（本包未附檔）

4 份 NPZ 合計約 4.9 GB，佔全包 90% 以上體積，且皆為**由本包內既有腳本與資料表可完整重建的中間產物**，
因此未納入。以下說明其來源與重建步驟。本包保留了產生它們的全部程式碼，只缺產出物本身。

### 檔案清單與原始位置

| 檔案 | 形狀 | 大小 | 嵌入模型 | 原始位置 |
|---|---|---|---|---|
| `LIHC/data/gene_embeddings_1000genes.npz` | `[358, 1000, 1024]` | 1.2 GB | OpenAI `text-embedding-3-large` | `../LIHC/data/` |
| `LIHC/data/gene_embeddings_1000genes_no_persistence.npz` | `[358, 1000, 1024]` | 1.2 GB | 同上（提示移除 PERSISTENCE） | `../LIHC/data/` |
| `LIHC/data/gene_embeddings_1000genes_gemini.npz` | `[358, 1000, 1024]` | 1.3 GB | Google `gemini-embedding-001` | `../LIHC/data/` |
| `LUAD/data/gene_embeddings_luad.npz` | `[481, 1000, 1024]` | 1.1 GB | OpenAI `text-embedding-3-large` | `../LUAD/data/` |

「原始位置」指主專案資料夾 ``，四份檔案在該處仍完整保留，
**需要時直接複製回本包對應的 `data/` 目錄即可**，不必重新呼叫 API。

### 產生流程（兩步）

```
主資料表 CSV ──(02_*)──► long-format parquet ──(00_prepare_embeddings.py)──► NPZ
   每列 = 1 位病患        每列 = (病患, 基因)          每個 key = patient_id
                          + prompt + embedding         值 = [1000, 1024] float32
```

**步驟 1 — 呼叫嵌入 API 產生 parquet**（需 API key，會產生費用）

| 目標 NPZ | 腳本 | 環境變數 |
|---|---|---|
| LIHC 主模型 | `LIHC/scripts/02_generate_gene_embeddings.py` | `OPENAI_API_KEY` |
| LIHC Gemini 對照 | `LIHC/scripts/02b_generate_gene_embeddings_gemini.py` | `GOOGLE_API_KEY` |
| LUAD | `LUAD/scripts/02_generate_gene_embeddings_luad.py` | `OPENAI_API_KEY` |

這三支腳本**沒有 argparse**，輸入輸出路徑與模型設定都寫在檔案開頭的常數區：

```python
# LIHC/scripts/02_generate_gene_embeddings.py
CSV_PATH    = "../data/LIHC_mutation_clinical_1000genes.csv"
OUT_PARQUET = "../data/gene_embeddings_1000genes_raw.parquet"
MODEL       = "text-embedding-3-large"
DIMENSIONS  = 1024      # text-embedding-3-large 原生 3072，降維至 1024
BATCH_SIZE  = 50
```

執行方式即 `python LIHC/scripts/02_generate_gene_embeddings.py`（無參數）。

腳本會對「基因清單 × 病患」的每一格用 `build_prompt()` 組出結構化提示：

```
CANCER=LIHC | GENE=TP53 | PERSISTENCE=<persistent|lost|none|unknown> |
CLONALITY=<clonal|not_clonal|unknown> | MULT_PRESENT=<yes|no> | MULT_LOG1P_BIN=<bin>
```

相同提示只送 API 一次（以 `prompt_sha1` 去重），再展開回 (病患, 基因) 長表存成 parquet。

- **no-persistence 消融版**：把 `build_prompt()` 中的 `PERSISTENCE={...} | ` 那一行移除，
  並把 `OUT_PARQUET` 改成 `gene_embeddings_1000genes_no_persistence_raw.parquet`，重跑同一支腳本。
- **Gemini 版**：`02b` 已是獨立腳本，模型 `gemini-embedding-001`、
  `output_dimensionality=1024`（與 OpenAI 版對齊以便公平比較），提示格式完全相同。
- **LUAD 版**：注意其 `CSV_PATH` 指向 `LUAD_mutation_clinical_intersection.csv`，
  這份中間表**未納入本包**（本包只放最終的 `LUAD_mutation_clinical_1000genes.csv`），
  需回主專案 `../LUAD/data/` 取，或改指向本包既有的主資料表。

**步驟 2 — parquet → NPZ**（不需 API，數分鐘）

```bash
# LIHC 主模型
python LIHC/scripts/00_prepare_embeddings.py \
    --parquet LIHC/data/gene_embeddings_1000genes_raw.parquet \
    --output  LIHC/data/gene_embeddings_1000genes.npz --verify

# LIHC no-persistence 消融
python LIHC/scripts/00_prepare_embeddings.py \
    --parquet LIHC/data/gene_embeddings_1000genes_no_persistence_raw.parquet \
    --output  LIHC/data/gene_embeddings_1000genes_no_persistence.npz --verify

# LIHC Gemini 對照
python LIHC/scripts/00_prepare_embeddings.py \
    --parquet LIHC/data/gene_embeddings_1000genes_gemini_raw.parquet \
    --output  LIHC/data/gene_embeddings_1000genes_gemini.npz --verify

# LUAD
python LUAD/scripts/00_prepare_embeddings.py \
    --parquet LUAD/data/gene_embeddings_luad_raw.parquet \
    --output  LUAD/data/gene_embeddings_luad.npz --verify
```

`00_prepare_embeddings.py` 會依對應的 `top1000_mutation_genes*.txt` 決定基因順序，
逐病患堆成 `[1000, 1024]` 的 float32 矩陣、以 patient_id 為鍵存成 NPZ；
`--verify` 核對病患數、基因數與維度。此步驟需 `pyarrow`，**必須在 `llm_emb` 環境下執行**。

中繼的 `*_raw.parquet`（合計約 8 GB）同樣未納入本包，一樣保留在主專案的 `../{LIHC,LUAD}/data/`。

### 重現性說明

步驟 2 是確定性的：**同一份 parquet 必然產生位元完全相同的 NPZ**。
步驟 1 則依賴外部雲端 API——嵌入模型的版本由服務商控管、可能更新或下架，
重跑不保證得到與論文完全相同的向量。因此若要**精確重現論文數字**，
應直接複製上表「原始位置」的既有 NPZ（或其 parquet），而非重新呼叫 API。

---

## 刻意未納入的檔案

| 未納入 | 原因 | 原始位置 |
|---|---|---|
| 各 fold 的模型權重 `*.pt` | 體積大（每個實驗 76–448 MB），重新訓練不需要 | `../{LIHC,LUAD}/results/{exp}/models/` |
| 4 份突變嵌入 `*.npz`（約 4.9 GB） | 佔全包九成體積；由本包腳本可完整重建，產生方式見上一節 | `../{LIHC,LUAD}/data/` |
| 嵌入的 `*_raw.parquet`（約 8 GB） | NPZ 的上游中間產物 | `../{LIHC,LUAD}/data/` |
| MC3 MAF、ABSOLUTE 拷貝數／純度原始檔 | TCGA 公開資料，體積龐大 | `$DATA_ROOT/mc3/`、`$DATA_ROOT/pTMB_pipeline/` |
| `TCGA-LUAD.star_fpkm.tsv`（419 MB 原始表現量矩陣） | 已由 `build_luad_expression.py` 濃縮為 top-1000 CSV | `../LUAD/data/` |

因此本包在**補回突變嵌入 NPZ 之後**即可重新訓練（NPZ 從主專案複製或依上一節重建）；
另外**執行任何 SHAP 腳本前需先重訓或把對應的 `models/*.pt` 複製回來**。

---

## 使用前須知

- **環境**：版本詳見上方「執行環境」。訓練走 `surv1`，SHAP／嵌入產生／向量聚合器走 `llm_emb`；向量聚合器（`sa_gated` 等）需 `--batch_size 4` 以避開 fused-MHA 的 int32 illegal-access。
- **舊 checkpoint 相容**：聚合器重構前訓練的權重（`c5all_cos_v14`、`cross_attn_expr_query_h4`）鍵名不同，載入前需先呼叫 `MutationPathwayEncoder.remap_legacy_state_dict(sd, prefix='mut_encoder.')`。SHAP 腳本尚未自動遷移。
- **論文敘述與實際設定的落差**：§3.6.3／表 3-6 敘述主模型的聚合方式為 `sa_gated`，但產生表 4-6（0.7308）與表 4-7（0.7337）的實驗早於聚合器重構，實際使用的是 `weighted_mean`；論文中真正以 `sa_gated` 跑出的是突變單模態（0.6385）。撰寫或修訂正文時請留意。
