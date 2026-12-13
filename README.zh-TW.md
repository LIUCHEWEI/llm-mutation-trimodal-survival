# LLM 突變嵌入 × Pathway 先驗：三模態存活模型

碩士學位論文專案（生物醫學資訊）。深度存活模型，融合**以 LLM 文字嵌入表示的體細胞突變**、**RNA-seq 基因表現量**與**臨床變項**，兩個基因體分支都以**生物 pathway 先驗**建構。於 TCGA-LIHC 開發，並在 TCGA-LUAD 上重複驗證。

[English → README.md](README.md)

本 repo 著重於**模型架構與流程設計**，不包含資料、嵌入向量、訓練權重與結果檔。

---

## 設計總覽

```
              原始 TCGA 資料                               基因集先驗（MSigDB GMT）
                    │                                                 │
     ┌──────────────┼───────────────────┐                             │
     ▼              ▼                   ▼                             ▼
 突變           表現量              臨床                     build_pathway_masks()
 (MC3+ABSOLUTE) (RNA-seq)           (+ pTMB)                 基因 → pathway 稀疏 mask
     │              │                   │                             │
 LLM 提示       MAD 前 1000 基因        │                             │
 → 嵌入             │                   │                             │
 [B,1000,1024]  [B,1000]          5 類別 + 5 數值                     │
     │              │                   │                             │
 MutationPathway  ExpressionPathway  ClinicalEncoder  ◄──── masks ────┘
 Encoder          Encoder            (MLP)
     │              │                   │
     └── [B,128] ───┴──── [B,128] ──────┘ [B,128]
                    ▼
     融合：gated attention  |  cross-attention（表現量為 query）
                    ▼
     Risk head → Cox partial-likelihood loss → C-index（分層 k-fold CV）
```

### 1. 把突變當作語言
不使用稀疏的 0/1 突變矩陣，而是將每個（病患, 基因）的突變狀態寫成結構化提示，再以 LLM 文字嵌入模型（`text-embedding-3-large`，1024 維）編碼：

```
CANCER=LIHC | GENE=TP53 | PERSISTENCE=persistent | CLONALITY=clonal | MULT_PRESENT=yes | MULT_LOG1P_BIN=2
```

相同的提示先以雜湊去重再呼叫 API，之後展開回 `[病患 × 基因 × 1024]` 張量，存成以病患 ID 為鍵的 NPZ。

### 2. Persistent 突變特徵（pTMB）
`ptmb_pipeline/` 由 MC3 突變與 ABSOLUTE 拷貝數 / purity 推算每個突變的 multiplicity 與 clonality，分類為 persistent（only-copy / multi-copy）或 loss-prone，並彙總為病患層級的 **persistent TMB**。突變層級的標記用於上述提示欄位；pTMB 則作為數值共變量進入臨床分支。

### 3. Pathway 結構化編碼器（`common/`）
- **`build_pathway_masks()`** 解析 GMT 檔，保留與輸入基因交集 ≥ `min_mut_genes` 的基因集（論文設定 15，保留 1,828 條 GO/HPO pathway），產生基因→pathway 稀疏 mask。
- **Pathway 內聚合**（`gene_aggregators.py`）可替換：`weighted_mean`、`pma`（pooling by multihead attention）、`sab_mean`、`sab_pma`、`gated`、`sa_gated`、`sab_gated`。
- **Pathway 間交互**：`PathwaySelfAttentionPooling` 在 pathway 之間做 multi-head self-attention 以建模交互作用，再 pooling 成 128 維的模態向量。
- 同一組 mask 同時驅動 `MutationPathwayEncoder`（`[B,1000,1024] → [B,128]`）與 `ExpressionPathwayEncoder`（`[B,1000] → [B,128]`），讓兩個基因體分支共用同一套生物結構。

### 4. 多模態融合
- **Gated attention**（`03_train_pathway_trimodal_selfattn.py`）：對三個模態向量計算對稱的 Ilse 式注意力權重，並記錄權重供檢視。
- **Cross-attention**（`03_train_cross_attn_fusion.py`）：以表現量為 query，從突變與臨床的 key 擷取互補資訊，並以殘差連接（`LayerNorm(z_expr + h)`）讓融合表徵以表現量為基礎。`--fusion_mode symmetric` 可讓各模態輪流擔任 query。

### 5. 訓練與解釋
- Cox 比例風險 partial-likelihood loss；依事件指標分層的 k-fold CV；只用訓練集統計量做 fold 內標準化；cosine 學習率排程。
- `shap_analysis.py` 在模態、pathway、基因三個層級逐 fold 計算 SHAP 歸因，再跨 fold 彙總。

---

## 目錄結構

```
common/
  pathway_encoders.py        GMT → mask；突變 / 表現量 pathway 編碼器；pathway self-attention
  gene_aggregators.py        可替換的 pathway 內聚合器
LIHC/
  scripts/                   主流程（與癌別無關；預設癌別為 LIHC）
    01_expand_mutation_features.py         依 persistent 突變覆蓋率選出前 1000 基因
    02_generate_gene_embeddings.py         結構化提示 → 嵌入 API → parquet
    00_prepare_embeddings.py               parquet → 以病患為鍵的 NPZ
    03_train_pathway_trimodal_selfattn.py  三模態模型，gated-attention 融合
    03_train_cross_attn_fusion.py          三模態模型，cross-attention 融合
    04_evaluate_results.py                 CV 摘要、曲線、gate 統計、bootstrap 信賴區間
    shap_analysis.py                       模態 / pathway / 基因層級 SHAP
  data/top1000_mutation_genes.txt
LUAD/
  scripts/build_luad_*.py    癌別專屬的資料表建構（突變+臨床、表現量）
  data/top1000_mutation_genes_luad.txt
ptmb_pipeline/
  compute_pTMB.py            Persistent TMB 計算
  METHOD.md                  方法說明與資料來源
pathway_db/README.md         需下載的 GMT 檔案
```

## 使用方式

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=...

# 1. 產生突變嵌入
cd LIHC/scripts
python 02_generate_gene_embeddings.py
python 00_prepare_embeddings.py --parquet ../data/gene_embeddings_1000genes_raw.parquet \
                                --output  ../data/gene_embeddings_1000genes.npz --verify

# 2. 在 repo 根目錄訓練（所有超參數見 --help）
cd ../..
python LIHC/scripts/03_train_pathway_trimodal_selfattn.py \
    --data       LIHC/data/LIHC_mutation_clinical_1000genes.csv \
    --expression LIHC/data/TCGA-LIHC_filtered_1000genes_intersection.csv \
    --npz        LIHC/data/gene_embeddings_1000genes.npz \
    --gmt        pathway_db/msigdb/c5.all.v2026.1.Hs.symbols.gmt \
    --min_mut_genes 15
```

要跑其他癌別，先用該癌別的建構腳本產生資料表，再加上 `--gene_list LUAD/data/top1000_mutation_genes_luad.txt`。讀取原始 TCGA 檔案的腳本會從 `$DATA_ROOT`（預設 `./external_data`）讀取。

## 資料來源

TCGA 公開資料（MC3 public MAF、ABSOLUTE purity/ploidy、GDC、cBioPortal）；MSigDB 基因集。pTMB 方法參考 Niknafs *et al.*, *Nature Medicine* 2023。

## 授權

© 2026，保留所有權利。程式碼以作品集展示為目的公開，如需使用請先聯繫作者。
