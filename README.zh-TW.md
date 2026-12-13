# LLM 突變嵌入 × Pathway 先驗：三模態存活預測

**碩士學位論文專案（生物醫學資訊）。** 以 pathway 結構化的深度存活模型，融合
**以 LLM 文字嵌入表示的體細胞突變**、**RNA-seq 基因表現量**與**臨床變項**，預測 TCGA 癌症病患的整體存活，並以 SHAP 進行可解釋性分析。

[English → README.md](README.md)

| | |
|---|---|
| **任務** | 整體存活風險預測（Cox 比例風險模型） |
| **資料** | TCGA-LIHC（肝癌，358 人 / 122 事件）· TCGA-LUAD（肺腺癌，481 人 / 169 事件） |
| **最佳結果** | **C-index 0.734**（LIHC，5-fold CV，cross-attention 融合） |
| **技術** | PyTorch · lifelines · scikit-learn · SHAP · OpenAI / Gemini embedding API |

---

## 核心設計

1. **把突變當作語言。** 將每個（病患, 基因）的突變狀態（persistence、clonality、multiplicity）寫成結構化提示，以 `text-embedding-3-large`（1024 維）嵌入，得到 `[病患 × 1000 基因 × 1024]` 張量，取代稀疏的 0/1 矩陣。
   ```
   CANCER=LIHC | GENE=TP53 | PERSISTENCE=persistent | CLONALITY=clonal | MULT_PRESENT=yes | MULT_LOG1P_BIN=2
   ```
2. **Pathway 結構化編碼器。** 透過稀疏 mask 將基因聚合到 MSigDB C5（GO + HPO）基因集（保留 1,828 條 pathway），再以 **pathway 間的 multi-head self-attention** 建模交互作用。pathway 內基因聚合器可替換（`weighted_mean`、`pma`、`gated`、`sa_gated` 等 6 種）。
3. **多模態融合。** 對稱的 Ilse gated attention，或以表現量為 query 的非對稱 cross-attention。
4. **Persistent TMB（pTMB）。** 自行實作的流程（MC3 MAF + ABSOLUTE 拷貝數），將每個突變分類為 persistent 或 loss-prone，計算病患層級 pTMB 作為臨床特徵。

---

## 結果（TCGA-LIHC，5-fold 分層交叉驗證）

| 模型 | C-index |
|---|---|
| Cross-attention 融合（表現量為 query，4 heads） | **0.7337** |
| Gated-attention 融合（主模型） | 0.7308 ± 0.030 |
| — 同上，提示移除 PERSISTENCE | 0.7299 ± 0.041 |
| — 同上，改用 Gemini `gemini-embedding-001` | 0.7111 |
| — 同上，pathway 先驗改用 Reactome | 0.6993 |
| 僅表現量 | 0.7139 ± 0.028 |
| 僅臨床 | 0.6419 ± 0.024 |
| 僅突變 | 0.6264 ± 0.076 |

跨癌別（TCGA-LUAD，從頭重新訓練，未轉移權重）：gated 0.6897 · cross-attention 0.6888。

![Ablation](assets/ablation_cindex_bar.png)

### 誠實呈現的負面發現

SHAP 模態歸因顯示，融合後模型幾乎完全依賴**表現量**（其次為臨床）。突變分支**單獨**具預測力（僅突變 C-index 0.63；輔助 head C-index ≈ 0.59，高於打亂突變的對照組），但融合後貢獻趨近 0%。更換 pathway 內聚合器、加入輔助 Cox head 深監督、更換融合層、以及凍結編碼器的分階段（stitched）訓練，都沒有改變這個現象，顯示原因是 **LIHC 突變訊號稀疏，而非訓練不足或架構偏差**。詳見 [`LIHC/results/SUMMARY.md`](LIHC/results/SUMMARY.md)。

![SHAP 模態歸因](assets/shap_modality.png)

---

## 目錄結構

```
common/            共用編碼器：pathway_encoders.py、gene_aggregators.py
pathway_db/        MSigDB GMT 檔（未附的集合見 pathway_db/README.md）
LIHC/
  data/            處理後的 TCGA 資料表（突變+臨床、表現量、基因清單）
  scripts/         00–04 主流程、消融實驗、分階段訓練、SHAP、覆蓋率分析
  results/         各實驗 log（JSON）、摘要圖表、彙總 SHAP
LUAD/              相同結構，跨癌別驗證
upstream_stages/   論文前期階段：pTMB 流程、XGBoost/DeepSurv 基線、
                   PubMedBERT 雙模態嘗試、352 基因 KEGG 概念驗證
docs/              原論文彙整包的完整 README（逐檔說明）
```

## 重現方式

```bash
pip install -r requirements.txt
```

**1. 產生突變嵌入**（未附，約 4.9 GB；需 API 金鑰且會產生費用）

```bash
export OPENAI_API_KEY=...            # Gemini 對照組改用 GOOGLE_API_KEY
cd LIHC/scripts
python 02_generate_gene_embeddings.py                # → ../data/*_raw.parquet
python 00_prepare_embeddings.py \
    --parquet ../data/gene_embeddings_1000genes_raw.parquet \
    --output  ../data/gene_embeddings_1000genes.npz --verify
```

**2. 訓練與評估**

```bash
python 03_train_pathway_trimodal_selfattn.py --help   # 所有超參數皆由 argparse 設定
python 04_evaluate_results.py --help
```

從原始 TCGA 檔案（MC3 MAF、ABSOLUTE、STAR FPKM）重建資料表的腳本，會從 `$DATA_ROOT`（預設 `./external_data`）讀取。這些原始檔為公開資料但檔案很大，未附在 repo 中。

嵌入 API 的模型版本由廠商控制，重新產生的向量可能與論文使用的略有差異。逐檔詳細說明見 [`docs/thesis_package_README.zh-TW.md`](docs/thesis_package_README.zh-TW.md)。

---

## 資料來源與致謝

- 基因體與臨床資料：**The Cancer Genome Atlas（TCGA）** 公開層級資料，來源為 MC3 public MAF、ABSOLUTE purity/ploidy、GDC 與 cBioPortal。
- 基因集：**MSigDB**（CC BY 4.0）。KEGG 檔案因授權限制不再散布。
- pTMB 方法參考 Niknafs *et al.*, *Nature Medicine* 2023。

## 授權

© 2026，保留所有權利。程式碼以作品集展示為目的公開，如需使用請先聯繫作者。資料檔依各原始來源的條款。
