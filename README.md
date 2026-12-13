# LLM-Embedded Mutations × Pathway Priors: Trimodal Survival Prediction

**Master's thesis project (Biomedical Informatics).** A pathway-structured deep survival model that fuses
**somatic mutations encoded by LLM text embeddings**, **RNA-seq expression** and **clinical covariates**
to predict overall survival in TCGA cancer cohorts, with SHAP-based interpretability.

[繁體中文說明 → README.zh-TW.md](README.zh-TW.md)

| | |
|---|---|
| **Task** | Overall-survival risk prediction (Cox proportional hazards) |
| **Cohorts** | TCGA-LIHC (liver, 358 patients / 122 events) · TCGA-LUAD (lung adeno, 481 / 169) |
| **Best result** | **C-index 0.734** (LIHC, 5-fold CV, cross-attention fusion) |
| **Stack** | PyTorch · lifelines · scikit-learn · SHAP · OpenAI / Gemini embedding APIs |

---

## Key ideas

1. **Mutations as language.** Each (patient, gene) mutation state — persistence, clonality, multiplicity —
   is rendered as a structured prompt and embedded with `text-embedding-3-large` (1024-d), giving a
   `[patients × 1000 genes × 1024]` tensor instead of a sparse binary matrix.
   ```
   CANCER=LIHC | GENE=TP53 | PERSISTENCE=persistent | CLONALITY=clonal | MULT_PRESENT=yes | MULT_LOG1P_BIN=2
   ```
2. **Pathway-structured encoders.** Genes are pooled into MSigDB C5 (GO + HPO) gene sets through sparse
   masks (1,828 pathways kept), then **multi-head self-attention across pathways** models crosstalk.
   Six pluggable within-pathway aggregators (`weighted_mean`, `pma`, `gated`, `sa_gated`, …).
3. **Multimodal fusion.** Symmetric Ilse gated attention, or asymmetric cross-attention with
   expression as the query.
4. **Persistent TMB (pTMB).** A from-scratch pipeline (MC3 MAF + ABSOLUTE copy number) that classifies
   each mutation as persistent vs. loss-prone and derives patient-level pTMB as a clinical feature.

```
 Mutation emb [B,1000,1024]   Expression [B,1000]    Clinical (5 cat + 5 num)
          │                         │                        │
 MutationPathwayEncoder    ExpressionPathwayEncoder    ClinicalEncoder (MLP)
 (gene→pathway mask +      (gene→pathway mask +              │
  pathway self-attention)   pathway self-attention)          │
          └──────────── [B,128] ×3 ──────────────────────────┘
                                 ▼
              Gated-attention  /  cross-attention fusion
                                 ▼
                         Risk head → Cox PH loss
```

---

## Results (TCGA-LIHC, 5-fold stratified CV)

| Model | C-index |
|---|---|
| Cross-attention fusion (expression-as-query, 4 heads) | **0.7337** |
| Gated-attention fusion (main model) | 0.7308 ± 0.030 |
| — same, PERSISTENCE removed from prompts | 0.7299 ± 0.041 |
| — same, Gemini `gemini-embedding-001` embeddings | 0.7111 |
| — same, Reactome prior instead of GO/HPO | 0.6993 |
| Expression only | 0.7139 ± 0.028 |
| Clinical only | 0.6419 ± 0.024 |
| Mutation only | 0.6264 ± 0.076 |

Cross-cancer (TCGA-LUAD, retrained from scratch, no weight transfer): gated 0.6897 · cross-attention 0.6888.

![Ablation](assets/ablation_cindex_bar.png)

### An honest negative finding

SHAP modality attribution shows the fused model relies almost entirely on **expression** (with
clinical second). The mutation branch is predictive **on its own** (mutation-only C-index 0.63;
auxiliary-head C-index ≈ 0.59, above a shuffled-mutation control) yet contributes ~0 % after fusion.
Changing the within-pathway aggregator, adding deep supervision with auxiliary Cox heads, swapping
the fusion layer, and frozen-encoder "stitched" training all left this unchanged, which points to **signal sparsity in LIHC mutations rather than
under-training or architecture bias**. See [`LIHC/results/SUMMARY.md`](LIHC/results/SUMMARY.md).

![SHAP modality attribution](assets/shap_modality.png)

---

## Repository layout

```
common/            Shared encoders: pathway_encoders.py, gene_aggregators.py
pathway_db/        MSigDB GMT files (see pathway_db/README.md for omitted collections)
LIHC/
  data/            Processed TCGA tables (mutation+clinical, expression, gene lists)
  scripts/         00–04 pipeline, ablations, stitched training, SHAP, coverage analyses
  results/         Per-experiment logs (JSON) + summary figures + aggregated SHAP
LUAD/              Same structure, cross-cancer replication
upstream_stages/   Earlier thesis stages: pTMB pipeline, XGBoost/DeepSurv baselines,
                   PubMedBERT bimodal attempt, 352-gene KEGG proof of concept
docs/              Full original thesis-package README (detailed per-file documentation)
```

## Reproducing

```bash
pip install -r requirements.txt
```

**1. Generate mutation embeddings** (not shipped: ~4.9 GB; requires an API key and incurs cost)

```bash
export OPENAI_API_KEY=...            # or GOOGLE_API_KEY for the Gemini comparison
cd LIHC/scripts
python 02_generate_gene_embeddings.py                # → ../data/*_raw.parquet
python 00_prepare_embeddings.py \
    --parquet ../data/gene_embeddings_1000genes_raw.parquet \
    --output  ../data/gene_embeddings_1000genes.npz --verify
```

**2. Train & evaluate**

```bash
python 03_train_pathway_trimodal_selfattn.py --help   # all hyperparameters via argparse
python 04_evaluate_results.py --help
```

Scripts that rebuild the processed tables from raw TCGA files (MC3 MAF, ABSOLUTE, STAR FPKM) read them
from `$DATA_ROOT` (default `./external_data`). These raw files are public but large and not included.

Embedding APIs are versioned by their vendors, so regenerated vectors may differ slightly from those
used in the thesis. Detailed per-script documentation: [`docs/thesis_package_README.md`](docs/thesis_package_README.md).

---

## Data & acknowledgements

- Genomic and clinical data: **The Cancer Genome Atlas (TCGA)** open-access tier, via the MC3 public
  MAF, ABSOLUTE purity/ploidy calls, GDC and cBioPortal. The results shown here are in whole or part
  based upon data generated by the TCGA Research Network: <https://www.cancer.gov/tcga>.
- Gene sets: **MSigDB** (CC BY 4.0). KEGG files are not redistributed.
- pTMB methodology follows Niknafs *et al.*, *Nature Medicine* 2023.

## License

© 2026. All rights reserved. Code is shared for viewing as a portfolio; please contact the author before reuse.
Data files remain under their original sources' terms.
