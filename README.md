# LLM-Embedded Mutations × Pathway Priors: Trimodal Survival Model

Master's thesis project (Biomedical Informatics). A deep survival model that fuses **somatic mutations
encoded by LLM text embeddings**, **RNA-seq expression** and **clinical covariates**, with both
genomic branches structured by **biological pathway priors**. Developed on TCGA-LIHC and
replicated on TCGA-LUAD.

[繁體中文 → README.zh-TW.md](README.zh-TW.md)

This repository focuses on the **architecture and pipeline design**. Data, embeddings, trained
weights and result artefacts are not included.

---

## Design overview

```
              Raw TCGA data                               Gene-set prior (MSigDB GMT)
                    │                                                 │
     ┌──────────────┼───────────────────┐                             │
     ▼              ▼                   ▼                             ▼
 Mutations      Expression          Clinical                 build_pathway_masks()
 (MC3+ABSOLUTE) (RNA-seq)           (+ pTMB)                 gene → pathway sparse masks
     │              │                   │                             │
 LLM prompt     top-1000 MAD genes      │                             │
 → embedding        │                   │                             │
 [B,1000,1024]  [B,1000]          5 cat + 5 num                       │
     │              │                   │                             │
 MutationPathway  ExpressionPathway  ClinicalEncoder  ◄──── masks ────┘
 Encoder          Encoder            (MLP)
     │              │                   │
     └── [B,128] ───┴──── [B,128] ──────┘ [B,128]
                    ▼
     Fusion: gated attention  |  cross-attention (expression as query)
                    ▼
     Risk head → Cox partial-likelihood loss → C-index (stratified k-fold CV)
```

### 1. Mutations as language
Instead of a sparse 0/1 mutation matrix, each (patient, gene) mutation state is rendered as a
structured prompt and embedded with an LLM text-embedding model (`text-embedding-3-large`, 1024-d):

```
CANCER=LIHC | GENE=TP53 | PERSISTENCE=persistent | CLONALITY=clonal | MULT_PRESENT=yes | MULT_LOG1P_BIN=2
```

Identical prompts are deduplicated by hash before calling the API, then expanded back to a
`[patients × genes × 1024]` tensor stored as a patient-keyed NPZ.

### 2. Persistent-mutation features (pTMB)
`ptmb_pipeline/` derives each mutation's multiplicity and clonality from MC3 calls and ABSOLUTE
copy number / purity, classifies it as persistent (only-copy / multi-copy) or loss-prone, and sums
to a patient-level **persistent TMB**. The per-mutation labels feed the prompt fields above; pTMB
enters the clinical branch as a numerical covariate.

### 3. Pathway-structured encoders (`common/`)
- **`build_pathway_masks()`** parses a GMT file and keeps gene sets with ≥ `min_mut_genes` input
  genes (15 in the thesis → 1,828 GO/HPO pathways), producing sparse gene→pathway masks.
- **Within-pathway aggregation** (`gene_aggregators.py`) is pluggable: `weighted_mean`, `pma`
  (pooling by multihead attention), `sab_mean`, `sab_pma`, `gated`, `sa_gated`, `sab_gated`.
- **Across-pathway interaction**: `PathwaySelfAttentionPooling` applies multi-head self-attention
  between pathways to model crosstalk, then pools to a 128-d modality vector.
- The same masks drive both `MutationPathwayEncoder` (`[B,1000,1024] → [B,128]`) and
  `ExpressionPathwayEncoder` (`[B,1000] → [B,128]`), so both genomic branches share one
  biological structure.

### 4. Multimodal fusion
- **Gated attention** (`03_train_pathway_trimodal_selfattn.py`): symmetric Ilse-style attention
  weights over the three modality vectors; the weights are logged for inspection.
- **Cross-attention** (`03_train_cross_attn_fusion.py`): expression acts as the query and pulls
  complementary information from mutation and clinical keys, with a residual connection
  (`LayerNorm(z_expr + h)`) that keeps the fused representation grounded in expression.
  `--fusion_mode symmetric` lets each modality take a turn as the query.

### 5. Training & interpretation
- Cox proportional-hazards partial-likelihood loss; stratified k-fold CV on the event indicator;
  fold-wise standardisation using training-split statistics only; cosine LR schedule.
- `shap_analysis.py` attributes predictions at three levels (modality, pathway, gene) per fold,
  then aggregates across folds.

---

## Repository layout

```
common/
  pathway_encoders.py        GMT → masks; mutation / expression pathway encoders; pathway self-attention
  gene_aggregators.py        Pluggable within-pathway aggregators
LIHC/
  scripts/                   Main pipeline (cancer-agnostic; LIHC is the default cohort)
    01_expand_mutation_features.py         Select top-1000 genes by persistent-mutation coverage
    02_generate_gene_embeddings.py         Structured prompts → embedding API → parquet
    00_prepare_embeddings.py               parquet → patient-keyed NPZ
    03_train_pathway_trimodal_selfattn.py  Trimodal model, gated-attention fusion
    03_train_cross_attn_fusion.py          Trimodal model, cross-attention fusion
    04_evaluate_results.py                 CV summary, curves, gate statistics, bootstrap CI
    shap_analysis.py                       Modality / pathway / gene SHAP
  data/top1000_mutation_genes.txt
LUAD/
  scripts/build_luad_*.py    Cohort-specific table builders (mutation+clinical, expression)
  data/top1000_mutation_genes_luad.txt
ptmb_pipeline/
  compute_pTMB.py            Persistent TMB computation
  METHOD.md                  Method notes and data sources
pathway_db/README.md         Which GMT files to download
```

## Usage

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=...

# 1. Mutation embeddings
cd LIHC/scripts
python 02_generate_gene_embeddings.py
python 00_prepare_embeddings.py --parquet ../data/gene_embeddings_1000genes_raw.parquet \
                                --output  ../data/gene_embeddings_1000genes.npz --verify

# 2. Train from the repository root (see --help for all hyperparameters)
cd ../..
python LIHC/scripts/03_train_pathway_trimodal_selfattn.py \
    --data       LIHC/data/LIHC_mutation_clinical_1000genes.csv \
    --expression LIHC/data/TCGA-LIHC_filtered_1000genes_intersection.csv \
    --npz        LIHC/data/gene_embeddings_1000genes.npz \
    --gmt        pathway_db/msigdb/c5.all.v2026.1.Hs.symbols.gmt \
    --min_mut_genes 15
```

To run another cohort, build its tables with that cohort's builder scripts and pass
`--gene_list LUAD/data/top1000_mutation_genes_luad.txt`. Scripts that read raw TCGA files look under
`$DATA_ROOT` (default `./external_data`).

## Data sources

TCGA open-access data (MC3 public MAF, ABSOLUTE purity/ploidy, GDC, cBioPortal); MSigDB gene sets.
pTMB methodology follows Niknafs *et al.*, *Nature Medicine* 2023.

## License

© 2026. All rights reserved. Code is shared for viewing as a portfolio; please contact the author before reuse.
