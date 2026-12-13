# Trimodal KEGG Pathway Survival Analysis (TCGA-LIHC)

## Overview

This project performs **cancer survival analysis** on the TCGA-LIHC (Liver Hepatocellular Carcinoma) cohort (~357 samples) using a trimodal deep learning framework. The key innovation is leveraging **LLM-generated gene mutation embeddings** fed into KEGG-pathway-structured encoders, fused with RNA-seq expression and clinical data via Ilse Gated Attention.

## Architecture

![Model Architecture](architecture.png)

The model consists of three parallel encoders whose outputs are fused by gated attention to predict patient risk scores via Cox Proportional Hazard loss.

---

## Modalities

| Modality | Input Shape | Encoder | Output |
|---|---|---|---|
| **Mutation** | `[B, 352, 1024]` LLM gene embeddings | `MutationPathwayEncoder` | `z_mut [B, 128]` |
| **Expression** | `[B, 1000]` RNA-seq FPKM | `ExpressionPathwayEncoder` | `z_expr [B, 128]` |
| **Clinical** | `[B, 5]` categorical + `[B, 5]` numerical | `ClinicalEncoder` | `z_clin [B, 128]` |

---

## Model Components

### 1. Mutation Pathway Encoder (`MutationPathwayEncoder`)

LLM embeddings (e.g., GPT-based, 1024-dim per gene) are projected gene-by-gene then aggregated into KEGG pathways:

```
[B, 352, 1024]
  → gene_proj: [1024→1] per gene
  → pathway_emb: [1→64] per pathway, masked by KEGG membership
  → Multi-Head Self-Attention (cross-pathway crosstalk)
  → Global Average Pooling → [B, 64]
  → Concat with uncovered-gene branch → [B, 128]
  → output_proj: [128→128]
  → z_mut [B, 128]
```

### 2. Expression Pathway Encoder (`ExpressionPathwayEncoder`)

RNA-seq FPKM values are aggregated via sparse KEGG weights, then refined with self-attention:

```
[B, 1000]
  → sparse_weights × KEGG mask → pathway_emb [B, N_pw, 64]
  → Multi-Head Self-Attention
  → Global Average Pooling → [B, 64]
  → Concat with uncovered-gene branch → [B, 128]
  → output_proj: [128→128]
  → z_expr [B, 128]
```

The self-attention across pathways captures **cross-pathway crosstalk** (e.g., TP53 pathway influenced by Wnt/MAPK signaling).

### 3. Clinical Encoder (`ClinicalEncoder`)

```
5 categorical columns → Embedding(cardinality, 8) → [B, 40]
5 numerical columns   → direct concat
[B, 45] → MLP: 45→64→128 (LayerNorm + Dropout)
→ z_clin [B, 128]
```

### 4. Trimodal Ilse Gated Attention Fusion

Inspired by [Ilse et al., 2018](https://arxiv.org/abs/1802.04712), the fusion computes per-modality attention weights allowing the model to dynamically emphasize the most informative modality per sample:

```
H = stack([z_mut, z_expr, z_clin])  → [B, 3, 128]
e_k = w^T ( tanh(V·h_k) ⊙ sigmoid(U·h_k) )   # scalar per modality
a   = softmax([e_1, e_2, e_3])                  # [B, 3]
z_fused = Σ a_k · h_k                           # [B, 128]
```

Where `V, U ∈ R^{64×128}` and `w ∈ R^{64}`.

### 5. Risk Head & Training Objective

```
z_fused [B, 128] → MLP: 128→64→1 → risk score
Training: Cox PH Loss (partial likelihood)
Evaluation: Concordance Index (C-index)
```

---

## Project Structure

```
trimodel_self_attn_pathway_emb_gatedattn/
├── 00_prepare_embeddings.py                 # Convert LLM parquet → NPZ format
├── 03_train_pathway_trimodal_selfattn.py    # Main training script
├── 04_evaluate_results.py                   # Evaluate and plot results
├── pathway_encoders.py                      # MutationPathwayEncoder, ExpressionPathwayEncoder
├── lihc_embed_genes.py                      # Generate LLM gene embeddings via OpenAI API
├── ablation_train_unimodal.py               # Ablation: unimodal Cox models (mut / expr / clin)
├── ablation_embed_no_tumor_chars.py         # Ablation: regenerate embeddings without PERSISTENCE feature
├── shap_analysis.py                         # SHAP feature importance analysis (5 levels × 5 folds)
├── data/
│   ├── gene_embeddings_352genes.npz                  # LLM mutation embeddings (352 cancer driver genes)
│   ├── gene_embeddings_352genes_no_tumor_chars.npz   # Ablation embeddings (no PERSISTENCE)
│   ├── LIHC_mutation_clinical_intersection.csv
│   ├── TCGA-LIHC_filtered_1000genes_intersection.csv
│   └── 20230205_kegg_hsa.gmt                         # KEGG pathway gene sets
├── results/
│   ├── v2_exp{1..21}/                       # Hyperparameter search experiments
│   ├── ablation_trimodal_no_persistence/    # Ablation: full trimodal, no-PERSISTENCE embeddings
│   ├── ablation_mut_only/                   # Ablation: mutation-only unimodal
│   ├── ablation_expr_only/                  # Ablation: expression-only unimodal
│   ├── ablation_clin_only/                  # Ablation: clinical-only unimodal
│   └── ablation_mut_only_no_tumor_chars/    # Ablation: mutation-only, no-PERSISTENCE embeddings
├── shap_results/
│   ├── fold_{1..5}/                         # Per-fold SHAP CSVs + plots (with PERSISTENCE)
│   └── aggregated/                          # Weighted-aggregated SHAP CSVs + plots
├── shap_results_no_persistence/
│   ├── fold_{1..5}/                         # Per-fold SHAP CSVs + plots (no PERSISTENCE)
│   └── aggregated/                          # Weighted-aggregated SHAP CSVs + plots
└── architecture.png                         # Model architecture diagram
```

---

## Experiments & Results

### Best Configuration (v2_exp13)

All ablation tests and SHAP analysis are conducted using the best hyperparameter set identified from the hyperparameter search (v2_exp13):

| Hyperparameter | Value |
|---|---|
| `lr` | 7e-5 |
| `dropout` | 0.5 |
| `weight_decay` | 0.2 |
| `warmup_epochs` | 30 |
| `attn_heads` | 4 |
| `attn_hidden` | 64 |
| `patience` | 70 |
| `grad_clip` | 0.5 |
| `epochs` | 350 |

**v2_exp13 5-fold CV results:**

| Fold | Best C-Index | Best Epoch | attn_mut | attn_expr | attn_clin |
|---|---|---|---|---|---|
| 1 | 0.7143 | 27 | 0.318 | 0.364 | 0.318 |
| 2 | 0.7745 | 149 | 0.275 | 0.453 | 0.273 |
| 3 | 0.7141 | 129 | 0.229 | 0.485 | 0.286 |
| 4 | 0.6976 | 74 | 0.290 | 0.388 | 0.322 |
| 5 | 0.6473 | 51 | 0.295 | 0.376 | 0.329 |
| **Mean ± Std** | **0.7096 ± 0.0407** | — | — | — | — |

---

## Ablation Study

### Study Design

Two types of ablation are performed, all using identical hyperparameters as v2_exp13:

**Ablation 1 — LLM embedding feature removal (`ablation_embed_no_tumor_chars.py`)**

Tests the contribution of the `PERSISTENCE` (tumor characteristics) feature in the LLM embedding prompt. The full prompt includes:
```
CANCER=LIHC | GENE={gene} | PERSISTENCE={val} | CLONALITY={val} | MULT_PRESENT={val} | MULT_LOG1P_BIN={val}
```
The ablation version removes `PERSISTENCE` and regenerates embeddings via OpenAI `text-embedding-3-large` (1024-dim). The resulting `gene_embeddings_352genes_no_tumor_chars.npz` is fed into the full trimodal model.

**Ablation 2 — Unimodal models (`ablation_train_unimodal.py`)**

Each modality encoder is trained independently (no fusion) with the same architecture and hyperparameters:
- `mut`: `MutationPathwayEncoder` → risk head
- `expr`: `ExpressionPathwayEncoder` → risk head
- `clin`: `ClinicalEncoder` → risk head

### Usage

```bash
# Ablation 1: Regenerate embeddings without PERSISTENCE feature
python ablation_embed_no_tumor_chars.py \
    --parquet /path/to/gene_embeddings.parquet \
    --output  data/gene_embeddings_352genes_no_tumor_chars.npz

# Ablation 1 + full trimodal (no PERSISTENCE)
python 03_train_pathway_trimodal_selfattn.py \
    --npz        data/gene_embeddings_352genes_no_tumor_chars.npz \
    --experiment ablation_trimodal_no_persistence

# Ablation 2: Unimodal – mutation only
python ablation_train_unimodal.py \
    --modality mut \
    --data       data/LIHC_mutation_clinical_intersection.csv \
    --expression data/TCGA-LIHC_filtered_1000genes_intersection.csv \
    --npz        data/gene_embeddings_352genes.npz \
    --gmt        data/20230205_kegg_hsa.gmt \
    --experiment ablation_mut_only

# Ablation 2: Unimodal – expression only
python ablation_train_unimodal.py \
    --modality expr \
    --data       data/LIHC_mutation_clinical_intersection.csv \
    --expression data/TCGA-LIHC_filtered_1000genes_intersection.csv \
    --gmt        data/20230205_kegg_hsa.gmt \
    --experiment ablation_expr_only

# Ablation 2: Unimodal – clinical only
python ablation_train_unimodal.py \
    --modality clin \
    --data       data/LIHC_mutation_clinical_intersection.csv \
    --expression data/TCGA-LIHC_filtered_1000genes_intersection.csv \
    --experiment ablation_clin_only

# Ablation 1+2 combined: mutation-only, no PERSISTENCE
python ablation_train_unimodal.py \
    --modality mut \
    --npz        data/gene_embeddings_352genes_no_tumor_chars.npz \
    --gmt        data/20230205_kegg_hsa.gmt \
    --experiment ablation_mut_only_no_tumor_chars
```

### Ablation Results

**5-fold CV C-Index Summary:**

| Experiment | Description | F1 | F2 | F3 | F4 | F5 | Mean ± Std |
|---|---|---|---|---|---|---|---|
| **v2_exp13** | Full trimodal (baseline) | 0.7143 | 0.7745 | 0.7141 | 0.6976 | 0.6473 | **0.7096 ± 0.041** |
| `ablation_trimodal_no_persistence` | Full trimodal, no PERSISTENCE embedding | 0.7320 | 0.7737 | 0.6112 | 0.6953 | 0.6306 | 0.6886 ± 0.061 |
| `ablation_expr_only` | Expression unimodal | 0.6565 | 0.7189 | 0.6511 | 0.6180 | 0.6915 | 0.6672 ± 0.035 |
| `ablation_clin_only` | Clinical unimodal | 0.6169 | 0.6316 | 0.6616 | 0.6159 | 0.5393 | 0.6131 ± 0.040 |
| `ablation_mut_only` | Mutation unimodal | 0.6484 | 0.5995 | 0.6017 | 0.6019 | 0.5609 | 0.6025 ± 0.028 |
| `ablation_mut_only_no_tumor_chars` | Mutation unimodal, no PERSISTENCE | 0.5998 | 0.6758 | 0.6911 | 0.4673 | 0.5803 | 0.6028 ± 0.080 |

**Key Findings:**

1. **Trimodal fusion (+4.2% vs best unimodal)**: The full trimodal model (0.710) substantially outperforms all single-modality baselines, confirming complementary information across mutation, expression, and clinical data.
2. **PERSISTENCE embedding matters (−2.1%)**: Removing the tumor characteristics (`PERSISTENCE`) from the LLM embedding prompt reduces the mean C-index from 0.710 → 0.689, demonstrating that per-patient tumor context enriches the mutation representation.
3. **Expression is the strongest single modality** (0.667 > mut 0.603 > clin 0.613), consistent with the average gated attention weights in v2_exp13 (expr ≈ 0.41 > clin ≈ 0.31 ≈ mut ≈ 0.28).
4. **Mutation-only with no PERSISTENCE** has the highest variance (std 0.080), suggesting the embedding quality is critical for stable mutation signal.

---

## SHAP Analysis

### Method

SHAP values are computed using `shap.GradientExplainer` across all 5 cross-validation folds, then aggregated via test-set-size weighted averaging. Analysis is performed at **6 hierarchical levels**:

| Level | Wrapper | SHAP Input | Fixed Modalities | Question |
|---|---|---|---|---|
| ① | `MutGeneLevelWrapper` | `gene_scores [B, 352]` | z_expr_mean, z_clin_mean | Which **mutation gene** embedding matters most? |
| ② | `MutPathwayLevelWrapper` | `mut_pathway_acts [B, N_pw]` | uncov_h_mean, z_expr_mean, z_clin_mean | Which **KEGG pathway** in the mutation signal matters? |
| ③ | `ExprGeneLevelWrapper` | `expr [B, 1000]` (standardized) | z_mut_mean, z_clin_mean | Which **gene expression** value matters most? |
| ④ | `ExprPathwayLevelWrapper` | `expr_pathway_acts [B, N_pw]` | uncov_h_mean, z_mut_mean, z_clin_mean | Which **KEGG pathway** in the expression signal matters? |
| ⑤ | `UnifiedPathwayWrapper` | `concat([mut_pw, expr_pw]) [B, N_pw×2]` | z_clin_mean | Cross-modal pathway ranking: mutation vs expression? |
| ⑥ | `ClinPostEmbWrapper` | `clin_post_emb [B, 45]` → agg `[B, 10]` | z_mut_mean, z_expr_mean | Which **clinical feature** matters most? |

Background/baseline: training-set mean of each respective input, sampled once per fold.

#### Level ⑥ — Clinical Post-Embedding SHAP (Design Note)

`nn.Embedding` lookup is not differentiable with respect to integer indices, so `GradientExplainer` cannot backpropagate through the embedding layer directly. The solution used here (**Option B: Post-Embedding SHAP**):

1. **Pre-compute** the 45-dim post-embedding vector for each sample via `compute_clin_post_emb()`:
   ```
   cat_feat [B, 5] → 5 × Embedding(card, 8) lookups → cat_emb [B, 40]
   num_feat [B, 5] → direct concat
   combined [B, 45]  ←  SHAP input (fully differentiable to subsequent MLP)
   ```
2. **Wrapper** `ClinPostEmbWrapper` bypasses the embedding layers and passes `combined [B, 45]` directly into the clinical MLP → Fusion → Risk Head.
3. **Aggregate** raw SHAP `[B, 45]` → `[B, 10]` via `aggregate_clin_shap()`:
   - Categorical features (5 × 8 dims): signed L2-norm per feature → 5 scalars
     `agg[b, j] = sign(mean(chunk)) × ‖chunk‖₂`
   - Numerical features (5 dims): copied directly
4. **Feature values** for beeswarm colouring: integer category codes (normalized to [0,1]) for categorical features; standardized values for numerical features.

Output filenames: `shap_clin_raw45.csv` (raw 45-dim), `shap_clin.csv` (aggregated 10-dim), `shap_clin.png / shap_clin_directional.png / shap_clin_beeswarm.png`.

### Two SHAP Runs (with vs. without PERSISTENCE)

SHAP analysis is run for both embedding variants to compare feature importance rankings:

| Run | Embedding | Model Checkpoints | Output Directory |
|---|---|---|---|
| **With PERSISTENCE** | `gene_embeddings_352genes.npz` | `results/v2_exp13` | `shap_results/` |
| **Without PERSISTENCE** | `gene_embeddings_352genes_no_tumor_chars.npz` | `results/ablation_trimodal_no_persistence` | `shap_results_no_persistence/` |

### Usage

```bash
# Run all 5 folds + aggregate — with PERSISTENCE (v2_exp13)
python shap_analysis.py \
    --data        data/LIHC_mutation_clinical_intersection.csv \
    --expression  data/TCGA-LIHC_filtered_1000genes_intersection.csv \
    --npz         data/gene_embeddings_352genes.npz \
    --gmt         data/20230205_kegg_hsa.gmt \
    --results_dir results/v2_exp13 \
    --exp_name    v2_exp13 \
    --all_folds \
    --output_dir  shap_results \
    --dropout 0.5 --attn_heads 4 --attn_hidden 64 --fusion_dim 128

# Run all 5 folds + aggregate — without PERSISTENCE
python shap_analysis.py \
    --data        data/LIHC_mutation_clinical_intersection.csv \
    --expression  data/TCGA-LIHC_filtered_1000genes_intersection.csv \
    --npz         data/gene_embeddings_352genes_no_tumor_chars.npz \
    --gmt         data/20230205_kegg_hsa.gmt \
    --results_dir results/ablation_trimodal_no_persistence \
    --exp_name    ablation_trimodal_no_persistence \
    --all_folds \
    --output_dir  shap_results_no_persistence \
    --dropout 0.5 --attn_heads 4 --attn_hidden 64 --fusion_dim 128
```

Output per fold: `shap_results/fold_{N}/` contains CSVs + PNG plots for all 6 analysis levels (bar, directional bar, beeswarm, comparison).
Aggregated outputs: `shap_results/aggregated/shap_*_aggregated.{csv,png}`.

**Plot style (beeswarm):** dot size `s=30`, opacity `alpha=0.85`, white edge border, colormap `RdBu_r` (blue = low feature value, red = high).

### SHAP Results (Aggregated, 5-fold Weighted Average)

#### Level ① — Mutation Gene Importance

| Rank | Gene | Mean \|SHAP\| | Direction |
|---|---|---|---|
| 1 | **RYR2** | 6.48e-7 | risk-increasing |
| 2 | **CTNNB1** | 4.71e-7 | risk-decreasing |
| 3 | **GNAS** | 2.74e-7 | risk-increasing |
| 4 | **ALB** | 2.65e-7 | risk-decreasing |
| 5 | **TP53** | 1.97e-7 | mixed |
| 6 | PCLO | 1.89e-7 | risk-increasing |
| 7 | GRIN2A | 1.35e-7 | risk-increasing |
| 8 | IGF1R | 7.67e-8 | risk-decreasing |
| 9 | XPO1 | 5.85e-8 | risk-decreasing |
| 10 | PIK3CA | 5.80e-8 | risk-increasing |

Notable: CTNNB1 (Wnt/β-catenin) and TP53 are well-established LIHC driver genes. RYR2 (ryanodine receptor 2) has been identified as a frequently mutated gene in several cancer types.

#### Level ② — Mutation Pathway Importance

| Rank | Pathway | Mean \|SHAP\| |
|---|---|---|
| 1 | hsa05412 Arrhythmogenic right ventricular cardiomyopathy | 4.40e-7 |
| 2 | hsa04918 Thyroid hormone synthesis | 3.16e-7 |
| 3 | hsa04911 Insulin secretion | 2.86e-7 |
| 4 | hsa04972 Pancreatic secretion | 2.39e-7 |
| 5 | hsa03013 Nucleocytoplasmic transport | 1.11e-7 |
| 6 | hsa04137 Mitophagy | 8.59e-8 |
| 7 | hsa04913 Ovarian steroidogenesis | 8.07e-8 |
| 8 | hsa04713 Circadian entrainment | 7.66e-8 |
| 9 | hsa04925 Aldosterone synthesis and secretion | 7.40e-8 |
| 10 | hsa05030 Cocaine addiction | 7.04e-8 |

Plots: `shap_results/aggregated/shap_mut_pathway_aggregated.png`

#### Level ③ — Expression Gene Importance

| Rank | Gene | Mean \|SHAP\| | Direction |
|---|---|---|---|
| 1 | **CXCL8** | 0.01789 | risk-decreasing |
| 2 | **JUN** | 0.01695 | risk-increasing |
| 3 | **RAC2** | 0.01570 | risk-increasing |
| 4 | **ITPR2** | 0.01470 | risk-increasing |
| 5 | **FOS** | 0.01445 | risk-decreasing |
| 6 | ANXA10 | 0.01445 | risk-decreasing |
| 7 | ANO1 | 0.01415 | risk-decreasing |
| 8 | MAPK11 | 0.01406 | risk-increasing |
| 9 | MAL2 | 0.01386 | risk-decreasing |
| 10 | PPARGC1A | 0.01364 | risk-decreasing |

Notable: JUN/FOS (AP-1 transcription factors), CXCL8 (pro-inflammatory cytokine), and MAPK11 are key oncogenic regulators in HCC.

Plots: `shap_results/aggregated/shap_expr_gene_aggregated.png`, `shap_expr_gene_beeswarm_aggregated.png`

#### Level ④ — Expression Pathway Importance

| Rank | Pathway | Mean \|SHAP\| | Direction |
|---|---|---|---|
| 1 | hsa01100 Metabolic pathways | 0.01591 | risk-increasing |
| 2 | hsa05169 Epstein-Barr virus infection | 0.01547 | risk-decreasing |
| 3 | hsa04151 PI3K-Akt signaling pathway | 0.01532 | risk-increasing |
| 4 | hsa04010 MAPK signaling pathway | 0.01522 | risk-decreasing |
| 5 | hsa05207 Chemical carcinogenesis-receptor activation | 0.01495 | risk-increasing |
| 6 | hsa04145 Phagosome | 0.01490 | risk-decreasing |
| 7 | hsa04514 Cell adhesion molecules | 0.01490 | risk-increasing |
| 8 | hsa05202 Transcriptional misregulation in cancer | 0.01479 | risk-increasing |
| 9 | hsa04110 Cell cycle | 0.01478 | risk-decreasing |
| 10 | hsa05163 Human cytomegalovirus infection | 0.01475 | risk-increasing |

Plots: `shap_results/aggregated/shap_expr_pathway_aggregated.png`, `shap_pathway_comparison_aggregated.png`

#### Level ⑤ — Unified Cross-Modal Pathway Ranking

| Rank | Pathway (Modal::KEGG) | Mean \|SHAP\| |
|---|---|---|
| 1 | expr::hsa01100 Metabolic pathways | 0.01610 |
| 2 | expr::hsa05163 Human cytomegalovirus infection | 0.01485 |
| 3 | expr::hsa05200 Pathways in cancer | 0.01473 |
| 4 | expr::hsa05202 Transcriptional misregulation in cancer | 0.01470 |
| 5 | expr::hsa05169 Epstein-Barr virus infection | 0.01464 |
| 6 | expr::hsa04510 Focal adhesion | 0.01459 |
| 7 | expr::hsa04064 NF-kappa B signaling pathway | 0.01456 |
| 8 | expr::hsa04145 Phagosome | 0.01454 |
| 9 | expr::hsa04110 Cell cycle | 0.01449 |
| 10 | expr::hsa05168 Herpes simplex virus 1 infection | 0.01448 |

**Key finding**: All top-ranked pathways in the unified analysis are expression-side (`expr::`). The mutation KEGG pathways rank below the top 30. This is entirely consistent with the gated attention weights in v2_exp13, where the expression modality receives the highest average attention (~0.41), outweighing mutation (~0.28) and clinical (~0.31).

Plots: `shap_results/aggregated/shap_unified_pathway_aggregated.png`, `shap_unified_beeswarm_aggregated.png`, `shap_unified_directional_aggregated.png`

#### Level ⑥ — Clinical Feature Importance (with PERSISTENCE, v2_exp13)

| Rank | Feature | Mean \|SHAP\| | Direction | Type |
|---|---|---|---|---|
| 1 | **pTMB** | 0.1216 | risk-decreasing | Numerical |
| 2 | **purity** | 0.0749 | ~neutral | Numerical |
| 3 | **ploidy** | 0.0597 | risk-decreasing | Numerical |
| 4 | **Diagnosis Age** | 0.0584 | risk-increasing | Numerical |
| 5 | **TMB** | 0.0307 | risk-increasing | Numerical |
| 6 | AJCC N-Stage | 0.0046 | risk-increasing | Categorical (agg.) |
| 7 | AJCC T-Stage | 0.0043 | risk-increasing | Categorical (agg.) |
| 8 | AJCC Stage | 0.0039 | risk-decreasing | Categorical (agg.) |
| 9 | Sex | 0.0033 | risk-increasing | Categorical (agg.) |
| 10 | AJCC M-Stage | 0.0026 | risk-increasing | Categorical (agg.) |

**Key finding**: Tumour-intrinsic quantitative features dominate the clinical branch. pTMB (per-tumour mutational burden, mean |SHAP| = 0.122) is the strongest clinical predictor by a large margin (~1.6× purity, ~2× ploidy), followed by tumour purity and ploidy. Diagnosis Age ranks 4th. AJCC staging features (Stage, T/N/M) show substantially lower importance (~20–50× smaller than pTMB), suggesting the numerical tumour characteristics capture more survival-relevant signal than the categorical staging system in this cohort.

Plots: `shap_results/aggregated/shap_clin_aggregated.png`, `shap_clin_directional_aggregated.png`, `shap_clin_beeswarm_aggregated.png`

> **Interpretation note**: Categorical feature importance (Sex, Stage, T/N/M-Stage) is expressed as the signed L2-norm of the 8-dimensional embedding SHAP values, representing the collective contribution of the learned embedding space rather than individual category-level effects. Numerical features (Age, TMB, pTMB, purity, ploidy) are directly interpretable.

### SHAP Comparison: With vs. Without PERSISTENCE Embedding

Comparing `shap_results/aggregated/` vs `shap_results_no_persistence/aggregated/` enables direct assessment of how the PERSISTENCE mutation feature affects:
- Which genes are ranked as most important in the mutation branch (Level ①)
- Which KEGG pathways dominate the mutation signal (Level ②)
- Whether expression and clinical rankings (Levels ③–⑥) remain stable across the two embedding conditions

---

## Usage

### Step 0: Prepare LLM Embeddings (one-time)

Convert the long-format LLM embedding parquet to NPZ:

```bash
python 00_prepare_embeddings.py \
    --parquet /path/to/gene_embeddings_dim1024_new.parquet \
    --output  data/gene_embeddings_352genes.npz \
    --verify
```

The parquet should have columns: `patient_id | sample_id | gene | prompt | prompt_sha1 | embedding`
Each patient yields a `[352, 1024]` float32 matrix covering 352 cancer driver genes.

### Step 1: Train

```bash
python 03_train_pathway_trimodal_selfattn.py \
    --data       data/LIHC_mutation_clinical_intersection.csv \
    --expression data/TCGA-LIHC_filtered_1000genes_intersection.csv \
    --npz        data/gene_embeddings_352genes.npz \
    --gmt        data/20230205_kegg_hsa.gmt \
    --experiment my_experiment
```

Key hyperparameters:

| Argument | Default | Description |
|---|---|---|
| `--epochs` | 200 | Max training epochs |
| `--folds` | 5 | StratifiedKFold cross-validation |
| `--lr` | 1e-4 | Learning rate |
| `--dropout` | 0.35 | Dropout rate |
| `--weight_decay` | 0.08 | L2 regularization |
| `--fusion_dim` | 128 | Shared encoder output dimension |
| `--attn_heads` | 2 | Pathway self-attention heads |
| `--attn_hidden` | 64 | Ilse gated attention hidden dim (L) |

### Step 2: Evaluate

```bash
python 04_evaluate_results.py \
    --results_dir results/my_experiment \
    --experiment  my_experiment
```

---

## Data

- **Cohort**: TCGA-LIHC (Liver Hepatocellular Carcinoma), ~357 patients
- **Mutation embeddings**: 352 cancer driver genes, each embedded as a 1024-dim vector via LLM (GPT-based)
- **Expression**: Top 1000 most variable genes, RNA-seq FPKM
- **Clinical**: Age, gender, stage, grade, and other clinical covariates
- **Pathway database**: KEGG Human pathways (hsa), February 2023 snapshot
- **Survival outcome**: Overall survival (OS\_time, OS\_event)

---

## Requirements

```
torch
numpy
pandas
lifelines
scikit-learn
matplotlib
shap
openai
```

---

## Key Design Choices

- **LLM mutation embeddings** capture rich biological context (mutation type, gene function, known oncogenic effects) encoded in large language model representations, going beyond simple binary mutation presence/absence.
- **KEGG pathway structure** provides biologically-informed inductive bias, reducing effective input dimensionality while grouping functionally related genes.
- **Self-attention across pathways** models cross-pathway interactions (e.g., crosstalk between PI3K/AKT and MAPK signaling).
- **Ilse Gated Attention Fusion** allows adaptive, sample-specific weighting of the three modalities instead of naive concatenation.
- **Cox PH loss** directly optimizes ranking of patient survival times without requiring discretization.
