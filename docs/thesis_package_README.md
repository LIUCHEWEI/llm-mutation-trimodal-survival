> **Note:** This is the original thesis-package README, kept for its detailed per-file documentation. In this public repo, per-fold SHAP CSVs, per-fold curve plots, model checkpoints, KEGG GMT files and most MSigDB collections were removed; server paths are now read from `$DATA_ROOT`. See the top-level README.

# Thesis Package

Code, datasets and result artifacts for every experiment cited by **《學位論文初稿v6.pdf》**,
bundled so the thesis can be reviewed or reproduced standalone.

> **All files here are copies. Nothing was moved or deleted from the original locations.**
> Traditional-Chinese version: [`README.zh-TW.md`](README.zh-TW.md).
> Full result tables and reproduction commands: root [`../README.md`](../README.md).

---

## Layout

The layout **mirrors the main repository**, so `cd thesis_package/` and the root README's commands
run verbatim (the `sys.path` trick every script uses —
`os.path.join(script_dir, "..", "..", "common")` — resolves correctly here; verified by importing
`pathway_encoders` from `LIHC/scripts/`).

```
thesis_package/
├── common/                    # encoder modules shared by both cancers
├── pathway_db/                # pathway (functional gene set) GMT databases
├── LIHC/{scripts,data,results}
├── LUAD/{scripts,data,results}
└── upstream_stages/{code,results}   # earlier thesis stages whose code lives in other projects
```

**~540 MB** (`LIHC/results` 359 MB, `LUAD/results` 104 MB, `pathway_db` 42 MB, the rest data tables and code).

> The four mutation-embedding NPZ files (~4.9 GB total) are **not shipped in this package**; how they
> are produced is documented instead — see
> [Producing the mutation-embedding NPZ files](#producing-the-mutation-embedding-npz-files-not-shipped).

---

## Runtime Environment

The software and hardware versions actually used in this study.

### Operating system and hardware

| Item | Version / spec |
|---|---|
| Operating system | Ubuntu 22.04.5 LTS (Jammy Jellyfish), kernel Linux 5.15.0-186-generic, x86_64 |
| CPU | Intel Xeon Silver 4310 @ 2.10 GHz, 24 threads |
| Memory | 125 GB |
| GPU | 2 × NVIDIA RTX A6000 (48 GB), 2 × NVIDIA GeForce RTX 3090 (24 GB) |
| NVIDIA driver | 580.173.02 |

> **GPU numbering caveat:** PyTorch orders devices by performance (FASTEST_FIRST), so `--gpu 0` /
> `--gpu 1` are the **A6000s** and `--gpu 2` / `--gpu 3` are the **3090s**. `nvidia-smi` orders by
> PCI bus and therefore reports a **different** numbering (its 0 and 3 are the 3090s). Every
> `cuda:N` in the scripts refers to PyTorch's numbering.

### Language and packages

Environments are managed with Anaconda (conda 4.12.0); two are used:

| Environment | Purpose | Python | Key package versions |
|---|---|---|---|
| **`surv1`** | Trimodal training, modality ablations, evaluation plots | 3.9.21 | torch 2.4.1+cu118 (CUDA 11.8, cuDNN 9.1.0), numpy 1.26.3, pandas 2.2.3, scikit-learn 1.6.1, lifelines 0.30.0, matplotlib 3.9.4, scipy 1.13.1, xgboost 2.1.4 |
| **`llm_emb`** | Vector-aggregator runs (`sa_gated` etc.), SHAP analysis, OpenAI embedding generation | 3.10.19 | torch 2.5.1+cu121 (CUDA 12.1, cuDNN 9.1.0), numpy 2.2.6, pandas 2.3.3, scikit-learn 1.7.2, lifelines 0.30.0, matplotlib 3.10.8, scipy 1.15.3, shap 0.49.1, openai 2.15.0, pyarrow 23.0.1 |

The Gemini embedding comparison was run in a separate `torch_2.6` environment
(Python 3.9.21, google-generativeai 0.8.6).

> `surv1` does not have `shap`, `openai` or `pyarrow` installed, so SHAP analysis, embedding
> generation and the parquet→NPZ conversion must be run under `llm_emb`.

### Code editor

| Tool | Version |
|---|---|
| Visual Studio Code (Remote-SSH; server-side vscode-server) | 1.134.0 (1.127.0 → 1.134.0 over the development period) |
| Cursor (a VS Code derivative, used during part of development) | 3.6.31 (2.4.21 → 3.6.31 over the development period) |

### Web server

**None.** All work runs as command-line batch jobs on the local server; there is no web service,
API endpoint or database server. The only outbound network access is the client-side call to the
OpenAI and Google cloud embedding APIs when generating mutation embeddings.

---

## `common/` — shared encoder modules

| File | Purpose |
|---|---|
| `pathway_encoders.py` | The core of the framework. `build_pathway_masks()` reads a GMT, keeps pathways whose intersection with the input gene list is ≥ `min_mut_genes` (default 15), and builds the sparse gene→pathway mask plus per-pathway member-index matrices. `MutationPathwayEncoder` turns `[B,1000,1024]` LLM mutation embeddings into `[B,128]`; `ExpressionPathwayEncoder` turns `[B,1000]` expression into `[B,128]`; `PathwaySelfAttentionPooling` handles multi-head self-attention *between* pathways plus pooling. |
| `gene_aggregators.py` | Pluggable modules that pool member genes *within* a pathway into a pathway representation — 6 variants: `weighted_mean` (sparse weighted mean, default), `pma`, `sab_mean`, `sab_pma`, `gated`, `sa_gated`, `sab_gated`. Selected via `MutationPathwayEncoder(aggregation=...)`, exposed as `--mut_aggregation`. |

## `pathway_db/` — pathway databases

GMT files passed to training via `--gmt`; this is where the model's biological prior comes from.

| File | Purpose |
|---|---|
| `msigdb/c5.all.v2026.1.Hs.symbols.gmt` | **Used by the main model.** GO (BP/MF/CC) + HPO, 16,283 gene sets; after the ≥15 threshold the mutation branch keeps 1,828 valid pathways. |
| `msigdb/c2.cp.reactome.v2026.1.Hs.symbols.gmt` | Pathway-database comparison arm (Reactome). |
| `msigdb/c2.cgp.*`, `c2.cp.*`, `c6.all.*`, `h.all.*`, `c1/c3/c4/c7/c8.all.*` | Candidate collections swept by the coverage-analysis scripts. |
| `msigdb/c2.cp.kegg_legacy.v2026.1.Hs.entrez.gmt` | KEGG Legacy. **This file uses Entrez IDs**, unlike the symbol-based ones — feeding it directly matches no genes; convert first. |
| `kegg_medicus_2026_converted.gmt` | KEGG Medicus, used by the earlier 352-gene framework. At the 1,000-gene scale no gene set passes the ≥15 threshold. |
| `20230205_kegg_hsa.gmt` | KEGG from an older parent project; kept for provenance only. |

---

## `LIHC/` — primary cohort (liver, 358 patients / 122 events)

### `LIHC/data/`

| File | Purpose |
|---|---|
| `LIHC_mutation_clinical_1000genes.csv` | Master table: 358 patients × (clinical covariates + 1,000 genes × 4 mutation attributes). Clinical columns are 5 categorical (Sex, AJCC Stage/T/N/M) and 5 numerical (Diagnosis Age, TMB, **pTMB**, purity, ploidy), plus the outcome `OS_time` / `OS_event`. |
| `TCGA-LIHC_filtered_1000genes_intersection.csv` | Expression-modality input. RNA-seq `log2(FPKM+1)` for the top-1,000 genes by MAD; standardised fold-wise using training-split statistics. |
| `top1000_mutation_genes.txt` | Mutation-modality gene list, ranked by the number of patients carrying a persistent mutation in that gene. Loaded at module level by the train scripts, and **independent of the expression gene list**. |
| ~~`gene_embeddings_1000genes.npz`~~ (not shipped) | **The main model's mutation embeddings.** OpenAI `text-embedding-3-large` applied to the structured prompt of every (patient, gene) pair — `[358, 1000, 1024]`, keyed by patient_id. |
| ~~`gene_embeddings_1000genes_no_persistence.npz`~~ (not shipped) | Ablation set: regenerated with the PERSISTENCE field stripped from the prompt, to isolate the contribution of persistence semantics. |
| ~~`gene_embeddings_1000genes_gemini.npz`~~ (not shipped) | Comparison set: same prompts, but Gemini `gemini-embedding-001` truncated to 1024 dims, to test how much the embedding model matters. |

> These three NPZ files (1.2–1.3 GB each) are excluded for size; see
> [Producing the mutation-embedding NPZ files](#producing-the-mutation-embedding-npz-files-not-shipped).

### `LIHC/scripts/`

**Data preparation**

| Script | Purpose |
|---|---|
| `01_expand_mutation_features.py` | Scans all LIHC genes, computes each gene's persistent-mutation patient coverage, keeps the top 1,000, and emits the gene list plus the expanded mutation feature table. |
| `02_generate_gene_embeddings.py` | Renders each (patient, gene) mutation state as a structured prompt (PERSISTENCE / CLONALITY / MULTIPLICITY fields), calls the OpenAI embedding API, writes parquet. Needs `OPENAI_API_KEY`. Re-running with the PERSISTENCE field removed produces the no-persistence ablation set. |
| `02b_generate_gene_embeddings_gemini.py` | Same, via the Gemini API, for the embedding-model comparison. Needs `GOOGLE_API_KEY`. |
| `00_prepare_embeddings.py` | Converts the embedding parquet into a patient_id-keyed NPZ (memory-mapped at train time); `--verify` checks row counts and dimensions. |

**Training**

| Script | Purpose |
|---|---|
| `03_train_pathway_trimodal_selfattn.py` | **Main training script.** Defines `ClinicalEncoder`, `IlseGatedAttentionFusion`, `TrimodalCoxModel`, the Cox PH loss and the stratified-CV loop; the three modalities are fused symmetrically by Ilse gated attention. All hyperparameters via argparse. |
| `03_train_cross_attn_fusion.py` | Asymmetric fusion: **expression is the query**, pulling complementary information from the mutation and clinical modalities, with the fused representation still grounded in expression via a residual connection. Also supports `--fusion_mode symmetric` (each modality takes a turn as query). |
| `03_train_stitched_fusion.py` | Staged (frozen-stitch) training. Loads three separately trained unimodal encoders, **freezes them**, and trains only the cross-attention fusion and risk head. Removes inter-modality gradient competition so the mutation representation's contribution can be observed without suppression. |
| `03_train_stitched_gated_fusion.py` | Same, but with a gated-attention fusion head, to confirm the effect is not specific to one fusion design. |
| `ablation_train_unimodal.py` | Single-modality training (`--modality mut/expr/clin`). Doubles as stage 1 of the stitched pipeline (producing the encoders to freeze) and as the workhorse for probing the mutation modality's ceiling. `--fold_subset` splits the 5 folds across multiple GPUs. |
| `ablation_train_bimodal.py` | Two-modality training (Expr+Clin / Expr+Mut / Mut+Clin) to test whether the trimodal design is actually necessary. |
| `run_sa_gated_dropout.sh` | Driver: runs the `sa_gated` mutation-only 5-fold CV split across two GPUs (folds 1-3 / 4-5), then merges and evaluates automatically. Used for the regularisation sweep. |
| `merge_fold_parts.py` | Merges the per-GPU part JSONs from `--fold_subset` runs back into a standard `{exp}_results.json` and redraws the summary plot. |

**Evaluation and interpretability**

| Script | Purpose |
|---|---|
| `04_evaluate_results.py` | Reads a training results JSON and produces 4 PDFs (CV summary, C-index curves, loss curves, gate statistics) plus bootstrap confidence intervals. |
| `shap_analysis.py` | Full SHAP for the gated model: modality level, clinical feature level, and gene/pathway level for both expression and mutation — computed per fold, then aggregated. |
| `shap_analysis_cross_attn.py` | Same for the cross-attention model, used to check that the contribution pattern is not an artifact of one fusion architecture. |
| `shap_analysis_stitched.py` | Internal-level SHAP (clinical / expression / mutation, gene and pathway) for the staged frozen-stitch model. |
| `shap_modality_stitched.py`, `shap_modality_stitched_gated.py` | Modality-level attribution shares only for the staged models — much faster than the full analysis. |

**Supporting analyses**

| Script | Purpose |
|---|---|
| `pathway_gene_coverage_panel_t35.py` | Under the criteria "universe = the 1,000 input genes, intersection ≥ 15, raw symbol matching", compares how many valid gene sets each candidate database retains and how many input genes it covers — the basis for choosing the main model's pathway prior. |
| `pathway_gene_coverage_stats.py` | The broader version: no intersection threshold, three gene universes (all protein-coding / non-synonymously mutated / persistently mutated) × every MSigDB collection, reporting membership distributions and greedy set-cover saturation. Confirms the database differences come from annotation breadth rather than from the threshold. |
| `pathway_coverage_analysis.py` | For C5, how many pathways are needed to cover X% of the persistently mutated genes (greedy set cover). |
| `plot_top50_persistent_coverage.py` | Bar chart of the top-50 genes' persistent-mutation patient coverage, illustrating the gene-selection criterion and its long tail. |

### `LIHC/results/`

Each directory holds `logs/` (JSON + training log) and `figures/` (PDFs); SHAP directories hold
`fold_1..5/` and `aggregated/`.

| Directory | Contents |
|---|---|
| `c5all_cos_v14/` | **Gated-attention main model** (C-index 0.7308). Its `ablation/` subdir holds the modality ablations (3 unimodal + 3 bimodal) and the persistence-semantics ablation. |
| `cross_attn_expr_query_h4/` | Cross-attention main model (0.7337; expression-as-query, 4 heads). |
| `c5all_cos_v14_gemini/` | Identical config with Gemini embeddings (0.7111). |
| `trimodal_reactome_1000g_v1/` | Reactome pathway prior instead of C5 (0.6993); the same directory also holds the early `c5all_cos_v2..v14` hyperparameter-search logs. |
| `sa_gated_dropout_tuning/` | Mutation-only regularisation sweep (`do0.0` / `do0.0_ln` / `do0.05` / `do0.05_ln` / `do0.1`), the evidence that the ~0.64 ceiling comes from signal sparsity rather than model capacity. |
| `stitched_gated_do0ln_c5all/`, `stitched_B_do0ln_c5all/` | Staged frozen-stitch runs (gated 0.6950 / cross-attention 0.7069) with their modality- and internal-level SHAP. |
| `shap_results/`, `shap_results_cross_attn/`, `shap_results_joint/` | SHAP output for the end-to-end models (gated / cross-attention / unified gene+pathway view). |
| `pathway_gene_coverage/`, `pathway_coverage_analysis/`, `gene_coverage/` | Reports, CSVs and figures from the three supporting-analysis scripts above. |
| `SUMMARY.md` | Summary of the modality-balance probes (change the aggregator / change the training scheme / change the fusion layer): none of the three moved the mutation modality's fused-layer contribution. |

---

## `LUAD/` — cross-cancer extension (lung adeno, 481 patients / 169 events)

### `LUAD/data/`

| File | Purpose |
|---|---|
| `LUAD_mutation_clinical_1000genes.csv` | Master table; same column semantics as the LIHC version. |
| `LUAD_expression_1000genes_intersection.csv` | Expression input, likewise the top-1,000 genes by MAD. |
| `top1000_mutation_genes_luad.txt` | LUAD's mutation gene list — **different from LIHC's**, re-derived from LUAD's own persistent-mutation coverage. |
| `luad_expression_top1000_genes.txt`, `luad_expression_all_mad.csv` | Provenance of the expression gene selection: per-gene MAD values and the resulting list. |
| `LUAD_patient_pTMB.csv` | Per-patient TMB / pTMB / persistent-mutation class counts, produced by the pTMB pipeline and merged into the master table. |
| ~~`gene_embeddings_luad.npz`~~ (not shipped) | LUAD mutation LLM embeddings, `[481, 1000, 1024]`. Excluded for size (1.1 GB); see [Producing the mutation-embedding NPZ files](#producing-the-mutation-embedding-npz-files-not-shipped). |

### `LUAD/scripts/`

| Script | Purpose |
|---|---|
| `build_luad_mutation_clinical.py` | Assembles the LUAD master table from MC3 mutation annotations, cBioPortal clinical data and the pTMB table, then takes the trimodal patient intersection. |
| `build_luad_expression.py` | Computes per-gene MAD from the raw STAR FPKM matrix, selects the top 1,000 most variable genes, writes the expression CSV. |
| `02_generate_gene_embeddings_luad.py` | LUAD mutation embedding generation (same prompt format and model as LIHC). |
| `00_prepare_embeddings.py` | parquet → NPZ, same as the LIHC version. |
| `03_train_pathway_trimodal_selfattn.py`, `03_train_cross_attn_fusion.py` | The same train scripts as LIHC, differing only in the default gene list. LUAD is retrained on its own data — **no LIHC weights are transferred**. |
| `04_evaluate_results.py` | Evaluation and plotting, same as the LIHC version. |
| `shap_analysis_luad_crossattn.py` | Full SHAP for LUAD. |
| `shap_modality_cross_attn.py` | Modality-level attribution shares only. |

### `LUAD/results/`

| Directory | Contents |
|---|---|
| `luad_crossattn_seed7/` | 5-fold **gated-attention** results (0.6897). ⚠️ The name says `crossattn` but the contents are gated — its results JSON records `fusion_type = trimodal_selfatt_ilse_gated_attn`. Left unrenamed to preserve provenance. |
| `luad_expr_query_wm_bs16/` | 5-fold **cross-attention** results (0.6888), including its modality-level SHAP. |
| `shap_results_luad_crossattn_seed7/` | Full SHAP output for the gated model above. |

---

## `upstream_stages/` — earlier stages whose code lives elsewhere

The thesis's earlier chapters were done in separate project folders; their code and lightweight
results are copied here.

| Subdirectory | Purpose | Original location |
|---|---|---|
| `ptmb_pipeline/` | **pTMB (persistent tumour mutational burden) computation.** From MC3 MAF + ABSOLUTE copy-number/purity it derives each mutation's VAF, multiplicity and clonality, classifies them into only-copy / multi-copy persistent vs loss-prone, and sums to pTMB. `compute_pTMB_strategyMin.py` is the setting finally adopted (strategy Min + Clopper-Pearson exact binomial interval + all non-synonymous mutations); `compute_pTMB_strategy{A,B}*`, `comprehensive_strategy_eval.py`, `compare_missense_vs_all.py` and `plot_correlation_*.py` are the tools used to choose that setting and cross-check it against published reference values. | `$DATA_ROOT/pTMB_pipeline/` |
| `preliminary_ml/` | **Preliminary classical-ML exploration.** `XGBoost_survival.py` (Cox objective + Optuna tuning) and `MLP_DeepSurv.py` (staged MLP survival network) taking clinical covariates plus mutation-derived features, used to confirm that persistence-related features carry prognostic signal before investing in a deep framework. | `$DATA_ROOT/Thesis/chapter4_assets/` |
| `pubmedbert_bimodal/` | **Early encoder-style language-model exploration.** PubMedBERT encodes natural-language gene descriptions into vectors, fused with clinical features by gated attention, comparing "gene numerics vs text embeddings vs both". This route failed to beat the clinical baseline — the reason for switching to generative-LLM embeddings. | `$DATA_ROOT/gene_embeddings_survival/` |
| `trimodal_352gene_kegg/` | **352-gene KEGG Medicus proof of concept.** The predecessor of this framework: smaller gene panel and pathway prior, with a complete uni-/bi-/trimodal ablation. It established that the pathway-structured trimodal architecture works, before scaling to 1,000 genes + MSigDB C5. | `$DATA_ROOT/trimodel_self_attn_pathway_emb_gatedattn/` |

Each subdirectory's `results/` holds the corresponding stage's artifacts (JSON / CSV / PDF / docx).

---

## Producing the mutation-embedding NPZ files (not shipped)

The four NPZ files total ~4.9 GB — over 90% of the package — and are **intermediate artefacts fully
rebuildable from the scripts and data tables already inside this package**, so they are excluded.
All the code that produced them is retained here; only the outputs are missing.

### The files and where the originals live

| File | Shape | Size | Embedding model | Original location |
|---|---|---|---|---|
| `LIHC/data/gene_embeddings_1000genes.npz` | `[358, 1000, 1024]` | 1.2 GB | OpenAI `text-embedding-3-large` | `../LIHC/data/` |
| `LIHC/data/gene_embeddings_1000genes_no_persistence.npz` | `[358, 1000, 1024]` | 1.2 GB | same, PERSISTENCE stripped from prompt | `../LIHC/data/` |
| `LIHC/data/gene_embeddings_1000genes_gemini.npz` | `[358, 1000, 1024]` | 1.3 GB | Google `gemini-embedding-001` | `../LIHC/data/` |
| `LUAD/data/gene_embeddings_luad.npz` | `[481, 1000, 1024]` | 1.1 GB | OpenAI `text-embedding-3-large` | `../LUAD/data/` |

"Original location" is the parent project ``, where all four
files remain intact — **copy them back into the matching `data/` directory when needed**; no API call
is required.

### The pipeline (two steps)

```
master CSV ──(02_*)──► long-format parquet ──(00_prepare_embeddings.py)──► NPZ
 one row per patient    one row per (patient, gene)     one key per patient_id
                        + prompt + embedding            value = [1000, 1024] float32
```

**Step 1 — call the embedding API, write parquet** (needs an API key; incurs cost)

| Target NPZ | Script | Env var |
|---|---|---|
| LIHC main | `LIHC/scripts/02_generate_gene_embeddings.py` | `OPENAI_API_KEY` |
| LIHC Gemini comparison | `LIHC/scripts/02b_generate_gene_embeddings_gemini.py` | `GOOGLE_API_KEY` |
| LUAD | `LUAD/scripts/02_generate_gene_embeddings_luad.py` | `OPENAI_API_KEY` |

These three scripts have **no argparse** — paths and model settings are constants at the top of the file:

```python
# LIHC/scripts/02_generate_gene_embeddings.py
CSV_PATH    = "../data/LIHC_mutation_clinical_1000genes.csv"
OUT_PARQUET = "../data/gene_embeddings_1000genes_raw.parquet"
MODEL       = "text-embedding-3-large"
DIMENSIONS  = 1024      # native 3072, reduced to 1024
BATCH_SIZE  = 50
```

Run them with no arguments, e.g. `python LIHC/scripts/02_generate_gene_embeddings.py`.

For every (patient, gene) cell, `build_prompt()` renders a structured prompt:

```
CANCER=LIHC | GENE=TP53 | PERSISTENCE=<persistent|lost|none|unknown> |
CLONALITY=<clonal|not_clonal|unknown> | MULT_PRESENT=<yes|no> | MULT_LOG1P_BIN=<bin>
```

Identical prompts are embedded once (deduplicated by `prompt_sha1`), then expanded back into the
long (patient, gene) table and written to parquet.

- **No-persistence ablation set**: delete the `PERSISTENCE={...} | ` line from `build_prompt()`, point
  `OUT_PARQUET` at `gene_embeddings_1000genes_no_persistence_raw.parquet`, rerun the same script.
- **Gemini set**: `02b` is already a standalone script — model `gemini-embedding-001`,
  `output_dimensionality=1024` (matched to the OpenAI version for a fair comparison), identical prompts.
- **LUAD**: its `CSV_PATH` points at `LUAD_mutation_clinical_intersection.csv`, an intermediate table
  **not shipped here** (this package carries only the final `LUAD_mutation_clinical_1000genes.csv`).
  Fetch it from `../LUAD/data/`, or repoint the constant at the master table included here.

**Step 2 — parquet → NPZ** (no API, a few minutes)

```bash
# LIHC main
python LIHC/scripts/00_prepare_embeddings.py \
    --parquet LIHC/data/gene_embeddings_1000genes_raw.parquet \
    --output  LIHC/data/gene_embeddings_1000genes.npz --verify

# LIHC no-persistence ablation
python LIHC/scripts/00_prepare_embeddings.py \
    --parquet LIHC/data/gene_embeddings_1000genes_no_persistence_raw.parquet \
    --output  LIHC/data/gene_embeddings_1000genes_no_persistence.npz --verify

# LIHC Gemini comparison
python LIHC/scripts/00_prepare_embeddings.py \
    --parquet LIHC/data/gene_embeddings_1000genes_gemini_raw.parquet \
    --output  LIHC/data/gene_embeddings_1000genes_gemini.npz --verify

# LUAD
python LUAD/scripts/00_prepare_embeddings.py \
    --parquet LUAD/data/gene_embeddings_luad_raw.parquet \
    --output  LUAD/data/gene_embeddings_luad.npz --verify
```

`00_prepare_embeddings.py` takes the gene order from the matching `top1000_mutation_genes*.txt`,
stacks each patient into a `[1000, 1024]` float32 matrix and stores it keyed by patient_id;
`--verify` checks patient count, gene count and dimensionality. It needs `pyarrow`, so it **must run
under `llm_emb`**.

The intermediate `*_raw.parquet` files (~8 GB total) are likewise excluded and remain in the parent
project under `../{LIHC,LUAD}/data/`.

### Reproducibility note

Step 2 is deterministic: **the same parquet always yields a bit-identical NPZ.** Step 1 depends on an
external cloud API whose model versions are controlled by the vendor and may change or be retired, so
a rerun is not guaranteed to reproduce the exact vectors used in the thesis. To reproduce the reported
numbers exactly, copy the existing NPZ (or parquet) from the "original location" above rather than
re-calling the API.

---

## Deliberately excluded

| Excluded | Why | Original location |
|---|---|---|
| Per-fold checkpoints `*.pt` | 76–448 MB per experiment; not needed to retrain | `../{LIHC,LUAD}/results/{exp}/models/` |
| The four mutation-embedding `*.npz` (~4.9 GB) | 90% of the package size; fully rebuildable from the scripts here — see the section above | `../{LIHC,LUAD}/data/` |
| Raw `*_raw.parquet` embeddings (~8 GB) | Upstream intermediate of the NPZ | `../{LIHC,LUAD}/data/` |
| MC3 MAF, ABSOLUTE CN/purity tables | Large public TCGA files | `$DATA_ROOT/mc3/`, `$DATA_ROOT/pTMB_pipeline/` |
| `TCGA-LUAD.star_fpkm.tsv` (419 MB raw expression matrix) | Already condensed into the top-1000 CSV | `../LUAD/data/` |

So this package can retrain from scratch **once the mutation-embedding NPZ files are restored**
(copied from the parent project or rebuilt per the section above); separately, **any SHAP script
needs either a retrain or the matching `models/*.pt` copied back first**.

---

## Before you run anything

- **Environments**: versions are listed under *Runtime Environment* above. Training runs in `surv1`; SHAP, embedding generation and vector-aggregator runs in `llm_emb`. Vector aggregators (`sa_gated` etc.) need `--batch_size 4` to avoid a fused-MHA int32 illegal access.
- **Legacy checkpoints**: weights trained before the aggregator refactor (`c5all_cos_v14`, `cross_attn_expr_query_h4`) use different key names — call `MutationPathwayEncoder.remap_legacy_state_dict(sd, prefix='mut_encoder.')` before `load_state_dict`. The SHAP scripts have not been auto-migrated.
- **Text vs as-run setting**: §3.6.3 / Table 3-6 describe the main model's aggregation as `sa_gated`, but the runs behind Tables 4-6 (0.7308) and 4-7 (0.7337) predate the aggregator refactor and actually used `weighted_mean`; the only `sa_gated` result in the thesis is the mutation-only model (0.6385). Worth keeping in mind when revising the text.
