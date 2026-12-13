"""
Step 1: Expand mutation features from 352 to top-1000 genes.

Reads mutations_classified.csv, selects top-1000 genes by persistent mutation
patient coverage in LIHC, and creates an updated clinical CSV with:
  - All original clinical columns
  - Per-gene features for 1000 genes: _persistent, _non_persistent, _clonal, _multiplicity
"""

import pandas as pd
import numpy as np

import os as _os  # portable paths (added for public release)
REPO_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))
DATA_ROOT = _os.environ.get("DATA_ROOT", "external_data")  # raw TCGA / intermediate files not shipped in this repo

# ── Paths ──
MUTATIONS_PATH = f"{DATA_ROOT}/mutations_classified.csv"
CLINICAL_PATH = (
    f"{REPO_ROOT}/LIHC/data/"
    "LIHC_mutation_clinical_intersection.csv"
)
OUTPUT_PATH = (
    f"{REPO_ROOT}/LIHC/data/"
    "LIHC_mutation_clinical_1000genes.csv"
)
GENE_LIST_OUTPUT = (
    f"{REPO_ROOT}/LIHC/data/"
    "top1000_mutation_genes.txt"
)

# ── Load data ──
print("Loading mutations_classified.csv ...")
mutations = pd.read_csv(MUTATIONS_PATH)
mutations.columns = mutations.columns.str.strip('"')
for col in ["standard_id", "Hugo_Symbol", "Tumor_Sample_Barcode", "mutation_category"]:
    if col in mutations.columns:
        mutations[col] = mutations[col].astype(str).str.strip('"')

clinical = pd.read_csv(CLINICAL_PATH)
lihc_patients = set(clinical["Patient ID"].unique())

print(f"LIHC patients: {len(lihc_patients)}")

# ── Filter to LIHC ──
mut_lihc = mutations[mutations["standard_id"].isin(lihc_patients)].copy()
print(f"LIHC mutations: {len(mut_lihc)}")

# ── Rank genes by persistent mutation patient coverage ──
pers = mut_lihc[mut_lihc["is_persistent"] == True].drop_duplicates(
    subset=["standard_id", "Hugo_Symbol"]
)
gene_rank = (
    pers.groupby("Hugo_Symbol")["standard_id"]
    .nunique()
    .sort_values(ascending=False)
)
top1000_genes = gene_rank.head(1000).index.tolist()
print(f"Top-1000 genes selected (by persistent patient coverage)")
print(f"  #1: {top1000_genes[0]} ({gene_rank.iloc[0]} patients)")
print(f"  #1000: {top1000_genes[-1]} ({gene_rank.iloc[999]} patients)")

# Save gene list
with open(GENE_LIST_OUTPUT, "w") as f:
    for g in top1000_genes:
        f.write(g + "\n")
print(f"Gene list saved to: {GENE_LIST_OUTPUT}")

# ── Extract per-gene features for each patient ──
# For each (patient, gene) pair, we need:
#   - persistent: 1 if gene has any persistent mutation, 0 otherwise
#   - non_persistent: 1 if gene has any non-persistent mutation, 0 otherwise
#   - clonal: 1 if gene has any clonal mutation, 0 otherwise
#   - multiplicity: max multiplicity across mutations in that gene

print("\nExtracting per-gene features for 1000 genes ...")

# Filter to top-1000 genes
mut_top1000 = mut_lihc[mut_lihc["Hugo_Symbol"].isin(set(top1000_genes))].copy()
print(f"Mutations in top-1000 genes: {len(mut_top1000)}")

# Aggregate per (patient, gene)
def agg_gene_features(group):
    return pd.Series({
        "persistent": int(group["is_persistent"].any()),
        "non_persistent": int((~group["is_persistent"]).any()),
        "clonal": int(group["is_clonal"].any()) if "is_clonal" in group.columns else 0,
        "multiplicity": group["multiplicity"].max() if "multiplicity" in group.columns else 0,
    })

gene_features = (
    mut_top1000.groupby(["standard_id", "Hugo_Symbol"])
    .apply(agg_gene_features)
    .reset_index()
)
print(f"Gene-feature pairs: {len(gene_features)}")

# ── Pivot to wide format ──
print("Pivoting to wide format ...")

# Create separate pivots for each feature
feature_dfs = []
for feat in ["persistent", "non_persistent", "clonal", "multiplicity"]:
    pivot = gene_features.pivot_table(
        index="standard_id",
        columns="Hugo_Symbol",
        values=feat,
        fill_value=0,
    )
    # Ensure all 1000 genes are present
    for g in top1000_genes:
        if g not in pivot.columns:
            pivot[g] = 0
    pivot = pivot[top1000_genes]  # enforce order
    # Rename columns
    pivot.columns = [f"{g}_{feat}" for g in top1000_genes]
    feature_dfs.append(pivot)

wide_features = pd.concat(feature_dfs, axis=1)
wide_features = wide_features.reset_index().rename(columns={"standard_id": "Patient ID"})

print(f"Wide feature matrix: {wide_features.shape[0]} patients × {wide_features.shape[1]-1} features")

# ── Remove old gene-specific columns from clinical ──
# Identify existing mutation columns (persistent, non_persistent, clonal, multiplicity)
old_mut_cols = []
for col in clinical.columns:
    for suffix in ["_persistent", "_non_persistent", "_clonal", "_multiplicity"]:
        if col.endswith(suffix):
            # Check if it's a gene column (not OS_event etc.)
            gene_name = col[:col.rfind(suffix)]
            if gene_name and gene_name[0].isupper():
                old_mut_cols.append(col)
                break

clinical_base = clinical.drop(columns=old_mut_cols, errors="ignore")
print(f"Clinical base columns (after removing old gene features): {clinical_base.shape[1]}")

# ── Merge ──
result = clinical_base.merge(wide_features, on="Patient ID", how="left")

# Fill NaN (patients with no mutations in top-1000)
gene_cols = [c for c in result.columns if any(c.endswith(f"_{feat}") for feat in
             ["persistent", "non_persistent", "clonal", "multiplicity"])
             and c.split("_")[0][0].isupper()]
result[wide_features.columns[1:]] = result[wide_features.columns[1:]].fillna(0)

# Convert to int where appropriate
for feat in ["persistent", "non_persistent", "clonal"]:
    cols = [f"{g}_{feat}" for g in top1000_genes]
    result[cols] = result[cols].astype(int)

print(f"\nFinal dataset: {result.shape[0]} patients × {result.shape[1]} columns")
print(f"  Clinical columns: {clinical_base.shape[1]}")
print(f"  Gene feature columns: {len(top1000_genes) * 4}")

# ── Validate ──
# Check a known gene (TP53)
tp53_pers = result["TP53_persistent"].sum()
print(f"\nValidation:")
print(f"  TP53 persistent count: {tp53_pers} (expected ~97)")
print(f"  CTNNB1 persistent count: {result['CTNNB1_persistent'].sum()} (expected ~27)")
print(f"  TTN persistent count: {result['TTN_persistent'].sum()} (expected ~31)")

# ── Save ──
result.to_csv(OUTPUT_PATH, index=False)
print(f"\nSaved to: {OUTPUT_PATH}")
print(f"File size: {result.memory_usage(deep=True).sum() / 1024 / 1024:.1f} MB (in memory)")
