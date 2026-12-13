"""
Build LUAD_expression_1000genes.csv

Replicates the LIHC expression pipeline (gene_selection.py + intersect_samples.py):
  1. Load TCGA-LUAD.star_fpkm.tsv (genes × samples, Ensembl IDs)
  2. Convert Ensembl ID → Gene Symbol via gencode.v36 probemap; transpose to samples × genes
  3. Filter genes: FPKM ∩ STRING network ∩ MSigDB Hallmark (same as LIHC)
  4. Calculate MAD; select top-1000 highest-MAD genes
  5. Intersect samples with LUAD clinical patients; save

Outputs:
  LUAD/data/LUAD_expression_1000genes.csv   (samples × 1000 genes, original log2 values)
  LUAD/data/luad_expression_top1000_genes.txt
  LUAD/data/luad_expression_all_mad.csv
"""

import pandas as pd
import numpy as np
from pathlib import Path

import os as _os  # portable paths (added for public release)
REPO_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))
DATA_ROOT = _os.environ.get("DATA_ROOT", "external_data")  # raw TCGA / intermediate files not shipped in this repo

# ── Paths ───────────────────────────────────────────────────────────────────
LUAD_BASE  = f"{REPO_ROOT}/LUAD/data"
TXT_BASE   = f"{DATA_ROOT}/TxT_project/TxT/data"

FPKM_FILE    = f"{LUAD_BASE}/TCGA-LUAD.star_fpkm.tsv"
PROBEMAP     = f"{TXT_BASE}/gencode.v36.annotation.gtf.gene.probemap"
NETWORK_FILE = f"{TXT_BASE}/network.csv"
GMT_FILE     = f"{TXT_BASE}/h.all.v2025.1.Hs.symbols.gmt"
CLINICAL_CSV = f"{LUAD_BASE}/LUAD_mutation_clinical_1000genes.csv"

OUTPUT_CSV   = f"{LUAD_BASE}/LUAD_expression_1000genes.csv"
GENE_TXT     = f"{LUAD_BASE}/luad_expression_top1000_genes.txt"
MAD_CSV      = f"{LUAD_BASE}/luad_expression_all_mad.csv"

N_GENES = 1000

# ── Step 1: Load FPKM, convert IDs, transpose ───────────────────────────────
print("=" * 70)
print("[1/6] Loading FPKM and converting Ensembl → Gene Symbol ...")
print("=" * 70)

fpkm_raw = pd.read_csv(FPKM_FILE, sep="\t", index_col=0)
print(f"  Raw shape (genes × samples): {fpkm_raw.shape}")

# Load probemap: Ensembl ID (with version) → Gene Symbol
probemap = pd.read_csv(PROBEMAP, sep="\t")
probemap["id_clean"] = probemap["id"].str.split(".").str[0]
id_to_symbol = dict(zip(probemap["id_clean"], probemap["gene"]))
print(f"  Probemap entries: {len(id_to_symbol)}")

# Strip version from Ensembl IDs, map to symbols
fpkm_raw.index = fpkm_raw.index.str.split(".").str[0]
fpkm_raw.index = fpkm_raw.index.map(id_to_symbol)

# Drop unmapped (NaN index)
fpkm_mapped = fpkm_raw[fpkm_raw.index.notnull()].copy()
print(f"  Successfully mapped genes: {fpkm_mapped.shape[0]}")

# Merge duplicate gene symbols (mean)
fpkm_merged = fpkm_mapped.groupby(fpkm_mapped.index).mean()
print(f"  After merging duplicates: {fpkm_merged.shape[0]} genes")

# Transpose → samples × genes
fpkm_df = fpkm_merged.T
fpkm_df.index.name = "Sample"
print(f"  Transposed shape (samples × genes): {fpkm_df.shape}")

# ── Step 2: Check value scale (matches gene_selection.py logic) ─────────────
print("\n[2/6] Checking value scale ...")
max_val    = fpkm_df.values.max()
min_val    = fpkm_df.values.min()
median_val = float(np.median(fpkm_df.values))
print(f"  Min: {min_val:.4f},  Median: {median_val:.4f},  Max: {max_val:.4f}")

if max_val > 50:
    print("  → Raw FPKM detected → applying log2(x + 1)")
    fpkm_transformed = np.log2(fpkm_df + 1)
else:
    print("  → Values already log-transformed → using as-is for MAD")
    fpkm_transformed = fpkm_df.copy()

# ── Step 3: Load STRING network genes ───────────────────────────────────────
print("\n[3/6] Loading STRING network ...")
net = pd.read_csv(NETWORK_FILE)
network_genes = set(net.iloc[:, 0].unique()) | set(net.iloc[:, 1].unique())
print(f"  STRING network genes: {len(network_genes)}")

# ── Step 4: Load MSigDB Hallmark genes ──────────────────────────────────────
print("\n[4/6] Loading MSigDB Hallmark gene sets ...")
hallmark_genes = set()
with open(GMT_FILE) as fh:
    for line in fh:
        parts = line.strip().split("\t")
        hallmark_genes.update(parts[2:])
print(f"  Hallmark genes: {len(hallmark_genes)}")

# ── Step 5: Three-way intersection & MAD selection ──────────────────────────
print("\n[5/6] Gene filtering and MAD selection ...")
all_genes   = set(fpkm_df.columns)
in_network  = all_genes & network_genes
filtered    = in_network & hallmark_genes
print(f"  FPKM genes:              {len(all_genes):,}")
print(f"  FPKM ∩ STRING:           {len(in_network):,}")
print(f"  FPKM ∩ STRING ∩ Hallmark:{len(filtered):,}")

if len(filtered) < N_GENES:
    print(f"  ⚠  Only {len(filtered)} genes after filter — using all")
    N_GENES = len(filtered)

# Calculate MAD on filtered, transformed values
fpkm_filt = fpkm_transformed[list(filtered)]
mad_values = fpkm_filt.apply(lambda col: np.median(np.abs(col - np.median(col))))
mad_df = pd.DataFrame({"MAD": mad_values}).sort_values("MAD", ascending=False)

print(f"  MAD stats:")
print(f"    min={mad_df['MAD'].min():.6f}  "
      f"median={mad_df['MAD'].median():.6f}  "
      f"max={mad_df['MAD'].max():.6f}")

selected_genes = mad_df.head(N_GENES).index.tolist()
print(f"  Selected top-{N_GENES} genes by MAD (threshold ≥ {mad_df.iloc[N_GENES-1]['MAD']:.6f})")
print(f"\n  Top-10 high-MAD genes:")
for i, g in enumerate(selected_genes[:10]):
    print(f"    {i+1:2d}. {g:15s}  MAD = {mad_df.loc[g, 'MAD']:.6f}")

# ── Step 6: Sample intersection & save ──────────────────────────────────────
print("\n[6/6] Sample intersection with clinical data ...")
clin = pd.read_csv(CLINICAL_CSV, usecols=["Patient ID"], dtype=str)
clin_patients = set(clin["Patient ID"].str[:12].unique())
print(f"  Clinical patients: {len(clin_patients)}")

# Normalise sample IDs: TCGA-XX-XXXX-01A → TCGA-XX-XXXX (first 12 chars)
expr_out = fpkm_df[selected_genes].copy()
expr_out.index = expr_out.index.str[:12]

# Average duplicates (same patient, multiple samples)
if expr_out.index.duplicated().any():
    dup = expr_out.index.value_counts()
    dup = dup[dup > 1]
    print(f"  ⚠  {len(dup)} patients with multiple samples → taking mean")
    expr_out = expr_out.groupby(level=0).mean()

before = len(expr_out)
expr_out = expr_out[expr_out.index.isin(clin_patients)]
print(f"  Expression samples before intersect: {before}")
print(f"  Expression samples after intersect:  {len(expr_out)}")

# Save
expr_out.index.name = "Sample"
expr_out.to_csv(OUTPUT_CSV)

# Save gene list and MAD table
with open(GENE_TXT, "w") as f:
    f.write("\n".join(selected_genes))
mad_df.to_csv(MAD_CSV)

print("\n" + "=" * 70)
print("Done.")
print("=" * 70)
print(f"  Expression CSV  : {OUTPUT_CSV}")
print(f"  Gene list       : {GENE_TXT}")
print(f"  MAD table       : {MAD_CSV}")
import os
print(f"  File size       : {os.path.getsize(OUTPUT_CSV)/1024/1024:.1f} MB")
print(f"  Final shape     : {expr_out.shape[0]} samples × {expr_out.shape[1]} genes")
