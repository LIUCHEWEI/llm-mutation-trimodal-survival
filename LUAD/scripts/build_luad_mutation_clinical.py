"""
Build LUAD_mutation_clinical_1000genes.csv

Replicates the LIHC pipeline (01_expand_mutation_features.py + pre-processing steps):
  1. Load LUAD clinical TSV → derive OS/DFS survival fields
  2. Merge purity / ploidy / pTMB / TMB from LUAD_patient_pTMB.csv
  3. Intersect with patients that have mutation data
  4. Select top-1000 LUAD genes by persistent-mutation patient coverage
  5. Build wide mutation feature matrix (persistent / non_persistent / clonal / multiplicity)
  6. Merge & save

Outputs:
  LUAD/data/LUAD_mutation_clinical_1000genes.csv
  LUAD/data/top1000_mutation_genes_luad.txt
"""

import pandas as pd
import numpy as np

import os as _os  # portable paths (added for public release)
REPO_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))

BASE   = f"{REPO_ROOT}/LUAD/data"
MUT_PATH     = f"{BASE}/LUAD_mutations_annotated.csv"
PTMB_PATH    = f"{BASE}/LUAD_patient_pTMB.csv"
CLIN_PATH    = f"{BASE}/luad_tcga_gdc_clinical_data.tsv"
OUTPUT_CSV   = f"{BASE}/LUAD_mutation_clinical_1000genes.csv"
GENE_LIST_OUT = f"{BASE}/top1000_mutation_genes_luad.txt"

# ── 1. Load & clean clinical data ───────────────────────────────────────────
print("[1] Loading clinical data ...")
clin = pd.read_csv(CLIN_PATH, sep="\t")
print(f"  Clinical rows: {len(clin)}, patients: {clin['Patient ID'].nunique()}")

# Deduplicate: keep one row per Patient ID (take first / primary tumour sample)
clin = clin.sort_values("Sample ID")
clin = clin.drop_duplicates(subset="Patient ID", keep="first").reset_index(drop=True)
print(f"  After dedup: {len(clin)} patients")

# ── Derive survival fields ───────────────────────────────────────────────────
# OS_event: 1 = deceased, 0 = living
clin["OS_event"]  = (clin["Overall Survival Status"] == "1:DECEASED").astype(int)
clin["OS_time"]   = clin["Overall Survival (Months)"]

# DFS: only patients with known disease-free status
dfs_map = {"0:DiseaseFree": 0, "1:Recurred/Progressed": 1}
clin["DFS_event"] = clin["Disease Free Status"].map(dfs_map)
clin["DFS_time"]  = clin["Disease Free (Months)"]

# Has_Death_Year: 1 if a known death date exists
clin["Has_Death_Year"] = (
    clin["Death from Initial Pathologic Diagnosis Date"].notna()
).astype(int)

# Recode Patient's Vital Status to numeric (matches LIHC encoding: 0=Alive, 1=Dead)
vital_map = {"Alive": 0.0, "Dead": 1.0}
clin["Patient's Vital Status"] = clin["Patient's Vital Status"].map(vital_map)

# ── 2. Merge purity / ploidy / pTMB / TMB ───────────────────────────────────
print("\n[2] Merging pTMB / purity ...")
ptmb = pd.read_csv(PTMB_PATH)
ptmb = ptmb.rename(columns={"genome_doublings": "Genome_doublings"})
ptmb_cols = ["patient_id", "purity", "ploidy", "TMB", "pTMB"]
clin = clin.merge(
    ptmb[ptmb_cols].rename(columns={"patient_id": "Patient ID"}),
    on="Patient ID",
    how="left",
)
# dipLogR not available for LUAD → fill with NaN to keep schema consistent
clin["dipLogR"] = np.nan

n_has_ptmb = clin["pTMB"].notna().sum()
print(f"  Patients with pTMB data: {n_has_ptmb} / {len(clin)}")

# ── 3. Load mutations & intersect patients ───────────────────────────────────
print("\n[3] Loading mutations ...")
muts = pd.read_csv(MUT_PATH)
print(f"  Total mutations: {len(muts)}")
print(f"  Unique patients in mutations: {muts['patient_id'].nunique()}")

mut_patients = set(muts["patient_id"].astype(str))
clin_with_mut = clin[clin["Patient ID"].astype(str).isin(mut_patients)].reset_index(drop=True)
print(f"  Clinical patients with mutation data: {len(clin_with_mut)}")

# ── 4. Select top-1000 genes by persistent-mutation patient coverage ─────────
print("\n[4] Ranking genes by persistent-mutation patient coverage ...")
pers = muts[muts["is_persistent"] == True].drop_duplicates(
    subset=["patient_id", "Hugo_Symbol"]
)
gene_rank = (
    pers.groupby("Hugo_Symbol")["patient_id"]
    .nunique()
    .sort_values(ascending=False)
)
top1000 = gene_rank.head(1000).index.tolist()
print(f"  #1:    {top1000[0]}  ({gene_rank.iloc[0]} patients)")
print(f"  #500:  {top1000[499]}  ({gene_rank.iloc[499]} patients)")
print(f"  #1000: {top1000[999]}  ({gene_rank.iloc[999]} patients)")

with open(GENE_LIST_OUT, "w") as f:
    for g in top1000:
        f.write(g + "\n")
print(f"  Gene list saved → {GENE_LIST_OUT}")

# ── 5. Build wide mutation feature matrix ───────────────────────────────────
print("\n[5] Building wide mutation features for 1000 genes ...")
mut_top = muts[muts["Hugo_Symbol"].isin(set(top1000))].copy()
print(f"  Mutations in top-1000 genes: {len(mut_top)}")

def agg_gene_features(grp):
    return pd.Series({
        "persistent":     int(grp["is_persistent"].any()),
        "non_persistent": int((~grp["is_persistent"]).any()),
        "clonal":         int(grp["is_clonal"].any()) if "is_clonal" in grp.columns else 0,
        "multiplicity":   grp["multiplicity"].max()   if "multiplicity" in grp.columns else 0,
    })

print("  Aggregating per (patient, gene) ...")
gene_feat = (
    mut_top.groupby(["patient_id", "Hugo_Symbol"])
    .apply(agg_gene_features)
    .reset_index()
)
print(f"  Gene-feature pairs: {len(gene_feat)}")

print("  Pivoting to wide format ...")
feature_dfs = []
for feat in ["persistent", "non_persistent", "clonal", "multiplicity"]:
    pivot = gene_feat.pivot_table(
        index="patient_id",
        columns="Hugo_Symbol",
        values=feat,
        fill_value=0,
    )
    for g in top1000:
        if g not in pivot.columns:
            pivot[g] = 0
    pivot = pivot[top1000]
    pivot.columns = [f"{g}_{feat}" for g in top1000]
    feature_dfs.append(pivot)

wide = pd.concat(feature_dfs, axis=1).reset_index().rename(
    columns={"patient_id": "Patient ID"}
)
print(f"  Wide matrix: {wide.shape[0]} patients × {wide.shape[1]-1} gene features")

# Convert binary columns to int
for feat in ["persistent", "non_persistent", "clonal"]:
    cols = [f"{g}_{feat}" for g in top1000]
    wide[cols] = wide[cols].astype(int)

# ── 6. Merge clinical + wide features ───────────────────────────────────────
print("\n[6] Merging clinical and mutation features ...")

# Reorder clinical columns to match LIHC schema
clin_base_cols = [
    "Study ID", "Patient ID", "Sample ID", "Diagnosis Age",
    "American Joint Committee on Cancer Publication Version Type",
    "Biopsy Site", "Cancer Type", "Cancer Type Detailed",
    "Disease Free (Months)", "Disease Free Status", "Disease Type",
    "Ethnicity Category", "Fraction Genome Altered", "ICD-10 Classification",
    "Is FFPE", "Morphology", "Mutation Count", "Oncotree Code",
    "Overall Survival (Months)", "Overall Survival Status",
    "Other Patient ID", "Other Sample ID",
    "AJCC Pathologic M-Stage", "AJCC Pathologic N-Stage",
    "AJCC Pathologic Stage", "AJCC Pathologic T-Stage",
    "Primary Diagnosis", "Patient Primary Tumor Site",
    "Prior Malignancy", "Prior Treatment",
    "Project Identifier", "Project Name", "Project State",
    "Race Category", "Number of Samples Per Patient",
    "Sample Type", "Sex", "Patient's Vital Status", "Year of Diagnosis",
    "purity", "ploidy", "dipLogR", "pTMB",
    "Has_Death_Year", "OS_event", "OS_time",
    "DFS_event", "DFS_time", "TMB",
]
# Keep only columns that exist in our clinical dataframe
clin_base_cols = [c for c in clin_base_cols if c in clin_with_mut.columns]
clin_out = clin_with_mut[clin_base_cols].copy()

result = clin_out.merge(wide, on="Patient ID", how="left")

# Fill NaN gene features (patients with no top-1000 mutations)
gene_cols = wide.columns[1:].tolist()
result[gene_cols] = result[gene_cols].fillna(0)
for feat in ["persistent", "non_persistent", "clonal"]:
    cols = [f"{g}_{feat}" for g in top1000]
    result[cols] = result[cols].astype(int)

print(f"  Final dataset: {result.shape[0]} patients × {result.shape[1]} columns")
print(f"  Clinical columns: {len(clin_base_cols)}")
print(f"  Gene feature columns: {len(top1000) * 4}")

# ── Validation ──────────────────────────────────────────────────────────────
print("\n[7] Validation ...")
print(f"  OS events (deaths): {result['OS_event'].sum()} / {len(result)} "
      f"({result['OS_event'].mean()*100:.1f}%)")
print(f"  Median OS time: {result['OS_time'].median():.1f} months")
print(f"  pTMB available: {result['pTMB'].notna().sum()}")
top3 = top1000[:3]
for g in top3:
    n = result[f"{g}_persistent"].sum()
    print(f"  {g}_persistent count: {n}")

# ── Save ────────────────────────────────────────────────────────────────────
result.to_csv(OUTPUT_CSV, index=False)
print(f"\nSaved → {OUTPUT_CSV}")
import os
size_mb = os.path.getsize(OUTPUT_CSV) / 1024 / 1024
print(f"File size: {size_mb:.1f} MB")
