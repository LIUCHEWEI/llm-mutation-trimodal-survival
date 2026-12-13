"""
Persistent Mutation Ratio Analysis for LIHC samples.

For each sample:
  ratio = #(persistent mutation genes in 352 driver genes) / #(persistent mutation genes in all genes)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

import os as _os  # portable paths (added for public release)
DATA_ROOT = _os.environ.get("DATA_ROOT", "external_data")  # raw TCGA / intermediate files not shipped in this repo

# ── 352 cancer driver genes ──
GENE_LIST = [
    "ABCA13","ABL1","ACVR1","AGO2","AKT2","AKT3","ALB","ALK","ALOX12B","ANKRD11",
    "APC","APOB","ARID1A","ARID1B","ARID2","ARID5B","ASXL1","ASXL2","ATM","ATR",
    "AURKA","AXIN1","AXIN2","B2M","BAP1","BARD1","BCL2","BCL6","BLM","BMPR1A",
    "BRCA1","BRCA2","BRD4","BRIP1","CALR","CARD11","CASP8","CBFB","CBL","CCND1",
    "CCND2","CCNE1","CD276","CD79B","CDC42","CDC73","CDH1","CDK12","CDKN1A","CDKN1B",
    "CDKN2A","CDKN2B","CDKN2C","CENPA","CHEK1","CHEK2","CIC","CREBBP","CSDE1","CSF3R",
    "CSMD3","CTCF","CTLA4","CTNNB1","CXCR4","CYLD","CYSLTR2","DAXX","DCUN1D1","DDR2",
    "DICER1","DIS3","DNAJB1","DNMT1","DNMT3A","DNMT3B","DOT1L","DROSHA","DUSP4","E2F3",
    "EED","EGFL7","EGFR","EIF4A2","ELF3","EP300","EPAS1","EPHA3","EPHA5","EPHA7",
    "EPHB1","ERBB2","ERBB3","ERBB4","ERCC2","ERCC3","ERCC4","ERF","ERG","ERRFI1",
    "ESR1","ETV6","EZH1","EZH2","FANCA","FANCC","FAT1","FBXW7","FGF3","FGFR1",
    "FGFR2","FGFR3","FGFR4","FH","FLCN","FLG","FLT1","FLT3","FLT4","FOXL2",
    "FOXO1","FOXP1","FUBP1","FYN","GATA2","GATA3","GLI1","GNAQ","GNAS","GPS2",
    "GREM1","GRIN2A","GSK3B","HGF","HLA-A","HLA-B","HNF1A","HOXB13","ICOSLG","IDH1",
    "IDH2","IFNGR1","IGF1R","IGF2","IKBKE","IKZF1","IL10","INHA","INHBA","INPP4A",
    "INPP4B","INPPL1","INSR","IRF4","IRS1","IRS2","JAK1","JAK2","JAK3","JUN",
    "KDM5A","KDR","KEAP1","KIT","KMT2A","KMT2B","KMT2C","KMT2D","KNSTRN","KRAS",
    "LATS1","LATS2","LRP1B","LYN","MALT1","MAP2K1","MAP2K2","MAP2K4","MAP3K1","MAP3K13",
    "MAPK1","MAPKAP1","MCL1","MDC1","MDM2","MEN1","MET","MGA","MITF","MLH1",
    "MSH2","MSH3","MSH6","MST1","MST1R","MTOR","MUC16","MUTYH","MYC","MYCL",
    "MYCN","MYD88","MYOD1","NBN","NCOA3","NCOR1","NEGR1","NF1","NF2","NFE2L2",
    "NFKBIA","NKX2-1","NKX3-1","NOTCH1","NOTCH2","NOTCH3","NOTCH4","NPM1","NRAS","NSD1",
    "NTHL1","NTRK1","NTRK2","NTRK3","NUF2","NUP93","OBSCN","PAK1","PALB2","PARP1",
    "PBRM1","PCLO","PDCD1","PDCD1LG2","PDGFRA","PDGFRB","PGR","PIK3C2G","PIK3CA","PIK3CB",
    "PIK3CD","PIK3CG","PIK3R1","PIK3R2","PIK3R3","PIM1","PLCG2","PMS1","PMS2","PNRC1",
    "POLD1","POLE","PPARG","PPM1D","PPP2R1A","PPP6C","PRDM1","PRDM14","PREX2","PRKD1",
    "PTCH1","PTEN","PTP4A1","PTPN11","PTPRD","PTPRS","PTPRT","RAC2","RAD21","RAD50",
    "RAD51","RAD51B","RAD51D","RAF1","RARA","RASA1","RB1","RECQL","RECQL4","REL",
    "RET","RHEB","RICTOR","RIT1","RNF43","ROS1","RPS6KA4","RPS6KB2","RPTOR","RTEL1",
    "RXRA","RYR2","SDHA","SDHAF2","SDHB","SESN1","SESN2","SESN3","SETD2","SF3B1",
    "SH2B3","SHOC2","SHQ1","SLX4","SMAD3","SMAD4","SMARCA4","SMARCB1","SMARCD1","SMO",
    "SMYD3","SOS1","SOX9","SPEN","SPOP","SRC","STAT3","STAT5A","STAT5B","STK11",
    "STK19","STK40","SUFU","SUZ12","SYK","TAP1","TBX3","TCF3","TCF7L2","TEK",
    "TERT","TET1","TET2","TGFBR1","TGFBR2","TMEM127","TMPRSS2","TOP1","TP53","TP53BP1",
    "TP63","TRAF7","TSC1","TSC2","TTN","UPF1","VEGFA","WT1","XIRP2","XPO1",
    "YES1","ZFHX3",
]
GENE_SET = set(GENE_LIST)

# ── Load data ──
clinical = pd.read_csv(
    f"{DATA_ROOT}/trimodel_self_attn_pathway_emb_gatedattn/data/LIHC_mutation_clinical_intersection.csv"
)
mutations = pd.read_csv(f"{DATA_ROOT}/mutations_classified.csv")

# Clean quotes from mutations_classified.csv
mutations.columns = mutations.columns.str.strip('"')
for col in ["standard_id", "Hugo_Symbol"]:
    mutations[col] = mutations[col].astype(str).str.strip('"')

# ── Filter to LIHC samples ──
lihc_patients = set(clinical["Patient ID"].unique())
mut_lihc = mutations[mutations["standard_id"].isin(lihc_patients)].copy()
print(f"LIHC patients in clinical: {len(lihc_patients)}")
print(f"LIHC patients matched in mutations_classified: {mut_lihc['standard_id'].nunique()}")
print(f"LIHC mutations total: {len(mut_lihc)}")

# ── Keep only persistent mutations (gene-level unique per sample) ──
persistent = mut_lihc[mut_lihc["is_persistent"] == True].copy()
print(f"Persistent mutations in LIHC: {len(persistent)}")

# For each sample, get unique persistent genes
persistent_genes = persistent.groupby("standard_id")["Hugo_Symbol"].apply(set).reset_index()
persistent_genes.columns = ["patient_id", "persistent_gene_set"]

# Compute ratio
persistent_genes["total_persistent"] = persistent_genes["persistent_gene_set"].apply(len)
persistent_genes["in_352_persistent"] = persistent_genes["persistent_gene_set"].apply(
    lambda gs: len(gs & GENE_SET)
)
persistent_genes["ratio"] = persistent_genes["in_352_persistent"] / persistent_genes["total_persistent"]

# Include patients with 0 persistent mutations (ratio = NaN)
all_patients = pd.DataFrame({"patient_id": list(lihc_patients)})
result = all_patients.merge(persistent_genes, on="patient_id", how="left")
result["total_persistent"] = result["total_persistent"].fillna(0).astype(int)
result["in_352_persistent"] = result["in_352_persistent"].fillna(0).astype(int)
# ratio stays NaN for patients with 0 persistent mutations

print(f"\n=== Summary Statistics ===")
print(f"Total LIHC patients: {len(result)}")
print(f"Patients with ≥1 persistent mutation: {(result['total_persistent'] > 0).sum()}")
print(f"Patients with 0 persistent mutations: {(result['total_persistent'] == 0).sum()}")
print(f"\nPersistent mutation ratio (excluding 0-persistent patients):")
valid = result[result["total_persistent"] > 0]["ratio"]
print(valid.describe())

# ── Visualization (PDF) ──
output_pdf = f"{DATA_ROOT}/trimodel_self_attn_pathway_emb_gatedattn/persistent_mutation_ratio_analysis.pdf"

with PdfPages(output_pdf) as pdf:
    # Page 1: Histogram of ratio
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(valid, bins=30, edgecolor="black", alpha=0.7, color="#4C72B0")
    ax.set_xlabel("Persistent Mutation Ratio\n(# persistent genes in 352 / # all persistent genes)", fontsize=11)
    ax.set_ylabel("Number of Samples", fontsize=11)
    ax.set_title("Distribution of Persistent Mutation Ratio (LIHC)", fontsize=13)
    ax.axvline(valid.median(), color="red", linestyle="--", label=f"Median = {valid.median():.3f}")
    ax.axvline(valid.mean(), color="orange", linestyle="--", label=f"Mean = {valid.mean():.3f}")
    ax.legend()
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

    # Page 2: Boxplot + strip plot
    fig, ax = plt.subplots(figsize=(6, 5))
    bp = ax.boxplot(valid, vert=True, patch_artist=True,
                    boxprops=dict(facecolor="#4C72B0", alpha=0.5),
                    medianprops=dict(color="red", linewidth=2))
    ax.scatter(np.ones(len(valid)) + np.random.normal(0, 0.02, len(valid)),
               valid, alpha=0.4, s=15, color="#DD8452", zorder=3)
    ax.set_ylabel("Persistent Mutation Ratio", fontsize=11)
    ax.set_title("Boxplot of Persistent Mutation Ratio (LIHC)", fontsize=13)
    ax.set_xticks([1])
    ax.set_xticklabels(["LIHC Samples"])
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

    # Page 3: Scatter — total persistent genes vs in-352 persistent genes
    sub = result[result["total_persistent"] > 0]
    fig, ax = plt.subplots(figsize=(7, 6))
    sc = ax.scatter(sub["total_persistent"], sub["in_352_persistent"],
                    c=sub["ratio"], cmap="RdYlBu_r", alpha=0.7, edgecolors="grey", s=40)
    ax.plot([0, sub["total_persistent"].max()], [0, sub["total_persistent"].max()],
            "k--", alpha=0.3, label="y = x (ratio = 1)")
    ax.set_xlabel("Total Persistent Mutation Genes (all genes)", fontsize=11)
    ax.set_ylabel("Persistent Mutation Genes in 352 Driver Genes", fontsize=11)
    ax.set_title("Per-Sample Persistent Genes: 352 Driver vs All", fontsize=13)
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("Ratio")
    ax.legend()
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

    # Page 4: Summary statistics table
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.axis("off")
    stats_data = [
        ["Total LIHC patients", str(len(result))],
        ["Patients with ≥1 persistent mutation", str((result["total_persistent"] > 0).sum())],
        ["Patients with 0 persistent mutations", str((result["total_persistent"] == 0).sum())],
        ["", ""],
        ["Ratio — Mean", f"{valid.mean():.4f}"],
        ["Ratio — Median", f"{valid.median():.4f}"],
        ["Ratio — Std", f"{valid.std():.4f}"],
        ["Ratio — Min", f"{valid.min():.4f}"],
        ["Ratio — Max", f"{valid.max():.4f}"],
        ["Ratio — Q1 (25%)", f"{valid.quantile(0.25):.4f}"],
        ["Ratio — Q3 (75%)", f"{valid.quantile(0.75):.4f}"],
    ]
    table = ax.table(cellText=stats_data, colLabels=["Metric", "Value"],
                     loc="center", cellLoc="left")
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 1.5)
    ax.set_title("Persistent Mutation Ratio — Summary Statistics (LIHC)", fontsize=13, pad=20)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

print(f"\nPDF saved to: {output_pdf}")
