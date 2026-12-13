"""
Validation: Why is the 352-gene Persistent Mutation Ratio low?
A. Cohort-level coverage
B. Denominator distribution
C. Ratio vs. Burden correlation
D. Gene-wise patient coverage
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy import stats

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
mutations.columns = mutations.columns.str.strip('"')
for col in ["standard_id", "Hugo_Symbol"]:
    mutations[col] = mutations[col].astype(str).str.strip('"')

lihc_patients = set(clinical["Patient ID"].unique())
mut_lihc = mutations[mutations["standard_id"].isin(lihc_patients)].copy()
persistent = mut_lihc[mut_lihc["is_persistent"] == True].copy()

# ── Per-sample gene sets ──
per_sample = persistent.groupby("standard_id")["Hugo_Symbol"].apply(set).reset_index()
per_sample.columns = ["patient_id", "persistent_gene_set"]
per_sample["total"] = per_sample["persistent_gene_set"].apply(len)
per_sample["in_352"] = per_sample["persistent_gene_set"].apply(lambda gs: len(gs & GENE_SET))
per_sample["ratio"] = per_sample["in_352"] / per_sample["total"]

valid = per_sample[per_sample["total"] > 0]

# ══════════════════════════════════════════════════════════════════
# A. Cohort-level coverage
# ══════════════════════════════════════════════════════════════════
total_persistent_all = persistent.drop_duplicates(subset=["standard_id", "Hugo_Symbol"]).shape[0]
persistent_in_352 = persistent[persistent["Hugo_Symbol"].isin(GENE_SET)] \
    .drop_duplicates(subset=["standard_id", "Hugo_Symbol"]).shape[0]
cohort_coverage = persistent_in_352 / total_persistent_all

# Also: how many unique genes appear as persistent across all samples
all_persistent_genes = persistent["Hugo_Symbol"].unique()
n_unique_all = len(all_persistent_genes)
n_unique_in_352 = len(set(all_persistent_genes) & GENE_SET)

print("=" * 60)
print("A. Cohort-level Coverage")
print("=" * 60)
print(f"  Total (sample, gene) persistent pairs: {total_persistent_all}")
print(f"  Of which in 352 genes:                 {persistent_in_352}")
print(f"  Cohort Coverage:                       {cohort_coverage:.4f} ({cohort_coverage*100:.2f}%)")
print(f"  Unique persistent genes (all):         {n_unique_all}")
print(f"  Unique persistent genes (in 352):      {n_unique_in_352}")
print(f"  Gene-level coverage:                   {n_unique_in_352}/{n_unique_all} = {n_unique_in_352/n_unique_all:.4f}")

# ══════════════════════════════════════════════════════════════════
# B. Denominator distribution
# ══════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("B. Denominator (Total Persistent Genes per Sample) Distribution")
print("=" * 60)
print(valid["total"].describe())
print(f"\n  In-352 count distribution:")
print(valid["in_352"].describe())

# ══════════════════════════════════════════════════════════════════
# C. Ratio vs. Burden correlation
# ══════════════════════════════════════════════════════════════════
r_spearman, p_spearman = stats.spearmanr(valid["total"], valid["ratio"])
r_pearson, p_pearson = stats.pearsonr(valid["total"], valid["ratio"])
print("\n" + "=" * 60)
print("C. Ratio vs. Burden Correlation")
print("=" * 60)
print(f"  Spearman r = {r_spearman:.4f}, p = {p_spearman:.2e}")
print(f"  Pearson  r = {r_pearson:.4f}, p = {p_pearson:.2e}")

# ══════════════════════════════════════════════════════════════════
# D. Gene-wise patient coverage
# ══════════════════════════════════════════════════════════════════
persistent_dedup = persistent.drop_duplicates(subset=["standard_id", "Hugo_Symbol"])
gene_patient_counts = persistent_dedup[persistent_dedup["Hugo_Symbol"].isin(GENE_SET)] \
    .groupby("Hugo_Symbol")["standard_id"].nunique().reset_index()
gene_patient_counts.columns = ["gene", "n_patients"]

# How many of the 352 genes have 0 persistent mutations in LIHC?
genes_with_persistent = set(gene_patient_counts["gene"])
genes_zero = GENE_SET - genes_with_persistent
n_total_352 = len(GENE_SET)

print("\n" + "=" * 60)
print("D. Gene-wise Patient Coverage (within 352 genes)")
print("=" * 60)
print(f"  352 genes with ≥1 persistent patient:  {len(genes_with_persistent)}")
print(f"  352 genes with 0 persistent patients:   {len(genes_zero)}")
print(f"  Distribution of patient count per gene:")
print(gene_patient_counts["n_patients"].describe())

# Binned breakdown
bins = [0, 1, 2, 5, 10, 20, 50, 1000]
labels = ["1", "2", "3-5", "6-10", "11-20", "21-50", "51+"]
gene_patient_counts["bin"] = pd.cut(gene_patient_counts["n_patients"], bins=bins, labels=labels, right=True)
bin_counts = gene_patient_counts["bin"].value_counts().sort_index()
print(f"\n  Binned patient coverage (among genes with ≥1):")
for b, c in bin_counts.items():
    print(f"    {b:>6s} patients: {c} genes")

# Top 20 most covered genes
top20 = gene_patient_counts.nlargest(20, "n_patients")
print(f"\n  Top 20 most covered driver genes:")
for _, row in top20.iterrows():
    print(f"    {row['gene']:>12s}: {row['n_patients']:>3d} patients")


# ══════════════════════════════════════════════════════════════════
# VISUALIZATION (PDF)
# ══════════════════════════════════════════════════════════════════
output_pdf = f"{DATA_ROOT}/trimodel_self_attn_pathway_emb_gatedattn/persistent_mutation_ratio_validation.pdf"

with PdfPages(output_pdf) as pdf:

    # ── Page 1: A. Cohort-level coverage summary ──
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Pie chart: persistent mutations in vs out of 352
    ax = axes[0]
    sizes = [persistent_in_352, total_persistent_all - persistent_in_352]
    labels_pie = [f"In 352 genes\n({persistent_in_352})", f"Outside 352 genes\n({total_persistent_all - persistent_in_352})"]
    colors = ["#4C72B0", "#C44E52"]
    ax.pie(sizes, labels=labels_pie, colors=colors, autopct="%1.1f%%",
           startangle=90, textprops={"fontsize": 10})
    ax.set_title(f"A. Cohort-level Coverage\n(Total persistent gene-sample pairs)", fontsize=12)

    # Bar chart: unique genes
    ax = axes[1]
    bars = ax.bar(["In 352 genes", "Outside 352 genes"],
                  [n_unique_in_352, n_unique_all - n_unique_in_352],
                  color=["#4C72B0", "#C44E52"], edgecolor="black")
    ax.set_ylabel("Number of Unique Genes")
    ax.set_title(f"Unique Persistent Genes\n(352-in: {n_unique_in_352}, others: {n_unique_all - n_unique_in_352})", fontsize=12)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                str(int(bar.get_height())), ha="center", fontsize=11)

    fig.suptitle("Section A: Cohort-level Persistent Mutation Coverage", fontsize=14, y=1.02)
    fig.tight_layout()
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)

    # ── Page 2: B. Denominator distribution ──
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    ax.hist(valid["total"], bins=40, edgecolor="black", alpha=0.7, color="#55A868")
    ax.set_xlabel("Total Persistent Mutation Genes (denominator)")
    ax.set_ylabel("Number of Samples")
    ax.set_title("B. Distribution of Denominator\n(All persistent genes per sample)")
    ax.axvline(valid["total"].median(), color="red", ls="--", label=f"Median = {valid['total'].median():.0f}")
    ax.axvline(valid["total"].mean(), color="orange", ls="--", label=f"Mean = {valid['total'].mean():.1f}")
    ax.legend()

    ax = axes[1]
    ax.hist(valid["in_352"], bins=30, edgecolor="black", alpha=0.7, color="#4C72B0")
    ax.set_xlabel("Persistent Mutation Genes in 352 (numerator)")
    ax.set_ylabel("Number of Samples")
    ax.set_title("B. Distribution of Numerator\n(Persistent genes in 352 per sample)")
    ax.axvline(valid["in_352"].median(), color="red", ls="--", label=f"Median = {valid['in_352'].median():.0f}")
    ax.axvline(valid["in_352"].mean(), color="orange", ls="--", label=f"Mean = {valid['in_352'].mean():.1f}")
    ax.legend()

    fig.suptitle("Section B: Denominator & Numerator Distributions", fontsize=14, y=1.02)
    fig.tight_layout()
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)

    # ── Page 3: B cont. — Stacked bar (numerator vs rest) sorted by total ──
    fig, ax = plt.subplots(figsize=(14, 5))
    sorted_df = valid.sort_values("total").reset_index(drop=True)
    x = np.arange(len(sorted_df))
    ax.bar(x, sorted_df["in_352"], color="#4C72B0", label="In 352 genes")
    ax.bar(x, sorted_df["total"] - sorted_df["in_352"], bottom=sorted_df["in_352"],
           color="#C44E52", alpha=0.7, label="Outside 352 genes")
    ax.set_xlabel("Samples (sorted by total persistent genes)")
    ax.set_ylabel("Number of Persistent Mutation Genes")
    ax.set_title("B. Per-Sample Breakdown: In-352 vs Outside-352 Persistent Genes")
    ax.legend()
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

    # ── Page 4: C. Ratio vs. Burden ──
    fig, ax = plt.subplots(figsize=(8, 6))
    sc = ax.scatter(valid["total"], valid["ratio"], alpha=0.5, s=25, c="#4C72B0", edgecolors="grey")
    ax.set_xlabel("Total Persistent Mutation Genes (burden)", fontsize=11)
    ax.set_ylabel("Persistent Mutation Ratio", fontsize=11)
    ax.set_title(f"C. Ratio vs. Mutation Burden\nSpearman r={r_spearman:.3f} (p={p_spearman:.2e}), "
                 f"Pearson r={r_pearson:.3f} (p={p_pearson:.2e})", fontsize=12)
    # Moving average trend
    sorted_v = valid.sort_values("total")
    window = max(1, len(sorted_v) // 15)
    rolling_mean = sorted_v["ratio"].rolling(window, center=True).mean()
    ax.plot(sorted_v["total"].values, rolling_mean.values, color="red", linewidth=2, label=f"Rolling mean (w={window})")
    ax.legend()
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

    # ── Page 5: D. Gene-wise patient coverage histogram ──
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Include 0-count genes
    all_352_counts = pd.DataFrame({"gene": list(GENE_SET)})
    all_352_counts = all_352_counts.merge(gene_patient_counts[["gene", "n_patients"]], on="gene", how="left")
    all_352_counts["n_patients"] = all_352_counts["n_patients"].fillna(0).astype(int)

    ax = axes[0]
    ax.hist(all_352_counts["n_patients"], bins=50, edgecolor="black", alpha=0.7, color="#8172B2")
    ax.set_xlabel("Number of Patients with Persistent Mutation")
    ax.set_ylabel("Number of Genes (out of 352)")
    ax.set_title("D. Gene-wise Patient Coverage\n(all 352 driver genes)")
    ax.axvline(all_352_counts["n_patients"].median(), color="red", ls="--",
               label=f"Median = {all_352_counts['n_patients'].median():.0f}")
    ax.legend()

    # Cumulative
    ax = axes[1]
    sorted_counts = np.sort(all_352_counts["n_patients"].values)
    cumulative = np.arange(1, len(sorted_counts) + 1) / len(sorted_counts)
    ax.step(sorted_counts, cumulative, color="#8172B2", linewidth=2)
    ax.set_xlabel("Number of Patients with Persistent Mutation")
    ax.set_ylabel("Cumulative Proportion of 352 Genes")
    ax.set_title("D. Cumulative Distribution of Gene Coverage")
    # Mark key thresholds
    for thresh in [1, 5, 10]:
        prop = (all_352_counts["n_patients"] <= thresh).sum() / len(all_352_counts)
        ax.axvline(thresh, color="grey", ls=":", alpha=0.5)
        ax.text(thresh + 0.5, prop, f"≤{thresh}: {prop:.1%}", fontsize=9)

    fig.suptitle("Section D: How Many Patients Does Each Driver Gene Cover?", fontsize=14, y=1.02)
    fig.tight_layout()
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)

    # ── Page 6: D cont. — Top 30 genes bar chart ──
    fig, ax = plt.subplots(figsize=(10, 7))
    top30 = all_352_counts.nlargest(30, "n_patients")
    ax.barh(range(len(top30)), top30["n_patients"].values, color="#8172B2", edgecolor="black")
    ax.set_yticks(range(len(top30)))
    ax.set_yticklabels(top30["gene"].values)
    ax.invert_yaxis()
    ax.set_xlabel("Number of Patients with Persistent Mutation")
    ax.set_title("D. Top 30 Driver Genes by Patient Coverage (Persistent)")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

    # ── Page 7: Summary table ──
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.axis("off")
    summary = [
        ["A. Cohort Coverage", ""],
        ["  Persistent gene-sample pairs (all)", str(total_persistent_all)],
        ["  Persistent gene-sample pairs (in 352)", str(persistent_in_352)],
        ["  Cohort Coverage Ratio", f"{cohort_coverage:.4f} ({cohort_coverage*100:.2f}%)"],
        ["  Unique persistent genes (all / in 352)", f"{n_unique_all} / {n_unique_in_352}"],
        ["", ""],
        ["B. Denominator Distribution", ""],
        ["  Total persistent genes per sample — Mean", f"{valid['total'].mean():.1f}"],
        ["  Total persistent genes per sample — Median", f"{valid['total'].median():.0f}"],
        ["  In-352 persistent genes per sample — Mean", f"{valid['in_352'].mean():.1f}"],
        ["  In-352 persistent genes per sample — Median", f"{valid['in_352'].median():.0f}"],
        ["", ""],
        ["C. Ratio vs. Burden Correlation", ""],
        ["  Spearman r (p-value)", f"{r_spearman:.4f} ({p_spearman:.2e})"],
        ["  Pearson r (p-value)", f"{r_pearson:.4f} ({p_pearson:.2e})"],
        ["", ""],
        ["D. Gene-wise Coverage (352 genes)", ""],
        ["  Genes with ≥1 persistent patient", f"{len(genes_with_persistent)} / {n_total_352}"],
        ["  Genes with 0 persistent patients", str(len(genes_zero))],
        ["  Patient count per gene — Median", f"{all_352_counts['n_patients'].median():.0f}"],
        ["  Genes covering ≤5 patients", f"{(all_352_counts['n_patients'] <= 5).sum()} ({(all_352_counts['n_patients'] <= 5).mean()*100:.1f}%)"],
    ]
    table = ax.table(cellText=summary, colLabels=["Metric", "Value"],
                     loc="center", cellLoc="left")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.3, 1.4)
    # Bold section headers
    for i, row in enumerate(summary):
        if row[1] == "" and row[0] != "":
            table[i+1, 0].set_text_props(fontweight="bold")
    ax.set_title("Validation Summary: Why is the Persistent Mutation Ratio Low?",
                 fontsize=14, pad=20)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

print(f"\nPDF saved to: {output_pdf}")
