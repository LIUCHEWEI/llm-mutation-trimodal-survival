"""
Strategy 1: LIHC-specific Gene Re-selection Analysis

Goals:
  1. Rank ALL genes by persistent mutation patient coverage in LIHC
  2. Evaluate top-N gene sets for cohort coverage
  3. Compare with original 352 driver genes
  4. Propose candidate gene lists with coverage targets (40-60%)
  5. Analyze overlap with original 352 genes
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

import os as _os  # portable paths (added for public release)
DATA_ROOT = _os.environ.get("DATA_ROOT", "external_data")  # raw TCGA / intermediate files not shipped in this repo

# ── Original 352 genes ──
GENE_LIST_352 = [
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
GENE_SET_352 = set(GENE_LIST_352)

# ── Load data ──
clinical = pd.read_csv(
    f"{DATA_ROOT}/trimodel_self_attn_pathway_emb_gatedattn/data/"
    "LIHC_mutation_clinical_intersection.csv"
)
mutations = pd.read_csv(f"{DATA_ROOT}/mutations_classified.csv")
mutations.columns = mutations.columns.str.strip('"')
for col in ["standard_id", "Hugo_Symbol"]:
    mutations[col] = mutations[col].astype(str).str.strip('"')

lihc_patients = set(clinical["Patient ID"].unique())
mut_lihc = mutations[mutations["standard_id"].isin(lihc_patients)].copy()
persistent = mut_lihc[mut_lihc["is_persistent"] == True].copy()

# De-duplicate: unique (sample, gene) pairs
pers_dedup = persistent.drop_duplicates(subset=["standard_id", "Hugo_Symbol"])
total_pers_pairs = len(pers_dedup)
n_patients_with_pers = pers_dedup["standard_id"].nunique()

print(f"LIHC patients: {len(lihc_patients)}")
print(f"Patients with ≥1 persistent mutation: {n_patients_with_pers}")
print(f"Total persistent (sample, gene) pairs: {total_pers_pairs}")

# ══════════════════════════════════════════════════════════════════
# 1. Rank ALL genes by patient coverage
# ══════════════════════════════════════════════════════════════════
gene_coverage = pers_dedup.groupby("Hugo_Symbol")["standard_id"].nunique() \
    .reset_index().rename(columns={"standard_id": "n_patients"})
gene_coverage = gene_coverage.sort_values("n_patients", ascending=False).reset_index(drop=True)
gene_coverage["rank"] = range(1, len(gene_coverage) + 1)
gene_coverage["in_352"] = gene_coverage["Hugo_Symbol"].isin(GENE_SET_352)
gene_coverage["patient_pct"] = gene_coverage["n_patients"] / n_patients_with_pers * 100

print(f"\nTotal unique genes with persistent mutations in LIHC: {len(gene_coverage)}")
print(f"Of which in original 352: {gene_coverage['in_352'].sum()}")
print(f"\nTop 50 genes by patient coverage:")
for _, row in gene_coverage.head(50).iterrows():
    tag = " *" if row["in_352"] else ""
    print(f"  {row['rank']:>4d}. {row['Hugo_Symbol']:<15s} {row['n_patients']:>3d} patients "
          f"({row['patient_pct']:>5.1f}%){tag}")

# ══════════════════════════════════════════════════════════════════
# 2. Evaluate top-N gene sets for COHORT COVERAGE
#    Cohort coverage = Σ(sample,gene pairs covered) / Σ(all pairs)
# ══════════════════════════════════════════════════════════════════

# Per-sample persistent gene sets
sample_gene_sets = pers_dedup.groupby("standard_id")["Hugo_Symbol"].apply(set)

# Also compute per-sample ratio for each top-N
Ns = sorted(set(list(range(50, 2001, 50)) + [352, len(gene_coverage)]))
results = []

for N in Ns:
    top_genes = set(gene_coverage.head(N)["Hugo_Symbol"])
    # Cohort-level coverage
    pairs_covered = pers_dedup[pers_dedup["Hugo_Symbol"].isin(top_genes)].shape[0]
    cohort_cov = pairs_covered / total_pers_pairs

    # Per-sample ratio stats
    ratios = []
    for pid, gset in sample_gene_sets.items():
        n_in = len(gset & top_genes)
        ratios.append(n_in / len(gset))
    ratios = np.array(ratios)

    overlap_352 = len(top_genes & GENE_SET_352)
    new_genes = len(top_genes - GENE_SET_352)

    results.append({
        "N": N,
        "cohort_coverage": cohort_cov,
        "ratio_mean": ratios.mean(),
        "ratio_median": np.median(ratios),
        "ratio_q25": np.percentile(ratios, 25),
        "ratio_q75": np.percentile(ratios, 75),
        "overlap_with_352": overlap_352,
        "new_genes": new_genes,
    })

results_df = pd.DataFrame(results)

print("\n" + "=" * 90)
print("Cohort Coverage & Per-Sample Ratio by Top-N Gene Selection")
print("=" * 90)
print(f"{'N':>6s}  {'Cohort%':>8s}  {'Mean':>7s}  {'Median':>7s}  {'Q25':>7s}  "
      f"{'Q75':>7s}  {'∩352':>5s}  {'New':>5s}")
print("-" * 90)
for _, r in results_df.iterrows():
    print(f"{int(r['N']):>6d}  {r['cohort_coverage']*100:>7.2f}%  {r['ratio_mean']:>7.4f}  "
          f"{r['ratio_median']:>7.4f}  {r['ratio_q25']:>7.4f}  {r['ratio_q75']:>7.4f}  "
          f"{int(r['overlap_with_352']):>5d}  {int(r['new_genes']):>5d}")

# ══════════════════════════════════════════════════════════════════
# 3. Compare original 352 vs data-driven at same N
# ══════════════════════════════════════════════════════════════════
top352_data = set(gene_coverage.head(352)["Hugo_Symbol"])
pairs_orig = pers_dedup[pers_dedup["Hugo_Symbol"].isin(GENE_SET_352)].shape[0]
pairs_new = pers_dedup[pers_dedup["Hugo_Symbol"].isin(top352_data)].shape[0]
cov_orig = pairs_orig / total_pers_pairs
cov_new = pairs_new / total_pers_pairs

overlap = GENE_SET_352 & top352_data
only_orig = GENE_SET_352 - top352_data
only_new = top352_data - GENE_SET_352

print(f"\n{'=' * 70}")
print(f"Direct Comparison: Original 352 vs Top-352 (data-driven)")
print(f"{'=' * 70}")
print(f"  Original 352 cohort coverage: {cov_orig*100:.2f}%")
print(f"  Top-352 data-driven coverage: {cov_new*100:.2f}%")
print(f"  Improvement:                  {(cov_new - cov_orig)*100:.2f}% absolute")
print(f"  Overlap:                      {len(overlap)} genes")
print(f"  Only in original 352:         {len(only_orig)} genes (dropped)")
print(f"  Only in data-driven 352:      {len(only_new)} genes (added)")

# ══════════════════════════════════════════════════════════════════
# 4. Hybrid strategy: keep key drivers + add LIHC-specific
# ══════════════════════════════════════════════════════════════════
# Key drivers that are in original 352 AND have good coverage in LIHC
key_352 = gene_coverage[gene_coverage["in_352"] & (gene_coverage["n_patients"] >= 3)]
print(f"\n{'=' * 70}")
print(f"Hybrid Strategy: 352-drivers with ≥3 patients in LIHC")
print(f"{'=' * 70}")
print(f"  Retained from original 352: {len(key_352)} genes")

# Fill remaining with top non-352 genes
remaining_budget = 352 - len(key_352)
non_352_top = gene_coverage[~gene_coverage["in_352"]].head(remaining_budget)
hybrid_genes = set(key_352["Hugo_Symbol"]) | set(non_352_top["Hugo_Symbol"])
pairs_hybrid = pers_dedup[pers_dedup["Hugo_Symbol"].isin(hybrid_genes)].shape[0]
cov_hybrid = pairs_hybrid / total_pers_pairs

ratios_hybrid = []
for pid, gset in sample_gene_sets.items():
    n_in = len(gset & hybrid_genes)
    ratios_hybrid.append(n_in / len(gset))
ratios_hybrid = np.array(ratios_hybrid)

print(f"  Added from LIHC top non-352:  {len(non_352_top)} genes")
print(f"  Total hybrid gene set:        {len(hybrid_genes)} genes")
print(f"  Hybrid cohort coverage:       {cov_hybrid*100:.2f}%")
print(f"  Hybrid ratio mean:            {ratios_hybrid.mean():.4f}")
print(f"  Hybrid ratio median:          {np.median(ratios_hybrid):.4f}")

# ══════════════════════════════════════════════════════════════════
# 5. Find optimal N for target coverages
# ══════════════════════════════════════════════════════════════════
print(f"\n{'=' * 70}")
print(f"Optimal N for Target Cohort Coverage")
print(f"{'=' * 70}")
for target in [0.3, 0.4, 0.5, 0.6, 0.7]:
    row = results_df[results_df["cohort_coverage"] >= target].iloc[0]
    print(f"  ≥{target*100:.0f}% coverage → N = {int(row['N']):>5d} genes "
          f"(actual: {row['cohort_coverage']*100:.1f}%, "
          f"median ratio: {row['ratio_median']:.3f})")

# ══════════════════════════════════════════════════════════════════
# VISUALIZATION
# ══════════════════════════════════════════════════════════════════
output_pdf = (f"{DATA_ROOT}/trimodel_self_attn_pathway_emb_gatedattn/"
              "gene_reselection_analysis.pdf")

with PdfPages(output_pdf) as pdf:

    # ── Page 1: Cohort coverage curve ──
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(results_df["N"], results_df["cohort_coverage"] * 100,
            "o-", color="#4C72B0", markersize=3, linewidth=2)
    # Mark original 352
    ax.axhline(cov_orig * 100, color="red", ls="--", alpha=0.7,
               label=f"Original 352 genes: {cov_orig*100:.1f}%")
    ax.axvline(352, color="red", ls=":", alpha=0.5)
    # Mark data-driven 352
    r352 = results_df[results_df["N"] == 352].iloc[0]
    ax.plot(352, r352["cohort_coverage"] * 100, "s", color="green", markersize=10, zorder=5,
            label=f"Top-352 data-driven: {r352['cohort_coverage']*100:.1f}%")
    # Mark hybrid
    ax.plot(len(hybrid_genes), cov_hybrid * 100, "D", color="orange", markersize=10, zorder=5,
            label=f"Hybrid 352: {cov_hybrid*100:.1f}%")
    # Target zones
    ax.axhspan(40, 60, alpha=0.1, color="green", label="Target zone (40-60%)")
    ax.set_xlabel("Number of Genes (Top-N by Patient Coverage)", fontsize=12)
    ax.set_ylabel("Cohort Coverage (%)", fontsize=12)
    ax.set_title("Cohort Coverage vs. Gene Set Size\n"
                 "(% of persistent mutation gene-sample pairs covered)", fontsize=13)
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

    # ── Page 2: Per-sample ratio curves ──
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(results_df["N"], results_df["ratio_mean"], "o-", markersize=3,
            color="#4C72B0", linewidth=2, label="Mean ratio")
    ax.plot(results_df["N"], results_df["ratio_median"], "s-", markersize=3,
            color="#55A868", linewidth=2, label="Median ratio")
    ax.fill_between(results_df["N"], results_df["ratio_q25"], results_df["ratio_q75"],
                    alpha=0.2, color="#4C72B0", label="IQR")
    # Original 352 reference
    orig_row = results_df[results_df["N"] == 352].iloc[0]
    ax.axhline(0.0992, color="red", ls="--", alpha=0.7,
               label=f"Original 352 mean: 0.099")
    ax.axvline(352, color="red", ls=":", alpha=0.5)
    ax.set_xlabel("Number of Genes (Top-N by Patient Coverage)", fontsize=12)
    ax.set_ylabel("Per-Sample Persistent Mutation Ratio", fontsize=12)
    ax.set_title("Per-Sample Ratio vs. Gene Set Size", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

    # ── Page 3: Top 50 genes bar chart (color by in_352 or not) ──
    fig, ax = plt.subplots(figsize=(10, 10))
    top50 = gene_coverage.head(50)
    colors = ["#4C72B0" if x else "#C44E52" for x in top50["in_352"]]
    bars = ax.barh(range(len(top50)), top50["n_patients"].values,
                   color=colors, edgecolor="black", linewidth=0.5)
    ax.set_yticks(range(len(top50)))
    ax.set_yticklabels(top50["Hugo_Symbol"].values, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Number of Patients with Persistent Mutation")
    ax.set_title("Top 50 Genes by Persistent Mutation Patient Coverage\n"
                 "(Blue = in original 352, Red = NOT in original 352)", fontsize=12)
    # Custom legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor="#4C72B0", label="In original 352"),
                       Patch(facecolor="#C44E52", label="NOT in original 352")]
    ax.legend(handles=legend_elements, loc="lower right")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

    # ── Page 4: Venn-like comparison (original 352 vs top-352 data-driven) ──
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Bar comparison: coverage metrics
    ax = axes[0]
    labels = ["Original\n352", "Top-352\nData-driven", "Hybrid\n352"]
    coverages = [cov_orig * 100, cov_new * 100, cov_hybrid * 100]
    bar_colors = ["#C44E52", "#4C72B0", "#DD8452"]
    bars = ax.bar(labels, coverages, color=bar_colors, edgecolor="black")
    for bar, v in zip(bars, coverages):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{v:.1f}%", ha="center", fontsize=11, fontweight="bold")
    ax.set_ylabel("Cohort Coverage (%)")
    ax.set_title("Cohort Coverage Comparison")
    ax.set_ylim(0, max(coverages) * 1.15)

    # Overlap breakdown
    ax = axes[1]
    sizes = [len(overlap), len(only_orig), len(only_new)]
    labels_pie = [f"Shared\n({len(overlap)})",
                  f"Only original\n({len(only_orig)})",
                  f"Only data-driven\n({len(only_new)})"]
    ax.pie(sizes, labels=labels_pie, colors=["#55A868", "#C44E52", "#4C72B0"],
           autopct="%1.0f%%", startangle=90, textprops={"fontsize": 10})
    ax.set_title("Gene Overlap:\nOriginal 352 vs Top-352 Data-driven")

    # Per-sample ratio comparison
    ax = axes[2]
    # Compute per-sample ratios for original 352
    ratios_orig = []
    for pid, gset in sample_gene_sets.items():
        n_in = len(gset & GENE_SET_352)
        ratios_orig.append(n_in / len(gset))
    ratios_orig = np.array(ratios_orig)
    # Data-driven 352
    ratios_dd = []
    for pid, gset in sample_gene_sets.items():
        n_in = len(gset & top352_data)
        ratios_dd.append(n_in / len(gset))
    ratios_dd = np.array(ratios_dd)

    bp = ax.boxplot([ratios_orig, ratios_dd, ratios_hybrid],
                    labels=["Original\n352", "Top-352\nData-driven", "Hybrid\n352"],
                    patch_artist=True)
    for patch, color in zip(bp["boxes"], ["#C44E52", "#4C72B0", "#DD8452"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.5)
    ax.set_ylabel("Per-Sample Ratio")
    ax.set_title("Per-Sample Ratio Distribution")

    fig.suptitle("Gene Set Comparison: 3 Strategies", fontsize=14, y=1.02)
    fig.tight_layout()
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)

    # ── Page 5: Diminishing returns — marginal gain per 50 genes ──
    fig, ax = plt.subplots(figsize=(10, 5))
    marginal = results_df["cohort_coverage"].diff() * 100
    ax.bar(results_df["N"].iloc[1:], marginal.iloc[1:],
           width=40, color="#8172B2", edgecolor="black", linewidth=0.3)
    ax.set_xlabel("Gene Set Size (N)")
    ax.set_ylabel("Marginal Coverage Gain (%)\n(per additional 50 genes)")
    ax.set_title("Diminishing Returns: Marginal Coverage Gain per 50 Additional Genes")
    ax.axvline(352, color="red", ls="--", alpha=0.7, label="N=352")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

    # ── Page 6: Summary table ──
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.axis("off")
    summary = [
        ["", "Original 352", "Top-352 Data-driven", "Hybrid 352"],
        ["Cohort Coverage", f"{cov_orig*100:.2f}%", f"{cov_new*100:.2f}%", f"{cov_hybrid*100:.2f}%"],
        ["Ratio Mean", f"{ratios_orig.mean():.4f}", f"{ratios_dd.mean():.4f}", f"{ratios_hybrid.mean():.4f}"],
        ["Ratio Median", f"{np.median(ratios_orig):.4f}", f"{np.median(ratios_dd):.4f}", f"{np.median(ratios_hybrid):.4f}"],
        ["Ratio Q25", f"{np.percentile(ratios_orig, 25):.4f}", f"{np.percentile(ratios_dd, 25):.4f}", f"{np.percentile(ratios_hybrid, 25):.4f}"],
        ["Ratio Q75", f"{np.percentile(ratios_orig, 75):.4f}", f"{np.percentile(ratios_dd, 75):.4f}", f"{np.percentile(ratios_hybrid, 75):.4f}"],
        ["Genes ∩ Original 352", "352", str(len(overlap)), str(len(key_352))],
        ["New Genes (not in 352)", "0", str(len(only_new)), str(remaining_budget)],
        ["", "", "", ""],
        ["Coverage Targets", "N needed", "Cohort Cov", "Median Ratio"],
    ]
    # Add target rows
    for target in [0.3, 0.4, 0.5, 0.6]:
        row = results_df[results_df["cohort_coverage"] >= target].iloc[0]
        summary.append([f"≥{target*100:.0f}%", str(int(row["N"])),
                       f"{row['cohort_coverage']*100:.1f}%", f"{row['ratio_median']:.3f}"])

    table = ax.table(cellText=summary, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)
    # Bold header row
    for j in range(4):
        table[0, j].set_text_props(fontweight="bold")
        table[9, j].set_text_props(fontweight="bold")
    ax.set_title("Gene Re-selection Strategy Comparison — Summary",
                 fontsize=14, pad=20)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

# ── Export candidate gene lists as CSV ──
output_csv = (f"{DATA_ROOT}/trimodel_self_attn_pathway_emb_gatedattn/"
              "lihc_persistent_gene_ranking.csv")
gene_coverage.to_csv(output_csv, index=False)
print(f"\nGene ranking CSV saved to: {output_csv}")
print(f"PDF saved to: {output_pdf}")
