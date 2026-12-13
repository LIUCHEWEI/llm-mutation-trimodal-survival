"""
Compare pTMB results after removing TCGA-44-* batch from LUAD.
Generates a 2-row × 3-col figure:
  Row 1: sample-level (output_new_no44)
  Row 2: patient-level (output_patient_no44)
  Cols: LIHC (uses original output), PAAD (uses original output), LUAD-no44
"""

import csv, io
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

import os as _os  # portable paths (added for public release)
DATA_ROOT = _os.environ.get("DATA_ROOT", "external_data")  # raw TCGA / intermediate files not shipped in this repo

BASE    = f"{DATA_ROOT}/pTMB_pipeline"
REF_CSV = "/tmp/ST3_reference.csv"

# ── Load ST3 reference ───────────────────────────────────────────
with open(REF_CSV) as f:
    lines = f.readlines()
reader = csv.DictReader(io.StringIO(lines[1] + "".join(lines[2:])))
ref = {}
for row in reader:
    pid = (row["Patient ID"] or "").strip()
    if not pid:
        continue
    try:
        pTMB = float(row["Persistent Mutations"])
    except (ValueError, TypeError):
        continue
    ref[pid] = {"tumor_type": (row["Tumor Type"] or "").strip(), "ref_pTMB": pTMB}

def load_and_merge(csv_path, id_col, cancer):
    df = pd.read_csv(csv_path)
    df[id_col] = df[id_col].str.strip()
    ref_c = {k: v["ref_pTMB"] for k, v in ref.items() if v["tumor_type"] == cancer}
    df["ref_pTMB"] = df[id_col].map(ref_c)
    df = df.dropna(subset=["ref_pTMB", "pTMB"])
    return df[(df["ref_pTMB"] >= 0) & (df["pTMB"] >= 0)]

def draw_panel(ax, x, y, color, cancer_label):
    n = len(x)
    pearson_r, pearson_p = stats.pearsonr(x, y)
    spearman_r, _ = stats.spearmanr(x, y)
    p_str = "p < 0.001" if pearson_p < 0.001 else f"p = {pearson_p:.3f}"
    mae = float(np.mean(np.abs(y - x)))
    slope, intercept, *_ = stats.linregress(x, y)

    xy_max = max(x.max(), y.max()) * 1.05
    x_line = np.linspace(0, xy_max, 300)

    ax.scatter(x, y, alpha=0.35, s=20, color=color, edgecolors="none")
    ax.plot(x_line, slope * x_line + intercept, color=color, linewidth=2,
            label=f"Regression (slope={slope:.2f})")
    ax.plot([0, xy_max], [0, xy_max], color="black", linestyle="--",
            linewidth=1.2, alpha=0.6, label="y = x")
    ax.set_xlim(0, xy_max)
    ax.set_ylim(0, xy_max)
    ax.set_xlabel("Reference pTMB (ST3)", fontsize=10)
    ax.set_ylabel("Computed pTMB", fontsize=10)
    ax.set_facecolor("#f7f7f7")
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
    ax.text(0.03, 0.97,
            f"Pearson r = {pearson_r:.4f}\nSpearman ρ = {spearman_r:.4f}\n"
            f"{p_str}\nMAE = {mae:.2f}\nn = {n}",
            transform=ax.transAxes, verticalalignment="top", fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.8))
    ax.legend(loc="lower right", fontsize=8.5)
    return pearson_r, spearman_r, mae, slope, n

# ── Data ─────────────────────────────────────────────────────────
# Row 1: sample-level (LIHC/PAAD from output_new, LUAD from output_new_no44)
samp_lihc = load_and_merge(f"{BASE}/output_new/LIHC_sample_pTMB.csv",  "patient_id", "LIHC")
samp_paad = load_and_merge(f"{BASE}/output_new/PAAD_sample_pTMB.csv",  "patient_id", "PAAD")
samp_luad = load_and_merge(f"{BASE}/output_new_no44/LUAD_sample_pTMB.csv", "patient_id", "LUAD")

# Row 2: patient-level
pat_lihc  = load_and_merge(f"{BASE}/output_patient/LIHC_patient_pTMB.csv", "patient_id", "LIHC")
pat_paad  = load_and_merge(f"{BASE}/output_patient/PAAD_patient_pTMB.csv", "patient_id", "PAAD")
pat_luad  = load_and_merge(f"{BASE}/output_patient_no44/LUAD_patient_pTMB.csv", "patient_id", "LUAD")

CANCERS = [
    ("LIHC", "#3182bd", samp_lihc, pat_lihc),
    ("PAAD", "#e6550d", samp_paad, pat_paad),
    ("LUAD (excl. TCGA-44)", "#31a354", samp_luad, pat_luad),
]

fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle(
    "Computed pTMB vs Reference (Niknafs et al. ST3)\n"
    "LUAD: TCGA-44-* batch excluded",
    fontsize=13, fontweight="bold", y=1.01,
)

row_labels = ["Sample-level matching", "Patient-level matching"]
for row_idx, row_label in enumerate(row_labels):
    axes[row_idx, 0].set_ylabel(f"{row_label}\n\nComputed pTMB", fontsize=10)

for col_idx, (cancer, color, samp_df, pat_df) in enumerate(CANCERS):
    # Row 0: sample-level
    ax = axes[0, col_idx]
    ax.set_title(cancer, fontsize=12, fontweight="bold", color=color)
    draw_panel(ax, samp_df["ref_pTMB"].values, samp_df["pTMB"].values, color, cancer)

    # Row 1: patient-level
    ax = axes[1, col_idx]
    draw_panel(ax, pat_df["ref_pTMB"].values, pat_df["pTMB"].values, color, cancer)

# Row labels on left
for row_idx, label in enumerate(row_labels):
    axes[row_idx, 0].set_ylabel(f"Computed pTMB", fontsize=10)
    fig.text(0.01, 0.73 - row_idx * 0.46, label,
             fontsize=11, fontweight="bold", va="center", rotation=90)

plt.tight_layout()
outfile = f"{BASE}/output_new_no44/pTMB_correlation_plots_no44.png"
plt.savefig(outfile, dpi=150, bbox_inches="tight")
print(f"Saved: {outfile}")
