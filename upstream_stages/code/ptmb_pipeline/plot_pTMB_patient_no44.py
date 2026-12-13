"""
Patient-level pTMB correlation plot, LUAD with TCGA-44-* excluded.
Mirrors the exact style of pTMB_correlation_plots_patient.png.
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
OUTFILE = f"{BASE}/output_patient_no44/pTMB_correlation_plots_patient_no44.png"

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

def load_and_merge(csv_path, cancer):
    df = pd.read_csv(csv_path)
    df["patient_id"] = df["patient_id"].str.strip()
    ref_c = {k: v["ref_pTMB"] for k, v in ref.items() if v["tumor_type"] == cancer}
    df["ref_pTMB"] = df["patient_id"].map(ref_c)
    df = df.dropna(subset=["ref_pTMB", "pTMB"])
    return df[(df["ref_pTMB"] >= 0) & (df["pTMB"] >= 0)]

# LIHC & PAAD from original patient-level output; LUAD from no-44 output
datasets = [
    ("LIHC", "#3182bd", load_and_merge(f"{BASE}/output_patient/LIHC_patient_pTMB.csv", "LIHC")),
    ("PAAD", "#e6550d", load_and_merge(f"{BASE}/output_patient/PAAD_patient_pTMB.csv", "PAAD")),
    ("LUAD", "#31a354", load_and_merge(f"{BASE}/output_patient_no44/LUAD_patient_pTMB.csv", "LUAD")),
]

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle(
    "Computed pTMB vs Reference (Niknafs et al. ST3)\n"
    "[Patient-level matching · Clopper-Pearson CI · deduplication · LUAD excl. TCGA-44-*]",
    fontsize=13, fontweight="bold", y=1.01,
)

for ax, (cancer, color, df) in zip(axes, datasets):
    x = df["ref_pTMB"].values
    y = df["pTMB"].values
    n = len(x)

    pearson_r, pearson_p = stats.pearsonr(x, y)
    spearman_r, _        = stats.spearmanr(x, y)
    p_str = "p < 0.001" if pearson_p < 0.001 else f"p = {pearson_p:.3f}"
    mae   = float(np.mean(np.abs(y - x)))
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
    ax.set_xlabel("Reference pTMB (ST3)", fontsize=11)
    ax.set_ylabel("Computed pTMB", fontsize=11)
    ax.set_title(cancer, fontsize=13, fontweight="bold", color=color)
    ax.set_facecolor("#f7f7f7")
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)

    ax.text(0.03, 0.97,
            f"Pearson r = {pearson_r:.4f}\n"
            f"Spearman ρ = {spearman_r:.4f}\n"
            f"{p_str}\n"
            f"MAE = {mae:.2f}\n"
            f"n = {n}",
            transform=ax.transAxes, verticalalignment="top", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.8))

    ax.legend(loc="lower right", fontsize=9)

plt.tight_layout()
plt.savefig(OUTFILE, dpi=150, bbox_inches="tight")
print(f"Saved: {OUTFILE}")
