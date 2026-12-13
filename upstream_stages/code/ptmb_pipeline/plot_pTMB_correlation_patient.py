"""
Generate pTMB scatter plot (patient-level) vs ST3 reference.
Mirrors the style of pTMB_correlation_plots_new.png but uses output_patient/.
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
OUTFILE = f"{BASE}/output_patient/pTMB_correlation_plots_patient.png"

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

# ── Plot config ──────────────────────────────────────────────────
CANCERS = [
    ("LIHC", "#3182bd"),
    ("PAAD", "#e6550d"),
    ("LUAD", "#31a354"),
]

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle(
    "Computed pTMB vs Reference (Niknafs et al. ST3)\n"
    "[Patient-level matching · Clopper-Pearson CI · deduplication]",
    fontsize=13, fontweight="bold", y=1.01,
)

for ax, (cancer, color) in zip(axes, CANCERS):
    # Load patient-level results
    df = pd.read_csv(f"{BASE}/output_patient/{cancer}_patient_pTMB.csv")
    df["patient_id"] = df["patient_id"].str.strip()

    # Merge with reference
    ref_c = {k: v["ref_pTMB"] for k, v in ref.items() if v["tumor_type"] == cancer}
    df["ref_pTMB"] = df["patient_id"].map(ref_c)
    df = df.dropna(subset=["ref_pTMB", "pTMB"])
    df = df[(df["ref_pTMB"] >= 0) & (df["pTMB"] >= 0)]

    x = df["ref_pTMB"].values
    y = df["pTMB"].values
    n = len(x)

    # Statistics
    pearson_r, pearson_p = stats.pearsonr(x, y)
    spearman_r, spearman_p = stats.spearmanr(x, y)
    p_val = min(pearson_p, spearman_p)
    p_str = "p < 0.001" if p_val < 0.001 else f"p = {p_val:.3f}"
    mae = float(np.mean(np.abs(y - x)))

    # Regression line
    slope, intercept, *_ = stats.linregress(x, y)
    x_line = np.linspace(x.min(), x.max(), 300)
    y_line = slope * x_line + intercept

    # Diagonal y = x
    xy_max = max(x.max(), y.max()) * 1.05
    xy_min = 0

    # Plot
    ax.scatter(x, y, alpha=0.35, s=20, color=color, edgecolors="none")
    ax.plot(x_line, y_line, color=color, linewidth=2,
            label=f"Regression (slope={slope:.2f})")
    ax.plot([xy_min, xy_max], [xy_min, xy_max],
            color="black", linestyle="--", linewidth=1.2, alpha=0.6, label="y = x")

    ax.set_xlim(xy_min, xy_max)
    ax.set_ylim(xy_min, xy_max)
    ax.set_xlabel("Reference pTMB (ST3)", fontsize=11)
    ax.set_ylabel("Computed pTMB", fontsize=11)
    ax.set_title(cancer, fontsize=13, fontweight="bold", color=color)
    ax.set_facecolor("#f7f7f7")
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)

    # Stats box
    stats_text = (
        f"Pearson r = {pearson_r:.4f}\n"
        f"Spearman ρ = {spearman_r:.4f}\n"
        f"{p_str}\n"
        f"MAE = {mae:.2f}\n"
        f"n = {n}"
    )
    ax.text(0.03, 0.97, stats_text, transform=ax.transAxes,
            verticalalignment="top", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.8))

    ax.legend(loc="lower right", fontsize=9)

plt.tight_layout()
plt.savefig(OUTFILE, dpi=150, bbox_inches="tight")
print(f"Saved: {OUTFILE}")
