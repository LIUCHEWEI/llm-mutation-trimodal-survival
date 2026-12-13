"""
plot_pTMB_correlation_new_cancers.py
=====================================
Strategy B 計算結果 vs ST3 Reference correlation plot
對象：LGG, GBM, HNSC
圖風格與 output_patient/pTMB_correlation_plots_patient.png 一致
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path

import os as _os  # portable paths (added for public release)
DATA_ROOT = _os.environ.get("DATA_ROOT", "external_data")  # raw TCGA / intermediate files not shipped in this repo

BASE    = Path(f"{DATA_ROOT}/pTMB_pipeline")
STRATB  = BASE / "output_strategyB"
OUTFILE = STRATB / "pTMB_correlation_plots_strategyB_new_cancers.png"

# ── 載入 ST3 ──────────────────────────────────────────────────────
print("Loading ST3 reference...")
st3_raw = pd.read_excel(BASE / "pTMB_result_reference.xlsx", sheet_name="ST3", header=1)
st3_raw = st3_raw.rename(columns={
    "Patient ID":           "Patient_ID",
    "Tumor Type":           "Tumor_Type",
    "Persistent Mutations": "ref_pTMB",
})
st3_raw["ref_pTMB"] = pd.to_numeric(st3_raw["ref_pTMB"], errors="coerce")

# ── 癌種設定 ──────────────────────────────────────────────────────
CANCERS = [
    ("LGG",  "#756bb1"),   # 紫色
    ("GBM",  "#e6550d"),   # 橘紅
    ("HNSC", "#31a354"),   # 綠色
]

# ── 繪圖 ──────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle(
    "Computed pTMB vs Reference (Niknafs et al. ST3)\n"
    "[Strategy B · Patient-level matching · Clopper-Pearson CI]",
    fontsize=13, fontweight="bold", y=1.01,
)

for ax, (cancer, color) in zip(axes, CANCERS):
    # 載入 strategy B 結果
    df = pd.read_csv(STRATB / f"{cancer}_patient_pTMB.csv")
    df["patient_id"] = df["patient_id"].str.strip()

    # 取 ST3 該癌種資料
    st3_c = st3_raw[st3_raw["Tumor_Type"] == cancer][["Patient_ID", "ref_pTMB"]].copy()
    st3_c = st3_c.dropna(subset=["ref_pTMB"])

    # 交集 merge
    df = df.merge(st3_c, left_on="patient_id", right_on="Patient_ID", how="inner")
    df = df.dropna(subset=["ref_pTMB", "pTMB"])
    df = df[(df["ref_pTMB"] >= 0) & (df["pTMB"] >= 0)]

    x = df["ref_pTMB"].values
    y = df["pTMB"].values
    n = len(x)

    print(f"  {cancer}: n = {n}")

    # 統計
    pearson_r,  pearson_p  = stats.pearsonr(x, y)
    spearman_r, spearman_p = stats.spearmanr(x, y)
    p_val = min(pearson_p, spearman_p)
    p_str = "p < 0.001" if p_val < 0.001 else f"p = {p_val:.3f}"
    mae   = float(np.mean(np.abs(y - x)))

    # 回歸線
    slope, intercept, *_ = stats.linregress(x, y)
    x_line = np.linspace(x.min(), x.max(), 300)
    y_line = slope * x_line + intercept

    # 軸範圍（統一 x / y 上限，留 5% 空間）
    xy_max = max(x.max(), y.max()) * 1.05
    xy_min = 0

    # 散點
    ax.scatter(x, y, alpha=0.35, s=20, color=color, edgecolors="none")
    ax.plot(x_line, y_line, color=color, linewidth=2,
            label=f"Regression (slope={slope:.2f})")
    ax.plot([xy_min, xy_max], [xy_min, xy_max],
            color="black", linestyle="--", linewidth=1.2, alpha=0.6, label="y = x")

    ax.set_xlim(xy_min, xy_max)
    ax.set_ylim(xy_min, xy_max)
    ax.set_xlabel("Reference pTMB (ST3)", fontsize=11)
    ax.set_ylabel("Computed pTMB (Strategy B)", fontsize=11)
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
print(f"\nSaved: {OUTFILE}")
