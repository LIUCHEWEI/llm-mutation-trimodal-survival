"""
plot_correlation_3strategies.py
================================
每種癌症生成一張圖，含三個子圖（Strategy Min / A / B vs ST3 ref）。
同一癌症的三張子圖共用相同 x/y 軸範圍，確保視覺可比性。
使用 sample_type==01 修正後的結果（output_strategy*_01/）。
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

BASE   = Path(f"{DATA_ROOT}/pTMB_pipeline")
OUTDIR = BASE / "correlation_plots_3strategies"
OUTDIR.mkdir(exist_ok=True)

STRATEGY_DIRS = {
    "Min": BASE / "output_strategyMin_01",
    "A":   BASE / "output_strategyA_01",
    "B":   BASE / "output_strategyB_01",
}
STRATEGY_LABELS = {
    "Min": "Strategy Min (最小整數)",
    "A":   "Strategy A  (最大整數)",
    "B":   "Strategy B  (最接近中點)",
}

CANCERS = {
    "LIHC": "#3182bd",
    "LUAD": "#31a354",
    "PAAD": "#e6550d",
    "LGG":  "#756bb1",
    "GBM":  "#de2d26",
    "HNSC": "#2ca25f",
}

# ── 載入 ST3 ──────────────────────────────────────────────────────
print("Loading ST3 reference...")
st3_raw = pd.read_excel(BASE / "pTMB_result_reference.xlsx", sheet_name="ST3", header=1)
st3_raw = st3_raw.rename(columns={
    "Patient ID":           "Patient_ID",
    "Tumor Type":           "Tumor_Type",
    "Persistent Mutations": "ref_pTMB",
})
st3_raw["ref_pTMB"] = pd.to_numeric(st3_raw["ref_pTMB"], errors="coerce")

# ── 每種癌症一張圖 ────────────────────────────────────────────────
for cancer, color in CANCERS.items():
    print(f"\nPlotting {cancer}...")

    st3_c = (st3_raw[st3_raw["Tumor_Type"] == cancer]
             [["Patient_ID", "ref_pTMB"]]
             .dropna(subset=["ref_pTMB"]))

    # 先收集三個策略的 merged data，計算共用軸範圍
    merged_data = {}
    for strat, d in STRATEGY_DIRS.items():
        p = d / f"{cancer}_patient_pTMB.csv"
        if not p.exists():
            print(f"  WARNING: {p} not found")
            continue
        df = pd.read_csv(p)
        df = df.merge(st3_c, left_on="patient_id", right_on="Patient_ID", how="inner")
        df = df.dropna(subset=["ref_pTMB", "pTMB"])
        df = df[(df["ref_pTMB"] >= 0) & (df["pTMB"] >= 0)]
        merged_data[strat] = df

    if not merged_data:
        print(f"  No data for {cancer}, skipping")
        continue

    # 共用軸上限：取所有策略的 x/y 最大值 + 5%
    all_vals = np.concatenate([
        np.concatenate([d["ref_pTMB"].values, d["pTMB"].values])
        for d in merged_data.values()
    ])
    axis_max = all_vals.max() * 1.05
    axis_min = 0

    # ── 繪製 1×3 子圖 ─────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(
        f"{cancer}  —  Computed pTMB vs Reference (Niknafs et al. ST3)\n"
        f"[Sample Type 01 only · Patient-level · Clopper-Pearson CI]",
        fontsize=13, fontweight="bold", y=1.01,
    )

    for ax, strat in zip(axes, ["Min", "A", "B"]):
        if strat not in merged_data:
            ax.set_visible(False)
            continue

        df = merged_data[strat]
        x  = df["ref_pTMB"].values
        y  = df["pTMB"].values
        n  = len(x)

        # 統計
        pearson_r,  pearson_p  = stats.pearsonr(x, y)
        spearman_r, spearman_p = stats.spearmanr(x, y)
        p_val = min(pearson_p, spearman_p)
        p_str = "p < 0.001" if p_val < 0.001 else f"p = {p_val:.3f}"
        mae   = float(np.mean(np.abs(y - x)))

        # 回歸線（只在資料範圍內延伸）
        slope, intercept, *_ = stats.linregress(x, y)
        x_line = np.linspace(x.min(), x.max(), 300)
        y_line = slope * x_line + intercept

        # 散點
        ax.scatter(x, y, alpha=0.35, s=20, color=color, edgecolors="none")
        ax.plot(x_line, y_line, color=color, linewidth=2,
                label=f"Regression (slope={slope:.2f})")
        ax.plot([axis_min, axis_max], [axis_min, axis_max],
                color="black", linestyle="--", linewidth=1.2, alpha=0.6, label="y = x")

        # 共用軸範圍
        ax.set_xlim(axis_min, axis_max)
        ax.set_ylim(axis_min, axis_max)

        ax.set_xlabel("Reference pTMB (ST3)", fontsize=11)
        ax.set_ylabel("Computed pTMB", fontsize=11)
        ax.set_title(STRATEGY_LABELS[strat], fontsize=12, fontweight="bold", color=color)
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
    outfile = OUTDIR / f"{cancer}_correlation_3strategies.png"
    plt.savefig(outfile, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {outfile}")

print(f"\nAll plots saved to: {OUTDIR}")
