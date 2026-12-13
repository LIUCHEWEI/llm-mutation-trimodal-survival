"""
plot_missense_CI_comparison.py
================================
Missense Only 結果：Clopper-Pearson vs Bayesian × 3 strategies correlation plots
每種癌症一張 PNG（2 rows × 3 cols = 6 subplots），六種癌症共六張。
同一張圖內所有子圖共用相同 x/y 軸範圍（可視化一致性）。
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy import stats
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path

import os as _os  # portable paths (added for public release)
DATA_ROOT = _os.environ.get("DATA_ROOT", "external_data")  # raw TCGA / intermediate files not shipped in this repo

BASE   = Path(f"{DATA_ROOT}/pTMB_pipeline")
OUTDIR = BASE / "correlation_plots_missense_CI"
OUTDIR.mkdir(exist_ok=True)

# ── 資料來源目錄 ──────────────────────────────────────────────────
CONFIGS = {
    "CP": {
        "label":  "Clopper-Pearson CI",
        "color":  "#cc2222",
        "dirs": {
            "Min": BASE / "output_strategyMin_missense",
            "A":   BASE / "output_strategyA_missense",
            "B":   BASE / "output_strategyB_missense",
        },
    },
    "Bayes": {
        "label":  "Bayesian CI (flat prior)",
        "color":  "#1a6faf",
        "dirs": {
            "Min": BASE / "output_strategyMin_Bayes_missense",
            "A":   BASE / "output_strategyA_Bayes_missense",
            "B":   BASE / "output_strategyB_Bayes_missense",
        },
    },
}

STRATEGIES = ["Min", "A", "B"]
STRATEGY_LABELS = {
    "Min": "Strategy Min  (smallest int in CI)",
    "A":   "Strategy A  (largest int in CI)",
    "B":   "Strategy B  (int closest to mid)",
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


def load_merged(cancer, method_key, strat, st3_c):
    d   = CONFIGS[method_key]["dirs"][strat]
    p   = d / f"{cancer}_patient_pTMB.csv"
    if not p.exists():
        return None
    df  = pd.read_csv(p)
    df  = df.merge(st3_c, left_on="patient_id", right_on="Patient_ID", how="inner")
    df  = df.dropna(subset=["ref_pTMB", "pTMB"])
    df  = df[(df["ref_pTMB"] >= 0) & (df["pTMB"] >= 0)]
    return df


def nice_upper(v):
    """Round up to a nice tick ceiling for axis limits."""
    for step in [50, 100, 200, 250, 500, 1000, 2000]:
        if v <= step * 10:
            return int(np.ceil(v / step) * step)
    return int(np.ceil(v / 5000) * 5000)


# ── 每種癌症一張圖 ────────────────────────────────────────────────
for cancer, cancer_color in CANCERS.items():
    print(f"\nPlotting {cancer}...")

    st3_c = (st3_raw[st3_raw["Tumor_Type"] == cancer]
             [["Patient_ID", "ref_pTMB"]]
             .dropna(subset=["ref_pTMB"]))

    # 預載所有 6 個子圖的 merged data
    data_grid = {}   # (method_key, strat) -> df or None
    for mk in ["CP", "Bayes"]:
        for strat in STRATEGIES:
            df = load_merged(cancer, mk, strat, st3_c)
            data_grid[(mk, strat)] = df
            if df is not None:
                print(f"  {mk} {strat}: n={len(df)}")

    # 共用軸上限：所有 6 子圖的 x/y 最大值
    all_vals = []
    for df in data_grid.values():
        if df is not None:
            all_vals.extend(df["ref_pTMB"].values)
            all_vals.extend(df["pTMB"].values)
    if not all_vals:
        print(f"  No data for {cancer}, skipping")
        continue

    xy_max  = nice_upper(max(all_vals) * 1.05)
    xy_min  = 0
    tick_step = nice_upper(xy_max / 5)
    ticks   = list(range(0, xy_max + 1, tick_step))

    # ── 畫布 ─────────────────────────────────────────────────────
    fig, axes = plt.subplots(
        2, 3,
        figsize=(18, 12),
        constrained_layout=True,
    )

    fig.suptitle(
        f"{cancer}  —  Computed pTMB vs Reference (Niknafs et al. ST3)  [Missense Only]\n"
        f"[Sample Type 01 · Patient-level · CP vs Bayesian CI]",
        fontsize=13, fontweight="bold",
    )

    for row_idx, mk in enumerate(["CP", "Bayes"]):
        method_color = CONFIGS[mk]["color"]

        for col_idx, strat in enumerate(STRATEGIES):
            ax  = axes[row_idx][col_idx]
            df  = data_grid[(mk, strat)]

            ax.set_facecolor("#f7f7f7")
            ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5, color="white")

            ax.set_title(
                STRATEGY_LABELS[strat],
                fontsize=11, fontweight="bold", color=method_color, pad=6,
            )

            ax.set_xlim(xy_min, xy_max)
            ax.set_ylim(xy_min, xy_max)
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
            ax.tick_params(labelsize=9)

            ax.set_xlabel("Reference pTMB (ST3)", fontsize=10)
            if col_idx == 0:
                ax.set_ylabel(
                    f"{CONFIGS[mk]['label']}\n\nComputed pTMB",
                    fontsize=10, color=method_color,
                )
            else:
                ax.set_ylabel("Computed pTMB", fontsize=10)

            # y=x 參考線
            ax.plot([xy_min, xy_max], [xy_min, xy_max],
                    color="black", linestyle="--", linewidth=1.2,
                    alpha=0.55, label="y = x", zorder=2)

            if df is None or len(df) < 3:
                ax.text(0.5, 0.5, "No data", transform=ax.transAxes,
                        ha="center", va="center", fontsize=12, color="gray")
                continue

            x = df["ref_pTMB"].values
            y = df["pTMB"].values
            n = len(x)

            # 統計
            pearson_r,  pearson_p  = stats.pearsonr(x, y)
            spearman_r, spearman_p = stats.spearmanr(x, y)
            p_val  = min(pearson_p, spearman_p)
            p_str  = "p < 0.001" if p_val < 0.001 else f"p = {p_val:.3f}"
            mae    = float(np.mean(np.abs(y - x)))

            # 回歸線
            slope, intercept, *_ = stats.linregress(x, y)
            x_line = np.array([xy_min, xy_max])
            y_line = slope * x_line + intercept

            # 散點
            ax.scatter(x, y, alpha=0.35, s=18,
                       color=method_color, edgecolors="none", zorder=3)

            # 回歸線
            ax.plot(x_line, y_line, color=method_color, linewidth=2,
                    label=f"Regression (slope={slope:.2f})", zorder=4)

            # stats box（左上）
            stats_text = (
                f"Pearson r = {pearson_r:.4f}\n"
                f"Spearman ρ = {spearman_r:.4f}\n"
                f"{p_str}\n"
                f"MAE = {mae:.2f}\n"
                f"n = {n}"
            )
            ax.text(
                0.03, 0.97, stats_text,
                transform=ax.transAxes,
                verticalalignment="top", fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.4",
                          facecolor="white", edgecolor="#cccccc", alpha=0.9),
            )

            ax.legend(loc="lower right", fontsize=8.5, framealpha=0.85)

    out_path = OUTDIR / f"{cancer}_missense_CI_comparison.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")

print(f"\nAll done. Output directory: {OUTDIR}")
