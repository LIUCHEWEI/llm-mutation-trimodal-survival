#!/usr/bin/env python3
"""
Comprehensive evaluation of all 18 strategy combinations vs ST3 reference.
Dimensions: 3 variant filters × 2 CI methods × 3 Rule-1 strategies
"""
import pandas as pd
import numpy as np
from scipy import stats
import warnings

import os as _os  # portable paths (added for public release)
DATA_ROOT = _os.environ.get("DATA_ROOT", "external_data")  # raw TCGA / intermediate files not shipped in this repo
warnings.filterwarnings("ignore")

PYTHON_BIN = "python"
BASE = f"{DATA_ROOT}/pTMB_pipeline"
CANCERS = ["LIHC", "LUAD", "PAAD", "LGG", "GBM", "HNSC"]

# ── Directory map ──────────────────────────────────────────────────────────────
CONFIGS = {
    ("CP",    "AllNonsyn"): {
        "Min": f"{BASE}/results_CP_3strat_6cancer_20260513/output_strategyMin",
        "A":   f"{BASE}/results_CP_3strat_6cancer_20260513/output_strategyA",
        "B":   f"{BASE}/results_CP_3strat_6cancer_20260513/output_strategyB",
    },
    ("Bayes", "AllNonsyn"): {
        "Min": f"{BASE}/results_Bayes_3strat_6cancer_20260513/output_strategyMin",
        "A":   f"{BASE}/results_Bayes_3strat_6cancer_20260513/output_strategyA",
        "B":   f"{BASE}/results_Bayes_3strat_6cancer_20260513/output_strategyB",
    },
    ("CP",    "Missense"): {
        "Min": f"{BASE}/output_strategyMin_missense",
        "A":   f"{BASE}/output_strategyA_missense",
        "B":   f"{BASE}/output_strategyB_missense",
    },
    ("Bayes", "Missense"): {
        "Min": f"{BASE}/output_strategyMin_Bayes_missense",
        "A":   f"{BASE}/output_strategyA_Bayes_missense",
        "B":   f"{BASE}/output_strategyB_Bayes_missense",
    },
    ("CP",    "NoNonsense"): {
        "Min": f"{BASE}/output_strategyMin_no_nonsense",
        "A":   f"{BASE}/output_strategyA_no_nonsense",
        "B":   f"{BASE}/output_strategyB_no_nonsense",
    },
    ("Bayes", "NoNonsense"): {
        "Min": f"{BASE}/output_strategyMin_Bayes_no_nonsense",
        "A":   f"{BASE}/output_strategyA_Bayes_no_nonsense",
        "B":   f"{BASE}/output_strategyB_Bayes_no_nonsense",
    },
}

# ── Load ST3 ───────────────────────────────────────────────────────────────────
st3 = pd.read_excel(f"{BASE}/pTMB_result_reference.xlsx", sheet_name="ST3", header=1)
st3 = st3.rename(columns={"Patient ID": "patient_id", "Tumor Type": "Tumor_Type"})
st3 = st3.dropna(subset=["patient_id"])

def load_our(path, cancer):
    try:
        df = pd.read_csv(f"{path}/{cancer}_patient_pTMB.csv")
        return df[["patient_id", "pTMB", "only_copy_count", "multi_copy_count", "clonal_pTMB"]]
    except Exception:
        return None

def compute_metrics(x, y):
    """x = ST3 ref, y = computed"""
    if len(x) < 5:
        return dict(n=len(x), pearson_r=np.nan, spearman_r=np.nan, mae=np.nan,
                    rmse=np.nan, median_diff=np.nan, mean_diff=np.nan)
    pr, pp = stats.pearsonr(x, y)
    sr, sp = stats.spearmanr(x, y)
    diff = y - x
    return dict(
        n=len(x),
        pearson_r=round(pr, 4),
        spearman_r=round(sr, 4),
        mae=round(np.mean(np.abs(diff)), 3),
        rmse=round(np.sqrt(np.mean(diff**2)), 3),
        median_diff=round(np.median(diff), 3),
        mean_diff=round(np.mean(diff), 3),
    )

# ── Main evaluation ────────────────────────────────────────────────────────────
records = []
for (ci, vf), strat_dirs in CONFIGS.items():
    for strat, path in strat_dirs.items():
        for cancer in CANCERS:
            our = load_our(path, cancer)
            if our is None:
                continue
            st3c = st3[st3["Tumor_Type"] == cancer][["patient_id", "Persistent Mutations"]].dropna()
            merged = our.merge(st3c, on="patient_id", how="inner")
            if len(merged) == 0:
                continue
            m = compute_metrics(merged["Persistent Mutations"].values, merged["pTMB"].values)
            records.append({
                "CI": ci, "VariantFilter": vf, "Strategy": strat, "Cancer": cancer,
                **m
            })

df = pd.DataFrame(records)

# ── Per-combination aggregate (across 6 cancers) ──────────────────────────────
agg = df.groupby(["CI", "VariantFilter", "Strategy"]).agg(
    total_n=("n", "sum"),
    mean_pearson_r=("pearson_r", "mean"),
    mean_spearman_r=("spearman_r", "mean"),
    mean_mae=("mae", "mean"),
    mean_rmse=("rmse", "mean"),
    mean_median_diff=("median_diff", "mean"),
    mean_abs_mean_diff=("mean_diff", lambda x: np.mean(np.abs(x))),
).reset_index().sort_values("mean_pearson_r", ascending=False)

print("=" * 90)
print("AGGREGATE METRICS ACROSS 6 CANCERS (sorted by mean Pearson r)")
print("=" * 90)
pd.set_option("display.width", 200)
pd.set_option("display.float_format", "{:.4f}".format)
print(agg.to_string(index=False))

# ── Per-cancer breakdown for top combinations ──────────────────────────────────
print("\n" + "=" * 90)
print("PER-CANCER PEARSON r  (rows = combination, cols = cancer)")
print("=" * 90)
pivot_r = df.pivot_table(index=["CI", "VariantFilter", "Strategy"],
                          columns="Cancer", values="pearson_r").reset_index()
pivot_r["MEAN"] = pivot_r[CANCERS].mean(axis=1)
pivot_r = pivot_r.sort_values("MEAN", ascending=False)
print(pivot_r.to_string(index=False))

print("\n" + "=" * 90)
print("PER-CANCER MAE (lower = better)")
print("=" * 90)
pivot_mae = df.pivot_table(index=["CI", "VariantFilter", "Strategy"],
                            columns="Cancer", values="mae").reset_index()
pivot_mae["MEAN"] = pivot_mae[CANCERS].mean(axis=1)
pivot_mae = pivot_mae.sort_values("MEAN", ascending=True)
print(pivot_mae.to_string(index=False))

print("\n" + "=" * 90)
print("PER-CANCER MEDIAN DIFF (computed - ST3, ideal = 0)")
print("=" * 90)
pivot_diff = df.pivot_table(index=["CI", "VariantFilter", "Strategy"],
                             columns="Cancer", values="median_diff").reset_index()
pivot_diff["MEAN_ABS"] = pivot_diff[CANCERS].abs().mean(axis=1)
pivot_diff = pivot_diff.sort_values("MEAN_ABS", ascending=True)
print(pivot_diff.to_string(index=False))

print("\n" + "=" * 90)
print("PER-CANCER SPEARMAN rho")
print("=" * 90)
pivot_sp = df.pivot_table(index=["CI", "VariantFilter", "Strategy"],
                           columns="Cancer", values="spearman_r").reset_index()
pivot_sp["MEAN"] = pivot_sp[CANCERS].mean(axis=1)
pivot_sp = pivot_sp.sort_values("MEAN", ascending=False)
print(pivot_sp.to_string(index=False))

# ── Rank scoring ───────────────────────────────────────────────────────────────
print("\n" + "=" * 90)
print("COMPOSITE RANK SCORE (lower = better)")
print("  score = rank(MAE) + rank(-Pearson_r) + rank(|mean_diff|)")
print("=" * 90)
score_df = agg.copy()
score_df["rank_mae"]  = score_df["mean_mae"].rank()
score_df["rank_r"]    = score_df["mean_pearson_r"].rank(ascending=False)
score_df["rank_diff"] = score_df["mean_abs_mean_diff"].rank()
score_df["composite"] = score_df["rank_mae"] + score_df["rank_r"] + score_df["rank_diff"]
score_df = score_df[["CI", "VariantFilter", "Strategy", "mean_pearson_r",
                      "mean_mae", "mean_abs_mean_diff", "composite"]].sort_values("composite")
print(score_df.to_string(index=False))
