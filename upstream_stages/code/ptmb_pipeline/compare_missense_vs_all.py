"""
compare_missense_vs_all.py
===========================
比較 Missense_Mutation only vs All Nonsynonymous（Strategy A, 01 filter）
六種癌症敘述性統計，輸出 Excel + console 表格。
"""

import pandas as pd
import numpy as np
from pathlib import Path

import os as _os  # portable paths (added for public release)
DATA_ROOT = _os.environ.get("DATA_ROOT", "external_data")  # raw TCGA / intermediate files not shipped in this repo

BASE = Path(f"{DATA_ROOT}/pTMB_pipeline")

DIR_ALL  = BASE / "output_strategyA_01"    # 先前結果：all nonsynonymous
DIR_MISS = BASE / "output_missense_only"   # 新結果：missense only

CANCERS = ["LIHC", "LUAD", "PAAD", "LGG", "GBM", "HNSC"]

METRICS = [
    ("N",                  "patient_id",      "count"),
    ("Median TMB",         "TMB",             "median"),
    ("Mean TMB",           "TMB",             "mean"),
    ("Median pTMB",        "pTMB",            "median"),
    ("Mean pTMB",          "pTMB",            "mean"),
    ("Median pTMB_frac",   "pTMB_fraction",   "median"),
    ("Mean pTMB_frac",     "pTMB_fraction",   "mean"),
    ("Median Only-Copy",   "only_copy_count", "median"),
    ("Mean Only-Copy",     "only_copy_count", "mean"),
    ("Median Multi-Copy",  "multi_copy_count","median"),
    ("Mean Multi-Copy",    "multi_copy_count","mean"),
    ("Median Loss-Prone",  "loss_prone_count","median"),
    ("Mean Loss-Prone",    "loss_prone_count","mean"),
    ("Median Clonal pTMB", "clonal_pTMB",     "median"),
    ("Mean Clonal pTMB",   "clonal_pTMB",     "mean"),
]


def calc(df: pd.DataFrame, col: str, fn: str):
    if col == "patient_id":
        return len(df)
    s = pd.to_numeric(df[col], errors="coerce").dropna()
    if len(s) == 0:
        return np.nan
    if fn == "median":
        return round(s.median(), 3)
    if fn == "mean":
        return round(s.mean(), 3)
    return np.nan


rows = []

for cancer in CANCERS:
    p_all  = DIR_ALL  / f"{cancer}_patient_pTMB.csv"
    p_miss = DIR_MISS / f"{cancer}_patient_pTMB.csv"

    if not p_all.exists():
        print(f"WARNING: {p_all} not found — skipping {cancer}")
        continue
    if not p_miss.exists():
        print(f"WARNING: {p_miss} not found — skipping {cancer}")
        continue

    df_all  = pd.read_csv(p_all)
    df_miss = pd.read_csv(p_miss)

    for label, col, fn in METRICS:
        v_all  = calc(df_all,  col, fn)
        v_miss = calc(df_miss, col, fn)

        if fn != "count" and pd.notna(v_all) and pd.notna(v_miss) and v_all != 0:
            pct_diff = round((v_miss - v_all) / v_all * 100, 1)
        else:
            pct_diff = np.nan

        rows.append({
            "Cancer":          cancer,
            "Metric":          label,
            "All Nonsynonymous": v_all,
            "Missense Only":   v_miss,
            "Diff (%)":        pct_diff,
        })

result_df = pd.DataFrame(rows)

# ── Save Excel ─────────────────────────────────────────────────────
out_excel = BASE / "output_missense_only" / "compare_missense_vs_all.xlsx"
with pd.ExcelWriter(out_excel, engine="openpyxl") as writer:
    # Wide: each cancer = one sheet
    for cancer in CANCERS:
        sub = result_df[result_df["Cancer"] == cancer].drop(columns="Cancer")
        if not sub.empty:
            sub.to_excel(writer, sheet_name=cancer, index=False)

    # Summary: pivot so cancers are columns
    for fn_label in ["N", "Median TMB", "Mean TMB",
                     "Median pTMB", "Mean pTMB",
                     "Median pTMB_frac", "Mean pTMB_frac",
                     "Median Only-Copy", "Median Multi-Copy",
                     "Median Loss-Prone", "Median Clonal pTMB"]:
        pass  # included in per-cancer sheets

    result_df.to_excel(writer, sheet_name="All_cancers", index=False)

    # Pivot: metric × cancer (Missense Only values + % diff)
    pivot_val = result_df.pivot(index="Metric", columns="Cancer",
                                values="Missense Only").reindex(
                                    [m[0] for m in METRICS])
    pivot_pct = result_df.pivot(index="Metric", columns="Cancer",
                                values="Diff (%)").reindex(
                                    [m[0] for m in METRICS])
    pivot_val.columns = [f"{c} (Missense)" for c in pivot_val.columns]
    pivot_pct.columns = [f"{c} Δ%"         for c in pivot_pct.columns]

    # interleave columns: LIHC_miss | LIHC_delta | LUAD_miss | ...
    interleaved_cols = []
    for c in CANCERS:
        mc = f"{c} (Missense)"
        dc = f"{c} Δ%"
        if mc in pivot_val.columns:
            interleaved_cols.append(mc)
        if dc in pivot_pct.columns:
            interleaved_cols.append(dc)

    pivot_combined = pd.concat([pivot_val, pivot_pct], axis=1)[interleaved_cols]
    pivot_combined.to_excel(writer, sheet_name="Pivot_MissOnly_vs_All")

print(f"Saved: {out_excel}")

# ── Console 表格 ────────────────────────────────────────────────────
print("\n" + "=" * 90)
print("  Missense Only  vs  All Nonsynonymous（Strategy A, 01 filter）")
print("=" * 90)

for cancer in CANCERS:
    sub = result_df[result_df["Cancer"] == cancer]
    if sub.empty:
        continue

    print(f"\n{'─'*80}")
    print(f"  {cancer}")
    print(f"{'─'*80}")
    print(f"  {'Metric':<26} {'All Nonsynonymous':>18} {'Missense Only':>15} {'Δ%':>8}")
    print(f"  {'-'*67}")

    for _, row in sub.iterrows():
        v_all  = row["All Nonsynonymous"]
        v_miss = row["Missense Only"]
        pct    = row["Diff (%)"]
        pct_s  = f"{pct:+.1f}%" if pd.notna(pct) else "  —"
        v_all_s  = str(v_all)  if pd.notna(v_all)  else "—"
        v_miss_s = str(v_miss) if pd.notna(v_miss) else "—"
        print(f"  {row['Metric']:<26} {v_all_s:>18} {v_miss_s:>15} {pct_s:>8}")

print("\n" + "=" * 90)
print(f"Excel 儲存：{out_excel}")
