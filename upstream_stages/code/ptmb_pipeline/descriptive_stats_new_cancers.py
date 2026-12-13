"""
descriptive_stats_new_cancers.py
=================================
針對 LGG、GBM、HNSC 三種新癌種建立敘述統計表格，
比較三種 Rule 1 整數選取策略（Min / A / B）與 ST3 Reference 的差異。

所有比較均對 ST3 取交集後進行。

指標：Median/Mean pTMB、Only-Copy、Multi-Copy、Clonal pTMB
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path

import os as _os  # portable paths (added for public release)
DATA_ROOT = _os.environ.get("DATA_ROOT", "external_data")  # raw TCGA / intermediate files not shipped in this repo

BASE     = Path(f"{DATA_ROOT}/pTMB_pipeline")
CANCERS  = ["LGG", "GBM", "HNSC"]

STRATEGY_DIRS = {
    "Min": BASE / "output_strategyMin",
    "A":   BASE / "output_strategyA",
    "B":   BASE / "output_strategyB",
}

OUR_COLS = {
    "TMB":               "TMB",
    "pTMB":              "pTMB",
    "Only-Copy":         "only_copy_count",
    "Multi-Copy":        "multi_copy_count",
    "Clonal pTMB":       "clonal_pTMB",
    "Clonal Only-Copy":  "clonal_only_copy_count",
    "Clonal Multi-Copy": "clonal_multi_copy_count",
    "pTMB Fraction":     "pTMB_fraction",
}

ST3_COLS = {
    "TMB":               "TMB",
    "pTMB":              "Persistent Mutations",
    "Only-Copy":         "Only-Copy Mutations",
    "Multi-Copy":        "Multi-Copy Mutations",
    "Clonal pTMB":       "Clonal Persistent Mutations",
    "Clonal Only-Copy":  "Clonal Only-Copy Mutations",
    "Clonal Multi-Copy": "Clonal Multi-Copy Mutations",
    "pTMB Fraction":     "pTMB_fraction",
}

REPORT_METRICS = [
    ("Median pTMB",        "pTMB",              np.median),
    ("Median Only-Copy",   "Only-Copy",          np.median),
    ("Median Multi-Copy",  "Multi-Copy",         np.median),
    ("Median Clonal pTMB", "Clonal pTMB",        np.median),
    ("Mean pTMB",          "pTMB",              np.mean),
    ("Mean Only-Copy",     "Only-Copy",          np.mean),
    ("Mean Multi-Copy",    "Multi-Copy",         np.mean),
    ("Mean Clonal pTMB",   "Clonal pTMB",        np.mean),
]

# ── 工具函式 ───────────────────────────────────────────────────────────────────

def metric_val(df, col_label, col_map, fn):
    col = col_map.get(col_label)
    if col is None or col not in df.columns:
        return float("nan")
    s = pd.to_numeric(df[col], errors="coerce").dropna()
    return round(fn(s), 3) if len(s) > 0 else float("nan")

def full_stats(df, col_label, col_map):
    col = col_map.get(col_label)
    if col is None or col not in df.columns:
        return {}
    s = pd.to_numeric(df[col], errors="coerce").dropna()
    if len(s) == 0:
        return {}
    return {
        "N":      len(s),
        "Mean":   round(s.mean(),          3),
        "Median": round(s.median(),        3),
        "SD":     round(s.std(),           3),
        "Q1":     round(s.quantile(0.25),  3),
        "Q3":     round(s.quantile(0.75),  3),
        "Min":    round(s.min(),           3),
        "Max":    round(s.max(),           3),
    }

def build_detail_table(df, col_map, source_label):
    rows = []
    for label in col_map:
        row = {"Source": source_label, "Variable": label}
        row.update(full_stats(df, label, col_map))
        if "N" in row:
            rows.append(row)
    return pd.DataFrame(rows)

# ── 載入 ST3 ──────────────────────────────────────────────────────────────────

print("Loading ST3 reference...")
st3_raw = pd.read_excel(BASE / "pTMB_result_reference.xlsx", sheet_name="ST3", header=1)
st3_raw = st3_raw.rename(columns={"Patient ID": "Patient_ID", "Tumor Type": "Tumor_Type"})
st3_raw["pTMB_fraction"] = (
    pd.to_numeric(st3_raw["Persistent Mutations"], errors="coerce") /
    pd.to_numeric(st3_raw["TMB"], errors="coerce")
)

# ── 主迴圈 ────────────────────────────────────────────────────────────────────

all_detail   = {}   # (cancer, strategy) → detail DataFrame
summary_rows = []

for cancer in CANCERS:
    print(f"\n{'='*65}\n  {cancer}\n{'='*65}")

    st3 = st3_raw[st3_raw["Tumor_Type"] == cancer].copy()
    st3_pids = set(st3["Patient_ID"])

    # 先載入各策略結果，計算交集
    dfs = {}
    dfs_ix = {}
    for strat, d in STRATEGY_DIRS.items():
        path = d / f"{cancer}_patient_pTMB.csv"
        if not path.exists():
            print(f"  WARNING: {path} not found, skipping {strat}")
            continue
        df = pd.read_csv(path)
        shared = set(df["patient_id"]) & st3_pids
        dfs[strat]    = df
        dfs_ix[strat] = df[df["patient_id"].isin(shared)].copy()

    # ST3 交集（用 Min 的交集，三個策略病人集相同）
    ref_strat = "Min" if "Min" in dfs_ix else list(dfs_ix.keys())[0]
    shared_pids = set(dfs_ix[ref_strat]["patient_id"]) & st3_pids
    st3_ix = st3[st3["Patient_ID"].isin(shared_pids)].copy()
    n_shared = len(shared_pids)

    print(f"  ST3 all: {len(st3)}  |  Intersection: {n_shared}")
    for strat, df in dfs.items():
        print(f"  Strategy {strat}: {len(df)} patients")

    # ── 詳細 stats 表 ──────────────────────────────────────────────────────
    for strat, df in dfs.items():
        df_ix = dfs_ix[strat]
        t_all = build_detail_table(df,    OUR_COLS, f"strategy{strat}_all ({len(df)} pts)")
        t_ix  = build_detail_table(df_ix, OUR_COLS, f"strategy{strat}∩ST3 ({n_shared} pts)")
        all_detail[(cancer, strat)] = pd.concat([t_all, t_ix], ignore_index=True)

    t_st3_ix  = build_detail_table(st3_ix, ST3_COLS, f"ST3∩strategyB ({n_shared} pts)")
    t_st3_all = build_detail_table(st3,    ST3_COLS, f"ST3_all ({len(st3)} pts)")
    all_detail[(cancer, "ST3")] = pd.concat([t_st3_ix, t_st3_all], ignore_index=True)

    # ── summary row ────────────────────────────────────────────────────────
    row = {
        "Cancer":         cancer,
        "N_ST3_all":      len(st3),
        "N_intersection": n_shared,
    }
    for strat, df in dfs.items():
        row[f"N_{strat}_all"] = len(df)

    for metric_label, col_label, fn in REPORT_METRICS:
        # ST3 (交集)
        row[f"{metric_label} | ST3∩strategies"] = metric_val(st3_ix, col_label, ST3_COLS, fn)
        # ST3 (全部)
        row[f"{metric_label} | ST3_all"] = metric_val(st3, col_label, ST3_COLS, fn)
        # 各策略 (交集)
        for strat in dfs_ix:
            row[f"{metric_label} | strat{strat}∩ST3"] = metric_val(dfs_ix[strat], col_label, OUR_COLS, fn)
        # 各策略 (全部)
        for strat, df in dfs.items():
            row[f"{metric_label} | strat{strat}_all"] = metric_val(df, col_label, OUR_COLS, fn)

    summary_rows.append(row)

# ── 存 Excel ──────────────────────────────────────────────────────────────────

out_excel = BASE / "descriptive_stats_new_cancers.xlsx"
with pd.ExcelWriter(out_excel, engine="openpyxl") as writer:
    # 各癌種的詳細 sheet
    for cancer in CANCERS:
        frames = []
        for strat in list(STRATEGY_DIRS.keys()) + ["ST3"]:
            key = (cancer, strat)
            if key in all_detail:
                frames.append(all_detail[key])
        if frames:
            combined = pd.concat(frames, ignore_index=True)
            combined.to_excel(writer, sheet_name=cancer, index=False)

    # Summary sheet（寬表格）
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_excel(writer, sheet_name="Summary_wide", index=False)

    # Summary sheet（長表格，方便閱讀）
    long_rows = []
    strats_available = list(STRATEGY_DIRS.keys())
    for row in summary_rows:
        cancer = row["Cancer"]
        n_shared = row["N_intersection"]
        n_st3 = row["N_ST3_all"]
        for metric_label, _, _ in REPORT_METRICS:
            long_row = {
                "Cancer": cancer,
                "N_intersection": n_shared,
                "Metric": metric_label,
                "ST3 (ref)": row.get(f"{metric_label} | ST3∩strategies"),
            }
            for strat in strats_available:
                long_row[f"Strat {strat}"] = row.get(f"{metric_label} | strat{strat}∩ST3")
            long_rows.append(long_row)
    long_df = pd.DataFrame(long_rows)
    long_df.to_excel(writer, sheet_name="Summary_long", index=False)

print(f"\nSaved: {out_excel}")

# ── 人類可讀輸出 ───────────────────────────────────────────────────────────────
print("\n" + "=" * 90)
print("  三策略 vs ST3 Reference 敘述統計比較（交集後）")
print("=" * 90)

for row in summary_rows:
    cancer   = row["Cancer"]
    n_shared = row["N_intersection"]
    n_st3    = row["N_ST3_all"]
    strats   = [s for s in STRATEGY_DIRS if f"N_{s}_all" in row]
    n_strs   = {s: row[f"N_{s}_all"] for s in strats}

    print(f"\n### {cancer}  (交集={n_shared} | ST3 all={n_st3} | " +
          " | ".join(f"strat{s} all={n_strs[s]}" for s in strats) + ")")
    print()

    # Header
    col_w = 13
    hdr_parts = [f"{'指標':<26}", f"{'ST3 (ref)':>{col_w}}"]
    for s in strats:
        hdr_parts.append(f"{f'Strat {s}':>{col_w}}")
    print("  " + "".join(hdr_parts))
    print("  " + "-" * (26 + col_w * (len(strats) + 1)))

    for metric_label, _, _ in REPORT_METRICS:
        vals = [f"{row.get(f'{metric_label} | ST3∩strategies', float('nan'))!s:>{col_w}}"]
        for s in strats:
            v = row.get(f"{metric_label} | strat{s}∩ST3", float("nan"))
            vals.append(f"{str(v):>{col_w}}")
        print(f"  {metric_label:<26}" + "".join(vals))

# ── CSV per cancer ─────────────────────────────────────────────────────────────
for cancer in CANCERS:
    frames = []
    for strat in list(STRATEGY_DIRS.keys()) + ["ST3"]:
        key = (cancer, strat)
        if key in all_detail:
            frames.append(all_detail[key])
    if frames:
        out_csv = BASE / f"descriptive_stats_{cancer}.csv"
        pd.concat(frames, ignore_index=True).to_csv(out_csv, index=False)
        print(f"Saved CSV: {out_csv}")
