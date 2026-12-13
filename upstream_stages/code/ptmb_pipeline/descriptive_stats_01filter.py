"""
descriptive_stats_01filter.py
==============================
針對 sample_type==01 修正後的全 6 種癌症結果，
比較三種 Rule 1 策略（Min / A / B）與 ST3 Reference。
每個癌症輸出一張表，格式如附圖。
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path

import os as _os  # portable paths (added for public release)
DATA_ROOT = _os.environ.get("DATA_ROOT", "external_data")  # raw TCGA / intermediate files not shipped in this repo

BASE = Path(f"{DATA_ROOT}/pTMB_pipeline")

STRATEGY_DIRS = {
    "Min": BASE / "output_strategyMin_01",
    "A":   BASE / "output_strategyA_01",
    "B":   BASE / "output_strategyB_01",
}

CANCERS = ["LIHC", "LUAD", "PAAD", "LGG", "GBM", "HNSC"]

OUR_COLS = {
    "pTMB":        "pTMB",
    "Only-Copy":   "only_copy_count",
    "Multi-Copy":  "multi_copy_count",
    "Clonal pTMB": "clonal_pTMB",
}
ST3_COLS = {
    "pTMB":        "Persistent Mutations",
    "Only-Copy":   "Only-Copy Mutations",
    "Multi-Copy":  "Multi-Copy Mutations",
    "Clonal pTMB": "Clonal Persistent Mutations",
}

REPORT_METRICS = [
    ("Median pTMB",        "pTMB",        np.median),
    ("Median Only-Copy",   "Only-Copy",   np.median),
    ("Median Multi-Copy",  "Multi-Copy",  np.median),
    ("Median Clonal pTMB", "Clonal pTMB", np.median),
    ("Mean pTMB",          "pTMB",        np.mean),
    ("Mean Only-Copy",     "Only-Copy",   np.mean),
    ("Mean Multi-Copy",    "Multi-Copy",  np.mean),
    ("Mean Clonal pTMB",   "Clonal pTMB", np.mean),
]

# ── helpers ───────────────────────────────────────────────────────
def mv(df, col_label, col_map, fn):
    col = col_map.get(col_label)
    if col is None or col not in df.columns:
        return np.nan
    s = pd.to_numeric(df[col], errors="coerce").dropna()
    return round(fn(s), 3) if len(s) > 0 else np.nan

def full_stats(df, col_label, col_map):
    col = col_map.get(col_label)
    if col is None or col not in df.columns:
        return {}
    s = pd.to_numeric(df[col], errors="coerce").dropna()
    if len(s) == 0:
        return {}
    return {
        "N":      len(s),
        "Mean":   round(s.mean(),         3),
        "Median": round(s.median(),       3),
        "SD":     round(s.std(),          3),
        "Q1":     round(s.quantile(0.25), 3),
        "Q3":     round(s.quantile(0.75), 3),
        "Min":    round(s.min(),          3),
        "Max":    round(s.max(),          3),
    }

def build_detail_table(df, col_map, source_label):
    rows = []
    for label in col_map:
        row = {"Source": source_label, "Variable": label}
        row.update(full_stats(df, label, col_map))
        if "N" in row:
            rows.append(row)
    return pd.DataFrame(rows)

# ── Load ST3 ─────────────────────────────────────────────────────
print("Loading ST3 reference...")
st3_raw = pd.read_excel(BASE / "pTMB_result_reference.xlsx", sheet_name="ST3", header=1)
st3_raw = st3_raw.rename(columns={"Patient ID": "Patient_ID", "Tumor Type": "Tumor_Type"})
st3_raw["pTMB_fraction"] = (
    pd.to_numeric(st3_raw["Persistent Mutations"], errors="coerce") /
    pd.to_numeric(st3_raw["TMB"], errors="coerce")
)

# ── Main loop ─────────────────────────────────────────────────────
all_detail   = {}
summary_rows = []

for cancer in CANCERS:
    print(f"\n{'='*60}\n  {cancer}\n{'='*60}")

    st3 = st3_raw[st3_raw["Tumor_Type"] == cancer].copy()
    st3_pids = set(st3["Patient_ID"])

    dfs, dfs_ix = {}, {}
    for strat, d in STRATEGY_DIRS.items():
        p = d / f"{cancer}_patient_pTMB.csv"
        if not p.exists():
            print(f"  WARNING: {p} not found")
            continue
        df = pd.read_csv(p)
        shared = set(df["patient_id"]) & st3_pids
        dfs[strat]    = df
        dfs_ix[strat] = df[df["patient_id"].isin(shared)].copy()

    if not dfs:
        print("  No data, skipping")
        continue

    ref_strat = list(dfs_ix.keys())[0]
    shared_pids = set(dfs_ix[ref_strat]["patient_id"]) & st3_pids
    st3_ix = st3[st3["Patient_ID"].isin(shared_pids)].copy()
    n_shared = len(shared_pids)

    print(f"  ST3 all: {len(st3)} | Intersection: {n_shared}")
    for strat, df in dfs.items():
        print(f"  Strategy {strat}: {len(df)} patients")

    # detail tables
    for strat, df in dfs.items():
        t_ix  = build_detail_table(dfs_ix[strat], OUR_COLS,
                                   f"strat{strat}∩ST3 ({n_shared} pts)")
        t_all = build_detail_table(df, OUR_COLS,
                                   f"strat{strat}_all ({len(df)} pts)")
        all_detail[(cancer, strat)] = pd.concat([t_ix, t_all], ignore_index=True)

    t_st3 = build_detail_table(st3_ix, ST3_COLS,
                                f"ST3∩strategies ({n_shared} pts)")
    all_detail[(cancer, "ST3")] = t_st3

    # summary row
    row = {
        "Cancer":         cancer,
        "N_intersection": n_shared,
        "N_ST3_all":      len(st3),
    }
    for strat, df in dfs.items():
        row[f"N_{strat}"] = len(df)

    for mlabel, col_label, fn in REPORT_METRICS:
        row[f"{mlabel} | ST3 (ref)"] = mv(st3_ix, col_label, ST3_COLS, fn)
        for strat in dfs_ix:
            row[f"{mlabel} | Strat {strat}"] = mv(dfs_ix[strat], col_label, OUR_COLS, fn)

    summary_rows.append(row)

# ── Save Excel ────────────────────────────────────────────────────
out_excel = BASE / "descriptive_stats_01filter.xlsx"
with pd.ExcelWriter(out_excel, engine="openpyxl") as writer:
    for cancer in CANCERS:
        frames = []
        for key_suffix in list(STRATEGY_DIRS.keys()) + ["ST3"]:
            key = (cancer, key_suffix)
            if key in all_detail:
                frames.append(all_detail[key])
        if frames:
            pd.concat(frames, ignore_index=True).to_excel(
                writer, sheet_name=cancer, index=False)

    # Summary sheets
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_excel(writer, sheet_name="Summary_wide", index=False)

    strats_avail = list(STRATEGY_DIRS.keys())
    long_rows = []
    for row in summary_rows:
        cancer   = row["Cancer"]
        n_shared = row["N_intersection"]
        for mlabel, _, _ in REPORT_METRICS:
            lr = {
                "Cancer":         cancer,
                "N_intersection": n_shared,
                "Metric":         mlabel,
                "ST3 (ref)":      row.get(f"{mlabel} | ST3 (ref)"),
            }
            for s in strats_avail:
                lr[f"Strat {s}"] = row.get(f"{mlabel} | Strat {s}")
            long_rows.append(lr)
    pd.DataFrame(long_rows).to_excel(writer, sheet_name="Summary_long", index=False)

print(f"\nSaved: {out_excel}")

# ── Console output: 每癌種一張表 ──────────────────────────────────
strats_avail = list(STRATEGY_DIRS.keys())
print("\n" + "=" * 80)
print("  三策略 vs ST3 Reference（sample_type==01，交集後）")
print("=" * 80)

for row in summary_rows:
    cancer   = row["Cancer"]
    n_shared = row["N_intersection"]
    n_st3    = row["N_ST3_all"]
    ns       = {s: row.get(f"N_{s}", "?") for s in strats_avail}

    print(f"\n{'─'*72}")
    print(f"  {cancer}  │  交集 n={n_shared}  │  ST3 all={n_st3}  │  " +
          "  ".join(f"Strat{s}={ns[s]}" for s in strats_avail))
    print(f"{'─'*72}")

    col_w = 13
    hdr = f"  {'指標':<26}" + f"{'ST3 (ref)':>{col_w}}"
    for s in strats_avail:
        hdr += f"{'Strat '+s:>{col_w}}"
    print(hdr)
    print("  " + "-" * (26 + col_w * (len(strats_avail) + 1)))

    for mlabel, _, _ in REPORT_METRICS:
        st3_v = row.get(f"{mlabel} | ST3 (ref)", np.nan)
        line  = f"  {mlabel:<26}{str(st3_v):>{col_w}}"
        for s in strats_avail:
            v = row.get(f"{mlabel} | Strat {s}", np.nan)
            line += f"{str(v):>{col_w}}"
        print(line)

# ── CSV per cancer ────────────────────────────────────────────────
for cancer in CANCERS:
    frames = []
    for key_suffix in list(STRATEGY_DIRS.keys()) + ["ST3"]:
        key = (cancer, key_suffix)
        if key in all_detail:
            frames.append(all_detail[key])
    if frames:
        out_csv = BASE / f"descriptive_stats_{cancer}_01filter.csv"
        pd.concat(frames, ignore_index=True).to_csv(out_csv, index=False)
        print(f"Saved CSV: {out_csv}")
