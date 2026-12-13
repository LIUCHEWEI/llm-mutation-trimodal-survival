"""
Descriptive statistics for output_new (sample-level) and output_patient (patient-level),
with comparison to ST3 reference values.
All statistics are computed on the intersection of patient IDs between each source and ST3.
"""
import pandas as pd
import numpy as np
from pathlib import Path

import os as _os  # portable paths (added for public release)
DATA_ROOT = _os.environ.get("DATA_ROOT", "external_data")  # raw TCGA / intermediate files not shipped in this repo

BASE = Path(f"{DATA_ROOT}/pTMB_pipeline")
CANCERS = ["PAAD", "LIHC", "LUAD"]

# External pTMB source for LIHC
EXT_LIHC = Path(f"{DATA_ROOT}/pTMB_pipeline/pTMB_results_225.csv")

# ── helpers ───────────────────────────────────────────────────────────────────

def stats(s):
    s = pd.to_numeric(s, errors="coerce").dropna()
    return {
        "N": len(s),
        "Mean": round(s.mean(), 3),
        "Median": round(s.median(), 3),
        "SD": round(s.std(), 3),
        "Q1": round(s.quantile(0.25), 3),
        "Q3": round(s.quantile(0.75), 3),
        "Min": round(s.min(), 3),
        "Max": round(s.max(), 3),
    }

def build_table(df, col_map, source_label):
    rows = []
    for col_label, col_name in col_map.items():
        if col_name not in df.columns:
            continue
        row = {"Source": source_label, "Variable": col_label}
        row.update(stats(df[col_name]))
        rows.append(row)
    return pd.DataFrame(rows)

# ── load ST3 ──────────────────────────────────────────────────────────────────

print("Loading ST3 reference...")
st3_raw = pd.read_excel(BASE / "pTMB_result_reference.xlsx", sheet_name="ST3", header=1)
st3_raw.columns = [
    "Patient_ID", "Tumor_Type", "Stage", "OS_Months", "OS_Cens",
    "TMB", "Mutations_Assessed", "Multi_Copy", "Only_Copy", "pTMB",
    "Clonal_Multi_Copy", "Clonal_Only_Copy", "Clonal_pTMB", "Clonal_Mutations"
]

# Column maps — only the variables we want to report
ST3_COL_MAP = {
    "TMB": "TMB",
    "pTMB": "pTMB",
    "Only-Copy": "Only_Copy",
    "Multi-Copy": "Multi_Copy",
    "Clonal pTMB": "Clonal_pTMB",
    "Clonal Only-Copy": "Clonal_Only_Copy",
    "Clonal Multi-Copy": "Clonal_Multi_Copy",
    "pTMB Fraction": "pTMB_fraction",
}

NEW_COL_MAP = {
    "TMB": "TMB",
    "pTMB": "pTMB",
    "Only-Copy": "only_copy_count",
    "Multi-Copy": "multi_copy_count",
    "Clonal pTMB": "clonal_pTMB",
    "Clonal Only-Copy": "clonal_only_copy_count",
    "Clonal Multi-Copy": "clonal_multi_copy_count",
    "pTMB Fraction": "pTMB_fraction",
}

PATIENT_COL_MAP = NEW_COL_MAP  # same column names in output_patient

# ── per-cancer analysis ───────────────────────────────────────────────────────

all_detail = {}   # full stats tables (per-cancer sheet)
summary_rows = [] # summary comparison table

for cancer in CANCERS:
    print(f"\n{'='*60}\n  {cancer}\n{'='*60}")

    # Load sources
    df_new = pd.read_csv(BASE / "output_new" / f"{cancer}_sample_pTMB.csv")
    df_pat = pd.read_csv(BASE / "output_patient" / f"{cancer}_patient_pTMB.csv")
    st3 = st3_raw[st3_raw["Tumor_Type"] == cancer].copy()

    # Compute pTMB fraction for ST3
    st3["pTMB_fraction"] = (pd.to_numeric(st3["pTMB"], errors="coerce") /
                            pd.to_numeric(st3["TMB"], errors="coerce"))

    # ── intersect patient IDs ─────────────────────────────────────────────────
    # output_new has one row per sample; use patient_id for matching
    # output_patient has one row per patient
    st3_pids = set(st3["Patient_ID"])
    new_pids  = set(df_new["patient_id"])
    pat_pids  = set(df_pat["patient_id"])

    shared_new = st3_pids & new_pids   # patients in both ST3 and output_new
    shared_pat = st3_pids & pat_pids   # patients in both ST3 and output_patient

    # For output_new (sample-level), keep all samples whose patient_id is in shared set
    df_new_ix  = df_new[df_new["patient_id"].isin(shared_new)].copy()
    df_pat_ix  = df_pat[df_pat["patient_id"].isin(shared_pat)].copy()
    st3_new_ix = st3[st3["Patient_ID"].isin(shared_new)].copy()
    st3_pat_ix = st3[st3["Patient_ID"].isin(shared_pat)].copy()

    print(f"  ST3 total: {len(st3)}")
    print(f"  output_new samples: {len(df_new)} → intersection patients: {len(shared_new)} ({len(df_new_ix)} samples)")
    print(f"  output_patient patients: {len(df_pat)} → intersection: {len(shared_pat)}")

    # ── detailed stats tables ─────────────────────────────────────────────────
    t_new  = build_table(df_new_ix,  NEW_COL_MAP,     f"output_new ({len(df_new_ix)} samples, {len(shared_new)} patients)")
    t_pat  = build_table(df_pat_ix,  PATIENT_COL_MAP, f"output_patient ({len(df_pat_ix)} patients)")
    t_st3n = build_table(st3_new_ix, ST3_COL_MAP,     f"ST3 ∩ output_new ({len(st3_new_ix)} patients)")
    t_st3p = build_table(st3_pat_ix, ST3_COL_MAP,     f"ST3 ∩ output_patient ({len(st3_pat_ix)} patients)")

    combined = pd.concat([t_new, t_st3n, t_pat, t_st3p], ignore_index=True)
    all_detail[cancer] = combined
    print(combined.to_string(index=False))

    # ── summary row (output_new intersection, key metrics only) ──────────────
    def m(s, fn=np.median): return round(fn(pd.to_numeric(s, errors="coerce").dropna()), 3)

    # Load external pTMB for LIHC
    ext_ix = None
    n_ext = None
    if cancer == "LIHC" and EXT_LIHC.exists():
        df_ext = pd.read_csv(EXT_LIHC, usecols=["standard_id", "pTMB", "only_copy_mutations", "multi_copy_mutations"])
        df_ext = df_ext.rename(columns={"standard_id": "patient_id",
                                        "only_copy_mutations": "Only_Copy",
                                        "multi_copy_mutations": "Multi_Copy"})
        ext_pids = set(df_ext["patient_id"])
        shared_ext = st3_pids & new_pids & ext_pids
        ext_ix    = df_ext[df_ext["patient_id"].isin(shared_ext)].copy()
        n_ext     = len(shared_ext)
        print(f"  external LIHC pTMB patients: {len(df_ext)} → 3-way intersection: {n_ext}")

    row = {"Cancer": cancer,
           "N output_new": len(df_new_ix), "N output_patient": len(df_pat_ix),
           "N ST3": len(st3_new_ix),
           "N ext": n_ext if n_ext is not None else "—"}
    for label, col_new, col_pat, col_st3 in [
        ("Median pTMB",        "pTMB",             "pTMB",             "pTMB"),
        ("Median Only-Copy",   "only_copy_count",   "only_copy_count",  "Only_Copy"),
        ("Median Multi-Copy",  "multi_copy_count",  "multi_copy_count", "Multi_Copy"),
        ("Median Clonal pTMB", "clonal_pTMB",       "clonal_pTMB",      "Clonal_pTMB"),
        ("Mean pTMB",          "pTMB",             "pTMB",             "pTMB"),
        ("Mean Only-Copy",     "only_copy_count",   "only_copy_count",  "Only_Copy"),
        ("Mean Multi-Copy",    "multi_copy_count",  "multi_copy_count", "Multi_Copy"),
        ("Mean Clonal pTMB",   "clonal_pTMB",       "clonal_pTMB",      "Clonal_pTMB"),
    ]:
        fn = np.median if label.startswith("Median") else np.mean
        row[f"{label} (output_new)"]     = m(df_new_ix[col_new], fn)
        row[f"{label} (output_patient)"] = m(df_pat_ix[col_pat], fn)
        row[f"{label} (ST3)"]            = m(st3_new_ix[col_st3], fn)
        # External pTMB only available for LIHC pTMB rows
        if cancer == "LIHC" and ext_ix is not None:
            ext_col_map = {
                "Median pTMB":        "pTMB",
                "Mean pTMB":          "pTMB",
                "Median Only-Copy":   "Only_Copy",
                "Mean Only-Copy":     "Only_Copy",
                "Median Multi-Copy":  "Multi_Copy",
                "Mean Multi-Copy":    "Multi_Copy",
            }
            if label in ext_col_map:
                row[f"{label} (ext)"] = m(ext_ix[ext_col_map[label]], fn)
            else:
                row[f"{label} (ext)"] = "—"
    summary_rows.append(row)

# ── save Excel ────────────────────────────────────────────────────────────────

out_excel = BASE / "descriptive_stats_comparison.xlsx"
with pd.ExcelWriter(out_excel, engine="openpyxl") as writer:
    for cancer, df in all_detail.items():
        df.to_excel(writer, sheet_name=cancer, index=False)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_excel(writer, sheet_name="Summary", index=False)

    print("\n=== Summary (output_new vs output_patient vs ST3, intersection) ===")
    metrics = [
        "Median pTMB", "Median Only-Copy", "Median Multi-Copy", "Median Clonal pTMB",
        "Mean pTMB",   "Mean Only-Copy",   "Mean Multi-Copy",   "Mean Clonal pTMB",
    ]
    for row in summary_rows:
        cancer    = row["Cancer"]
        n_new     = row["N output_new"]
        n_pat     = row["N output_patient"]
        n_st3     = row["N ST3"]
        has_ext   = cancer == "LIHC" and row.get("N ext") not in (None, "—")
        n_ext     = row.get("N ext", "—")

        if has_ext:
            print(f"\n### {cancer}  (output_new: {n_new} samples  |  output_patient: {n_pat}  |  ST3: {n_st3}  |  ext: {n_ext} patients)")
            print(f"{'指標':<22} {'output_new':>12} {'output_patient':>16} {'ST3 Reference':>14} {'ext (225)':>10}")
            print("-" * 78)
            for label in metrics:
                v_new = row[f"{label} (output_new)"]
                v_pat = row[f"{label} (output_patient)"]
                v_st3 = row[f"{label} (ST3)"]
                v_ext = row.get(f"{label} (ext)", "—")
                print(f"{label:<22} {str(v_new):>12} {str(v_pat):>16} {str(v_st3):>14} {str(v_ext):>10}")
        else:
            print(f"\n### {cancer}  (output_new: {n_new} samples  |  output_patient: {n_pat} patients  |  ST3: {n_st3} patients)")
            print(f"{'指標':<22} {'output_new':>12} {'output_patient':>16} {'ST3 Reference':>14}")
            print("-" * 68)
            for label in metrics:
                v_new = row[f"{label} (output_new)"]
                v_pat = row[f"{label} (output_patient)"]
                v_st3 = row[f"{label} (ST3)"]
                print(f"{label:<22} {str(v_new):>12} {str(v_pat):>16} {str(v_st3):>14}")

print(f"\nSaved: {out_excel}")

for cancer, df in all_detail.items():
    out_csv = BASE / f"descriptive_stats_{cancer}.csv"
    df.to_csv(out_csv, index=False)
    print(f"Saved: {out_csv}")
