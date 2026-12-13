#!/usr/bin/env python3
import pandas as pd
import numpy as np

import os as _os  # portable paths (added for public release)
DATA_ROOT = _os.environ.get("DATA_ROOT", "external_data")  # raw TCGA / intermediate files not shipped in this repo

BASE = f"{DATA_ROOT}/pTMB_pipeline"
CANCERS = ["LIHC", "LUAD", "PAAD", "LGG", "GBM", "HNSC"]

ST3_COLS = {
    "pTMB":        "Persistent Mutations",
    "Only-Copy":   "Only-Copy Mutations",
    "Multi-Copy":  "Multi-Copy Mutations",
    "Clonal pTMB": "Clonal Persistent Mutations",
}
OUR_COLS = {
    "pTMB":        "pTMB",
    "Only-Copy":   "only_copy_count",
    "Multi-Copy":  "multi_copy_count",
    "Clonal pTMB": "clonal_pTMB",
}
METRICS = ["Median pTMB", "Median Only-Copy", "Median Multi-Copy", "Median Clonal pTMB",
           "Mean pTMB",   "Mean Only-Copy",   "Mean Multi-Copy",   "Mean Clonal pTMB"]

def fmt(v):
    if pd.isna(v):
        return "—"
    if v == int(v):
        return str(int(v))
    return f"{v:.3f}".rstrip("0").rstrip(".")

st3 = pd.read_excel(f"{BASE}/pTMB_result_reference.xlsx", sheet_name="ST3", header=1)
st3 = st3.rename(columns={"Patient ID": "patient_id", "Tumor Type": "Tumor_Type"})
st3 = st3.dropna(subset=["patient_id"])

CONFIGS = {
    "CP": {
        "Min": f"{BASE}/results_CP_3strat_6cancer_20260513/output_strategyMin",
        "A":   f"{BASE}/results_CP_3strat_6cancer_20260513/output_strategyA",
        "B":   f"{BASE}/results_CP_3strat_6cancer_20260513/output_strategyB",
    },
    "Bayesian": {
        "Min": f"{BASE}/results_Bayes_3strat_6cancer_20260513/output_strategyMin",
        "A":   f"{BASE}/results_Bayes_3strat_6cancer_20260513/output_strategyA",
        "B":   f"{BASE}/results_Bayes_3strat_6cancer_20260513/output_strategyB",
    },
}

def get_stats(series, metric_type):
    fn = np.median if metric_type == "Median" else np.mean
    return fn(series.dropna())

for ci_label, strat_dirs in CONFIGS.items():
    print(f"\n\n# {ci_label} — AllNonsyn vs ST3\n")
    for cancer in CANCERS:
        st3c = st3[st3["Tumor_Type"] == cancer].copy()
        dfs = {}
        for strat, path in strat_dirs.items():
            df = pd.read_csv(f"{path}/{cancer}_patient_pTMB.csv")
            dfs[strat] = df

        merged = {}
        common_ids = set(st3c["patient_id"])
        for strat, df in dfs.items():
            common_ids &= set(df["patient_id"])
        n = len(common_ids)

        st3_sub = st3c[st3c["patient_id"].isin(common_ids)]
        for strat, df in dfs.items():
            merged[strat] = df[df["patient_id"].isin(common_ids)]

        print(f"### {cancer} (n={n})\n")
        print(f"| 指標 | ST3 (ref) | Strat Min | Strat A | Strat B |")
        print(f"|---|---|---|---|---|")

        for metric in METRICS:
            mtype, col_key = metric.split(" ", 1)
            st3_col = ST3_COLS[col_key]
            our_col = OUR_COLS[col_key]

            st3_val  = get_stats(st3_sub[st3_col], mtype)
            min_val  = get_stats(merged["Min"][our_col], mtype)
            a_val    = get_stats(merged["A"][our_col], mtype)
            b_val    = get_stats(merged["B"][our_col], mtype)

            b_str = fmt(b_val)
            if (abs(b_val - st3_val) <= abs(min_val - st3_val) and
                abs(b_val - st3_val) <= abs(a_val  - st3_val)):
                b_str = f"**{b_str}**"

            print(f"| {metric} | {fmt(st3_val)} | {fmt(min_val)} | {fmt(a_val)} | {b_str} |")
        print()
