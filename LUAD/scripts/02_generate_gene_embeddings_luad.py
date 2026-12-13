# -*- coding: utf-8 -*-
"""
02_generate_gene_embeddings_luad.py
=====================================
為 LUAD top-1000 mutation genes 生成 LLM embedding（OpenAI text-embedding-3-large）。
邏輯與 02_generate_gene_embeddings.py 完全相同，僅調整：
  - 資料來源：LUAD_mutation_clinical_intersection.csv
  - 基因清單：top1000_mutation_genes_luad.txt
  - prompt 中 CANCER=LUAD
  - 輸出路徑：LUAD/data/gene_embeddings_luad_raw.parquet

執行方式：
    export OPENAI_API_KEY='your-key'
    python 02_generate_gene_embeddings_luad.py

下一步：
    python 00_prepare_embeddings.py \
        --parquet LUAD/data/gene_embeddings_luad_raw.parquet \
        --output  LUAD/data/gene_embeddings_luad.npz \
        --verify
"""

import hashlib
import math
import os

import numpy as np
import pandas as pd
from openai import OpenAI
from tqdm import tqdm

# ── 路徑設定 ──
_HERE       = os.path.dirname(os.path.abspath(__file__))
CSV_PATH    = os.path.join(_HERE, "..", "data", "LUAD_mutation_clinical_intersection.csv")
GENE_FILE   = os.path.join(_HERE, "..", "data", "top1000_mutation_genes_luad.txt")
OUT_PARQUET = os.path.join(_HERE, "..", "data", "gene_embeddings_luad_raw.parquet")

MODEL      = "text-embedding-3-large"
DIMENSIONS = 1024
BATCH_SIZE = 50


# ── Helpers（與 LIHC 版本完全相同）──
def sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()

def safe_get(row, col, default=np.nan):
    return row[col] if col in row.index else default

def mult_present(x: float) -> str:
    if pd.isna(x):
        return "unknown"
    return "1" if float(x) > 0 else "0"

def mult_log1p_bin(x: float) -> str:
    if pd.isna(x):
        return "unknown"
    x = float(x)
    if x == 0:
        return "zero"
    lx = math.log1p(max(x, 0.0))
    if lx <= 0.22:  return "(0,0.22]"
    if lx <= 0.41:  return "(0.22,0.41]"
    if lx <= 0.69:  return "(0.41,0.69]"
    if lx <= 1.10:  return "(0.69,1.10]"
    if lx <= 1.61:  return "(1.10,1.61]"
    return ">1.61"

def persistence_state(row, gene: str) -> str:
    p     = safe_get(row, f"{gene}_persistent", 0)
    npers = safe_get(row, f"{gene}_non_persistent", 0)
    if not pd.isna(p) and float(p) == 1.0:
        return "persistent"
    if not pd.isna(npers) and float(npers) == 1.0:
        return "non_persistent"
    return "none"

def clonal_state(row, gene: str) -> str:
    c = safe_get(row, f"{gene}_clonal", np.nan)
    if pd.isna(c):
        return "unknown"
    return "clonal" if float(c) == 1.0 else "not_clonal"

def build_prompt(row, gene: str) -> str:
    m = safe_get(row, f"{gene}_multiplicity", np.nan)
    return (
        f"CANCER=LUAD | "
        f"GENE={gene} | "
        f"PERSISTENCE={persistence_state(row, gene)} | "
        f"CLONALITY={clonal_state(row, gene)} | "
        f"MULT_PRESENT={mult_present(m)} | "
        f"MULT_LOG1P_BIN={mult_log1p_bin(m)}"
    )


# ── Main ──
def main():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("請設置 OPENAI_API_KEY 環境變數。")
    client = OpenAI(api_key=api_key)

    with open(GENE_FILE) as f:
        GENES = [line.strip() for line in f if line.strip()]
    print(f"Gene count: {len(GENES)}")

    df = pd.read_csv(CSV_PATH, low_memory=False)
    print(f"Patients: {len(df)}")

    # 建立 prompt records
    records = []
    for _, row in df.iterrows():
        pid = row["Patient ID"]
        sid = row.get("Sample ID", None)
        for g in GENES:
            text = build_prompt(row, g)
            records.append({
                "patient_id":  pid,
                "sample_id":   sid,
                "gene":        g,
                "prompt":      text,
                "prompt_sha1": sha1(text),
            })

    long_df = pd.DataFrame(records)
    uniq = long_df[["prompt_sha1", "prompt"]].drop_duplicates().reset_index(drop=True)
    print(f"Total records: {len(long_df):,}  Unique prompts: {len(uniq):,}")
    print(f"預估 API 呼叫次數（batch={BATCH_SIZE}）：{math.ceil(len(uniq)/BATCH_SIZE):,}")

    # 生成 embeddings
    emb_map = {}
    for i in tqdm(range(0, len(uniq), BATCH_SIZE), desc="Embedding"):
        chunk = uniq.iloc[i:i + BATCH_SIZE]
        resp = client.embeddings.create(
            model=MODEL,
            input=chunk["prompt"].tolist(),
            dimensions=DIMENSIONS,
        )
        for j, item in enumerate(resp.data):
            emb_map[chunk.iloc[j]["prompt_sha1"]] = item.embedding

    long_df["embedding"] = long_df["prompt_sha1"].map(emb_map)

    long_df.to_parquet(OUT_PARQUET, index=False)
    print(f"\nSaved: {OUT_PARQUET}")
    print(f"Rows: {len(long_df):,}  Dim: {DIMENSIONS}")
    print(f"\n下一步：")
    print(f"  python 00_prepare_embeddings.py \\")
    print(f"      --parquet {OUT_PARQUET} \\")
    print(f"      --output  LUAD/data/gene_embeddings_luad.npz \\")
    print(f"      --verify")


if __name__ == "__main__":
    main()
