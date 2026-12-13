# -*- coding: utf-8 -*-
"""
02b_generate_gene_embeddings_gemini.py
========================================
使用 Google Gemini gemini-embedding-001 生成 LIHC top-1000 mutation gene embeddings。
與 02_generate_gene_embeddings.py 相同的 prompt 格式，僅替換 embedding model。

輸入：
    data/LIHC_mutation_clinical_1000genes.csv  （含 1000 genes × 4 features）
    data/top1000_mutation_genes.txt            （基因清單）

輸出：
    data/gene_embeddings_1000genes_gemini_raw.parquet
    格式：patient_id | sample_id | gene | prompt | prompt_sha1 | embedding

執行方式：
    python 02b_generate_gene_embeddings_gemini.py

下一步：
    python 00_prepare_embeddings.py \\
        --parquet data/gene_embeddings_1000genes_gemini_raw.parquet \\
        --output  data/gene_embeddings_1000genes_gemini.npz \\
        --verify
"""

import hashlib
import math
import os
import time

import numpy as np
import pandas as pd
from tqdm import tqdm

from google import genai
from google.genai import types

# ── 路徑設定 ──
_HERE = os.path.dirname(os.path.abspath(__file__))
CSV_PATH    = os.path.join(_HERE, "..", "data", "LIHC_mutation_clinical_1000genes.csv")
GENE_FILE   = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "top1000_mutation_genes.txt")
OUT_PARQUET = os.path.join(_HERE, "..", "data", "gene_embeddings_1000genes_gemini_raw.parquet")

# Gemini embedding model 設定
GEMINI_API_KEY  = os.environ.get("GOOGLE_API_KEY")  # export GOOGLE_API_KEY=...
MODEL           = "gemini-embedding-001"
DIMENSIONS      = 1024      # 與 OpenAI 版本保持一致，便於公平比較
BATCH_SIZE      = 100       # Gemini API 每次最多支援 100 個 text
RETRY_DELAY     = 2.0       # 秒，rate limit 時重試等待
MAX_RETRIES     = 5


# ── Helpers（與 02_generate_gene_embeddings.py 完全一致） ──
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
        f"CANCER=LIHC | "
        f"GENE={gene} | "
        f"PERSISTENCE={persistence_state(row, gene)} | "
        f"CLONALITY={clonal_state(row, gene)} | "
        f"MULT_PRESENT={mult_present(m)} | "
        f"MULT_LOG1P_BIN={mult_log1p_bin(m)}"
    )


def embed_batch_with_retry(client: genai.Client, texts: list[str]) -> list[list[float]]:
    """帶有重試機制的 Gemini embedding 批次請求。"""
    for attempt in range(MAX_RETRIES):
        try:
            result = client.models.embed_content(
                model=MODEL,
                contents=texts,
                config=types.EmbedContentConfig(output_dimensionality=DIMENSIONS),
            )
            return [e.values for e in result.embeddings]
        except Exception as e:
            err_str = str(e)
            if "429" in err_str or "rate" in err_str.lower() or "quota" in err_str.lower():
                wait = RETRY_DELAY * (2 ** attempt)
                print(f"\n  Rate limit，等待 {wait:.1f}s 後重試（第 {attempt+1} 次）...")
                time.sleep(wait)
            elif attempt < MAX_RETRIES - 1:
                print(f"\n  API 錯誤: {e}，等待 {RETRY_DELAY}s 重試...")
                time.sleep(RETRY_DELAY)
            else:
                raise RuntimeError(f"Gemini API 呼叫失敗（{MAX_RETRIES} 次重試後）: {e}") from e
    raise RuntimeError("embed_batch_with_retry: 超過最大重試次數")


# ── Main ──
def main():
    if not GEMINI_API_KEY:
        raise EnvironmentError("請設置 GOOGLE_API_KEY 環境變數：export GOOGLE_API_KEY='your-key'")
    client = genai.Client(api_key=GEMINI_API_KEY)
    print(f"Gemini model : {MODEL}")
    print(f"Dimensions   : {DIMENSIONS}")

    # 若已存在部分結果，載入以支援斷點續傳
    done_sha1s = set()
    if os.path.exists(OUT_PARQUET):
        print(f"\n發現已有部分結果: {OUT_PARQUET}")
        existing = pd.read_parquet(OUT_PARQUET)
        if "embedding" in existing.columns and "prompt_sha1" in existing.columns:
            done_sha1s = set(
                existing.loc[existing["embedding"].notna(), "prompt_sha1"].tolist()
            )
            print(f"  已完成 sha1 數量: {len(done_sha1s)}，將跳過重複計算")

    # Load gene list
    with open(GENE_FILE) as f:
        GENES = [line.strip() for line in f if line.strip()]
    print(f"\nGene count : {len(GENES)}")

    # Load clinical CSV
    df = pd.read_csv(CSV_PATH)
    if "Patient ID" not in df.columns:
        raise ValueError("CSV needs 'Patient ID' column.")
    print(f"Patients   : {len(df)}")

    # Build prompt records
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

    # 過濾已完成的
    uniq_todo = uniq[~uniq["prompt_sha1"].isin(done_sha1s)].reset_index(drop=True)
    print(f"Total records  : {len(long_df)}")
    print(f"Unique prompts : {len(uniq)}  (todo: {len(uniq_todo)})")

    # Generate embeddings in batches
    emb_map = {}

    # 載入已有結果到 emb_map
    if done_sha1s:
        for _, row in existing[existing["embedding"].notna()].iterrows():
            emb_map[row["prompt_sha1"]] = row["embedding"]

    total_batches = (len(uniq_todo) + BATCH_SIZE - 1) // BATCH_SIZE
    for i in tqdm(range(0, len(uniq_todo), BATCH_SIZE),
                  desc="Embedding", total=total_batches):
        chunk = uniq_todo.iloc[i:i + BATCH_SIZE]
        texts = chunk["prompt"].tolist()
        embeddings = embed_batch_with_retry(client, texts)
        for j, emb in enumerate(embeddings):
            emb_map[chunk.iloc[j]["prompt_sha1"]] = emb

        # 每 50 批次儲存一次中間結果（斷點保護）
        if (i // BATCH_SIZE + 1) % 50 == 0:
            _save_intermediate(long_df, emb_map, uniq)

    long_df["embedding"] = long_df["prompt_sha1"].map(emb_map)

    long_df.to_parquet(OUT_PARQUET, index=False)
    print(f"\n✓ 已儲存: {OUT_PARQUET}")
    size_mb = os.path.getsize(OUT_PARQUET) / 1024 / 1024
    print(f"  大小: {size_mb:.1f} MB")
    print(f"  Rows: {len(long_df)}  Dim: {DIMENSIONS}")
    print(f"\n下一步：")
    print(f"  python 00_prepare_embeddings.py \\")
    print(f"      --parquet {OUT_PARQUET} \\")
    print(f"      --output  data/gene_embeddings_1000genes_gemini.npz \\")
    print(f"      --verify")


def _save_intermediate(long_df, emb_map, uniq):
    """儲存中間結果用於斷點續傳。"""
    tmp_df = long_df.copy()
    tmp_df["embedding"] = tmp_df["prompt_sha1"].map(emb_map)
    tmp_df.to_parquet(OUT_PARQUET, index=False)


if __name__ == "__main__":
    main()
