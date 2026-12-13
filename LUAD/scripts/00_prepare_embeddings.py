# -*- coding: utf-8 -*-
"""
00_prepare_embeddings.py
=========================
將 long-format parquet 轉換為訓練用的 NPZ 格式。

Parquet 格式（128,128 rows）：
    patient_id | sample_id | gene | prompt | prompt_sha1 | embedding

NPZ 輸出：
    每個 patient_id 對應一個 [N_genes, emb_dim] 的 float32 矩陣
    Keys: patient_id strings
    Shape per key: [1000, 1024]

執行方式：
    python 00_prepare_embeddings.py \\
        --parquet data/gene_embeddings_1000genes_raw.parquet \\
        --output  data/gene_embeddings_1000genes.npz \\
        --verify

此步驟只需執行一次，產生的 NPZ 由 03_train_pathway_trimodal_selfattn.py 直接使用。
"""

import argparse
import os

import numpy as np
import pandas as pd


_DEFAULT_GENE_LIST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "top1000_mutation_genes_luad.txt")

def _load_gene_list(path: str):
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]

# 向後相容：若 data/top1000_mutation_genes.txt 存在則預載，否則延遲到 main()
GENE_LIST = _load_gene_list(_DEFAULT_GENE_LIST) if os.path.exists(_DEFAULT_GENE_LIST) else []


def prepare_embeddings(parquet_path: str, output_path: str, verify: bool = False,
                       gene_list: list = None):
    if gene_list is None:
        gene_list = GENE_LIST
    print("=" * 60)
    print("Step 0: 準備 Gene Embedding NPZ")
    print("=" * 60)
    print(f"  基因數量   : {len(gene_list)}")
    print(f"  輸入 parquet: {parquet_path}")
    print(f"  輸出 NPZ   : {output_path}")

    if not os.path.exists(parquet_path):
        raise FileNotFoundError(f"找不到 parquet 檔案: {parquet_path}")

    # 讀取 parquet
    print("\n  讀取 parquet（可能需要 30~60 秒）...")
    df = pd.read_parquet(parquet_path)
    print(f"  parquet shape: {df.shape}")
    print(f"  欄位: {list(df.columns)}")

    # 確認欄位
    required = {'patient_id', 'gene', 'embedding'}
    missing  = required - set(df.columns)
    if missing:
        raise ValueError(f"Parquet 缺少欄位: {missing}")

    # 偵測 embedding 維度
    first_emb = next(e for e in df['embedding'].values if e is not None)
    emb_dim   = len(first_emb)
    print(f"  embedding 維度: {emb_dim}")

    # 建立 (patient_id, gene) → embedding 查找表
    print("  建立查找表...")
    emb_map = {}
    for row in df[['patient_id', 'gene', 'embedding']].itertuples(index=False):
        pid, g, e = row
        if e is not None:
            emb_map[(str(pid), str(g))] = np.asarray(e, dtype=np.float32)

    unique_patients = sorted(set(str(pid) for pid, _ in emb_map.keys()))
    print(f"  unique patient_id 數量: {len(unique_patients)}")

    # 建立每個 patient 的 [N_genes, emb_dim] 矩陣
    print(f"  組裝矩陣 [{len(unique_patients)}, {len(GENE_LIST)}, {emb_dim}]...")
    gene_to_idx = {g: i for i, g in enumerate(gene_list)}
    result_dict = {}
    total_missing = 0

    for pid in unique_patients:
        mat = np.zeros((len(gene_list), emb_dim), dtype=np.float32)
        miss = 0
        for g, gi in gene_to_idx.items():
            key = (pid, g)
            if key in emb_map:
                mat[gi] = emb_map[key]
            else:
                miss += 1
        if miss > 0:
            total_missing += miss
        result_dict[pid] = mat

    if total_missing > 0:
        rate = total_missing / (len(unique_patients) * len(gene_list))
        print(f"  ⚠  缺失 (patient,gene) pairs: {total_missing} ({rate:.2%}，以 0 填補)")

    # 儲存 NPZ
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    print(f"\n  儲存 NPZ: {output_path}...")
    np.savez_compressed(output_path, **result_dict)

    size_mb = os.path.getsize(output_path) / 1024 / 1024
    print(f"  ✓ 已儲存  ({size_mb:.1f} MB)")

    # 驗證
    if verify:
        print("\n  驗證中...")
        data = np.load(output_path, allow_pickle=True)
        keys = list(data.files)
        sample = data[keys[0]]
        assert sample.shape == (len(gene_list), emb_dim), \
            f"shape 不符: 預期 ({len(gene_list)}, {emb_dim})，實際 {sample.shape}"
        assert sample.dtype == np.float32, f"dtype 不符: {sample.dtype}"
        nonzero = np.any(sample != 0, axis=1).sum()
        print(f"  樣本數     : {len(keys)}")
        print(f"  矩陣 shape : {sample.shape}")
        print(f"  非零基因數 : {nonzero} / {len(gene_list)} (first patient)")
        print(f"  ✓ 驗證通過")


def main():
    parser = argparse.ArgumentParser(description='Convert parquet embeddings to NPZ')
    parser.add_argument('--parquet', type=str, required=True,
                        help='Input parquet path (long-format, patient_id×gene×embedding)')
    parser.add_argument('--output',  type=str, default='data/gene_embeddings_1000genes.npz',
                        help='Output NPZ path')
    parser.add_argument('--verify',  action='store_true',
                        help='Verify output after saving')
    parser.add_argument('--gene_list', type=str, default=None,
                        help='基因清單 txt 路徑（預設：data/top1000_mutation_genes.txt）')
    args = parser.parse_args()

    gl = _load_gene_list(args.gene_list) if args.gene_list else None
    prepare_embeddings(args.parquet, args.output, args.verify, gene_list=gl)
    print("\n下一步：")
    print(f"  python 02_train_bimodal_gated.py \\")
    print(f"      --data    data/LIHC_mutation_clinical.csv \\")
    print(f"      --npz     {args.output} \\")
    print(f"      --experiment bimodal_v1")


if __name__ == '__main__':
    main()
