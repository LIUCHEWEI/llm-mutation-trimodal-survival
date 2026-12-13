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
    Shape per key: [352, 1024]

執行方式：
    python 00_prepare_embeddings.py \\
        --parquet path/to/gene_embeddings_dim1024_new.parquet \\
        --output  data/gene_embeddings_352genes.npz \\
        --verify

此步驟只需執行一次，產生的 NPZ 由 02_train_bimodal_gated.py 直接使用。
"""

import argparse
import os

import numpy as np
import pandas as pd


# 固定的 352 個 cancer driver gene 順序（與訓練腳本一致）
GENE_LIST = [
    "ABCA13","ABL1","ACVR1","AGO2","AKT2","AKT3","ALB","ALK","ALOX12B","ANKRD11",
    "APC","APOB","ARID1A","ARID1B","ARID2","ARID5B","ASXL1","ASXL2","ATM","ATR",
    "AURKA","AXIN1","AXIN2","B2M","BAP1","BARD1","BCL2","BCL6","BLM","BMPR1A",
    "BRCA1","BRCA2","BRD4","BRIP1","CALR","CARD11","CASP8","CBFB","CBL","CCND1",
    "CCND2","CCNE1","CD276","CD79B","CDC42","CDC73","CDH1","CDK12","CDKN1A","CDKN1B",
    "CDKN2A","CDKN2B","CDKN2C","CENPA","CHEK1","CHEK2","CIC","CREBBP","CSDE1","CSF3R",
    "CSMD3","CTCF","CTLA4","CTNNB1","CXCR4","CYLD","CYSLTR2","DAXX","DCUN1D1","DDR2",
    "DICER1","DIS3","DNAJB1","DNMT1","DNMT3A","DNMT3B","DOT1L","DROSHA","DUSP4","E2F3",
    "EED","EGFL7","EGFR","EIF4A2","ELF3","EP300","EPAS1","EPHA3","EPHA5","EPHA7",
    "EPHB1","ERBB2","ERBB3","ERBB4","ERCC2","ERCC3","ERCC4","ERF","ERG","ERRFI1",
    "ESR1","ETV6","EZH1","EZH2","FANCA","FANCC","FAT1","FBXW7","FGF3","FGFR1",
    "FGFR2","FGFR3","FGFR4","FH","FLCN","FLG","FLT1","FLT3","FLT4","FOXL2",
    "FOXO1","FOXP1","FUBP1","FYN","GATA2","GATA3","GLI1","GNAQ","GNAS","GPS2",
    "GREM1","GRIN2A","GSK3B","HGF","HLA-A","HLA-B","HNF1A","HOXB13","ICOSLG","IDH1",
    "IDH2","IFNGR1","IGF1R","IGF2","IKBKE","IKZF1","IL10","INHA","INHBA","INPP4A",
    "INPP4B","INPPL1","INSR","IRF4","IRS1","IRS2","JAK1","JAK2","JAK3","JUN",
    "KDM5A","KDR","KEAP1","KIT","KMT2A","KMT2B","KMT2C","KMT2D","KNSTRN","KRAS",
    "LATS1","LATS2","LRP1B","LYN","MALT1","MAP2K1","MAP2K2","MAP2K4","MAP3K1","MAP3K13",
    "MAPK1","MAPKAP1","MCL1","MDC1","MDM2","MEN1","MET","MGA","MITF","MLH1",
    "MSH2","MSH3","MSH6","MST1","MST1R","MTOR","MUC16","MUTYH","MYC","MYCL",
    "MYCN","MYD88","MYOD1","NBN","NCOA3","NCOR1","NEGR1","NF1","NF2","NFE2L2",
    "NFKBIA","NKX2-1","NKX3-1","NOTCH1","NOTCH2","NOTCH3","NOTCH4","NPM1","NRAS","NSD1",
    "NTHL1","NTRK1","NTRK2","NTRK3","NUF2","NUP93","OBSCN","PAK1","PALB2","PARP1",
    "PBRM1","PCLO","PDCD1","PDCD1LG2","PDGFRA","PDGFRB","PGR","PIK3C2G","PIK3CA","PIK3CB",
    "PIK3CD","PIK3CG","PIK3R1","PIK3R2","PIK3R3","PIM1","PLCG2","PMS1","PMS2","PNRC1",
    "POLD1","POLE","PPARG","PPM1D","PPP2R1A","PPP6C","PRDM1","PRDM14","PREX2","PRKD1",
    "PTCH1","PTEN","PTP4A1","PTPN11","PTPRD","PTPRS","PTPRT","RAC2","RAD21","RAD50",
    "RAD51","RAD51B","RAD51D","RAF1","RARA","RASA1","RB1","RECQL","RECQL4","REL",
    "RET","RHEB","RICTOR","RIT1","RNF43","ROS1","RPS6KA4","RPS6KB2","RPTOR","RTEL1",
    "RXRA","RYR2","SDHA","SDHAF2","SDHB","SESN1","SESN2","SESN3","SETD2","SF3B1",
    "SH2B3","SHOC2","SHQ1","SLX4","SMAD3","SMAD4","SMARCA4","SMARCB1","SMARCD1","SMO",
    "SMYD3","SOS1","SOX9","SPEN","SPOP","SRC","STAT3","STAT5A","STAT5B","STK11",
    "STK19","STK40","SUFU","SUZ12","SYK","TAP1","TBX3","TCF3","TCF7L2","TEK",
    "TERT","TET1","TET2","TGFBR1","TGFBR2","TMEM127","TMPRSS2","TOP1","TP53","TP53BP1",
    "TP63","TRAF7","TSC1","TSC2","TTN","UPF1","VEGFA","WT1","XIRP2","XPO1",
    "YES1","ZFHX3",
]


def prepare_embeddings(parquet_path: str, output_path: str, verify: bool = False):
    print("=" * 60)
    print("Step 0: 準備 Gene Embedding NPZ")
    print("=" * 60)
    print(f"  基因數量   : {len(GENE_LIST)}")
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
    gene_to_idx = {g: i for i, g in enumerate(GENE_LIST)}
    result_dict = {}
    total_missing = 0

    for pid in unique_patients:
        mat = np.zeros((len(GENE_LIST), emb_dim), dtype=np.float32)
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
        rate = total_missing / (len(unique_patients) * len(GENE_LIST))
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
        assert sample.shape == (len(GENE_LIST), emb_dim), \
            f"shape 不符: 預期 ({len(GENE_LIST)}, {emb_dim})，實際 {sample.shape}"
        assert sample.dtype == np.float32, f"dtype 不符: {sample.dtype}"
        nonzero = np.any(sample != 0, axis=1).sum()
        print(f"  樣本數     : {len(keys)}")
        print(f"  矩陣 shape : {sample.shape}")
        print(f"  非零基因數 : {nonzero} / {len(GENE_LIST)} (first patient)")
        print(f"  ✓ 驗證通過")


def main():
    parser = argparse.ArgumentParser(description='Convert parquet embeddings to NPZ')
    parser.add_argument('--parquet', type=str, required=True,
                        help='Input parquet path (long-format, patient_id×gene×embedding)')
    parser.add_argument('--output',  type=str, default='data/gene_embeddings_352genes.npz',
                        help='Output NPZ path')
    parser.add_argument('--verify',  action='store_true',
                        help='Verify output after saving')
    args = parser.parse_args()

    prepare_embeddings(args.parquet, args.output, args.verify)
    print("\n下一步：")
    print(f"  python 02_train_bimodal_gated.py \\")
    print(f"      --data    data/LIHC_mutation_clinical.csv \\")
    print(f"      --npz     {args.output} \\")
    print(f"      --experiment bimodal_v1")


if __name__ == '__main__':
    main()
