import os
import math
import hashlib
import pandas as pd
import numpy as np
from tqdm import tqdm
from openai import OpenAI

import os as _os  # portable paths (added for public release)
DATA_ROOT = _os.environ.get("DATA_ROOT", "external_data")  # raw TCGA / intermediate files not shipped in this repo

# =========================
# Config
# =========================
CSV_PATH = f"{DATA_ROOT}/trimodel_self_attn_pathway_emb_gatedattn/data/LIHC_mutation_clinical.csv"
OUT_PARQUET = f"{DATA_ROOT}/trimodel_self_attn_pathway_emb_gatedattn/data"

MODEL = "text-embedding-3-large"
DIMENSIONS = 3072

GENES = [
    "ABCA13", "ABL1", "ACVR1", "AGO2", "AKT2", "AKT3", "ALB", "ALK", "ALOX12B", "ANKRD11",
    "APC", "APOB", "ARID1A", "ARID1B", "ARID2", "ARID5B", "ASXL1", "ASXL2", "ATM", "ATR",
    "AURKA", "AXIN1", "AXIN2", "B2M", "BAP1", "BARD1", "BCL2", "BCL6", "BLM", "BMPR1A",
    "BRCA1", "BRCA2", "BRD4", "BRIP1", "CALR", "CARD11", "CASP8", "CBFB", "CBL", "CCND1",
    "CCND2", "CCNE1", "CD276", "CD79B", "CDC42", "CDC73", "CDH1", "CDK12", "CDKN1A", "CDKN1B",
    "CDKN2A", "CDKN2B", "CDKN2C", "CENPA", "CHEK1", "CHEK2", "CIC", "CREBBP", "CSDE1", "CSF3R",
    "CSMD3", "CTCF", "CTLA4", "CTNNB1", "CXCR4", "CYLD", "CYSLTR2", "DAXX", "DCUN1D1", "DDR2",
    "DICER1", "DIS3", "DNAJB1", "DNMT1", "DNMT3A", "DNMT3B", "DOT1L", "DROSHA", "DUSP4", "E2F3",
    "EED", "EGFL7", "EGFR", "EIF4A2", "ELF3", "EP300", "EPAS1", "EPHA3", "EPHA5", "EPHA7",
    "EPHB1", "ERBB2", "ERBB3", "ERBB4", "ERCC2", "ERCC3", "ERCC4", "ERF", "ERG", "ERRFI1",
    "ESR1", "ETV6", "EZH1", "EZH2", "FANCA", "FANCC", "FAT1", "FBXW7", "FGF3", "FGFR1",
    "FGFR2", "FGFR3", "FGFR4", "FH", "FLCN", "FLG", "FLT1", "FLT3", "FLT4", "FOXL2",
    "FOXO1", "FOXP1", "FUBP1", "FYN", "GATA2", "GATA3", "GLI1", "GNAQ", "GNAS", "GPS2",
    "GREM1", "GRIN2A", "GSK3B", "HGF", "HLA-A", "HLA-B", "HNF1A", "HOXB13", "ICOSLG", "IDH1",
    "IDH2", "IFNGR1", "IGF1R", "IGF2", "IKBKE", "IKZF1", "IL10", "INHA", "INHBA", "INPP4A",
    "INPP4B", "INPPL1", "INSR", "IRF4", "IRS1", "IRS2", "JAK1", "JAK2", "JAK3", "JUN",
    "KDM5A", "KDR", "KEAP1", "KIT", "KMT2A", "KMT2B", "KMT2C", "KMT2D", "KNSTRN", "KRAS",
    "LATS1", "LATS2", "LRP1B", "LYN", "MALT1", "MAP2K1", "MAP2K2", "MAP2K4", "MAP3K1", "MAP3K13",
    "MAPK1", "MAPKAP1", "MCL1", "MDC1", "MDM2", "MEN1", "MET", "MGA", "MITF", "MLH1",
    "MSH2", "MSH3", "MSH6", "MST1", "MST1R", "MTOR", "MUC16", "MUTYH", "MYC", "MYCL",
    "MYCN", "MYD88", "MYOD1", "NBN", "NCOA3", "NCOR1", "NEGR1", "NF1", "NF2", "NFE2L2",
    "NFKBIA", "NKX2-1", "NKX3-1", "NOTCH1", "NOTCH2", "NOTCH3", "NOTCH4", "NPM1", "NRAS", "NSD1",
    "NTHL1", "NTRK1", "NTRK2", "NTRK3", "NUF2", "NUP93", "OBSCN", "PAK1", "PALB2", "PARP1",
    "PBRM1", "PCLO", "PDCD1", "PDCD1LG2", "PDGFRA", "PDGFRB", "PGR", "PIK3C2G", "PIK3CA", "PIK3CB",
    "PIK3CD", "PIK3CG", "PIK3R1", "PIK3R2", "PIK3R3", "PIM1", "PLCG2", "PMS1", "PMS2", "PNRC1",
    "POLD1", "POLE", "PPARG", "PPM1D", "PPP2R1A", "PPP6C", "PRDM1", "PRDM14", "PREX2", "PRKD1",
    "PTCH1", "PTEN", "PTP4A1", "PTPN11", "PTPRD", "PTPRS", "PTPRT", "RAC2", "RAD21", "RAD50",
    "RAD51", "RAD51B", "RAD51D", "RAF1", "RARA", "RASA1", "RB1", "RECQL", "RECQL4", "REL",
    "RET", "RHEB", "RICTOR", "RIT1", "RNF43", "ROS1", "RPS6KA4", "RPS6KB2", "RPTOR", "RTEL1",
    "RXRA", "RYR2", "SDHA", "SDHAF2", "SDHB", "SESN1", "SESN2", "SESN3", "SETD2", "SF3B1",
    "SH2B3", "SHOC2", "SHQ1", "SLX4", "SMAD3", "SMAD4", "SMARCA4", "SMARCB1", "SMARCD1", "SMO",
    "SMYD3", "SOS1", "SOX9", "SPEN", "SPOP", "SRC", "STAT3", "STAT5A", "STAT5B", "STK11",
    "STK19", "STK40", "SUFU", "SUZ12", "SYK", "TAP1", "TBX3", "TCF3", "TCF7L2", "TEK",
    "TERT", "TET1", "TET2", "TGFBR1", "TGFBR2", "TMEM127", "TMPRSS2", "TOP1", "TP53", "TP53BP1",
    "TP63", "TRAF7", "TSC1", "TSC2", "TTN", "UPF1", "VEGFA", "WT1", "XIRP2", "XPO1",
    "YES1", "ZFHX3"
]

BATCH_SIZE = 50

# =========================
# Helpers
# =========================
def sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()

def safe_get(row, col, default=np.nan):
    return row[col] if col in row.index else default

def mult_present(x: float) -> str:
    """最關鍵的語意錨點：區分 0 與 >0"""
    if pd.isna(x):
        return "unknown"
    return "1" if float(x) > 0 else "0"

def mult_log1p_bin(x: float) -> str:
    """先取 log1p 再分桶，抗長尾且穩健"""
    if pd.isna(x):
        return "unknown"
    x = float(x)
    if x == 0:
        return "zero"
        
    # 計算 log1p
    lx = math.log1p(max(x, 0.0))
    
    # 對應原始邊界的 log1p 值：
    # log1p(0.25) ≈ 0.22
    # log1p(0.5)  ≈ 0.41
    # log1p(1.0)  ≈ 0.69
    # log1p(2.0)  ≈ 1.10
    # log1p(4.0)  ≈ 1.61
    if lx <= 0.22:
        return "(0,0.22]"
    if lx <= 0.41:
        return "(0.22,0.41]"
    if lx <= 0.69:
        return "(0.41,0.69]"
    if lx <= 1.10:
        return "(0.69,1.10]"
    if lx <= 1.61:
        return "(1.10,1.61]"
    return ">1.61"

def persistence_state(row, gene: str) -> str:
    p = safe_get(row, f"{gene}_persistent", 0)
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

    # 精簡版 Prompt：僅保留二元旗標與 log1p 分桶
    prompt = (
        f"CANCER=LIHC | "
        f"GENE={gene} | "
        f"PERSISTENCE={persistence_state(row, gene)} | "
        f"CLONALITY={clonal_state(row, gene)} | "
        f"MULT_PRESENT={mult_present(m)} | "
        f"MULT_LOG1P_BIN={mult_log1p_bin(m)}"
    )
    return prompt

# =========================
# Main
# =========================
def main():
    # 從環境變數讀取 API key
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "請設置 OPENAI_API_KEY 環境變數。\n"
            "執行: export OPENAI_API_KEY='your-api-key-here'"
        )
    
    client = OpenAI(api_key=api_key)

    df = pd.read_csv(CSV_PATH)
    if "Patient ID" not in df.columns:
        raise ValueError("CSV needs 'Patient ID' column.")

    records = []
    for _, row in df.iterrows():
        pid = row["Patient ID"]
        sid = row["Sample ID"] if "Sample ID" in df.columns else None

        for g in GENES:
            text = build_prompt(row, g)
            records.append({
                "patient_id": pid,
                "sample_id": sid,
                "gene": g,
                "prompt": text,
                "prompt_sha1": sha1(text),
            })

    long_df = pd.DataFrame(records)
    uniq = long_df[["prompt_sha1", "prompt"]].drop_duplicates().reset_index(drop=True)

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
    print(f"Saved: {OUT_PARQUET}")
    print(f"Rows: {len(long_df)}  Unique prompts: {len(uniq)}  Dim: {DIMENSIONS}")

if __name__ == "__main__":
    main()