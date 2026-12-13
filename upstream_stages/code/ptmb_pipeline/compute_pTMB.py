"""
compute_pTMB.py
===============
計算 TCGA 特定癌症（預設 PAAD）每個病人的：
  - purity, ploidy（來自 ABSOLUTE）
  - 每個突變的 multiplicity, clonality
  - 每個突變的 persistent 分類（only_copy / multi_copy / loss_prone）
  - 每個病人的 pTMB、TMB

方法出處：
  Niknafs et al., Nature Medicine 2023
  "Persistent mutation burden drives sustained anti-tumor immune responses"
  Methods: "Evaluation of mutation multiplicity and cancer cell fraction"
           "Assessment of single-copy, multi-copy and persistent TMB"

輸入檔案：
  - mc3.v0.2.8.PUBLIC.maf.gz          (MC3 somatic mutations)
  - TCGA_mastercalls.abs_segtabs.fixed.txt   (ABSOLUTE CN segments)
  - TCGA_mastercalls.abs_tables_JSedit.fixed.txt  (ABSOLUTE purity/ploidy)

輸出檔案：
  - {CANCER}_mutations_annotated.csv   (每個突變的完整註釋)
  - {CANCER}_patient_pTMB.csv          (每個病人的 pTMB, TMB, purity, ploidy)
"""

import pandas as pd
import numpy as np
from scipy import stats
import argparse
import os

# ─────────────────────────────────────────────
# 參數設定
# ─────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--maf",
                    default="mc3.v0.2.8.PUBLIC.maf.gz",
                    help="MC3 MAF 路徑（必須使用 GRCh37 原始版本，不可用 liftover 後的 GRCh38）")
parser.add_argument("--seg",
                    default="TCGA_mastercalls_abs_segtabs_fixed.txt",
                    help="ABSOLUTE seg file 路徑（GRCh37 座標）")
parser.add_argument("--purity",
                    default="TCGA_mastercalls_abs_tables_JSedit_fixed.txt",
                    help="ABSOLUTE purity/ploidy table 路徑")
parser.add_argument("--cancer",
                    default="PAAD",
                    help="癌症標籤，僅用於輸出檔案命名")
parser.add_argument("--patient_list",
                    default=None,
                    help=("病人 ID 清單（每行一個 TCGA barcode 前 12 碼，如 TCGA-IB-7646）。"
                          "若不提供，則使用 MAF 與 purity table 共有的所有病人。"))
parser.add_argument("--outdir",
                    default="output",
                    help="輸出資料夾")
args = parser.parse_args()

# ── 座標系統警告 ──────────────────────────────
print("=" * 55)
print("重要提醒：")
print("  ABSOLUTE seg file 使用 GRCh37 座標")
print("  請確認 --maf 使用的是 GRCh37 原始 MC3 檔案")
print("  不可使用 CrossMap 轉換後的 GRCh38 版本")
print("=" * 55)

os.makedirs(args.outdir, exist_ok=True)

# ─────────────────────────────────────────────
# Step 1: 載入 MAF，篩選目標癌症 + nonsynonymous
# ─────────────────────────────────────────────
# 出處：Niknafs et al., Methods
# "filtered to keep nonsynonymous alterations"
print(f"[1/5] 載入 MC3 MAF，篩選 {args.cancer} + nonsynonymous...")

NONSYNONYMOUS_TYPES = {
    "Missense_Mutation", "Nonsense_Mutation", "Frame_Shift_Del",
    "Frame_Shift_Ins", "In_Frame_Del", "In_Frame_Ins",
    "Splice_Site", "Translation_Start_Site", "Nonstop_Mutation",
    "De_novo_Start_InFrame", "De_novo_Start_OutOfFrame"
}

# ── 載入病人 ID 清單 ──────────────────────────
# 說明：TCGA barcode 格式為 TCGA-XX-XXXX-01A-...
# "PAAD" 等癌症名稱不在 barcode 中，必須提供病人清單
# 來源：GDC manifest、cBioPortal、或你已有的臨床 CSV
if args.patient_list:
    with open(args.patient_list) as f:
        # 前 12 碼（TCGA-XX-XXXX），與 MAF Tumor_Sample_Barcode 前 12 碼對應
        target_ids = set(line.strip()[:12] for line in f if line.strip())
    print(f"  → 讀取病人清單：{len(target_ids)} 個樣本")
else:
    target_ids = None
    print("  → 未提供 --patient_list，將使用 MAF 與 purity table 的交集")

# 只讀取需要的欄位，節省記憶體
MAF_COLS = [
    "Hugo_Symbol", "Chromosome", "Start_Position", "End_Position",
    "Variant_Classification", "Variant_Type",
    "Tumor_Sample_Barcode",
    "t_ref_count", "t_alt_count",   # 計算 VAF 用
    "t_depth",                       # 直接 depth（優先使用）
]

maf_chunks = []
for chunk in pd.read_csv(
    args.maf, sep="\t", comment="#",
    usecols=lambda c: c in MAF_COLS,
    chunksize=200_000, low_memory=False
):
    # Step 1: 先篩 nonsynonymous
    chunk = chunk[chunk["Variant_Classification"].isin(NONSYNONYMOUS_TYPES)]
    # Step 2: 若有病人清單則篩選
    if target_ids is not None:
        chunk = chunk[chunk["Tumor_Sample_Barcode"].str[:12].isin(target_ids)]
    maf_chunks.append(chunk)

maf = pd.concat(maf_chunks, ignore_index=True)
print(f"  → 篩選後突變數：{len(maf):,}，病人數：{maf['Tumor_Sample_Barcode'].nunique()}")

# 出處：Niknafs et al., Methods
# "mutations on sex chromosomes ... were excluded from analyses"
maf = maf[~maf["Chromosome"].astype(str).isin(["X", "Y", "chrX", "chrY"])]
print(f"  → 排除 sex chromosomes 後：{len(maf):,} 突變")

# 標準化 barcode：取前 12 碼 (TCGA-XX-XXXX)
# 與 ABSOLUTE table 的 array 欄位前 12 碼對應
maf["patient_id"] = maf["Tumor_Sample_Barcode"].str[:12]

# 計算 VAF
# MC3 MAF 有 t_depth（欄位 40）直接使用
# t_ref_count（41）+ t_alt_count（42）作為備用驗證
maf["t_alt_count"] = pd.to_numeric(maf["t_alt_count"], errors="coerce")
maf["t_ref_count"] = pd.to_numeric(maf["t_ref_count"], errors="coerce")
maf["t_depth"]     = pd.to_numeric(maf["t_depth"],     errors="coerce")
# 優先用 t_depth；若缺則用 ref+alt 加總
maf["depth"] = maf["t_depth"].where(
    maf["t_depth"].notna() & (maf["t_depth"] > 0),
    maf["t_ref_count"] + maf["t_alt_count"]
)
maf["vaf"] = maf["t_alt_count"] / maf["depth"]
maf = maf[maf["vaf"].notna() & (maf["depth"] > 0)]
print(f"  → 有效 VAF 突變數：{len(maf):,}")

# ─────────────────────────────────────────────
# Step 2: 載入 purity / ploidy
# ─────────────────────────────────────────────
print("[2/5] 載入 ABSOLUTE purity/ploidy...")

purity_df = pd.read_csv(args.purity, sep="\t")
# array 欄位格式：TCGA-XX-XXXX-01（前 15 碼即為 patient_id）
purity_df["patient_id"] = purity_df["array"].str[:12]
purity_df = purity_df[purity_df["call status"] == "called"]
purity_df = purity_df[["patient_id", "purity", "ploidy", "Genome doublings"]].drop_duplicates("patient_id")

print(f"  → ABSOLUTE 有效樣本數：{len(purity_df):,}")

# ─────────────────────────────────────────────
# Step 3: 載入 CN segments，建立快速查詢結構
# ─────────────────────────────────────────────
print("[3/5] 載入 ABSOLUTE CN segments...")

seg = pd.read_csv(args.seg, sep="\t", low_memory=False)
seg["patient_id"] = seg["Sample"].str[:12]

# 只保留目標癌症的病人
target_patients = set(maf["patient_id"].unique())
seg = seg[seg["patient_id"].isin(target_patients)]

seg["Chromosome"] = seg["Chromosome"].astype(str).str.replace(r"\.0$", "", regex=True)
seg["Start"] = pd.to_numeric(seg["Start"], errors="coerce")
seg["End"]   = pd.to_numeric(seg["End"],   errors="coerce")
n_before = len(seg)
seg = seg.dropna(subset=["Start", "End"])
n_dropped = n_before - len(seg)
if n_dropped > 0:
    print(f"  → 排除 Start/End 為 NaN 的 segment：{n_dropped} 筆")
seg["Start"] = seg["Start"].astype(int)
seg["End"]   = seg["End"].astype(int)
seg["Modal_Total_CN"] = pd.to_numeric(seg["Modal_Total_CN"], errors="coerce")
seg["Modal_HSCN_1"]   = pd.to_numeric(seg["Modal_HSCN_1"],   errors="coerce")  # minor allele CN
seg["Modal_HSCN_2"]   = pd.to_numeric(seg["Modal_HSCN_2"],   errors="coerce")  # major allele CN

print(f"  → 目標癌症 CN segments：{len(seg):,} 筆")


def find_cn_for_mutation(row, seg_patient):
    """
    給定一個突變位置，在該病人的 CN segments 中找對應的 CN 值
    回傳 (total_cn, minor_cn, major_cn)，找不到回傳 (None, None, None)
    """
    chrom = str(row["Chromosome"]).replace("chr", "")
    pos   = int(row["Start_Position"])

    match = seg_patient[
        (seg_patient["Chromosome"] == chrom) &
        (seg_patient["Start"] <= pos) &
        (seg_patient["End"]   >= pos)
    ]
    if len(match) == 0:
        return None, None, None

    r = match.iloc[0]
    return (
        r["Modal_Total_CN"],
        r["Modal_HSCN_1"],   # minor allele CN
        r["Modal_HSCN_2"],   # major allele CN
    )


# ─────────────────────────────────────────────
# Step 4: 計算 multiplicity 與 clonality
# ─────────────────────────────────────────────
# 出處：Niknafs et al., Methods
# "Evaluation of mutation multiplicity and cancer cell fraction"
#
# V_exp = (m * C * alpha) / (alpha * n_T + (1 - alpha) * n_N)
#
# 判斷規則：
#   Rule 1: 95% CI 的 mC 包含整數 → clonal，該整數為 multiplicity
#   Rule 2: 整個 CI < 1           → subclonal，multiplicity = 1
#   Rule 3: CI 完全 > 1           → m > 1，取使 CI 落在 [0,1] 的 m
# ─────────────────────────────────────────────
print("[4/5] 計算 multiplicity 與 clonality...")

def estimate_multiplicity(vaf, depth, purity, cn_tumor, cn_normal=2):
    """
    出處：Niknafs et al., Nat Med 2023, Methods
    "Evaluation of mutation multiplicity and cancer cell fraction"

    回傳：(multiplicity: int, clonality: str)
    """
    if pd.isna(vaf) or pd.isna(purity) or pd.isna(cn_tumor):
        return np.nan, "unknown"
    if purity <= 0 or depth <= 0 or cn_tumor < 0:
        return np.nan, "unknown"

    n_alt = round(vaf * depth)
    # 95% CI for VAF (binomial)
    # 出處同上，"a 95% confidence interval (CI) is constructed for V_exp"
    ci_low_reads, ci_high_reads = stats.binom.interval(0.95, n=int(depth), p=vaf)
    ci_low_vaf  = ci_low_reads  / depth
    ci_high_vaf = ci_high_reads / depth

    # 將 VAF CI 轉換為 mC 的 CI
    # denom = alpha * n_T + (1 - alpha) * n_N
    denom = purity * cn_tumor + (1 - purity) * cn_normal
    if denom <= 0:
        return np.nan, "unknown"

    mc_low  = ci_low_vaf  * denom / purity
    mc_high = ci_high_vaf * denom / purity

    # Rule 1: CI 包含整數 → clonal
    integers_in_ci = [i for i in range(1, 10) if mc_low <= i <= mc_high]
    if integers_in_ci:
        return integers_in_ci[0], "clonal"

    # Rule 2: 整個 CI < 1 → subclonal，m = 1
    #         但若 mc_high > 0.75（tolerance threshold），仍視為 clonal
    #         出處同上："except cases where it is within a tolerance threshold of 1 (C > 0.75)"
    elif mc_high < 1:
        if mc_high > 0.75:
            return 1, "clonal"
        return 1, "subclonal"

    # Rule 3: CI 完全 > 1 → m > 1
    else:
        m = int(np.floor(mc_high))
        m = max(m, 2)
        return m, "clonal"


# 建立 per-patient seg 索引加速查詢
seg_by_patient = {pid: grp.reset_index(drop=True)
                  for pid, grp in seg.groupby("patient_id")}

# 合併 purity 到 maf
maf = maf.merge(purity_df, on="patient_id", how="inner")
print(f"  → 成功對應 purity 的突變數：{len(maf):,}")

results = []
total = len(maf)

for i, (_, row) in enumerate(maf.iterrows()):
    if i % 5000 == 0:
        print(f"  處理中：{i:,} / {total:,}", end="\r")

    pid = row["patient_id"]
    seg_p = seg_by_patient.get(pid)

    total_cn, minor_cn, major_cn = (None, None, None)
    if seg_p is not None:
        total_cn, minor_cn, major_cn = find_cn_for_mutation(row, seg_p)

    mult, clonal = estimate_multiplicity(
        vaf      = row["vaf"],
        depth    = row["depth"],
        purity   = row["purity"],
        cn_tumor = total_cn if total_cn is not None else 2  # fallback: diploid
    )

    results.append({
        "patient_id":            pid,
        "Hugo_Symbol":           row["Hugo_Symbol"],
        "Chromosome":            row["Chromosome"],
        "Start_Position":        row["Start_Position"],
        "vaf":                   row["vaf"],
        "depth":                 row["depth"],
        "purity":                row["purity"],
        "ploidy":                row["ploidy"],
        "total_cn":              total_cn,
        "minor_cn":              minor_cn,
        "major_cn":              major_cn,
        "multiplicity":          mult,
        "clonality":             clonal,
        "has_cn_assignment":     total_cn is not None,
    })

print(f"\n  → 完成")
annotated = pd.DataFrame(results)

# ─────────────────────────────────────────────
# Step 5: 突變分類與 pTMB 計算
# ─────────────────────────────────────────────
# 出處：Niknafs et al., Methods
# "Assessment of single-copy, multi-copy and persistent TMB"
#
# only_copy  : total_cn == 1（haploid region，deletion 致命）
# multi_copy : multiplicity > 1（突變存在多份拷貝）
# loss_prone : 其他（diploid，可被 chromosomal deletion 消除）
# pTMB       : only_copy + multi_copy
#
# 排除：無 CN assignment、sex chromosomes（已在 Step 1 排除）
# 出處同上："mutations on sex chromosomes or on loci lacking allele-specific
#           copy number assignment were excluded from analyses"
# ─────────────────────────────────────────────
print("[5/5] 突變分類與 pTMB 統計...")

def classify_mutation(row):
    if not row["has_cn_assignment"] or pd.isna(row["total_cn"]):
        return "no_cn"
    if row["total_cn"] == 1:
        return "only_copy"
    elif pd.notna(row["multiplicity"]) and row["multiplicity"] > 1:
        return "multi_copy"
    else:
        return "loss_prone"

annotated["mutation_class"] = annotated.apply(classify_mutation, axis=1)
annotated["is_persistent"]  = annotated["mutation_class"].isin(["only_copy", "multi_copy"])
annotated["is_clonal"]      = annotated["clonality"] == "clonal"

# 儲存突變層級結果
mut_out = os.path.join(args.outdir, f"{args.cancer}_mutations_annotated.csv")
annotated.to_csv(mut_out, index=False)
print(f"  → 突變註釋檔儲存：{mut_out}")

# 計算 per-patient 統計
# 只計算有 CN assignment 的突變（出處同上）
valid = annotated[annotated["mutation_class"] != "no_cn"]

patient_stats = valid.groupby("patient_id").agg(
    purity          = ("purity",           "first"),
    ploidy          = ("ploidy",           "first"),
    TMB             = ("Hugo_Symbol",      "count"),          # 所有 nonsynonymous
    pTMB            = ("is_persistent",    "sum"),            # only_copy + multi_copy
    only_copy_count = ("mutation_class",   lambda x: (x == "only_copy").sum()),
    multi_copy_count= ("mutation_class",   lambda x: (x == "multi_copy").sum()),
    loss_prone_count= ("mutation_class",   lambda x: (x == "loss_prone").sum()),
    clonal_count    = ("is_clonal",        "sum"),
).reset_index()

patient_stats["pTMB_fraction"] = patient_stats["pTMB"] / patient_stats["TMB"]

# 儲存病人層級結果
pat_out = os.path.join(args.outdir, f"{args.cancer}_patient_pTMB.csv")
patient_stats.to_csv(pat_out, index=False)
print(f"  → 病人統計檔儲存：{pat_out}")

# 摘要
print("\n" + "="*50)
print(f"癌症：{args.cancer}")
print(f"病人數：{len(patient_stats)}")
print(f"中位 TMB：{patient_stats['TMB'].median():.1f}")
print(f"中位 pTMB：{patient_stats['pTMB'].median():.1f}")
print(f"中位 purity：{patient_stats['purity'].median():.3f}")
print(f"中位 ploidy：{patient_stats['ploidy'].median():.3f}")
print(f"\n突變分類分佈：")
print(valid["mutation_class"].value_counts())
print("="*50)
