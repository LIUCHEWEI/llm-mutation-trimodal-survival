"""
compute_pTMB_new.py
===============
計算 TCGA 特定癌症每個 tumor sample 的：
  - purity, ploidy（來自 ABSOLUTE）
  - 每個突變的 multiplicity, clonality
  - 每個突變的 persistent 分類（only_copy / multi_copy / loss_prone）
  - 每個 tumor sample 的 pTMB、TMB

方法出處：
  Niknafs et al., Nature Medicine 2023
  "Persistent mutation burden drives sustained anti-tumor immune responses"
  Methods: "Evaluation of mutation multiplicity and cancer cell fraction"
           "Assessment of single-copy, multi-copy and persistent TMB"

輸入檔案：
  - mc3.v0.2.8.PUBLIC.maf.gz                        (MC3 somatic mutations)
  - TCGA_mastercalls.abs_segtabs.fixed.txt           (ABSOLUTE CN segments)
  - TCGA_mastercalls.abs_tables_JSedit.fixed.txt     (ABSOLUTE purity/ploidy)
  - patient_list.txt                                 (每行一個 tumor sample barcode，TCGA-XX-XXXX-01A)

輸出檔案：
  - {CANCER}_mutations_annotated.csv   (每個突變的完整註釋)
  - {CANCER}_sample_pTMB.csv           (每個 tumor sample 的 pTMB, TMB, purity, ploidy)
  - {CANCER}_QC_summary.txt            (每步篩選後數量，便於 benchmark)
"""

import pandas as pd
import numpy as np
from scipy.stats import beta as beta_dist
import argparse
import os

# ─────────────────────────────────────────────
# 參數設定
# ─────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--maf",
                    default="mc3.v0.2.8.PUBLIC.maf.gz",
                    help="MC3 MAF 路徑（GRCh37 原始版本）")
# Fix 7: 預設檔名與官方一致（點分隔而非底線）
parser.add_argument("--seg",
                    default="TCGA_mastercalls.abs_segtabs.fixed.txt",
                    help="ABSOLUTE allele-specific CN segment file（GRCh37 座標）")
parser.add_argument("--purity",
                    default="TCGA_mastercalls.abs_tables_JSedit.fixed.txt",
                    help="ABSOLUTE purity/ploidy table")
parser.add_argument("--cancer",
                    default="PAAD",
                    help="癌症標籤，用於輸出檔案命名及癌種特殊邏輯（OV/MESO）")
# Fix 1: patient_list 改為必填；TCGA barcode 無法由前 12 碼判斷癌種
parser.add_argument("--patient_list",
                    required=True,
                    help=("病人或樣本 ID 清單，每行一個。可接受 12 碼 patient ID "
                          "（TCGA-XX-XXXX）或 15 碼 sample type（TCGA-XX-XXXX-01）。"
                          "TCGA barcode 前 12 碼無法判斷癌種，必須提供此清單。"))
parser.add_argument("--outdir",
                    default="output",
                    help="輸出資料夾")
parser.add_argument("--missense_only",
                    action="store_true",
                    help="只保留 Missense_Mutation（其餘 nonsynonymous 類型排除）")
parser.add_argument("--no_nonsense",
                    action="store_true",
                    help="從 nonsynonymous 清單中排除 Nonsense_Mutation")
args = parser.parse_args()

# ── 座標系統警告 ──────────────────────────────
print("=" * 55)
print("重要提醒：")
print("  ABSOLUTE seg file 使用 GRCh37 座標")
print("  請確認 --maf 使用的是 GRCh37 原始 MC3 檔案")
print("  不可使用 CrossMap 轉換後的 GRCh38 版本")
print("=" * 55)

os.makedirs(args.outdir, exist_ok=True)

# QC tracking（Fix 14）
qc = {}

# ─────────────────────────────────────────────
# 共用工具函式
# ─────────────────────────────────────────────

# Fix 8: 標準化 chromosome，涵蓋 "chr"、".0"、數字式 X/Y
def normalize_chromosome(x):
    x = str(x).strip().replace("chr", "")
    x = x.replace(".0", "")
    return x


# Fix 3: Clopper-Pearson exact binomial CI（直接用 scipy.stats.beta，不需 statsmodels）
# 出處：Clopper & Pearson (1934)；等同 proportion_confint(method='beta')
def clopper_pearson_ci(k, n, alpha=0.05):
    lo = beta_dist.ppf(alpha / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta_dist.ppf(1 - alpha / 2, k + 1, n - k) if k < n else 1.0
    return lo, hi


# ─────────────────────────────────────────────
# Step 1: 載入 MAF，篩選目標癌症 + nonsynonymous
# ─────────────────────────────────────────────
# 出處：Niknafs et al., Methods
# "filtered to keep nonsynonymous alterations"
print(f"[1/5] 載入 MC3 MAF，篩選 {args.cancer} + nonsynonymous...")

if args.missense_only:
    NONSYNONYMOUS_TYPES = {"Missense_Mutation"}
    print("  [--missense_only] 僅保留 Missense_Mutation")
else:
    NONSYNONYMOUS_TYPES = {
        "Missense_Mutation", "Nonsense_Mutation", "Frame_Shift_Del",
        "Frame_Shift_Ins", "In_Frame_Del", "In_Frame_Ins",
        "Splice_Site", "Translation_Start_Site", "Nonstop_Mutation",
        "De_novo_Start_InFrame", "De_novo_Start_OutOfFrame"
    }
    if args.no_nonsense:
        NONSYNONYMOUS_TYPES.discard("Nonsense_Mutation")
        print("  [--no_nonsense] 排除 Nonsense_Mutation")

# Fix 1 + Fix 2: 讀取 patient ID（前 12 碼）用於 MAF 過濾。
# ABSOLUTE purity/seg 使用 15 碼格式（TCGA-XX-XXXX-01），sample_id 以 15 碼對齊。
# 若清單已含 15 碼 sample type，str[:12] 仍可正確截取前 12 碼作 patient-level 過濾。
with open(args.patient_list) as f:
    target_ids = set(line.strip()[:12] for line in f if line.strip())
print(f"  → 讀取樣本清單：{len(target_ids)} 個 patient/sample")

# Fix 12: 讀取 Reference_Allele / Tumor_Seq_Allele2（去重複用）
MAF_COLS = [
    "Hugo_Symbol", "Chromosome", "Start_Position", "End_Position",
    "Reference_Allele", "Tumor_Seq_Allele2",
    "Variant_Classification", "Variant_Type",
    "Tumor_Sample_Barcode",
    "t_ref_count", "t_alt_count",
    "t_depth",
]

maf_chunks = []
for chunk in pd.read_csv(
    args.maf, sep="\t", comment="#",
    usecols=lambda c: c in MAF_COLS,
    chunksize=200_000, low_memory=False
):
    # 先篩 nonsynonymous（最大量過濾，先做效率較高）
    chunk = chunk[chunk["Variant_Classification"].isin(NONSYNONYMOUS_TYPES)]
    # OV 排除 indels（Fix 2 保留自前版）
    # 出處："For the ovarian cancer (OV) tumor type, indels were excluded from
    #  all downstream analyses to minimize technical artifacts"
    if args.cancer.upper() == "OV":
        chunk = chunk[~chunk["Variant_Type"].isin(["INS", "DEL"])]
    # 以 patient_id（前 12 碼）篩選，涵蓋同一病人所有 tumor sample
    chunk = chunk[chunk["Tumor_Sample_Barcode"].str[:12].isin(target_ids)]
    # 限定 Sample Type 01 (Primary Solid Tumor)
    chunk = chunk[chunk["Tumor_Sample_Barcode"].str.split("-").str[3].str[:2] == "01"]
    maf_chunks.append(chunk)

maf = pd.concat(maf_chunks, ignore_index=True)
qc["after_nonsynonymous_and_sample_filter"] = len(maf)
print(f"  → 篩選後突變數：{len(maf):,}，樣本數：{maf['Tumor_Sample_Barcode'].nunique()}")

# Fix 8: 標準化 chromosome 後排除 sex chromosomes（涵蓋 X/Y/23/24/chrX 等格式）
# 出處："mutations on sex chromosomes ... were excluded from analyses"
maf["Chromosome"] = maf["Chromosome"].apply(normalize_chromosome)
maf = maf[~maf["Chromosome"].isin(["X", "Y", "23", "24"])]
qc["after_sex_chr_removal"] = len(maf)
print(f"  → 排除 sex chromosomes 後：{len(maf):,} 突變")

# Fix 2: sample_id 用前 15 碼（TCGA-XX-XXXX-01），與 ABSOLUTE purity/seg 格式一致
# ABSOLUTE array/Sample 欄位格式為 TCGA-XX-XXXX-01（無 vial 字母），故用 15 碼對齊
maf["sample_id"]  = maf["Tumor_Sample_Barcode"].str[:15]
maf["patient_id"] = maf["Tumor_Sample_Barcode"].str[:12]

# 計算 VAF
maf["t_alt_count"] = pd.to_numeric(maf["t_alt_count"], errors="coerce")
maf["t_ref_count"] = pd.to_numeric(maf["t_ref_count"], errors="coerce")
maf["t_depth"]     = pd.to_numeric(maf["t_depth"],     errors="coerce")
maf["depth"] = maf["t_depth"].where(
    maf["t_depth"].notna() & (maf["t_depth"] > 0),
    maf["t_ref_count"] + maf["t_alt_count"]
)
maf["vaf"] = maf["t_alt_count"] / maf["depth"]
maf = maf[maf["vaf"].notna() & (maf["depth"] > 0) & maf["t_alt_count"].notna()]
qc["after_valid_vaf"] = len(maf)

# Fix 11 + Fix 12: 去除重複（同一 sample 同一 locus/allele 的多 transcript annotation）
# 出處：MC3 MAF 每個突變可能有多筆 transcript annotation，應以位點為單位去重複
dedup_cols = [
    "Tumor_Sample_Barcode", "Chromosome", "Start_Position", "End_Position",
    "Reference_Allele", "Tumor_Seq_Allele2"
]
before_dedup = len(maf)
maf = maf.drop_duplicates(dedup_cols)
qc["after_deduplication"] = len(maf)
n_dup = before_dedup - len(maf)
print(f"  → 有效 VAF 突變數（去除 {n_dup:,} 重複後）：{len(maf):,}")

# ─────────────────────────────────────────────
# Step 2: 載入 purity / ploidy
# ─────────────────────────────────────────────
print("[2/5] 載入 ABSOLUTE purity/ploidy...")

purity_df = pd.read_csv(args.purity, sep="\t")
purity_df["patient_id"] = purity_df["array"].str[:12]
purity_df = purity_df[purity_df["call status"] == "called"]
purity_df = purity_df[
    ["patient_id", "purity", "ploidy", "Genome doublings"]
].drop_duplicates("patient_id")

print(f"  → ABSOLUTE 有效樣本數：{len(purity_df):,}")

# ─────────────────────────────────────────────
# Step 3: 載入 CN segments，建立快速查詢結構
# ─────────────────────────────────────────────
print("[3/5] 載入 ABSOLUTE CN segments...")

seg = pd.read_csv(args.seg, sep="\t", low_memory=False)
seg["patient_id"] = seg["Sample"].str[:12]
seg["sample_id"]  = seg["Sample"].str[:15]

# 只保留目標 patient
target_patients = set(maf["patient_id"].unique())
seg = seg[seg["patient_id"].isin(target_patients)]

# Fix 8: chromosome normalization（與 MAF 一致）
seg["Chromosome"] = seg["Chromosome"].apply(normalize_chromosome)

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
seg["Modal_HSCN_1"]   = pd.to_numeric(seg["Modal_HSCN_1"],   errors="coerce")
seg["Modal_HSCN_2"]   = pd.to_numeric(seg["Modal_HSCN_2"],   errors="coerce")

# Fix 9: 保存 integer total CN（ABSOLUTE float 可能因精度偏差，用 round 再轉整數）
seg["Modal_Total_CN_int"] = seg["Modal_Total_CN"].round().astype("Int64")

# Fix 10: CN 一致性 QC（total_cn 應等於 HSCN_1 + HSCN_2）
seg["_total_from_alleles"] = seg["Modal_HSCN_1"] + seg["Modal_HSCN_2"]
n_inconsistent = (
    seg["Modal_Total_CN"].notna() &
    seg["_total_from_alleles"].notna() &
    (seg["Modal_Total_CN"].round() != seg["_total_from_alleles"].round())
).sum()
if n_inconsistent > 0:
    print(f"  警告：{n_inconsistent} 筆 CN segment 的 total_cn ≠ HSCN_1 + HSCN_2，"
          "仍使用 Modal_Total_CN 繼續計算")
seg = seg.drop(columns=["_total_from_alleles"])

print(f"  → 目標樣本 CN segments：{len(seg):,} 筆")


def find_cn_for_mutation(row, seg_sample):
    """
    在同一 tumor sample 的 CN segments 中，找對應突變位置的 CN 值。
    回傳 (total_cn, minor_cn, major_cn, total_cn_int)，找不到回傳 (None, None, None, None)。
    """
    chrom = str(row["Chromosome"])   # 已在 Step 1 標準化
    pos   = int(row["Start_Position"])

    match = seg_sample[
        (seg_sample["Chromosome"] == chrom) &
        (seg_sample["Start"] <= pos) &
        (seg_sample["End"]   >= pos)
    ]
    if len(match) == 0:
        return None, None, None, None

    r = match.iloc[0]
    tcn_int = int(r["Modal_Total_CN_int"]) if pd.notna(r["Modal_Total_CN_int"]) else None
    return (
        r["Modal_Total_CN"],
        r["Modal_HSCN_1"],
        r["Modal_HSCN_2"],
        tcn_int,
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
#   Rule 3: CI 完全 > 1           → m > 1，取 ceil(mc_high) 確保 C ≤ 1
# ─────────────────────────────────────────────
print("[4/5] 計算 multiplicity 與 clonality...")


def estimate_multiplicity(alt_count, depth, purity, cn_tumor, cn_normal=2):
    """
    出處：Niknafs et al., Nat Med 2023, Methods
    "Evaluation of mutation multiplicity and cancer cell fraction"

    Fix 3: 使用 Clopper-Pearson exact CI（由觀察 alt_count 建構 VAF CI），
           取代舊版 binom.interval（為 prediction interval，非 CI）。
    Fix 3: 直接使用傳入的 alt_count，不再用 round(vaf * depth) 近似。

    回傳：(multiplicity: int, clonality: str)
    """
    if pd.isna(purity) or pd.isna(cn_tumor):
        return np.nan, "unknown"
    if purity <= 0 or depth <= 0 or cn_tumor < 0:
        return np.nan, "unknown"
    if pd.isna(alt_count) or alt_count < 0:
        return np.nan, "unknown"

    k = int(alt_count)
    n = int(depth)
    if k > n:
        return np.nan, "unknown"

    # Fix 3: Clopper-Pearson CI（等同 statsmodels proportion_confint(method='beta')）
    ci_low_vaf, ci_high_vaf = clopper_pearson_ci(k, n, alpha=0.05)

    # 將 VAF CI 轉換為 mC（= multiplicity × CCF）的 CI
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
    # 出處："except cases where it is within a tolerance threshold of 1 (C > 0.75)"
    elif mc_high < 1:
        if mc_high > 0.75:
            return 1, "clonal"
        return 1, "subclonal"

    # Rule 3: CI 完全 > 1 → m > 1
    # 出處："m is assigned to make the CI fall within the expected [0,1] range"
    # 需確保 C = mC / m ≤ 1，即 m ≥ mc_high → 使用 ceil 而非 floor
    else:
        m = int(np.ceil(mc_high))
        m = max(m, 2)
        return m, "clonal"


seg_by_patient = {pid: grp.reset_index(drop=True)
                  for pid, grp in seg.groupby("patient_id")}

maf = maf.merge(purity_df, on="patient_id", how="inner")
qc["after_purity_merge"] = len(maf)
print(f"  → 成功對應 purity 的突變數：{len(maf):,}")

results = []
total = len(maf)

for i, (_, row) in enumerate(maf.iterrows()):
    if i % 5000 == 0:
        print(f"  處理中：{i:,} / {total:,}", end="\r")

    sid = row["sample_id"]
    pid = row["patient_id"]
    seg_s = seg_by_patient.get(pid)

    total_cn = minor_cn = major_cn = total_cn_int = None
    if seg_s is not None:
        total_cn, minor_cn, major_cn, total_cn_int = find_cn_for_mutation(row, seg_s)

    # Fix 4: 無 CN assignment 直接設為 unknown，不 fallback 成 diploid
    # 出處："loci lacking allele-specific copy number assignment were excluded"
    if total_cn is None or pd.isna(total_cn):
        mult, clonal = np.nan, "unknown"
    else:
        mult, clonal = estimate_multiplicity(
            alt_count=row["t_alt_count"],   # Fix 3: 使用原始 alt_count
            depth=row["depth"],
            purity=row["purity"],
            cn_tumor=total_cn
        )

    results.append({
        "sample_id":              sid,
        "patient_id":             pid,
        "Hugo_Symbol":            row["Hugo_Symbol"],
        "Chromosome":             row["Chromosome"],
        "Start_Position":         row["Start_Position"],
        "Reference_Allele":       row["Reference_Allele"],
        "Tumor_Seq_Allele2":      row["Tumor_Seq_Allele2"],
        "Variant_Classification": row["Variant_Classification"],
        "t_alt_count":            row["t_alt_count"],
        "depth":                  row["depth"],
        "vaf":                    row["vaf"],
        "purity":                 row["purity"],
        "ploidy":                 row["ploidy"],
        "Genome_doublings":       row["Genome doublings"],
        "total_cn":               total_cn,
        "total_cn_int":           total_cn_int,
        "minor_cn":               minor_cn,
        "major_cn":               major_cn,
        "multiplicity":           mult,
        "clonality":              clonal,
        "has_cn_assignment":      total_cn is not None,
    })

print(f"\n  → 完成")
annotated = pd.DataFrame(results)
qc["with_cn_assignment"]    = int(annotated["has_cn_assignment"].sum())
qc["without_cn_assignment"] = int((~annotated["has_cn_assignment"]).sum())

# ─────────────────────────────────────────────
# Step 5: 突變分類與 pTMB 計算
# ─────────────────────────────────────────────
# 出處：Niknafs et al., Methods
# "Assessment of single-copy, multi-copy and persistent TMB"
#
# only_copy  : total_cn == 1（haploid region，deletion 致命）
# multi_copy : multiplicity > 1（突變存在多份拷貝）
# loss_prone : 其他（可被 chromosomal deletion 消除）
# pTMB       : only_copy + multi_copy（MESO 除外）
# ─────────────────────────────────────────────
print("[5/5] 突變分類與 pTMB 統計...")


def classify_mutation(row):
    if not row["has_cn_assignment"]:
        return "no_cn"
    # Fix 9: 用整數 total_cn_int 判斷 only_copy，避免浮點精度問題
    if row["total_cn_int"] is None:
        return "no_cn"
    if row["total_cn_int"] == 1:
        return "only_copy"
    elif pd.notna(row["multiplicity"]) and row["multiplicity"] > 1:
        return "multi_copy"
    else:
        return "loss_prone"


annotated["mutation_class"] = annotated.apply(classify_mutation, axis=1)

# 例外：MESO 只計算 only_copy（Fix 3 from previous version，保留）
# 出處：Niknafs et al., Methods（MESO 特殊處理）
if args.cancer.upper() == "MESO":
    annotated["is_persistent"] = annotated["mutation_class"] == "only_copy"
    print("  注意：MESO 模式 — pTMB 僅計算 only_copy 突變（不含 multi_copy）")
else:
    annotated["is_persistent"] = annotated["mutation_class"].isin(["only_copy", "multi_copy"])

# Fix 5: 補充 clonal 相關欄位，供 clonal pTMB 計算
# 出處：原文亦分析 clonal persistent / clonal only-copy / clonal multi-copy
annotated["is_clonal"]            = annotated["clonality"] == "clonal"
annotated["is_clonal_persistent"] = annotated["is_persistent"] & annotated["is_clonal"]
annotated["is_clonal_only_copy"]  = (annotated["mutation_class"] == "only_copy")  & annotated["is_clonal"]
annotated["is_clonal_multi_copy"] = (annotated["mutation_class"] == "multi_copy") & annotated["is_clonal"]
annotated["is_clonal_loss_prone"] = (annotated["mutation_class"] == "loss_prone") & annotated["is_clonal"]

# 儲存突變層級結果
mut_out = os.path.join(args.outdir, f"{args.cancer}_mutations_annotated.csv")
annotated.to_csv(mut_out, index=False)
print(f"  → 突變註釋檔儲存：{mut_out}")

valid = annotated[annotated["mutation_class"] != "no_cn"]
qc["no_cn_mutations"] = int((annotated["mutation_class"] == "no_cn").sum())
qc["valid_mutations"]  = len(valid)

patient_stats = valid.groupby("patient_id").agg(
    purity                  = ("purity",                 "first"),
    ploidy                  = ("ploidy",                 "first"),
    genome_doublings        = ("Genome_doublings",       "first"),
    TMB                     = ("Hugo_Symbol",            "count"),
    pTMB                    = ("is_persistent",          "sum"),
    only_copy_count         = ("mutation_class",         lambda x: (x == "only_copy").sum()),
    multi_copy_count        = ("mutation_class",         lambda x: (x == "multi_copy").sum()),
    loss_prone_count        = ("mutation_class",         lambda x: (x == "loss_prone").sum()),
    clonal_pTMB             = ("is_clonal_persistent",  "sum"),
    clonal_only_copy_count  = ("is_clonal_only_copy",   "sum"),
    clonal_multi_copy_count = ("is_clonal_multi_copy",  "sum"),
    clonal_loss_prone_count = ("is_clonal_loss_prone",  "sum"),
    n_samples               = ("sample_id",              "nunique"),
).reset_index()

patient_stats["pTMB_fraction"] = patient_stats["pTMB"] / patient_stats["TMB"]

qc["num_patients"]         = len(patient_stats)
qc["median_TMB"]           = round(float(patient_stats["TMB"].median()), 2)
qc["median_pTMB"]          = round(float(patient_stats["pTMB"].median()), 2)
qc["median_pTMB_fraction"] = round(float(patient_stats["pTMB_fraction"].median()), 4)

pat_out = os.path.join(args.outdir, f"{args.cancer}_patient_pTMB.csv")
patient_stats.to_csv(pat_out, index=False)
print(f"  → Patient 統計檔儲存：{pat_out}")

# Fix 14: 輸出 QC summary
qc_out = os.path.join(args.outdir, f"{args.cancer}_QC_summary.txt")
with open(qc_out, "w") as f:
    f.write(f"QC Summary — {args.cancer}\n")
    f.write("=" * 50 + "\n")
    labels = {
        "after_nonsynonymous_and_sample_filter": "Mutations after nonsynonymous + sample filter",
        "after_sex_chr_removal":                 "Mutations after sex chromosome removal",
        "after_valid_vaf":                       "Mutations after valid VAF filter",
        "after_deduplication":                   "Mutations after deduplication",
        "after_purity_merge":                    "Mutations after purity merge (inner join)",
        "with_cn_assignment":                    "Mutations with CN assignment",
        "without_cn_assignment":                 "Mutations without CN assignment (excluded)",
        "no_cn_mutations":                       "Mutations classified as no_cn",
        "valid_mutations":                       "Final valid mutations (with CN assignment)",
        "num_patients":                          "Number of patients",
        "median_TMB":                            "Median TMB",
        "median_pTMB":                           "Median pTMB",
        "median_pTMB_fraction":                  "Median pTMB fraction",
    }
    for k, label in labels.items():
        f.write(f"{label}: {qc.get(k, 'N/A')}\n")
print(f"  → QC 摘要儲存：{qc_out}")

# 摘要
print("\n" + "=" * 50)
print(f"癌症：{args.cancer}")
print(f"Patient 數：{len(patient_stats)}")
print(f"中位 TMB：{patient_stats['TMB'].median():.1f}")
print(f"中位 pTMB：{patient_stats['pTMB'].median():.1f}")
print(f"中位 purity：{patient_stats['purity'].median():.3f}")
print(f"中位 ploidy：{patient_stats['ploidy'].median():.3f}")
print(f"\n突變分類分佈：")
print(valid["mutation_class"].value_counts())
print("=" * 50)
