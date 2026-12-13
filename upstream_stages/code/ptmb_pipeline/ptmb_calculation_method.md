# pTMB 計算方法文件

**方法來源：Niknafs et al., *Nature Medicine*, 2023**
> "Persistent mutation burden drives sustained anti-tumor immune responses"

---

## 方法二：使用 TCGA PanCancer Atlas 預處理資料

---

## 第一步：下載所需資料

### 1-A. Somatic Mutation Calls（MAF 格式）

> **出處：** Niknafs et al., *Nat Med* 2023, Methods → "Whole exome sequencing and sequence data processing"
>
> *"Whole exome sequencing-derived multi-center mutation calls from the TCGA pan-cancer atlas were retrieved from the NCI Genomic Data Commons and filtered to keep nonsynonymous alterations."*

- 下載網址：https://gdc.cancer.gov/about-data/publications/mc3-2017
- 檔案名稱：`mc3.v0.2.8.PUBLIC.maf.gz`
- 約 1.5 GB，open access，無需授權
- **注意：必須使用 GRCh37 原始版本，不可使用 CrossMap 轉換後的 GRCh38 版本**（ABSOLUTE seg file 座標為 GRCh37）

### 1-B. Allele-Specific Copy Number Profiles（含 purity、ploidy）

> **出處：** Niknafs et al., *Nat Med* 2023, Methods → "Whole exome sequencing and sequence data processing"
>
> *"Somatic copy number profiles including estimates of tumor purity and ploidy, as well as allele-specific copy number states, were acquired via the pan-cancer atlas."*

- 下載網址：https://gdc.cancer.gov/about-data/publications/pancanatlas
- 需要的具體檔案：
  - `TCGA_mastercalls.abs_segtabs.fixed.txt` — ABSOLUTE copy number segments，含每個 segment 的 `Modal_Total_CN`、`Modal_HSCN_1`（minor allele CN）、`Modal_HSCN_2`（major allele CN）
  - `TCGA_mastercalls.abs_tables_JSedit.fixed.txt` — per-sample purity 與 ploidy 估計值

### 1-C. 病人清單

- 從 GDC sample sheet 的 `Tissue Type == Tumor` 欄位提取 Case ID（前 12 碼，格式：`TCGA-XX-XXXX`）
- Normal 樣本排除，不參與計算

---

## 第二步：Mutation Multiplicity 計算

> **出處：** Niknafs et al., *Nat Med* 2023, Methods → "Evaluation of mutation multiplicity and cancer cell fraction"

### 核心公式

$$V_{exp} = \frac{m \cdot C \cdot \alpha}{\alpha \cdot n_T + (1 - \alpha) \cdot n_N}$$

| 符號 | 意義 |
|------|------|
| $\alpha$ | tumor purity |
| $n_T$ | tumor copy number（來自 ABSOLUTE segments） |
| $n_N$ | normal copy number（通常為 2） |
| $C$ | cancer cell fraction |
| $m$ | multiplicity（每個癌細胞中帶有突變的拷貝數） |

### 判斷規則

> **出處同上**

- **Rule 1**：若 95% CI 的 $mC$ 包含整數，則該突變為 **clonal**，該整數即為 multiplicity
- **Rule 2**：若整個 CI 低於 1，則 multiplicity = 1，該突變為 **subclonal**（除非 $mC_{high} > 0.75$ 容忍閾值內，仍視為 clonal）
- **Rule 3**：若 95% CI 完全高於 1 且不包含整數，則 $m > 1$，賦值使 CI 落在 $[0, 1]$ 範圍內

### Python 實作

```python
from scipy import stats
import numpy as np

def estimate_multiplicity(vaf, depth, purity, cn_tumor, cn_normal=2):
    """
    出處：Niknafs et al., Nat Med 2023, Methods
    "Evaluation of mutation multiplicity and cancer cell fraction"
    """
    # 95% CI for observed VAF (binomial)
    ci_low_r, ci_high_r = stats.binom.interval(0.95, n=int(depth), p=vaf)
    ci_low  = ci_low_r  / depth
    ci_high = ci_high_r / depth

    # 將 VAF CI 轉換為 mC 的 CI
    denom   = purity * cn_tumor + (1 - purity) * cn_normal
    mc_low  = ci_low  * denom / purity
    mc_high = ci_high * denom / purity

    # Rule 1: CI 包含整數 → clonal
    integers_in_ci = [i for i in range(1, 10) if mc_low <= i <= mc_high]
    if integers_in_ci:
        return integers_in_ci[0], "clonal"

    # Rule 2: 整個 CI < 1 → subclonal，m = 1
    elif mc_high < 1:
        if mc_high > 0.75:   # tolerance threshold
            return 1, "clonal"
        return 1, "subclonal"

    # Rule 3: CI 完全 > 1 → m > 1
    else:
        return max(int(np.floor(mc_high)), 2), "clonal"
```

---

## 第三步：突變分類

> **出處：** Niknafs et al., *Nat Med* 2023, Methods → "Assessment of single-copy, multi-copy and persistent TMB"
>
> *"The nonsynonymous somatic mutations in each tumor were intersected with the segmental integer copy number profile to assign minor and major copy number states to the mutated loci."*
>
> *"Mutations present in more than one copy per cancer cell constituted the multi-copy category. Those present in regions of the genome with a single copy (total copy number = 1) were included in the single-copy category. The pTMB was defined as the number of mutations in either the multi-copy or single-copy category."*

### 分類定義

| 類別 | 條件 | 說明 |
|------|------|------|
| `only_copy` | `total_cn == 1` | 突變位於單套染色體區域，deletion 對細胞致命 |
| `multi_copy` | `multiplicity > 1` | 突變存在多份拷貝，需多個基因組事件才能消除 |
| `loss_prone` | 其餘 | 位於二倍體區域，可被 chromosomal deletion 消除 |
| `pTMB` | `only_copy + multi_copy` | persistent TMB |

### Python 實作

```python
def classify_mutation(total_cn, multiplicity):
    """
    出處：Niknafs et al., Nat Med 2023, Methods
    "Assessment of single-copy, multi-copy and persistent TMB"
    """
    if total_cn == 1:
        return "only_copy"
    elif pd.notna(multiplicity) and multiplicity > 1:
        return "multi_copy"
    else:
        return "loss_prone"

def compute_pTMB(patient_mutations):
    """
    pTMB = only_copy + multi_copy
    """
    return sum(1 for m in patient_mutations
               if m["category"] in ["only_copy", "multi_copy"])
```

---

## 第四步：排除條件

> **出處：** Niknafs et al., *Nat Med* 2023, Methods → "Assessment of single-copy, multi-copy and persistent TMB"
>
> *"Finally, to achieve harmonized comparisons, mutations on sex chromosomes or on loci lacking allele-specific copy number assignment were excluded from analyses."*

排除項目：
- Sex chromosomes（X、Y）
- 無法對應到 ABSOLUTE CN segments 的突變位置（`no_cn`）

---

## 第五步：PAAD 特定注意事項

> **出處：** Niknafs et al., *Nat Med* 2023, Methods → "Assessment of single-copy, multi-copy and persistent TMB"
>
> *"For mesotheliomas, given the predominance of copy number losses, the persistent mutation burden was limited to mutations within single-copy regions of the genome."*

PAAD 不適用此特殊限制（mesothelioma 專屬），使用 `only_copy + multi_copy` 的完整定義。

生物背景補充：PAAD 屬於低 TMB 癌種，Niknafs Fig. 1d 顯示 PAAD 的 only-copy fraction 相對偏高，與胰臟癌染色體不穩定性的生物背景一致，可作為論文討論的切入點。

---

## 整體 Pipeline 流程

```
mc3.v0.2.8.PUBLIC.maf.gz（GRCh37，nonsynonymous）
            │
            ▼
  篩選目標病人（Tumor only，184 samples）
  排除 sex chromosomes
            │
            ▼
  Intersect with ABSOLUTE CN segments（GRCh37）
  → 取得每個突變的 total_CN, minor_CN, major_CN
            │
            ▼
  計算 multiplicity & clonality
  （使用 ABSOLUTE purity per patient）
            │
            ▼
  分類：only_copy / multi_copy / loss_prone
            │
            ▼
  pTMB = count(only_copy) + count(multi_copy) per patient
  輸出：purity, ploidy, TMB, pTMB, pTMB_fraction
```

---

## 執行指令

```bash
python compute_pTMB.py \
  --maf          mc3.v0.2.8.PUBLIC.maf.gz \
  --seg          TCGA_mastercalls_abs_segtabs_fixed.txt \
  --purity       TCGA_mastercalls_abs_tables_JSedit_fixed.txt \
  --cancer       PAAD \
  --patient_list PAAD_tumor_patient_list.txt \
  --outdir       output/
```

### 輸出檔案

| 檔案 | 內容 |
|------|------|
| `PAAD_mutations_annotated.csv` | 突變層級，含 multiplicity、clonality、mutation_class |
| `PAAD_patient_pTMB.csv` | 病人層級，含 purity、ploidy、TMB、pTMB、pTMB_fraction |

---

## 參考文獻

1. Niknafs N, et al. Persistent mutation burden drives sustained anti-tumor immune responses. *Nature Medicine*. 2023;29:440–449. https://doi.org/10.1038/s41591-022-02163-w

2. Shen R, Seshan VE. FACETS: allele-specific copy number and clonal heterogeneity analysis tool for high-throughput DNA sequencing. *Nucleic Acids Research*. 2016;44(16):e131.