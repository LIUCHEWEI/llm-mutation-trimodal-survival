# pTMB Pipeline

計算 TCGA 癌症樣本中的 **Persistent Tumor Mutation Burden (pTMB)**，實作 Niknafs et al., *Nature Medicine* 2023 的方法。

> Niknafs N, et al. "Persistent mutation burden drives sustained anti-tumor immune responses." *Nat Med* 29, 440–449 (2023). https://doi.org/10.1038/s41591-022-02163-w

---

## 方法概述

pTMB 的核心思路是：**只有難以被染色體缺失事件消除的突變，才能形成持久的新抗原負荷，進而維持持續的抗腫瘤免疫反應。**

針對每個突變，根據其所在區域的拷貝數狀態與突變多重性（multiplicity）分為三類：

| 類別 | 判斷條件 | 生物意義 |
|------|----------|----------|
| `only_copy` | 所在區域 `total_cn == 1` | 突變位於單套染色體，刪除會致死 |
| `multi_copy` | `multiplicity > 1` | 突變存在多份拷貝，需多個獨立事件才能消除 |
| `loss_prone` | 其餘情況 | 位於二倍體區域，可被單一缺失事件消除 |

**pTMB = `only_copy` 數量 + `multi_copy` 數量（per patient）**

---

## 計算流程

```
MC3 MAF（GRCh37）
      │
      ▼
 [Step 1] 載入並篩選突變
  - 保留目標樣本（Tumor, Sample Type 01）
  - 篩選 nonsynonymous 類型（或僅 missense）
  - 排除性染色體（X, Y）
  - 計算 VAF，去除重複轉錄本
      │
      ▼
 [Step 2] 載入 ABSOLUTE purity/ploidy
  - 僅保留 call status == "called" 的樣本
      │
      ▼
 [Step 3] 載入 ABSOLUTE CN segments
  - 建立 per-patient segment 快速查詢索引
  - 驗證 total_cn == HSCN_1 + HSCN_2
      │
      ▼
 [Step 4] 計算 multiplicity 與 clonality
  - 對每個突變的 alt_count/depth 計算 95% CI（Clopper-Pearson）
  - 將 VAF CI 轉換為 mC（mutation copies × CCF）CI
  - 依規則判斷 multiplicity 整數值與 clonal/subclonal 狀態
      │
      ▼
 [Step 5] 突變分類與 pTMB 彙總
  - 分類為 only_copy / multi_copy / loss_prone
  - 彙整 patient-level TMB、pTMB、clonal pTMB 等統計量
      │
      ▼
 輸出 CSV 結果
```

---

## 所需輸入檔案

| 檔案 | 說明 | 來源 |
|------|------|------|
| `mc3.v0.2.8.PUBLIC.maf` | TCGA Pan-Cancer Atlas MC3 somatic mutation calls（GRCh37） | [GDC MC3](https://gdc.cancer.gov/about-data/publications/mc3-2017) |
| `TCGA_mastercalls_abs_segtabs.fixed.txt` | ABSOLUTE allele-specific CN segments，含 `Modal_Total_CN`、`Modal_HSCN_1`、`Modal_HSCN_2` | [GDC PanCanAtlas](https://gdc.cancer.gov/about-data/publications/pancanatlas) |
| `TCGA_mastercalls_abs_tables_JSedit.fixed.txt` | ABSOLUTE per-sample purity 與 ploidy 估計值 | 同上 |
| `{CANCER}_tumor_patient_list.txt` | 目標樣本 ID 清單，每行一個 15 碼 TCGA barcode（`TCGA-XX-XXXX-01`） | 從 GDC sample sheet 提取 Tumor 樣本 |

> **重要**：所有輸入檔案必須使用 **GRCh37/hg19** 座標系統，不可混用 GRCh38。

---

## 執行範例（LIHC，Missense Only，Strategy B）

以下範例使用：
- **信賴區間估計**：Clopper-Pearson exact binomial CI
- **突變過濾**：僅保留 `Missense_Mutation`（`--missense_only`）
- **Rule 1 策略**：Strategy B — 選取 mC 95% CI 中**最接近中點**的整數

```bash
PYTHON=python

$PYTHON compute_pTMB_strategyB_01.py \
    --maf         mc3.v0.2.8.PUBLIC.maf \
    --seg         TCGA_mastercalls_abs_segtabs.fixed.txt \
    --purity      TCGA_mastercalls_abs_tables_JSedit.fixed.txt \
    --cancer      LIHC \
    --patient_list LIHC_tumor_patient_list.txt \
    --outdir      output_strategyB_missense \
    --missense_only
```

### 輸出檔案

執行完成後，`output_strategyB_missense/` 目錄下會產生：

| 檔案 | 內容 |
|------|------|
| `LIHC_mutations_annotated.csv` | 突變層級結果，含 `total_cn`、`multiplicity`、`clonality`、`mutation_class` 等欄位 |
| `LIHC_patient_pTMB.csv` | Patient 層級結果，含 `purity`、`ploidy`、`TMB`、`pTMB`、`only_copy_count`、`multi_copy_count`、`clonal_pTMB`、`pTMB_fraction` |
| `LIHC_QC_summary.txt` | 各步驟篩選後的突變數量統計，供品質核查用 |

---

## 核心計算邏輯

### Clopper-Pearson 信賴區間

對每個突變的 `alt_count / depth` 計算精確二項分布 95% CI：

```python
from scipy.stats import beta as beta_dist

def clopper_pearson_ci(k, n, alpha=0.05):
    lo = beta_dist.ppf(alpha / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta_dist.ppf(1 - alpha / 2, k + 1, n - k) if k < n else 1.0
    return lo, hi
```

### Multiplicity 估計（Strategy B）

將 VAF 的 95% CI 轉換為突變拷貝數（mC）的 CI，再依三條規則判斷 multiplicity：

```python
def estimate_multiplicity(alt_count, depth, purity, cn_tumor, cn_normal=2):
    k = int(alt_count)
    n = int(depth)

    # Step 1: 計算 VAF 的 Clopper-Pearson 95% CI
    ci_low_vaf, ci_high_vaf = clopper_pearson_ci(k, n, alpha=0.05)

    # Step 2: 轉換為 mC CI
    #   V_exp = (m * C * purity) / (purity * cn_tumor + (1 - purity) * cn_normal)
    denom   = purity * cn_tumor + (1 - purity) * cn_normal
    mc_low  = ci_low_vaf  * denom / purity
    mc_high = ci_high_vaf * denom / purity

    integers_in_ci = [i for i in range(1, 10) if mc_low <= i <= mc_high]

    # Rule 1: CI 包含整數 → clonal；Strategy B 選最接近中點的整數
    if integers_in_ci:
        mc_mid  = (mc_low + mc_high) / 2
        closest = min(integers_in_ci, key=lambda i: abs(i - mc_mid))
        return closest, "clonal"

    # Rule 2: 整個 CI < 1 → subclonal（m = 1）
    elif mc_high < 1:
        if mc_high > 0.75:      # 容忍閾值，仍視為 clonal
            return 1, "clonal"
        return 1, "subclonal"

    # Rule 3: CI 完全 > 1 且不含整數 → m > 1
    else:
        m = max(int(np.ceil(mc_high)), 2)
        return m, "clonal"
```

### 突變分類與 pTMB

```python
def classify_mutation(total_cn_int, multiplicity):
    if total_cn_int == 1:
        return "only_copy"          # 單套區域，不可缺失
    elif multiplicity > 1:
        return "multi_copy"         # 多拷貝，需多次事件消除
    else:
        return "loss_prone"         # 二倍體區域，可被缺失消除

# pTMB per patient
pTMB = (only_copy_count + multi_copy_count)
```

---

## 可用腳本與策略對照

| 腳本 | CI 方法 | Rule 1 整數選取策略 |
|------|---------|---------------------|
| `compute_pTMB_strategyMin_01.py` | Clopper-Pearson | CI 中**最小**整數 |
| `compute_pTMB_strategyA_01.py` | Clopper-Pearson | CI 中**最大**整數 |
| `compute_pTMB_strategyB_01.py` | Clopper-Pearson | **最接近 mC 中點**的整數 |
| `compute_pTMB_strategyMin_Bayes.py` | Bayesian（Beta(1,1) prior） | 最小整數 |
| `compute_pTMB_strategyA_Bayes.py` | Bayesian | 最大整數 |
| `compute_pTMB_strategyB_Bayes.py` | Bayesian | 最接近 mC 中點 |
| `compute_pTMB_new.py` | Clopper-Pearson | 最小整數（同 strategyMin） |

所有腳本均支援 `--missense_only` 旗標，以及癌種特殊邏輯（OV 排除 indels，MESO 僅計算 only_copy）。

---

## 標準 6 癌種批次執行

```bash
PYTHON=python
CANCERS=(LIHC LUAD PAAD LGG GBM HNSC)

for CANCER in "${CANCERS[@]}"; do
    $PYTHON compute_pTMB_strategyB_01.py \
        --maf          mc3.v0.2.8.PUBLIC.maf \
        --seg          TCGA_mastercalls_abs_segtabs.fixed.txt \
        --purity       TCGA_mastercalls_abs_tables_JSedit.fixed.txt \
        --cancer       "$CANCER" \
        --patient_list "${CANCER}_tumor_patient_list.txt" \
        --outdir       output_strategyB_missense \
        --missense_only
done
```

便利 shell 腳本：
- `run_all_strategies_01.sh` — 3 種 CP 策略 × 6 癌種（全 nonsynonymous）
- `run_missense_only.sh` — `compute_pTMB_new.py --missense_only` × 6 癌種
- `run_missense_3strategies.sh` — 3 種 CP 策略 × 6 癌種（missense only）

---

## 依賴套件

```bash
pip install pandas numpy scipy
```

Python 版本建議：3.8+

---

## 驗證

- `pTMB_result_reference.xlsx`（工作表 ST3）— 來自論文的預期輸出值，可用於交叉核對結果
- `compare_missense_vs_all.py` — 產生 Markdown 描述統計比較表（我方結果 vs ST3）
- `plot_missense_CI_comparison.py` / `plot_allnonsyn_CI_comparison.py` — 產生 2×3 相關性圖（CP vs Bayesian CI × 3 strategies）
