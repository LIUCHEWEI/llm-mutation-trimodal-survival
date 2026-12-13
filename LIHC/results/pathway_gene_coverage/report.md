# Pathway × Gene 涵蓋度分析報告 (TCGA-LIHC)

> 產生腳本：`LIHC/scripts/pathway_gene_coverage_stats.py`
> 圖表目錄：`figures/`　完整數字：`summary.csv`
> 分析日期：2026-07-27（圖表英文化與重繪：2026-08-02）

---

## 0. 一句話總結

**MSigDB 各個 collection 對基因的涵蓋能力差異極大（14% ～ 99.8%），而且「涵蓋得廣」和「涵蓋得有結構」是兩回事。** 對本專案（pathway-structured encoder）而言，C5(GO) 是最佳選擇：它同時做到高涵蓋（~93-95%）與高冗餘（少數 pathway 就能包住大部分基因），而 Hallmark、KEGG Medicus 這類小型精選集合只能涵蓋 14-23% 的基因，若當成模型的 pathway 結構會丟掉八成以上的輸入訊號。

---

## 1. 這份分析在回答什麼問題？

本專案的模型把「基因」先聚合成「pathway」，再讓 pathway 之間做 attention。這個設計預設了一件事：

> **我們挑的那組 pathway，真的能把我們關心的基因都裝進去嗎？**

如果一個基因不屬於任何 pathway，它在 pathway encoder 裡就只能走「uncovered genes」旁支，等於失去了 pathway 結構帶來的好處。如果選的 pathway 資料庫涵蓋率只有 20%，那模型的 pathway 分支其實只在處理五分之一的資訊。

老師因此要求做兩個分析：

| 分析 | 問題 | 對應圖檔 |
|---|---|---|
| **分析 A** | 一個基因平均會落在幾個 pathway 裡？有多少基因一個都沒有？ | `*__membership.png`、`membership_grid.pdf` |
| **分析 B** | 要挑幾個 pathway，才能涵蓋 80% / 90% / 100% 的基因？ | `*__saturation.png`、`saturation_grid.pdf` |

分析 A 看的是**分布**（每個基因被註解得多densely），分析 B 看的是**效率**（用最少的 pathway 包住最多基因）。兩個合起來就能判斷一個 pathway 資料庫適不適合當模型的結構先驗。

---

## 2. 資料定義

### 2.1 三個基因層次（每張圖的三條線）

每張圖都有三條線，代表三種「我們關心的基因集合」：

| 線 | 顏色 | 定義 | 基因數 |
|---|---|---|---|
| **(1) All protein-coding** | 灰 | 全人類 protein-coding 基因（HGNC approved） | **19,273** |
| **(2) Non-synonymous mutated genes** | 藍 | LIHC cohort 中出現過非同義突變的基因 | **12,553** |
| **(3) Persistent mutated genes** | 紅 | 上述中被標記為 `is_persistent` 的基因 | **5,876** |

三者是**巢狀關係**：(3) ⊂ (2) ⊂ (1)（symbol 對映後大致成立）。層次(1) 是「全宇宙」的參考基準；層次(2)(3) 是本專案實際會餵給模型的候選基因。

資料來源：`$DATA_ROOT/mutations_classified.csv`（363 位 LIHC 病人，已濾掉 synonymous 突變）；基因宇宙 `pathway_db/reference/hgnc_protein_coding_gene.txt`。

### 2.2 Symbol 對映診斷

TCGA 用的是舊版基因符號，所以先用 HGNC 的 `prev_symbol` / `alias_symbol` 正規化。仍對不上的：

- non-synonymous：12,553 個中有 **281** 個不在 protein-coding universe（2.2%）
- persistent：5,876 個中有 **115** 個不在（2.0%）

這些多半是 lncRNA、pseudogene、已淘汰的符號。比例很低，不影響結論。

### 2.3 名詞

- **Pathway / gene set**：一個具名的基因清單（例如 `GOBP_APOPTOTIC_PROCESS` 裡有 1,800 個基因）。本文中兩詞互通。
- **Collection**：MSigDB 把 pathway 分成 C1～C8 與 H 幾大類，每類一個 `.gmt` 檔。
- **Membership count**：一個基因落在幾個 pathway 裡。
- **Coverable / ceiling**：至少落在 1 個 pathway 的基因，就叫「可涵蓋」；它們佔該層次的比例就是**涵蓋天花板 (ceiling)**。天花板以外的基因，不管你挑多少 pathway 都永遠碰不到。

---

## 3. 怎麼看「分析 A」的圖（`*__membership.png`）

### 座標軸

| 軸 | 意義 | 白話 |
|---|---|---|
| **橫軸** `Pathways per gene (membership count)` | 一個基因隸屬於幾個 pathway | 越右邊 = 這個基因被註解得越多次 |
| **縱軸** `Number of genes (log scale)` | 有多少個基因落在該 membership 數 | 柱子越高 = 這種基因越多 |

**縱軸是 log（對數）刻度**，因為分布極度偏斜：membership=0 的基因常常有上萬個，而 membership=1000 的只有 1-2 個，用線性軸會完全看不到尾巴。log 軸上「差一格 = 差 10 倍」。

**圖例括號裡的 `(in 0 pathways: N)`** 是最重要的單一數字：該層次有 N 個基因完全沒被任何 pathway 收錄。這 N 個基因在模型裡就是「孤兒基因」。

### 怎麼判讀形狀

| 形狀 | 意義 | 例子 |
|---|---|---|
| 左端(0處)一根超高柱，右邊很矮 | 大多數基因沒被涵蓋 → 資料庫太小/太專門 | `H_hallmark`、`C2cp_KEGGmedicus` |
| 單一窄柱集中在 1 | 每個基因剛好屬於 1 個 pathway，沒有冗餘 | `C1_positional` |
| 從 0 平滑衰減的長尾 | 典型的註解分布：多數基因少數註解，少數 hub 基因被大量註解 | `C5_GOall_HPO`、`C3_regulatory` |
| 峰不在 0、往右鼓起 | 幾乎所有基因都被涵蓋，且被涵蓋得很密 | `C7_immunologic` |
| 0 處超高柱 **+** 右邊分布卻很寬 | 「全有全無」型：有註解的基因被註解得極深，沒註解的完全沒有 | `C5_HPO` |

---

## 4. 怎麼看「分析 B」的圖（`*__saturation.png`）

### 座標軸

| 軸 | 意義 | 白話 |
|---|---|---|
| **橫軸** `# pathways selected (greedy set-cover)` | 依貪婪演算法依序挑進來的 pathway 個數 | 從左到右 = 一個一個挑 pathway |
| **縱軸** `% of genes covered` | 已挑的這些 pathway 合起來，涵蓋了該層次基因總數的百分比 | 越高 = 涵蓋越完整 |
| **兩條灰虛線** | 80% 與 90% 參考線 | 曲線穿過虛線的橫座標 = 需要幾個 pathway |

### 演算法：greedy set-cover（貪婪集合涵蓋）

每一步都挑「能新增最多**尚未被涵蓋**基因」的那個 pathway。所以：

- 第 1 個點 = 單一最大的 pathway 能涵蓋多少
- 後面每一步的**斜率 = 該 pathway 的邊際貢獻**
- 曲線必定單調遞增且逐漸變平（邊際效益遞減）

> 精確的最小 set-cover 是 NP-hard，貪婪法是標準近似解（保證在最佳解的 ln(n) 倍以內），而且它「由大到小」的挑選順序本身就有解釋力：曲線前段陡 = 存在少數幾個 hub pathway 撐起大局。

### 曲線末端＝天花板

曲線**停在哪個高度**，就是該 collection 對該層次的**涵蓋天花板**。例如 Reactome 的曲線停在 ~59-62%，代表就算把 1,839 個 Reactome pathway 全部用上，仍有近四成的基因不屬於任何一個。這條線碰不到 80% 虛線，是資料庫本身的限制，不是演算法不夠好。

### 怎麼判讀形狀

| 形狀 | 意義 |
|---|---|
| 前段極陡、迅速轉平 | 有少數 hub pathway；用很少 pathway 就能覆蓋大部分基因（**對模型最有利**） |
| 接近直線、緩慢爬升 | 每個 pathway 貢獻差不多、彼此不重疊；要很多 pathway 才夠（`C1_positional` 是極端例） |
| 早早在低點打平 | 天花板低，資料庫涵蓋不足（`H_hallmark` 停在 ~23%） |

### ⚠️ 一個容易誤讀的地方

`summary.csv` 裡的 `npw_80pct_cov` 欄位，**分母是 coverable 基因（天花板內），不是全部基因**。

例：Reactome 的 `npw_80pct_cov = 20`，意思是「20 個 pathway 涵蓋了『可涵蓋基因』的 80%」，而可涵蓋基因只佔全體的 58.7% —— 換算成全體基因其實只有 **0.8 × 58.7% ≈ 47%**。

另一組欄位 `npw_80pct_level` 的分母才是該層次的全部基因。當天花板本身就低於 80% 時，這欄會是空白（永遠達不到）。**比較不同 collection 時，一定要同時看 `ceiling_pct`**，否則 KEGG Medicus 會看起來「147 個 pathway 就涵蓋 80%」，但實際上是 80% × 14.4% = 全體的 11.5%。

---

## 5. 各 Collection 逐一解讀

（下表為層次(1) all protein-coding 的數字；`median` 為所有基因的 membership 中位數）

| Collection | #pathways | 天花板 | median membership | max | 涵蓋 80%(coverable) 需要 | 類型 |
|---|---|---|---|---|---|---|
| C1_positional | 302 | **99.8%** | 1 | 2 | 138 | 位置座標 |
| C3_regulatory | 3,714 | **95.2%** | 29 | 417 | 30 | 調控 motif |
| C2cgp_perturb | 3,555 | 94.8% | 15 | 196 | 27 | 實驗擾動 |
| C7_immunologic | 5,219 | 94.7% | 42 | 304 | 85 | 免疫特徵 |
| **C5_GOall_HPO** | 16,283 | **93.0%** | 33 | 1,147 | **15** | 功能本體 |
| C5_GO_BP | 7,538 | 86.0% | 16 | 768 | 16 | 生物過程 |
| C8_celltype | 866 | 84.5% | 4 | 75 | 43 | 細胞類型 |
| C5_GO_MF | 1,872 | 79.1% | 4 | 55 | 14 | 分子功能 |
| C5_GO_CC | 1,080 | 70.9% | 3 | 71 | 13 | 細胞組件 |
| C2cp_canonical | 4,115 | 69.6% | 3 | 518 | 36 | 標準通路總集 |
| C2cp_Reactome | 1,839 | 58.7% | 2 | 351 | 20 | 反應機制 |
| C4_computational | 1,006 | 54.6% | 1 | 90 | 76 | 計算推導 |
| C6_oncogenic | 189 | 54.6% | 1 | 28 | 77 | 致癌特徵 |
| C2cp_WikiPathways | 830 | 43.7% | 0 | 160 | 98 | 社群通路 |
| C5_HPO | 5,793 | 26.6% | 0 | 838 | 5 | 人類表型 |
| H_hallmark | 50 | 22.7% | 0 | 10 | 25 | 精選 hallmark |
| C2cp_KEGGmedicus | 658 | **14.4%** | 0 | 62 | 147 | 疾病通路 |

### 5.1 高涵蓋 × 高冗餘：C5 (GO)、C3、C2cgp —— 適合當模型結構

**C5_GOall_HPO** 是最平衡的：天花板 93.0%（persistent 層次更達 **95.5%**），中位數每個基因落在 33 個 pathway，而且只要 **15 個** pathway 就能涵蓋 80% 的可涵蓋基因、**24 個**涵蓋 90%。saturation 曲線在前 25 個 pathway 就近乎垂直上升，之後迅速轉平——這是「有少數超大 hub（最大的 GO term 涵蓋上千個基因）+ 大量細粒度小 term」的典型結構。對模型而言這意味著：pathway 之間有大量重疊，attention 有東西可以權衡，同時幾乎沒有孤兒基因。

**C3_regulatory** 天花板最高的實用型（95.2%），因為 TF/miRNA motif 是用序列比對推導的，幾乎每個基因都能配到；缺點是生物學解釋性弱（motif ≠ 真的被調控）。

**C2cgp_perturb** 天花板 94.8%，但它是「某篇論文某個實驗中差異表現的基因」，語意上是實驗結果而非機制，當結構先驗較難解釋。

**C7_immunologic** 天花板 94.7%、membership 中位數 42（最密），但 saturation 曲線相對平緩（要 85 個才到 80%），代表 5,219 個免疫特徵彼此高度重疊卻沒有明顯 hub。適合免疫主題研究，用於泛用結構則偏冗。

### 5.2 高解釋性但涵蓋不足：Reactome、KEGG Medicus、WikiPathways、Hallmark

這幾個是生物學家手工策展的「真正的通路」，機制清楚、可讀性最好，但**涵蓋率是硬傷**：

- **Reactome** 58.7%：四成基因不在任何反應通路裡。saturation 曲線在 ~60% 就打平，永遠碰不到 80% 虛線。
- **WikiPathways** 43.7%、**Hallmark** 22.7%、**KEGG Medicus** 14.4%：membership 中位數都是 **0**，也就是「隨機抽一個基因，最可能的情況是它不屬於任何 pathway」。

**Hallmark 的圖特別值得看**：只有 50 個 gene set，saturation 曲線把全部 50 個用完也只到 22.7%。它被設計成「降維後的高階摘要」，適合做 GSEA enrichment 報告，**不適合當成模型的 pathway 結構**——會有 77% 的基因掉進 uncovered 旁支。

### 5.3 特殊結構：C1_positional 與 C5_HPO

**C1_positional（細胞遺傳學位置 / cytoband）** 是最有教學價值的對照組：天花板 99.8%（幾乎每個基因都有染色體位置），但 membership 中位數 = 1、最大值 = 2 —— 每個基因幾乎剛好屬於一個 cytoband，**完全沒有冗餘**。結果就是 saturation 曲線接近一條緩慢的凹曲線，要 **138 個** cytoband 才涵蓋 80%、296 個才 100%。

> 這組對比說明了關鍵一點：**「涵蓋率高」不等於「適合當模型結構」**。C1 涵蓋率 99.8% 比 GO 還高，但因為每個基因只屬於一個 group、group 之間零重疊，它提供的其實只是一種「分群」而非「結構先驗」，pathway attention 幾乎學不到跨 pathway 的關係。

**C5_HPO（人類表型本體）** 是「全有全無」的極端：天花板只有 26.6%，但**在有註解的基因裡**，membership 中位數高達 **79**。原因是 HPO 只註解已知的疾病基因，而一旦被註解，表型本體的階層結構會讓它同時落進幾十上百個巢狀 term。它的 saturation 曲線是全部之中最陡的（5 個 pathway 就到 80% coverable），但天花板低，實際只涵蓋全體的 21%。

---

## 6. 跨層次的共通發現

比較三條線（灰/藍/紅）可以看出：

1. **三條線幾乎重疊**，且順序穩定為 **persistent ≥ non-syn ≥ all**。以 C5_GOall_HPO 為例，天花板 92.96% → 94.46% → 95.46%。
2. 這代表**突變基因（特別是 persistent 的）比隨機基因被註解得更完整**。合理：反覆突變的基因往往是研究較多的 driver 或功能核心基因，文獻多、GO 註解自然多。
3. 但**差距很小（1-3 個百分點）**，說明 MSigDB 的涵蓋偏差沒有嚴重到會系統性扭曲我們的分析——不會出現「模型只看得到熱門基因」的極端狀況。
4. persistent 層次基因數少（5,876），達到同樣百分比需要的 pathway 數也一致偏少（C5：13 vs 15），純粹是分母小的效果。

---

## 7. 對本專案模型的意義

### 7.1 為什麼預設用 `c5.all`

本專案訓練腳本預設 `--gmt pathway_db/msigdb/c5.all.v2026.1.Hs.symbols.gmt`，這份分析事後給了量化支持：C5 在**涵蓋率**（93-95%）與**冗餘度**（15 個 pathway 涵蓋 80%）兩個維度同時最好，且 16,283 個 gene set 提供足夠細的粒度讓 `min_mut_genes` 過濾後仍有大量 pathway 可用。相較之下，若改用 Hallmark 或 KEGG Medicus，pathway 分支會有 77% / 86% 的基因無處可去。

### 7.2 對 1000-gene panel 的實際涵蓋（補充計算）

本分析針對全基因宇宙，但模型實際只吃 1000 個基因。以 `LIHC/data/top1000_mutation_genes.txt` 直接比對（未做 symbol 正規化，屬保守下界）：

| GMT | 全部 gene set | 含 ≥15 個 panel 基因的 set | 這些 set 涵蓋的 panel 基因 |
|---|---|---|---|
| `c5.all` | 16,283 | **1,828** | **915 / 1000 (91.5%)** |
| `c2.cp.reactome` | 1,839 | 70 | 594 / 1000 (59.4%) |
| `h.all` | 50 | 6 | 106 / 1000 (10.6%) |

也就是說，在預設的 `--min_mut_genes 15` 設定下，c5.all 給模型 1,828 個 pathway 節點、涵蓋 91.5% 的 panel 基因，只有 ~85 個基因走 uncovered 旁支。這與全宇宙分析的結論一致。

### 7.3 與 gene→pathway aggregation 消融實驗的關係

先前的觀察（見 `project_pathway_gene_coverage` 與 aggregation ablation 記錄）是：per-gene 層級的突變命中率中位數僅 0.84%，聚合到 pathway 後升到 28.2%（約 34 倍）。本分析補上了**為什麼能有這個放大倍率**：C5 的 membership 中位數是 33，一個 pathway 平均把數十個基因的訊號合在一起，稀疏的 0/1 突變訊號自然被稠密化。

同時本分析也提示了**稠密化的代價**：C5 的最大 membership 高達 1,147，代表存在超大 hub pathway。這類 pathway 把上千個基因平均起來，單一 driver 基因的訊號會被嚴重稀釋——這正是 PMA / SAB 這類 attention-based aggregator 想解決的問題（讓 pathway 內部不要用均勻權重）。**選 pathway 資料庫時，「大 hub 多不多」和「涵蓋率」一樣重要。**

### 7.4 實務建議

- **主力結構**：維持 `c5.all`（或 `C5_GO_BP` 若想要純生物過程、犧牲 7% 涵蓋率換解釋性）。
- **不要單獨用** Hallmark / KEGG Medicus / WikiPathways 當 pathway 結構，涵蓋率不足；它們適合當**事後解釋**工具（拿 SHAP 排名的基因去做 enrichment）。
- **可考慮的 robustness 檢查**：用 C3_regulatory（95.2%，機制完全不同）重跑一次，若 C-index 相近，代表模型獲益主要來自「聚合降噪」而非特定生物知識；若明顯下降，才能宣稱 GO 的生物語意有貢獻。
- **對超大 pathway 設上限**：可考慮加一個 `max_pathway_genes` 過濾，排除 membership 極端的 hub，減少稀釋效應。

---

## 8. 方法限制

1. **Symbol 正規化不完美**：約 2% 突變基因對不上 HGNC universe，這些基因在所有 collection 都會被算成「未涵蓋」，使天花板略被低估。
2. **貪婪法非最佳解**：`npw_80pct` 是上界，真正的最小 set-cover 可能略小；但 collection 之間的相對比較不受影響。
3. **只做 LIHC**：層次(2)(3) 依賴 LIHC cohort 的突變資料，LUAD 的數字會不同（但層次(1) 與各 collection 的結構性結論是泛用的）。
4. **未加權**：本分析只問「有沒有涵蓋」，不問該基因在該 pathway 中是否重要，也不考慮突變頻率。因此高涵蓋 ≠ 高預測力——這一點在先前的實驗中已被驗證（提高 pathway 密度不必然提升 C-index）。
5. **GO 的階層冗餘**：C5 的 membership 數被父子 term 重複計數放大（一個基因在 `GOBP_APOPTOSIS` 也會在其父 term），所以中位數 33 不代表 33 個獨立的生物功能。

---

## 9. 圖檔索引

每個 collection 各兩張 PNG（分析 A / 分析 B），另有兩張全 collection 併排的 grid PDF：

- `figures/membership_grid.pdf` — 17 個 collection 的分析 A 併排（快速比較分布形狀）
- `figures/saturation_grid.pdf` — 17 個 collection 的分析 B 併排（快速比較天花板高度）
- `figures/<collection>__membership.png` — 單一 collection 分析 A 大圖
- `figures/<collection>__saturation.png` — 單一 collection 分析 B 大圖

> 只想調整圖表樣式/標籤時不必重跑分析：
> `python LIHC/scripts/pathway_gene_coverage_stats.py --replot`（讀 `plot_cache.pkl` 重畫）

---

## 10. 完整數字表

`ceiling_pct` = 該層次中至少落在 1 個 pathway 的基因比例（涵蓋天花板）。
`npw_XX%_cov` = 涵蓋 XX% 之 **coverable 基因**所需的 pathway 數（分母為天花板內基因，見 §4 的警告）。

| collection | level | n_genes | ceiling_pct | npw_80pct_cov | npw_90pct_cov | npw_100pct_cov |
|---|---|---|---|---|---|---|
| C1_positional | all | 19273 | 99.77 | 138 | 187 | 296 |
| C1_positional | nonsyn | 12553 | 99.04 | 133 | 178 | 276 |
| C1_positional | persistent | 5876 | 99.39 | 135 | 180 | 274 |
| C2cgp_perturb | all | 19273 | 94.8 | 27 | 51 | 387 |
| C2cgp_perturb | nonsyn | 12553 | 96.24 | 26 | 47 | 292 |
| C2cgp_perturb | persistent | 5876 | 97.11 | 26 | 46 | 214 |
| C2cp_canonical | all | 19273 | 69.64 | 36 | 84 | 518 |
| C2cp_canonical | nonsyn | 12553 | 72.54 | 34 | 79 | 424 |
| C2cp_canonical | persistent | 5876 | 73.84 | 33 | 73 | 306 |
| C2cp_Reactome | all | 19273 | 58.69 | 20 | 30 | 89 |
| C2cp_Reactome | nonsyn | 12553 | 61.67 | 20 | 29 | 86 |
| C2cp_Reactome | persistent | 5876 | 62.46 | 19 | 29 | 81 |
| C2cp_KEGGmedicus | all | 19273 | 14.43 | 147 | 208 | 370 |
| C2cp_KEGGmedicus | nonsyn | 12553 | 14.78 | 143 | 200 | 338 |
| C2cp_KEGGmedicus | persistent | 5876 | 14.87 | 125 | 177 | 264 |
| C2cp_WikiPathways | all | 19273 | 43.68 | 98 | 169 | 494 |
| C2cp_WikiPathways | nonsyn | 12553 | 45.77 | 94 | 161 | 436 |
| C2cp_WikiPathways | persistent | 5876 | 47.89 | 86 | 142 | 328 |
| C3_regulatory | all | 19273 | 95.22 | 30 | 60 | 491 |
| C3_regulatory | nonsyn | 12553 | 96.12 | 27 | 52 | 363 |
| C3_regulatory | persistent | 5876 | 96.6 | 25 | 46 | 236 |
| C4_computational | all | 19273 | 54.57 | 76 | 147 | 483 |
| C4_computational | nonsyn | 12553 | 56.88 | 71 | 137 | 420 |
| C4_computational | persistent | 5876 | 57.78 | 67 | 123 | 316 |
| C5_GOall_HPO | all | 19273 | 92.96 | 15 | 24 | 182 |
| C5_GOall_HPO | nonsyn | 12553 | 94.46 | 14 | 22 | 154 |
| C5_GOall_HPO | persistent | 5876 | 95.46 | 13 | 21 | 106 |
| C6_oncogenic | all | 19273 | 54.55 | 77 | 106 | 182 |
| C6_oncogenic | nonsyn | 12553 | 57.21 | 76 | 105 | 182 |
| C6_oncogenic | persistent | 5876 | 58.68 | 73 | 103 | 177 |
| C7_immunologic | all | 19273 | 94.69 | 85 | 145 | 494 |
| C7_immunologic | nonsyn | 12553 | 96.43 | 78 | 131 | 399 |
| C7_immunologic | persistent | 5876 | 96.85 | 69 | 113 | 284 |
| C8_celltype | all | 19273 | 84.52 | 43 | 86 | 418 |
| C8_celltype | nonsyn | 12553 | 86.55 | 42 | 85 | 364 |
| C8_celltype | persistent | 5876 | 87.44 | 41 | 80 | 277 |
| H_hallmark | all | 19273 | 22.71 | 25 | 32 | 50 |
| H_hallmark | nonsyn | 12553 | 23.67 | 25 | 32 | 50 |
| H_hallmark | persistent | 5876 | 23.81 | 24 | 32 | 50 |
| C5_GO_BP | all | 19273 | 85.98 | 16 | 24 | 161 |
| C5_GO_BP | nonsyn | 12553 | 88.09 | 14 | 23 | 143 |
| C5_GO_BP | persistent | 5876 | 89.47 | 15 | 23 | 110 |
| C5_GO_CC | all | 19273 | 70.93 | 13 | 19 | 117 |
| C5_GO_CC | nonsyn | 12553 | 73.43 | 13 | 19 | 97 |
| C5_GO_CC | persistent | 5876 | 75.49 | 13 | 19 | 83 |
| C5_GO_MF | all | 19273 | 79.11 | 14 | 23 | 141 |
| C5_GO_MF | nonsyn | 12553 | 82.05 | 14 | 21 | 124 |
| C5_GO_MF | persistent | 5876 | 83.46 | 13 | 21 | 101 |
| C5_HPO | all | 19273 | 26.55 | 5 | 9 | 60 |
| C5_HPO | nonsyn | 12553 | 29.2 | 6 | 8 | 53 |
| C5_HPO | persistent | 5876 | 32.68 | 5 | 8 | 40 |

> 其餘欄位（`median_membership_all`、`median_membership_covered`、`mean_membership`、`max_membership`、以及以「該層次全基因」為分母的 `npw_*_level`）請見 `summary.csv`。
