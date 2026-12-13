# Analysis B under the Table 3-5 standard

- 基因宇集: TCGA-LIHC 突變分支 **1000** 個輸入基因 (`top1000_mutation_genes.txt`)
- 路徑篩選: 與輸入基因交集 **>= 15** 的 gene set
- Symbol 比對: 原始字串, 與 `build_pathway_masks()` 一致 (未做 HGNC alias 正規化)

`ceiling_pct` 可與論文表 3-5 的 Gene Coverage 逐格對照。
附錄 1 (`summary.csv`) 的宇集與門檻均不同, 兩者數值不可直接互引。

## 結果

| collection | gmt | n_pathways_total | n_valid_ge_thr | n_covered | ceiling_pct | n_uncovered | ceiling_pct_no_threshold | npw_80pct_ceiling | npw_90pct_ceiling | npw_100pct_ceiling | rand_80pct_ceiling | rand_90pct_ceiling | rand_99pct_ceiling | rand_over_greedy_80 | median_membership_covered | max_membership |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C1_positional | c1.all.v2026.1.Hs.symbols.gmt | 302 | 7 | 128 | 12.8 | 872 | 94.5 | 6 | 7 | 7 | 6 | 7 | 7 | 1 | 1 | 1 |
| C2cgp_perturb | c2.cgp.v2026.1.Hs.symbols.gmt | 3555 | 411 | 924 | 92.4 | 76 | 93.2 | 20 | 32 | 78 | 78 | 132 | 334 | 3.9 | 10 | 50 |
| C2cp_canonical | c2.cp.v2026.1.Hs.symbols.gmt | 4115 | 122 | 652 | 65.2 | 348 | 74.9 | 17 | 26 | 54 | 63 | 87 | 118 | 3.7 | 3 | 51 |
| C2cp_Reactome | c2.cp.reactome.v2026.1.Hs.symbols.gmt | 1839 | 70 | 594 | 59.4 | 406 | 63.9 | 14 | 18 | 32 | 39 | 52 | 68 | 2.8 | 2 | 30 |
| C2cp_KEGGmedicus | c2.cp.kegg_medicus.v2024.1.Hs.symbols.gmt | 658 | 0 | 0 | 0 | 1000 | 16.6 |  |  |  |  |  |  |  | 0 | 0 |
| C2cp_WikiPathways | c2.cp.wikipathways.v2024.1.Hs.symbols.gmt | 830 | 38 | 295 | 29.5 | 705 | 50.5 | 12 | 16 | 30 | 26 | 32 | 38 | 2.2 | 1 | 21 |
| C3_regulatory | c3.all.v2026.1.Hs.symbols.gmt | 3714 | 1177 | 930 | 93 | 70 | 93.3 | 21 | 35 | 81 | 91 | 172 | 716 | 4.3 | 29 | 241 |
| C4_computational | c4.all.v2026.1.Hs.symbols.gmt | 1006 | 103 | 428 | 42.8 | 572 | 59 | 17 | 23 | 46 | 49 | 71 | 100 | 2.9 | 3 | 36 |
| C5_GOall_HPO | c5.all.v2026.1.Hs.symbols.gmt | 16283 | 1828 | 915 | 91.5 | 85 | 91.7 | 10 | 15 | 46 | 109 | 225 | 936 | 10.9 | 44 | 614 |
| C6_oncogenic | c6.all.v2026.1.Hs.symbols.gmt | 189 | 25 | 298 | 29.8 | 702 | 59 | 15 | 18 | 23 | 19 | 22 | 25 | 1.3 | 1 | 5 |
| C7_immunologic | c7.all.v2026.1.Hs.symbols.gmt | 5219 | 449 | 896 | 89.6 | 104 | 92.9 | 44 | 64 | 123 | 108 | 172 | 385 | 2.5 | 8 | 39 |
| C8_celltype | c8.all.v2026.1.Hs.symbols.gmt | 866 | 167 | 785 | 78.5 | 215 | 85.8 | 22 | 38 | 86 | 64 | 99 | 158 | 2.9 | 5 | 35 |
| H_hallmark | h.all.v2024.1.Hs.symbols.gmt | 50 | 6 | 106 | 10.6 | 894 | 24.5 | 5 | 5 | 6 | 5 | 6 | 6 | 1 | 1 | 3 |
| C5_GO_BP | c5.all.v2026.1.Hs.symbols.gmt::GOBP_ | 7538 | 683 | 874 | 87.4 | 126 | 87.6 | 10 | 17 | 47 | 83 | 159 | 509 | 8.3 | 19 | 259 |
| C5_GO_CC | c5.all.v2026.1.Hs.symbols.gmt::GOCC_ | 1080 | 121 | 745 | 74.5 | 255 | 76 | 12 | 16 | 38 | 43 | 66 | 112 | 3.6 | 5 | 41 |
| C5_GO_MF | c5.all.v2026.1.Hs.symbols.gmt::GOMF_ | 1872 | 118 | 794 | 79.4 | 206 | 82 | 9 | 13 | 33 | 40 | 61 | 107 | 4.4 | 5 | 27 |
| C5_HPO | c5.all.v2026.1.Hs.symbols.gmt::HP_ | 5793 | 906 | 424 | 42.4 | 576 | 42.4 | 5 | 7 | 21 | 36 | 75 | 393 | 7.2 | 63 | 375 |

## 讀法

- `ceiling_pct` = 全部有效 gene set 聯集後涵蓋的輸入基因比例 (= 表 3-5 Gene Coverage)
- `npw_80pct_ceiling` = greedy 選到第幾條時達到 ceiling 的 80%
- `npw_100pct_ceiling` = 涵蓋 ceiling 全部所需的 gene set 數
- `rand_*_ceiling` = **隨機順序 (rarefaction)** 下的期望值; 取 99% 而非 100%, 因期望值僅漸近逼近 ceiling, 100% 無有限解
- `rand_over_greedy_80` = 兩者在 80% 門檻的倍數差距

## greedy 與 rarefaction 的差別 (重要)

greedy 每步挑「新增涵蓋最多」者, 等同於一個**事先知道答案的 oracle**, 其選擇準則
純粹是集合大小, 與功能特異性無關; 因此它產出的少數 gene set 必然偏向大型泛化 term
(C5 All 的 46 條解中, 有 30 條落在原始 set 大小的前 10%)。

rarefaction 改問「**隨機**抽 k 條的期望涵蓋量」, 無此選擇偏誤, 且與 Analysis A 的
membership 分布是同一件事的兩種呈現 (見 `rarefaction_curve` docstring 的公式)。
兩條曲線的落差即該資料庫 gene set 大小分布的不均勻程度 / 註解階層深度。

論文用途: 以 rarefaction 取代或並列 greedy, 可避免「少數 gene set 就足夠」這個
由 oracle 造成的假象 — C5 All 在隨機順序下需約半個資料庫才能達到 ceiling 的 99%。
