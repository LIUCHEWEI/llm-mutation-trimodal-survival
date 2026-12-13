#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Analysis B (greedy set-cover) 重跑一次, 但改用「表 3-5 的標準」。

與 pathway_gene_coverage_stats.py (附錄 1) 的三個差異:
  ① 基因宇集: 1,000 個突變分支輸入基因 (top1000_mutation_genes.txt)
     (附錄 1 用全 protein-coding 19,273 / nonsyn 12,553 / persistent 5,876 三層)
  ② 路徑篩選: 只納入「與輸入基因交集 >= min_intersect (預設 15)」的 gene set
     (附錄 1 不套任何門檻)
  ③ Symbol 比對: 原始字串比對, 與 common/pathway_encoders.py::build_pathway_masks
     完全一致, 不做 HGNC alias 正規化
     (附錄 1 有做 norm(); 同條件下 C5 All 會從 91.5% 變成 96.0%)

因此本腳本的 ceiling 欄位可與表 3-5 的 Gene Coverage 逐格對照。

Collections = 附錄 1 Analysis B 的同一組 17 個 (13 curated + 4 個 C5 子集)。
注意 MSigDB 的 KEGG Legacy 只有 entrez 版 GMT, 附錄 1 未納入, 本腳本亦同。

兩種飽和曲線:
  greedy set-cover  — 每步挑新增涵蓋最多者 (oracle, 偏好大型泛化 gene set)
  rarefaction       — 隨機抽 k 條的期望涵蓋量 (解析解, 無選擇偏誤)
兩者落差反映該資料庫 gene set 大小分布的不均勻程度 / 註解階層深度。

輸出 (全部另存, 不覆蓋附錄 1 的檔案):
  results/pathway_gene_coverage/summary_panel_t35.csv
  results/pathway_gene_coverage/report_panel_t35.md
  results/pathway_gene_coverage/figures/saturation_grid_panel_t35.pdf              (greedy)
  results/pathway_gene_coverage/figures/saturation_grid_panel_t35_rarefaction.pdf  (greedy + rarefaction 疊圖)
  results/pathway_gene_coverage/figures/<collection>__saturation_panel_t35.png
  results/pathway_gene_coverage/figures/<collection>__saturation_rarefaction_t35.png
"""
import os
import heapq
import argparse
import numpy as np
import pandas as pd
from scipy.special import gammaln
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MSIGDB = os.path.join(ROOT, "pathway_db", "msigdb")
PANEL = os.path.join(ROOT, "LIHC", "data", "top1000_mutation_genes.txt")
OUTDIR = os.path.join(ROOT, "LIHC", "results", "pathway_gene_coverage")
FIGDIR = os.path.join(OUTDIR, "figures")
os.makedirs(FIGDIR, exist_ok=True)

# ── 與附錄 1 Analysis B 相同的 17 個 collection ──────────────────────────────
COLLECTIONS = [
    ("C1_positional",       "c1.all.v2026.1.Hs.symbols.gmt", None),
    ("C2cgp_perturb",       "c2.cgp.v2026.1.Hs.symbols.gmt", None),
    ("C2cp_canonical",      "c2.cp.v2026.1.Hs.symbols.gmt", None),
    ("C2cp_Reactome",       "c2.cp.reactome.v2026.1.Hs.symbols.gmt", None),
    ("C2cp_KEGGmedicus",    "c2.cp.kegg_medicus.v2024.1.Hs.symbols.gmt", None),
    ("C2cp_WikiPathways",   "c2.cp.wikipathways.v2024.1.Hs.symbols.gmt", None),
    ("C3_regulatory",       "c3.all.v2026.1.Hs.symbols.gmt", None),
    ("C4_computational",    "c4.all.v2026.1.Hs.symbols.gmt", None),
    ("C5_GOall_HPO",        "c5.all.v2026.1.Hs.symbols.gmt", None),
    ("C6_oncogenic",        "c6.all.v2026.1.Hs.symbols.gmt", None),
    ("C7_immunologic",      "c7.all.v2026.1.Hs.symbols.gmt", None),
    ("C8_celltype",         "c8.all.v2026.1.Hs.symbols.gmt", None),
    ("H_hallmark",          "h.all.v2024.1.Hs.symbols.gmt", None),
    ("C5_GO_BP",            "c5.all.v2026.1.Hs.symbols.gmt", ("GOBP_",)),
    ("C5_GO_CC",            "c5.all.v2026.1.Hs.symbols.gmt", ("GOCC_",)),
    ("C5_GO_MF",            "c5.all.v2026.1.Hs.symbols.gmt", ("GOMF_",)),
    ("C5_HPO",              "c5.all.v2026.1.Hs.symbols.gmt", ("HP_",)),
]

CURVE_COLOR = "#1f77b4"       # greedy set-cover
RAREF_COLOR = "#d62728"       # rarefaction (random order)


def load_panel():
    with open(PANEL) as f:
        genes = [l.strip() for l in f if l.strip()]
    return genes, set(genes)


def load_gmt_raw(fname, prefixes=None):
    """原始字串比對, 與 build_pathway_masks 一致 (無 alias 正規化)。"""
    sets = []
    with open(os.path.join(MSIGDB, fname)) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            name = parts[0]
            if prefixes and not name.startswith(prefixes):
                continue
            genes = {g for g in parts[2:] if g}
            if genes:
                sets.append((name, frozenset(genes)))
    return sets


def greedy_setcover(psets):
    """
    psets: list of set (已裁到 panel 內且通過門檻)。
    回傳 (cum, ceiling): cum[i] = 選入第 i+1 條路徑後的累積唯一基因數。
    lazy greedy (CELF)，與附錄 1 腳本同一實作。
    """
    psets = [s for s in psets if s]
    if not psets:
        return np.array([0]), 0
    ceiling = len(set().union(*psets))

    covered = set()
    cum = []
    heap = [(-len(s), pid, 0) for pid, s in enumerate(psets)]
    heapq.heapify(heap)
    remaining = set(range(len(psets)))
    cur_size = 0
    while heap and len(covered) < ceiling:
        neg_gain, pid, stamp = heapq.heappop(heap)
        if pid not in remaining:
            continue
        if stamp != cur_size:
            heapq.heappush(heap, (-len(psets[pid] - covered), pid, cur_size))
            continue
        remaining.discard(pid)
        covered |= psets[pid]
        cur_size = len(covered)
        cum.append(cur_size)
        if -neg_gain == 0:
            break
    return np.array(cum), ceiling


def pathways_to_reach(cum, denom, thresholds=(0.8, 0.9, 1.0)):
    """回傳達到 denom 的各比例所需路徑數 (達不到則 nan)。"""
    out = {}
    for th in thresholds:
        idx = np.searchsorted(cum, th * denom, side="left")
        out[th] = int(idx + 1) if idx < len(cum) else np.nan
    return out


def rarefaction_curve(memb, m):
    """
    隨機順序累積曲線 (rarefaction) 的解析期望值, 不需模擬。

    隨機抽 k 條 gene set 時, 度數為 d 的基因未被涵蓋的機率為
        P(未涵蓋 | d, k) = C(m-d, k) / C(m, k)
    故期望涵蓋數為
        E[|C_k|] = Σ_g [ 1 - C(m-d_g, k) / C(m, k) ]
    其中 d_g = 基因 g 所屬的有效 gene set 數 (即 Analysis A 的 membership)。
    此式說明涵蓋曲線與 membership 分布在數學上是同一件事的兩種呈現。

    memb: 各基因的 d_g (只取 d_g > 0 者); m: 有效 gene set 總數。
    回傳長度 m 的陣列, 第 k-1 項為抽 k 條時的期望涵蓋基因數。
    """
    d_pos = memb[memb > 0]
    if m == 0 or d_pos.size == 0:
        return np.zeros(max(m, 1))
    d_uniq, n_uniq = np.unique(d_pos, return_counts=True)
    D = d_uniq[:, None].astype(float)          # [U, 1]
    K = np.arange(1, m + 1)[None, :].astype(float)   # [1, m]

    # log[C(m-d, k) / C(m, k)]; m-d-k < 0 表示必被涵蓋 (機率 0)
    feasible = (m - D - K) >= 0
    log_ratio = (gammaln(m - D + 1) - gammaln(np.maximum(m - D - K, 0) + 1)
                 - gammaln(m + 1) + gammaln(m - K + 1))
    p_uncov = np.where(feasible, np.exp(log_ratio), 0.0)
    return (n_uniq[:, None] * (1.0 - p_uncov)).sum(axis=0)


def _grid(n):
    ncol = 4 if n > 9 else 3
    nrow = int(np.ceil(n / ncol))
    return nrow, ncol


def _draw_curve(ax, cum, ceiling, n_panel, n_valid, label, fontsize=9):
    if ceiling == 0:
        ax.text(0.5, 0.5, "no gene set reaches\nthe intersection threshold",
                ha="center", va="center", transform=ax.transAxes,
                fontsize=fontsize - 1, color="#999999")
        ax.set_xlim(0, 1)
    else:
        x = np.arange(1, len(cum) + 1)
        y = 100.0 * cum / n_panel
        ax.plot(x, y, color=CURVE_COLOR, linewidth=1.6)
        ceil_pct = 100.0 * ceiling / n_panel
        ax.axhline(ceil_pct, ls=":", c=CURVE_COLOR, lw=0.9)
        ax.axhline(0.8 * ceil_pct, ls="--", c="gray", lw=0.6)
        ax.axhline(0.9 * ceil_pct, ls="--", c="gray", lw=0.6)
    ax.set_ylim(0, 100)
    ax.set_title(f"{label}\n{n_valid} valid sets, ceiling "
                 f"{100.0 * ceiling / n_panel:.1f}%", fontsize=fontsize)


def _draw_overlay(ax, r, n_panel, fontsize=9):
    """greedy 與 rarefaction 兩條曲線疊圖 (x 取 log 尺度, 否則 greedy 會擠在左緣)。"""
    ceiling, cum, raref = r["ceiling"], r["cum"], r["raref"]
    if ceiling == 0:
        ax.text(0.5, 0.5, "no gene set reaches\nthe intersection threshold",
                ha="center", va="center", transform=ax.transAxes,
                fontsize=fontsize - 1, color="#999999")
        ax.set_xlim(1, 10)
    else:
        ceil_pct = 100.0 * ceiling / n_panel
        ax.plot(np.arange(1, len(cum) + 1), 100.0 * cum / n_panel,
                color=CURVE_COLOR, lw=1.6, label="greedy set-cover")
        ax.plot(np.arange(1, len(raref) + 1), 100.0 * raref / n_panel,
                color=RAREF_COLOR, lw=1.6, ls="-", label="rarefaction (random order)")
        ax.axhline(ceil_pct, ls=":", c="#444444", lw=0.9)
        ax.axhline(0.8 * ceil_pct, ls="--", c="gray", lw=0.6)
        # gene set 少的 collection 用線性軸, log 軸的次要刻度標籤會很雜亂
        if len(raref) > 20:
            ax.set_xscale("log")
        ax.set_xlim(1, max(len(raref), 2))
    ax.set_ylim(0, 100)
    ratio = r["ratio80"]
    ratio_txt = f", {ratio:.0f}× gap @80%" if not np.isnan(ratio) else ""
    ax.set_title(f"{r['collection']}\n{r['n_valid']} valid sets, ceiling "
                 f"{100.0 * ceiling / n_panel:.1f}%{ratio_txt}", fontsize=fontsize)


def plot_grid_rarefaction(results, n_panel, min_int):
    nrow, ncol = _grid(len(results))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3.2 * nrow))
    axes = np.array(axes).reshape(-1)
    for i, r in enumerate(results):
        _draw_overlay(axes[i], r, n_panel)
        axes[i].tick_params(labelsize=7)
    for j in range(len(results), len(axes)):
        axes[j].axis("off")
    handles = [plt.Line2D([], [], color=CURVE_COLOR, lw=1.6, label="greedy set-cover (best-first)"),
               plt.Line2D([], [], color=RAREF_COLOR, lw=1.6, label="rarefaction (random order, analytic expectation)"),
               plt.Line2D([], [], color="#444444", lw=0.9, ls=":", label="coverage ceiling (= Table 3-5 Gene Coverage)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9)
    fig.suptitle(
        "Analysis B under the Table 3-5 standard · greedy vs. rarefaction saturation\n"
        f"universe = {n_panel} TCGA-LIHC mutation-branch input genes, "
        f"gene sets with ≥{min_int} intersecting genes only "
        "(x = # gene sets selected, log scale; y = % of the input genes covered)",
        fontsize=12)
    fig.supxlabel("# gene sets selected (log scale)", fontsize=10)
    fig.supylabel("% of input genes covered", fontsize=10)
    fig.tight_layout(rect=[0.01, 0.035, 1, 0.94])
    out = os.path.join(FIGDIR, "saturation_grid_panel_t35_rarefaction.pdf")
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_single_rarefaction(r, n_panel, min_int):
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    _draw_overlay(ax, r, n_panel, fontsize=10)
    ax.set_xlabel("# gene sets selected (log scale)")
    ax.set_ylabel("% of input genes covered")
    if r["ceiling"]:
        ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, f"{r['collection']}__saturation_rarefaction_t35.png"), dpi=130)
    plt.close(fig)


def plot_grid(results, n_panel, min_int):
    labels = [r["collection"] for r in results]
    nrow, ncol = _grid(len(labels))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3.2 * nrow))
    axes = np.array(axes).reshape(-1)
    for i, r in enumerate(results):
        ax = axes[i]
        _draw_curve(ax, r["cum"], r["ceiling"], n_panel, r["n_valid"], r["collection"])
        ax.tick_params(labelsize=7)
    for j in range(len(labels), len(axes)):
        axes[j].axis("off")
    fig.suptitle(
        "Analysis B under the Table 3-5 standard · greedy set-cover saturation\n"
        f"universe = {n_panel} TCGA-LIHC mutation-branch input genes, "
        f"gene sets with ≥{min_int} intersecting genes only "
        "(x = # gene sets selected, y = % of the input genes covered)",
        fontsize=12)
    fig.supxlabel("# gene sets selected (greedy set-cover)", fontsize=10)
    fig.supylabel("% of input genes covered", fontsize=10)
    fig.tight_layout(rect=[0.01, 0.01, 1, 0.94])
    out = os.path.join(FIGDIR, "saturation_grid_panel_t35.pdf")
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_single(r, n_panel, min_int):
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    _draw_curve(ax, r["cum"], r["ceiling"], n_panel, r["n_valid"],
                r["collection"], fontsize=10)
    ax.set_xlabel("# gene sets selected (greedy set-cover)")
    ax.set_ylabel("% of input genes covered")
    ax.set_title(f"Analysis B (Table 3-5 standard) · {r['collection']}\n"
                 f"{r['n_valid']} gene sets with ≥{min_int} of {n_panel} "
                 f"input genes · ceiling {100.0 * r['ceiling'] / n_panel:.1f}%",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, f"{r['collection']}__saturation_panel_t35.png"), dpi=130)
    plt.close(fig)


def _md_table(df):
    """不依賴 tabulate 的 markdown 表格。"""
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |",
           "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = ["" if pd.isna(v) else (str(int(v)) if isinstance(v, float) and v == int(v)
                                        else str(v)) for v in r]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def write_report(df, n_panel, min_int, path):
    lines = [
        "# Analysis B under the Table 3-5 standard",
        "",
        f"- 基因宇集: TCGA-LIHC 突變分支 **{n_panel}** 個輸入基因 (`top1000_mutation_genes.txt`)",
        f"- 路徑篩選: 與輸入基因交集 **>= {min_int}** 的 gene set",
        "- Symbol 比對: 原始字串, 與 `build_pathway_masks()` 一致 (未做 HGNC alias 正規化)",
        "",
        "`ceiling_pct` 可與論文表 3-5 的 Gene Coverage 逐格對照。",
        "附錄 1 (`summary.csv`) 的宇集與門檻均不同, 兩者數值不可直接互引。",
        "",
        "## 結果",
        "",
        _md_table(df),
        "",
        "## 讀法",
        "",
        "- `ceiling_pct` = 全部有效 gene set 聯集後涵蓋的輸入基因比例 (= 表 3-5 Gene Coverage)",
        "- `npw_80pct_ceiling` = greedy 選到第幾條時達到 ceiling 的 80%",
        "- `npw_100pct_ceiling` = 涵蓋 ceiling 全部所需的 gene set 數",
        "- `rand_*_ceiling` = **隨機順序 (rarefaction)** 下的期望值; 取 99% 而非 100%,"
        " 因期望值僅漸近逼近 ceiling, 100% 無有限解",
        "- `rand_over_greedy_80` = 兩者在 80% 門檻的倍數差距",
        "",
        "## greedy 與 rarefaction 的差別 (重要)",
        "",
        "greedy 每步挑「新增涵蓋最多」者, 等同於一個**事先知道答案的 oracle**, 其選擇準則",
        "純粹是集合大小, 與功能特異性無關; 因此它產出的少數 gene set 必然偏向大型泛化 term",
        "(C5 All 的 46 條解中, 有 30 條落在原始 set 大小的前 10%)。",
        "",
        "rarefaction 改問「**隨機**抽 k 條的期望涵蓋量」, 無此選擇偏誤, 且與 Analysis A 的",
        "membership 分布是同一件事的兩種呈現 (見 `rarefaction_curve` docstring 的公式)。",
        "兩條曲線的落差即該資料庫 gene set 大小分布的不均勻程度 / 註解階層深度。",
        "",
        "論文用途: 以 rarefaction 取代或並列 greedy, 可避免「少數 gene set 就足夠」這個",
        "由 oracle 造成的假象 — C5 All 在隨機順序下需約半個資料庫才能達到 ceiling 的 99%。",
        "",
    ]
    with open(path, "w") as f:
        f.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min_intersect", type=int, default=15,
                    help="gene set 與輸入基因的最小交集數 (表 3-5 = 15)")
    ap.add_argument("--panel", default=PANEL, help="輸入基因清單 (一行一個 symbol)")
    args = ap.parse_args()

    panel_list, panel = load_panel() if args.panel == PANEL else (
        lambda g: (g, set(g)))([l.strip() for l in open(args.panel) if l.strip()])
    n_panel = len(panel)
    print(f"Panel: {n_panel} genes ({args.panel})")
    print(f"Threshold: intersection >= {args.min_intersect}\n")

    results, rows = [], []
    for label, fname, prefixes in COLLECTIONS:
        pathways = load_gmt_raw(fname, prefixes)
        clipped = [g & panel for _, g in pathways]
        valid = [s for s in clipped if len(s) >= args.min_intersect]
        cum, ceiling = greedy_setcover(valid)

        # 對照: 不套門檻時同一宇集下的天花板 (顯示門檻砍掉多少)
        ceiling_nothr = len(set().union(*[s for s in clipped if s])) if any(clipped) else 0

        reach = pathways_to_reach(cum, ceiling) if ceiling else {0.8: np.nan, 0.9: np.nan, 1.0: np.nan}
        memb = np.array([sum(1 for s in valid if g in s) for g in panel_list]) if valid \
            else np.zeros(n_panel, dtype=int)

        # rarefaction: 隨機順序下的期望涵蓋 (由 membership 解析求得)
        raref = rarefaction_curve(memb, len(valid))
        rreach = (pathways_to_reach(raref, ceiling, (0.8, 0.9, 0.99)) if ceiling
                  else {0.8: np.nan, 0.9: np.nan, 0.99: np.nan})
        ratio80 = (rreach[0.8] / reach[0.8]
                   if ceiling and reach[0.8] and not np.isnan(rreach[0.8]) else np.nan)

        results.append({"collection": label, "cum": cum, "raref": raref,
                        "ceiling": ceiling, "n_valid": len(valid), "ratio80": ratio80})
        rows.append({
            "collection": label,
            "gmt": fname if not prefixes else f"{fname}::{prefixes[0]}",
            "n_pathways_total": len(pathways),
            "n_valid_ge_thr": len(valid),
            "n_covered": ceiling,
            "ceiling_pct": round(100.0 * ceiling / n_panel, 2),
            "n_uncovered": n_panel - ceiling,
            "ceiling_pct_no_threshold": round(100.0 * ceiling_nothr / n_panel, 2),
            "npw_80pct_ceiling": reach[0.8],
            "npw_90pct_ceiling": reach[0.9],
            "npw_100pct_ceiling": reach[1.0],
            # rarefaction (隨機順序期望值); 99% 而非 100%, 因期望值僅漸近逼近 ceiling
            "rand_80pct_ceiling": rreach[0.8],
            "rand_90pct_ceiling": rreach[0.9],
            "rand_99pct_ceiling": rreach[0.99],
            "rand_over_greedy_80": round(ratio80, 1) if not np.isnan(ratio80) else np.nan,
            "median_membership_covered": float(np.median(memb[memb > 0])) if (memb > 0).any() else 0.0,
            "max_membership": int(memb.max()),
        })
        head = (f"[{label:18s}] valid={len(valid):5d} "
                f"ceiling={100.0 * ceiling / n_panel:5.1f}% "
                f"(no-thr {100.0 * ceiling_nothr / n_panel:5.1f}%)")
        if ceiling:
            print(f"{head} | greedy 80/90/100% = "
                  f"{reach[0.8]}/{reach[0.9]}/{reach[1.0]} | random 80/90/99% = "
                  f"{rreach[0.8]}/{rreach[0.9]}/{rreach[0.99]} | gap {ratio80:.0f}x")
        else:
            print(f"{head} | no valid gene set")

    df = pd.DataFrame(rows)
    csv_path = os.path.join(OUTDIR, "summary_panel_t35.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSaved {csv_path}")

    pdf = plot_grid(results, n_panel, args.min_intersect)
    pdf2 = plot_grid_rarefaction(results, n_panel, args.min_intersect)
    for r in results:
        plot_single(r, n_panel, args.min_intersect)
        plot_single_rarefaction(r, n_panel, args.min_intersect)
    print(f"Saved {pdf}")
    print(f"Saved {pdf2}")
    print(f"Saved {2 * len(results)} single-collection PNGs -> {FIGDIR}")

    rpt = os.path.join(OUTDIR, "report_panel_t35.md")
    write_report(df, n_panel, args.min_intersect, rpt)
    print(f"Saved {rpt}")


if __name__ == "__main__":
    main()
