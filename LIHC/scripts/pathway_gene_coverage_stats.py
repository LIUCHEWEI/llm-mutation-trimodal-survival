#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pathway × Gene coverage statistics (老師要求的兩個分析).

三個基因層次 (LIHC):
  ① all              = 全人類 protein-coding (HGNC approved, ~19k)  <- 分母
  ② nonsyn           = cohort 中有 non-synonymous 突變的基因 (mutations_classified.csv)
  ③ persistent       = is_persistent==True 的基因

每個 MSigDB collection (C1..C8, H, 以及 GO 子集) × 每個層次，產出：
  分析 A — per-gene pathway-membership 分布 (橫軸=一個基因落在幾個 pathway, 縱軸=基因數)
  分析 B — greedy set-cover: 要幾個 pathway 才能涵蓋 80/90/100% 的基因 (+ 涵蓋天花板)

輸出:
  results/pathway_gene_coverage/summary.csv                # 全部數字
  results/pathway_gene_coverage/figures/membership_grid.pdf
  results/pathway_gene_coverage/figures/saturation_grid.pdf
  results/pathway_gene_coverage/figures/<collection>__{membership,saturation}.png
  results/pathway_gene_coverage/report_auto.md    # 自動數字摘要
  (report.md 為人工撰寫的詳細解讀, 本腳本不會動它)
"""
import os
import glob
import heapq
import json
import pickle
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os as _os  # portable paths (added for public release)
DATA_ROOT = _os.environ.get("DATA_ROOT", "external_data")  # raw TCGA / intermediate files not shipped in this repo

# 讓中文標籤正常顯示 (Noto Sans CJK 支援繁中)
matplotlib.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MSIGDB = os.path.join(ROOT, "pathway_db", "msigdb")
HGNC = os.path.join(ROOT, "pathway_db", "reference", "hgnc_protein_coding_gene.txt")
MUT = f"{DATA_ROOT}/mutations_classified.csv"
OUTDIR = os.path.join(ROOT, "LIHC", "results", "pathway_gene_coverage")
FIGDIR = os.path.join(OUTDIR, "figures")
CACHE = os.path.join(OUTDIR, "plot_cache.pkl")   # 繪圖用中間結果, 讓改標籤不必重算
os.makedirs(FIGDIR, exist_ok=True)

# ── curated collection list (label -> gmt filename) ─────────────────────────
COLLECTIONS = [
    ("C1_positional",       "c1.all.v2026.1.Hs.symbols.gmt"),
    ("C2cgp_perturb",       "c2.cgp.v2026.1.Hs.symbols.gmt"),
    ("C2cp_canonical",      "c2.cp.v2026.1.Hs.symbols.gmt"),
    ("C2cp_Reactome",       "c2.cp.reactome.v2026.1.Hs.symbols.gmt"),
    ("C2cp_KEGGmedicus",    "c2.cp.kegg_medicus.v2024.1.Hs.symbols.gmt"),
    ("C2cp_WikiPathways",   "c2.cp.wikipathways.v2024.1.Hs.symbols.gmt"),
    ("C3_regulatory",       "c3.all.v2026.1.Hs.symbols.gmt"),
    ("C4_computational",    "c4.all.v2026.1.Hs.symbols.gmt"),
    ("C5_GOall_HPO",        "c5.all.v2026.1.Hs.symbols.gmt"),
    ("C6_oncogenic",        "c6.all.v2026.1.Hs.symbols.gmt"),
    ("C7_immunologic",      "c7.all.v2026.1.Hs.symbols.gmt"),
    ("C8_celltype",         "c8.all.v2026.1.Hs.symbols.gmt"),
    ("H_hallmark",          "h.all.v2024.1.Hs.symbols.gmt"),
]
# GO/HPO 子集: 由 c5.all 依 gene-set 名稱前綴拆
C5_SUBSPLIT = {
    "C5_GO_BP": ("c5.all.v2026.1.Hs.symbols.gmt", ("GOBP_",)),
    "C5_GO_CC": ("c5.all.v2026.1.Hs.symbols.gmt", ("GOCC_",)),
    "C5_GO_MF": ("c5.all.v2026.1.Hs.symbols.gmt", ("GOMF_",)),
    "C5_HPO":   ("c5.all.v2026.1.Hs.symbols.gmt", ("HP_",)),
}

LEVELS = ["all", "nonsyn", "persistent"]
LEVEL_LABEL = {
    "all": "(1) All protein-coding (~19k)",
    "nonsyn": "(2) Non-synonymous mutated genes",
    "persistent": "(3) Persistent mutated genes",
}
LEVEL_COLOR = {"all": "#7f7f7f", "nonsyn": "#1f77b4", "persistent": "#d62728"}


# ── HGNC: universe + alias/prev -> approved symbol 正規化 ────────────────────
def load_hgnc():
    h = pd.read_csv(HGNC, sep="\t", dtype=str, low_memory=False)
    approved = set(h["symbol"].dropna())
    alias_map = {}  # non-approved token -> approved (只在唯一時採用)
    ambiguous = set()

    def add(tok, sym):
        tok = tok.strip()
        if not tok or tok in approved:
            return
        if tok in alias_map and alias_map[tok] != sym:
            ambiguous.add(tok)
        else:
            alias_map[tok] = sym

    for _, r in h.iterrows():
        sym = r["symbol"]
        for col in ("prev_symbol", "alias_symbol"):
            v = r.get(col)
            if isinstance(v, str) and v:
                for tok in v.split("|"):
                    add(tok, sym)
    for t in ambiguous:
        alias_map.pop(t, None)
    return approved, alias_map


APPROVED, ALIAS = load_hgnc()


def norm(sym):
    """把任意 symbol 正規化到 HGNC approved (若可)。"""
    if sym in APPROVED:
        return sym
    return ALIAS.get(sym, sym)


# ── gene levels ──────────────────────────────────────────────────────────────
def load_levels():
    m = pd.read_csv(MUT)
    m.columns = m.columns.str.strip('"')
    for c in ("Hugo_Symbol", "standard_id"):
        m[c] = m[c].astype(str).str.strip('"')
    m["gene"] = m["Hugo_Symbol"].map(norm)

    all_genes = set(APPROVED)
    nonsyn = set(m["gene"].unique())
    persistent = set(m.loc[m["is_persistent"] == True, "gene"].unique())

    levels = {"all": all_genes, "nonsyn": nonsyn, "persistent": persistent}
    # 診斷: 突變基因有多少不在 protein-coding universe (symbol 對不上)
    diag = {}
    for lv in ("nonsyn", "persistent"):
        g = levels[lv]
        diag[lv] = {
            "n_total": len(g),
            "n_in_universe": len(g & all_genes),
            "n_off_universe": len(g - all_genes),
        }
    return levels, diag


# ── GMT loader (正規化 symbol) ───────────────────────────────────────────────
_GMT_CACHE = {}


def load_gmt(fname, prefixes=None):
    key = (fname, prefixes)
    if key in _GMT_CACHE:
        return _GMT_CACHE[key]
    path = os.path.join(MSIGDB, fname)
    sets = []  # list of (name, frozenset(genes))
    with open(path) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            name = parts[0]
            if prefixes and not name.startswith(prefixes):
                continue
            genes = {norm(g) for g in parts[2:] if g}
            if genes:
                sets.append((name, frozenset(genes)))
    _GMT_CACHE[key] = sets
    return sets


# ── 分析 A: per-gene membership count (只算 level 內的基因) ──────────────────
def membership_counts(pathways, gene_set):
    cnt = {g: 0 for g in gene_set}
    for _, genes in pathways:
        for g in genes:
            if g in cnt:
                cnt[g] += 1
    return np.array(list(cnt.values()))


# ── 分析 B: lazy greedy (CELF) set cover ─────────────────────────────────────
def greedy_setcover(pathways, gene_set):
    """
    回傳 cumulative unique genes covered (list, index=第幾個 pathway 選入後).
    target = gene_set 中「至少落在一個 pathway」的基因 (coverable)。
    """
    # 每個 pathway 只保留 target 內的基因
    psets = []
    for name, genes in pathways:
        s = genes & gene_set
        if s:
            psets.append(s)
    coverable = set().union(*psets) if psets else set()
    ceiling = len(coverable)
    if ceiling == 0:
        return np.array([0]), 0

    covered = set()
    cum = []
    # lazy greedy heap: (-gain, pid, last_eval_covered_size)
    heap = [(-len(s), pid, 0) for pid, s in enumerate(psets)]
    heapq.heapify(heap)
    remaining = set(range(len(psets)))
    cur_size = 0
    while heap and len(covered) < ceiling:
        neg_gain, pid, stamp = heapq.heappop(heap)
        if pid not in remaining:
            continue
        if stamp != cur_size:
            g = len(psets[pid] - covered)
            heapq.heappush(heap, (-g, pid, cur_size))
            continue
        # pid 是當前最佳
        remaining.discard(pid)
        covered |= psets[pid]
        cur_size = len(covered)
        cum.append(cur_size)
        if -neg_gain == 0:
            break
    return np.array(cum), ceiling


def pathways_to_reach(cum, ceiling, gene_total, frac_of):
    """
    frac_of: 'coverable' -> 百分比以 coverable 為分母; 'level' -> 以 level 總基因為分母
    回傳 dict{0.8,0.9,1.0 -> n_pathways or np.nan}
    """
    out = {}
    denom = ceiling if frac_of == "coverable" else gene_total
    for th in (0.8, 0.9, 1.0):
        need = th * denom
        idx = np.searchsorted(cum, need, side="left")
        if idx < len(cum):
            out[th] = int(idx + 1)  # 第 idx+1 個 pathway 時達標
        else:
            out[th] = np.nan
    return out


# ── main ─────────────────────────────────────────────────────────────────────
def make_figures(labels, membership_data, saturation_data, level_sizes):
    plot_membership_grid(labels, membership_data)
    plot_saturation_grid(labels, saturation_data, level_sizes)
    for label in labels:
        plot_single_membership(label, membership_data)
        plot_single_saturation(label, saturation_data, level_sizes)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--replot", action="store_true",
                    help="只從 plot_cache.pkl 重畫圖 (改標籤/樣式時用), 不重跑分析")
    args = ap.parse_args()

    if args.replot:
        if not os.path.exists(CACHE):
            raise SystemExit(f"找不到 {CACHE}；請先不加 --replot 跑一次以建立快取。")
        with open(CACHE, "rb") as f:
            cache = pickle.load(f)
        make_figures(cache["labels"], cache["membership_data"],
                     cache["saturation_data"], cache["level_sizes"])
        print(f"Replotted from cache -> {FIGDIR}")
        return

    print("Loading gene levels ...")
    levels, diag = load_levels()
    for lv in LEVELS:
        print(f"  {lv:11s}: {len(levels[lv]):6d} genes")
    print("Symbol-match diagnostics (突變基因 vs protein-coding universe):")
    for lv, d in diag.items():
        print(f"  {lv:11s}: total={d['n_total']}, in-universe={d['n_in_universe']}, "
              f"off-universe={d['n_off_universe']}")

    # collection 全清單 (curated + GO 子集)
    all_cols = list(COLLECTIONS)
    for lab, (fn, pref) in C5_SUBSPLIT.items():
        all_cols.append((lab, (fn, pref)))

    rows = []
    membership_data = {}   # (col, lv) -> counts array
    saturation_data = {}   # (col, lv) -> (cum, ceiling)

    for col in all_cols:
        label = col[0]
        if isinstance(col[1], tuple):
            fn, pref = col[1]
            pathways = load_gmt(fn, prefixes=pref)
        else:
            fn = col[1]
            pathways = load_gmt(fn)
        n_pw = len(pathways)
        print(f"\n[{label}] {n_pw} pathways")
        for lv in LEVELS:
            gset = levels[lv]
            counts = membership_counts(pathways, gset)
            cum, ceiling = greedy_setcover(pathways, gset)
            membership_data[(label, lv)] = counts
            saturation_data[(label, lv)] = (cum, ceiling)

            n_genes = len(gset)
            n_cov = int((counts > 0).sum())
            reach_cov = pathways_to_reach(cum, ceiling, n_genes, "coverable")
            reach_lvl = pathways_to_reach(cum, ceiling, n_genes, "level")
            rows.append({
                "collection": label,
                "gmt": fn if not isinstance(col[1], tuple) else f"{fn}::{pref}",
                "n_pathways": n_pw,
                "level": lv,
                "n_genes": n_genes,
                "n_covered_ge1": n_cov,
                "ceiling_pct": round(100.0 * n_cov / n_genes, 2) if n_genes else 0,
                "median_membership_all": float(np.median(counts)),
                "median_membership_covered": float(np.median(counts[counts > 0])) if n_cov else 0.0,
                "mean_membership": round(float(counts.mean()), 3) if n_genes else 0,
                "max_membership": int(counts.max()) if n_genes else 0,
                # 以 coverable 為分母 (標準 set-cover 飽和)
                "npw_80pct_cov": reach_cov[0.8],
                "npw_90pct_cov": reach_cov[0.9],
                "npw_100pct_cov": reach_cov[1.0],
                # 以 level 全基因為分母 (含天花板限制)
                "npw_80pct_level": reach_lvl[0.8],
                "npw_90pct_level": reach_lvl[0.9],
                "npw_100pct_level": reach_lvl[1.0],
            })
            print(f"   {lv:11s} genes={n_genes:5d} ceiling={100.0*n_cov/max(n_genes,1):5.1f}% "
                  f"| set-cover(coverable) 80%={reach_cov[0.8]} 90%={reach_cov[0.9]} 100%={reach_cov[1.0]}")

    df = pd.DataFrame(rows)
    csv_path = os.path.join(OUTDIR, "summary.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSaved {csv_path}")

    # ── 快取繪圖用中間結果 (之後 --replot 可只重畫) ──
    cols_for_plot = [c[0] for c in all_cols]
    level_sizes = {lv: len(levels[lv]) for lv in LEVELS}
    with open(CACHE, "wb") as f:
        pickle.dump({
            "labels": cols_for_plot,
            "membership_data": membership_data,
            "saturation_data": saturation_data,
            "level_sizes": level_sizes,
        }, f)
    print(f"Saved {CACHE}")

    make_figures(cols_for_plot, membership_data, saturation_data, level_sizes)

    write_report(df, diag, levels)
    print("Done.")


def _hist_bins(counts):
    m = counts.max() if len(counts) else 1
    if m <= 30:
        return np.arange(0, m + 2) - 0.5
    return np.linspace(0, m, 40)


def plot_single_membership(label, membership_data):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for lv in LEVELS:
        c = membership_data[(label, lv)]
        if len(c) == 0:
            continue
        ax.hist(c, bins=_hist_bins(c), histtype="step", linewidth=1.6,
                color=LEVEL_COLOR[lv],
                label=f"{LEVEL_LABEL[lv]} (in 0 pathways: {int((c==0).sum())})")
    ax.set_yscale("log")
    ax.set_xlabel("Pathways per gene (membership count)")
    ax.set_ylabel("Number of genes (log scale)")
    ax.set_title(f"Analysis A · {label} · per-gene pathway membership")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, f"{label}__membership.png"), dpi=130)
    plt.close(fig)


def plot_single_saturation(label, saturation_data, level_sizes):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for lv in LEVELS:
        cum, ceiling = saturation_data[(label, lv)]
        n_genes = level_sizes[lv]
        if ceiling == 0 or n_genes == 0:
            continue
        x = np.arange(1, len(cum) + 1)
        y = 100.0 * cum / n_genes  # 以 level 全基因為分母
        ax.plot(x, y, color=LEVEL_COLOR[lv], linewidth=1.8, label=LEVEL_LABEL[lv])
    ax.axhline(80, ls="--", c="gray", lw=0.7)
    ax.axhline(90, ls="--", c="gray", lw=0.7)
    ax.set_xlabel("# pathways selected (greedy set-cover)")
    ax.set_ylabel("% of genes covered")
    ax.set_title(f"Analysis B · {label} · set-cover saturation")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, f"{label}__saturation.png"), dpi=130)
    plt.close(fig)


def _grid(n):
    ncol = 4
    nrow = int(np.ceil(n / ncol))
    return nrow, ncol


def plot_membership_grid(labels, membership_data):
    nrow, ncol = _grid(len(labels))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3 * nrow))
    axes = np.array(axes).reshape(-1)
    for i, label in enumerate(labels):
        ax = axes[i]
        for lv in LEVELS:
            c = membership_data[(label, lv)]
            if len(c) == 0:
                continue
            ax.hist(c, bins=_hist_bins(c), histtype="step", linewidth=1.3,
                    color=LEVEL_COLOR[lv])
        ax.set_yscale("log")
        ax.set_title(label, fontsize=9)
        ax.tick_params(labelsize=7)
    for j in range(len(labels), len(axes)):
        axes[j].axis("off")
    handles = [plt.Line2D([], [], color=LEVEL_COLOR[lv], label=LEVEL_LABEL[lv]) for lv in LEVELS]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9)
    fig.suptitle("Analysis A · per-gene pathway membership "
                 "(x = pathways per gene, y = number of genes, log scale)", fontsize=12)
    fig.tight_layout(rect=[0, 0.03, 1, 0.97])
    fig.savefig(os.path.join(FIGDIR, "membership_grid.pdf"))
    plt.close(fig)


def plot_saturation_grid(labels, saturation_data, level_sizes):
    nrow, ncol = _grid(len(labels))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3 * nrow))
    axes = np.array(axes).reshape(-1)
    for i, label in enumerate(labels):
        ax = axes[i]
        for lv in LEVELS:
            cum, ceiling = saturation_data[(label, lv)]
            n_genes = level_sizes[lv]
            if ceiling == 0 or n_genes == 0:
                continue
            x = np.arange(1, len(cum) + 1)
            y = 100.0 * cum / n_genes
            ax.plot(x, y, color=LEVEL_COLOR[lv], linewidth=1.4)
        ax.axhline(80, ls="--", c="gray", lw=0.6)
        ax.axhline(90, ls="--", c="gray", lw=0.6)
        ax.set_ylim(0, 100)
        ax.set_title(label, fontsize=9)
        ax.tick_params(labelsize=7)
    for j in range(len(labels), len(axes)):
        axes[j].axis("off")
    handles = [plt.Line2D([], [], color=LEVEL_COLOR[lv], label=LEVEL_LABEL[lv]) for lv in LEVELS]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9)
    fig.suptitle("Analysis B · greedy set-cover saturation "
                 "(x = # pathways selected, y = % of genes covered)", fontsize=12)
    fig.tight_layout(rect=[0, 0.03, 1, 0.97])
    fig.savefig(os.path.join(FIGDIR, "saturation_grid.pdf"))
    plt.close(fig)


def write_report(df, diag, levels):
    """自動摘要 → report_auto.md。

    report.md 是人工撰寫的詳細解讀報告, 不要被重跑覆蓋。
    """
    lines = []
    lines.append("# Pathway × Gene coverage 自動摘要 (LIHC)\n")
    lines.append("> 這份是腳本自動產生的數字摘要；詳細解讀請看 `report.md`。\n")
    lines.append("## 基因層次\n")
    for lv in LEVELS:
        lines.append(f"- {LEVEL_LABEL[lv]}: **{len(levels[lv])}** 基因")
    lines.append("\n### Symbol 對映診斷 (突變基因 → protein-coding universe)\n")
    for lv, d in diag.items():
        lines.append(f"- {lv}: total={d['n_total']}, 在universe內={d['n_in_universe']}, "
                     f"對不上={d['n_off_universe']}")
    lines.append("\n## 分析B 摘要表 (要幾個 pathway 涵蓋 X% 基因)\n")
    lines.append("以 coverable(至少落在1個pathway的基因) 為分母。ceiling%=有多少 level 基因至少落在1個pathway。\n")
    show = df[["collection", "level", "n_genes", "ceiling_pct",
               "npw_80pct_cov", "npw_90pct_cov", "npw_100pct_cov"]]
    hdr = list(show.columns)
    lines.append("| " + " | ".join(hdr) + " |")
    lines.append("|" + "|".join(["---"] * len(hdr)) + "|")
    for _, r in show.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in hdr) + " |")
    with open(os.path.join(OUTDIR, "report_auto.md"), "w") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
