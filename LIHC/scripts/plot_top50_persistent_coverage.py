# -*- coding: utf-8 -*-
"""
plot_top50_persistent_coverage.py
=================================
繪製 LIHC top-50 基因的 persistent mutation patient coverage 分布圖。

Coverage 定義：某基因中帶有 persistent mutation (is_persistent==True) 的
不重複病人數，等於 LIHC_mutation_clinical_1000genes.csv 內 {gene}_persistent
欄位的總和。基因清單 top1000_mutation_genes.txt 本身即依此排序。

輸出：
  LIHC/results/gene_coverage/top50_persistent_coverage.pdf / .png
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(BASE, "..", "data", "LIHC_mutation_clinical_1000genes.csv")
GENELIST = os.path.join(BASE, "..", "data", "top1000_mutation_genes.txt")
OUT_DIR = os.path.join(BASE, "..", "results", "gene_coverage")
os.makedirs(OUT_DIR, exist_ok=True)

TOP_K = 50
BAR_COLOR = "#2166ac"      # 單一色相（與專案既有圖表一致）
INK = "#222222"
MUTED = "#888888"

# ── 計算 coverage ──
df = pd.read_csv(CSV)
n_patients = len(df)
genes = [g.strip() for g in open(GENELIST) if g.strip()]
cov = {g: int(df[f"{g}_persistent"].sum())
       for g in genes if f"{g}_persistent" in df.columns}
s = pd.Series(cov).sort_values(ascending=False).head(TOP_K)

# ── 繪圖：橫向長條，由大到小（最大在上）──
fig, ax = plt.subplots(figsize=(8.5, 11))
y = np.arange(TOP_K)[::-1]          # 讓 rank#1 在最上方
vals = s.values
ax.barh(y, vals, height=0.72, color=BAR_COLOR, zorder=3)

# 直接標值於 bar 末端
for yi, v in zip(y, vals):
    ax.text(v + max(vals) * 0.008, yi, str(v),
            va="center", ha="left", fontsize=7.5, color=INK)

ax.set_yticks(y)
ax.set_yticklabels(s.index, fontsize=8, color=INK)
ax.set_ylim(-0.7, TOP_K - 0.3)
ax.set_xlim(0, max(vals) * 1.10)
ax.set_xlabel(f"Patients with persistent mutation  (n = {n_patients})",
              fontsize=10, color=INK)
ax.set_title("Top 50 genes by persistent-mutation patient coverage (TCGA-LIHC)",
             fontsize=12, color=INK, pad=12)

# 次要 x 軸標成百分比
def pct(x, _):
    return f"{x / n_patients * 100:.0f}%"
secax = ax.secondary_xaxis("top", functions=(lambda x: x, lambda x: x))
secax.set_xlabel("Cohort coverage (%)", fontsize=9, color=MUTED)
secax.xaxis.set_major_formatter(plt.FuncFormatter(pct))
secax.tick_params(colors=MUTED, labelsize=8)

ax.grid(axis="x", linestyle="--", alpha=0.4, zorder=0)
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(axis="x", labelsize=8, colors=INK)

plt.tight_layout()
for ext in ("pdf", "png"):
    out = os.path.join(OUT_DIR, f"top50_persistent_coverage.{ext}")
    fig.savefig(out, bbox_inches="tight", dpi=200)
    print(f"Saved: {out}")
plt.close(fig)
