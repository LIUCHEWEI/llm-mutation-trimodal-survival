"""
生成 ablation 比較表格 PDF：
- 左側：trimodel_self_attn_pathway_emb_gatedattn / v2_exp13 (舊)
- 右側：trimodel_1000gene_msigdb / c5all_cos_v14 (新)
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np

import os as _os  # portable paths (added for public release)
REPO_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", "..", ".."))

# ── 舊 ablation (來自 ablation_study_summary.pdf / gen_ablation_table.py) ──
old_data = [
    ("Trimodal (Baseline)", "Full Trimodal (v2_exp13)",          0.7096, 0.0407),
    ("Bimodal",             "Expression + Mutation",              0.6816, 0.0397),
    ("Bimodal",             "Covariates + Expression",            0.6803, 0.0367),
    ("Bimodal",             "Covariates + Mutation",              0.6265, 0.0554),
    ("Unimodal",            "Expression Only",                   0.6672, 0.0348),
    ("Unimodal",            "Covariates Only",                    0.6131, 0.0404),
    ("Unimodal",            "Mutation Only",                     0.6025, 0.0277),
    ("Embed. Ablation",     "Trimodal (no PERSISTENCE)",          0.6886, 0.0609),
    ("Embed. Ablation",     "Mutation Only (no tumor chars)",     0.6028, 0.0800),
]

# ── 新 ablation (trimodel_1000gene_msigdb / c5all_cos_v14) ──
# Baseline: c5all_cos_v2  → mean 0.7169  std 0.0289
# Full Trimodal v14       → mean 0.7308  std 0.0302
# bimodal_expr_clin       → mean 0.6836  std 0.0396
# bimodal_mut_clin        → mean 0.6438  std 0.0197
# bimodal_mut_expr        → mean 0.6855  std 0.0540
# unimodal_clin           → mean 0.6419  std 0.0240
# unimodal_expr           → mean 0.7139  std 0.0276
# unimodal_mut            → mean 0.6264  std 0.0759
# no_persistence          → mean 0.7299  std 0.0406
new_data = [
    ("Trimodal (Baseline)", "Full Trimodal (c5all_cos_v2)",       0.7169, 0.0289),
    ("Trimodal (Best)",     "Full Trimodal (c5all_cos_v14)",      0.7308, 0.0302),
    ("Bimodal",             "Expression + Clinical",               0.6836, 0.0396),
    ("Bimodal",             "Mutation + Clinical",                 0.6438, 0.0197),
    ("Bimodal",             "Expression + Mutation",               0.6855, 0.0540),
    ("Unimodal",            "Expression Only",                     0.7139, 0.0276),
    ("Unimodal",            "Clinical Only",                       0.6419, 0.0240),
    ("Unimodal",            "Mutation Only",                       0.6264, 0.0759),
    ("Embed. Ablation",     "Trimodal (no PERSISTENCE)",           0.7299, 0.0406),
]

# ── Layout ─────────────────────────────────────────────────────────────────
HEADER_COLOR = "#1a2e4a"
HEADER_TEXT  = "white"
ROW_COLORS   = ["#eaf0f8", "#d6e4f0"]
NEW_BEST_COLOR = "#c8f0c8"   # highlight best new row

COL_LABELS = ["Category", "Model", "Mean C-index", "Std"]
COL_WIDTHS = [0.23, 0.42, 0.20, 0.15]   # must sum to 1.0

ROW_H    = 0.52   # inches per data row
HDR_H    = 0.58   # inches for header
MARGIN_T = 0.55   # top margin
MARGIN_B = 0.40   # bottom margin
GAP      = 0.45   # gap between the two tables (inches)
FIG_W    = 14     # figure width (inches)

n_old = len(old_data)
n_new = len(new_data)
table_h_old = HDR_H + ROW_H * n_old
table_h_new = HDR_H + ROW_H * n_new
max_table_h = max(table_h_old, table_h_new)
fig_h = MARGIN_T + max_table_h + GAP * 0.5 + MARGIN_B + 0.6  # 0.6 for title

fig, ax = plt.subplots(figsize=(FIG_W, fig_h))
ax.axis("off")
ax.set_xlim(0, FIG_W)
ax.set_ylim(0, fig_h)

def draw_cell(ax, x, y, w, h, text, bg, fg="black",
              fontsize=9.5, bold=False):
    rect = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="square,pad=0",
        linewidth=0.5,
        edgecolor="#b0c4de",
        facecolor=bg,
        transform=ax.transData,
        clip_on=False,
    )
    ax.add_patch(rect)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center",
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        color=fg,
        transform=ax.transData,
        clip_on=False,
    )

def draw_table(ax, data, col_labels, col_widths,
               x_left, y_top, table_w,
               best_row_idx=None):
    """Draw a single table; y_top is the top-left corner in data coords."""
    n_cols = len(col_labels)

    # Header
    x = x_left
    y = y_top - HDR_H
    for ci, (label, cw) in enumerate(zip(col_labels, col_widths)):
        draw_cell(ax, x, y, cw * table_w, HDR_H,
                  label, HEADER_COLOR, fg=HEADER_TEXT,
                  fontsize=10, bold=True)
        x += cw * table_w

    # Data rows
    for ri, (cat, model, mean_ci, std) in enumerate(data):
        y -= ROW_H
        bg = NEW_BEST_COLOR if ri == best_row_idx else ROW_COLORS[ri % 2]
        x = x_left
        row_vals = [cat, model, f"{mean_ci:.4f}", f"{std:.4f}"]
        for ci, (val, cw) in enumerate(zip(row_vals, col_widths)):
            bold = (ci == 2)   # bold Mean C-index column
            draw_cell(ax, x, y, cw * table_w, ROW_H,
                      val, bg, bold=bold)
            x += cw * table_w

# ── Figure title ────────────────────────────────────────────────────────────
ax.text(FIG_W / 2, fig_h - 0.28,
        "Ablation Study Comparison",
        ha="center", va="top",
        fontsize=14, fontweight="bold", color=HEADER_COLOR,
        transform=ax.transData)

# ── Sub-titles ───────────────────────────────────────────────────────────────
half_w = (FIG_W - 0.6) / 2   # width of each table area
pad = 0.3                      # left margin

y_top = fig_h - 0.55   # top of tables

ax.text(pad + half_w / 2, y_top,
        "Original (trimodel_self_attn / v2_exp13)",
        ha="center", va="bottom",
        fontsize=10.5, fontstyle="italic", color="#2c5282",
        transform=ax.transData)

ax.text(pad + half_w + 0.6 + half_w / 2, y_top,
        "New (trimodel_1000gene_msigdb / c5all_cos)",
        ha="center", va="bottom",
        fontsize=10.5, fontstyle="italic", color="#276027",
        transform=ax.transData)

# Adjust y_top to just below sub-title text
y_top -= 0.05

draw_table(ax, old_data, COL_LABELS, COL_WIDTHS,
           x_left=pad,
           y_top=y_top,
           table_w=half_w)

draw_table(ax, new_data, COL_LABELS, COL_WIDTHS,
           x_left=pad + half_w + 0.6,
           y_top=y_top,
           table_w=half_w,
           best_row_idx=1)   # highlight c5all_cos_v14 row (best)

# ── Legend for highlight ─────────────────────────────────────────────────────
legend_patch = mpatches.Patch(facecolor=NEW_BEST_COLOR, edgecolor="#b0c4de",
                               label="Best performing experiment (c5all_cos_v14)")
ax.legend(handles=[legend_patch],
          loc="lower right",
          bbox_to_anchor=(FIG_W - 0.2, 0.05),
          bbox_transform=ax.transData,
          fontsize=8.5,
          framealpha=0.8)

out = f"{REPO_ROOT}/LIHC/results/trimodal_reactome_1000g_v1/ablation_comparison.pdf"
plt.savefig(out, bbox_inches="tight", dpi=150)
plt.close()
print(f"Saved: {out}")
