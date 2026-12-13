"""
compare_persistence.py
Compare SHAP importance values with vs without PERSISTENCE embeddings.

Outputs (saved to shap_comparison/):
  A) Modality contribution grouped bar chart (contribution_pct)
  B) Dumbbell charts per modality per feature level, top-15 by |ΔSHAP|
"""

import os
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
import matplotlib.ticker as ticker

# ── Paths ────────────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
WITH_DIR      = os.path.join(BASE, "shap_results",                "aggregated")
WITH_JOINT    = os.path.join(BASE, "shap_results_joint",          "aggregated")
NO_DIR        = os.path.join(BASE, "shap_results_no_persistence", "aggregated")
NO_JOINT      = os.path.join(BASE, "shap_results_no_persistence_joint", "aggregated")
OUT_DIR       = os.path.join(BASE, "shap_comparison")
os.makedirs(OUT_DIR, exist_ok=True)

# ── Colors ───────────────────────────────────────────────────────────────────
C_WITH   = "#2166ac"   # blue  – with PERSISTENCE
C_NO     = "#d6604d"   # red-orange – without PERSISTENCE
C_INC    = "#2166ac"   # line color when persistence increases importance
C_DEC    = "#d6604d"   # line color when persistence decreases importance

TOP_K = 15

# ── Helpers ──────────────────────────────────────────────────────────────────

def clean_feature(name: str) -> str:
    """Strip mut:: / expr:: prefix and replace underscores with spaces."""
    name = re.sub(r'^(mut|expr)::', '', name)
    # Remove leading KEGG ID (e.g. hsa05412_)
    name = re.sub(r'^hsa\d+_', '', name)
    return name.replace('_', ' ')


def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def merge_with_no(with_path: str, no_path: str) -> pd.DataFrame:
    """
    Merge two feature CSVs on 'feature'.
    Returns DataFrame with columns:
        feature, with_abs, no_abs, delta
    sorted descending by delta.
    """
    df_w = load_csv(with_path)[['feature', 'mean_abs_shap']].rename(
        columns={'mean_abs_shap': 'with_abs'})
    df_n = load_csv(no_path)[['feature', 'mean_abs_shap']].rename(
        columns={'mean_abs_shap': 'no_abs'})

    df = pd.merge(df_w, df_n, on='feature', how='outer').fillna(0.0)
    df['delta'] = (df['with_abs'] - df['no_abs']).abs()
    df = df.sort_values('delta', ascending=False).reset_index(drop=True)
    return df


# ── (A) Modality contribution grouped bar ────────────────────────────────────

def plot_modality_contribution_comparison():
    """Horizontal grouped bar chart of modality contribution_pct."""
    df_w = load_csv(os.path.join(WITH_JOINT, "shap_joint_modality_aggregated.csv"))
    df_n = load_csv(os.path.join(NO_JOINT,   "shap_joint_modality_aggregated.csv"))

    # Ensure consistent modality order (all that appear in either)
    all_modalities = pd.concat([df_w['modality'], df_n['modality']]).unique().tolist()
    # Standard order
    order = ['Mutation', 'Expression', 'Clinical']
    modalities = [m for m in order if m in all_modalities]
    # Append any unexpected modalities
    for m in all_modalities:
        if m not in modalities:
            modalities.append(m)

    w_pct = {row['modality']: row['contribution_pct'] for _, row in df_w.iterrows()}
    n_pct = {row['modality']: row['contribution_pct'] for _, row in df_n.iterrows()}

    with_vals = [w_pct.get(m, 0.0) for m in modalities]
    no_vals   = [n_pct.get(m, 0.0) for m in modalities]

    n = len(modalities)
    y = np.arange(n)
    bar_h = 0.35

    fig, ax = plt.subplots(figsize=(7, max(3, n * 1.0)))

    bars_w = ax.barh(y + bar_h / 2, with_vals, bar_h,
                     color=C_WITH, label='With persistent mutation', zorder=3)
    bars_n = ax.barh(y - bar_h / 2, no_vals,   bar_h,
                     color=C_NO,   label='Without persistent mutation', zorder=3)

    # Value labels
    for bar in bars_w:
        w = bar.get_width()
        ax.text(w + 0.5, bar.get_y() + bar.get_height() / 2,
                f'{w:.1f}%', va='center', ha='left', fontsize=8)
    for bar in bars_n:
        w = bar.get_width()
        ax.text(w + 0.5, bar.get_y() + bar.get_height() / 2,
                f'{w:.1f}%', va='center', ha='left', fontsize=8)

    ax.set_yticks(y)
    ax.set_yticklabels(modalities, fontsize=10)
    ax.set_xlabel('Contribution (%)', fontsize=10)
    ax.set_xlim(0, max(max(with_vals), max(no_vals)) * 1.25 + 5)
    ax.grid(axis='x', linestyle='--', alpha=0.5, zorder=0)
    ax.spines[['top', 'right']].set_visible(False)

    legend_with = mpatches.Patch(color=C_WITH, label='With persistent mutation')
    legend_no   = mpatches.Patch(color=C_NO,   label='Without persistent mutation')
    ax.legend(handles=[legend_with, legend_no], loc='lower right', fontsize=9)

    plt.tight_layout()
    out = os.path.join(OUT_DIR, "modality_contribution_comparison.pdf")
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved: {out}")


# ── (B) Dumbbell chart ────────────────────────────────────────────────────────

def plot_dumbbell(with_path: str, no_path: str,
                  title_label: str, out_name: str,
                  top_k: int = TOP_K):
    """
    Dumbbell chart comparing mean |SHAP| with vs without PERSISTENCE.
    Features are sorted by |delta| descending, top_k shown.
    Blue filled circle = with PERSISTENCE
    Orange diamond     = without PERSISTENCE
    Connecting line    = blue if PERSISTENCE increases, orange if decreases
    """
    df = merge_with_no(with_path, no_path).head(top_k)

    # Reverse for top-to-bottom display (highest delta at top)
    df = df.iloc[::-1].reset_index(drop=True)

    labels = [clean_feature(f) for f in df['feature']]
    with_vals = df['with_abs'].values
    no_vals   = df['no_abs'].values

    fig_h = max(4, top_k * 0.45 + 1.5)
    fig, ax = plt.subplots(figsize=(8, fig_h))

    y = np.arange(len(df))

    # Draw connecting lines
    for i in range(len(df)):
        color = C_INC if with_vals[i] >= no_vals[i] else C_DEC
        ax.plot([no_vals[i], with_vals[i]], [y[i], y[i]],
                color=color, lw=1.5, zorder=1)

    # Draw markers
    ax.scatter(with_vals, y, color=C_WITH, s=60, zorder=3,
               marker='o', label='With persistent mutation')
    ax.scatter(no_vals,   y, color=C_NO,   s=60, zorder=3,
               marker='D', label='Without persistent mutation')

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%.1e'))
    ax.set_xlabel('Mean |SHAP value|', fontsize=10)
    ax.grid(axis='x', linestyle='--', alpha=0.4, zorder=0)
    ax.spines[['top', 'right']].set_visible(False)

    # Legend
    h_with = mlines.Line2D([], [], color=C_WITH, marker='o', linestyle='None',
                            markersize=7, label='With persistent mutation')
    h_no   = mlines.Line2D([], [], color=C_NO,   marker='D', linestyle='None',
                            markersize=7, label='Without persistent mutation')
    h_inc  = mlines.Line2D([], [], color=C_INC, lw=1.5, label='Persistent mutation increases')
    h_dec  = mlines.Line2D([], [], color=C_DEC, lw=1.5, label='Persistent mutation decreases')
    ax.legend(handles=[h_with, h_no, h_inc, h_dec],
              loc='lower right', fontsize=8, framealpha=0.8)

    plt.tight_layout()
    out = os.path.join(OUT_DIR, out_name)
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved: {out}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=== Generating persistence comparison charts ===\n")

    # (A) Modality contribution
    print("(A) Modality contribution grouped bar...")
    plot_modality_contribution_comparison()

    # (B) Dumbbell charts
    comparisons = [
        # (with_csv, no_csv, label, out_name)
        (
            os.path.join(WITH_DIR,   "shap_mut_gene_aggregated.csv"),
            os.path.join(NO_DIR,     "shap_mut_gene_aggregated.csv"),
            "Mutation – Gene Level",
            "dumbbell_mut_gene.pdf",
        ),
        (
            os.path.join(WITH_JOINT, "shap_joint_mut_pathway_aggregated.csv"),
            os.path.join(NO_JOINT,   "shap_joint_mut_pathway_aggregated.csv"),
            "Mutation – Pathway Level",
            "dumbbell_mut_pathway.pdf",
        ),
        (
            os.path.join(WITH_DIR,   "shap_expr_gene_aggregated.csv"),
            os.path.join(NO_DIR,     "shap_expr_gene_aggregated.csv"),
            "Expression – Gene Level",
            "dumbbell_expr_gene.pdf",
        ),
        (
            os.path.join(WITH_JOINT, "shap_joint_expr_pathway_aggregated.csv"),
            os.path.join(NO_JOINT,   "shap_joint_expr_pathway_aggregated.csv"),
            "Expression – Pathway Level",
            "dumbbell_expr_pathway.pdf",
        ),
        (
            os.path.join(WITH_JOINT, "shap_joint_clin_aggregated.csv"),
            os.path.join(NO_JOINT,   "shap_joint_clin_aggregated.csv"),
            "Clinical Features",
            "dumbbell_clin.pdf",
        ),
    ]

    for with_p, no_p, label, out_name in comparisons:
        if not os.path.exists(with_p):
            print(f"  SKIP (missing): {with_p}")
            continue
        if not os.path.exists(no_p):
            print(f"  SKIP (missing): {no_p}")
            continue
        print(f"(B) Dumbbell: {label} ...")
        plot_dumbbell(with_p, no_p, label, out_name)

    print("\nDone. All outputs in:", OUT_DIR)


if __name__ == "__main__":
    main()
