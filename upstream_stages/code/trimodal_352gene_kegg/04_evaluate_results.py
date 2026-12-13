# -*- coding: utf-8 -*-
"""
04_evaluate_results.py
=======================
讀取 03_train_pathway_trimodal.py 產生的結果 JSON，
輸出完整評估報告與視覺化圖表。

輸出圖表（儲存於 results_dir/figures/）：
  1. {exp}_cv_summary.pdf       — 5-Fold C-index 長條圖（含 bootstrap CI）
  2. {exp}_cindex_curves.pdf    — Train / Val C-index 曲線
  3. {exp}_loss_curves.pdf      — Train / Val Loss 曲線（EMA）
  4. {exp}_gate_stats.pdf       — 三模態 Sigmoid Gate 活化程度

終端機輸出：
  - 各 fold 彙總表（C-index / Best Epoch / Gate stats）
  - Bootstrap 95% 信賴區間
  - 與常見基準模型的比較

執行方式：
    python 04_evaluate_results.py \\
        --results_dir results/trimodal_v1 \\
        --experiment  trimodal_v1

    # 含 bootstrap CI
    python 04_evaluate_results.py \\
        --results_dir results/trimodal_v1 \\
        --experiment  trimodal_v1 \\
        --bootstrap   1000
"""

import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


# ============================================================
# Utilities
# ============================================================

def smooth_ema(values: list, alpha: float = 0.1) -> list:
    if not values:
        return values
    s = [values[0]]
    for v in values[1:]:
        s.append(alpha * v + (1.0 - alpha) * s[-1])
    return s


def bootstrap_ci(values: list, n_boot: int = 1000, ci: float = 0.95):
    arr  = np.array(values, dtype=float)
    boot = np.array([
        np.mean(np.random.choice(arr, size=len(arr), replace=True))
        for _ in range(n_boot)
    ])
    alpha = 1.0 - ci
    lo    = float(np.percentile(boot, 100 * alpha / 2))
    hi    = float(np.percentile(boot, 100 * (1 - alpha / 2)))
    return float(arr.mean()), lo, hi


def load_results(results_dir: str, experiment: str) -> dict:
    path = os.path.join(results_dir, 'logs', f'{experiment}_results.json')
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"找不到結果 JSON: {path}\n請先執行 03_train_pathway_trimodal.py")
    with open(path) as f:
        return json.load(f)


# ============================================================
# Plot 1: CV Summary Bar Chart
# ============================================================

def plot_cv_summary(fold_results, summary, results_dir, exp_name, n_bootstrap=0):
    folds    = [r['fold']         for r in fold_results]
    c_values = [r['best_c_index'] for r in fold_results]
    mean_ci  = summary['mean_c_index']
    std_ci   = summary['std_c_index']

    fig, ax = plt.subplots(figsize=(8, 5))
    colors  = plt.cm.Blues(np.linspace(0.4, 0.85, len(folds)))
    bars    = ax.bar([f'Fold {f}' for f in folds], c_values,
                     color=colors, edgecolor='black', linewidth=0.8, alpha=0.88)
    for bar, val in zip(bars, c_values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f'{val:.4f}', ha='center', va='bottom', fontsize=10)

    ax.axhline(mean_ci, color='crimson', ls='--', lw=2,
               label=f'Mean={mean_ci:.4f}±{std_ci:.4f}')

    if n_bootstrap > 0:
        np.random.seed(0)
        _, lo, hi = bootstrap_ci(c_values, n_boot=n_bootstrap)
        ax.axhspan(lo, hi, alpha=0.12, color='crimson',
                   label=f'Bootstrap 95% CI [{lo:.4f}, {hi:.4f}]')

    ax.set_ylabel('Validation C-Index', fontsize=12)
    ax.set_ylim(max(0.0, min(c_values) - 0.10), min(1.0, max(c_values) + 0.08))
    ax.legend(fontsize=10); ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    path = os.path.join(results_dir, 'figures', f'{exp_name}_cv_summary.pdf')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  ✓ CV Summary:     {path}")


# ============================================================
# Plot 2: C-index Curves
# ============================================================

def plot_cindex_curves(fold_results, results_dir, exp_name):
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Compute shared y-axis range across both train and val c-index
    all_ci = []
    for r in fold_results:
        all_ci.extend(smooth_ema(r['history']['train_cindexes']))
        all_ci.extend(r['history']['val_cindexes'])
    ci_pad = (max(all_ci) - min(all_ci)) * 0.05
    shared_ylim = (max(0.0, min(all_ci) - ci_pad), min(1.0, max(all_ci) + ci_pad))

    for ax, key, title in [
        (axes[0], 'train_cindexes', 'Training C-Index'),
        (axes[1], 'val_cindexes',   'Validation C-Index'),
    ]:
        best_list = []
        for i, r in enumerate(fold_results):
            ci_raw = r['history'][key]
            ci = smooth_ema(ci_raw) if key == 'train_cindexes' else ci_raw
            ep = range(1, len(ci) + 1)
            bv = max(ci); be = ci.index(bv) + 1
            ax.plot(ep, ci, color=colors[i], lw=1.8, alpha=0.85,
                    label=f"Fold {r['fold']} (best={r['best_c_index']:.4f}@{r['best_epoch']})"
                    if 'val' in key else f"Fold {r['fold']} (max={bv:.4f}@{be})")
            ax.plot(r['best_epoch'] if 'val' in key else be,
                    r['best_c_index'] if 'val' in key else bv,
                    marker='*', ms=12, color=colors[i], mec='black', mew=0.5)
            best_list.append(r['best_c_index'])

        if 'val' in key:
            ax.text(0.05, 0.97,
                    f'Mean±Std: {np.mean(best_list):.4f}±{np.std(best_list):.4f}',
                    transform=ax.transAxes, fontsize=11, va='top', fontweight='bold',
                    bbox=dict(boxstyle='round', fc='wheat', alpha=0.88))
        ax.set_ylim(*shared_ylim)
        ax.set_xlabel('Epoch'); ax.set_ylabel('C-Index')
        ax.legend(fontsize=9); ax.grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(results_dir, 'figures', f'{exp_name}_cindex_curves.pdf')
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  ✓ C-Index Curves: {path}")


# ============================================================
# Plot 3: Loss Curves
# ============================================================

def plot_loss_curves(fold_results, results_dir, exp_name):
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Compute shared y-axis range across both train and val losses
    all_loss_vals = []
    for r in fold_results:
        all_loss_vals.extend(smooth_ema(r['history']['train_losses']))
        all_loss_vals.extend(smooth_ema(r['history']['val_losses']))
    loss_rng = max(all_loss_vals) - min(all_loss_vals)
    loss_pad = max(loss_rng * 0.03, 0.005)
    shared_loss_ylim = (min(all_loss_vals) - loss_pad, max(all_loss_vals) + loss_pad)

    for ax, key, title in [
        (axes[0], 'train_losses', 'Training Loss'),
        (axes[1], 'val_losses',   'Validation Loss'),
    ]:
        for i, r in enumerate(fold_results):
            sm = smooth_ema(r['history'][key])
            ax.plot(range(1, len(sm)+1), sm, color=colors[i], lw=2.2,
                    alpha=0.85, label=f"Fold {r['fold']}")
        ax.set_ylim(*shared_loss_ylim)
        ax.set_xlabel('Epoch'); ax.set_ylabel('Cox PH Loss')
        ax.legend(fontsize=9); ax.grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(results_dir, 'figures', f'{exp_name}_loss_curves.pdf')
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Loss Curves:    {path}")


# ============================================================
# Plot 4: Gate Stats（3 modalities）
# ============================================================

def plot_gate_stats(fold_results, results_dir, exp_name):
    folds   = [r['fold'] for r in fold_results]
    labels  = ['Mutation', 'Expression', 'Clinical']
    m_keys  = ['attn_mut',     'attn_expr',     'attn_clin']
    s_keys  = ['attn_mut_std', 'attn_expr_std', 'attn_clin_std']
    colors  = ['#4C72B0', '#55A868', '#DD8452']

    x, w = np.arange(len(folds)), 0.25
    fig, ax = plt.subplots(figsize=(11, 5))

    for j, (lbl, mk, sk, col) in enumerate(zip(labels, m_keys, s_keys, colors)):
        means  = [r['gate_stats'][mk] for r in fold_results]
        stds   = [r['gate_stats'][sk] for r in fold_results]
        offset = (j - 1) * w
        ax.bar(x + offset, means, w, yerr=stds, capsize=4,
               label=f'{lbl} (avg={np.mean(means):.3f})',
               color=col, alpha=0.85, error_kw=dict(elinewidth=1.5))
        ax.axhline(np.mean(means), color=col, ls='--', lw=1.2, alpha=0.6)

    # 主導 modality 標記
    avg_m = np.mean([r['gate_stats']['attn_mut']  for r in fold_results])
    avg_e = np.mean([r['gate_stats']['attn_expr'] for r in fold_results])
    avg_c = np.mean([r['gate_stats']['attn_clin'] for r in fold_results])
    dominant = ['Mutation', 'Expression', 'Clinical'][[avg_m, avg_e, avg_c].index(
        max(avg_m, avg_e, avg_c))]
    ax.text(0.98, 0.97, f'Dominant: {dominant}',
            transform=ax.transAxes, fontsize=10, ha='right', va='top', style='italic',
            bbox=dict(boxstyle='round', fc='lightyellow', alpha=0.88))

    ax.set_xticks(x)
    ax.set_xticklabels([f'Fold {f}' for f in folds])
    ax.set_ylabel('Mean Sigmoid Gate Activation', fontsize=11)
    ax.set_ylim(0, 1.0)
    ax.legend(fontsize=9); ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    path = os.path.join(results_dir, 'figures', f'{exp_name}_gate_stats.pdf')
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Gate Stats:     {path}")


# ============================================================
# Terminal Report
# ============================================================

def print_report(results: dict, n_bootstrap: int = 0):
    exp     = results['experiment']
    summary = results['summary']
    folds   = results['fold_results']
    c_vals  = [r['best_c_index'] for r in folds]

    print("\n" + "=" * 70)
    print(f"  Evaluation Report: {exp}")
    print("=" * 70)
    print(f"\n  Dataset  : {results.get('n_samples','?')} samples, "
          f"{results.get('n_events','?')} events")
    print(f"  Modality : Mutation ({results.get('n_genes','?')} genes × "
          f"{results.get('emb_dim','?')} dim) + "
          f"Expression ({results.get('n_expr_genes','?')} genes) + Clinical")
    print(f"  Pathways : {results.get('n_pathways','?')} (KEGG, min_mut=3)")
    print(f"  Fusion   : {results.get('fusion_type','?')}")
    print(f"\n  Clinical Features:")
    print(f"    Categorical: {results.get('cat_features','?')}")
    print(f"    Numerical  : {results.get('num_features','?')}")

    # Per-fold table
    print(f"\n  {'Fold':>5}  {'C-index':>9}  {'Best Ep':>8}  "
          f"{'Mut Gate':>10}  {'Expr Gate':>10}  {'Clin Gate':>10}")
    print("  " + "-" * 65)
    for r in folds:
        gs = r['gate_stats']
        print(f"  {r['fold']:>5}  {r['best_c_index']:>9.4f}  "
              f"{r['best_epoch']:>8}  "
              f"{gs['attn_mut']:>7.3f}±{gs['attn_mut_std']:.2f}  "
              f"{gs['attn_expr']:>7.3f}±{gs['attn_expr_std']:.2f}  "
              f"{gs['attn_clin']:>7.3f}±{gs['attn_clin_std']:.2f}")
    print("  " + "-" * 65)
    print(f"  {'Mean':>5}  {summary['mean_c_index']:>9.4f}  "
          f"{'':>8}  "
          f"{summary.get('avg_attn_mut',0):>10.3f}  "
          f"{summary.get('avg_attn_expr',0):>10.3f}  "
          f"{summary.get('avg_attn_clin',0):>10.3f}")
    print(f"  {'Std':>5}  {summary['std_c_index']:>9.4f}")

    # Bootstrap CI
    if n_bootstrap > 0:
        np.random.seed(0)
        mean_b, lo, hi = bootstrap_ci(c_vals, n_boot=n_bootstrap)
        print(f"\n  Bootstrap 95% CI ({n_bootstrap} iters):"
              f"  {mean_b:.4f}  [{lo:.4f}, {hi:.4f}]")

    # Baselines
    mean_ci = summary['mean_c_index']
    baselines = {
        'Random (0.50)'                   : 0.500,
        'Cox-Clinical only (est.)'        : 0.620,
        'Bimodal Mut+Clin (target)'       : 0.650,
        'TCGA-LIHC reported range (upper)': 0.720,
    }
    print(f"\n  Baseline Comparison:")
    print(f"  {'Model / Baseline':<42} {'C-index':>8}  {'vs Ours':>10}")
    print("  " + "-" * 65)
    print(f"  {f'This model ({exp})':<42} {mean_ci:>8.4f}  {'—':>10}")
    for name, val in baselines.items():
        diff = mean_ci - val
        print(f"  {name:<42} {val:>8.4f}  {diff:>+10.4f}")

    # Dominant modality
    avg_m = summary.get('avg_attn_mut',  0)
    avg_e = summary.get('avg_attn_expr', 0)
    avg_c = summary.get('avg_attn_clin', 0)
    dom   = ['Mutation', 'Expression', 'Clinical'][[avg_m, avg_e, avg_c].index(
        max(avg_m, avg_e, avg_c))]
    print(f"\n  Dominant Modality: {dom}")
    print(f"  (Mut={avg_m:.3f}  Expr={avg_e:.3f}  Clin={avg_c:.3f})")
    print("=" * 70)


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='Evaluate Trimodal Cox Results')
    parser.add_argument('--results_dir', type=str, required=True)
    parser.add_argument('--experiment',  type=str, required=True)
    parser.add_argument('--bootstrap',   type=int, default=0,
                        help='Bootstrap 迭代次數（0=跳過，建議 1000）')
    args = parser.parse_args()

    print(f"\n載入: {args.results_dir}/logs/{args.experiment}_results.json")
    results      = load_results(args.results_dir, args.experiment)
    fold_results = results['fold_results']
    summary      = results['summary']

    print_report(results, n_bootstrap=args.bootstrap)

    print(f"\n產生圖表...")
    os.makedirs(os.path.join(args.results_dir, 'figures'), exist_ok=True)
    plot_cv_summary   (fold_results, summary, args.results_dir, args.experiment,
                       n_bootstrap=args.bootstrap)
    plot_cindex_curves(fold_results, args.results_dir, args.experiment)
    plot_loss_curves  (fold_results, args.results_dir, args.experiment)
    plot_gate_stats   (fold_results, args.results_dir, args.experiment)

    print(f"\n✓ 全部圖表儲存於: {args.results_dir}/figures/")


if __name__ == '__main__':
    main()

