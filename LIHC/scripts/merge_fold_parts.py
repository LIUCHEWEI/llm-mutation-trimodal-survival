# -*- coding: utf-8 -*-
"""
merge_fold_parts.py
===================
把 ablation_train_unimodal.py 在 --fold_subset 模式下產生的多個 part JSON
（每張 GPU 一份）合併成標準的 {exp_name}_results.json，並重畫 summary 圖。

用法：
  python merge_fold_parts.py \
      --results_dir LIHC/results/unimodal_mut_sa_gated_do0.0 \
      --experiment  sa_gated_do0.0 \
      --modality    mut

合併邏輯：讀 logs/{exp_name}_part_*.json → 串接 fold_results（依 fold 排序）→
補平凡 gate_stats（單模態）→ 算 summary → 存 {exp_name}_results.json →
呼叫 plot_summary 出 C-index/loss summary 圖。
"""

import argparse
import glob
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from ablation_train_unimodal import plot_summary  # noqa: E402


_GATE_MAP = {
    'mut':  (1.0, 0.0, 0.0),
    'expr': (0.0, 1.0, 0.0),
    'clin': (0.0, 0.0, 1.0),
}


def main():
    ap = argparse.ArgumentParser(description='Merge dual-GPU fold-subset part JSONs')
    ap.add_argument('--results_dir', type=str, required=True)
    ap.add_argument('--experiment',  type=str, required=True)
    ap.add_argument('--modality',    type=str, default='mut',
                    choices=['mut', 'expr', 'clin'])
    ap.add_argument('--folds', type=int, default=5,
                    help='預期 fold 總數，用來檢查是否齊全')
    args = ap.parse_args()

    results_dir = (os.path.join(_HERE, '..', '..', args.results_dir)
                   if not os.path.isabs(args.results_dir) else args.results_dir)
    exp_name = f'{args.experiment}_unimodal_{args.modality}'
    logs_dir = os.path.join(results_dir, 'logs')

    part_glob = os.path.join(logs_dir, f'{exp_name}_part_*.json')
    part_files = sorted(glob.glob(part_glob))
    if not part_files:
        sys.exit(f'[merge] 找不到 part 檔: {part_glob}')

    print(f'[merge] 找到 {len(part_files)} 份 part 檔:')
    fold_results = []
    n_pathways = None
    mut_aggregation = None
    for pf in part_files:
        d = json.load(open(pf))
        n_pathways = d.get('n_pathways', n_pathways)
        mut_aggregation = d.get('mut_aggregation', mut_aggregation)
        folds_here = [r['fold'] for r in d['fold_results']]
        print(f'    {os.path.basename(pf)}  folds={folds_here}')
        fold_results.extend(d['fold_results'])

    # 依 fold 排序 + 檢查重複/缺漏
    fold_results.sort(key=lambda r: r['fold'])
    seen = [r['fold'] for r in fold_results]
    if len(seen) != len(set(seen)):
        sys.exit(f'[merge] fold 重複: {seen}')
    if len(seen) != args.folds:
        print(f'[merge] ⚠ 警告: 收到 {len(seen)} folds (預期 {args.folds}): {seen}')

    # 補平凡 gate_stats（讓 04_evaluate_results.py 能吃）
    gm, ge, gc = _GATE_MAP[args.modality]
    for r in fold_results:
        r['gate_stats'] = {
            'attn_mut':  gm, 'attn_mut_std':  0.0,
            'attn_expr': ge, 'attn_expr_std': 0.0,
            'attn_clin': gc, 'attn_clin_std': 0.0,
        }

    bests = [r['best_c_index'] for r in fold_results]
    save_obj = {
        'experiment':      exp_name,
        'modality':        args.modality,
        'fusion_type':     f'unimodal-{args.modality}',
        'mut_aggregation': mut_aggregation,
        'n_pathways':      n_pathways,
        'fold_results':    fold_results,
        'summary': {
            'mean_c_index':  float(np.mean(bests)),
            'std_c_index':   float(np.std(bests)),
            'avg_attn_mut':  gm,
            'avg_attn_expr': ge,
            'avg_attn_clin': gc,
        },
    }
    out_path = os.path.join(logs_dir, f'{exp_name}_results.json')
    with open(out_path, 'w') as f:
        json.dump(save_obj, f, indent=2, default=str)
    print(f'\n[merge] 合併結果: {out_path}')

    print(f'\n  === {args.modality.upper()} UNIMODAL (merged) SUMMARY ===')
    for r in fold_results:
        print(f'    Fold {r["fold"]}: {r["best_c_index"]:.4f}  (epoch {r["best_epoch"]})')
    print(f'  Mean C-index: {np.mean(bests):.4f} +- {np.std(bests):.4f}')

    plot_summary(fold_results, args.modality, results_dir, exp_name)


if __name__ == '__main__':
    main()
