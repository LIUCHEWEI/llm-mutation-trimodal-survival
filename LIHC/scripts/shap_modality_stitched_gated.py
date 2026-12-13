#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
shap_modality_stitched_gated.py
===========================================================================
方案 (B-gated) 的 modality-level SHAP。

與 shap_modality_stitched.py 完全相同的歸因方法，差別只在 fusion head
改為 StitchedGatedFusionModel（Ilse Gated Attention），
可直接和 stitched_B（cross-attn）與端到端 baseline 做三向比較。

用法：
    PY=python
    $PY LIHC/scripts/shap_modality_stitched_gated.py \\
        --results_dir LIHC/results/stitched_gated_do0ln_c5all \\
        --exp_name    stitched_gated_do0ln_c5all_stitched_gated \\
        --gpu 2
"""
import os
import sys
import argparse
import importlib.util
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import ablation_train_unimodal as U
import shap_modality_cross_attn as S


def _load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


_STITCH     = _load_module(os.path.join(_HERE, "03_train_stitched_fusion.py"),
                           "stitched_train_mod")
_STITCH_GAT = _load_module(os.path.join(_HERE, "03_train_stitched_gated_fusion.py"),
                            "stitched_gated_train_mod")


class StitchedGatedSHAPShim(nn.Module):
    """暴露 compute_representations / ModalityLevelWrapper 需要的 6 個屬性。"""

    def __init__(self, mut_enc, expr_enc, clin_enc, stitched_gated):
        super().__init__()
        self.mut_encoder  = mut_enc
        self.expr_encoder = expr_enc
        self.clin_encoder = clin_enc
        self.mut_norm  = stitched_gated.mut_norm
        self.fusion    = stitched_gated.fusion
        self.risk_head = stitched_gated.risk_head


def main():
    warnings.filterwarnings("ignore")
    p = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter,
                                description=__doc__)
    p.add_argument("--data", default="LIHC/data/LIHC_mutation_clinical_1000genes.csv")
    p.add_argument("--expression",
                   default="LIHC/data/TCGA-LIHC_filtered_1000genes_intersection.csv")
    p.add_argument("--npz", default="LIHC/data/gene_embeddings_1000genes.npz")
    p.add_argument("--gmt", default="pathway_db/msigdb/c5.all.v2026.1.Hs.symbols.gmt")
    p.add_argument("--min_mut_genes", type=int, default=15)
    p.add_argument("--results_dir", required=True)
    p.add_argument("--exp_name", required=True,
                   help="stitched_gated checkpoint 前綴（含 _stitched_gated）")
    p.add_argument("--output_dir", default=None)
    # 單模態 encoder checkpoint 模板
    p.add_argument("--mut_ckpt_tmpl", default=(
        "LIHC/results/sa_gated_dropout_tuning/do0.0_ln/models/"
        "sa_gated_do0.0_ln_unimodal_mut_mut_fold{fold}.pt"))
    p.add_argument("--expr_ckpt_tmpl", default=(
        "LIHC/results/c5all_cos_v14/ablation/models/"
        "c5all_cos_v14_unimodal_expr_expr_fold{fold}.pt"))
    p.add_argument("--clin_ckpt_tmpl", default=(
        "LIHC/results/c5all_cos_v14/ablation/models/"
        "c5all_cos_v14_unimodal_clin_clin_fold{fold}.pt"))
    # encoder config
    p.add_argument("--mut_aggregation", default="sa_gated")
    p.add_argument("--mut_hidden", type=int, default=64)
    p.add_argument("--agg_proj_dim", type=int, default=64)
    p.add_argument("--agg_n_heads", type=int, default=4)
    p.add_argument("--expr_hidden", type=int, default=128)
    p.add_argument("--clin_hidden", type=int, default=64)
    p.add_argument("--enc_n_heads", type=int, default=4)
    p.add_argument("--uncovered_hidden", type=int, default=64)
    p.add_argument("--gene_proj_hidden", type=int, default=256)
    p.add_argument("--fusion_dim", type=int, default=128)
    p.add_argument("--attn_hidden", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.35)
    p.add_argument("--n_folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n_background", type=int, default=50)
    p.add_argument("--enc_batch", type=int, default=4)
    p.add_argument("--gpu", type=int, default=0)
    args = p.parse_args()

    def abspath(rel):
        return os.path.join(_HERE, "..", "..", rel) if not os.path.isabs(rel) else rel

    results_dir = abspath(args.results_dir)
    if args.output_dir is None:
        args.output_dir = os.path.join(results_dir, "shap_modality")
    os.makedirs(args.output_dir, exist_ok=True)

    device = (torch.device(f"cuda:{args.gpu}")
              if torch.cuda.is_available() and args.gpu >= 0 else torch.device("cpu"))
    print("=" * 70)
    print(f"  Stitched Gated modality SHAP  |  {args.exp_name}")
    print(f"  device={device}  background={args.n_background}  folds={args.n_folds}")
    print("=" * 70)

    # ── 資料 ────────────────────────────────────────────────────────────
    df = pd.read_csv(abspath(args.data))
    df = U.three_way_intersect(df, abspath(args.expression))
    pids = df["Patient ID"].astype(str).tolist()
    event_times = df["OS_time"].values.astype(np.float32)
    event_flags = df["OS_event"].values.astype(np.float32)
    mappings, cat_cardinals = U.build_cat_mappings(df, U.CAT_COLS)
    cat_arr = U.encode_categorical(df, mappings, U.CAT_COLS)
    num_arr = df[U.NUM_COLS].fillna(0).values.astype(np.float32)
    gene_arr, emb_dim = U.load_embeddings_from_npz(abspath(args.npz), pids)
    expr_arr, expr_genes = U.load_expression(abspath(args.expression), pids)
    masks, _ = U.build_pathway_masks(abspath(args.gmt), U.GENE_LIST, expr_genes,
                                     min_mut_genes=args.min_mut_genes)

    enc_cfg = {
        "mut": dict(fusion_dim=args.fusion_dim, dropout=0.0, n_heads=args.enc_n_heads,
                    hidden_dim=args.mut_hidden, gene_proj_hidden=args.gene_proj_hidden,
                    uncovered_hidden=args.uncovered_hidden, normalize_pathway=True,
                    mut_aggregation=args.mut_aggregation, agg_proj_dim=args.agg_proj_dim,
                    agg_n_heads=args.agg_n_heads, agg_pool_layernorm=True),
        "expr": dict(fusion_dim=args.fusion_dim, dropout=0.45, n_heads=args.enc_n_heads,
                     hidden_dim=args.expr_hidden, uncovered_hidden=args.uncovered_hidden,
                     normalize_pathway=True),
        "clin": dict(fusion_dim=args.fusion_dim, dropout=0.45, n_heads=args.enc_n_heads,
                     hidden_dim=args.clin_hidden),
    }

    strat = (event_flags * 2 + (event_times > np.median(event_times))).astype(int)
    skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    folds = list(skf.split(np.zeros(len(df)), strat))

    all_shap_agg = []
    for fold_idx, (tr_idx, te_idx) in enumerate(folds, 1):
        print(f"\n{'='*70}\nFold {fold_idx}/{args.n_folds}  train={len(tr_idx)} test={len(te_idx)}")
        fold_out = os.path.join(args.output_dir, f"fold_{fold_idx}")
        os.makedirs(fold_out, exist_ok=True)

        # 前處理（與訓練腳本逐字一致）
        tr_expr_raw, te_expr_raw = expr_arr[tr_idx], expr_arr[te_idx]
        col_mean = np.nanmean(tr_expr_raw, axis=0)
        col_mean = np.where(np.isnan(col_mean), 0.0, col_mean)
        tr_expr_raw = np.where(np.isnan(tr_expr_raw), col_mean, tr_expr_raw)
        te_expr_raw = np.where(np.isnan(te_expr_raw), col_mean, te_expr_raw)
        tr_expr = U.foldwise_standardize(tr_expr_raw, tr_expr_raw)
        te_expr = U.foldwise_standardize(tr_expr_raw, te_expr_raw)
        tr_num = U.foldwise_standardize(num_arr[tr_idx], num_arr[tr_idx])
        te_num = U.foldwise_standardize(num_arr[tr_idx], num_arr[te_idx])

        # frozen encoders（fold_k）
        encs = {}
        for mod, tmpl in [("mut", args.mut_ckpt_tmpl), ("expr", args.expr_ckpt_tmpl),
                          ("clin", args.clin_ckpt_tmpl)]:
            ckpt = abspath(tmpl.format(fold=fold_idx))
            encs[mod] = _STITCH.load_frozen_encoder(
                mod, ckpt, emb_dim=emb_dim, masks=masks, cat_cardinals=cat_cardinals,
                device=device, enc_cfg=enc_cfg[mod])

        # 訓好的 stitched gated fusion（fold_k）
        stitched_gated = _STITCH_GAT.StitchedGatedFusionModel(
            fusion_dim=args.fusion_dim, attn_hidden=args.attn_hidden,
            dropout=args.dropout).to(device)
        sg_ckpt = os.path.join(results_dir, "models",
                               f"{args.exp_name}_fold{fold_idx}.pt")
        stitched_gated.load_state_dict(
            torch.load(sg_ckpt, map_location="cpu", weights_only=False), strict=True)
        stitched_gated.eval()

        model = StitchedGatedSHAPShim(
            encs["mut"], encs["expr"], encs["clin"], stitched_gated).to(device)

        def to_t(a, dt=torch.float32):
            return torch.tensor(a, dtype=dt)

        tr_gene, te_gene = to_t(gene_arr[tr_idx]), to_t(gene_arr[te_idx])
        tr_cat = to_t(cat_arr[tr_idx], torch.long)
        te_cat = to_t(cat_arr[te_idx], torch.long)

        print("  Computing representations (train/test)...")
        tr_reps = S.compute_representations(model, tr_gene, to_t(tr_expr), tr_cat,
                                            to_t(tr_num), device, batch_size=args.enc_batch)
        te_reps = S.compute_representations(model, te_gene, to_t(te_expr), te_cat,
                                            to_t(te_num), device, batch_size=args.enc_batch)

        tr_modal = torch.cat([tr_reps["z_mut"], tr_reps["z_expr"], tr_reps["z_clin"]], dim=1)
        te_modal = torch.cat([te_reps["z_mut"], te_reps["z_expr"], te_reps["z_clin"]], dim=1)

        print(f"  Running SHAP DeepExplainer (n_background={args.n_background})...")
        wrapper = S.ModalityLevelWrapper(model, args.fusion_dim)
        sv_raw, _ = S.run_shap(wrapper, te_modal, tr_modal,
                               n_background=args.n_background, device=device)

        d = args.fusion_dim
        sv_agg = np.stack([sv_raw[:, :d].sum(1), sv_raw[:, d:2 * d].sum(1),
                           sv_raw[:, 2 * d:].sum(1)], axis=1)
        all_shap_agg.append(sv_agg)

        test_pids = [pids[i] for i in te_idx]
        pd.DataFrame(sv_agg, columns=S.MODALITY_NAMES, index=test_pids).to_csv(
            os.path.join(fold_out, "shap_modality.csv"))
        m_abs = np.abs(sv_agg).mean(0)
        print(f"  Fold {fold_idx} mean |SHAP|:  Mut={m_abs[0]:.4e}  "
              f"Expr={m_abs[1]:.4e}  Clin={m_abs[2]:.4e}")
        S.plot_modality_contribution(
            m_abs, sv_agg.mean(0),
            f"{args.exp_name} — Fold {fold_idx} Modality SHAP (Stitched Gated)",
            os.path.join(fold_out, "shap_modality.pdf"))

        del encs, stitched_gated, model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ── 跨折彙整 ────────────────────────────────────────────────────────
    all_sv = np.concatenate(all_shap_agg, axis=0)
    agg_abs = np.abs(all_sv).mean(0)
    agg_dir = all_sv.mean(0)
    total = agg_abs.sum()
    print("\n" + "=" * 70 + "\n  Cross-Fold Aggregation (Stitched Gated)")
    for name, val in zip(S.MODALITY_NAMES, agg_abs):
        print(f"    {name:<12}: {val:.4e}  ({val/total*100:.1f}%)")

    agg_out = os.path.join(args.output_dir, "aggregated")
    os.makedirs(agg_out, exist_ok=True)
    pd.DataFrame({"modality": S.MODALITY_NAMES, "mean_abs_shap": agg_abs,
                  "mean_shap": agg_dir,
                  "pct_contribution": agg_abs / total * 100}).to_csv(
        os.path.join(agg_out, "shap_modality_aggregated.csv"), index=False)
    agg_pdf = os.path.join(agg_out, "shap_modality_aggregated.pdf")
    S.plot_modality_contribution(
        agg_abs, agg_dir,
        f"{args.exp_name} — Modality SHAP (All Folds, Stitched Gated)", agg_pdf)

    import shutil
    os.makedirs(os.path.join(results_dir, "figures"), exist_ok=True)
    shutil.copy2(agg_pdf, os.path.join(results_dir, "figures",
                                       f"{args.exp_name}_shap_modality_aggregated.pdf"))
    print(f"\n  Saved: {agg_out}\n  Done.")


if __name__ == "__main__":
    main()
