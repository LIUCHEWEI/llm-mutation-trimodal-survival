# -*- coding: utf-8 -*-
"""
shap_modality_cross_attn.py
============================
Modality-level SHAP analysis for the Cross-Attention Fusion model.

cross_attn_expr_query_h4 使用 TrimodalCrossAttnFusion（Q=Expression, K/V=Mut+Clin），
其餘架構（Pathway Encoders, ClinicalEncoder, RiskHead）與 c5all_cos_v14 完全相同。

此腳本計算 ⑦ Modality-Level SHAP：
    Input : [z_mut | z_expr | z_clin]  [B, 3 × fusion_dim]
    Output: risk [B, 1]
    SHAP  : 各模態 embedding block 對 risk 的淨貢獻

注意：CrossAttn 架構中 Expression 是 Q（主體），Mutation/Clinical 是 K/V（參考），
      SHAP 可揭示此非對稱設計下各模態的真實資訊貢獻。

5-fold 結果聚合後輸出：
    results/cross_attn_expr_query_h4/figures/cross_attn_expr_query_h4_shap_modality_aggregated.pdf
    results/cross_attn_expr_query_h4/shap_modality/  (per-fold CSV + PDF)

Usage:
    python shap_modality_cross_attn.py --gpu 2
"""

import importlib.util
import os
import shutil
import sys
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import shap
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib.patches import Patch
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings('ignore')

try:
    import shap.explainers._deep.deep_pytorch as _dp
    _dp._check_additivity = lambda *a, **k: None
    import shap.explainers._deep.deep_utils as _du
    _du._check_additivity = lambda *a, **k: None
except Exception:
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "..", "common"))
from pathway_encoders import build_pathway_masks

# ============================================================
# Constants
# ============================================================
_gene_list_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "top1000_mutation_genes_luad.txt")
with open(_gene_list_path) as _f:
    GENE_LIST = [l.strip() for l in _f if l.strip()]
N_GENES = len(GENE_LIST)

CAT_COLS = [
    "Sex",
    "AJCC Pathologic Stage",
    "AJCC Pathologic T-Stage",
    "AJCC Pathologic N-Stage",
    "AJCC Pathologic M-Stage",
]
NUM_COLS = ["Diagnosis Age", "TMB", "pTMB", "purity", "ploidy"]

MODALITY_NAMES  = ['Mutation', 'Expression', 'Clinical']
MODALITY_COLORS = ['#2166ac', '#d6604d', '#4dac26']

# ============================================================
# Data utilities
# ============================================================

def build_cat_mappings(df, cat_cols):
    mappings, cardinals = {}, {}
    for col in cat_cols:
        vals = sorted(df[col].fillna('Unknown').astype(str).unique().tolist())
        if 'Unknown' not in vals:
            vals.append('Unknown')
        mappings[col]  = {v: i for i, v in enumerate(vals)}
        cardinals[col] = len(vals)
    return mappings, cardinals

def encode_categorical(df, mappings, cat_cols):
    out = np.zeros((len(df), len(cat_cols)), dtype=np.int64)
    for j, col in enumerate(cat_cols):
        m = mappings[col]
        out[:, j] = df[col].fillna('Unknown').astype(str).map(
            lambda x, m=m: m.get(x, m.get('Unknown', 0))
        ).values
    return out

def foldwise_standardize(train_arr, target_arr):
    mu  = train_arr.mean(axis=0, keepdims=True)
    std = train_arr.std (axis=0, keepdims=True) + 1e-8
    return ((target_arr - mu) / std).astype(np.float32)

def load_embeddings_from_npz(npz_path, patient_ids):
    print(f"  Loading NPZ: {npz_path}")
    data    = np.load(npz_path, allow_pickle=True)
    sample  = data[data.files[0]]
    emb_dim = sample.shape[1]
    out     = np.zeros((len(patient_ids), N_GENES, emb_dim), dtype=np.float32)
    missing = 0
    for i, pid in enumerate(patient_ids):
        if str(pid) in data:
            out[i] = data[str(pid)]
        else:
            missing += 1
    if missing:
        print(f"  WARNING: {missing} patients missing embeddings (filled with 0)")
    return out, emb_dim

def load_expression(expr_path, patient_ids):
    df_expr = pd.read_csv(expr_path, index_col=0)
    df_expr.index = df_expr.index.str[:12]
    if df_expr.index.duplicated().any():
        df_expr = df_expr.groupby(level=0).mean()
    expr_genes = list(df_expr.columns)
    out = np.full((len(patient_ids), len(expr_genes)), np.nan, dtype=np.float32)
    for i, pid in enumerate(patient_ids):
        if pid in df_expr.index:
            out[i] = df_expr.loc[pid].values.astype(np.float32)
    return out, expr_genes

def fill_expr_missing(expr_raw, train_idx):
    arr = expr_raw.copy()
    train_mean = np.nanmean(arr[train_idx], axis=0)
    train_mean = np.where(np.isnan(train_mean), 0.0, train_mean)
    for i in range(len(arr)):
        mask = np.isnan(arr[i])
        if mask.any():
            arr[i, mask] = train_mean[mask]
    return arr

# ============================================================
# Modality-Level SHAP wrapper（同時相容 Ilse 與 CrossAttn fusion）
# ============================================================

class ModalityLevelWrapper(nn.Module):
    """Input: [z_mut | z_expr | z_clin] [B, 3*fusion_dim] → risk [B,1]"""
    def __init__(self, model, fusion_dim: int):
        super().__init__()
        self.fusion     = model.fusion
        self.risk_head  = model.risk_head
        self.fusion_dim = fusion_dim

    def forward(self, modal_embs):
        d      = self.fusion_dim
        z_mut  = modal_embs[:, :d]
        z_expr = modal_embs[:, d:2 * d]
        z_clin = modal_embs[:, 2 * d:]
        z_fused, _ = self.fusion(z_mut, z_expr, z_clin)
        return self.risk_head(z_fused)

# ============================================================
# Intermediate representations（與 shap_analysis.py 完全相同）
# ============================================================

@torch.no_grad()
def compute_representations(model, gene_emb, expr, cat_feat, num_feat, device,
                            batch_size: int = 4):
    """Chunked forward to avoid OOM with vector aggregators (PMA/SAB)."""
    model.eval()
    enc_e = model.expr_encoder

    n = gene_emb.shape[0]
    z_muts, z_exprs, z_clins = [], [], []

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        g_b = gene_emb[start:end].to(device)
        e_b = expr[start:end].to(device)
        c_b = cat_feat[start:end].to(device)
        nu_b = num_feat[start:end].to(device)

        # Mutation encoder — direct forward (works for weighted_mean and PMA/SAB)
        z_mut_raw, _ = model.mut_encoder(g_b)
        z_mut_b = model.mut_norm(z_mut_raw)

        # Expression encoder (manual replay — expr branch unchanged by aggregator refactor)
        W_e = enc_e._sparse_weight_matrix(device)
        expr_pw_acts = torch.matmul(e_b, W_e) + enc_e.pathway_bias
        if enc_e.normalize_pathway:
            expr_pw_acts = expr_pw_acts / enc_e.expr_pw_sizes
        expr_pw_acts = F.leaky_relu(expr_pw_acts, negative_slope=0.1)
        pw_h_e   = enc_e.pathway_emb(expr_pw_acts.unsqueeze(-1))
        pooled_e, _ = enc_e.pathway_attn(pw_h_e)
        if enc_e.has_uncovered:
            merged_e = torch.cat([pooled_e, enc_e.uncovered_branch(e_b[:, enc_e.uncovered_idx])], dim=1)
        else:
            merged_e = pooled_e
        z_expr_b = enc_e.output_proj(merged_e)

        z_clin_b = model.clin_encoder(c_b, nu_b)

        z_muts.append(z_mut_b.cpu())
        z_exprs.append(z_expr_b.cpu())
        z_clins.append(z_clin_b.cpu())

    return {
        'z_mut' : torch.cat(z_muts,  dim=0),
        'z_expr': torch.cat(z_exprs, dim=0),
        'z_clin': torch.cat(z_clins, dim=0),
    }

# ============================================================
# SHAP runner
# ============================================================

def run_shap(wrapper, test_tensor, background_tensor, n_background=50, device='cpu'):
    wrapper.eval()
    wrapper.to(device)
    bg = background_tensor.float().to(device)
    X  = test_tensor.float().to(device)
    if bg.shape[0] > n_background:
        idx = np.random.choice(bg.shape[0], n_background, replace=False)
        bg  = bg[idx]
    explainer   = shap.DeepExplainer(wrapper, bg)
    shap_values = explainer.shap_values(X, check_additivity=False)
    if isinstance(shap_values, list):
        shap_values = shap_values[0]
    if isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
        shap_values = shap_values.squeeze(-1)
    return shap_values, X.cpu().numpy()

# ============================================================
# Plotting
# ============================================================

def plot_modality_contribution(mean_abs, mean_shap, title, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.5))

    ax    = axes[0]
    order = np.argsort(mean_abs)
    vals  = mean_abs[order]
    nms   = [MODALITY_NAMES[i] for i in order]
    clrs  = [MODALITY_COLORS[i] for i in order]
    ax.barh(range(3), vals, color=clrs, alpha=0.85)
    ax.set_yticks(range(3)); ax.set_yticklabels(nms, fontsize=11)
    ax.set_xlabel('Mean |SHAP value|', fontsize=10)
    ax.set_title('Mean |SHAP| by Modality', fontsize=10)
    ax.spines[['top', 'right']].set_visible(False)
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%.1e'))
    x_max = vals.max() if vals.max() > 0 else 1e-9
    ax.set_xlim(0, x_max * 1.55)
    total = vals.sum()
    for i, val in enumerate(vals):
        pct = val / total * 100 if total > 0 else 0
        ax.text(val + x_max * 0.02, i, f'{val:.3e} ({pct:.1f}%)',
                va='center', ha='left', fontsize=9, fontweight='bold')

    ax2       = axes[1]
    dir_order = np.argsort(np.abs(mean_shap))
    dir_vals  = mean_shap[dir_order]
    dir_clrs  = ['#3f4fa8' if v >= 0 else '#8b2020' for v in dir_vals]
    dir_nms   = [MODALITY_NAMES[i] for i in dir_order]
    ax2.barh(range(3), dir_vals, color=dir_clrs, alpha=0.85)
    ax2.set_yticks(range(3)); ax2.set_yticklabels(dir_nms, fontsize=11)
    ax2.axvline(0, color='black', linewidth=0.8)
    ax2.set_xlabel('Mean SHAP Value', fontsize=10)
    ax2.set_title('Directional Impact by Modality', fontsize=10)
    ax2.spines[['top', 'right']].set_visible(False)
    abs_max = np.abs(dir_vals).max() if np.abs(dir_vals).max() > 0 else 1e-9
    ax2.set_xlim(-abs_max * 1.6, abs_max * 1.6)
    for i, v in enumerate(dir_vals):
        offset = abs_max * 0.04
        ha = 'left' if v >= 0 else 'right'
        ax2.text(v + (offset if v >= 0 else -offset), i,
                 f'{v:.3e}', va='center', ha=ha, fontsize=9, fontweight='bold')
    ax2.legend(handles=[
        Patch(facecolor='#3f4fa8', alpha=0.85, label='Increases Risk'),
        Patch(facecolor='#8b2020', alpha=0.85, label='Decreases Risk'),
    ], fontsize=8, loc='lower right')

    plt.suptitle(title, fontsize=12, y=1.02)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out_path}")

# ============================================================
# Main
# ============================================================

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data',       type=str, default='LUAD/data/LUAD_mutation_clinical_1000genes.csv')
    parser.add_argument('--expression', type=str, default='LUAD/data/LUAD_expression_1000genes_intersection.csv')
    parser.add_argument('--npz',        type=str, default='LUAD/data/gene_embeddings_luad.npz')
    parser.add_argument('--gmt',        type=str, default='pathway_db/msigdb/c5.all.v2026.1.Hs.symbols.gmt')
    parser.add_argument('--exp_name',   type=str, default='luad_expr_query_wm_bs16')
    parser.add_argument('--results_dir',type=str, default=None)
    parser.add_argument('--output_dir', type=str, default=None)
    parser.add_argument('--fusion_dim', type=int, default=128)
    parser.add_argument('--mut_hidden', type=int, default=128)
    parser.add_argument('--expr_hidden',type=int, default=128)
    parser.add_argument('--clin_hidden',type=int, default=64)
    parser.add_argument('--n_heads',    type=int, default=4)
    parser.add_argument('--fusion_heads',type=int,default=4)
    parser.add_argument('--gene_proj_hidden', type=int, default=256)
    parser.add_argument('--uncovered_hidden', type=int, default=64)
    parser.add_argument('--dropout',    type=float, default=0.45)
    parser.add_argument('--min_mut_genes', type=int, default=1)
    parser.add_argument('--mut_aggregation', type=str, default='weighted_mean',
                        choices=['weighted_mean', 'pma', 'sab_mean', 'sab_pma'])
    parser.add_argument('--agg_proj_dim', type=int, default=None)
    parser.add_argument('--agg_n_heads', type=int, default=4)
    parser.add_argument('--n_folds',    type=int, default=5)
    parser.add_argument('--seed',       type=int, default=42)
    parser.add_argument('--n_background', type=int, default=50)
    parser.add_argument('--gpu',        type=int, default=0)
    args = parser.parse_args()

    if args.results_dir is None:
        args.results_dir = os.path.join(_HERE, f'results/{args.exp_name}')
    if args.output_dir is None:
        args.output_dir = os.path.join(args.results_dir, 'shap_modality')

    device = (torch.device(f'cuda:{args.gpu}')
              if torch.cuda.is_available() and args.gpu >= 0
              else torch.device('cpu'))

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print("=" * 70)
    print(f"  Modality-Level SHAP  —  {args.exp_name}")
    print(f"  Fusion: CrossAttn (Q=Expression, K/V=Mut+Clin)  heads={args.fusion_heads}")
    print(f"  Device: {device}  |  Background: {args.n_background}  |  Folds: {args.n_folds}")
    print("=" * 70)

    # ── Load model class from cross-attn training script ─────
    print("\n[1] Loading TrimodalCoxModel (cross-attn) ...")
    train_path = os.path.join(_HERE, '03_train_cross_attn_fusion.py')
    spec = importlib.util.spec_from_file_location("cross_attn_train", train_path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    TrimodalCoxModel = mod.TrimodalCoxModel
    print("  OK")

    # ── Load data ─────────────────────────────────────────────
    print("\n[2] Loading data...")
    data_path = args.data if os.path.isabs(args.data) else os.path.join(_HERE, "..", "..", args.data)
    expr_path = args.expression if os.path.isabs(args.expression) else os.path.join(_HERE, "..", "..", args.expression)
    npz_path  = args.npz if os.path.isabs(args.npz) else os.path.join(_HERE, "..", "..", args.npz)
    gmt_path  = args.gmt if os.path.isabs(args.gmt) else os.path.join(_HERE, "..", "..", args.gmt)

    df = pd.read_csv(data_path)
    df_expr_idx  = pd.read_csv(expr_path, index_col=0, usecols=[0])
    expr_pid_set = set(pid[:12] for pid in df_expr_idx.index.tolist())
    df = df[df['Patient ID'].astype(str).isin(expr_pid_set)].reset_index(drop=True)
    print(f"  Patients: {len(df)}")

    patient_ids = df['Patient ID'].astype(str).tolist()
    event_flags = df['OS_event'].astype(float).values.astype(np.float32)

    cat_mappings, cat_cardinals = build_cat_mappings(df, CAT_COLS)
    cat_arr = encode_categorical(df, cat_mappings, CAT_COLS)
    num_arr = df[NUM_COLS].fillna(0).values.astype(np.float32)

    gene_arr, emb_dim = load_embeddings_from_npz(npz_path, patient_ids)
    expr_raw, expr_genes = load_expression(expr_path, patient_ids)
    print(f"  Gene emb: {gene_arr.shape}  emb_dim={emb_dim}  Expression: {expr_raw.shape}")

    # ── Build pathway masks ───────────────────────────────────
    print("\n[3] Building pathway masks...")
    masks, valid_pathways = build_pathway_masks(
        gmt_path, GENE_LIST, expr_genes, min_mut_genes=args.min_mut_genes)
    print(f"  Valid pathways: {masks['n_pathways']}")

    # ── Per-fold SHAP ─────────────────────────────────────────
    skf    = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    splits = list(skf.split(gene_arr, event_flags.astype(int)))

    all_shap_agg = []

    for fold_idx, (tr_idx, te_idx) in enumerate(splits, 1):
        print(f"\n{'='*60}")
        print(f"  Fold {fold_idx}/{args.n_folds}  train={len(tr_idx)}  test={len(te_idx)}")
        print(f"{'='*60}")

        fold_out = os.path.join(args.output_dir, f'fold_{fold_idx}')
        os.makedirs(fold_out, exist_ok=True)

        # Fold-wise standardization
        num_tr  = foldwise_standardize(num_arr[tr_idx], num_arr[tr_idx])
        num_te  = foldwise_standardize(num_arr[tr_idx], num_arr[te_idx])
        expr_filled = fill_expr_missing(expr_raw, tr_idx)
        expr_tr     = foldwise_standardize(expr_filled[tr_idx], expr_filled[tr_idx])
        expr_te     = foldwise_standardize(expr_filled[tr_idx], expr_filled[te_idx])

        def to_t(arr, dtype=torch.float32):
            return torch.tensor(arr, dtype=dtype)

        tr_gene = to_t(gene_arr[tr_idx]); te_gene = to_t(gene_arr[te_idx])
        tr_expr = to_t(expr_tr);          te_expr = to_t(expr_te)
        tr_cat  = to_t(cat_arr[tr_idx], torch.long); te_cat = to_t(cat_arr[te_idx], torch.long)
        tr_num  = to_t(num_tr);           te_num  = to_t(num_te)

        # Load checkpoint
        ckpt_path = os.path.join(args.results_dir, 'models',
                                 f'{args.exp_name}_fold{fold_idx}.pt')
        print(f"  Loading: {ckpt_path}")
        model = TrimodalCoxModel(
            emb_dim          = emb_dim,
            masks            = masks,
            cat_cardinals    = cat_cardinals,
            mut_hidden       = args.mut_hidden,
            expr_hidden      = args.expr_hidden,
            clin_hidden      = args.clin_hidden,
            fusion_dim       = args.fusion_dim,
            dropout          = args.dropout,
            n_heads          = args.n_heads,
            fusion_heads     = args.fusion_heads,
            gene_proj_hidden = args.gene_proj_hidden,
            uncovered_hidden = args.uncovered_hidden,
            normalize_pathway= True,
            mut_aggregation  = args.mut_aggregation,
            agg_proj_dim     = args.agg_proj_dim,
            agg_n_heads      = args.agg_n_heads,
        )
        model.load_state_dict(torch.load(ckpt_path, map_location='cpu'))
        model.eval()
        model.to(device)
        print("  Checkpoint loaded OK")

        # Compute intermediate representations
        print("  Computing representations (train)...")
        tr_reps = compute_representations(model, tr_gene, tr_expr, tr_cat, tr_num, device)
        print("  Computing representations (test)...")
        te_reps = compute_representations(model, te_gene, te_expr, te_cat, te_num, device)

        # Build modality tensors [B, 3*D]
        tr_modal = torch.cat([tr_reps['z_mut'], tr_reps['z_expr'], tr_reps['z_clin']], dim=1)
        te_modal = torch.cat([te_reps['z_mut'], te_reps['z_expr'], te_reps['z_clin']], dim=1)
        print(f"  Modality tensor: train={tr_modal.shape}  test={te_modal.shape}")

        # SHAP
        print(f"  Running SHAP DeepExplainer (n_background={args.n_background})...")
        wrapper   = ModalityLevelWrapper(model, args.fusion_dim)
        sv_raw, _ = run_shap(wrapper, te_modal, tr_modal,
                             n_background=args.n_background, device=device)
        print(f"  SHAP raw shape: {sv_raw.shape}")

        # Aggregate per modality: sum over fusion_dim dims
        d = args.fusion_dim
        sv_agg = np.stack([
            sv_raw[:, :d].sum(axis=1),
            sv_raw[:, d:2*d].sum(axis=1),
            sv_raw[:, 2*d:].sum(axis=1),
        ], axis=1)  # [B_test, 3]

        all_shap_agg.append(sv_agg)

        test_pids = [patient_ids[i] for i in te_idx]
        pd.DataFrame(sv_agg, columns=MODALITY_NAMES,
                     index=test_pids).to_csv(
            os.path.join(fold_out, 'shap_modality.csv'))

        m_abs  = np.abs(sv_agg).mean(0)
        m_shap = sv_agg.mean(0)
        print(f"  Fold {fold_idx} mean |SHAP|:  Mut={m_abs[0]:.4e}  "
              f"Expr={m_abs[1]:.4e}  Clin={m_abs[2]:.4e}")

        plot_modality_contribution(
            m_abs, m_shap,
            f'{args.exp_name} — Fold {fold_idx} Modality SHAP',
            os.path.join(fold_out, 'shap_modality.pdf'))

    # ── Cross-fold aggregation ────────────────────────────────
    print("\n" + "=" * 70)
    print("  Cross-Fold Aggregation")
    print("=" * 70)

    all_sv = np.concatenate(all_shap_agg, axis=0)
    agg_mean_abs  = np.abs(all_sv).mean(0)
    agg_mean_shap = all_sv.mean(0)

    print(f"\n  Mean |SHAP| across all folds:")
    total = agg_mean_abs.sum()
    for name, val in zip(MODALITY_NAMES, agg_mean_abs):
        print(f"    {name:<12}: {val:.4e}  ({val/total*100:.1f}%)")
    print(f"\n  Directional mean SHAP:")
    for name, val in zip(MODALITY_NAMES, agg_mean_shap):
        print(f"    {name:<12}: {val:+.4e}  ({'↑ risk' if val >= 0 else '↓ risk'})")

    agg_out = os.path.join(args.output_dir, 'aggregated')
    os.makedirs(agg_out, exist_ok=True)

    pd.DataFrame({
        'modality'        : MODALITY_NAMES,
        'mean_abs_shap'   : agg_mean_abs,
        'mean_shap'       : agg_mean_shap,
        'pct_contribution': agg_mean_abs / agg_mean_abs.sum() * 100,
    }).to_csv(os.path.join(agg_out, 'shap_modality_aggregated.csv'), index=False)

    agg_pdf = os.path.join(agg_out, 'shap_modality_aggregated.pdf')
    plot_modality_contribution(
        agg_mean_abs, agg_mean_shap,
        f'{args.exp_name} — Modality SHAP (All Folds Aggregated, CrossAttn Fusion)',
        agg_pdf)

    fig_out = os.path.join(args.results_dir, 'figures',
                           f'{args.exp_name}_shap_modality_aggregated.pdf')
    shutil.copy2(agg_pdf, fig_out)
    print(f"\n  Copied to: {fig_out}")
    print("\n  Done.")


if __name__ == '__main__':
    main()
