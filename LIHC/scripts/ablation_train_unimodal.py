# -*- coding: utf-8 -*-
"""
ablation_train_unimodal.py
===========================
Unimodal ablation training for TCGA-LIHC survival prediction.

Trains a single-modality Cox PH model (mut / expr / clin) using the same
pathway encoders and hyperparameter defaults as the full trimodal c5all_cos_v14
experiment.

Default hyperparameters (c5all_cos_v14):
    epochs=450, lr=3e-4, dropout=0.45, weight_decay=0.1, patience=90,
    grad_clip=0.4, warmup_epochs=20, scheduler_patience=15, scheduler_factor=0.4,
    fusion_dim=128, mut_hidden=128, expr_hidden=128, n_heads=4, attn_hidden=64,
    gene_proj_hidden=256, uncovered_hidden=64, normalize_pathway=True,
    mut_grad_scale=1.5, lr_schedule=cosine, cosine_t0=50, risk_l2=0.005,
    gene_noise_std=0.01, batch_size=64

Usage:
    python ablation_train_unimodal.py --modality mut
    python ablation_train_unimodal.py --modality expr
    python ablation_train_unimodal.py --modality clin
"""

import argparse
import json
import os
import random
import sys
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from lifelines.utils import concordance_index
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings('ignore')

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "..", "common"))
from pathway_encoders import (
    build_pathway_masks,
    MutationPathwayEncoder,
    ExpressionPathwayEncoder,
)


# ============================================================
# Constants
# ============================================================

_gene_list_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "top1000_mutation_genes.txt")
with open(_gene_list_path) as _f:
    GENE_LIST = [line.strip() for line in _f if line.strip()]
N_GENES = len(GENE_LIST)  # 1000

CAT_COLS = [
    "Sex",
    "AJCC Pathologic Stage",
    "AJCC Pathologic T-Stage",
    "AJCC Pathologic N-Stage",
    "AJCC Pathologic M-Stage",
]
NUM_COLS = [
    "Diagnosis Age",
    "TMB",
    "pTMB",
    "purity",
    "ploidy",
]


# ============================================================
# Data Utilities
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
    std = train_arr.std(axis=0,  keepdims=True) + 1e-8
    return ((target_arr - mu) / std).astype(np.float32)


def three_way_intersect(df_mut, expr_path):
    df_expr      = pd.read_csv(expr_path, index_col=0, usecols=[0])
    expr_pid_set = set(pid[:12] for pid in df_expr.index.tolist())
    mut_pid_set  = set(df_mut['Patient ID'].astype(str))
    common       = mut_pid_set & expr_pid_set
    df_aligned   = df_mut[df_mut['Patient ID'].astype(str).isin(common)].reset_index(drop=True)
    print(f"  Mutation samples : {len(df_mut)}")
    print(f"  Expression samples: {len(expr_pid_set)}")
    print(f"  Intersection      : {len(df_aligned)}")
    return df_aligned


def load_embeddings_from_npz(npz_path, patient_ids):
    if not os.path.exists(npz_path):
        raise FileNotFoundError(
            f"Embedding NPZ not found: {npz_path}\n"
            "Run: python 00_prepare_embeddings.py"
        )
    print(f"  Loading NPZ: {npz_path}")
    data    = np.load(npz_path, allow_pickle=True)
    sample  = data[data.files[0]]
    emb_dim = sample.shape[1]
    assert sample.shape[0] == N_GENES, \
        f"NPZ gene count mismatch: {sample.shape[0]} vs {N_GENES}"
    print(f"  NPZ patients: {len(data.files)}, shape per patient: [{N_GENES}, {emb_dim}]")

    out     = np.zeros((len(patient_ids), N_GENES, emb_dim), dtype=np.float32)
    missing = 0
    for i, pid in enumerate(patient_ids):
        if str(pid) in data:
            out[i] = data[str(pid)]
        else:
            missing += 1
    if missing:
        print(f"  WARNING: {missing} patients missing embeddings (zero-filled)")
    return out, emb_dim


def load_expression(expr_path, patient_ids):
    print(f"  Loading expression: {expr_path}")
    df_expr = pd.read_csv(expr_path, index_col=0)
    df_expr.index = df_expr.index.str[:12]
    df_expr.index.name = 'patient_id'

    if df_expr.index.duplicated().any():
        df_expr = df_expr.groupby(level=0).mean()

    expr_genes = list(df_expr.columns)
    print(f"  Expression matrix: {df_expr.shape[0]} patients x {len(expr_genes)} genes")

    out     = np.full((len(patient_ids), len(expr_genes)), np.nan, dtype=np.float32)
    missing = 0
    for i, pid in enumerate(patient_ids):
        if pid in df_expr.index:
            out[i] = df_expr.loc[pid].values.astype(np.float32)
        else:
            missing += 1
    if missing:
        print(f"  WARNING: {missing} patients missing expression (will impute from train mean)")
    return out, expr_genes


# ============================================================
# Clinical Encoder
# ============================================================

class ClinicalEncoder(nn.Module):
    def __init__(self, cat_cardinals, num_dim, cat_emb_dim=8, hidden_dim=64,
                 output_dim=128, dropout=0.3):
        super().__init__()
        self.cat_embs = nn.ModuleList([
            nn.Embedding(card, cat_emb_dim) for card in cat_cardinals.values()
        ])
        in_dim = len(cat_cardinals) * cat_emb_dim + num_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim), nn.LayerNorm(output_dim), nn.ReLU(),
            nn.Dropout(dropout * 0.5),
        )

    def forward(self, cat_feat, num_feat):
        embs = [emb(cat_feat[:, i]) for i, emb in enumerate(self.cat_embs)]
        return self.mlp(torch.cat(embs + [num_feat], dim=1))


# ============================================================
# Unimodal Cox Model
# ============================================================

class UnimodalCoxModel(nn.Module):
    def __init__(self, modality, output_dim=128, dropout=0.3, n_heads=4, hidden_dim=128,
                 emb_dim=None, masks=None, cat_cardinals=None,
                 gene_proj_hidden=256, uncovered_hidden=64, normalize_pathway=True,
                 mut_aggregation='weighted_mean', agg_proj_dim=None, agg_n_heads=4,
                 agg_pool_layernorm=False):
        super().__init__()
        self.modality = modality

        if modality == 'mut':
            # 構造 aggregator_kwargs：vector 模式（pma/sab_*/gated）才需要
            agg_kwargs = None
            if mut_aggregation != 'weighted_mean':
                agg_kwargs = {
                    'proj_dim': agg_proj_dim if agg_proj_dim is not None else hidden_dim,
                    'n_heads':  agg_n_heads,
                }
                # gated-family 的 pooled 輸出 LayerNorm（取代 dropout 的正規化手段）
                if agg_pool_layernorm and mut_aggregation in ('gated', 'sab_gated', 'sa_gated'):
                    agg_kwargs['pool_layernorm'] = True
            self.encoder = MutationPathwayEncoder(
                emb_dim=emb_dim, masks=masks,
                hidden_dim=hidden_dim, output_dim=output_dim,
                dropout=dropout, n_heads=n_heads,
                gene_proj_hidden=gene_proj_hidden,
                uncovered_hidden=uncovered_hidden,
                normalize_pathway=normalize_pathway,
                aggregation=mut_aggregation,
                aggregator_kwargs=agg_kwargs,
            )
        elif modality == 'expr':
            self.encoder = ExpressionPathwayEncoder(
                masks=masks,
                hidden_dim=hidden_dim, output_dim=output_dim,
                dropout=dropout, n_heads=n_heads,
                uncovered_hidden=uncovered_hidden,
                normalize_pathway=normalize_pathway,
            )
        elif modality == 'clin':
            self.encoder = ClinicalEncoder(
                cat_cardinals=cat_cardinals, num_dim=len(NUM_COLS),
                cat_emb_dim=8, hidden_dim=64, output_dim=output_dim, dropout=dropout,
            )
        else:
            raise ValueError(f"Unknown modality: {modality}")

        self.risk_head = nn.Sequential(
            nn.Linear(output_dim, output_dim // 2),
            nn.LayerNorm(output_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(output_dim // 2, 1),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, gene_emb=None, expr=None, cat_feat=None, num_feat=None):
        if self.modality == 'mut':
            z, _ = self.encoder(gene_emb)
        elif self.modality == 'expr':
            z, _ = self.encoder(expr)
        elif self.modality == 'clin':
            z = self.encoder(cat_feat, num_feat)
        return self.risk_head(z).squeeze(-1)


# ============================================================
# Loss & Metrics
# ============================================================

def cox_ph_loss(risk, time, event):
    order      = torch.argsort(time, descending=True)
    risk_s     = risk[order]
    event_s    = event[order]
    log_cumsum = torch.logcumsumexp(risk_s, dim=0)
    loss = -((risk_s - log_cumsum) * event_s).sum() / (event_s.sum() + 1e-8)
    return loss


@torch.no_grad()
def compute_cindex(risk, time, event):
    r, t, e = risk.cpu().numpy(), time.cpu().numpy(), event.cpu().numpy()
    if e.sum() == 0:
        return 0.5
    try:
        return float(concordance_index(t, -r, e))
    except Exception:
        return 0.5


def smooth_ema(vals, alpha=0.1):
    if not vals:
        return vals
    s = [vals[0]]
    for v in vals[1:]:
        s.append(alpha * v + (1 - alpha) * s[-1])
    return s


# ============================================================
# Training Loop (single fold)
# ============================================================

def train_fold(fold, train_data, val_data, modality, cat_cardinals,
               emb_dim, masks, config, exp_name):
    device = config['device']
    n_tr   = train_data['gene'].shape[0]
    n_va   = val_data['gene'].shape[0]
    print(f"\n{'='*70}")
    print(f"Fold {fold}/{config['n_folds']}  |  modality={modality}  |  train={n_tr}  val={n_va}")
    print(f"{'='*70}")

    def to_tensor(d):
        return {
            'gene' : torch.tensor(d['gene'],  dtype=torch.float32, device=device),
            'expr' : torch.tensor(d['expr'],  dtype=torch.float32, device=device),
            'cat'  : torch.tensor(d['cat'],   dtype=torch.long,    device=device),
            'num'  : torch.tensor(d['num'],   dtype=torch.float32, device=device),
            'time' : torch.tensor(d['time'],  dtype=torch.float32, device=device),
            'event': torch.tensor(d['event'], dtype=torch.float32, device=device),
        }

    tr = to_tensor(train_data)
    va = to_tensor(val_data)

    # Select hidden_dim by modality
    if modality == 'mut':
        hidden_dim = config['mut_hidden']
    elif modality == 'expr':
        hidden_dim = config['expr_hidden']
    else:
        hidden_dim = config.get('clin_hidden', 64)

    model = UnimodalCoxModel(
        modality=modality,
        output_dim=config['output_dim'],
        dropout=config['dropout'],
        n_heads=config['n_heads'],
        hidden_dim=hidden_dim,
        emb_dim=emb_dim,
        masks=masks,
        cat_cardinals=cat_cardinals,
        gene_proj_hidden=config['gene_proj_hidden'],
        uncovered_hidden=config['uncovered_hidden'],
        normalize_pathway=config['normalize_pathway'],
        mut_aggregation=config.get('mut_aggregation', 'weighted_mean'),
        agg_proj_dim=config.get('agg_proj_dim', None),
        agg_n_heads=config.get('agg_n_heads', 4),
        agg_pool_layernorm=config.get('agg_pool_layernorm', False),
    ).to(device)

    if fold == 1:
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"\n  Model parameters: {n_params:,}")
        print(f"  Samples/params  : {n_tr / n_params:.5f}")

    # Differential weight decay for self-attention params
    attn_param_ids = {id(p) for n, p in model.named_parameters() if 'self_attn' in n}
    attn_params    = [p for p in model.parameters() if id(p) in attn_param_ids]
    other_params   = [p for p in model.parameters() if id(p) not in attn_param_ids]
    optimizer = torch.optim.AdamW([
        {'params': other_params, 'weight_decay': config['weight_decay']},
        {'params': attn_params,  'weight_decay': config['weight_decay'] * 2.0},
    ], lr=config['lr'])

    # LR schedule
    if config.get('lr_schedule', 'plateau') == 'cosine':
        warmup_sched  = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, end_factor=1.0,
            total_iters=config['warmup_epochs'])
        cosine_sched  = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=config['cosine_t0'], eta_min=1e-6)
        plateau_sched = None
    else:
        warmup_sched  = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, end_factor=1.0,
            total_iters=config['warmup_epochs'])
        cosine_sched  = None
        plateau_sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=config['scheduler_factor'],
            patience=config['scheduler_patience'], min_lr=1e-6)

    tr_losses, tr_cis, va_losses, va_cis = [], [], [], []
    best_ci, best_epoch = 0.0, 0
    patience_cnt = 0
    batch_size   = config.get('batch_size', n_tr)
    gene_noise_std = config.get('gene_noise_std', 0.0)

    for epoch in range(1, config['epochs'] + 1):
        # ── Train ────────────────────────────────────────────
        model.train()
        optimizer.zero_grad(set_to_none=True)

        # Gene noise augmentation (mutation only)
        if modality == 'mut' and gene_noise_std > 0:
            gene_input = tr['gene'] + gene_noise_std * torch.randn_like(tr['gene'])
        else:
            gene_input = tr['gene']

        # Mini-batch forward (mut only for memory); full-batch for expr/clin
        # → gradient checkpointing 在 forward 時釋放中間 activation，backward 逐批重算
        #   （vector aggregator 的 SAB/PMA 在 1828 pathways 下記憶體很重，必須 checkpoint）
        if modality == 'mut' and batch_size < n_tr:
            all_risks = []
            indices   = torch.randperm(n_tr, device=device)
            for start in range(0, n_tr, batch_size):
                idx = indices[start:start + batch_size]
                r_mb = grad_checkpoint(
                    model,
                    gene_input[idx], tr['expr'][idx],
                    tr['cat'][idx], tr['num'][idx],
                    use_reentrant=False,
                )
                all_risks.append(r_mb)
            risk = torch.cat(all_risks, dim=0)
            t_used = tr['time'][indices]
            e_used = tr['event'][indices]
        else:
            risk   = model(
                gene_emb=gene_input,
                expr=tr['expr'],
                cat_feat=tr['cat'],
                num_feat=tr['num'],
            )
            t_used = tr['time']
            e_used = tr['event']

        loss = cox_ph_loss(risk, t_used, e_used)
        if config.get('risk_l2', 0.0) > 0:
            loss = loss + config['risk_l2'] * risk.pow(2).mean()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config['grad_clip'])
        optimizer.step()

        tr_losses.append(loss.item())
        tr_cis.append(compute_cindex(risk.detach(), t_used, e_used))

        # ── Validate ─────────────────────────────────────────
        model.eval()
        with torch.no_grad():
            if modality == 'mut' and batch_size < n_va:
                v_risks = []
                for start in range(0, n_va, batch_size):
                    end = min(start + batch_size, n_va)
                    vr = model(
                        gene_emb=va['gene'][start:end],
                        expr=va['expr'][start:end],
                        cat_feat=va['cat'][start:end],
                        num_feat=va['num'][start:end],
                    )
                    v_risks.append(vr)
                v_risk = torch.cat(v_risks, dim=0)
            else:
                v_risk = model(
                    gene_emb=va['gene'],
                    expr=va['expr'],
                    cat_feat=va['cat'],
                    num_feat=va['num'],
                )
            v_loss = cox_ph_loss(v_risk, va['time'], va['event']).item()
            v_ci   = compute_cindex(v_risk, va['time'], va['event'])

        va_losses.append(v_loss)
        va_cis.append(v_ci)

        # LR schedule step
        if config.get('lr_schedule', 'plateau') == 'cosine':
            if epoch <= config['warmup_epochs']:
                warmup_sched.step()
            else:
                cosine_sched.step(epoch - config['warmup_epochs'])
        else:
            if epoch <= config['warmup_epochs']:
                warmup_sched.step()
            else:
                plateau_sched.step(v_ci)

        if epoch == 1 or epoch % 10 == 0:
            lr = optimizer.param_groups[0]['lr']
            print(f"  Ep {epoch:4d} | loss={loss.item():.4f}  "
                  f"tr_ci={tr_cis[-1]:.4f}  val_ci={v_ci:.4f}  lr={lr:.2e}")

        # ── Early stopping ───────────────────────────────────
        if v_ci > best_ci:
            best_ci, best_epoch = v_ci, epoch
            patience_cnt = 0
            os.makedirs(os.path.join(config['results_dir'], 'models'), exist_ok=True)
            torch.save(
                model.state_dict(),
                os.path.join(config['results_dir'], 'models',
                             f"{exp_name}_{modality}_fold{fold}.pt")
            )
        else:
            patience_cnt += 1
            if patience_cnt >= config['patience']:
                print(f"  Early stopping at epoch {epoch}")
                break

    print(f"\n  Fold {fold} Best Val C-index: {best_ci:.4f}  (epoch {best_epoch})")

    _plot_fold_curves(fold, modality, tr_losses, tr_cis, va_losses, va_cis,
                      best_epoch, best_ci, config['results_dir'])

    return {
        'fold'        : fold,
        'best_c_index': best_ci,
        'best_epoch'  : best_epoch,
        'num_train'   : n_tr,
        'num_val'     : n_va,
        'history': {
            'train_losses'  : tr_losses,
            'train_cindexes': tr_cis,
            'val_losses'    : va_losses,
            'val_cindexes'  : va_cis,
        },
    }


# ============================================================
# Plotting
# ============================================================

def _plot_fold_curves(fold, modality, tr_loss, tr_ci, va_loss, va_ci,
                      best_ep, best_ci, results_dir):
    ep  = range(1, len(tr_loss) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(ep, smooth_ema(tr_loss), label='Train', color='steelblue', lw=2)
    axes[0].plot(ep, smooth_ema(va_loss), label='Val',   color='tomato',    lw=2)
    axes[0].set_ylabel('Cox Loss (EMA)')
    axes[0].set_xlabel('Epoch')
    axes[0].set_title(f'Fold {fold} Loss [{modality}]')
    axes[0].legend(); axes[0].grid(alpha=0.3)

    # EMA smoothing on BOTH train and val C-index (no star markers)
    axes[1].plot(ep, smooth_ema(tr_ci), label='Train', color='steelblue', lw=1.5, alpha=0.85)
    axes[1].plot(ep, smooth_ema(va_ci), label='Val',   color='tomato',    lw=1.5)
    axes[1].axhline(y=best_ci, color='green', ls='--', lw=1.5,
                    label=f'Best={best_ci:.4f}')
    axes[1].axvline(x=best_ep, color='orange', ls=':', alpha=0.7)
    axes[1].set_ylabel('C-index (EMA)')
    axes[1].set_xlabel('Epoch')
    axes[1].set_title(f'Fold {fold} C-index [{modality}]')
    axes[1].set_ylim(0, 1)
    axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.join(results_dir, 'figures'), exist_ok=True)
    plt.savefig(
        os.path.join(results_dir, 'figures', f'{modality}_fold{fold}_curves.pdf'),
        bbox_inches='tight'
    )
    plt.close()


def plot_summary(fold_results, modality, results_dir, exp_name):
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    for ax, key, title in [
        (axes[0, 0], 'train_cindexes', f'Training C-Index [{modality}]'),
        (axes[0, 1], 'val_cindexes',   f'Validation C-Index [{modality}]'),
        (axes[1, 0], 'train_losses',   f'Training Loss (EMA) [{modality}]'),
        (axes[1, 1], 'val_losses',     f'Validation Loss (EMA) [{modality}]'),
    ]:
        for i, r in enumerate(fold_results):
            raw  = r['history'][key]
            vals = smooth_ema(raw)  # EMA smoothing on all curves
            ep   = range(1, len(vals) + 1)
            lbl  = (f"Fold {r['fold']} (best={r['best_c_index']:.4f}@{r['best_epoch']})"
                    if 'val_cindex' in key else f"Fold {r['fold']}")
            ax.plot(ep, vals, color=colors[i % len(colors)], lw=1.8, alpha=0.85, label=lbl)

        bests = [r['best_c_index'] for r in fold_results]
        if 'val_cindex' in key:
            ax.text(0.05, 0.95,
                    f'Mean\u00b1Std: {np.mean(bests):.4f}\u00b1{np.std(bests):.4f}',
                    transform=ax.transAxes, fontsize=10, va='top',
                    bbox=dict(boxstyle='round', fc='wheat', alpha=0.88))
        ax.set_title(title)
        ax.set_xlabel('Epoch')
        ax.legend(fontsize=8); ax.grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(results_dir, 'figures', f'{exp_name}_{modality}_summary.pdf')
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  Summary plot: {path}")


# ============================================================
# Seed
# ============================================================

def set_seed(seed, benchmark=False):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = not benchmark
    torch.backends.cudnn.benchmark     = benchmark


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description='Unimodal ablation for TCGA-LIHC Cox survival (c5all_cos_v14 defaults)')

    # Modality
    parser.add_argument('--modality', type=str, required=True,
                        choices=['mut', 'expr', 'clin'],
                        help='Which modality to train: mut | expr | clin')

    # Data paths
    parser.add_argument('--data',        type=str,
                        default='data/LIHC_mutation_clinical_1000genes.csv')
    parser.add_argument('--expression',  type=str,
                        default='data/TCGA-LIHC_filtered_1000genes_intersection.csv')
    parser.add_argument('--npz',         type=str,
                        default='data/gene_embeddings_1000genes.npz')
    parser.add_argument('--gmt',         type=str,
                        default='data/msigdb/c5.all.v2026.1.Hs.symbols.gmt')
    parser.add_argument('--results_dir', type=str,
                        default='results/trimodal_reactome_1000g_v1')
    parser.add_argument('--experiment',  type=str, default='c5all_cos_v14')

    # Training hyperparameters (c5all_cos_v14 defaults)
    parser.add_argument('--epochs',             type=int,   default=450)
    parser.add_argument('--folds',              type=int,   default=5)
    parser.add_argument('--lr',                 type=float, default=3e-4)
    parser.add_argument('--dropout',            type=float, default=0.45)
    parser.add_argument('--weight_decay',       type=float, default=0.1)
    parser.add_argument('--patience',           type=int,   default=90)
    parser.add_argument('--grad_clip',          type=float, default=0.4)
    parser.add_argument('--warmup_epochs',      type=int,   default=20)
    parser.add_argument('--scheduler_patience', type=int,   default=15)
    parser.add_argument('--scheduler_factor',   type=float, default=0.4)
    parser.add_argument('--lr_schedule',        type=str,   default='cosine',
                        choices=['cosine', 'plateau'])
    parser.add_argument('--cosine_t0',          type=int,   default=50)
    parser.add_argument('--risk_l2',            type=float, default=0.005)
    parser.add_argument('--gene_noise_std',     type=float, default=0.01)
    parser.add_argument('--batch_size',         type=int,   default=64)

    # Model architecture
    parser.add_argument('--fusion_dim',         type=int,   default=128,
                        help='Output dim for all encoders (= output_dim for unimodal)')
    parser.add_argument('--mut_hidden',         type=int,   default=128,
                        help='MutationPathwayEncoder hidden_dim (c5all_cos_v14: 128)')
    parser.add_argument('--expr_hidden',        type=int,   default=128,
                        help='ExpressionPathwayEncoder hidden_dim (c5all_cos_v14: 128)')
    parser.add_argument('--clin_hidden',        type=int,   default=64)
    parser.add_argument('--n_heads',            type=int,   default=4,
                        help='Pathway self-attention heads (c5all_cos_v14: 4)')
    parser.add_argument('--attn_hidden',        type=int,   default=64)
    parser.add_argument('--gene_proj_hidden',   type=int,   default=256)
    parser.add_argument('--uncovered_hidden',   type=int,   default=64)
    parser.add_argument('--normalize_pathway',  action='store_true', default=True)
    parser.add_argument('--no_normalize_pathway', dest='normalize_pathway',
                        action='store_false')
    parser.add_argument('--min_mut_genes',      type=int,   default=15,
                        help='Min mut genes per pathway (c5all_cos_v14: 15 → 1828 pathways)')

    # Gene → Pathway aggregation（只作用於 --modality mut）
    parser.add_argument('--mut_aggregation', type=str, default='weighted_mean',
                        choices=['weighted_mean', 'pma', 'sab_mean', 'sab_pma',
                                 'gated', 'sab_gated', 'sa_gated'],
                        help='Mutation gene→pathway 聚合方式（僅 modality=mut 生效）')
    parser.add_argument('--agg_proj_dim', type=int, default=None,
                        help='Vector-mode aggregator 內部降維（default = mut_hidden）')
    parser.add_argument('--agg_n_heads', type=int, default=4,
                        help='PMA/SAB aggregator 的 attention head 數（需整除 agg_proj_dim）')
    parser.add_argument('--agg_out_layernorm', action='store_true', default=False,
                        help='gated-family（gated/sab_gated/sa_gated）pooled 輸出加 LayerNorm（正規化取代 dropout）')

    # Misc
    parser.add_argument('--gpu',        type=int, default=3)
    parser.add_argument('--seed',       type=int, default=42)
    parser.add_argument('--benchmark',  action='store_true')
    # Dual-GPU fold split: 只跑指定 fold（1-indexed, e.g. "1,2,3"）。
    # fold split 由 StratifiedKFold(random_state=seed) 決定，與是否跑子集無關；
    # 搭配 per-fold 重設種子（見下方迴圈）後，每個 fold 的結果與執行順序/子集完全無關，
    # 故可把 5 個 fold 拆到兩張卡並行，跑完用 merge_fold_parts.py 合併。
    parser.add_argument('--fold_subset', type=str, default=None,
                        help='只跑這些 fold（1-indexed, 逗號分隔）；設定時存成 part JSON，不出 summary 圖')

    args = parser.parse_args()

    # Validate heads vs hidden
    for h in [args.mut_hidden, args.expr_hidden]:
        if h % args.n_heads != 0:
            parser.error(f"--n_heads {args.n_heads} must divide hidden_dim {h}")

    # Validate vector-mode aggregator dims (only relevant for modality=mut)
    if args.modality == 'mut' and args.mut_aggregation != 'weighted_mean':
        agg_dim = args.agg_proj_dim if args.agg_proj_dim is not None else args.mut_hidden
        if agg_dim % args.agg_n_heads != 0:
            parser.error(
                f"--agg_n_heads {args.agg_n_heads} 無法整除 agg_proj_dim {agg_dim}。")
        if agg_dim != args.mut_hidden:
            parser.error(
                f"--agg_proj_dim {agg_dim} 必須等於 --mut_hidden {args.mut_hidden} "
                f"（vector aggregator 輸出直接接 encoder Step 4 self-attention）。")

    set_seed(args.seed, args.benchmark)
    device = (torch.device(f'cuda:{args.gpu}')
              if torch.cuda.is_available() and args.gpu >= 0
              else torch.device('cpu'))

    # Dual-GPU fold split: 解析 --fold_subset（1-indexed）
    fold_subset = None
    if args.fold_subset:
        fold_subset = sorted({int(x) for x in args.fold_subset.split(',') if x.strip()})

    results_dir = os.path.join(_HERE, "..", "..", args.results_dir) if not os.path.isabs(args.results_dir) \
        else args.results_dir
    exp_name = f"{args.experiment}_unimodal_{args.modality}"

    config = dict(
        device=device, n_folds=args.folds, epochs=args.epochs,
        lr=args.lr, dropout=args.dropout, weight_decay=args.weight_decay,
        patience=args.patience, grad_clip=args.grad_clip,
        warmup_epochs=args.warmup_epochs,
        scheduler_patience=args.scheduler_patience,
        scheduler_factor=args.scheduler_factor,
        output_dim=args.fusion_dim,
        mut_hidden=args.mut_hidden, expr_hidden=args.expr_hidden,
        clin_hidden=args.clin_hidden,
        n_heads=args.n_heads, attn_hidden=args.attn_hidden,
        gene_proj_hidden=args.gene_proj_hidden,
        uncovered_hidden=args.uncovered_hidden,
        normalize_pathway=args.normalize_pathway,
        batch_size=args.batch_size, results_dir=results_dir,
        lr_schedule=args.lr_schedule, cosine_t0=args.cosine_t0,
        risk_l2=args.risk_l2, gene_noise_std=args.gene_noise_std,
        mut_aggregation=args.mut_aggregation,
        agg_proj_dim=args.agg_proj_dim, agg_n_heads=args.agg_n_heads,
        agg_pool_layernorm=args.agg_out_layernorm,
    )

    print("=" * 70)
    print(f"  Unimodal Ablation  |  modality={args.modality}")
    print(f"  Experiment: {exp_name}")
    print(f"  Device    : {device}")
    print(f"  Epochs    : {args.epochs}  (patience={args.patience})")
    print(f"  LR / WD   : {args.lr} / {args.weight_decay}")
    print(f"  Dropout   : {args.dropout}  batch_size={args.batch_size}")
    if args.modality == 'mut':
        if args.mut_aggregation == 'weighted_mean':
            print(f"  Mut aggregation: weighted_mean (baseline)")
        else:
            _ad = args.agg_proj_dim if args.agg_proj_dim is not None else args.mut_hidden
            print(f"  Mut aggregation: {args.mut_aggregation} (1024→{_ad}, heads={args.agg_n_heads})")
    print("=" * 70)

    # ── Load data ────────────────────────────────────────────
    data_path = os.path.join(_HERE, "..", "..", args.data) if not os.path.isabs(args.data) else args.data
    expr_path = os.path.join(_HERE, "..", "..", args.expression) if not os.path.isabs(args.expression) \
        else args.expression
    npz_path  = os.path.join(_HERE, "..", "..", args.npz)  if not os.path.isabs(args.npz)  else args.npz
    gmt_path  = os.path.join(_HERE, "..", "..", args.gmt)  if not os.path.isabs(args.gmt)  else args.gmt

    df = pd.read_csv(data_path)
    df = three_way_intersect(df, expr_path)

    patient_ids  = df['Patient ID'].astype(str).tolist()
    event_times  = df['OS_time'].values.astype(np.float32)
    event_flags  = df['OS_event'].values.astype(np.float32)

    mappings, cat_cardinals = build_cat_mappings(df, CAT_COLS)
    cat_arr = encode_categorical(df, mappings, CAT_COLS)
    num_arr = df[NUM_COLS].fillna(0).values.astype(np.float32)

    gene_arr, emb_dim = load_embeddings_from_npz(npz_path, patient_ids)
    expr_arr, expr_genes = load_expression(expr_path, patient_ids)

    # Build pathway masks
    print("\nBuilding pathway masks...")
    masks, valid_pathways = build_pathway_masks(
        gmt_path, GENE_LIST, expr_genes, min_mut_genes=args.min_mut_genes)
    print(f"  Valid pathways: {masks['n_pathways']}")

    # ── K-Fold CV ────────────────────────────────────────────
    strat_labels = (event_flags * 2 + (event_times > np.median(event_times))).astype(int)
    skf   = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    folds = list(skf.split(np.zeros(len(df)), strat_labels))

    fold_results = []
    for fold_idx, (tr_idx, va_idx) in enumerate(folds, 1):
        # Dual-GPU fold split: 跳過不屬於本 process 的 fold
        if fold_subset is not None and fold_idx not in fold_subset:
            continue
        # Per-fold 決定性重設種子：讓每個 fold 的 model init / gene-noise 只取決於
        # (seed, fold_idx)，與「之前跑了哪些 fold」無關 → 單 process 與多 process
        # 拆卡跑結果一致、可重現。
        set_seed(args.seed + fold_idx, args.benchmark)

        # Expression imputation from training fold
        train_expr_raw = expr_arr[tr_idx]
        val_expr_raw   = expr_arr[va_idx]
        col_mean       = np.nanmean(train_expr_raw, axis=0)
        col_mean       = np.where(np.isnan(col_mean), 0.0, col_mean)
        train_expr_raw = np.where(np.isnan(train_expr_raw), col_mean, train_expr_raw)
        val_expr_raw   = np.where(np.isnan(val_expr_raw),   col_mean, val_expr_raw)
        train_expr = foldwise_standardize(train_expr_raw, train_expr_raw)
        val_expr   = foldwise_standardize(train_expr_raw, val_expr_raw)

        train_num = foldwise_standardize(num_arr[tr_idx], num_arr[tr_idx])
        val_num   = foldwise_standardize(num_arr[tr_idx], num_arr[va_idx])

        train_data = dict(
            gene=gene_arr[tr_idx], expr=train_expr,
            cat=cat_arr[tr_idx],   num=train_num,
            time=event_times[tr_idx], event=event_flags[tr_idx])
        val_data = dict(
            gene=gene_arr[va_idx], expr=val_expr,
            cat=cat_arr[va_idx],   num=val_num,
            time=event_times[va_idx], event=event_flags[va_idx])

        result = train_fold(fold_idx, train_data, val_data, args.modality,
                            cat_cardinals, emb_dim, masks, config, exp_name)
        fold_results.append(result)

    # ── Dual-GPU fold split: 只存 part JSON，留給 merge_fold_parts.py 合併 ──
    if fold_subset is not None:
        os.makedirs(os.path.join(results_dir, 'logs'), exist_ok=True)
        tag = '-'.join(str(f) for f in fold_subset)
        part_path = os.path.join(results_dir, 'logs',
                                 f'{exp_name}_part_{tag}.json')
        with open(part_path, 'w') as f:
            json.dump({'experiment': exp_name,
                       'modality': args.modality,
                       'mut_aggregation': args.mut_aggregation,
                       'n_pathways': masks['n_pathways'],
                       'fold_results': fold_results}, f, indent=2, default=str)
        print(f"\n  [fold_subset={tag}] partial results saved: {part_path}")
        for r in fold_results:
            print(f"    Fold {r['fold']}: {r['best_c_index']:.4f}  (epoch {r['best_epoch']})")
        return

    # ── Save results ──────────────────────────────────────────
    # 對單模態而言「gate」是平凡的：active modality=1.0、其餘=0。
    # 加上 gate_stats / summary 讓 04_evaluate_results.py 能直接吃這份 JSON。
    _gate_map = {
        'mut':  (1.0, 0.0, 0.0),
        'expr': (0.0, 1.0, 0.0),
        'clin': (0.0, 0.0, 1.0),
    }
    _gm, _ge, _gc = _gate_map[args.modality]
    for r in fold_results:
        r['gate_stats'] = {
            'attn_mut':  _gm, 'attn_mut_std':  0.0,
            'attn_expr': _ge, 'attn_expr_std': 0.0,
            'attn_clin': _gc, 'attn_clin_std': 0.0,
        }

    bests = [r['best_c_index'] for r in fold_results]
    save_obj = {
        'experiment':   exp_name,
        'modality':     args.modality,
        'fusion_type':  f'unimodal-{args.modality}',
        'mut_aggregation': args.mut_aggregation,
        'n_pathways':   masks['n_pathways'],
        'fold_results': fold_results,
        'summary': {
            'mean_c_index':  float(np.mean(bests)),
            'std_c_index':   float(np.std(bests)),
            'avg_attn_mut':  _gm,
            'avg_attn_expr': _ge,
            'avg_attn_clin': _gc,
        },
    }
    os.makedirs(os.path.join(results_dir, 'logs'), exist_ok=True)
    log_path = os.path.join(results_dir, 'logs', f'{exp_name}_results.json')
    with open(log_path, 'w') as f:
        json.dump(save_obj, f, indent=2, default=str)
    print(f"\n  Results saved: {log_path}")

    print(f"\n  === {args.modality.upper()} UNIMODAL ABLATION SUMMARY ===")
    for r in fold_results:
        print(f"    Fold {r['fold']}: {r['best_c_index']:.4f}  (epoch {r['best_epoch']})")
    print(f"  Mean C-index: {np.mean(bests):.4f} +- {np.std(bests):.4f}")

    plot_summary(fold_results, args.modality, results_dir, exp_name)


if __name__ == '__main__':
    main()
