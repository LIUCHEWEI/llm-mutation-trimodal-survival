# -*- coding: utf-8 -*-
"""
ablation_train_bimodal.py
==========================
Bimodal ablation training for TCGA-LIHC survival prediction.

Trains a two-modality Cox PH model using the same pathway encoders and
hyperparameter defaults as the full trimodal c5all_cos_v14 experiment.

Supported bimodal combinations:
    mut+expr  --modality mut_expr
    mut+clin  --modality mut_clin
    expr+clin --modality expr_clin

Default hyperparameters (c5all_cos_v14):
    epochs=450, lr=3e-4, dropout=0.45, weight_decay=0.1, patience=90,
    grad_clip=0.4, warmup_epochs=20, scheduler_patience=15, scheduler_factor=0.4,
    fusion_dim=128, mut_hidden=128, expr_hidden=128, clin_hidden=64, n_heads=4,
    attn_hidden=64, gene_proj_hidden=256, uncovered_hidden=64,
    normalize_pathway=True, lr_schedule=cosine, cosine_t0=50, risk_l2=0.005,
    gene_noise_std=0.01, batch_size=64

Usage:
    python ablation_train_bimodal.py --modality mut_expr
    python ablation_train_bimodal.py --modality mut_clin
    python ablation_train_bimodal.py --modality expr_clin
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

VALID_MODALITIES = {'mut_expr', 'mut_clin', 'expr_clin'}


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
# Ilse Gated Attention Fusion (bimodal: 2 modalities)
# ============================================================

class BimodalIlseGatedAttnFusion(nn.Module):
    def __init__(self, fusion_dim, attn_hidden=64):
        super().__init__()
        self.V = nn.Linear(fusion_dim, attn_hidden, bias=False)
        self.U = nn.Linear(fusion_dim, attn_hidden, bias=False)
        self.w = nn.Linear(attn_hidden, 1, bias=False)

        nn.init.xavier_uniform_(self.V.weight, gain=0.5)
        nn.init.xavier_uniform_(self.U.weight, gain=0.5)
        nn.init.xavier_uniform_(self.w.weight, gain=0.5)

    def forward(self, z_a, z_b):
        """
        Parameters
        ----------
        z_a, z_b : [B, fusion_dim]

        Returns
        -------
        z_fused    : [B, fusion_dim]
        gate_stats : dict
        """
        H      = torch.stack([z_a, z_b], dim=1)          # [B, 2, D]
        A_tanh = torch.tanh(self.V(H))
        A_sigm = torch.sigmoid(self.U(H))
        e      = self.w(A_tanh * A_sigm).squeeze(-1)      # [B, 2]
        a      = torch.softmax(e, dim=1)                   # [B, 2]
        z_fused = (a.unsqueeze(-1) * H).sum(dim=1)        # [B, D]

        a_mean = a.detach().mean(dim=0)
        a_std  = a.detach().std(dim=0)
        gate_stats = {
            'attn_a'    : float(a_mean[0].item()),
            'attn_b'    : float(a_mean[1].item()),
            'attn_a_std': float(a_std[0].item()),
            'attn_b_std': float(a_std[1].item()),
        }
        return z_fused, gate_stats


# ============================================================
# Bimodal Cox Model
# ============================================================

class BimodalCoxModel(nn.Module):
    def __init__(self, modality, fusion_dim=128, mut_hidden=128, expr_hidden=128,
                 clin_hidden=64, dropout=0.3, n_heads=4, attn_hidden=64,
                 emb_dim=None, masks=None, cat_cardinals=None,
                 gene_proj_hidden=256, uncovered_hidden=64, normalize_pathway=True):
        super().__init__()
        self.modality = modality
        self.branches = set(modality.split('_'))  # e.g. {'mut', 'expr'}

        if 'mut' in self.branches:
            self.mut_encoder = MutationPathwayEncoder(
                emb_dim=emb_dim, masks=masks,
                hidden_dim=mut_hidden, output_dim=fusion_dim,
                dropout=dropout, n_heads=n_heads,
                gene_proj_hidden=gene_proj_hidden,
                uncovered_hidden=uncovered_hidden,
                normalize_pathway=normalize_pathway,
            )
            # LayerNorm on z_mut BEFORE fusion (same as TrimodalCoxModel)
            self.mut_norm = nn.LayerNorm(fusion_dim)

        if 'expr' in self.branches:
            self.expr_encoder = ExpressionPathwayEncoder(
                masks=masks,
                hidden_dim=expr_hidden, output_dim=fusion_dim,
                dropout=dropout, n_heads=n_heads,
                uncovered_hidden=uncovered_hidden,
                normalize_pathway=normalize_pathway,
            )

        if 'clin' in self.branches:
            self.clin_encoder = ClinicalEncoder(
                cat_cardinals=cat_cardinals, num_dim=len(NUM_COLS),
                cat_emb_dim=8, hidden_dim=clin_hidden,
                output_dim=fusion_dim, dropout=dropout,
            )

        self.fusion   = BimodalIlseGatedAttnFusion(fusion_dim=fusion_dim, attn_hidden=attn_hidden)
        self.risk_head = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.LayerNorm(fusion_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(fusion_dim // 2, 1),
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

    def _encode(self, branch, gene_emb=None, expr=None, cat_feat=None, num_feat=None):
        if branch == 'mut':
            z, _ = self.mut_encoder(gene_emb)
            return self.mut_norm(z)   # apply mut_norm before fusion
        elif branch == 'expr':
            z, _ = self.expr_encoder(expr)
            return z
        elif branch == 'clin':
            return self.clin_encoder(cat_feat, num_feat)

    def forward(self, gene_emb=None, expr=None, cat_feat=None, num_feat=None):
        branch_list = sorted(self.branches)  # deterministic order
        z_a = self._encode(branch_list[0], gene_emb=gene_emb, expr=expr,
                           cat_feat=cat_feat, num_feat=num_feat)
        z_b = self._encode(branch_list[1], gene_emb=gene_emb, expr=expr,
                           cat_feat=cat_feat, num_feat=num_feat)
        z_fused, gate_stats = self.fusion(z_a, z_b)
        risk = self.risk_head(z_fused).squeeze(-1)
        return risk, gate_stats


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
    branches = set(modality.split('_'))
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

    model = BimodalCoxModel(
        modality=modality,
        fusion_dim=config['fusion_dim'],
        mut_hidden=config['mut_hidden'],
        expr_hidden=config['expr_hidden'],
        clin_hidden=config['clin_hidden'],
        dropout=config['dropout'],
        n_heads=config['n_heads'],
        attn_hidden=config['attn_hidden'],
        emb_dim=emb_dim,
        masks=masks,
        cat_cardinals=cat_cardinals,
        gene_proj_hidden=config['gene_proj_hidden'],
        uncovered_hidden=config['uncovered_hidden'],
        normalize_pathway=config['normalize_pathway'],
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
    best_ci, best_epoch, best_gate = 0.0, 0, None
    patience_cnt = 0
    batch_size     = config.get('batch_size', n_tr)
    gene_noise_std = config.get('gene_noise_std', 0.0)
    has_mut        = 'mut' in branches

    for epoch in range(1, config['epochs'] + 1):
        # ── Train ────────────────────────────────────────────
        model.train()
        optimizer.zero_grad(set_to_none=True)

        if has_mut and gene_noise_std > 0:
            gene_input = tr['gene'] + gene_noise_std * torch.randn_like(tr['gene'])
        else:
            gene_input = tr['gene']

        # Mini-batch forward when mutation is included
        if has_mut and batch_size < n_tr:
            all_risks = []
            indices   = torch.randperm(n_tr, device=device)
            for start in range(0, n_tr, batch_size):
                idx = indices[start:start + batch_size]
                r_mb, g_mb = model(
                    gene_emb=gene_input[idx],
                    expr=tr['expr'][idx],
                    cat_feat=tr['cat'][idx],
                    num_feat=tr['num'][idx],
                )
                all_risks.append(r_mb)
            risk       = torch.cat(all_risks, dim=0)
            gate_stats = g_mb
            t_used     = tr['time'][indices]
            e_used     = tr['event'][indices]
        else:
            risk, gate_stats = model(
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
            if has_mut and batch_size < n_va:
                v_risks = []
                for start in range(0, n_va, batch_size):
                    end = min(start + batch_size, n_va)
                    vr, vg = model(
                        gene_emb=va['gene'][start:end],
                        expr=va['expr'][start:end],
                        cat_feat=va['cat'][start:end],
                        num_feat=va['num'][start:end],
                    )
                    v_risks.append(vr)
                v_risk = torch.cat(v_risks, dim=0)
                v_gate = vg
            else:
                v_risk, v_gate = model(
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
            branch_list = sorted(branches)
            ga = v_gate['attn_a']; gb = v_gate['attn_b']
            print(f"  Ep {epoch:4d} | loss={loss.item():.4f}  "
                  f"tr_ci={tr_cis[-1]:.4f}  val_ci={v_ci:.4f}  "
                  f"gate[{branch_list[0]}={ga:.3f} {branch_list[1]}={gb:.3f}]  lr={lr:.2e}")

        # ── Early stopping ───────────────────────────────────
        if v_ci > best_ci:
            best_ci, best_epoch, best_gate = v_ci, epoch, v_gate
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
    branch_list = sorted(branches)
    print(f"    Gate: {branch_list[0]}={best_gate['attn_a']:.3f}+-{best_gate['attn_a_std']:.3f}  "
          f"{branch_list[1]}={best_gate['attn_b']:.3f}+-{best_gate['attn_b_std']:.3f}")

    _plot_fold_curves(fold, modality, tr_losses, tr_cis, va_losses, va_cis,
                      best_epoch, best_ci, config['results_dir'])

    return {
        'fold'        : fold,
        'best_c_index': best_ci,
        'best_epoch'  : best_epoch,
        'gate_stats'  : best_gate,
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
            vals = smooth_ema(raw)  # EMA on all curves
            ep   = range(1, len(vals) + 1)
            lbl  = (f"Fold {r['fold']} (best={r['best_c_index']:.4f}@{r['best_epoch']})"
                    if 'val_cindex' in key else f"Fold {r['fold']}")
            ax.plot(ep, vals, color=colors[i % len(colors)], lw=1.8, alpha=0.85, label=lbl)

        if 'val_cindex' in key:
            bests = [r['best_c_index'] for r in fold_results]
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


def plot_gate_stats(fold_results, modality, results_dir, exp_name):
    branch_list = sorted(set(modality.split('_')))
    folds  = [r['fold'] for r in fold_results]
    colors = ['#4C72B0', '#55A868']

    x, w   = np.arange(len(folds)), 0.3
    fig, ax = plt.subplots(figsize=(10, 5))
    for j, (branch, col) in enumerate(zip(branch_list, colors)):
        key_m = 'attn_a' if j == 0 else 'attn_b'
        key_s = 'attn_a_std' if j == 0 else 'attn_b_std'
        means = [r['gate_stats'][key_m] for r in fold_results]
        stds  = [r['gate_stats'][key_s] for r in fold_results]
        offset = (j - 0.5) * w
        ax.bar(x + offset, means, w, label=f'{branch} (avg={np.mean(means):.3f})',
               color=col, alpha=0.85, yerr=stds, capsize=4,
               error_kw=dict(elinewidth=1.5))
        ax.axhline(np.mean(means), color=col, ls='--', lw=1.2, alpha=0.6)

    ax.axhline(0.5, color='gray', ls=':', lw=1.5, alpha=0.7, label='Uniform (0.5)')
    ax.set_xticks(x)
    ax.set_xticklabels([f'Fold {f}' for f in folds])
    ax.set_ylabel('Mean Ilse Gated Attention Weight (softmax)', fontsize=11)
    ax.set_ylim(0, 1.0)
    ax.legend(fontsize=9); ax.grid(axis='y', alpha=0.3)
    ax.set_title(f'Gate Stats [{modality}]')
    plt.tight_layout()
    path = os.path.join(results_dir, 'figures', f'{exp_name}_{modality}_gate_stats.pdf')
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  Gate stats: {path}")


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
        description='Bimodal ablation for TCGA-LIHC Cox survival (c5all_cos_v14 defaults)')

    # Modality
    parser.add_argument('--modality', type=str, required=True,
                        choices=sorted(VALID_MODALITIES),
                        help='Bimodal combination: mut_expr | mut_clin | expr_clin')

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
    parser.add_argument('--fusion_dim',         type=int,   default=128)
    parser.add_argument('--mut_hidden',         type=int,   default=128,
                        help='MutationPathwayEncoder hidden_dim (c5all_cos_v14: 128)')
    parser.add_argument('--expr_hidden',        type=int,   default=128,
                        help='ExpressionPathwayEncoder hidden_dim (c5all_cos_v14: 128)')
    parser.add_argument('--clin_hidden',        type=int,   default=64)
    parser.add_argument('--n_heads',            type=int,   default=4)
    parser.add_argument('--attn_hidden',        type=int,   default=64)
    parser.add_argument('--gene_proj_hidden',   type=int,   default=256)
    parser.add_argument('--uncovered_hidden',   type=int,   default=64)
    parser.add_argument('--normalize_pathway',  action='store_true', default=True)
    parser.add_argument('--no_normalize_pathway', dest='normalize_pathway',
                        action='store_false')
    parser.add_argument('--min_mut_genes',      type=int,   default=15,
                        help='Min mut genes per pathway (c5all_cos_v14: 15 → 1828 pathways)')

    # Misc
    parser.add_argument('--gpu',       type=int, default=3)
    parser.add_argument('--seed',      type=int, default=42)
    parser.add_argument('--benchmark', action='store_true')

    args = parser.parse_args()

    # Validate heads
    for h in [args.mut_hidden, args.expr_hidden]:
        if h % args.n_heads != 0:
            parser.error(f"--n_heads {args.n_heads} must divide hidden_dim {h}")

    set_seed(args.seed, args.benchmark)
    device = (torch.device(f'cuda:{args.gpu}')
              if torch.cuda.is_available() and args.gpu >= 0
              else torch.device('cpu'))

    results_dir = os.path.join(_HERE, "..", "..", args.results_dir) if not os.path.isabs(args.results_dir) \
        else args.results_dir
    exp_name = f"{args.experiment}_bimodal_{args.modality}"

    config = dict(
        device=device, n_folds=args.folds, epochs=args.epochs,
        lr=args.lr, dropout=args.dropout, weight_decay=args.weight_decay,
        patience=args.patience, grad_clip=args.grad_clip,
        warmup_epochs=args.warmup_epochs,
        scheduler_patience=args.scheduler_patience,
        scheduler_factor=args.scheduler_factor,
        fusion_dim=args.fusion_dim,
        mut_hidden=args.mut_hidden, expr_hidden=args.expr_hidden,
        clin_hidden=args.clin_hidden,
        n_heads=args.n_heads, attn_hidden=args.attn_hidden,
        gene_proj_hidden=args.gene_proj_hidden,
        uncovered_hidden=args.uncovered_hidden,
        normalize_pathway=args.normalize_pathway,
        batch_size=args.batch_size, results_dir=results_dir,
        lr_schedule=args.lr_schedule, cosine_t0=args.cosine_t0,
        risk_l2=args.risk_l2, gene_noise_std=args.gene_noise_std,
    )

    print("=" * 70)
    print(f"  Bimodal Ablation  |  modality={args.modality}")
    print(f"  Experiment: {exp_name}")
    print(f"  Device    : {device}")
    print(f"  Epochs    : {args.epochs}  (patience={args.patience})")
    print(f"  LR / WD   : {args.lr} / {args.weight_decay}")
    print(f"  Dropout   : {args.dropout}  batch_size={args.batch_size}")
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

    # ── Save results ──────────────────────────────────────────
    os.makedirs(os.path.join(results_dir, 'logs'), exist_ok=True)
    log_path = os.path.join(results_dir, 'logs', f'{exp_name}_results.json')
    with open(log_path, 'w') as f:
        json.dump(fold_results, f, indent=2, default=str)
    print(f"\n  Results saved: {log_path}")

    bests = [r['best_c_index'] for r in fold_results]
    print(f"\n  === {args.modality.upper()} BIMODAL ABLATION SUMMARY ===")
    for r in fold_results:
        print(f"    Fold {r['fold']}: {r['best_c_index']:.4f}  (epoch {r['best_epoch']})")
    print(f"  Mean C-index: {np.mean(bests):.4f} +- {np.std(bests):.4f}")

    plot_summary(fold_results, args.modality, results_dir, exp_name)
    if any(r.get('gate_stats') for r in fold_results):
        plot_gate_stats(fold_results, args.modality, results_dir, exp_name)


if __name__ == '__main__':
    main()
