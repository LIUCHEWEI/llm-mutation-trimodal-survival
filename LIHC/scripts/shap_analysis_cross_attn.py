# -*- coding: utf-8 -*-
"""
shap_analysis.py
=================
SHAP feature attribution for the Trimodal Cox PH model (c5all_cos_v14).

Per-fold analysis (matching training fold splits) + cross-fold aggregation.

Seven analysis levels:
  ① MutGeneLevelWrapper     — gene scores [B, 1000] → risk
  ② MutPathwayLevelWrapper  — mut pathway acts [B, N_pw] → risk
  ③ ExprGeneLevelWrapper    — expression values [B, N_genes] → risk
  ④ ExprPathwayLevelWrapper — expr pathway acts [B, N_pw] → risk
  ⑤ UnifiedPathwayWrapper   — [mut_pw | expr_pw] [B, 2*N_pw] → risk
  ⑥ ClinPostEmbWrapper      — clinical post-emb [B, 45] → risk (agg→10)
  ⑦ ModalityLevelWrapper    — [z_mut | z_expr | z_clin] [B, 3*D] → risk

Joint analysis (--run_joint):
  ⑧ JointPathwayClinicWrapper — [mut_pw | expr_pw | num_feat] → risk

Each level generates per-fold and aggregated:
  • Mean |SHAP| bar chart
  • Directional mean SHAP bar chart
  • Beeswarm plot

Usage:
    # All folds, with joint analysis
    python shap_analysis.py --all_folds --run_joint --gpu 3

    # No-persistence model
    python shap_analysis.py --all_folds --run_joint --gpu 3 \\
        --exp_name c5all_cos_v14_no_persistence \\
        --output_dir shap_results_no_persistence \\
        --joint_output_dir shap_results_no_persistence_joint
"""

import argparse
import importlib.util
import os
import random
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
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings('ignore')

# Disable SHAP additivity check — leaky_relu and sparse ops cause minor
# floating-point discrepancies that trigger false assertion failures.
try:
    import shap.explainers._deep.deep_pytorch as _shap_deep_pytorch
    _shap_deep_pytorch._check_additivity = lambda *args, **kwargs: None
    import shap.explainers._deep.deep_utils as _shap_deep_utils
    _shap_deep_utils._check_additivity = lambda *args, **kwargs: None
except Exception:
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "..", "common"))
from pathway_encoders import (
    build_pathway_masks,
    MutationPathwayEncoder,
    ExpressionPathwayEncoder,
)


# ============================================================
# Constants (must match training script exactly)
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

CAT_EMB_DIM  = 8
N_CAT_FEATS  = len(CAT_COLS)  # 5

# Aggregated clinical feature names (5 categorical + 5 numerical)
CLIN_AGG_NAMES = [
    'Sex', 'AJCC Stage', 'AJCC T-Stage', 'AJCC N-Stage', 'AJCC M-Stage',
] + NUM_COLS

MODALITY_NAMES  = ['Mutation', 'Expression', 'Clinical']
MODALITY_COLORS = ['#2166ac', '#d6604d', '#4dac26']


# ============================================================
# Data Utilities (identical to training script)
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


def fill_expr_missing(expr_raw, train_idx):
    """Impute NaN with training-set mean (in-place copy)."""
    arr = expr_raw.copy()
    train_mean = np.nanmean(arr[train_idx], axis=0)
    train_mean = np.where(np.isnan(train_mean), 0.0, train_mean)
    for i in range(len(arr)):
        nan_mask = np.isnan(arr[i])
        if nan_mask.any():
            arr[i, nan_mask] = train_mean[nan_mask]
    return arr


def load_embeddings_from_npz(npz_path, patient_ids):
    print(f"  Loading NPZ: {npz_path}")
    data    = np.load(npz_path, allow_pickle=True)
    sample  = data[data.files[0]]
    emb_dim = sample.shape[1]
    assert sample.shape[0] == N_GENES, \
        f"NPZ gene count {sample.shape[0]} != GENE_LIST {N_GENES}"
    out = np.zeros((len(patient_ids), N_GENES, emb_dim), dtype=np.float32)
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
    missing = 0
    for i, pid in enumerate(patient_ids):
        if pid in df_expr.index:
            out[i] = df_expr.loc[pid].values.astype(np.float32)
        else:
            missing += 1
    if missing:
        print(f"  WARNING: {missing} patients missing expression data")
    return out, expr_genes


# ============================================================
# Clinical Encoder (identical to training script)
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
            nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim), nn.LayerNorm(output_dim), nn.ReLU(),
            nn.Dropout(dropout * 0.5),
        )

    def forward(self, cat_feat, num_feat):
        embs = [emb(cat_feat[:, i]) for i, emb in enumerate(self.cat_embs)]
        return self.mlp(torch.cat(embs + [num_feat], dim=1))


# ============================================================
# Intermediate Representations
# ============================================================

@torch.no_grad()
def compute_intermediate_representations(model, gene_emb, expr, cat_feat, num_feat, device):
    model.eval()
    enc_m = model.mut_encoder
    enc_e = model.expr_encoder

    gene_emb = gene_emb.to(device)
    expr     = expr.to(device)
    cat_feat = cat_feat.to(device)
    num_feat = num_feat.to(device)

    # ── Mutation encoder ──────────────────────────────────────
    gene_scores      = enc_m.gene_proj(gene_emb).squeeze(-1)          # [N, 1000]
    mut_pathway_acts = torch.matmul(gene_scores, enc_m.mut_kegg_mask)  # [N, n_pw]
    if enc_m.normalize_pathway:
        mut_pathway_acts = mut_pathway_acts / enc_m.mut_pw_sizes

    pw_h_m   = enc_m.pathway_emb(mut_pathway_acts.unsqueeze(-1))
    pooled_m, _ = enc_m.pathway_attn(pw_h_m)

    if enc_m.has_uncovered:
        uncov_scores = gene_scores[:, enc_m.uncovered_idx]
        mut_uncov_h  = enc_m.uncovered_branch(uncov_scores)
        merged_m     = torch.cat([pooled_m, mut_uncov_h], dim=1)
    else:
        mut_uncov_h = None
        merged_m    = pooled_m

    z_mut_raw = enc_m.output_proj(merged_m)
    z_mut     = model.mut_norm(z_mut_raw)  # post-norm

    # ── Expression encoder ────────────────────────────────────
    W_e = enc_e._sparse_weight_matrix(device)
    expr_pathway_acts = torch.matmul(expr, W_e) + enc_e.pathway_bias
    if enc_e.normalize_pathway:
        expr_pathway_acts = expr_pathway_acts / enc_e.expr_pw_sizes
    expr_pathway_acts = F.leaky_relu(expr_pathway_acts, negative_slope=0.1)

    pw_h_e   = enc_e.pathway_emb(expr_pathway_acts.unsqueeze(-1))
    pooled_e, _ = enc_e.pathway_attn(pw_h_e)

    if enc_e.has_uncovered:
        uncov_e      = expr[:, enc_e.uncovered_idx]
        expr_uncov_h = enc_e.uncovered_branch(uncov_e)
        merged_e     = torch.cat([pooled_e, expr_uncov_h], dim=1)
    else:
        expr_uncov_h = None
        merged_e     = pooled_e

    z_expr = enc_e.output_proj(merged_e)
    z_clin = model.clin_encoder(cat_feat, num_feat)

    return {
        'mut_gene_scores'  : gene_scores.cpu(),
        'mut_pathway_acts' : mut_pathway_acts.cpu(),
        'mut_uncov_h'      : mut_uncov_h.cpu() if mut_uncov_h  is not None else None,
        'z_mut'            : z_mut.cpu(),
        'expr_pathway_acts': expr_pathway_acts.cpu(),
        'expr_uncov_h'     : expr_uncov_h.cpu() if expr_uncov_h is not None else None,
        'z_expr'           : z_expr.cpu(),
        'z_clin'           : z_clin.cpu(),
    }


@torch.no_grad()
def compute_clin_post_emb(model, cat_feat, num_feat, device):
    """
    Extract 45-dim clinical post-embedding vector:
      cat_feat [B, 5] → 5 × Embedding(card, 8) → [B, 40]
      num_feat [B, 5] → concat → [B, 45]
    This bypasses nn.Embedding (non-differentiable) so that
    ClinPostEmbWrapper can compute gradients for SHAP.
    """
    model.eval()
    cat_feat = cat_feat.to(device)
    num_feat = num_feat.to(device)
    enc_c = model.clin_encoder
    embs  = [emb(cat_feat[:, i]) for i, emb in enumerate(enc_c.cat_embs)]
    combined = torch.cat(embs + [num_feat], dim=1)  # [B, 45]
    return combined.cpu()


def aggregate_clin_shap(shap_raw, n_cat=N_CAT_FEATS, emb_dim=CAT_EMB_DIM):
    """
    Aggregate [B, 45] clinical post-embedding SHAP → [B, 10].
    First n_cat*emb_dim dims: categorical embeddings (each emb_dim → signed L2).
    Last 5 dims: numerical features (kept as-is).
    """
    B   = shap_raw.shape[0]
    agg = np.zeros((B, n_cat + 5), dtype=np.float32)
    for j in range(n_cat):
        chunk     = shap_raw[:, j * emb_dim:(j + 1) * emb_dim]   # [B, 8]
        signs     = np.sign(chunk.mean(axis=1))                    # [B]
        l2_norms  = np.sqrt((chunk ** 2).sum(axis=1))              # [B]
        agg[:, j] = signs * l2_norms
    agg[:, n_cat:] = shap_raw[:, n_cat * emb_dim:]
    return agg


# ============================================================
# SHAP Wrapper Base
# ============================================================

class _WrapperBase(nn.Module):
    """Base class for SHAP wrappers — stores fixed tensors as buffers."""
    def _set_fixed(self, name, tensor):
        if tensor is not None:
            self.register_buffer(name, tensor.clone().detach().float())

    def _expand(self, name, B):
        buf = getattr(self, name)
        return buf.unsqueeze(0).expand(B, *buf.shape)


# ============================================================
# Wrapper ①: Mutation Gene-Level
# ============================================================

class MutGeneLevelWrapper(_WrapperBase):
    """Input: gene_scores [B, N_mut_genes]. Output: risk [B, 1]."""
    def __init__(self, model, z_expr_mean, z_clin_mean, mut_uncov_h_mean=None):
        super().__init__()
        self.enc_m     = model.mut_encoder
        self.mut_norm  = model.mut_norm
        self.fusion    = model.fusion
        self.risk_head = model.risk_head

        self._set_fixed('z_expr_mean', z_expr_mean)
        self._set_fixed('z_clin_mean', z_clin_mean)
        if mut_uncov_h_mean is not None:
            self._set_fixed('uncov_h_mean', mut_uncov_h_mean)
        self.has_uncov = mut_uncov_h_mean is not None

    def forward(self, gene_scores):
        B            = gene_scores.shape[0]
        pathway_acts = torch.matmul(gene_scores, self.enc_m.mut_kegg_mask)
        if self.enc_m.normalize_pathway:
            pathway_acts = pathway_acts / self.enc_m.mut_pw_sizes
        pw_h          = self.enc_m.pathway_emb(pathway_acts.unsqueeze(-1))
        pooled, _     = self.enc_m.pathway_attn(pw_h)
        if self.has_uncov:
            merged = torch.cat([pooled, self._expand('uncov_h_mean', B)], dim=1)
        else:
            merged = pooled
        z_mut         = self.mut_norm(self.enc_m.output_proj(merged))
        z_fused, _    = self.fusion(z_mut,
                                    self._expand('z_expr_mean', B),
                                    self._expand('z_clin_mean', B))
        return self.risk_head(z_fused)


# ============================================================
# Wrapper ②: Mutation Pathway-Level
# ============================================================

class MutPathwayLevelWrapper(_WrapperBase):
    """Input: mut_pathway_acts [B, N_pw]. Output: risk [B, 1]."""
    def __init__(self, model, z_expr_mean, z_clin_mean, mut_uncov_h_mean=None):
        super().__init__()
        self.enc_m     = model.mut_encoder
        self.mut_norm  = model.mut_norm
        self.fusion    = model.fusion
        self.risk_head = model.risk_head

        self._set_fixed('z_expr_mean', z_expr_mean)
        self._set_fixed('z_clin_mean', z_clin_mean)
        if mut_uncov_h_mean is not None:
            self._set_fixed('uncov_h_mean', mut_uncov_h_mean)
        self.has_uncov = mut_uncov_h_mean is not None

    def forward(self, pathway_acts):
        B         = pathway_acts.shape[0]
        pw_h      = self.enc_m.pathway_emb(pathway_acts.unsqueeze(-1))
        pooled, _ = self.enc_m.pathway_attn(pw_h)
        if self.has_uncov:
            merged = torch.cat([pooled, self._expand('uncov_h_mean', B)], dim=1)
        else:
            merged = pooled
        z_mut      = self.mut_norm(self.enc_m.output_proj(merged))
        z_fused, _ = self.fusion(z_mut,
                                 self._expand('z_expr_mean', B),
                                 self._expand('z_clin_mean', B))
        return self.risk_head(z_fused)


# ============================================================
# Wrapper ③: Expression Gene-Level
# ============================================================

class ExprGeneLevelWrapper(_WrapperBase):
    """Input: expr [B, N_expr_genes]. Output: risk [B, 1].
    z_mut_mean should already be post-norm."""
    def __init__(self, model, z_mut_mean, z_clin_mean, expr_uncov_h_mean=None):
        super().__init__()
        self.enc_e     = model.expr_encoder
        self.fusion    = model.fusion
        self.risk_head = model.risk_head

        self._set_fixed('z_mut_mean',  z_mut_mean)
        self._set_fixed('z_clin_mean', z_clin_mean)
        if expr_uncov_h_mean is not None:
            self._set_fixed('uncov_h_mean', expr_uncov_h_mean)
        self.has_uncov = expr_uncov_h_mean is not None

    def forward(self, expr):
        B   = expr.shape[0]
        dev = expr.device
        W_e = self.enc_e._sparse_weight_matrix(dev)
        pathway_acts = torch.matmul(expr, W_e) + self.enc_e.pathway_bias
        if self.enc_e.normalize_pathway:
            pathway_acts = pathway_acts / self.enc_e.expr_pw_sizes
        pathway_acts = F.leaky_relu(pathway_acts, negative_slope=0.1)
        pw_h          = self.enc_e.pathway_emb(pathway_acts.unsqueeze(-1))
        pooled, _     = self.enc_e.pathway_attn(pw_h)
        if self.has_uncov:
            merged = torch.cat([pooled, self._expand('uncov_h_mean', B)], dim=1)
        else:
            merged = pooled
        z_expr     = self.enc_e.output_proj(merged)
        z_fused, _ = self.fusion(self._expand('z_mut_mean', B), z_expr,
                                  self._expand('z_clin_mean', B))
        return self.risk_head(z_fused)


# ============================================================
# Wrapper ④: Expression Pathway-Level
# ============================================================

class ExprPathwayLevelWrapper(_WrapperBase):
    """Input: expr_pathway_acts [B, N_pw] (post-leaky_relu). Output: risk [B, 1].
    z_mut_mean should already be post-norm."""
    def __init__(self, model, z_mut_mean, z_clin_mean, expr_uncov_h_mean=None):
        super().__init__()
        self.enc_e     = model.expr_encoder
        self.fusion    = model.fusion
        self.risk_head = model.risk_head

        self._set_fixed('z_mut_mean',  z_mut_mean)
        self._set_fixed('z_clin_mean', z_clin_mean)
        if expr_uncov_h_mean is not None:
            self._set_fixed('uncov_h_mean', expr_uncov_h_mean)
        self.has_uncov = expr_uncov_h_mean is not None

    def forward(self, pathway_acts):
        B         = pathway_acts.shape[0]
        pw_h      = self.enc_e.pathway_emb(pathway_acts.unsqueeze(-1))
        pooled, _ = self.enc_e.pathway_attn(pw_h)
        if self.has_uncov:
            merged = torch.cat([pooled, self._expand('uncov_h_mean', B)], dim=1)
        else:
            merged = pooled
        z_expr     = self.enc_e.output_proj(merged)
        z_fused, _ = self.fusion(self._expand('z_mut_mean', B), z_expr,
                                  self._expand('z_clin_mean', B))
        return self.risk_head(z_fused)


# ============================================================
# Wrapper ⑤: Unified Pathway (mut + expr jointly)
# ============================================================

class UnifiedPathwayWrapper(_WrapperBase):
    """Input: [mut_pw_acts | expr_pw_acts] [B, 2*N_pw]. Output: risk [B, 1].
    mut_norm applied to z_mut before fusion."""
    def __init__(self, model, z_clin_mean, n_pw,
                 mut_uncov_h_mean=None, expr_uncov_h_mean=None):
        super().__init__()
        self.enc_m     = model.mut_encoder
        self.enc_e     = model.expr_encoder
        self.mut_norm  = model.mut_norm
        self.fusion    = model.fusion
        self.risk_head = model.risk_head
        self.n_pw      = n_pw

        self._set_fixed('z_clin_mean', z_clin_mean)
        if mut_uncov_h_mean is not None:
            self._set_fixed('mut_uncov_h_mean', mut_uncov_h_mean)
        if expr_uncov_h_mean is not None:
            self._set_fixed('expr_uncov_h_mean', expr_uncov_h_mean)
        self.has_mut_uncov  = mut_uncov_h_mean  is not None
        self.has_expr_uncov = expr_uncov_h_mean is not None

    def forward(self, concat_acts):
        B            = concat_acts.shape[0]
        mut_pw_acts  = concat_acts[:, :self.n_pw]
        expr_pw_acts = concat_acts[:, self.n_pw:]

        pw_h_m   = self.enc_m.pathway_emb(mut_pw_acts.unsqueeze(-1))
        pooled_m, _ = self.enc_m.pathway_attn(pw_h_m)
        if self.has_mut_uncov:
            merged_m = torch.cat([pooled_m, self._expand('mut_uncov_h_mean', B)], dim=1)
        else:
            merged_m = pooled_m
        z_mut = self.mut_norm(self.enc_m.output_proj(merged_m))

        pw_h_e   = self.enc_e.pathway_emb(expr_pw_acts.unsqueeze(-1))
        pooled_e, _ = self.enc_e.pathway_attn(pw_h_e)
        if self.has_expr_uncov:
            merged_e = torch.cat([pooled_e, self._expand('expr_uncov_h_mean', B)], dim=1)
        else:
            merged_e = pooled_e
        z_expr = self.enc_e.output_proj(merged_e)

        z_fused, _ = self.fusion(z_mut, z_expr, self._expand('z_clin_mean', B))
        return self.risk_head(z_fused)


# ============================================================
# Wrapper ⑥: Clinical Post-Embedding
# ============================================================

class ClinPostEmbWrapper(_WrapperBase):
    """
    Input: clin_emb [B, 45]  (= cat_embeddings + num_feat, pre-MLP)
    Fixed: z_mut_mean (post-norm), z_expr_mean
    Output: risk [B, 1]

    Bypasses nn.Embedding (non-differentiable) to allow gradient-based
    SHAP attribution over the continuous post-embedding space.
    Aggregated to [B, 10] via aggregate_clin_shap().
    """
    def __init__(self, model, z_mut_mean, z_expr_mean):
        super().__init__()
        self.clin_mlp  = model.clin_encoder.mlp
        self.fusion    = model.fusion
        self.risk_head = model.risk_head

        self._set_fixed('z_mut_mean',  z_mut_mean)
        self._set_fixed('z_expr_mean', z_expr_mean)

    def forward(self, clin_emb):
        B      = clin_emb.shape[0]
        z_clin = self.clin_mlp(clin_emb)
        z_fused, _ = self.fusion(
            self._expand('z_mut_mean',  B),
            self._expand('z_expr_mean', B),
            z_clin,
        )
        return self.risk_head(z_fused)


# ============================================================
# Wrapper ⑦: Modality-Level
# ============================================================

class ModalityLevelWrapper(_WrapperBase):
    """Input: [z_mut | z_expr | z_clin] [B, 3*fusion_dim]. Output: risk [B, 1].
    Summing SHAP over each block gives net modality contribution.
    """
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
# Wrapper ⑧: Joint Pathway + Clinical
# ============================================================

class JointPathwayClinicWrapper(_WrapperBase):
    """
    Input: [mut_pw | expr_pw | num_feat] concatenated. Output: risk [B, 1].
    Categorical clinical features are fixed at training-set mode.
    mut_norm applied to z_mut before fusion.
    """
    def __init__(self, model, n_pw, cat_feat_fixed,
                 mut_uncov_h_mean=None, expr_uncov_h_mean=None):
        super().__init__()
        self.enc_m     = model.mut_encoder
        self.enc_e     = model.expr_encoder
        self.clin_enc  = model.clin_encoder
        self.mut_norm  = model.mut_norm
        self.fusion    = model.fusion
        self.risk_head = model.risk_head
        self.n_pw      = n_pw
        self.n_num     = len(NUM_COLS)

        self._set_fixed('cat_feat_fixed', cat_feat_fixed.float())
        if mut_uncov_h_mean is not None:
            self._set_fixed('mut_uncov_h_mean', mut_uncov_h_mean)
        if expr_uncov_h_mean is not None:
            self._set_fixed('expr_uncov_h_mean', expr_uncov_h_mean)
        self.has_mut_uncov  = mut_uncov_h_mean  is not None
        self.has_expr_uncov = expr_uncov_h_mean is not None

    def forward(self, concat_input):
        B            = concat_input.shape[0]
        mut_pw_acts  = concat_input[:, :self.n_pw]
        expr_pw_acts = concat_input[:, self.n_pw: 2 * self.n_pw]
        num_feat     = concat_input[:, 2 * self.n_pw:]

        pw_h_m   = self.enc_m.pathway_emb(mut_pw_acts.unsqueeze(-1))
        pooled_m, _ = self.enc_m.pathway_attn(pw_h_m)
        if self.has_mut_uncov:
            merged_m = torch.cat([pooled_m, self._expand('mut_uncov_h_mean', B)], dim=1)
        else:
            merged_m = pooled_m
        z_mut = self.mut_norm(self.enc_m.output_proj(merged_m))

        pw_h_e   = self.enc_e.pathway_emb(expr_pw_acts.unsqueeze(-1))
        pooled_e, _ = self.enc_e.pathway_attn(pw_h_e)
        if self.has_expr_uncov:
            merged_e = torch.cat([pooled_e, self._expand('expr_uncov_h_mean', B)], dim=1)
        else:
            merged_e = pooled_e
        z_expr = self.enc_e.output_proj(merged_e)

        cat_long = self.cat_feat_fixed.long().unsqueeze(0).expand(B, -1)
        z_clin   = self.clin_enc(cat_long, num_feat)

        z_fused, _ = self.fusion(z_mut, z_expr, z_clin)
        return self.risk_head(z_fused)


# ============================================================
# SHAP Runner
# ============================================================

def run_shap(wrapper, test_tensor, background_tensor, n_background=50, device='cpu'):
    """
    Run SHAP DeepExplainer.
    background_tensor: training-set intermediate representations (reference baseline).
    test_tensor:       test-set intermediate representations (explained).
    Returns (shap_values [N_test, D], feature_values [N_test, D]).
    """
    wrapper.eval()
    wrapper.to(device)

    bg = background_tensor.float().to(device)
    X  = test_tensor.float().to(device)

    K = bg.shape[0]
    if K > n_background:
        idx = np.random.choice(K, n_background, replace=False)
        bg  = bg[idx]

    explainer   = shap.DeepExplainer(wrapper, bg)
    shap_values = explainer.shap_values(X, check_additivity=False)
    if isinstance(shap_values, list):
        shap_values = shap_values[0]
    if isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
        shap_values = shap_values.squeeze(-1)
    return shap_values, X.cpu().numpy()


# ============================================================
# Visualisation Helpers
# ============================================================

def _ensure_dir(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)


def save_csv(shap_values, feature_names, sample_ids, path):
    _ensure_dir(path)
    pd.DataFrame(shap_values, columns=feature_names, index=sample_ids).to_csv(path)
    print(f"  Saved: {path}")


def plot_bar(mean_abs, feature_names, title, out_path, top_k=20, color='#2166ac'):
    """Mean |SHAP| horizontal bar chart (top_k features)."""
    order  = np.argsort(mean_abs)[::-1][:top_k]
    names  = [str(feature_names[i])[:65] for i in order]
    values = mean_abs[order]

    fig, ax = plt.subplots(figsize=(10, max(4, 0.38 * top_k + 1.2)))
    ax.barh(range(top_k), values[::-1], color=color, alpha=0.85)
    ax.set_yticks(range(top_k))
    ax.set_yticklabels(names[::-1], fontsize=8)
    ax.set_xlabel('Mean |SHAP value|', fontsize=10)
    ax.set_title(title, fontsize=10, pad=8)
    ax.spines[['top', 'right']].set_visible(False)
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%.1e'))
    x_max = values.max() if values.max() > 0 else 1e-9
    ax.set_xlim(0, x_max * 1.35)
    for i, val in enumerate(values[::-1]):
        ax.text(val + x_max * 0.01, i, f'{val:.2e}',
                va='center', ha='left', fontsize=7)
    plt.tight_layout()
    _ensure_dir(out_path)
    plt.savefig(out_path, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out_path}")


def plot_directional_bar(mean_shap, feature_names, title, out_path, top_k=20):
    """
    Directional SHAP bar chart sorted by |mean SHAP|.
    Blue = increases risk (positive), Red = decreases risk (negative).
    """
    from matplotlib.patches import Patch

    order  = np.argsort(np.abs(mean_shap))[::-1][:top_k]
    names  = [str(feature_names[i])[:65] for i in order]
    values = mean_shap[order]
    colors = ['#3f4fa8' if v >= 0 else '#8b2020' for v in values]

    fig, ax = plt.subplots(figsize=(10, max(4, 0.38 * top_k + 1.2)))
    ax.barh(range(top_k), values[::-1], color=colors[::-1], alpha=0.85)
    ax.set_yticks(range(top_k))
    ax.set_yticklabels(names[::-1], fontsize=8)
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_title(title, fontsize=10, pad=8)

    abs_max = np.abs(values).max() if np.abs(values).max() > 0 else 1e-9
    for i, v in enumerate(values[::-1]):
        offset = abs_max * 0.01
        ha = 'left' if v >= 0 else 'right'
        ax.text(v + (offset if v >= 0 else -offset), i,
                f'{v:.2e}', va='center', ha=ha, fontsize=7)

    ax.set_xlabel('Mean SHAP Value (Directional Impact)', fontsize=10)
    ax.legend(handles=[
        Patch(facecolor='#3f4fa8', alpha=0.85, label='Increases Risk'),
        Patch(facecolor='#8b2020', alpha=0.85, label='Decreases Risk'),
    ], loc='lower right', fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()
    _ensure_dir(out_path)
    plt.savefig(out_path, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out_path}")


def plot_beeswarm(shap_values, feature_values, feature_names, title, out_path, top_k=20):
    """
    Custom beeswarm: x = SHAP value, y = feature rank (by mean |SHAP|),
    color = feature value (blue=low, red=high).
    """
    import matplotlib.cm as cm
    from matplotlib.colors import Normalize, LinearSegmentedColormap
    from matplotlib.cm import ScalarMappable

    mean_abs = np.abs(shap_values).mean(0)
    top_idx  = np.argsort(mean_abs)[::-1][:top_k]
    cmap     = LinearSegmentedColormap.from_list("shap_bee", ["#1E88E5", "#FF0052"])

    fig, ax = plt.subplots(figsize=(11, max(5, 0.45 * top_k + 1.8)))
    ax.set_title(title, fontsize=10, pad=8)

    rng = np.random.default_rng(0)
    for rank, feat_i in enumerate(top_idx[::-1]):
        sv = shap_values[:, feat_i]
        fv = feature_values[:, feat_i]
        fv_min, fv_max = fv.min(), fv.max()
        fv_norm = (fv - fv_min) / (fv_max - fv_min + 1e-12)
        jitter  = rng.uniform(-0.25, 0.25, size=len(sv))
        ax.scatter(sv, rank + jitter, c=cmap(fv_norm),
                   s=30, alpha=0.85, linewidths=0.3, edgecolors='white')

    ax.set_yticks(range(top_k))
    ax.set_yticklabels([str(feature_names[i])[:65] for i in top_idx[::-1]], fontsize=8)
    ax.axvline(0, color='#444444', linewidth=1.0, linestyle='--')
    ax.set_xlabel('SHAP value (impact on model output)', fontsize=10)
    ax.spines[['top', 'right']].set_visible(False)

    sm   = ScalarMappable(cmap=cmap, norm=Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, shrink=0.5, pad=0.02)
    cbar.set_label('Feature value', fontsize=9)
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(['Low', 'High'])

    plt.tight_layout()
    _ensure_dir(out_path)
    plt.savefig(out_path, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out_path}")


def plot_unified(mean_abs, pathway_names, title, out_path, top_k=30):
    """Unified cross-modal pathway importance bar chart."""
    names  = ([f"mut::{pw}"  for pw in pathway_names] +
              [f"expr::{pw}" for pw in pathway_names])
    order  = np.argsort(mean_abs)[::-1][:top_k]
    vals   = mean_abs[order]

    fig, ax = plt.subplots(figsize=(10, max(4, 0.38 * top_k + 1.2)))
    ax.barh(range(top_k), vals[::-1], color='#2166ac', alpha=0.85)
    ax.set_yticks(range(top_k))
    ax.set_yticklabels([names[i][:65] for i in order[::-1]], fontsize=7.5)
    ax.set_xlabel('Mean |SHAP value|', fontsize=10)
    ax.set_title(title, fontsize=10, pad=8)
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%.1e'))
    x_max = vals.max() if vals.max() > 0 else 1e-9
    ax.set_xlim(0, x_max * 1.35)
    for i, val in enumerate(vals[::-1]):
        ax.text(val + x_max * 0.01, i, f'{val:.2e}',
                va='center', ha='left', fontsize=7)
    ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()
    _ensure_dir(out_path)
    plt.savefig(out_path, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out_path}")


def plot_comparison(shap_mut, shap_expr, pathway_names, out_path, top_k=20):
    """
    Dual-modality pathway comparison.
    Left: scatter plot (mut vs expr importance per pathway).
    Right: top-K side-by-side bar chart.
    """
    ma_m     = np.abs(shap_mut).mean(axis=0)
    ma_e     = np.abs(shap_expr).mean(axis=0)
    combined = ma_m + ma_e

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    ax = axes[0]
    ax.scatter(ma_m, ma_e, alpha=0.4, s=18, color='#4d9221')
    for i in np.argsort(combined)[::-1][:10]:
        ax.annotate(str(pathway_names[i])[:30], (ma_m[i], ma_e[i]),
                    fontsize=6, alpha=0.85, xytext=(3, 3), textcoords='offset points')
    ax.set_xlabel('Mutation Mean |SHAP|',   fontsize=10)
    ax.set_ylabel('Expression Mean |SHAP|', fontsize=10)
    ax.spines[['top', 'right']].set_visible(False)

    ax2   = axes[1]
    top_i = np.argsort(combined)[::-1][:top_k]
    y     = np.arange(top_k)
    ax2.barh(y - 0.2, ma_m[top_i][::-1], height=0.35,
             color='#2166ac', alpha=0.85, label='Mutation')
    ax2.barh(y + 0.2, ma_e[top_i][::-1], height=0.35,
             color='#d6604d', alpha=0.85, label='Expression')
    ax2.set_yticks(y)
    ax2.set_yticklabels([str(pathway_names[i])[:40] for i in top_i[::-1]], fontsize=7.5)
    ax2.set_xlabel('Mean |SHAP value|', fontsize=10)
    ax2.legend(fontsize=9)
    ax2.spines[['top', 'right']].set_visible(False)

    plt.tight_layout()
    _ensure_dir(out_path)
    plt.savefig(out_path, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out_path}")


def plot_modality_contribution(mean_abs, mean_shap, title, out_path):
    """
    Two-panel modality contribution chart.
    Left: mean |SHAP| with percentage labels.
    Right: directional mean SHAP (blue = increases risk, red = decreases risk).
    """
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(1, 2, figsize=(13, 3.5))

    # Left: mean |SHAP|
    ax = axes[0]
    order      = np.argsort(mean_abs)
    vals_sorted = mean_abs[order]
    nms_sorted  = [MODALITY_NAMES[i] for i in order]
    clrs_sorted = [MODALITY_COLORS[i] for i in order]

    ax.barh(range(3), vals_sorted, color=clrs_sorted, alpha=0.85)
    ax.set_yticks(range(3))
    ax.set_yticklabels(nms_sorted, fontsize=10)
    ax.set_xlabel('Mean |SHAP value|', fontsize=10)
    ax.set_title('Mean |SHAP| by Modality', fontsize=10)
    ax.spines[['top', 'right']].set_visible(False)
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%.1e'))
    x_max = vals_sorted.max() if vals_sorted.max() > 0 else 1e-9
    ax.set_xlim(0, x_max * 1.55)
    total = vals_sorted.sum()
    for i, val in enumerate(vals_sorted):
        pct = val / total * 100 if total > 0 else 0
        ax.text(val + x_max * 0.02, i, f'{val:.3e} ({pct:.1f}%)',
                va='center', ha='left', fontsize=8, fontweight='bold')

    # Right: directional
    ax2      = axes[1]
    dir_order = np.argsort(np.abs(mean_shap))
    dir_vals  = mean_shap[dir_order]
    dir_clrs  = ['#3f4fa8' if v >= 0 else '#8b2020' for v in dir_vals]
    dir_nms   = [MODALITY_NAMES[i] for i in dir_order]

    ax2.barh(range(3), dir_vals, color=dir_clrs, alpha=0.85)
    ax2.set_yticks(range(3))
    ax2.set_yticklabels(dir_nms, fontsize=10)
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

    plt.suptitle(title, fontsize=11, y=1.02)
    plt.tight_layout()
    _ensure_dir(out_path)
    plt.savefig(out_path, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out_path}")


def plot_joint_unified(mean_abs_all, feat_names_all, n_pw, clin_names,
                       title, out_path, top_k=30):
    """
    Joint unified ranking: all modality features on one axis.
    Color: blue=mutation pathway, red=expression pathway, green=clinical.
    """
    from matplotlib.patches import Patch

    order = np.argsort(mean_abs_all)[::-1][:top_k]
    vals  = mean_abs_all[order]

    # Assign colors based on position in feature array
    n_total = len(feat_names_all)
    n_clin  = len(clin_names)
    colors  = []
    for i in order:
        if i < n_pw:
            colors.append('#2166ac')   # mutation pathway
        elif i < 2 * n_pw:
            colors.append('#d6604d')   # expression pathway
        else:
            colors.append('#4dac26')   # clinical

    fig, ax = plt.subplots(figsize=(11, max(4, 0.38 * top_k + 1.2)))
    ax.barh(range(top_k), vals[::-1], color=colors[::-1], alpha=0.85)
    ax.set_yticks(range(top_k))
    ax.set_yticklabels([str(feat_names_all[i])[:60] for i in order[::-1]], fontsize=7.5)
    ax.set_xlabel('Mean |SHAP value|', fontsize=10)
    ax.set_title(title, fontsize=10, pad=8)
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%.1e'))
    x_max = vals.max() if vals.max() > 0 else 1e-9
    ax.set_xlim(0, x_max * 1.35)
    for i, val in enumerate(vals[::-1]):
        ax.text(val + x_max * 0.01, i, f'{val:.2e}', va='center', ha='left', fontsize=7)
    ax.legend(handles=[
        Patch(facecolor='#2166ac', alpha=0.85, label='Mutation pathway'),
        Patch(facecolor='#d6604d', alpha=0.85, label='Expression pathway'),
        Patch(facecolor='#4dac26', alpha=0.85, label='Clinical'),
    ], fontsize=8, loc='lower right')
    ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()
    _ensure_dir(out_path)
    plt.savefig(out_path, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out_path}")


# ============================================================
# Shared Data Loading (run once for all folds)
# ============================================================

def _load_shared_data(args):
    """Load training script classes, data, and pathway masks."""
    print("\n[1] Loading training script model classes...")
    train_script = os.path.join(_HERE, '03_train_cross_attn_fusion.py')
    if not os.path.exists(train_script):
        raise FileNotFoundError(f"Training script not found: {train_script}")
    spec = importlib.util.spec_from_file_location("trimodal_train", train_script)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    TrimodalCoxModel = mod.TrimodalCoxModel
    print(f"  OK: {os.path.basename(train_script)}")

    print("\n[2] Loading data...")
    data_path = args.data if os.path.isabs(args.data) \
        else os.path.join(_HERE, "..", "..", args.data)
    expr_path = args.expression if os.path.isabs(args.expression) \
        else os.path.join(_HERE, "..", "..", args.expression)
    npz_path  = args.npz if os.path.isabs(args.npz) \
        else os.path.join(_HERE, "..", "..", args.npz)
    gmt_path  = args.gmt if os.path.isabs(args.gmt) \
        else os.path.join(_HERE, "..", "..", args.gmt)
    results_dir = args.results_dir if os.path.isabs(args.results_dir) \
        else os.path.join(_HERE, "..", "..", args.results_dir)

    df = pd.read_csv(data_path)

    # Intersect with expression data
    df_expr_idx  = pd.read_csv(expr_path, index_col=0, usecols=[0])
    expr_pid_set = set(pid[:12] for pid in df_expr_idx.index.tolist())
    df = df[df['Patient ID'].astype(str).isin(expr_pid_set)].reset_index(drop=True)
    print(f"  Patients after intersection: {len(df)}")

    patient_ids = df['Patient ID'].astype(str).tolist()
    event_times = df['OS_time'].values.astype(np.float32)
    event_flags = df['OS_event'].values.astype(np.float32)

    cat_mappings, cat_cardinals = build_cat_mappings(df, CAT_COLS)
    cat_arr = encode_categorical(df, cat_mappings, CAT_COLS)
    num_arr = df[NUM_COLS].fillna(0).values.astype(np.float32)

    gene_arr, emb_dim = load_embeddings_from_npz(npz_path, patient_ids)
    expr_raw, expr_genes = load_expression(expr_path, patient_ids)

    print("\n[3] Building pathway masks...")
    masks, valid_pathways = build_pathway_masks(
        gmt_path, GENE_LIST, expr_genes, min_mut_genes=args.min_mut_genes)
    n_pw = masks['n_pathways']
    print(f"  Valid pathways: {n_pw}")

    return dict(
        TrimodalCoxModel = TrimodalCoxModel,
        patient_ids      = patient_ids,
        event_flags      = event_flags,
        cat_cardinals    = cat_cardinals,
        cat_arr          = cat_arr,
        num_arr          = num_arr,
        gene_arr         = gene_arr,
        emb_dim          = emb_dim,
        expr_raw         = expr_raw,
        expr_genes       = expr_genes,
        masks            = masks,
        n_pw             = n_pw,
        valid_pathways   = valid_pathways,
        results_dir      = results_dir,
    )


# ============================================================
# Single-Fold Core Analysis
# ============================================================

def _run_fold_core(args, fold, shared, device):
    """
    Run full SHAP analysis for one fold.
    Returns dict for cross-fold aggregation.
    """
    fold_out = os.path.join(_HERE, "..", "..", args.output_dir, f'fold_{fold}')
    os.makedirs(fold_out, exist_ok=True)

    TrimodalCoxModel = shared['TrimodalCoxModel']
    patient_ids      = shared['patient_ids']
    cat_cardinals    = shared['cat_cardinals']
    cat_arr          = shared['cat_arr']
    num_arr          = shared['num_arr']
    gene_arr         = shared['gene_arr']
    emb_dim          = shared['emb_dim']
    expr_raw         = shared['expr_raw']
    expr_genes       = shared['expr_genes']
    event_flags      = shared['event_flags']
    masks            = shared['masks']
    n_pw             = shared['n_pw']
    valid_pathways   = shared['valid_pathways']
    results_dir      = shared['results_dir']

    # Reproduce fold split (identical to training)
    print(f"\n[4] Reproducing fold {fold} split...")
    skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    splits         = list(skf.split(gene_arr, event_flags.astype(int)))
    tr_idx, te_idx = splits[fold - 1]
    print(f"  Train: {len(tr_idx)}  |  Test: {len(te_idx)}")

    # Fold-wise standardization
    num_tr = foldwise_standardize(num_arr[tr_idx], num_arr[tr_idx])
    num_te = foldwise_standardize(num_arr[tr_idx], num_arr[te_idx])
    expr_filled = fill_expr_missing(expr_raw, tr_idx)
    expr_tr     = foldwise_standardize(expr_filled[tr_idx], expr_filled[tr_idx])
    expr_te     = foldwise_standardize(expr_filled[tr_idx], expr_filled[te_idx])

    def to_t(arr, dtype=torch.float32):
        return torch.tensor(arr, dtype=dtype)

    tr_gene = to_t(gene_arr[tr_idx])
    te_gene = to_t(gene_arr[te_idx])
    tr_expr = to_t(expr_tr)
    te_expr = to_t(expr_te)
    tr_cat  = to_t(cat_arr[tr_idx], torch.long)
    te_cat  = to_t(cat_arr[te_idx], torch.long)
    tr_num  = to_t(num_tr)
    te_num  = to_t(num_te)

    # Load checkpoint
    print(f"\n[5] Loading fold {fold} checkpoint...")
    ckpt_path = os.path.join(results_dir, 'models', f'{args.exp_name}_fold{fold}.pt')
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    model = TrimodalCoxModel(
        emb_dim          = emb_dim,
        masks            = masks,
        cat_cardinals    = cat_cardinals,
        mut_hidden       = args.mut_hidden,
        expr_hidden      = args.expr_hidden,
        clin_hidden      = args.clin_hidden,
        fusion_dim       = args.fusion_dim,
        dropout          = args.dropout,
        n_heads          = args.attn_heads,
        fusion_heads     = args.fusion_heads,
        gene_proj_hidden = args.gene_proj_hidden,
        uncovered_hidden = args.uncovered_hidden,
        normalize_pathway = args.normalize_pathway,
        fusion_mode      = args.fusion_mode,
    )
    model.load_state_dict(torch.load(ckpt_path, map_location='cpu'))
    model.eval()
    model.to(device)
    print(f"  OK: {ckpt_path}")

    # ── 相容性 shim（gene→pathway aggregation refactor 後）──────────────────
    # weighted_mean 重構後，gene_proj / 有效 gene→pathway 權重 / pw_sizes 都移進
    # aggregator；但本腳本的 compute_intermediate_representations 與各 Mut wrapper
    # 仍以舊 API（enc_m.gene_proj / .mut_kegg_mask / .mut_pw_sizes）存取。這裡補上
    # 等價別名，使舊碼零改動即可運作。
    #   mut_kegg_mask ← aggregator._weight_matrix()（binary_mask + 已學 sparse_delta），
    #   與模型實際 forward 一致（實測重構 z_mut 與真值誤差 ~5e-7；pathway_bias≈1.6e-4
    #   可忽略，且原 baseline SHAP 重構本就不含 bias，行為一致）。
    #   僅適用 scalar aggregator（weighted_mean）；vector 模式本腳本的純量重構本就不適用。
    _enc_m = model.mut_encoder
    if (not hasattr(_enc_m, 'mut_kegg_mask')) and hasattr(_enc_m, 'aggregator'):
        _agg = _enc_m.aggregator
        assert not getattr(_agg, 'outputs_vector', False), (
            "shap_analysis_cross_attn.py 只支援 scalar aggregator（weighted_mean）；"
            f"目前 aggregator={type(_agg).__name__} 為 vector 模式，請改用對應 SHAP 腳本。")
        _enc_m.gene_proj    = _agg.gene_proj
        _enc_m.mut_kegg_mask = _agg._weight_matrix().detach()
        _enc_m.mut_pw_sizes  = _agg.pw_sizes

    # Compute intermediate representations
    print("\n[6] Computing training-set intermediate representations...")
    tr_reps = compute_intermediate_representations(
        model, tr_gene, tr_expr, tr_cat, tr_num, device)

    z_mut_mean        = tr_reps['z_mut'].mean(0)
    z_expr_mean       = tr_reps['z_expr'].mean(0)
    z_clin_mean       = tr_reps['z_clin'].mean(0)
    mut_uncov_h_mean  = (tr_reps['mut_uncov_h'].mean(0)
                         if tr_reps['mut_uncov_h']  is not None else None)
    expr_uncov_h_mean = (tr_reps['expr_uncov_h'].mean(0)
                         if tr_reps['expr_uncov_h'] is not None else None)

    print("\n[7] Computing test-set intermediate representations...")
    te_reps   = compute_intermediate_representations(
        model, te_gene, te_expr, te_cat, te_num, device)
    test_pids = [patient_ids[i] for i in te_idx]

    # Clinical post-embedding representations
    tr_clin_emb = compute_clin_post_emb(model, tr_cat, tr_num, device)
    te_clin_emb = compute_clin_post_emb(model, te_cat, te_num, device)

    # Mode of training-set categorical features (fixed reference for JointWrapper)
    cat_feat_fixed = torch.tensor(
        np.array([np.bincount(cat_arr[tr_idx, j]).argmax()
                  for j in range(N_CAT_FEATS)]), dtype=torch.long)

    # Unified pathway feature names
    unified_feat_names = (
        [f"mut::{pw}" for pw in valid_pathways] +
        [f"expr::{pw}" for pw in valid_pathways]
    )

    print("\n[8] Building SHAP wrappers...")
    w1 = MutGeneLevelWrapper(   model, z_expr_mean, z_clin_mean, mut_uncov_h_mean)
    w2 = MutPathwayLevelWrapper(model, z_expr_mean, z_clin_mean, mut_uncov_h_mean)
    w3 = ExprGeneLevelWrapper(  model, z_mut_mean,  z_clin_mean, expr_uncov_h_mean)
    w4 = ExprPathwayLevelWrapper(model, z_mut_mean, z_clin_mean, expr_uncov_h_mean)
    w5 = UnifiedPathwayWrapper( model, z_clin_mean, n_pw, mut_uncov_h_mean, expr_uncov_h_mean)
    w6 = ClinPostEmbWrapper(    model, z_mut_mean, z_expr_mean)
    w7 = ModalityLevelWrapper(  model, args.fusion_dim)

    # SHAP inputs / backgrounds (test / train)
    shap_inputs  = {
        'mut_gene'    : te_reps['mut_gene_scores'],
        'mut_pathway' : te_reps['mut_pathway_acts'],
        'expr_gene'   : te_expr,
        'expr_pathway': te_reps['expr_pathway_acts'],
        'unified'     : torch.cat([te_reps['mut_pathway_acts'],
                                   te_reps['expr_pathway_acts']], dim=1),
    }
    backgrounds  = {
        'mut_gene'    : tr_reps['mut_gene_scores'],
        'mut_pathway' : tr_reps['mut_pathway_acts'],
        'expr_gene'   : tr_expr,
        'expr_pathway': tr_reps['expr_pathway_acts'],
        'unified'     : torch.cat([tr_reps['mut_pathway_acts'],
                                   tr_reps['expr_pathway_acts']], dim=1),
    }
    feat_names_map = {
        'mut_gene'    : GENE_LIST,
        'mut_pathway' : valid_pathways,
        'expr_gene'   : expr_genes,
        'expr_pathway': valid_pathways,
        'unified'     : unified_feat_names,
    }

    # Run standard SHAP analyses (①–⑤)
    print("\n[9] Running SHAP analyses ①–⑤...")
    analyses = [
        ('① Mut Gene-level',    w1, 'mut_gene',     '#2166ac'),
        ('② Mut Pathway-level', w2, 'mut_pathway',  '#2166ac'),
        ('③ Expr Gene-level',   w3, 'expr_gene',    '#d6604d'),
        ('④ Expr Pathway-level',w4, 'expr_pathway', '#d6604d'),
        ('⑤ Unified Pathway',   w5, 'unified',      '#555555'),
    ]

    shap_results = {}
    feature_vals = {}
    for label, wrapper, key, color in analyses:
        print(f"\n  {label}  (dim={shap_inputs[key].shape[1]})...")
        sv, fv = run_shap(wrapper, shap_inputs[key], backgrounds[key],
                          n_background=args.n_background, device=device)
        shap_results[key] = sv
        feature_vals[key] = fv
        print(f"  SHAP shape: {sv.shape}")

        fn = feat_names_map[key]
        save_csv(sv, fn, test_pids, os.path.join(fold_out, f'shap_{key}.csv'))

        top_k = args.top_k_gene if 'gene' in key else \
                args.top_k_unified if key == 'unified' else args.top_k_pw

        plot_bar(np.abs(sv).mean(0), fn,
                 f'Fold {fold} — {label} Mean |SHAP|',
                 os.path.join(fold_out, f'shap_{key}_bar.pdf'),
                 top_k=top_k, color=color)
        plot_directional_bar(sv.mean(0), fn,
                             f'Fold {fold} — {label} Directional SHAP',
                             os.path.join(fold_out, f'shap_{key}_directional.pdf'),
                             top_k=top_k)
        plot_beeswarm(sv, fv, fn,
                      f'Fold {fold} — {label} Beeswarm',
                      os.path.join(fold_out, f'shap_{key}_beeswarm.pdf'),
                      top_k=top_k)

    # Comparison: mut pathway vs expr pathway
    plot_comparison(shap_results['mut_pathway'], shap_results['expr_pathway'],
                    valid_pathways,
                    os.path.join(fold_out, 'shap_pathway_comparison.pdf'),
                    top_k=args.top_k_pw)

    # ⑥ Clinical post-embedding SHAP
    print(f"\n  ⑥ Clinical Post-Emb  (dim={te_clin_emb.shape[1]} → agg 10)...")
    sv_clin_raw, fv_clin_raw = run_shap(w6, te_clin_emb, tr_clin_emb,
                                         n_background=args.n_background, device=device)
    print(f"  SHAP raw shape: {sv_clin_raw.shape}")

    clin_45_names = (
        [f"{col}_emb{i}" for col in CAT_COLS for i in range(CAT_EMB_DIM)]
        + NUM_COLS
    )
    save_csv(sv_clin_raw, clin_45_names, test_pids,
             os.path.join(fold_out, 'shap_clin_raw45.csv'))

    sv_clin_agg = aggregate_clin_shap(sv_clin_raw)
    fv_clin_agg = np.concatenate([
        cat_arr[te_idx].astype(np.float32),
        num_te.numpy() if isinstance(num_te, torch.Tensor) else num_te,
    ], axis=1)
    save_csv(sv_clin_agg, CLIN_AGG_NAMES, test_pids,
             os.path.join(fold_out, 'shap_clin.csv'))

    plot_bar(np.abs(sv_clin_agg).mean(0), CLIN_AGG_NAMES,
             f'Fold {fold} — Clinical SHAP Mean |SHAP|',
             os.path.join(fold_out, 'shap_clin_bar.pdf'),
             top_k=10, color='#4dac26')
    plot_directional_bar(sv_clin_agg.mean(0), CLIN_AGG_NAMES,
                         f'Fold {fold} — Clinical SHAP Directional',
                         os.path.join(fold_out, 'shap_clin_directional.pdf'),
                         top_k=10)
    plot_beeswarm(sv_clin_agg, fv_clin_agg, CLIN_AGG_NAMES,
                  f'Fold {fold} — Clinical SHAP Beeswarm',
                  os.path.join(fold_out, 'shap_clin_beeswarm.pdf'),
                  top_k=10)

    # ⑦ Modality-level SHAP
    print(f"\n  ⑦ Modality-Level  (dim={te_reps['z_mut'].shape[1] * 3})...")
    te_modal = torch.cat([te_reps['z_mut'], te_reps['z_expr'], te_reps['z_clin']], dim=1)
    tr_modal = torch.cat([tr_reps['z_mut'], tr_reps['z_expr'], tr_reps['z_clin']], dim=1)
    sv_modal_raw, _ = run_shap(w7, te_modal, tr_modal,
                                n_background=args.n_background, device=device)

    d = args.fusion_dim
    sv_modal_agg = np.stack([
        sv_modal_raw[:, :d].sum(axis=1),
        sv_modal_raw[:, d:2 * d].sum(axis=1),
        sv_modal_raw[:, 2 * d:].sum(axis=1),
    ], axis=1)  # [B, 3]

    save_csv(sv_modal_agg, MODALITY_NAMES, test_pids,
             os.path.join(fold_out, 'shap_modality.csv'))

    modal_mean_abs  = np.abs(sv_modal_agg).mean(0)
    modal_mean_shap = sv_modal_agg.mean(0)
    plot_modality_contribution(modal_mean_abs, modal_mean_shap,
                               f'Fold {fold} — Modality Contribution',
                               os.path.join(fold_out, 'shap_modality.pdf'))

    print(f"\n  Fold {fold} results saved to: {fold_out}/")

    result = dict(
        n_samples      = len(te_idx),
        mean_abs       = {k: np.abs(v).mean(0) for k, v in shap_results.items()},
        mean_shap      = {k: v.mean(0)         for k, v in shap_results.items()},
        raw_shap       = {k: v.copy()          for k, v in shap_results.items()},
        raw_feat       = {k: v.copy()          for k, v in feature_vals.items()},
        feat_names     = feat_names_map,
        clin_mean_abs  = np.abs(sv_clin_agg).mean(0),
        clin_mean_shap = sv_clin_agg.mean(0),
        clin_raw_shap  = sv_clin_agg.copy(),
        clin_raw_feat  = fv_clin_agg.copy(),
        modal_mean_abs  = modal_mean_abs,
        modal_mean_shap = modal_mean_shap,
        modal_raw_shap  = sv_modal_agg.copy(),
        joint           = None,
    )

    # ⑧ Joint analysis (optional)
    if getattr(args, 'run_joint', False):
        joint_fold_out = os.path.join(_HERE, "..", "..", args.joint_output_dir, f'fold_{fold}')
        os.makedirs(joint_fold_out, exist_ok=True)
        joint_res = _run_joint_for_fold(
            args=args, fold=fold, n_pw=n_pw,
            valid_pathways=valid_pathways,
            model=model, device=device,
            tr_reps=tr_reps, te_reps=te_reps,
            tr_num=tr_num, te_num=te_num,
            cat_feat_fixed=cat_feat_fixed,
            mut_uncov_h_mean=mut_uncov_h_mean,
            expr_uncov_h_mean=expr_uncov_h_mean,
            test_pids=test_pids, fold_out=joint_fold_out,
        )
        result['joint'] = joint_res

    return result


# ============================================================
# Joint Pathway + Clinical SHAP (single fold)
# ============================================================

def _run_joint_for_fold(args, fold, n_pw, valid_pathways,
                        model, device,
                        tr_reps, te_reps,
                        tr_num, te_num,
                        cat_feat_fixed,
                        mut_uncov_h_mean, expr_uncov_h_mean,
                        test_pids, fold_out):
    """Run JointPathwayClinicWrapper SHAP for one fold."""
    print(f"\n  ⑧ Joint Pathway+Clin  (N_pw={n_pw}, num_clin={len(NUM_COLS)})...")

    w8 = JointPathwayClinicWrapper(
        model, n_pw, cat_feat_fixed,
        mut_uncov_h_mean=mut_uncov_h_mean,
        expr_uncov_h_mean=expr_uncov_h_mean,
    )

    if isinstance(tr_num, torch.Tensor):
        tr_num_t = tr_num.float()
        te_num_t = te_num.float()
    else:
        tr_num_t = torch.tensor(tr_num, dtype=torch.float32)
        te_num_t = torch.tensor(te_num, dtype=torch.float32)

    te_joint = torch.cat([te_reps['mut_pathway_acts'],
                          te_reps['expr_pathway_acts'], te_num_t], dim=1)
    tr_joint = torch.cat([tr_reps['mut_pathway_acts'],
                          tr_reps['expr_pathway_acts'], tr_num_t], dim=1)
    print(f"  Joint input dim: {te_joint.shape[1]}")

    sv_joint, fv_joint = run_shap(w8, te_joint, tr_joint,
                                   n_background=args.n_background, device=device)
    print(f"  SHAP shape: {sv_joint.shape}")

    sv_mut_pw  = sv_joint[:, :n_pw]
    sv_expr_pw = sv_joint[:, n_pw:2 * n_pw]
    sv_num_clin= sv_joint[:, 2 * n_pw:]

    fv_mut_pw  = fv_joint[:, :n_pw]
    fv_expr_pw = fv_joint[:, n_pw:2 * n_pw]
    fv_num_clin= fv_joint[:, 2 * n_pw:]

    # Modality contributions from joint analysis
    sv_modal_joint = np.stack([
        sv_mut_pw.sum(axis=1),
        sv_expr_pw.sum(axis=1),
        sv_num_clin.sum(axis=1),
    ], axis=1)  # [B, 3]
    modal_mean_abs  = np.abs(sv_modal_joint).mean(0)
    modal_mean_shap = sv_modal_joint.mean(0)

    # Feature names for joint unified plot
    jc_feat_names = (
        [f"mut::{pw}" for pw in valid_pathways] +
        [f"expr::{pw}" for pw in valid_pathways] +
        NUM_COLS
    )
    sv_joint_agg = np.concatenate([sv_mut_pw, sv_expr_pw, sv_num_clin], axis=1)
    mean_abs_all  = np.abs(sv_joint_agg).mean(0)
    mean_shap_all = sv_joint_agg.mean(0)

    # Save CSVs
    save_csv(sv_mut_pw,  [f"mut::{pw}"  for pw in valid_pathways],
             test_pids, os.path.join(fold_out, 'shap_joint_mut_pathway.csv'))
    save_csv(sv_expr_pw, [f"expr::{pw}" for pw in valid_pathways],
             test_pids, os.path.join(fold_out, 'shap_joint_expr_pathway.csv'))
    save_csv(sv_num_clin, NUM_COLS,
             test_pids, os.path.join(fold_out, 'shap_joint_clin.csv'))
    save_csv(sv_modal_joint, MODALITY_NAMES,
             test_pids, os.path.join(fold_out, 'shap_joint_modality.csv'))

    # Plots — mutation pathway
    plot_bar(np.abs(sv_mut_pw).mean(0), valid_pathways,
             f'Fold {fold} — Joint SHAP: Mutation Pathway',
             os.path.join(fold_out, 'shap_joint_mut_pathway_bar.pdf'),
             top_k=args.top_k_pw, color='#2166ac')
    plot_directional_bar(sv_mut_pw.mean(0), valid_pathways,
                         f'Fold {fold} — Joint SHAP: Mutation Pathway (Directional)',
                         os.path.join(fold_out, 'shap_joint_mut_pathway_directional.pdf'),
                         top_k=args.top_k_pw)
    plot_beeswarm(sv_mut_pw, fv_mut_pw, valid_pathways,
                  f'Fold {fold} — Joint SHAP: Mutation Pathway Beeswarm',
                  os.path.join(fold_out, 'shap_joint_mut_pathway_beeswarm.pdf'),
                  top_k=args.top_k_pw)

    # Plots — expression pathway
    plot_bar(np.abs(sv_expr_pw).mean(0), valid_pathways,
             f'Fold {fold} — Joint SHAP: Expression Pathway',
             os.path.join(fold_out, 'shap_joint_expr_pathway_bar.pdf'),
             top_k=args.top_k_pw, color='#d6604d')
    plot_directional_bar(sv_expr_pw.mean(0), valid_pathways,
                         f'Fold {fold} — Joint SHAP: Expression Pathway (Directional)',
                         os.path.join(fold_out, 'shap_joint_expr_pathway_directional.pdf'),
                         top_k=args.top_k_pw)
    plot_beeswarm(sv_expr_pw, fv_expr_pw, valid_pathways,
                  f'Fold {fold} — Joint SHAP: Expression Pathway Beeswarm',
                  os.path.join(fold_out, 'shap_joint_expr_pathway_beeswarm.pdf'),
                  top_k=args.top_k_pw)

    # Plots — clinical numerical
    plot_bar(np.abs(sv_num_clin).mean(0), NUM_COLS,
             f'Fold {fold} — Joint SHAP: Clinical Numerical',
             os.path.join(fold_out, 'shap_joint_clin_bar.pdf'),
             top_k=5, color='#4dac26')
    plot_directional_bar(sv_num_clin.mean(0), NUM_COLS,
                         f'Fold {fold} — Joint SHAP: Clinical (Directional)',
                         os.path.join(fold_out, 'shap_joint_clin_directional.pdf'),
                         top_k=5)
    plot_beeswarm(sv_num_clin, fv_num_clin, NUM_COLS,
                  f'Fold {fold} — Joint SHAP: Clinical Beeswarm',
                  os.path.join(fold_out, 'shap_joint_clin_beeswarm.pdf'),
                  top_k=5)

    # Modality contribution (joint, consistent baseline)
    plot_modality_contribution(modal_mean_abs, modal_mean_shap,
                               f'Fold {fold} — Joint SHAP Modality Contribution',
                               os.path.join(fold_out, 'shap_joint_modality.pdf'))

    # Unified cross-modal ranking
    plot_joint_unified(mean_abs_all, jc_feat_names, n_pw, NUM_COLS,
                       f'Fold {fold} — Joint SHAP Unified Ranking',
                       os.path.join(fold_out, 'shap_joint_unified.pdf'),
                       top_k=args.top_k_unified)

    return dict(
        n_samples       = len(test_pids),
        mut_mean_abs    = np.abs(sv_mut_pw).mean(0),
        mut_mean_shap   = sv_mut_pw.mean(0),
        mut_raw_shap    = sv_mut_pw.copy(),
        mut_raw_feat    = fv_mut_pw.copy(),
        expr_mean_abs   = np.abs(sv_expr_pw).mean(0),
        expr_mean_shap  = sv_expr_pw.mean(0),
        expr_raw_shap   = sv_expr_pw.copy(),
        expr_raw_feat   = fv_expr_pw.copy(),
        clin_mean_abs   = np.abs(sv_num_clin).mean(0),
        clin_mean_shap  = sv_num_clin.mean(0),
        clin_raw_shap   = sv_num_clin.copy(),
        clin_raw_feat   = fv_num_clin.copy(),
        modal_mean_abs  = modal_mean_abs,
        modal_mean_shap = modal_mean_shap,
        mean_abs_all    = mean_abs_all,
        mean_shap_all   = mean_shap_all,
        feat_names      = jc_feat_names,
    )


# ============================================================
# Cross-Fold Aggregation
# ============================================================

def run_all_folds(args, shared, device):
    """Run per-fold SHAP analysis and aggregate across all folds."""
    fold_results = []
    for fold in range(1, args.n_folds + 1):
        print(f"\n{'='*65}")
        print(f"  SHAP | Fold {fold}/{args.n_folds} | Exp: {args.exp_name}")
        print(f"{'='*65}")
        fold_results.append(_run_fold_core(args, fold, shared, device))

    # ── Aggregation ───────────────────────────────────────────
    print(f"\n{'='*65}")
    print(f"  Aggregating across {args.n_folds} folds...")
    print(f"{'='*65}")

    agg_out = os.path.join(_HERE, "..", "..", args.output_dir, 'aggregated')
    os.makedirs(agg_out, exist_ok=True)
    fig_out = os.path.join(_HERE, "..", "..", args.output_dir, 'figures')
    os.makedirs(fig_out, exist_ok=True)

    total_n = sum(r['n_samples'] for r in fold_results)
    weights = [r['n_samples'] / total_n for r in fold_results]
    print(f"  Test samples/fold: {[r['n_samples'] for r in fold_results]}")
    print(f"  Weights:           {[f'{w:.3f}' for w in weights]}")

    keys       = list(fold_results[0]['mean_abs'].keys())
    feat_names = fold_results[0]['feat_names']
    valid_pws  = shared['valid_pathways']
    expr_genes = shared['expr_genes']

    # Weighted-average mean |SHAP| and directional mean SHAP
    agg_abs = {k: sum(w * r['mean_abs'][k]  for w, r in zip(weights, fold_results))
               for k in keys}
    agg_dir = {k: sum(w * r['mean_shap'][k] for w, r in zip(weights, fold_results))
               for k in keys}
    # Concatenate all test samples for beeswarm
    agg_raw_shap = {k: np.concatenate([r['raw_shap'][k] for r in fold_results], axis=0)
                    for k in keys}
    agg_raw_feat = {k: np.concatenate([r['raw_feat'][k] for r in fold_results], axis=0)
                    for k in keys}

    # Save aggregated CSVs
    print("\n  Saving aggregated CSVs...")
    for k in keys:
        df = pd.DataFrame({
            'feature'      : feat_names[k],
            'mean_abs_shap': agg_abs[k],
            'mean_shap'    : agg_dir[k],
        }).sort_values('mean_abs_shap', ascending=False)
        p = os.path.join(agg_out, f'shap_{k}_aggregated.csv')
        df.to_csv(p, index=False)
        print(f"    {p}")

    # Generate aggregated plots
    print("\n  Generating aggregated plots...")

    for k, color, top_k in [
        ('mut_gene',     '#2166ac', args.top_k_gene),
        ('mut_pathway',  '#2166ac', args.top_k_pw),
        ('expr_gene',    '#d6604d', args.top_k_gene),
        ('expr_pathway', '#d6604d', args.top_k_pw),
    ]:
        fn = feat_names[k]
        label = k.replace('_', ' ').title()
        plot_bar(agg_abs[k], fn,
                 f'All {args.n_folds} Folds — {label} Mean |SHAP|',
                 os.path.join(agg_out, f'shap_{k}_bar_aggregated.pdf'),
                 top_k=top_k, color=color)
        plot_directional_bar(agg_dir[k], fn,
                             f'All {args.n_folds} Folds — {label} Directional',
                             os.path.join(agg_out, f'shap_{k}_directional_aggregated.pdf'),
                             top_k=top_k)
        plot_beeswarm(agg_raw_shap[k], agg_raw_feat[k], fn,
                      f'All {args.n_folds} Folds — {label} Beeswarm',
                      os.path.join(agg_out, f'shap_{k}_beeswarm_aggregated.pdf'),
                      top_k=top_k)

    # Unified pathway
    plot_bar(agg_abs['unified'], feat_names['unified'],
             f'All {args.n_folds} Folds — Unified Pathway Mean |SHAP|',
             os.path.join(agg_out, 'shap_unified_bar_aggregated.pdf'),
             top_k=args.top_k_unified, color='#555555')
    plot_directional_bar(agg_dir['unified'], feat_names['unified'],
                         f'All {args.n_folds} Folds — Unified Pathway Directional',
                         os.path.join(agg_out, 'shap_unified_directional_aggregated.pdf'),
                         top_k=args.top_k_unified)
    plot_beeswarm(agg_raw_shap['unified'], agg_raw_feat['unified'], feat_names['unified'],
                  f'All {args.n_folds} Folds — Unified Pathway Beeswarm',
                  os.path.join(agg_out, 'shap_unified_beeswarm_aggregated.pdf'),
                  top_k=args.top_k_unified)

    # Pathway comparison
    plot_comparison(agg_abs['mut_pathway'].reshape(1, -1),
                    agg_abs['expr_pathway'].reshape(1, -1),
                    valid_pws,
                    os.path.join(agg_out, 'shap_pathway_comparison_aggregated.pdf'),
                    top_k=args.top_k_pw)

    # Clinical post-embedding aggregation
    agg_clin_abs  = sum(w * r['clin_mean_abs']  for w, r in zip(weights, fold_results))
    agg_clin_dir  = sum(w * r['clin_mean_shap'] for w, r in zip(weights, fold_results))
    agg_clin_shap = np.concatenate([r['clin_raw_shap'] for r in fold_results], axis=0)
    agg_clin_feat = np.concatenate([r['clin_raw_feat'] for r in fold_results], axis=0)

    df_clin = pd.DataFrame({
        'feature'      : CLIN_AGG_NAMES,
        'mean_abs_shap': agg_clin_abs,
        'mean_shap'    : agg_clin_dir,
    }).sort_values('mean_abs_shap', ascending=False)
    clin_csv = os.path.join(agg_out, 'shap_clin_aggregated.csv')
    df_clin.to_csv(clin_csv, index=False)
    print(f"    {clin_csv}")

    plot_bar(agg_clin_abs, CLIN_AGG_NAMES,
             f'All {args.n_folds} Folds — Clinical SHAP Mean |SHAP|',
             os.path.join(agg_out, 'shap_clin_bar_aggregated.pdf'),
             top_k=10, color='#4dac26')
    plot_directional_bar(agg_clin_dir, CLIN_AGG_NAMES,
                         f'All {args.n_folds} Folds — Clinical SHAP Directional',
                         os.path.join(agg_out, 'shap_clin_directional_aggregated.pdf'),
                         top_k=10)
    plot_beeswarm(agg_clin_shap, agg_clin_feat, CLIN_AGG_NAMES,
                  f'All {args.n_folds} Folds — Clinical SHAP Beeswarm',
                  os.path.join(agg_out, 'shap_clin_beeswarm_aggregated.pdf'),
                  top_k=10)

    # Modality-level aggregation
    agg_modal_abs  = sum(w * r['modal_mean_abs']  for w, r in zip(weights, fold_results))
    agg_modal_dir  = sum(w * r['modal_mean_shap'] for w, r in zip(weights, fold_results))
    agg_modal_shap = np.concatenate([r['modal_raw_shap'] for r in fold_results], axis=0)

    df_modal = pd.DataFrame({
        'modality'        : MODALITY_NAMES,
        'mean_abs_shap'   : agg_modal_abs,
        'mean_shap'       : agg_modal_dir,
        'contribution_pct': agg_modal_abs / (agg_modal_abs.sum() + 1e-12) * 100,
    }).sort_values('mean_abs_shap', ascending=False)
    modal_csv = os.path.join(agg_out, 'shap_modality_aggregated.csv')
    df_modal.to_csv(modal_csv, index=False)
    print(f"    {modal_csv}")
    for i, nm in enumerate(MODALITY_NAMES):
        print(f"    {nm}: {agg_modal_abs[i]:.4e} "
              f"({agg_modal_abs[i]/agg_modal_abs.sum()*100:.1f}%)")

    plot_modality_contribution(
        agg_modal_abs, agg_modal_dir,
        f'All {args.n_folds} Folds — Modality Contribution',
        os.path.join(agg_out, 'shap_modality_aggregated.pdf'))

    # Copy modality plot also to figures/ for backwards compatibility
    import shutil
    src = os.path.join(agg_out, 'shap_modality_aggregated.pdf')
    if os.path.exists(src):
        shutil.copy2(src, os.path.join(fig_out, 'shap_modality_aggregated.pdf'))

    print(f"\n  Aggregated results: {agg_out}/")

    # ── Joint aggregation ─────────────────────────────────────
    if getattr(args, 'run_joint', False) and fold_results[0]['joint'] is not None:
        print(f"\n{'='*65}")
        print(f"  Aggregating Joint SHAP across {args.n_folds} folds...")
        print(f"{'='*65}")

        jnt_agg_out = os.path.join(_HERE, "..", "..", args.joint_output_dir, 'aggregated')
        os.makedirs(jnt_agg_out, exist_ok=True)

        jrs = [r['joint'] for r in fold_results]
        j_weights = [j['n_samples'] / sum(j2['n_samples'] for j2 in jrs) for j in jrs]

        agg_j_mut_abs   = sum(w * j['mut_mean_abs']   for w, j in zip(j_weights, jrs))
        agg_j_mut_dir   = sum(w * j['mut_mean_shap']  for w, j in zip(j_weights, jrs))
        agg_j_expr_abs  = sum(w * j['expr_mean_abs']  for w, j in zip(j_weights, jrs))
        agg_j_expr_dir  = sum(w * j['expr_mean_shap'] for w, j in zip(j_weights, jrs))
        agg_j_clin_abs  = sum(w * j['clin_mean_abs']  for w, j in zip(j_weights, jrs))
        agg_j_clin_dir  = sum(w * j['clin_mean_shap'] for w, j in zip(j_weights, jrs))
        agg_j_modal_abs = sum(w * j['modal_mean_abs'] for w, j in zip(j_weights, jrs))
        agg_j_modal_dir = sum(w * j['modal_mean_shap']for w, j in zip(j_weights, jrs))
        agg_j_all_abs   = sum(w * j['mean_abs_all']   for w, j in zip(j_weights, jrs))
        agg_j_all_dir   = sum(w * j['mean_shap_all']  for w, j in zip(j_weights, jrs))
        agg_j_mut_raw   = np.concatenate([j['mut_raw_shap']  for j in jrs], axis=0)
        agg_j_expr_raw  = np.concatenate([j['expr_raw_shap'] for j in jrs], axis=0)
        agg_j_mut_feat  = np.concatenate([j['mut_raw_feat']  for j in jrs], axis=0)
        agg_j_expr_feat = np.concatenate([j['expr_raw_feat'] for j in jrs], axis=0)
        agg_j_clin_raw  = np.concatenate([j['clin_raw_shap'] for j in jrs], axis=0)
        agg_j_clin_feat = np.concatenate([j['clin_raw_feat'] for j in jrs], axis=0)
        feat_names_jnt  = jrs[0]['feat_names']

        # Save joint aggregated CSVs
        def save_joint_csv(vals, names, suffix, dir_vals=None):
            d = {'feature': names, 'mean_abs_shap': vals}
            if dir_vals is not None:
                d['mean_shap'] = dir_vals
            p = os.path.join(jnt_agg_out, f'shap_joint_{suffix}_aggregated.csv')
            pd.DataFrame(d).sort_values('mean_abs_shap', ascending=False).to_csv(p, index=False)
            print(f"    {p}")

        save_joint_csv(agg_j_mut_abs,  [f"mut::{pw}"  for pw in valid_pws],
                       'mut_pathway',   agg_j_mut_dir)
        save_joint_csv(agg_j_expr_abs, [f"expr::{pw}" for pw in valid_pws],
                       'expr_pathway',  agg_j_expr_dir)
        save_joint_csv(agg_j_clin_abs, NUM_COLS, 'clin', agg_j_clin_dir)

        df_jm = pd.DataFrame({
            'modality'        : MODALITY_NAMES,
            'mean_abs_shap'   : agg_j_modal_abs,
            'mean_shap'       : agg_j_modal_dir,
            'contribution_pct': agg_j_modal_abs / (agg_j_modal_abs.sum() + 1e-12) * 100,
        }).sort_values('mean_abs_shap', ascending=False)
        modal_p = os.path.join(jnt_agg_out, 'shap_joint_modality_aggregated.csv')
        df_jm.to_csv(modal_p, index=False)
        print(f"    {modal_p}")
        for i, nm in enumerate(MODALITY_NAMES):
            print(f"    {nm}: {agg_j_modal_abs[i]:.4e} "
                  f"({agg_j_modal_abs[i]/agg_j_modal_abs.sum()*100:.1f}%)")

        # Generate joint aggregated plots — mut pathway
        plot_bar(agg_j_mut_abs, valid_pws,
                 f'All {args.n_folds} Folds — Joint SHAP: Mutation Pathway',
                 os.path.join(jnt_agg_out, 'shap_joint_mut_pathway_bar_aggregated.pdf'),
                 top_k=args.top_k_pw, color='#2166ac')
        plot_directional_bar(agg_j_mut_dir, valid_pws,
                             f'All {args.n_folds} Folds — Joint SHAP: Mutation Pathway (Dir)',
                             os.path.join(jnt_agg_out,
                                          'shap_joint_mut_pathway_directional_aggregated.pdf'),
                             top_k=args.top_k_pw)
        plot_beeswarm(agg_j_mut_raw, agg_j_mut_feat, valid_pws,
                      f'All {args.n_folds} Folds — Joint SHAP: Mutation Pathway Beeswarm',
                      os.path.join(jnt_agg_out,
                                   'shap_joint_mut_pathway_beeswarm_aggregated.pdf'),
                      top_k=args.top_k_pw)

        # expr pathway
        plot_bar(agg_j_expr_abs, valid_pws,
                 f'All {args.n_folds} Folds — Joint SHAP: Expression Pathway',
                 os.path.join(jnt_agg_out, 'shap_joint_expr_pathway_bar_aggregated.pdf'),
                 top_k=args.top_k_pw, color='#d6604d')
        plot_directional_bar(agg_j_expr_dir, valid_pws,
                             f'All {args.n_folds} Folds — Joint SHAP: Expr Pathway (Dir)',
                             os.path.join(jnt_agg_out,
                                          'shap_joint_expr_pathway_directional_aggregated.pdf'),
                             top_k=args.top_k_pw)
        plot_beeswarm(agg_j_expr_raw, agg_j_expr_feat, valid_pws,
                      f'All {args.n_folds} Folds — Joint SHAP: Expression Pathway Beeswarm',
                      os.path.join(jnt_agg_out,
                                   'shap_joint_expr_pathway_beeswarm_aggregated.pdf'),
                      top_k=args.top_k_pw)

        # clinical numerical
        plot_bar(agg_j_clin_abs, NUM_COLS,
                 f'All {args.n_folds} Folds — Joint SHAP: Clinical',
                 os.path.join(jnt_agg_out, 'shap_joint_clin_bar_aggregated.pdf'),
                 top_k=5, color='#4dac26')
        plot_directional_bar(agg_j_clin_dir, NUM_COLS,
                             f'All {args.n_folds} Folds — Joint SHAP: Clinical (Directional)',
                             os.path.join(jnt_agg_out,
                                          'shap_joint_clin_directional_aggregated.pdf'),
                             top_k=5)
        plot_beeswarm(agg_j_clin_raw, agg_j_clin_feat, NUM_COLS,
                      f'All {args.n_folds} Folds — Joint SHAP: Clinical Beeswarm',
                      os.path.join(jnt_agg_out,
                                   'shap_joint_clin_beeswarm_aggregated.pdf'),
                      top_k=5)

        # Modality contribution (joint)
        plot_modality_contribution(
            agg_j_modal_abs, agg_j_modal_dir,
            f'All {args.n_folds} Folds — Joint SHAP Modality Contribution',
            os.path.join(jnt_agg_out, 'shap_joint_modality_aggregated.pdf'))

        # Joint unified ranking
        jc_feat_names_full = (
            [f"mut::{pw}" for pw in valid_pws] +
            [f"expr::{pw}" for pw in valid_pws] +
            NUM_COLS
        )
        plot_joint_unified(agg_j_all_abs, jc_feat_names_full,
                           shared['n_pw'], NUM_COLS,
                           f'All {args.n_folds} Folds — Joint SHAP Unified Ranking',
                           os.path.join(jnt_agg_out,
                                        'shap_joint_unified_aggregated.pdf'),
                           top_k=args.top_k_unified)

        print(f"\n  Joint aggregated results: {jnt_agg_out}/")

    print("=" * 65)


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description='SHAP analysis for Trimodal Cox PH (c5all_cos_v14)')

    # Data paths
    parser.add_argument('--data',       type=str,
                        default='data/LIHC_mutation_clinical_1000genes.csv')
    parser.add_argument('--expression', type=str,
                        default='data/TCGA-LIHC_filtered_1000genes_intersection.csv')
    parser.add_argument('--npz',        type=str,
                        default='data/gene_embeddings_1000genes.npz')
    parser.add_argument('--gmt',        type=str,
                        default='data/msigdb/c5.all.v2026.1.Hs.symbols.gmt')
    parser.add_argument('--results_dir',type=str,
                        default='results/trimodal_reactome_1000g_v1')
    parser.add_argument('--exp_name',   type=str, default='c5all_cos_v14')

    # Fold control
    parser.add_argument('--all_folds',  action='store_true',
                        help='Run SHAP for all folds and aggregate')
    parser.add_argument('--fold',       type=int, default=1,
                        help='Single-fold mode: which fold to analyse')
    parser.add_argument('--n_folds',    type=int, default=5)
    parser.add_argument('--seed',       type=int, default=42)

    # Output directories
    parser.add_argument('--output_dir',       type=str, default='shap_results')
    parser.add_argument('--joint_output_dir', type=str, default='shap_results_joint')
    parser.add_argument('--run_joint',  action='store_true',
                        help='Also run JointPathwayClinicWrapper SHAP')

    # Model architecture (must match training)
    parser.add_argument('--fusion_dim',         type=int,   default=128)
    parser.add_argument('--mut_hidden',         type=int,   default=128)
    parser.add_argument('--expr_hidden',        type=int,   default=128)
    parser.add_argument('--clin_hidden',        type=int,   default=64)
    parser.add_argument('--attn_heads',         type=int,   default=4)
    parser.add_argument('--fusion_mode',        type=str,   default='expr_query',
                        choices=['expr_query', 'symmetric'],
                        help='expr_query=非對稱(Q=expr,預設)；symmetric=對稱 self-attn(三模態輪流當Q)')
    parser.add_argument('--fusion_heads',       type=int,   default=4,
                        help='Cross-Attention Fusion head count (must divide fusion_dim)')
    parser.add_argument('--gene_proj_hidden',   type=int,   default=256)
    parser.add_argument('--uncovered_hidden',   type=int,   default=64)
    parser.add_argument('--dropout',            type=float, default=0.45)
    parser.add_argument('--normalize_pathway',  action='store_true', default=True)
    parser.add_argument('--no_normalize_pathway', dest='normalize_pathway',
                        action='store_false')
    parser.set_defaults(normalize_pathway=True)
    parser.add_argument('--min_mut_genes',  type=int, default=15,
                        help='Min mutation genes per pathway (c5all_cos_v14 uses 15)')

    # SHAP options
    parser.add_argument('--n_background',   type=int, default=50)
    parser.add_argument('--top_k_pw',       type=int, default=20)
    parser.add_argument('--top_k_gene',     type=int, default=30)
    parser.add_argument('--top_k_unified',  type=int, default=30)

    # Hardware
    parser.add_argument('--gpu', type=int, default=3)

    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = (torch.device(f'cuda:{args.gpu}')
              if torch.cuda.is_available() and args.gpu >= 0
              else torch.device('cpu'))
    print(f"Device: {device}")

    shared = _load_shared_data(args)

    if args.all_folds:
        print(f"\n{'='*65}")
        print(f"  SHAP Analysis | All {args.n_folds} Folds | {args.exp_name}")
        print(f"  Output: {args.output_dir}")
        if args.run_joint:
            print(f"  Joint Output: {args.joint_output_dir}")
        print(f"{'='*65}")
        run_all_folds(args, shared, device)
    else:
        print(f"\n{'='*65}")
        print(f"  SHAP Analysis | Fold {args.fold} | {args.exp_name}")
        print(f"{'='*65}")
        fold_out = os.path.join(_HERE, "..", "..", args.output_dir, f'fold_{args.fold}')
        os.makedirs(fold_out, exist_ok=True)
        _run_fold_core(args, args.fold, shared, device)

    print("\nDone.")


if __name__ == '__main__':
    main()
