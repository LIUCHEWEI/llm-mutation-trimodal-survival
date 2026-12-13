# -*- coding: utf-8 -*-
"""
03_train_cross_attn_fusion.py
=======================================
TCGA-LIHC 三模態 Pathway Cox 生存預測模型 — Cross-Attention Fusion 版本

三個 modality：
  1. Mutation  : LLM gene embeddings [N, 1000, 1024] → MSigDB pathway encoder → z_mut  [N, F]
  2. Expression: RNA-seq 表現量     [N, 1000]        → MSigDB pathway encoder → z_expr [N, F]
  3. Clinical  : 類別+數值特徵       [N, 45]          → Deep MLP              → z_clin [N, F]

Pathway Encoder 架構（self-attention 版）：
  gene/expr → pathway mask aggregation → [B, N_pathways, hidden]
  → Multi-Head Self-Attention (Q=K=V, cross-pathway interaction)
  → Residual + LayerNorm → FFN → Residual + LayerNorm
  → Mean Pooling → [B, hidden]

Cross-Attention Fusion（取代 Ilse Gated Attention）：
  Q   = z_expr          [B, 1, D]   expression 作為主體，主動查詢
  K/V = [z_mut, z_clin] [B, 2, D]   mutation + covariates 作為參考

  h, attn_w = MHA(Q, K=H_kv, V=H_kv)    # attn_w [B, 1, 2]
  z_expr'   = LayerNorm(z_expr + h)       # residual
  z_fused   = LayerNorm(z_expr' + FFN(z_expr'))

  attn_w[:, 0, 0] = expression 對 mutation 的注意力
  attn_w[:, 0, 1] = expression 對 clinical 的注意力

執行方式：
    # 保守設定（fusion_heads=2）
    python 03_train_cross_attn_fusion.py \\
        --data       data/LIHC_mutation_clinical_1000genes.csv \\
        --expression data/TCGA-LIHC_filtered_1000genes_intersection.csv \\
        --npz        data/gene_embeddings_1000genes.npz \\
        --gmt        data/msigdb/c5.all.v2026.1.Hs.symbols.gmt \\
        --fusion_heads 2 \\
        --experiment cross_attn_expr_query_h2

    # 標準設定（fusion_heads=4）
    python 03_train_cross_attn_fusion.py \\
        --data       data/LIHC_mutation_clinical_1000genes.csv \\
        --expression data/TCGA-LIHC_filtered_1000genes_intersection.csv \\
        --npz        data/gene_embeddings_1000genes.npz \\
        --gmt        data/msigdb/c5.all.v2026.1.Hs.symbols.gmt \\
        --fusion_heads 4 \\
        --experiment cross_attn_expr_query_h4

    # 評估
    python 04_evaluate_results.py \\
        --results_dir results/cross_attn_expr_query_h4 \\
        --experiment  cross_attn_expr_query_h4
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

# pathway_encoders.py 位於 ../../common/
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common"))
from pathway_encoders import (
    build_pathway_masks,
    MutationPathwayEncoder,
    ExpressionPathwayEncoder,
    sanity_check,
)


# ============================================================
# 常數：特徵定義
# ============================================================

# LIHC top-1000 mutation genes（按 persistent mutation patient coverage 排序）
# 從 data/top1000_mutation_genes.txt 載入，與 00_prepare_embeddings.py 保持一致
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
    std = train_arr.std (axis=0, keepdims=True) + 1e-8
    return ((target_arr - mu) / std).astype(np.float32)


def three_way_intersect(df_mut, expr_path):
    df_expr      = pd.read_csv(expr_path, index_col=0, usecols=[0])
    expr_pid_set = set(pid[:12] for pid in df_expr.index.tolist())
    mut_pid_set  = set(df_mut['Patient ID'].astype(str))
    common       = mut_pid_set & expr_pid_set
    df_aligned   = df_mut[df_mut['Patient ID'].astype(str).isin(common)].reset_index(drop=True)
    print(f"  突變資料樣本   : {len(df_mut)}")
    print(f"  表現量資料樣本 : {len(expr_pid_set)}")
    print(f"  三方交集樣本   : {len(df_aligned)}")
    return df_aligned


def load_embeddings_from_npz(npz_path, patient_ids):
    if not os.path.exists(npz_path):
        raise FileNotFoundError(
            f"找不到 embedding NPZ: {npz_path}\n"
            "請先執行: python 00_prepare_embeddings.py"
        )
    print(f"  載入 NPZ: {npz_path}")
    data    = np.load(npz_path, allow_pickle=True)
    sample  = data[data.files[0]]
    emb_dim = sample.shape[1]
    assert sample.shape[0] == N_GENES
    print(f"  NPZ 樣本數: {len(data.files)}, shape per patient: [{N_GENES}, {emb_dim}]")

    out     = np.zeros((len(patient_ids), N_GENES, emb_dim), dtype=np.float32)
    missing = 0
    for i, pid in enumerate(patient_ids):
        if str(pid) in data:
            out[i] = data[str(pid)]
        else:
            missing += 1
    if missing:
        print(f"  ⚠  {missing} 個 patient 無 embedding（以 0 填補）")
    return out, emb_dim


def load_expression(expr_path, patient_ids):
    print(f"  載入表現量: {expr_path}")
    df_expr = pd.read_csv(expr_path, index_col=0)
    df_expr.index = df_expr.index.str[:12]
    df_expr.index.name = 'patient_id'

    if df_expr.index.duplicated().any():
        dup_counts = df_expr.index.value_counts()
        dup_counts = dup_counts[dup_counts > 1]
        print(f"  ⚠  偵測到重複 patient_id: {len(dup_counts)} 個（將以 mean 聚合）")
        df_expr = df_expr.groupby(level=0).mean()

    expr_genes = list(df_expr.columns)
    print(f"  表現量矩陣: {df_expr.shape[0]} 樣本 × {len(expr_genes)} 基因")

    out     = np.full((len(patient_ids), len(expr_genes)), np.nan, dtype=np.float32)
    missing = 0
    for i, pid in enumerate(patient_ids):
        if pid in df_expr.index:
            out[i] = df_expr.loc[pid].values.astype(np.float32)
        else:
            missing += 1
    if missing:
        print(f"  ⚠  {missing} 個 patient 無表現量（將以訓練集均值補缺）")
    return out, expr_genes


# ============================================================
# Clinical Encoder
# ============================================================

class ClinicalEncoder(nn.Module):
    """
    類別特徵用 Embedding，數值特徵直接拼接。
    類別：5 欄 × emb_dim=8 → 40 維
    數值特徵：直接拼接
    合計輸入：5×8 + 5 = 45 維 → Deep MLP → [B, output_dim]
    """

    def __init__(self, cat_cardinals: dict, num_dim: int,
                 cat_emb_dim: int = 8, hidden_dim: int = 64,
                 output_dim: int = 128, dropout: float = 0.3):
        super().__init__()
        self.cat_embs = nn.ModuleList([
            nn.Embedding(card, cat_emb_dim) for card in cat_cardinals.values()
        ])
        in_dim = len(cat_cardinals) * cat_emb_dim + num_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
        )

    def forward(self, cat_feat: torch.Tensor, num_feat: torch.Tensor) -> torch.Tensor:
        embs = [emb(cat_feat[:, i]) for i, emb in enumerate(self.cat_embs)]
        x    = torch.cat(embs + [num_feat], dim=1)
        return self.mlp(x)


# ============================================================
# Cross-Attention Fusion（Q=Expression, K/V=Mutation+Clinical）
# ============================================================

class TrimodalCrossAttnFusion(nn.Module):
    """
    非對稱 Cross-Attention Fusion：
      Q   = z_expr          [B, 1, D]   expression 作為主體，主動查詢
      K/V = [z_mut, z_clin] [B, 2, D]   mutation + covariates 作為參考

    架構（標準 Transformer Decoder Block，單層）：
      H_kv = stack([z_mut, z_clin])               [B, 2, D]
      Q    = z_expr.unsqueeze(1)                   [B, 1, D]
      h, attn_w = MHA(Q=Q, K=H_kv, V=H_kv)       [B, 1, D]，attn_w [B, 1, 2]
      z_expr' = LayerNorm(z_expr + h.squeeze(1))   [B, D]（residual）
      z_fused = LayerNorm(z_expr' + FFN(z_expr'))  [B, D]

    attn_stats 中：
      attn_mut  = expression 對 mutation 的平均注意力（attn_w[:, 0, 0]）
      attn_clin = expression 對 clinical 的平均注意力（attn_w[:, 0, 1]）
      attn_expr = 0.0（expr 是 Q，不是 K，佔位保持 key 相容性）
    """

    def __init__(self, fusion_dim: int, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        assert fusion_dim % n_heads == 0, (
            f"fusion_dim ({fusion_dim}) 必須可被 n_heads ({n_heads}) 整除"
        )
        # Cross-Attention：Q 來自 expression，K/V 來自 mutation + clinical
        self.cross_attn = nn.MultiheadAttention(
            embed_dim  = fusion_dim,
            num_heads  = n_heads,
            dropout    = dropout,
            batch_first= True,
        )
        self.norm1 = nn.LayerNorm(fusion_dim)

        # FFN（對 expression-enhanced representation 做非線性變換）
        self.ffn = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim * 2, fusion_dim),
        )
        self.norm2 = nn.LayerNorm(fusion_dim)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, z_mut: torch.Tensor, z_expr: torch.Tensor,
                z_clin: torch.Tensor):
        """
        Parameters
        ----------
        z_mut, z_expr, z_clin : [B, fusion_dim]
            注意：參數順序與 Ilse 版完全相同，角色分配在內部決定。

        Returns
        -------
        z_fused    : [B, fusion_dim]
        attn_stats : dict  — 與原 gate_stats 相同 key 名稱（向下相容）
        """
        # K/V：stack mutation + clinical → [B, 2, D]
        H_kv = torch.stack([z_mut, z_clin], dim=1)

        # Q：expression → [B, 1, D]
        Q = z_expr.unsqueeze(1)

        # Cross-Attention：expression 查詢 mutation + clinical
        # attn_w shape：[B, 1, 2]（1 個 query token，2 個 key tokens）
        h, attn_w = self.cross_attn(Q, H_kv, H_kv,
                                    need_weights=True,
                                    average_attn_weights=True)

        # Residual + LayerNorm（Post-LN 格式）
        z_expr_enhanced = self.norm1(z_expr + h.squeeze(1))   # [B, D]

        # FFN + Residual + LayerNorm
        z_fused = self.norm2(z_expr_enhanced + self.ffn(z_expr_enhanced))  # [B, D]

        # Stats：attn_w[:, 0, 0] = expression→mutation 的注意力
        #         attn_w[:, 0, 1] = expression→clinical 的注意力
        a = attn_w.detach().squeeze(1)   # [B, 2]
        a_mean = a.mean(dim=0)           # [2]
        a_std  = a.std (dim=0)           # [2]

        attn_stats = {
            'attn_mut'     : float(a_mean[0].item()),
            'attn_clin'    : float(a_mean[1].item()),
            'attn_expr'    : 0.0,          # expr 是 Q，不參與 K/V 競爭，佔位
            'attn_mut_std' : float(a_std[0].item()),
            'attn_clin_std': float(a_std[1].item()),
            'attn_expr_std': 0.0,
        }
        return z_fused, attn_stats


# ============================================================
# Symmetric Self-Attention Fusion（架構完整性 ablation 對照組）
# ============================================================

class TrimodalSymmetricAttnFusion(nn.Module):
    """
    對稱 Self-Attention Fusion —— 「三模態輪流當 Q」的精確等價。

    讓 mut / expr / clin 各自當一次 Q 且 attend 全部三者，就是一層 3-token
    self-attention（Q=K=V），共用一組 MHA/FFN 權重（不是三組獨立），最省最穩。

      H   = stack([z_mut, z_expr, z_clin])        [B, 3, D]
      h, attn_w = MHA(Q=H, K=H, V=H)              [B, 3, D]，attn_w [B, 3, 3]
      H'  = LayerNorm(H + h)                        (Post-LN residual)
      H'' = LayerNorm(H' + FFN(H'))                per-token FFN
      z_fused = concat(H''[:,0], H''[:,1], H''[:,2])   [B, 3D]

    與 expr-query 版的唯一差異就是 fusion 的對稱/非對稱；其餘（殘差、LN、FFN、
    heads、dropout）刻意對齊，讓 ablation 差異能歸因到「輪流當 Q」本身。

    attn_stats（維持與 expr-query 版相同 key，向下相容）：
      attn_{mut,expr,clin} = 各模態「被注意到」的平均權重
                             （對 query 維取平均 → column-mean over 3 queries）。
      三者相加 = 1（每個 query row softmax=1，3 row 的 column-mean 總和=1）。
      與 expr-query 版不同：expr 不再是佔位 0，三者皆有語意。
    """

    def __init__(self, fusion_dim: int, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        assert fusion_dim % n_heads == 0, (
            f"fusion_dim ({fusion_dim}) 必須可被 n_heads ({n_heads}) 整除"
        )
        # 命名為 self.attn（非 'self_attn'）以避免被 optimizer 的
        # `'self_attn' in name` 分組誤抓進 pathway-encoder 的 2× weight-decay 群組，
        # 與 expr-query 版的 self.cross_attn 待遇一致（皆落在 other_params）。
        self.attn = nn.MultiheadAttention(
            embed_dim  = fusion_dim,
            num_heads  = n_heads,
            dropout    = dropout,
            batch_first= True,
        )
        self.norm1 = nn.LayerNorm(fusion_dim)

        self.ffn = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim * 2, fusion_dim),
        )
        self.norm2 = nn.LayerNorm(fusion_dim)

        # risk head 需要知道輸出維度（concat 三模態 → 3D）
        self.out_dim = fusion_dim * 3

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, z_mut: torch.Tensor, z_expr: torch.Tensor,
                z_clin: torch.Tensor):
        """
        Parameters
        ----------
        z_mut, z_expr, z_clin : [B, fusion_dim]
            參數順序與 Ilse / expr-query 版完全相同。

        Returns
        -------
        z_fused    : [B, 3 * fusion_dim]  （concat 三模態強化後表徵）
        attn_stats : dict  — 與 expr-query 版相同 key 名稱（向下相容）
        """
        # 順序固定 [mut, expr, clin] —— 與 attn_stats 的 key 對應
        H = torch.stack([z_mut, z_expr, z_clin], dim=1)          # [B, 3, D]

        # Self-Attention：Q=K=V=H（三模態輪流當 Q、attend 全部）
        # attn_w shape：[B, 3, 3] = [B, query, key]
        h, attn_w = self.attn(H, H, H, need_weights=True,
                              average_attn_weights=True)

        H = self.norm1(H + h)                                    # [B, 3, D]
        H = self.norm2(H + self.ffn(H))                          # [B, 3, D]
        z_fused = H.reshape(H.size(0), -1)                       # [B, 3D]

        # 各模態「被注意到」的平均權重：對 query 維(dim=1)取平均 → [B, 3]（indexed by key）
        a = attn_w.detach().mean(dim=1)   # [B, 3]，順序 [mut, expr, clin]
        a_mean = a.mean(dim=0)            # [3]
        a_std  = a.std (dim=0)            # [3]

        attn_stats = {
            'attn_mut'     : float(a_mean[0].item()),
            'attn_expr'    : float(a_mean[1].item()),
            'attn_clin'    : float(a_mean[2].item()),
            'attn_mut_std' : float(a_std[0].item()),
            'attn_expr_std': float(a_std[1].item()),
            'attn_clin_std': float(a_std[2].item()),
        }
        return z_fused, attn_stats


# ============================================================
# Full Trimodal Cox Model
# ============================================================

class TrimodalCoxModel(nn.Module):
    """
    三模態 Pathway Cox 生存預測模型。
    Pathway encoder：multi-head self-attention（n_heads 可調）。
    Fusion：Cross-Attention（Q=Expression, K/V=Mutation+Clinical）。
    """

    def __init__(self, emb_dim: int, masks: dict, cat_cardinals: dict,
                 mut_hidden: int = 64, expr_hidden: int = 64,
                 clin_hidden: int = 64, fusion_dim: int = 128,
                 dropout: float = 0.3, n_heads: int = 2,
                 fusion_heads: int = 4,
                 gene_proj_hidden: int = 256,
                 uncovered_hidden: int = 64,
                 normalize_pathway: bool = True,
                 mut_grad_scale: float = 1.0,
                 mut_aggregation: str = 'weighted_mean',
                 agg_proj_dim: int = None,
                 agg_n_heads: int = 4,
                 use_aux_heads: bool = False,
                 fusion_mode: str = 'expr_query'):
        super().__init__()
        self.mut_grad_scale = mut_grad_scale
        self.use_aux_heads  = use_aux_heads
        self.fusion_mode    = fusion_mode

        aggregator_kwargs = None
        if mut_aggregation != 'weighted_mean':
            aggregator_kwargs = {
                'proj_dim': agg_proj_dim if agg_proj_dim is not None else mut_hidden,
                'n_heads':  agg_n_heads,
            }

        self.mut_encoder  = MutationPathwayEncoder(
            emb_dim=emb_dim, masks=masks,
            hidden_dim=mut_hidden, output_dim=fusion_dim,
            dropout=dropout, n_heads=n_heads,
            gene_proj_hidden=gene_proj_hidden,
            uncovered_hidden=uncovered_hidden,
            normalize_pathway=normalize_pathway,
            aggregation=mut_aggregation,
            aggregator_kwargs=aggregator_kwargs)

        self.expr_encoder = ExpressionPathwayEncoder(
            masks=masks,
            hidden_dim=expr_hidden, output_dim=fusion_dim,
            dropout=dropout, n_heads=n_heads,
            uncovered_hidden=uncovered_hidden,
            normalize_pathway=normalize_pathway)

        self.clin_encoder = ClinicalEncoder(
            cat_cardinals=cat_cardinals, num_dim=len(NUM_COLS),
            cat_emb_dim=8, hidden_dim=clin_hidden,
            output_dim=fusion_dim, dropout=dropout)

        # G: fusion 前對 z_mut 做 LayerNorm，穩定突變訊號的 scale
        self.mut_norm = nn.LayerNorm(fusion_dim)

        # Fusion：expr_query（非對稱，預設）或 symmetric（對稱 self-attn，ablation 對照）
        if fusion_mode == 'symmetric':
            self.fusion = TrimodalSymmetricAttnFusion(
                fusion_dim=fusion_dim, n_heads=fusion_heads, dropout=dropout)
            risk_in = self.fusion.out_dim          # 3 * fusion_dim（concat 三模態）
        elif fusion_mode == 'expr_query':
            self.fusion = TrimodalCrossAttnFusion(
                fusion_dim=fusion_dim, n_heads=fusion_heads, dropout=dropout)
            risk_in = fusion_dim                   # 單一強化後 expr 向量
        else:
            raise ValueError(
                f"未知 fusion_mode='{fusion_mode}'（可用：expr_query / symmetric）")

        # Fusion 輸出直接進 risk head（不額外 projection）
        self.risk_head = nn.Sequential(
            nn.Linear(risk_in, fusion_dim // 2),
            nn.LayerNorm(fusion_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(fusion_dim // 2, 1),
        )

        # Q2 Stage 1：深監督 aux Cox heads（各模態表徵 → 風險分數），梯度不 detach。
        # Track C：在 expr-as-query fusion 上做與對稱 fusion 同樣的 Stage 1，做 fusion ablation。
        if use_aux_heads:
            self.aux_head_mut  = nn.Linear(fusion_dim, 1)
            self.aux_head_expr = nn.Linear(fusion_dim, 1)
            self.aux_head_clin = nn.Linear(fusion_dim, 1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, gene_emb, expr, cat_feat, num_feat, need_weights=False,
                return_aux=False):
        z_mut,  pw_att_m = self.mut_encoder (gene_emb, need_weights=need_weights)
        z_expr, pw_att_e = self.expr_encoder(expr, need_weights=need_weights)
        z_clin           = self.clin_encoder (cat_feat, num_feat)

        # G: LayerNorm 穩定突變訊號 scale；訓練時若 mut_grad_scale≠1 則放大梯度
        z_mut = self.mut_norm(z_mut)
        if self.training and self.mut_grad_scale != 1.0:
            z_mut = z_mut.clone()
            z_mut.register_hook(lambda g: g * self.mut_grad_scale)

        z_fused, gate_stats = self.fusion(z_mut, z_expr, z_clin)
        risk = self.risk_head(z_fused).squeeze(-1)   # [B]

        # Q2 Stage 1：opt-in aux（預設關 → 7-tuple 與舊版相同，既有呼叫端不受影響）
        if return_aux and self.use_aux_heads:
            aux = {
                'mut' : self.aux_head_mut (z_mut ).squeeze(-1),
                'expr': self.aux_head_expr(z_expr).squeeze(-1),
                'clin': self.aux_head_clin(z_clin).squeeze(-1),
            }
            return risk, z_mut, z_expr, z_clin, pw_att_m, pw_att_e, gate_stats, aux

        return risk, z_mut, z_expr, z_clin, pw_att_m, pw_att_e, gate_stats


# ============================================================
# Loss & Metrics
# ============================================================

def cox_ph_loss(risk: torch.Tensor, time: torch.Tensor,
                event: torch.Tensor) -> torch.Tensor:
    """Breslow 近似 Cox PH 部分似然（Full-Batch）。"""
    order      = torch.argsort(time, descending=True)
    risk_s     = risk[order]
    event_s    = event[order]
    log_cumsum = torch.logcumsumexp(risk_s, dim=0)
    loss = -((risk_s - log_cumsum) * event_s).sum() / (event_s.sum() + 1e-8)
    return loss


@torch.no_grad()
def compute_cindex(risk: torch.Tensor, time: torch.Tensor,
                   event: torch.Tensor) -> float:
    r, t, e = risk.cpu().numpy(), time.cpu().numpy(), event.cpu().numpy()
    if e.sum() == 0:
        return 0.5
    try:
        return float(concordance_index(t, -r, e))
    except Exception:
        return 0.5


def smooth_ema(vals: list, alpha: float = 0.1) -> list:
    if not vals:
        return vals
    s = [vals[0]]
    for v in vals[1:]:
        s.append(alpha * v + (1 - alpha) * s[-1])
    return s


# ============================================================
# Training Loop (single fold)
# ============================================================

def train_fold(fold, train_data, val_data, cat_cardinals, emb_dim,
               masks, config, exp_name):
    device = config['device']
    n_tr   = train_data['gene'].shape[0]
    n_va   = val_data  ['gene'].shape[0]
    print(f"\n{'='*70}")
    print(f"Fold {fold}/{config['n_folds']}  |  train={n_tr}  val={n_va}")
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

    model = TrimodalCoxModel(
        emb_dim=emb_dim, masks=masks, cat_cardinals=cat_cardinals,
        mut_hidden=config['mut_hidden'], expr_hidden=config['expr_hidden'],
        clin_hidden=config['clin_hidden'], fusion_dim=config['fusion_dim'],
        dropout=config['dropout'], n_heads=config['n_heads'],
        fusion_heads=config['fusion_heads'],
        gene_proj_hidden=config['gene_proj_hidden'],
        uncovered_hidden=config['uncovered_hidden'],
        normalize_pathway=config['normalize_pathway'],
        mut_grad_scale=config['mut_grad_scale'],
        mut_aggregation=config['mut_aggregation'],
        agg_proj_dim=config['agg_proj_dim'],
        agg_n_heads=config['agg_n_heads'],
        use_aux_heads=config.get('aux_weight', 0.0) > 0.0,
        fusion_mode=config.get('fusion_mode', 'expr_query'),
    ).to(device)

    if fold == 1:
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        ratio    = n_tr / n_params
        warn     = '  -- 低，注意 overfitting' if ratio < 0.005 else ''
        print(f"\n  模型參數數  : {n_params:,}")
        print(f"  樣本/參數比 : {ratio:.5f}{warn}")
        print(f"  Pathway attn heads : {config['n_heads']} "
              f"(每 head {config['mut_hidden'] // config['n_heads']} dim)")
        print(f"  Fusion heads ({config.get('fusion_mode', 'expr_query')}): "
              f"{config['fusion_heads']}\n")

    # E: pathway self-attention weights 使用 2× weight_decay 防止 attention collapse
    attn_param_ids = {
        id(p) for n, p in model.named_parameters() if 'self_attn' in n
    }
    attn_params  = [p for p in model.parameters() if id(p) in attn_param_ids]
    other_params = [p for p in model.parameters() if id(p) not in attn_param_ids]
    optimizer = torch.optim.AdamW([
        {'params': other_params, 'weight_decay': config['weight_decay']},
        {'params': attn_params,  'weight_decay': config['weight_decay'] * 2.0},
    ], lr=config['lr'])

    if config.get('lr_schedule', 'plateau') == 'cosine':
        # SequentialLR：先 LinearLR warmup，再接 CosineAnnealingWarmRestarts
        # 用 SequentialLR 確保兩個 scheduler 的 base_lrs 互不干擾
        _warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, end_factor=1.0,
            total_iters=config['warmup_epochs'])
        _cosine = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=config.get('cosine_t0', 50), T_mult=2, eta_min=1e-6)
        combined_sched = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[_warmup, _cosine],
            milestones=[config['warmup_epochs']])
        warmup_sched  = None
        cosine_sched  = None
        plateau_sched = None
    else:
        combined_sched = None
        warmup_sched = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, end_factor=1.0,
            total_iters=config['warmup_epochs'])
        cosine_sched = None
        plateau_sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=config['scheduler_factor'],
            patience=config['scheduler_patience'], min_lr=1e-6)

    tr_losses, tr_cis, va_losses, va_cis = [], [], [], []
    best_ci, best_epoch, best_gate = 0.0, 0, None
    patience_cnt = 0

    batch_size = config.get('batch_size', n_tr)

    # Q2 Stage 1：aux 深監督（Track C：expr-as-query fusion 上做同樣 Stage 1）
    aux_weight  = config.get('aux_weight', 0.0)
    aux_decay   = config.get('aux_decay', None)
    use_aux     = aux_weight > 0.0 and getattr(model, 'use_aux_heads', False)
    best_aux_ci = None

    def _aux_weight_at(ep):
        if aux_decay is None:
            return aux_weight
        frac = min(max((ep - 1) / max(config['epochs'] - 1, 1), 0.0), 1.0)
        return aux_weight + (aux_decay - aux_weight) * frac

    for epoch in range(1, config['epochs'] + 1):
        # ── Train（mini-batch forward, full-batch Cox loss）───
        model.train()
        optimizer.zero_grad(set_to_none=True)

        # 訓練時對 gene embedding 加入小幅高斯雜訊（正則化，抑制 LLM embedding 過擬合）
        gene_noise_std = config.get('gene_noise_std', 0.0)
        if gene_noise_std > 0:
            gene_input = tr['gene'] + gene_noise_std * torch.randn_like(tr['gene'])
        else:
            gene_input = tr['gene']

        if batch_size >= n_tr:
            # Full batch（向下相容）
            if use_aux:
                risk, *_, gate_stats, aux = model(
                    gene_input, tr['expr'], tr['cat'], tr['num'], return_aux=True)
                loss = cox_ph_loss(risk, tr['time'], tr['event'])
                lam = _aux_weight_at(epoch)
                aux_loss = (cox_ph_loss(aux['mut'],  tr['time'], tr['event'])
                          + cox_ph_loss(aux['expr'], tr['time'], tr['event'])
                          + cox_ph_loss(aux['clin'], tr['time'], tr['event']))
                loss = loss + lam * aux_loss
            else:
                risk, *_, gate_stats = model(gene_input, tr['expr'], tr['cat'], tr['num'])
                loss = cox_ph_loss(risk, tr['time'], tr['event'])
        else:
            # Mini-batch forward with gradient checkpointing
            # → concat risk scores → Cox loss on full batch
            # checkpoint 在 forward 時釋放中間 activation，backward 時逐批重算
            all_risks = []
            aux_acc = {'mut': [], 'expr': [], 'clin': []} if use_aux else None
            indices = torch.randperm(n_tr, device=device)
            for start in range(0, n_tr, batch_size):
                idx = indices[start:start + batch_size]
                if use_aux:
                    r_mb, *_, g_mb, a_mb = grad_checkpoint(
                        model, gene_input[idx], tr['expr'][idx],
                        tr['cat'][idx], tr['num'][idx],
                        use_reentrant=False, return_aux=True)
                    for k in aux_acc:
                        aux_acc[k].append(a_mb[k])
                else:
                    r_mb, *_, g_mb = grad_checkpoint(
                        model, gene_input[idx], tr['expr'][idx],
                        tr['cat'][idx], tr['num'][idx],
                        use_reentrant=False)
                all_risks.append(r_mb)
            risk       = torch.cat(all_risks, dim=0)        # [n_tr]
            gate_stats = g_mb                                # last mini-batch（近似）
            t_perm = tr['time'][indices]
            e_perm = tr['event'][indices]
            loss = cox_ph_loss(risk, t_perm, e_perm)
            if use_aux:
                lam = _aux_weight_at(epoch)
                aux_loss = sum(
                    cox_ph_loss(torch.cat(aux_acc[k], dim=0), t_perm, e_perm)
                    for k in ('mut', 'expr', 'clin'))
                loss = loss + lam * aux_loss

        # L2 risk 正則化：防止 risk score 極端化，改善 fold 間穩定性
        risk_l2 = config.get('risk_l2', 0.0)
        if risk_l2 > 0:
            loss = loss + risk_l2 * risk.pow(2).mean()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config['grad_clip'])
        optimizer.step()
        tr_losses.append(loss.item())
        tr_cis.append(compute_cindex(risk.detach(),
                                     tr['time'] if batch_size >= n_tr else tr['time'][indices],
                                     tr['event'] if batch_size >= n_tr else tr['event'][indices]))

        # ── Validate（mini-batch forward for memory safety）──
        model.eval()
        aux_ci = None
        with torch.no_grad():
            if batch_size >= n_va:
                if use_aux:
                    v_risk, *_, v_gate, v_aux = model(
                        va['gene'], va['expr'], va['cat'], va['num'], return_aux=True)
                    aux_ci = {k: compute_cindex(v_aux[k], va['time'], va['event'])
                              for k in ('mut', 'expr', 'clin')}
                else:
                    v_risk, *_, v_gate = model(va['gene'], va['expr'], va['cat'], va['num'])
            else:
                v_risks = []
                v_aux_acc = {'mut': [], 'expr': [], 'clin': []} if use_aux else None
                for start in range(0, n_va, batch_size):
                    end = min(start + batch_size, n_va)
                    if use_aux:
                        vr, *_, vg, va_mb = model(
                            va['gene'][start:end], va['expr'][start:end],
                            va['cat'][start:end],  va['num'][start:end],
                            return_aux=True)
                        for k in v_aux_acc:
                            v_aux_acc[k].append(va_mb[k])
                    else:
                        vr, *_, vg = model(
                            va['gene'][start:end], va['expr'][start:end],
                            va['cat'][start:end],  va['num'][start:end])
                    v_risks.append(vr)
                v_risk = torch.cat(v_risks, dim=0)
                v_gate = vg
                if use_aux:
                    aux_ci = {k: compute_cindex(torch.cat(v_aux_acc[k], dim=0),
                                                va['time'], va['event'])
                              for k in ('mut', 'expr', 'clin')}
            v_loss = cox_ph_loss(v_risk, va['time'], va['event']).item()
            v_ci   = compute_cindex(v_risk, va['time'], va['event'])
        va_losses.append(v_loss)
        va_cis.append(v_ci)

        if combined_sched is not None:
            combined_sched.step()
        elif epoch <= config['warmup_epochs']:
            warmup_sched.step()
        else:
            plateau_sched.step(v_ci)

        if epoch == 1 or epoch % 10 == 0:
            lr = optimizer.param_groups[0]['lr']
            aux_str = ''
            if aux_ci is not None:
                aux_str = (f"  aux_ci[m={aux_ci['mut']:.3f} "
                           f"e={aux_ci['expr']:.3f} c={aux_ci['clin']:.3f}]"
                           f" λ={_aux_weight_at(epoch):.3f}")
            if config.get('fusion_mode', 'expr_query') == 'symmetric':
                attn_str = (f"attn[mut={v_gate['attn_mut']:.3f} "
                            f"expr={v_gate['attn_expr']:.3f} "
                            f"clin={v_gate['attn_clin']:.3f}]")
            else:
                attn_str = (f"cross_attn[mut→{v_gate['attn_mut']:.3f} "
                            f"clin→{v_gate['attn_clin']:.3f}]")
            print(f"  Ep {epoch:4d} | loss={loss.item():.4f}  "
                  f"tr_ci={tr_cis[-1]:.4f}  val_ci={v_ci:.4f}  "
                  f"{attn_str}  lr={lr:.2e}{aux_str}")

        # ── Early stopping ───────────────────────────────────
        if v_ci > best_ci:
            best_ci, best_epoch, best_gate = v_ci, epoch, v_gate
            best_aux_ci = aux_ci
            patience_cnt = 0
            os.makedirs(f"{config['results_dir']}/models", exist_ok=True)
            torch.save(model.state_dict(),
                       f"{config['results_dir']}/models/{exp_name}_fold{fold}.pt")
        else:
            patience_cnt += 1
            if patience_cnt >= config['patience']:
                print(f"  Early stopping at epoch {epoch}")
                break

    print(f"\n  Fold {fold} Best Val C-index: {best_ci:.4f}  (epoch {best_epoch})")
    gs = best_gate
    if config.get('fusion_mode', 'expr_query') == 'symmetric':
        print(f"    SymAttn(received): mut={gs['attn_mut']:.3f}+-{gs['attn_mut_std']:.3f}  "
              f"expr={gs['attn_expr']:.3f}+-{gs['attn_expr_std']:.3f}  "
              f"clin={gs['attn_clin']:.3f}+-{gs['attn_clin_std']:.3f}  "
              f"(sum={gs['attn_mut']+gs['attn_expr']+gs['attn_clin']:.3f})")
    else:
        print(f"    CrossAttn(expr→): mut={gs['attn_mut']:.3f}+-{gs['attn_mut_std']:.3f}  "
              f"clin={gs['attn_clin']:.3f}+-{gs['attn_clin_std']:.3f}  "
              f"(sum={gs['attn_mut']+gs['attn_clin']:.3f})")
    if best_aux_ci is not None:
        print(f"    Aux single-modality val C-index: "
              f"mut={best_aux_ci['mut']:.4f}  expr={best_aux_ci['expr']:.4f}  "
              f"clin={best_aux_ci['clin']:.4f}")

    _plot_fold_curves(fold, tr_losses, tr_cis, va_losses, va_cis,
                      best_epoch, best_ci, config['results_dir'])

    return {
        'fold'        : fold,
        'best_c_index': best_ci,
        'best_epoch'  : best_epoch,
        'gate_stats'  : best_gate,
        'aux_cindex'  : best_aux_ci,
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

def _plot_fold_curves(fold, tr_loss, tr_ci, va_loss, va_ci,
                      best_ep, best_ci, results_dir):
    ep  = range(1, len(tr_loss) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(ep, smooth_ema(tr_loss), label='Train', color='steelblue', lw=2)
    axes[0].plot(ep, smooth_ema(va_loss), label='Val',   color='tomato',    lw=2)
    axes[0].set_ylabel('Cox Loss (EMA)')
    axes[0].set_xlabel('Epoch'); axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(ep, tr_ci, label='Train', color='steelblue', lw=1.5, alpha=0.7)
    axes[1].plot(ep, va_ci, label='Val',   color='tomato',    lw=1.5)
    axes[1].axhline(y=best_ci, color='green', ls='--', lw=1.5,
                    label=f'Best={best_ci:.4f}')
    axes[1].axvline(x=best_ep, color='orange', ls=':', alpha=0.7)
    axes[1].set_ylabel('C-index')
    axes[1].set_xlabel('Epoch'); axes[1].set_ylim(0, 1)
    axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.tight_layout()
    os.makedirs(f"{results_dir}/figures", exist_ok=True)
    plt.savefig(f"{results_dir}/figures/fold_{fold}_curves.pdf",
                bbox_inches='tight')
    plt.close()


def plot_summary(fold_results, results_dir, exp_name):
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    for ax, key, title, ylim in [
        (axes[0, 0], 'train_cindexes', 'Training C-Index',   (0.35, 0.95)),
        (axes[0, 1], 'val_cindexes',   'Validation C-Index', (0.20, 0.85)),
        (axes[1, 0], 'train_losses',   'Training Loss (EMA)',None),
        (axes[1, 1], 'val_losses',     'Validation Loss (EMA)', None),
    ]:
        all_vals = []
        for i, r in enumerate(fold_results):
            raw = r['history'][key]
            vals = smooth_ema(raw) if 'loss' in key else raw
            all_vals.extend(vals)
            ep = range(1, len(vals) + 1)
            lbl = (f"Fold {r['fold']} (best={r['best_c_index']:.4f}@{r['best_epoch']})"
                   if 'val_cindex' in key else f"Fold {r['fold']}")
            ax.plot(ep, vals, color=colors[i], lw=1.8, alpha=0.85, label=lbl)
            if 'val_cindex' in key:
                ax.plot(r['best_epoch'], r['best_c_index'],
                        marker='*', ms=12, color=colors[i], mec='black', mew=0.5)

        if ylim:
            ax.set_ylim(*ylim)
        else:
            rng = max(all_vals) - min(all_vals)
            ax.set_ylim(min(all_vals) - rng*0.03, max(all_vals) + rng*0.03)

        if 'val_cindex' in key:
            bests = [r['best_c_index'] for r in fold_results]
            ax.text(0.05, 0.95, f'Mean+-Std: {np.mean(bests):.4f}+-{np.std(bests):.4f}',
                    transform=ax.transAxes, fontsize=10, va='top',
                    bbox=dict(boxstyle='round', fc='wheat', alpha=0.88))

        ax.set_xlabel('Epoch'); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    plt.tight_layout()
    path = f"{results_dir}/figures/{exp_name}_all_folds_summary.pdf"
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  Summary plot: {path}")


def plot_gate_stats(fold_results, results_dir, exp_name):
    """
    繪製每個 fold 的 fusion attention weights。

    expr_query（非對稱）：attn_mut + attn_clin = 1（softmax over 2 K/V tokens），
        attn_expr = 0（expr 是 Q，不是 K/V，略過不畫），uniform 基準線 0.5。
    symmetric（對稱 self-attn）：畫 mut / expr / clin 三者「被注意到」的平均權重，
        三者相加 = 1，uniform 基準線 1/3。
    """
    folds = [r['fold'] for r in fold_results]

    # 依 attn_expr 是否有非零值判斷是否為 symmetric 模式（向下相容既有 JSON）
    symmetric = any(abs(r['gate_stats'].get('attn_expr', 0.0)) > 1e-9
                    for r in fold_results)

    if symmetric:
        labels = ['Mutation', 'Expression', 'Clinical']
        keys   = ['attn_mut', 'attn_expr', 'attn_clin']
        stkeys = ['attn_mut_std', 'attn_expr_std', 'attn_clin_std']
        colors = ['#4C72B0', '#55A868', '#DD8452']
        uniform, uni_lbl = 1.0 / 3.0, 'Uniform (1/3, 3 tokens)'
        subtitle = ('Symmetric Self-Attention — attention received per modality '
                    '(column-mean over queries, sums to 1)')
    else:
        labels = ['Mutation (K/V)', 'Clinical (K/V)']
        keys   = ['attn_mut',       'attn_clin']
        stkeys = ['attn_mut_std',   'attn_clin_std']
        colors = ['#4C72B0', '#DD8452']
        uniform, uni_lbl = 0.5, 'Uniform (0.5, K=2)'
        subtitle = ('Q=Expression, K/V=Mutation+Clinical\n'
                    'attn_expr fixed at 0 (Q role, not K)')

    n_bar  = len(keys)
    x, w   = np.arange(len(folds)), 0.8 / n_bar
    fig, ax = plt.subplots(figsize=(11, 5))
    for j, (lbl, km, ks, col) in enumerate(zip(labels, keys, stkeys, colors)):
        means = [r['gate_stats'][km] for r in fold_results]
        stds  = [r['gate_stats'][ks] for r in fold_results]
        offset = (j - (n_bar - 1) / 2.0) * w
        ax.bar(x + offset, means, w, label=f'{lbl} (avg={np.mean(means):.3f})',
               color=col, alpha=0.85, yerr=stds, capsize=4,
               error_kw=dict(elinewidth=1.5))
        ax.axhline(np.mean(means), color=col, ls='--', lw=1.2, alpha=0.6)

    ax.axhline(uniform, color='gray', ls=':', lw=1.5, alpha=0.7, label=uni_lbl)

    ax.set_xticks(x)
    ax.set_xticklabels([f'Fold {f}' for f in folds])
    ax.set_title(f'{exp_name} — Fusion Attention Weights\n{subtitle}', fontsize=10)
    ax.set_ylabel('Mean Attention Weight', fontsize=11)
    ax.set_ylim(0, 0.9)
    ax.legend(fontsize=9); ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    path = f"{results_dir}/figures/{exp_name}_gate_stats.pdf"
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  Gate stats:   {path}")


# ============================================================
# Seed
# ============================================================

def set_seed(seed: int, benchmark: bool = False):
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
        description='Trimodal Pathway Cox -- Self-Attention Encoder + Cross-Attention Fusion (Q=Expr, K/V=Mut+Clin)')

    # 資料路徑
    parser.add_argument('--data',        type=str,
                        default='data/LIHC_mutation_clinical_1000genes.csv',
                        help='LIHC mutation clinical CSV（1000 基因版）')
    parser.add_argument('--expression',  type=str,
                        default='data/TCGA-LIHC_filtered_1000genes_intersection.csv',
                        help='TCGA-LIHC expression CSV（1000 genes）')
    parser.add_argument('--npz',         type=str,
                        default='data/gene_embeddings_1000genes.npz',
                        help='Gene embedding NPZ（由 00_prepare_embeddings.py 產生，1000 genes）')
    parser.add_argument('--gmt',         type=str,
                        default='data/msigdb/c2.cp.reactome.v2024.1.Hs.symbols.gmt',
                        help='Pathway GMT 檔案（Reactome/KEGG/MSigDB）')
    parser.add_argument('--experiment',  type=str, default='cross_attn_expr_query_h4')
    parser.add_argument('--results_dir', type=str, default='results/cross_attn_expr_query_h4')

    # 訓練超參
    parser.add_argument('--epochs',             type=int,   default=200)
    parser.add_argument('--folds',              type=int,   default=5)
    parser.add_argument('--lr',                 type=float, default=1.0e-4)
    parser.add_argument('--dropout',            type=float, default=0.35)
    parser.add_argument('--weight_decay',       type=float, default=0.08)
    parser.add_argument('--patience',           type=int,   default=45)
    parser.add_argument('--grad_clip',          type=float, default=0.4)
    parser.add_argument('--warmup_epochs',      type=int,   default=18)
    parser.add_argument('--scheduler_patience', type=int,   default=15)
    parser.add_argument('--scheduler_factor',   type=float, default=0.4)
    parser.add_argument('--lr_schedule',        type=str,   default='cosine',
                        choices=['cosine', 'plateau'],
                        help='LR 排程策略：cosine=CosineAnnealingWarmRestarts（建議小資料集），plateau=ReduceLROnPlateau')
    parser.add_argument('--cosine_t0',          type=int,   default=50,
                        help='CosineAnnealingWarmRestarts 第一個週期長度（epochs）')
    parser.add_argument('--risk_l2',            type=float, default=0.005,
                        help='Risk score L2 正則化係數（防止 risk score 極端化）')
    parser.add_argument('--gene_noise_std',     type=float, default=0.01,
                        help='訓練時 gene embedding 加入高斯雜訊標準差（0=關閉）')

    # 模型架構
    parser.add_argument('--fusion_dim',   type=int, default=128,
                        help='三個 encoder 的輸出維度（必須相同）')
    parser.add_argument('--mut_hidden',   type=int, default=128)
    parser.add_argument('--expr_hidden',  type=int, default=128)
    parser.add_argument('--clin_hidden',  type=int, default=64)
    parser.add_argument('--min_mut_genes',type=int, default=1,
                        help='Pathway 篩選閾值（min>=1 最大覆蓋）')
    parser.add_argument('--gene_proj_hidden', type=int, default=256,
                        help='MutationPathwayEncoder gene_proj 中間維度')
    parser.add_argument('--uncovered_hidden', type=int, default=64,
                        help='未被 pathway 覆蓋的基因 branch hidden dim')
    parser.add_argument('--normalize_pathway', action='store_true', default=True,
                        help='以 pathway 內基因數正規化 pathway activation（mean pooling）')
    parser.add_argument('--no_normalize_pathway', dest='normalize_pathway',
                        action='store_false',
                        help='關閉 pathway 正規化')

    # Self-Attention（pathway encoder）
    parser.add_argument('--attn_heads',   type=int, default=4,
                        help='Pathway self-attention 的 head 數。'
                             'hidden_dim=128 時：2→64dim/head, 4→32dim/head')

    # Cross-Attention Fusion
    parser.add_argument('--fusion_mode', type=str, default='expr_query',
                        choices=['expr_query', 'symmetric'],
                        help='Fusion 對稱性：expr_query=非對稱(Q=expr,K/V=mut+clin,預設)；'
                             'symmetric=對稱 self-attn(三模態輪流當Q,concat→risk head,'
                             '架構完整性 ablation 對照組)')
    parser.add_argument('--fusion_heads', type=int, default=4,
                        help='Cross-Attention Fusion 的 head 數。'
                             'fusion_dim=128 時：4→32dim/head（預設），2→64dim/head（更保守）。'
                             '必須能整除 fusion_dim。')

    # 訓練
    parser.add_argument('--batch_size',type=int, default=64,
                        help='Mini-batch size（forward pass），Cox loss 仍用全 batch')

    # G: 突變訊號梯度放大
    parser.add_argument('--mut_grad_scale', type=float, default=1.0,
                        help='訓練時對 z_mut 梯度的縮放係數（>1 放大突變訊號，建議 1.2~1.5）')

    # Gene → Pathway aggregator（plan §5 ablation）
    parser.add_argument('--mut_aggregation', type=str, default='weighted_mean',
                        choices=['weighted_mean', 'pma', 'sab_mean', 'sab_pma', 'gated', 'sab_gated', 'sa_gated'],
                        help='Mutation branch gene→pathway 聚合方式')
    parser.add_argument('--agg_proj_dim', type=int, default=None,
                        help='PMA/SAB aggregator 內部降維後的維度（預設等於 mut_hidden）')
    parser.add_argument('--agg_n_heads', type=int, default=4,
                        help='PMA/SAB aggregator 的 attention head 數（需整除 agg_proj_dim）')

    # Q2 Stage 1 深監督（Track C：在 expr-as-query fusion 上做同樣 Stage 1）
    parser.add_argument('--aux_weight', type=float, default=0.0,
                        help='aux Cox 深監督權重 λ_aux（>0 啟用三個 aux head；建議 0.3）')
    parser.add_argument('--aux_decay', type=float, default=None,
                        help='（可選）λ_aux 隨 epoch 線性衰減到此終值（建議 ~0.05）')

    # 其他
    parser.add_argument('--gpu',       type=int, default=0)
    parser.add_argument('--seed',      type=int, default=42)
    parser.add_argument('--benchmark', action='store_true')
    parser.add_argument('--no_sanity', action='store_true',
                        help='跳過 encoder sanity check')
    args = parser.parse_args()

    # ── 驗證 attn_heads ────────────────────────────────────────
    for hidden in [args.mut_hidden, args.expr_hidden]:
        if hidden % args.attn_heads != 0:
            parser.error(
                f"--attn_heads {args.attn_heads} 無法整除 hidden_dim {hidden}。"
                f"hidden_dim=64 時可用 1, 2, 4。"
            )

    # ── 驗證 fusion_heads ──────────────────────────────────────
    if args.fusion_dim % args.fusion_heads != 0:
        parser.error(
            f"--fusion_heads {args.fusion_heads} 無法整除 fusion_dim {args.fusion_dim}。"
        )

    # ── 驗證 aggregator 設定 ───────────────────────────────────
    if args.mut_aggregation != 'weighted_mean':
        agg_dim = args.agg_proj_dim if args.agg_proj_dim is not None else args.mut_hidden
        if agg_dim % args.agg_n_heads != 0:
            parser.error(
                f"--agg_n_heads {args.agg_n_heads} 無法整除 agg_proj_dim {agg_dim}。")
        if agg_dim != args.mut_hidden:
            parser.error(
                f"--agg_proj_dim {agg_dim} 必須等於 --mut_hidden {args.mut_hidden} "
                f"（vector aggregator 輸出直接接 Step 4 self-attention）。")

    # ── 環境 ─────────────────────────────────────────────────
    set_seed(args.seed, args.benchmark)
    device = (torch.device(f'cuda:{args.gpu}')
              if torch.cuda.is_available() and args.gpu >= 0
              else torch.device('cpu'))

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
        n_heads=args.attn_heads,
        fusion_heads=args.fusion_heads,
        gene_proj_hidden=args.gene_proj_hidden,
        uncovered_hidden=args.uncovered_hidden,
        normalize_pathway=args.normalize_pathway,
        batch_size=args.batch_size,
        results_dir=args.results_dir,
        mut_grad_scale=args.mut_grad_scale,
        lr_schedule=args.lr_schedule,
        cosine_t0=args.cosine_t0,
        risk_l2=args.risk_l2,
        gene_noise_std=args.gene_noise_std,
        mut_aggregation=args.mut_aggregation,
        agg_proj_dim=args.agg_proj_dim,
        agg_n_heads=args.agg_n_heads,
        aux_weight=args.aux_weight,
        aux_decay=args.aux_decay,
        fusion_mode=args.fusion_mode,
    )

    _fusion_desc = ("Q=Expression, K/V=Mutation+Clinical (非對稱)"
                    if args.fusion_mode == 'expr_query'
                    else "Symmetric Self-Attention (三模態輪流當 Q，concat→risk head)")
    print("=" * 70)
    print("  Trimodal Pathway Cox (Cross-Attention Fusion)")
    print("  Self-Attention Pathway Encoder + Cross-Attention Fusion")
    print(f"  Fusion mode: {args.fusion_mode} — {_fusion_desc}")
    print(f"  TCGA-LIHC  |  min_mut_genes={args.min_mut_genes}  |  "
          f"batch_size={args.batch_size}")
    print("=" * 70)
    print(f"  Experiment    : {args.experiment}")
    print(f"  Device        : {device}")
    print(f"  Epochs        : {args.epochs}  (patience={args.patience})")
    print(f"  LR / WD       : {args.lr} / {args.weight_decay}")
    print(f"  Fusion dim    : {args.fusion_dim}  Dropout={args.dropout}")
    print(f"  Pathway heads : {args.attn_heads}  "
          f"(每 head {args.mut_hidden // args.attn_heads} dim)")
    print(f"  gene_proj     : 1024→{args.gene_proj_hidden}→1  "
          f"normalize_pw={args.normalize_pathway}")
    print(f"  uncov_hidden  : {args.uncovered_hidden}")
    if args.mut_aggregation == 'weighted_mean':
        print(f"  Mut aggregation: weighted_mean (baseline)")
    else:
        _agg_dim = args.agg_proj_dim if args.agg_proj_dim is not None else args.mut_hidden
        print(f"  Mut aggregation: {args.mut_aggregation}  (1024→{_agg_dim}, heads={args.agg_n_heads})")
    print(f"  Fusion heads  : {args.fusion_heads}  "
          f"({args.fusion_mode}: fusion_dim={args.fusion_dim}, {args.fusion_dim // args.fusion_heads} dim/head"
          f"{', risk_in=3×fusion_dim' if args.fusion_mode == 'symmetric' else ''})")
    print(f"  mut_grad_scale: {args.mut_grad_scale}  "
          f"WD={args.weight_decay}  attn_WD={args.weight_decay * 2.0}")
    print(f"\n  Clinical Features:")
    print(f"    Categorical: {CAT_COLS}")
    print(f"    Numerical  : {NUM_COLS}")
    print("=" * 70)

    # ── Step 1: 載入資料 ──────────────────────────────────────
    print(f"\n[1] Loading data...")
    for path in [args.data, args.expression, args.npz, args.gmt]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"File not found: {path}")

    df_mut = pd.read_csv(args.data)
    df_mut = three_way_intersect(df_mut, args.expression)

    patient_ids = df_mut['Patient ID'].tolist()
    time_arr    = df_mut['OS_time'].values.astype(np.float32)
    event_col   = df_mut['OS_event']
    event_arr   = (event_col.astype(float)).values.astype(np.float32)
    print(f"  Events: {int(event_arr.sum())} / {len(df_mut)}")

    for c in CAT_COLS + NUM_COLS:
        assert c in df_mut.columns, f"Missing column: {c}"

    cat_mappings, cat_cardinals = build_cat_mappings(df_mut, CAT_COLS)
    X_cat = encode_categorical(df_mut, cat_mappings, CAT_COLS)
    X_num = df_mut[NUM_COLS].to_numpy().astype(np.float32)

    # ── Step 2: 載入 embeddings & expression ─────────────────
    print(f"\n[2] Loading Embeddings & Expression...")
    gene_emb, emb_dim = load_embeddings_from_npz(args.npz, patient_ids)
    expr_raw, expr_genes = load_expression(args.expression, patient_ids)

    # ── Step 3: 建立 Pathway Masks ───────────────────────────
    print(f"\n[3] Building Pathway Masks (Reactome/MSigDB)...")
    masks, valid_pathways = build_pathway_masks(
        gmt_path=args.gmt,
        mut_gene_list=GENE_LIST,
        expr_gene_list=expr_genes,
        min_mut_genes=args.min_mut_genes,
    )

    # Encoder sanity check
    if not args.no_sanity:
        _agg_kwargs = None
        if args.mut_aggregation != 'weighted_mean':
            _agg_kwargs = {
                'proj_dim': args.agg_proj_dim if args.agg_proj_dim is not None else args.mut_hidden,
                'n_heads':  args.agg_n_heads,
            }
        sanity_check(masks, output_dim=args.fusion_dim, emb_dim=emb_dim,
                     n_heads=args.attn_heads, hidden_dim=args.mut_hidden,
                     gene_proj_hidden=args.gene_proj_hidden,
                     uncovered_hidden=args.uncovered_hidden,
                     normalize_pathway=args.normalize_pathway,
                     aggregation=args.mut_aggregation,
                     aggregator_kwargs=_agg_kwargs)

    # ── Step 4: 5-Fold CV ─────────────────────────────────────
    print(f"\n[4] Starting 5-Fold Stratified CV...")
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    fold_results = []

    for fold, (tr_idx, va_idx) in enumerate(
        skf.split(gene_emb, event_arr.astype(int)), 1
    ):
        num_tr  = foldwise_standardize(X_num[tr_idx],     X_num[tr_idx])
        num_va  = foldwise_standardize(X_num[tr_idx],     X_num[va_idx])
        expr_tr = foldwise_standardize(expr_raw[tr_idx],  expr_raw[tr_idx])
        expr_va = foldwise_standardize(expr_raw[tr_idx],  expr_raw[va_idx])

        result = train_fold(
            fold=fold,
            train_data=dict(
                gene=gene_emb[tr_idx], expr=expr_tr,
                cat=X_cat[tr_idx],    num=num_tr,
                time=time_arr[tr_idx], event=event_arr[tr_idx]),
            val_data=dict(
                gene=gene_emb[va_idx], expr=expr_va,
                cat=X_cat[va_idx],    num=num_va,
                time=time_arr[va_idx], event=event_arr[va_idx]),
            cat_cardinals=cat_cardinals,
            emb_dim=emb_dim,
            masks=masks,
            config=config,
            exp_name=args.experiment,
        )
        fold_results.append(result)

    # ── Step 5: 彙總 ─────────────────────────────────────────
    c_indices = [r['best_c_index'] for r in fold_results]
    mean_ci   = float(np.mean(c_indices))
    std_ci    = float(np.std(c_indices))

    print("\n" + "=" * 70)
    print("  5-Fold CV Final Results")
    print("=" * 70)
    for r in fold_results:
        gs = r['gate_stats']
        if args.fusion_mode == 'symmetric':
            attn_str = (f"attn[mut={gs['attn_mut']:.3f} expr={gs['attn_expr']:.3f} "
                        f"clin={gs['attn_clin']:.3f}  "
                        f"sum={gs['attn_mut']+gs['attn_expr']+gs['attn_clin']:.3f}]")
        else:
            attn_str = (f"cross_attn[mut={gs['attn_mut']:.3f} clin={gs['attn_clin']:.3f}  "
                        f"sum={gs['attn_mut']+gs['attn_clin']:.3f}]")
        print(f"  Fold {r['fold']}: C={r['best_c_index']:.4f}  ep={r['best_epoch']:4d}  "
              f"{attn_str}")
    print(f"\n  Mean C-index : {mean_ci:.4f} +- {std_ci:.4f}")

    # ── Step 6: 儲存 JSON ─────────────────────────────────────
    summary = {
        'experiment'  : args.experiment,
        'n_samples'   : len(df_mut),
        'n_events'    : int(event_arr.sum()),
        'n_genes'     : N_GENES,
        'n_expr_genes': len(expr_genes),
        'n_pathways'  : masks['n_pathways'],
        'emb_dim'     : emb_dim,
        'cat_features': CAT_COLS,
        'num_features': NUM_COLS,
        'fusion_type' : ('trimodal_selfatt_symmetric_attn'
                         if args.fusion_mode == 'symmetric'
                         else 'trimodal_selfatt_cross_attn_expr_query'),
        'fusion_mode' : args.fusion_mode,
        'attn_heads'  : args.attn_heads,
        'fusion_heads': args.fusion_heads,
        'config': {k: str(v) if not isinstance(v, (int, float, str, bool)) else v
                   for k, v in config.items()},
        'fold_results': fold_results,
        'summary': {
            'mean_c_index'   : mean_ci,
            'std_c_index'    : std_ci,
            'max_c_index'    : float(max(c_indices)),
            'min_c_index'    : float(min(c_indices)),
            'per_fold'       : c_indices,
            'avg_attn_mut'   : float(np.mean([r['gate_stats']['attn_mut']  for r in fold_results])),
            'avg_attn_clin'  : float(np.mean([r['gate_stats']['attn_clin'] for r in fold_results])),
            # expr_query: expr 是 Q 固定為 0；symmetric: expr 為被注意到的平均權重
            'avg_attn_expr'  : float(np.mean([r['gate_stats']['attn_expr'] for r in fold_results])),
        },
    }

    os.makedirs(f"{args.results_dir}/logs", exist_ok=True)
    json_path = f"{args.results_dir}/logs/{args.experiment}_results.json"
    with open(json_path, 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\n  Results JSON: {json_path}")

    # ── Step 7: 圖表 ──────────────────────────────────────────
    print("\n[5] Generating plots...")
    plot_summary   (fold_results, args.results_dir, args.experiment)
    plot_gate_stats(fold_results, args.results_dir, args.experiment)

    print(f"\nTraining complete.")
    print(f"\nEvaluate with:")
    print(f"  python 04_evaluate_results.py \\")
    print(f"      --results_dir {args.results_dir} \\")
    print(f"      --experiment  {args.experiment}")


if __name__ == '__main__':
    main()