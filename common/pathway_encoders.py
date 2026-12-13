# -*- coding: utf-8 -*-
"""
pathway_encoders.py
====================
Pathway-based 編碼器模組（支援 KEGG/Reactome/MSigDB），供 03_train_pathway_trimodal.py 使用。

包含：
  build_pathway_masks()           — 解析 Pathway GMT (KEGG/Reactome/MSigDB)，建立突變與表現量兩套 pathway mask
  PathwaySelfAttentionPooling     — pathway 層級 multi-head self-attention + pooling
                                    （取代原先的 PathwayAttentionPooling）
  MutationPathwayEncoder          — [N,352,1024] → [N, output_dim]
  ExpressionPathwayEncoder        — [N,1000]     → [N, output_dim]
  sanity_check()                  — 快速驗證 encoder shape

Self-Attention 的 QKV
----------------------
Q（Query）：每條 pathway「想問什麼問題」— 來自 x 本身
K（Key）  ：每條 pathway「能回應什麼問題」— 來自 x 本身
V（Value）：每條 pathway「被選中時貢獻的資訊」— 來自 x 本身

self_attn(x, x, x) 讓每條 pathway 更新自身時參考所有其他 pathway 的狀態，
捕捉 cross-pathway crosstalk（例如 TP53 pathway 受 Wnt/MAPK 共同活化影響）。

回傳的 attn_weights [B, N_pathways, N_pathways]：
  attn_weights[b, i, j] = 樣本 b 中，pathway i 更新自身時對 pathway j 的關注程度
"""

from collections import Counter
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from gene_aggregators import build_aggregator


# ============================================================
# Build Pathway Masks
# ============================================================

def build_pathway_masks(
    gmt_path:       str,
    mut_gene_list:  List[str],
    expr_gene_list: List[str],
    min_mut_genes:  int = 3,
) -> Tuple[Dict, List[str]]:
    """
    解析 Pathway GMT 檔案（KEGG/Reactome/MSigDB），建立兩套稀疏 pathway mask index。
    """
    mut_to_idx  = {g: i for i, g in enumerate(mut_gene_list)}
    expr_to_idx = {g: i for i, g in enumerate(expr_gene_list)}

    pathway_genes: Dict[str, set] = {}
    with open(gmt_path, 'r') as fh:
        for line in fh:
            parts = line.strip().split('\t')
            if len(parts) < 3:
                continue
            pathway_genes[parts[0]] = set(parts[2:])

    valid_pathways: List[str] = sorted([
        pw for pw, genes in pathway_genes.items()
        if sum(1 for g in genes if g in mut_to_idx) >= min_mut_genes
    ])
    n_pw = len(valid_pathways)
    pw_to_idx = {pw: i for i, pw in enumerate(valid_pathways)}

    mut_mask_set  = set()
    expr_mask_set = set()
    for pw in valid_pathways:
        pi = pw_to_idx[pw]
        for g in pathway_genes[pw]:
            if g in mut_to_idx:
                mut_mask_set.add((mut_to_idx[g], pi))
            if g in expr_to_idx:
                expr_mask_set.add((expr_to_idx[g], pi))

    mut_mask_idx  = sorted(mut_mask_set)
    expr_mask_idx = sorted(expr_mask_set)

    covered_mut_genes  = set()
    covered_expr_genes = set()
    for pw in valid_pathways:
        for g in pathway_genes[pw]:
            if g in mut_to_idx:
                covered_mut_genes.add(g)
            if g in expr_to_idx:
                covered_expr_genes.add(g)

    mut_covered_idx    = [i for i, g in enumerate(mut_gene_list)  if g in covered_mut_genes]
    mut_uncovered_idx  = [i for i, g in enumerate(mut_gene_list)  if g not in covered_mut_genes]
    expr_covered_idx   = [i for i, g in enumerate(expr_gene_list) if g in covered_expr_genes]
    expr_uncovered_idx = [i for i, g in enumerate(expr_gene_list) if g not in covered_expr_genes]

    # Per-pathway gene counts（用於 mask normalization）
    mut_pw_counter  = Counter(pi for _, pi in mut_mask_idx)
    expr_pw_counter = Counter(pi for _, pi in expr_mask_idx)
    mut_pathway_sizes  = [mut_pw_counter.get(i, 0)  for i in range(n_pw)]
    expr_pathway_sizes = [expr_pw_counter.get(i, 0) for i in range(n_pw)]

    masks = {
        'valid_pathways'     : valid_pathways,
        'mut_mask_idx'       : mut_mask_idx,
        'expr_mask_idx'      : expr_mask_idx,
        'n_pathways'         : n_pw,
        'n_mut_genes'        : len(mut_gene_list),
        'n_expr_genes'       : len(expr_gene_list),
        'mut_covered_idx'    : mut_covered_idx,
        'mut_uncovered_idx'  : mut_uncovered_idx,
        'expr_covered_idx'   : expr_covered_idx,
        'expr_uncovered_idx' : expr_uncovered_idx,
        'mut_pathway_sizes'  : mut_pathway_sizes,
        'expr_pathway_sizes' : expr_pathway_sizes,
    }

    print(f"  Pathway Mask 建立完成:")
    print(f"    有效 pathway 數         : {n_pw}")
    print(f"    突變基因覆蓋            : {len(mut_covered_idx)}/{len(mut_gene_list)}"
          f"  (未覆蓋: {len(mut_uncovered_idx)})")
    print(f"    表現量基因覆蓋          : {len(expr_covered_idx)}/{len(expr_gene_list)}"
          f"  (未覆蓋: {len(expr_uncovered_idx)})")
    print(f"    突變  mask 非零 entries : {len(mut_mask_idx)}")
    print(f"    表現量 mask 非零 entries: {len(expr_mask_idx)}")

    return masks, valid_pathways


# ============================================================
# Pathway Self-Attention Pooling
# ============================================================

class PathwaySelfAttentionPooling(nn.Module):
    """
    Pathway 層級 Multi-Head Self-Attention + Mean Pooling。

    架構（標準 Transformer Encoder Block）
    ----------------------------------------
    x [B, N_pathways, hidden_dim]
      → Multi-Head Self-Attention (Q=K=V=x, batch_first=True)
      → Dropout → Residual → LayerNorm     (norm1)
      → FFN (hidden → hidden*2 → hidden)
      → Dropout → Residual → LayerNorm     (norm2)
      → Mean Pooling (dim=1)
    → pooled       [B, hidden_dim]
    → attn_weights [B, N_pathways, N_pathways]
    """

    def __init__(self, hidden_dim: int, n_heads: int = 2, dropout: float = 0.2):
        super().__init__()

        if hidden_dim % n_heads != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) 必須能被 n_heads ({n_heads}) 整除。"
                f"hidden_dim=64 時可用 n_heads=1, 2, 4。"
            )

        # PyTorch 內部自動建立 W_Q, W_K, W_V, W_O 四個投影矩陣
        # batch_first=True：輸入格式 [B, N_pw, hidden]（非 PyTorch 預設的 [seq, B, hidden]）
        self.self_attn = nn.MultiheadAttention(
            embed_dim  = hidden_dim,
            num_heads  = n_heads,
            dropout    = dropout,
            batch_first= True,
        )

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)

        # Position-wise FFN（對每條 pathway 獨立做非線性變換，不跨 pathway）
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

    def forward(self, x: torch.Tensor, need_weights: bool = False
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        x : [B, N_pathways, hidden_dim]
        need_weights : bool — 是否回傳 attention weights（訓練時設為 False 節省記憶體）

        Returns
        -------
        pooled       : [B, hidden_dim]
        attn_weights : [B, N_pathways, N_pathways] or empty tensor
        """
        # Self-Attention：Q=K=V=x
        attn_out, attn_weights = self.self_attn(
            x, x, x, need_weights=need_weights)

        # Residual + LayerNorm
        x = self.norm1(x + self.drop1(attn_out))

        # FFN + Residual + LayerNorm
        x = self.norm2(x + self.drop2(self.ffn(x)))

        # Mean Pooling over N_pathways 維度
        # [B, N_pathways, hidden_dim] → [B, hidden_dim]
        pooled = x.mean(dim=1)

        return pooled, attn_weights


# ============================================================
# Mutation Pathway Encoder
# ============================================================

class MutationPathwayEncoder(nn.Module):
    """
    突變 LLM Embedding 的 Pathway 編碼器（支援 KEGG/Reactome/MSigDB）。

    輸入  : gene_emb [B, N_mut_genes, emb_dim]   e.g. [B, 1000, 1024]
    輸出  : z_mut [B, output_dim],  attn_weights [B, N_pathways, N_pathways]
    """

    def __init__(
        self,
        emb_dim:           int,
        masks:             dict,
        hidden_dim:        int   = 64,
        output_dim:        int   = 128,
        dropout:           float = 0.3,
        n_heads:           int   = 2,
        gene_proj_hidden:  int   = 256,
        uncovered_hidden:  int   = 64,
        normalize_pathway: bool  = True,
        aggregation:       str   = 'weighted_mean',
        aggregator_kwargs: Optional[Dict] = None,
    ):
        super().__init__()
        self.normalize_pathway = normalize_pathway
        self.aggregation       = aggregation

        n_pw        = masks['n_pathways']
        n_uncovered = len(masks['mut_uncovered_idx'])

        # ===== Steps 1+2：gene → pathway 聚合（可插拔 aggregator）=====
        # weighted_mean (Baseline)   → scalar [B, N_pw]
        # pma / sab_mean / sab_pma   → vector [B, N_pw, d]
        # 詳見 gene_to_pathway_aggregation_plan.md
        agg_kwargs = dict(aggregator_kwargs or {})
        if aggregation == 'weighted_mean':
            # 把 encoder 層的相關參數塞進 baseline aggregator，行為與舊版等價
            agg_kwargs.setdefault('gene_proj_hidden',  gene_proj_hidden)
            agg_kwargs.setdefault('dropout',           dropout)
            agg_kwargs.setdefault('normalize_pathway', normalize_pathway)
        else:
            # vector 模式預設 proj_dim = hidden_dim，避免額外 projection
            agg_kwargs.setdefault('proj_dim', hidden_dim)
            agg_kwargs.setdefault('dropout',  dropout * 0.5)
        self.aggregator = build_aggregator(
            name=aggregation, emb_dim=emb_dim, masks=masks, **agg_kwargs)

        # Step 3: pathway activation scalar → hidden vector
        # 僅在 aggregator 輸出 scalar 時需要；vector 模式下直接送進 Step 4
        if not self.aggregator.outputs_vector:
            self.pathway_emb = nn.Sequential(
                nn.Linear(1, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout * 0.5),
            )
        else:
            agg_dim = agg_kwargs['proj_dim']
            if agg_dim != hidden_dim:
                raise ValueError(
                    f"aggregation='{aggregation}' proj_dim={agg_dim} 必須等於 "
                    f"hidden_dim={hidden_dim}（vector 模式直接接 Step 4）。")
            self.pathway_emb = None

        # Step 4: Self-Attention Pooling
        self.pathway_attn = PathwaySelfAttentionPooling(
            hidden_dim = hidden_dim,
            n_heads    = n_heads,
            dropout    = dropout * 0.5,
        )

        # Step 5: 未被 pathway 覆蓋的基因（擴展為 MLP）
        # uncov 用更高 dropout（1.3×）抑制噪聲基因的影響
        uncov_dropout = min(dropout * 1.3, 0.7)
        self.has_uncovered = n_uncovered > 0
        if self.has_uncovered:
            self.register_buffer(
                'uncovered_idx',
                torch.tensor(masks['mut_uncovered_idx'], dtype=torch.long)
            )
            self.uncovered_branch = nn.Sequential(
                nn.Linear(n_uncovered, uncovered_hidden),
                nn.LayerNorm(uncovered_hidden),
                nn.ReLU(),
                nn.Dropout(uncov_dropout),
                nn.Linear(uncovered_hidden, uncovered_hidden),
                nn.ReLU(),
                nn.Dropout(dropout * 0.5),
            )
            merge_in = hidden_dim + uncovered_hidden
        else:
            merge_in = hidden_dim

        # Step 6: output projection（dropout 提升至 0.6× 加強 mut encoder 正則化）
        self.output_proj = nn.Sequential(
            nn.Linear(merge_in, output_dim),
            nn.LayerNorm(output_dim),
            nn.ReLU(),
            nn.Dropout(dropout * 0.6),
        )

    def forward(self, gene_emb: torch.Tensor, need_weights: bool = False
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Steps 1+2: pluggable aggregator
        #   weighted_mean → pathway_repr [B, N_pw]      (scalar)，aux 含 gene_scores
        #   pma/sab/...   → pathway_repr [B, N_pw, d]   (vector)
        pathway_repr, agg_aux = self.aggregator(gene_emb)

        # Step 3: scalar → hidden vector（vector 模式跳過）
        if self.pathway_emb is not None:
            pw_h = self.pathway_emb(pathway_repr.unsqueeze(-1))         # [B, N_pw, hidden]
        else:
            pw_h = pathway_repr                                          # [B, N_pw, hidden]

        # Step 4: self-attention pooling
        pooled, attn_weights = self.pathway_attn(pw_h, need_weights=need_weights)

        # Step 5: uncovered branch
        #   weighted_mean 模式拿 aggregator 內的 gene_scores（與舊版等價）
        #   vector 模式拿不到 scalar，改從 gene_emb 直接抽 uncovered 的 mean 作為 fallback
        if self.has_uncovered:
            if 'gene_scores' in agg_aux:
                uncov_input = agg_aux['gene_scores'][:, self.uncovered_idx]
            else:
                uncov_input = gene_emb[:, self.uncovered_idx, :].mean(dim=-1)
            uncov_h = self.uncovered_branch(uncov_input)
            merged  = torch.cat([pooled, uncov_h], dim=1)
        else:
            merged = pooled

        # Step 6
        z_mut = self.output_proj(merged)                                 # [B, output_dim]
        return z_mut, attn_weights

    @staticmethod
    def remap_legacy_state_dict(state_dict: Dict, prefix: str = '') -> Dict:
        """
        將 refactor 前的 MutationPathwayEncoder state_dict（aggregation='weighted_mean'
        模式）key 名稱遷移到新版（aggregator 子模組）。供載入既有 baseline checkpoints。

        舊 → 新：
          gene_proj.*           → aggregator.gene_proj.*
          mut_kegg_mask         → aggregator.binary_mask
          mut_pw_sizes          → aggregator.pw_sizes
          mut_sparse_delta      → aggregator.sparse_delta
          mut_sparse_gene_idx   → aggregator.sparse_gene_idx
          mut_sparse_pw_idx     → aggregator.sparse_pw_idx
          mut_pathway_bias      → aggregator.pathway_bias

        其他 key（pathway_emb / pathway_attn / uncovered_branch / output_proj）不變。
        `prefix` 用於上層模型內被命名為 `mut_encoder.*` 的情境。
        """
        mapping = {
            'gene_proj':           'aggregator.gene_proj',
            'mut_kegg_mask':       'aggregator.binary_mask',
            'mut_pw_sizes':        'aggregator.pw_sizes',
            'mut_sparse_delta':    'aggregator.sparse_delta',
            'mut_sparse_gene_idx': 'aggregator.sparse_gene_idx',
            'mut_sparse_pw_idx':   'aggregator.sparse_pw_idx',
            'mut_pathway_bias':    'aggregator.pathway_bias',
        }
        new_state: Dict = {}
        for k, v in state_dict.items():
            rest = k[len(prefix):] if prefix and k.startswith(prefix) else k
            remapped = rest
            for old, new in mapping.items():
                if rest == old or rest.startswith(old + '.'):
                    remapped = new + rest[len(old):]
                    break
            new_state[(prefix + remapped) if prefix and k.startswith(prefix) else remapped] = v
        return new_state


# ============================================================
# Expression Pathway Encoder
# ============================================================

class ExpressionPathwayEncoder(nn.Module):
    """
    基因表現量的 Pathway 編碼器（支援 KEGG/Reactome/MSigDB）。

    輸入  : expr [B, N_expr_genes]   e.g. [B, 1000]（fold-wise 標準化後）
    輸出  : z_expr [B, output_dim],  attn_weights [B, N_pathways, N_pathways]
    """

    def __init__(
        self,
        masks:             dict,
        hidden_dim:        int   = 64,
        output_dim:        int   = 128,
        dropout:           float = 0.3,
        n_heads:           int   = 2,
        uncovered_hidden:  int   = 64,
        normalize_pathway: bool  = True,
    ):
        super().__init__()
        self.normalize_pathway = normalize_pathway

        n_pw        = masks['n_pathways']
        n_expr      = masks['n_expr_genes']
        n_uncovered = len(masks['expr_uncovered_idx'])

        # Pathway mask buffer: [N_expr, N_pw]
        gene_indices = [pair[0] for pair in masks['expr_mask_idx']]
        pw_indices   = [pair[1] for pair in masks['expr_mask_idx']]
        mask_mat     = torch.zeros(n_expr, n_pw)
        mask_mat[gene_indices, pw_indices] = 1.0
        self.register_buffer('expr_kegg_mask', mask_mat)

        # Pathway size normalization buffer: [N_pw]
        pw_sizes = torch.tensor(masks['expr_pathway_sizes'], dtype=torch.float32).clamp(min=1.0)
        self.register_buffer('expr_pw_sizes', pw_sizes)

        # Step 1: trainable sparse weights（僅在 mask 非零位置）
        n_entries = len(masks['expr_mask_idx'])
        self.sparse_weights = nn.Parameter(torch.empty(n_entries))
        nn.init.normal_(self.sparse_weights, mean=0.0, std=0.01)
        self.register_buffer('sparse_gene_idx', torch.tensor(gene_indices, dtype=torch.long))
        self.register_buffer('sparse_pw_idx',   torch.tensor(pw_indices,   dtype=torch.long))

        # Step 2: pathway bias
        self.pathway_bias = nn.Parameter(torch.zeros(n_pw))

        # Step 3: pathway activation scalar → hidden vector
        self.pathway_emb = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
        )

        # Step 4: Self-Attention Pooling
        self.pathway_attn = PathwaySelfAttentionPooling(
            hidden_dim = hidden_dim,
            n_heads    = n_heads,
            dropout    = dropout * 0.5,
        )

        # Step 5: 未被 pathway 覆蓋的表現量基因（擴展為 MLP）
        self.has_uncovered = n_uncovered > 0
        if self.has_uncovered:
            self.register_buffer(
                'uncovered_idx',
                torch.tensor(masks['expr_uncovered_idx'], dtype=torch.long)
            )
            self.uncovered_branch = nn.Sequential(
                nn.Linear(n_uncovered, uncovered_hidden),
                nn.LayerNorm(uncovered_hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(uncovered_hidden, uncovered_hidden),
                nn.ReLU(),
                nn.Dropout(dropout * 0.5),
            )
            merge_in = hidden_dim + uncovered_hidden
        else:
            merge_in = hidden_dim

        # Step 6: output projection
        self.output_proj = nn.Sequential(
            nn.Linear(merge_in, output_dim),
            nn.LayerNorm(output_dim),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
        )

    def _sparse_weight_matrix(self, device: torch.device) -> torch.Tensor:
        W = torch.zeros(
            int(self.expr_kegg_mask.shape[0]),
            int(self.expr_kegg_mask.shape[1]),
            device=device,
        )
        W[self.sparse_gene_idx, self.sparse_pw_idx] = self.sparse_weights
        return W

    def forward(self, expr: torch.Tensor, need_weights: bool = False
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Step 1+2
        W            = self._sparse_weight_matrix(expr.device)
        pathway_acts = torch.matmul(expr, W) + self.pathway_bias        # [B, N_pw]
        if self.normalize_pathway:
            pathway_acts = pathway_acts / self.expr_pw_sizes             # mean pooling per pathway
        pathway_acts = F.leaky_relu(pathway_acts, negative_slope=0.1)

        # Step 3
        pw_h = self.pathway_emb(pathway_acts.unsqueeze(-1))             # [B, N_pw, hidden]

        # Step 4: self-attention pooling
        pooled, attn_weights = self.pathway_attn(pw_h, need_weights=need_weights)

        # Step 5
        if self.has_uncovered:
            uncov   = expr[:, self.uncovered_idx]
            uncov_h = self.uncovered_branch(uncov)
            merged  = torch.cat([pooled, uncov_h], dim=1)
        else:
            merged = pooled

        # Step 6
        z_expr = self.output_proj(merged)                                # [B, output_dim]
        return z_expr, attn_weights


# ============================================================
# Sanity Check
# ============================================================

def sanity_check(masks: dict, output_dim: int = 128, emb_dim: int = 1024,
                 n_heads: int = 2, hidden_dim: int = 64,
                 gene_proj_hidden: int = 256, uncovered_hidden: int = 64,
                 normalize_pathway: bool = True,
                 aggregation: str = 'weighted_mean',
                 aggregator_kwargs: Optional[Dict] = None):
    """在 CPU 上快速驗證兩個 encoder 的輸出 shape 與 self-attention 矩陣形狀。"""
    B    = 4
    G_m  = masks['n_mut_genes']
    G_e  = masks['n_expr_genes']
    n_pw = masks['n_pathways']

    print(f"\n  Sanity Check (aggregation={aggregation}, n_heads={n_heads}, "
          f"hidden_dim={hidden_dim}, gene_proj_hidden={gene_proj_hidden}, "
          f"uncovered_hidden={uncovered_hidden}):")

    mut_enc = MutationPathwayEncoder(
        emb_dim=emb_dim, masks=masks,
        hidden_dim=hidden_dim, output_dim=output_dim,
        dropout=0.1, n_heads=n_heads,
        gene_proj_hidden=gene_proj_hidden,
        uncovered_hidden=uncovered_hidden,
        normalize_pathway=normalize_pathway,
        aggregation=aggregation,
        aggregator_kwargs=aggregator_kwargs,
    )
    expr_enc = ExpressionPathwayEncoder(
        masks=masks,
        hidden_dim=hidden_dim, output_dim=output_dim,
        dropout=0.1, n_heads=n_heads,
        uncovered_hidden=uncovered_hidden,
        normalize_pathway=normalize_pathway,
    )

    gene_emb = torch.randn(B, G_m, emb_dim)
    expr     = torch.randn(B, G_e)

    with torch.no_grad():
        z_mut,  attn_m = mut_enc(gene_emb, need_weights=True)
        z_expr, attn_e = expr_enc(expr, need_weights=True)

    assert z_mut.shape  == (B, output_dim), f"z_mut shape 錯誤: {z_mut.shape}"
    assert z_expr.shape == (B, output_dim), f"z_expr shape 錯誤: {z_expr.shape}"
    assert attn_m.shape == (B, n_pw, n_pw), f"attn_m shape 錯誤: {attn_m.shape}"
    assert attn_e.shape == (B, n_pw, n_pw), f"attn_e shape 錯誤: {attn_e.shape}"

    n_params = sum(p.numel() for p in mut_enc.parameters()) + \
               sum(p.numel() for p in expr_enc.parameters())
    print(f"    MutationPathwayEncoder  : {list(gene_emb.shape)} → z_mut  {list(z_mut.shape)}")
    print(f"    ExpressionPathwayEncoder: {list(expr.shape)}     → z_expr {list(z_expr.shape)}")
    print(f"    attn_weights shape      : {list(attn_m.shape)}  (B × N_pathways × N_pathways)")
    print(f"    Encoder params (mut+expr): {n_params:,}")
    print(f"    ✓ All shapes correct")
