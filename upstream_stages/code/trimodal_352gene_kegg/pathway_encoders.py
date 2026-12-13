# -*- coding: utf-8 -*-
"""
pathway_encoders.py
====================
KEGG Pathway-based 編碼器模組，供 03_train_pathway_trimodal.py 使用。

包含：
  build_kegg_masks()              — 解析 KEGG GMT，建立突變與表現量兩套 pathway mask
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

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Build KEGG Masks
# ============================================================

def build_kegg_masks(
    gmt_path:       str,
    mut_gene_list:  List[str],
    expr_gene_list: List[str],
    min_mut_genes:  int = 3,
) -> Tuple[Dict, List[str]]:
    """
    解析 KEGG GMT 檔案，建立兩套稀疏 pathway mask index。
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
    }

    print(f"  KEGG Mask 建立完成:")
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

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        x : [B, N_pathways, hidden_dim]

        Returns
        -------
        pooled       : [B, hidden_dim]
        attn_weights : [B, N_pathways, N_pathways]
        """
        # Self-Attention：Q=K=V=x（self_attn 第一個參數是 Q，第二是 K，第三是 V）
        attn_out, attn_weights = self.self_attn(x, x, x)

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
    突變 LLM Embedding 的 KEGG Pathway 編碼器。

    輸入  : gene_emb [B, N_mut_genes, emb_dim]   e.g. [B, 352, 1024]
    輸出  : z_mut [B, output_dim],  attn_weights [B, N_pathways, N_pathways]
    """

    def __init__(
        self,
        emb_dim:    int,
        masks:      dict,
        hidden_dim: int   = 64,
        output_dim: int   = 128,
        dropout:    float = 0.3,
        n_heads:    int   = 2,
    ):
        super().__init__()

        n_pw        = masks['n_pathways']
        n_mut       = masks['n_mut_genes']
        n_uncovered = len(masks['mut_uncovered_idx'])

        # Step 1: LLM embedding → scalar per gene
        self.gene_proj = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

        # KEGG mask（固定 buffer，不參與梯度）: [N_mut, N_pw]
        gene_indices = [pair[0] for pair in masks['mut_mask_idx']]
        pw_indices   = [pair[1] for pair in masks['mut_mask_idx']]
        mask_mat     = torch.zeros(n_mut, n_pw)
        mask_mat[gene_indices, pw_indices] = 1.0
        self.register_buffer('mut_kegg_mask', mask_mat)

        # Step 3: pathway activation scalar → hidden vector
        self.pathway_emb = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
        )

        # Step 4: Self-Attention Pooling（取代原先的 PathwayAttentionPooling）
        self.pathway_attn = PathwaySelfAttentionPooling(
            hidden_dim = hidden_dim,
            n_heads    = n_heads,
            dropout    = dropout * 0.5,
        )

        # Step 5: 未被 KEGG 覆蓋的基因
        self.has_uncovered = n_uncovered > 0
        if self.has_uncovered:
            self.register_buffer(
                'uncovered_idx',
                torch.tensor(masks['mut_uncovered_idx'], dtype=torch.long)
            )
            self.uncovered_branch = nn.Sequential(
                nn.Linear(n_uncovered, hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            merge_in = hidden_dim + hidden_dim // 2
        else:
            merge_in = hidden_dim

        # Step 6: output projection
        self.output_proj = nn.Sequential(
            nn.Linear(merge_in, output_dim),
            nn.LayerNorm(output_dim),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
        )

    def forward(self, gene_emb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Step 1
        gene_scores  = self.gene_proj(gene_emb).squeeze(-1)             # [B, N_mut]

        # Step 2: sparse mask aggregation
        pathway_acts = torch.matmul(gene_scores, self.mut_kegg_mask)   # [B, N_pw]

        # Step 3
        pw_h = self.pathway_emb(pathway_acts.unsqueeze(-1))             # [B, N_pw, hidden]

        # Step 4: self-attention pooling
        pooled, attn_weights = self.pathway_attn(pw_h)                  # [B, hidden], [B, N_pw, N_pw]

        # Step 5
        if self.has_uncovered:
            uncov_scores = gene_scores[:, self.uncovered_idx]
            uncov_h      = self.uncovered_branch(uncov_scores)
            merged       = torch.cat([pooled, uncov_h], dim=1)
        else:
            merged = pooled

        # Step 6
        z_mut = self.output_proj(merged)                                 # [B, output_dim]
        return z_mut, attn_weights


# ============================================================
# Expression Pathway Encoder
# ============================================================

class ExpressionPathwayEncoder(nn.Module):
    """
    基因表現量的 KEGG Pathway 編碼器。

    輸入  : expr [B, N_expr_genes]   e.g. [B, 1000]（fold-wise 標準化後）
    輸出  : z_expr [B, output_dim],  attn_weights [B, N_pathways, N_pathways]
    """

    def __init__(
        self,
        masks:      dict,
        hidden_dim: int   = 64,
        output_dim: int   = 128,
        dropout:    float = 0.3,
        n_heads:    int   = 2,
    ):
        super().__init__()

        n_pw        = masks['n_pathways']
        n_expr      = masks['n_expr_genes']
        n_uncovered = len(masks['expr_uncovered_idx'])

        # KEGG mask buffer: [N_expr, N_pw]
        gene_indices = [pair[0] for pair in masks['expr_mask_idx']]
        pw_indices   = [pair[1] for pair in masks['expr_mask_idx']]
        mask_mat     = torch.zeros(n_expr, n_pw)
        mask_mat[gene_indices, pw_indices] = 1.0
        self.register_buffer('expr_kegg_mask', mask_mat)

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

        # Step 4: Self-Attention Pooling（取代原先的 PathwayAttentionPooling）
        self.pathway_attn = PathwaySelfAttentionPooling(
            hidden_dim = hidden_dim,
            n_heads    = n_heads,
            dropout    = dropout * 0.5,
        )

        # Step 5: 未被 KEGG 覆蓋的表現量基因
        self.has_uncovered = n_uncovered > 0
        if self.has_uncovered:
            self.register_buffer(
                'uncovered_idx',
                torch.tensor(masks['expr_uncovered_idx'], dtype=torch.long)
            )
            self.uncovered_branch = nn.Sequential(
                nn.Linear(n_uncovered, hidden_dim // 2),
                nn.LayerNorm(hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            merge_in = hidden_dim + hidden_dim // 2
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

    def forward(self, expr: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Step 1+2
        W            = self._sparse_weight_matrix(expr.device)
        pathway_acts = torch.matmul(expr, W) + self.pathway_bias        # [B, N_pw]
        pathway_acts = F.leaky_relu(pathway_acts, negative_slope=0.1)

        # Step 3
        pw_h = self.pathway_emb(pathway_acts.unsqueeze(-1))             # [B, N_pw, hidden]

        # Step 4: self-attention pooling
        pooled, attn_weights = self.pathway_attn(pw_h)                  # [B, hidden], [B, N_pw, N_pw]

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
                 n_heads: int = 2):
    """在 CPU 上快速驗證兩個 encoder 的輸出 shape 與 self-attention 矩陣形狀。"""
    B    = 4
    G_m  = masks['n_mut_genes']
    G_e  = masks['n_expr_genes']
    n_pw = masks['n_pathways']

    print(f"\n  Sanity Check (n_heads={n_heads}, hidden_dim=64):")

    mut_enc = MutationPathwayEncoder(
        emb_dim=emb_dim, masks=masks,
        hidden_dim=64, output_dim=output_dim,
        dropout=0.1, n_heads=n_heads,
    )
    expr_enc = ExpressionPathwayEncoder(
        masks=masks,
        hidden_dim=64, output_dim=output_dim,
        dropout=0.1, n_heads=n_heads,
    )

    gene_emb = torch.randn(B, G_m, emb_dim)
    expr     = torch.randn(B, G_e)

    with torch.no_grad():
        z_mut,  attn_m = mut_enc(gene_emb)
        z_expr, attn_e = expr_enc(expr)

    assert z_mut.shape  == (B, output_dim), f"z_mut shape 錯誤: {z_mut.shape}"
    assert z_expr.shape == (B, output_dim), f"z_expr shape 錯誤: {z_expr.shape}"
    assert attn_m.shape == (B, n_pw, n_pw), f"attn_m shape 錯誤: {attn_m.shape}"
    assert attn_e.shape == (B, n_pw, n_pw), f"attn_e shape 錯誤: {attn_e.shape}"

    print(f"    MutationPathwayEncoder  : {list(gene_emb.shape)} → z_mut  {list(z_mut.shape)}")
    print(f"    ExpressionPathwayEncoder: {list(expr.shape)}     → z_expr {list(z_expr.shape)}")
    print(f"    attn_weights shape      : {list(attn_m.shape)}  (B × N_pathways × N_pathways)")
    print(f"    ✓ All shapes correct")