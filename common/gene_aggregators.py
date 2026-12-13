# -*- coding: utf-8 -*-
"""
gene_aggregators.py
===================
Gene → Pathway 聚合模組（可插拔策略）。

對應 gene_to_pathway_aggregation_plan.md 的 Ablation 設計：

  weighted_mean (Baseline) — 與現行 MutationPathwayEncoder Steps 1+2 等價
  pma           (Model A)  — Pooling by Multihead Attention
  sab_mean      (Model B)  — Set Attention Block → masked mean
  sab_pma       (Model C)  — SAB → PMA

輸出契約（由 `outputs_vector` 旗標標示）
----------------------------------------
  WeightedMeanAggregator → pathway_repr [B, N_pw]     (scalar, outputs_vector=False)
  PMA / SAB 變體          → pathway_repr [B, N_pw, d] (vector, outputs_vector=True)

MutationPathwayEncoder 依此旗標決定是否再走 pathway_emb(1→hidden) Step 3。
"""

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn


# ============================================================
# 共用工具：把 sparse (gene_idx, pw_idx) pairs 轉成 padded member tensor
# ============================================================

def build_member_index(
    mask_idx:   List[Tuple[int, int]],
    n_pathways: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    將 sparse (gene_idx, pw_idx) pairs 轉為 padded gene-index tensor。

    Returns
    -------
    member_idx  : LongTensor [N_pw, K_max]   每條 pathway 的 gene index（pad=0）
    member_mask : BoolTensor [N_pw, K_max]   True=有效, False=padding
    """
    members_per_pw: List[List[int]] = [[] for _ in range(n_pathways)]
    for g, p in mask_idx:
        members_per_pw[p].append(g)
    K_max = max((len(m) for m in members_per_pw), default=0)

    member_idx  = torch.zeros(n_pathways, K_max, dtype=torch.long)
    member_mask = torch.zeros(n_pathways, K_max, dtype=torch.bool)
    for p, members in enumerate(members_per_pw):
        k = len(members)
        if k == 0:
            continue
        member_idx[p, :k]  = torch.as_tensor(members, dtype=torch.long)
        member_mask[p, :k] = True
    return member_idx, member_mask


# ============================================================
# Baseline: Sparse Weighted Mean（現行 Steps 1+2 原封不動搬過來）
# ============================================================

class WeightedMeanAggregator(nn.Module):
    """
    現行 baseline：gene_proj → scalar → sparse weighted mean。

    與 MutationPathwayEncoder 現行 Steps 1+2 (CI=0.7308) bit-for-bit 等價：
      - delta init=0, bias init=0 → W = 純二元 mask → 等價 mean pooling
      - 同樣除以 pathway_size

    輸出 scalar [B, N_pw]；呼叫端 (Encoder) 會再走 pathway_emb(1→hidden)。
    """

    outputs_vector: bool = False

    def __init__(
        self,
        emb_dim:           int,
        masks:             Dict,
        gene_proj_hidden:  int   = 256,
        dropout:           float = 0.3,
        normalize_pathway: bool  = True,
    ):
        super().__init__()
        self.normalize_pathway = normalize_pathway

        n_pw  = masks['n_pathways']
        n_mut = masks['n_mut_genes']

        # Step 1: LLM embedding → scalar per gene
        self.gene_proj = nn.Sequential(
            nn.Linear(emb_dim, gene_proj_hidden),
            nn.LayerNorm(gene_proj_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(gene_proj_hidden, 1),
        )

        # 固定二元 pathway mask buffer
        gene_indices = [pair[0] for pair in masks['mut_mask_idx']]
        pw_indices   = [pair[1] for pair in masks['mut_mask_idx']]
        mask_mat = torch.zeros(n_mut, n_pw)
        mask_mat[gene_indices, pw_indices] = 1.0
        self.register_buffer('binary_mask', mask_mat)

        pw_sizes = torch.tensor(masks['mut_pathway_sizes'], dtype=torch.float32).clamp(min=1.0)
        self.register_buffer('pw_sizes', pw_sizes)

        # 可學 sparse delta（init=0 → 等價純二元 mask）
        n_entries = len(masks['mut_mask_idx'])
        self.sparse_delta = nn.Parameter(torch.zeros(n_entries))
        self.register_buffer('sparse_gene_idx', torch.tensor(gene_indices, dtype=torch.long))
        self.register_buffer('sparse_pw_idx',   torch.tensor(pw_indices,   dtype=torch.long))

        # Per-pathway bias（init=0）
        self.pathway_bias = nn.Parameter(torch.zeros(n_pw))

    def _weight_matrix(self) -> torch.Tensor:
        W = torch.zeros_like(self.binary_mask)
        W[self.sparse_gene_idx, self.sparse_pw_idx] = self.sparse_delta
        return self.binary_mask + W

    def forward(self, gene_emb: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        """
        gene_emb : [B, N_mut, emb_dim]
        returns  : (pathway_acts [B, N_pw], aux={'gene_scores': [B, N_mut]})
        """
        gene_scores  = self.gene_proj(gene_emb).squeeze(-1)         # [B, N_mut]
        W            = self._weight_matrix()                        # [N_mut, N_pw]
        pathway_acts = gene_scores @ W + self.pathway_bias          # [B, N_pw]
        if self.normalize_pathway:
            pathway_acts = pathway_acts / self.pw_sizes
        return pathway_acts, {'gene_scores': gene_scores}


# ============================================================
# Attention-based aggregators 共用基底：gather + padding mask
# ============================================================

class _MemberGatherBase(nn.Module):
    """
    封裝 PMA / SAB 共用的「降維 → gather 成 [B, N_pw, K, d] → 攤平給 MHA」流程。
    子類別只需實作 `_aggregate(members_flat, kpm) -> [B*N_pw, 1 or K, d]`。
    """

    outputs_vector: bool = True

    def __init__(
        self,
        emb_dim:  int,
        masks:    Dict,
        proj_dim: int = 64,
    ):
        super().__init__()
        n_pw = masks['n_pathways']

        # 計畫 §6.1：先把 1024 降到 64 再做 attention（小樣本穩定性關鍵）
        self.gene_proj = nn.Sequential(
            nn.Linear(emb_dim, proj_dim),
            nn.LayerNorm(proj_dim),
        )

        member_idx, member_mask = build_member_index(masks['mut_mask_idx'], n_pw)
        self.register_buffer('member_idx',  member_idx)            # [N_pw, K_max]
        self.register_buffer('member_mask', member_mask)           # [N_pw, K_max]
        self.proj_dim = proj_dim

    def _gather(self, gene_emb: torch.Tensor):
        """
        gene_emb : [B, N_mut, emb_dim]
        Returns
        -------
        members_flat : [B*N_pw, K_max, d]
        kpm          : [B*N_pw, K_max]   True=ignore (padding)
        shape        : (B, N_pw, K_max, d)
        """
        B = gene_emb.size(0)
        N_pw, K = self.member_idx.shape
        d = self.proj_dim

        g = self.gene_proj(gene_emb)                                # [B, N_mut, d]
        # advanced indexing: [B, :][:, [N_pw, K], :] → [B, N_pw, K, d]
        members = g[:, self.member_idx, :]                          # [B, N_pw, K, d]
        members_flat = members.reshape(B * N_pw, K, d)

        # key_padding_mask: True=忽略
        kpm = (~self.member_mask).unsqueeze(0).expand(B, N_pw, K)
        kpm = kpm.reshape(B * N_pw, K)

        return members_flat, kpm, (B, N_pw, K, d)


# ============================================================
# Model A: PMA (Pooling by Multihead Attention)
# ============================================================

class PMAggregator(_MemberGatherBase):
    """
    每條 pathway 一個可學 seed query，主動從成員基因聚合。

    flow:
      members [B, N_pw, K, d]
      Q = seed_q [N_pw, d]  → broadcast → [B*N_pw, 1, d]
      K = V = members_flat                [B*N_pw, K, d]
      cross_attn(Q, K, V, key_padding_mask=kpm)
      → pathway_repr [B, N_pw, d]
    """

    def __init__(
        self,
        emb_dim:  int,
        masks:    Dict,
        proj_dim: int   = 64,
        n_heads:  int   = 4,
        dropout:  float = 0.2,
    ):
        super().__init__(emb_dim=emb_dim, masks=masks, proj_dim=proj_dim)
        n_pw = masks['n_pathways']

        # 計畫 §6.2 警告：seed_query 為 N_pw × d ≈ 1828 × 64 = 117K params
        # 相對 N=358 仍偏大，必要時把 proj_dim 降到 32
        self.seed_query = nn.Parameter(torch.empty(n_pw, proj_dim))
        nn.init.normal_(self.seed_query, std=0.02)

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=proj_dim, num_heads=n_heads,
            dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(proj_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, gene_emb: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        members_flat, kpm, (B, N_pw, K, d) = self._gather(gene_emb)

        # seed_query [N_pw, d] → [B, N_pw, 1, d] → [B*N_pw, 1, d]
        q = self.seed_query.unsqueeze(0).expand(B, N_pw, d).unsqueeze(2)
        q_flat = q.reshape(B * N_pw, 1, d)

        attn_out, _ = self.cross_attn(
            q_flat, members_flat, members_flat,
            key_padding_mask=kpm, need_weights=False)              # [B*N_pw, 1, d]

        pathway_repr = self.norm(q_flat + self.drop(attn_out))     # residual + norm
        pathway_repr = pathway_repr.reshape(B, N_pw, d)
        return pathway_repr, {}


# ============================================================
# Set Attention Block（給 SAB / SABPMA 用）
# ============================================================

class SetAttentionBlock(nn.Module):
    """標準 Transformer encoder block：self-attention + FFN，含 key_padding_mask 支援。"""

    def __init__(self, dim: int, n_heads: int = 4, dropout: float = 0.2):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=n_heads,
            dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, x: torch.Tensor,
                key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        h, _ = self.self_attn(x, x, x,
                              key_padding_mask=key_padding_mask,
                              need_weights=False)
        x = self.norm1(x + self.drop1(h))
        x = self.norm2(x + self.drop2(self.ffn(x)))
        return x


# ============================================================
# Self-Attention Only Block（Model E' 用：移除 FFN 子層）
# ============================================================

class SelfAttentionOnlyBlock(nn.Module):
    """
    Self-attention only（無 FFN）：僅一次 residual + LayerNorm。

    與 `SetAttentionBlock` 的差別是移除 norm2 / drop2 / ffn 子層，等同接受
    「LLM embedding 已足夠豐富，attention 的線性重加權即可捕捉 co-mutation
    context，不需要非線性 per-token 更新」這個前提（Model E' 假設）。

    每個輸出 gene token 是其他 gene Value 向量的 softmax 加權和（本質線性），
    完成的工作是「在 pathway 內依基因彼此相似度重新分配各基因的表示貢獻」。
    相對 Model E（SAB）每個實例少約 16.7K 參數（dim=64, dim*2=128 FFN）。
    """

    def __init__(self, dim: int, n_heads: int = 4, dropout: float = 0.2):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=n_heads,
            dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.drop1 = nn.Dropout(dropout)
        # 無 norm2 / drop2 / ffn

    def forward(self, x: torch.Tensor,
                key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        h, _ = self.self_attn(x, x, x,
                              key_padding_mask=key_padding_mask,
                              need_weights=False)
        x = self.norm1(x + self.drop1(h))
        return x


# ============================================================
# Model B: SAB → masked mean
# ============================================================

class SABMeanAggregator(_MemberGatherBase):
    """SAB（基因彼此 attend）→ masked mean pooling。"""

    def __init__(
        self,
        emb_dim:  int,
        masks:    Dict,
        proj_dim: int   = 64,
        n_heads:  int   = 4,
        dropout:  float = 0.2,
    ):
        super().__init__(emb_dim=emb_dim, masks=masks, proj_dim=proj_dim)
        self.sab = SetAttentionBlock(proj_dim, n_heads=n_heads, dropout=dropout)

    def forward(self, gene_emb: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        members_flat, kpm, (B, N_pw, K, d) = self._gather(gene_emb)

        members_flat = self.sab(members_flat, key_padding_mask=kpm)   # [B*N_pw, K, d]

        # masked mean over K
        valid = (~kpm).unsqueeze(-1).float()                          # [B*N_pw, K, 1]
        pooled = (members_flat * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        return pooled.reshape(B, N_pw, d), {}


# ============================================================
# Model C: SAB → PMA
# ============================================================

class SABPMAggregator(_MemberGatherBase):
    """SAB → PMA：先 intra-pathway gene-gene interaction，再 seed query 挑重點。"""

    def __init__(
        self,
        emb_dim:  int,
        masks:    Dict,
        proj_dim: int   = 64,
        n_heads:  int   = 4,
        dropout:  float = 0.2,
    ):
        super().__init__(emb_dim=emb_dim, masks=masks, proj_dim=proj_dim)
        n_pw = masks['n_pathways']

        self.sab = SetAttentionBlock(proj_dim, n_heads=n_heads, dropout=dropout)

        self.seed_query = nn.Parameter(torch.empty(n_pw, proj_dim))
        nn.init.normal_(self.seed_query, std=0.02)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=proj_dim, num_heads=n_heads,
            dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(proj_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, gene_emb: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        members_flat, kpm, (B, N_pw, K, d) = self._gather(gene_emb)

        # SAB
        members_flat = self.sab(members_flat, key_padding_mask=kpm)

        # PMA
        q = self.seed_query.unsqueeze(0).expand(B, N_pw, d).unsqueeze(2)
        q_flat = q.reshape(B * N_pw, 1, d)
        attn_out, _ = self.cross_attn(
            q_flat, members_flat, members_flat,
            key_padding_mask=kpm, need_weights=False)
        pathway_repr = self.norm(q_flat + self.drop(attn_out))
        return pathway_repr.reshape(B, N_pw, d), {}


# ============================================================
# Gated Attention Pooling 共用單元（Ilse-style，跨 pathway 共享 V/U/w）
# ============================================================

class _GatedPool(nn.Module):
    """
    Ilse gated attention pooling（gene → pathway）。

    對應計畫 §2.1：sigmoid gate 乘法式抑制無關基因，V/U/w 跨 pathway 共享，
    softmax 後的 `α_i` 直接是「gene 對其 pathway 的貢獻」，與 SHAP 敘事一致。

    輸入
    ----
    members : [M, K, d]   M = B*N_pw，已 gather + 降維的成員基因表徵
    kpm     : [M, K]      True = padding（必須在 softmax 前 mask 成 -inf）

    輸出
    ----
    pooled    : [M, d]
    attn      : [M, K]    每個 gene 對 pathway 的貢獻權重（padding 位置為 0）
    """

    def __init__(self, dim: int, gate_hidden: Optional[int] = None,
                 dropout: float = 0.2, out_layernorm: bool = False):
        super().__init__()
        if gate_hidden is None:
            gate_hidden = max(dim // 2, 8)
        # 對 pooled pathway 表示做 LayerNorm（替代 dropout 的正規化手段）。
        # gated pool 原本把成員基因加權求和後不正規化就送下游 → 開此旗標補上。
        self.out_norm = nn.LayerNorm(dim) if out_layernorm else None
        # tanh 分支 V、sigmoid gate 分支 U、scalar score w —— 皆對最後一維作用，
        # 不含 pathway identity，故天然跨 pathway 共享。
        self.V = nn.Linear(dim, gate_hidden, bias=False)
        self.U = nn.Linear(dim, gate_hidden, bias=False)
        self.w = nn.Linear(gate_hidden, 1, bias=False)
        self.drop = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.V.weight, gain=0.5)
        nn.init.xavier_uniform_(self.U.weight, gain=0.5)
        nn.init.xavier_uniform_(self.w.weight, gain=0.5)

    def forward(self, members: torch.Tensor,
                kpm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # gate logit：tanh(V h) ⊙ sigmoid(U h) → w → [M, K]
        a_tanh = torch.tanh(self.V(members))         # [M, K, H]
        a_sigm = torch.sigmoid(self.U(members))      # [M, K, H]
        e = self.w(self.drop(a_tanh * a_sigm)).squeeze(-1)   # [M, K]

        # 計畫 §2.3-1：softmax 前必須把 padding 的 logit 設 -inf
        e = e.masked_fill(kpm, float('-inf'))
        attn = torch.softmax(e, dim=1)               # [M, K]
        # 計畫 §2.3-2：防全 -inf 列（min_mut_genes>=3 理論上不會發生，仍防呆）
        attn = torch.nan_to_num(attn, nan=0.0)

        pooled = (attn.unsqueeze(-1) * members).sum(dim=1)   # [M, d]
        if self.out_norm is not None:
            pooled = self.out_norm(pooled)
        return pooled, attn


# ============================================================
# Model D: 純 Gated Attention Pooling（無 SAB）— 建議優先
# ============================================================

class GatedAggregator(_MemberGatherBase):
    """
    純 gated attention pooling：降維 → gather → gated pool。無 gene-gene SAB。

    計畫 §2.4：對稀疏突變 + 小 N，先確認 D 是否就夠；若 D ≈ E 採較簡單的 D。
    """

    def __init__(
        self,
        emb_dim:  int,
        masks:    Dict,
        proj_dim: int   = 64,
        n_heads:  int   = 4,   # 計畫 §2.3-3：純 gated 不用 n_heads，但保留以相容 factory
        dropout:  float = 0.2,
        pool_layernorm: bool = False,
    ):
        super().__init__(emb_dim=emb_dim, masks=masks, proj_dim=proj_dim)
        self.pool = _GatedPool(proj_dim, dropout=dropout, out_layernorm=pool_layernorm)
        # 計畫 §2.5：gene attention 只在 eval 階段回傳/落盤，訓練時不存
        self.last_gene_attn: Optional[torch.Tensor] = None

    def forward(self, gene_emb: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        members_flat, kpm, (B, N_pw, K, d) = self._gather(gene_emb)
        pooled, attn = self.pool(members_flat, kpm)      # [B*N_pw, d], [B*N_pw, K]
        pathway_repr = pooled.reshape(B, N_pw, d)

        aux: Dict = {}
        if not self.training:                            # 計畫 §2.5：只在評估階段
            self.last_gene_attn = attn.reshape(B, N_pw, K).detach()
            aux['gene_attn'] = self.last_gene_attn
        return pathway_repr, aux


# ============================================================
# Model E: SAB → Gated Attention Pooling
# ============================================================

class SABGatedAggregator(_MemberGatherBase):
    """SAB（gene-gene 關聯）→ gated pooling（gene→pathway 貢獻）。"""

    def __init__(
        self,
        emb_dim:  int,
        masks:    Dict,
        proj_dim: int   = 64,
        n_heads:  int   = 4,
        dropout:  float = 0.2,
        pool_layernorm: bool = False,
    ):
        super().__init__(emb_dim=emb_dim, masks=masks, proj_dim=proj_dim)
        self.sab  = SetAttentionBlock(proj_dim, n_heads=n_heads, dropout=dropout)
        self.pool = _GatedPool(proj_dim, dropout=dropout, out_layernorm=pool_layernorm)
        self.last_gene_attn: Optional[torch.Tensor] = None

    def forward(self, gene_emb: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        members_flat, kpm, (B, N_pw, K, d) = self._gather(gene_emb)
        members_flat = self.sab(members_flat, key_padding_mask=kpm)   # [B*N_pw, K, d]
        pooled, attn = self.pool(members_flat, kpm)
        pathway_repr = pooled.reshape(B, N_pw, d)

        aux: Dict = {}
        if not self.training:
            self.last_gene_attn = attn.reshape(B, N_pw, K).detach()
            aux['gene_attn'] = self.last_gene_attn
        return pathway_repr, aux


# ============================================================
# Model E': Self-Attention Only（無 FFN）→ Gated Attention Pooling
# ============================================================

class SAOnlyGatedAggregator(_MemberGatherBase):
    """
    Model E'：Self-Attention only（無 FFN）→ gated pooling。

    介於 Model D（純 gated，無 gene-gene interaction）與 Model E（SAB =
    self-attention + FFN → gated）之間，用以隔離「線性 gene-gene interaction
    是否有效」與「非線性 token update 是否帶來額外貢獻」兩個假設：

      D  → E' → E
      無interaction → 線性interaction → 線性interaction + 非線性update

    流程與 `SABGatedAggregator` 完全相同，只是把 SAB 換成無 FFN 的
    `SelfAttentionOnlyBlock`。
    """

    def __init__(
        self,
        emb_dim:  int,
        masks:    Dict,
        proj_dim: int   = 64,
        n_heads:  int   = 4,
        dropout:  float = 0.2,
        pool_layernorm: bool = False,
    ):
        super().__init__(emb_dim=emb_dim, masks=masks, proj_dim=proj_dim)
        self.sa   = SelfAttentionOnlyBlock(proj_dim, n_heads=n_heads, dropout=dropout)
        self.pool = _GatedPool(proj_dim, dropout=dropout, out_layernorm=pool_layernorm)
        self.last_gene_attn: Optional[torch.Tensor] = None

    def forward(self, gene_emb: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        members_flat, kpm, (B, N_pw, K, d) = self._gather(gene_emb)
        members_flat = self.sa(members_flat, key_padding_mask=kpm)     # [B*N_pw, K, d]
        pooled, attn = self.pool(members_flat, kpm)
        pathway_repr = pooled.reshape(B, N_pw, d)

        aux: Dict = {}
        if not self.training:
            self.last_gene_attn = attn.reshape(B, N_pw, K).detach()
            aux['gene_attn'] = self.last_gene_attn
        return pathway_repr, aux


# ============================================================
# Factory
# ============================================================

_REGISTRY = {
    'weighted_mean': WeightedMeanAggregator,
    'pma':           PMAggregator,
    'sab_mean':      SABMeanAggregator,
    'sab_pma':       SABPMAggregator,
    'gated':         GatedAggregator,
    'sab_gated':     SABGatedAggregator,
    'sa_gated':      SAOnlyGatedAggregator,
}


def build_aggregator(
    name:    str,
    emb_dim: int,
    masks:   Dict,
    **kwargs,
) -> nn.Module:
    """
    依名稱建立 aggregator。**kwargs 透傳給對應建構子，因此各 aggregator 可有不同 kwargs：

      weighted_mean       : gene_proj_hidden, dropout, normalize_pathway
      pma/sab_*/gated/...  : proj_dim, n_heads, dropout
                            （gated 收下並忽略 n_heads；sab_gated 用 n_heads 於 SAB）
    """
    name = name.lower()
    if name not in _REGISTRY:
        raise ValueError(
            f"Unknown aggregator '{name}'. Options: {list(_REGISTRY)}")
    return _REGISTRY[name](emb_dim=emb_dim, masks=masks, **kwargs)
