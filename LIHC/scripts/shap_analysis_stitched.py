#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
shap_analysis_stitched.py
===========================================================================
Two-stage (stitched) trimodal 模型的**模態內部** SHAP 分析。

輸出規格對齊端到端 baseline 的 `shap_results_cross_attn/aggregated`：
  ① mut  gene-level      ② mut  pathway-level
  ③ expr gene-level      ④ expr pathway-level
  ⑤ unified pathway (mut+expr)   ⑥ clinical   ⑦ modality-level
每項皆產出 CSV + bar / directional / beeswarm PDF，per-fold 與跨折 aggregated。

支援兩種 fusion（frozen encoder 都一樣，只有 fusion head 不同）：
  --fusion crossattn → 03_train_stitched_fusion.py       (StitchedFusionModel)
  --fusion gated     → 03_train_stitched_gated_fusion.py (StitchedGatedFusionModel)

與 baseline SHAP 腳本的三個關鍵差異
---------------------------------------------------------------------------
1. **模型組法**：stitched checkpoint 只含 mut_norm + fusion + risk_head；三個
   encoder 來自各自的單模態 fold-k checkpoint（凍結）。這裡把它們接回一個 shim。

2. **Fold partition**：沿用 stitched 訓練 / 單模態訓練的切法
   （three_way_intersect + strat = event*2 + (time > median), seed=42），
   **不是** shap_analysis_cross_attn.py 的切法（只按 event 分層）。
   對 fold k：background = fold-k-train，歸因對象 = fold-k-test → 無洩漏閉環。

3. **Mutation 分支是 vector aggregator（sa_gated）**，沒有 baseline 的 scalar
   `gene_scores`。因此：
     - mut pathway-level：在 aggregator 輸出 [B, N_pw, d] 上歸因，
       每條 pathway 把 d 維加總 → 每 pathway 一個 SHAP 值（與 modality wrapper
       把 fusion_dim 維加總同一個手法）。DeepExplainer。
     - mut gene-level：直接在原始 gene embedding [B, 1000, 1024] 上歸因，
       每個基因把 1024 維加總 → 每基因一個 SHAP 值。
       此路徑必須跑 aggregator 的 MultiheadAttention（need_weights=False → fused
       kernel，在 batch 大時會觸發 int32 illegal-access），DeepExplainer 的
       joint batch = 2*n_background 必爆，故改用 **GradientExplainer**
       （batch_size=4，與訓練時同樣的安全批次）。
   `weighted_mean` 這種 scalar aggregator 也相容（d=1 時自動走 scalar 路徑）。

用法
---------------------------------------------------------------------------
    PY=python

    $PY LIHC/scripts/shap_analysis_stitched.py \\
        --fusion      crossattn \\
        --results_dir LIHC/results/stitched_B_do0ln_c5all \\
        --exp_name    stitched_B_do0ln_c5all_stitched \\
        --gpu 1

    $PY LIHC/scripts/shap_analysis_stitched.py \\
        --fusion      gated \\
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
import torch.nn.functional as F
import shap
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "..", "..", "common"))

import ablation_train_unimodal as U          # 資料工具 + UnimodalCoxModel + masks
import shap_analysis_cross_attn as SA        # 重用 wrapper / 繪圖 / CSV / DeepExplainer runner


def _load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


_STITCH = _load_module(os.path.join(_HERE, "03_train_stitched_fusion.py"),
                       "stitched_fusion_mod")
_STITCH_GATED = _load_module(os.path.join(_HERE, "03_train_stitched_gated_fusion.py"),
                             "stitched_gated_fusion_mod")


# ===========================================================================
# Shim：把 frozen encoders + 訓好的 fusion head 接回一個模型
# ===========================================================================
class StitchedShim(nn.Module):
    """暴露 SA 的 wrapper 需要的 6 個屬性。"""

    def __init__(self, mut_enc, expr_enc, clin_enc, head):
        super().__init__()
        self.mut_encoder  = mut_enc
        self.expr_encoder = expr_enc
        self.clin_encoder = clin_enc
        self.mut_norm     = head.mut_norm
        self.fusion       = head.fusion
        self.risk_head    = head.risk_head


# ===========================================================================
# Mutation encoder replay（與 MutationPathwayEncoder.forward 逐步對齊）
# ===========================================================================
def mut_uncov_input(enc_m, gene_emb, agg_aux):
    """未覆蓋基因分支的輸入：scalar aggregator 用 gene_scores，vector 用 emb 均值。"""
    if 'gene_scores' in agg_aux:
        return agg_aux['gene_scores'][:, enc_m.uncovered_idx]
    return gene_emb[:, enc_m.uncovered_idx, :].mean(dim=-1)


def mut_head_from_pathway_repr(enc_m, pathway_repr, uncov_h):
    """pathway_repr → z_mut（encoder 的 Step 3~6）。scalar/vector 兩種都吃。"""
    if enc_m.pathway_emb is not None:                 # scalar 模式（weighted_mean）
        pw_h = enc_m.pathway_emb(pathway_repr.unsqueeze(-1))
    else:                                             # vector 模式（pma/sab/gated…）
        pw_h = pathway_repr
    pooled, _ = enc_m.pathway_attn(pw_h)
    merged = torch.cat([pooled, uncov_h], dim=1) if enc_m.has_uncovered else pooled
    return enc_m.output_proj(merged)


# ===========================================================================
# Wrapper ①': Mutation Gene-Level（輸入 = 原始 gene embedding）
# ===========================================================================
class MutGeneEmbWrapper(SA._WrapperBase):
    """
    Input : gene_emb [B, 1000, emb_dim]   Output: risk [B, 1]

    整條 mutation encoder（含 aggregator 的 SA + gated pool、以及未覆蓋分支）
    都在計算圖內 → 未覆蓋的 85 個基因也會拿到真實歸因
    （baseline 的 MutGeneLevelWrapper 把 uncov 固定在 train mean，那 85 個基因
      的 SHAP 恆為 0；此處不做這個近似）。
    SHAP 值最後對 emb_dim 維加總 → 每基因一個值。
    """

    def __init__(self, model, z_expr_mean, z_clin_mean):
        super().__init__()
        self.enc_m     = model.mut_encoder
        self.mut_norm  = model.mut_norm
        self.fusion    = model.fusion
        self.risk_head = model.risk_head
        self._set_fixed('z_expr_mean', z_expr_mean)
        self._set_fixed('z_clin_mean', z_clin_mean)

    def forward(self, gene_emb):
        B = gene_emb.shape[0]
        pathway_repr, aux = self.enc_m.aggregator(gene_emb)
        uncov_h = (self.enc_m.uncovered_branch(mut_uncov_input(self.enc_m, gene_emb, aux))
                   if self.enc_m.has_uncovered else None)
        z_mut = self.mut_norm(mut_head_from_pathway_repr(self.enc_m, pathway_repr, uncov_h))
        z_fused, _ = self.fusion(z_mut,
                                 self._expand('z_expr_mean', B),
                                 self._expand('z_clin_mean', B))
        return self.risk_head(z_fused)


# ===========================================================================
# Wrapper ②': Mutation Pathway-Level（輸入 = aggregator 輸出，攤平）
# ===========================================================================
class MutPathwayReprWrapper(SA._WrapperBase):
    """
    Input : flattened pathway_repr [B, N_pw * d]   Output: risk [B, 1]
    d = agg_proj_dim（vector 模式）或 1（scalar 模式）。
    aggregator 不在圖內 → DeepExplainer 可以用大 background。
    """

    def __init__(self, model, z_expr_mean, z_clin_mean, mut_uncov_h_mean, n_pw, d):
        super().__init__()
        self.enc_m     = model.mut_encoder
        self.mut_norm  = model.mut_norm
        self.fusion    = model.fusion
        self.risk_head = model.risk_head
        self.n_pw      = n_pw
        self.d         = d
        self._set_fixed('z_expr_mean', z_expr_mean)
        self._set_fixed('z_clin_mean', z_clin_mean)
        if mut_uncov_h_mean is not None:
            self._set_fixed('uncov_h_mean', mut_uncov_h_mean)
        self.has_uncov = mut_uncov_h_mean is not None

    def forward(self, flat):
        B = flat.shape[0]
        pathway_repr = flat.view(B, self.n_pw) if self.d == 1 \
            else flat.view(B, self.n_pw, self.d)
        uncov_h = self._expand('uncov_h_mean', B) if self.has_uncov else None
        z_mut = self.mut_norm(mut_head_from_pathway_repr(self.enc_m, pathway_repr, uncov_h))
        z_fused, _ = self.fusion(z_mut,
                                 self._expand('z_expr_mean', B),
                                 self._expand('z_clin_mean', B))
        return self.risk_head(z_fused)


# ===========================================================================
# Wrapper ⑤': Unified Pathway（mut vector-repr + expr scalar-acts 同時歸因）
# ===========================================================================
class UnifiedStitchedWrapper(SA._WrapperBase):
    """Input: [mut_pathway_repr(flat) | expr_pathway_acts] [B, N_pw*d + N_pw]."""

    def __init__(self, model, z_clin_mean, n_pw, d,
                 mut_uncov_h_mean=None, expr_uncov_h_mean=None):
        super().__init__()
        self.enc_m     = model.mut_encoder
        self.enc_e     = model.expr_encoder
        self.mut_norm  = model.mut_norm
        self.fusion    = model.fusion
        self.risk_head = model.risk_head
        self.n_pw      = n_pw
        self.d         = d
        self._set_fixed('z_clin_mean', z_clin_mean)
        if mut_uncov_h_mean is not None:
            self._set_fixed('mut_uncov_h_mean', mut_uncov_h_mean)
        if expr_uncov_h_mean is not None:
            self._set_fixed('expr_uncov_h_mean', expr_uncov_h_mean)
        self.has_mut_uncov  = mut_uncov_h_mean  is not None
        self.has_expr_uncov = expr_uncov_h_mean is not None

    def forward(self, concat):
        B     = concat.shape[0]
        split = self.n_pw * self.d
        mut_flat     = concat[:, :split]
        expr_pw_acts = concat[:, split:]

        # ── mutation branch ──
        pathway_repr = mut_flat.view(B, self.n_pw) if self.d == 1 \
            else mut_flat.view(B, self.n_pw, self.d)
        m_uncov = self._expand('mut_uncov_h_mean', B) if self.has_mut_uncov else None
        z_mut = self.mut_norm(mut_head_from_pathway_repr(self.enc_m, pathway_repr, m_uncov))

        # ── expression branch（scalar pathway acts，與 baseline 相同）──
        pw_h_e = self.enc_e.pathway_emb(expr_pw_acts.unsqueeze(-1))
        pooled_e, _ = self.enc_e.pathway_attn(pw_h_e)
        if self.has_expr_uncov:
            merged_e = torch.cat([pooled_e, self._expand('expr_uncov_h_mean', B)], dim=1)
        else:
            merged_e = pooled_e
        z_expr = self.enc_e.output_proj(merged_e)

        z_fused, _ = self.fusion(z_mut, z_expr, self._expand('z_clin_mean', B))
        return self.risk_head(z_fused)


# ===========================================================================
# 中介表徵（分批，避開 sa_gated 的 fused-MHA 大批次問題）
# ===========================================================================
@torch.no_grad()
def compute_reps(model, gene_emb, expr, cat_feat, num_feat, device, batch_size=4):
    model.eval()
    enc_m, enc_e = model.mut_encoder, model.expr_encoder
    out = {k: [] for k in ('mut_pathway_repr', 'mut_uncov_h', 'z_mut',
                           'expr_pathway_acts', 'expr_uncov_h', 'z_expr', 'z_clin')}

    for s in range(0, gene_emb.shape[0], batch_size):
        e = min(s + batch_size, gene_emb.shape[0])
        g_b  = gene_emb[s:e].to(device)
        e_b  = expr[s:e].to(device)
        c_b  = cat_feat[s:e].to(device)
        n_b  = num_feat[s:e].to(device)

        # ── mutation ──
        pathway_repr, aux = enc_m.aggregator(g_b)
        m_uncov = (enc_m.uncovered_branch(mut_uncov_input(enc_m, g_b, aux))
                   if enc_m.has_uncovered else None)
        z_mut = model.mut_norm(mut_head_from_pathway_repr(enc_m, pathway_repr, m_uncov))

        # ── expression（weighted_mean scalar pipeline，與 baseline 逐字一致）──
        W_e = enc_e._sparse_weight_matrix(device)
        expr_pw = torch.matmul(e_b, W_e) + enc_e.pathway_bias
        if enc_e.normalize_pathway:
            expr_pw = expr_pw / enc_e.expr_pw_sizes
        expr_pw = F.leaky_relu(expr_pw, negative_slope=0.1)
        pw_h_e = enc_e.pathway_emb(expr_pw.unsqueeze(-1))
        pooled_e, _ = enc_e.pathway_attn(pw_h_e)
        if enc_e.has_uncovered:
            e_uncov  = enc_e.uncovered_branch(e_b[:, enc_e.uncovered_idx])
            merged_e = torch.cat([pooled_e, e_uncov], dim=1)
        else:
            e_uncov, merged_e = None, pooled_e
        z_expr = enc_e.output_proj(merged_e)

        z_clin = model.clin_encoder(c_b, n_b)

        out['mut_pathway_repr'].append(pathway_repr.cpu())
        out['mut_uncov_h'].append(m_uncov.cpu() if m_uncov is not None else None)
        out['z_mut'].append(z_mut.cpu())
        out['expr_pathway_acts'].append(expr_pw.cpu())
        out['expr_uncov_h'].append(e_uncov.cpu() if e_uncov is not None else None)
        out['z_expr'].append(z_expr.cpu())
        out['z_clin'].append(z_clin.cpu())

    def cat(key):
        vals = out[key]
        return None if vals[0] is None else torch.cat(vals, dim=0)

    return {k: cat(k) for k in out}


@torch.no_grad()
def compute_clin_post_emb(model, cat_feat, num_feat, device):
    """[B, 45] = 5×Embedding(8) + 5 numerical，繞過不可微的 nn.Embedding。"""
    enc_c = model.clin_encoder
    cat_feat, num_feat = cat_feat.to(device), num_feat.to(device)
    embs = [emb(cat_feat[:, i]) for i, emb in enumerate(enc_c.cat_embs)]
    return torch.cat(embs + [num_feat], dim=1).cpu()


# ===========================================================================
# GradientExplainer（給必須跑 aggregator MHA 的 mut gene-level）
# ===========================================================================
def run_grad_shap(wrapper, X, background, nsamples=64, batch_size=4,
                  n_background=32, chunk=8, device='cpu', seed=0):
    """
    回傳 shap_values，shape 同 X。

    為何要把 background 切成小組
    ---------------------------------------------------------------------
    `shap.GradientExplainer.__init__` 會拿**整包 background 當單一 batch** 跑一次
    probe forward（只為判斷是否 multi-output），`batch_size` 對它無效。background=32
    會讓 aggregator 的 MHA 一次要 28.9 GiB → OOM。

    因此把 background 切成每組 `batch_size` 個 reference，各建一個 explainer，
    nsamples 平均分配後把各組 SHAP 值等權平均。Expected-gradients 本來就是對
    (reference ~ D, t ~ U(0,1)) 取期望；在互斥 reference 子集上用等量取樣再平均，
    仍是同一期望的無偏估計，且 forward/backward 總次數不變。
    """
    wrapper.eval().to(device)
    rng = np.random.RandomState(seed)
    bg = background.float()
    if bg.shape[0] > n_background:
        bg = bg[rng.choice(bg.shape[0], n_background, replace=False)]

    groups = [bg[i:i + batch_size] for i in range(0, bg.shape[0], batch_size)]
    per = max(1, int(round(nsamples / len(groups))))
    print(f"      background {bg.shape[0]} → {len(groups)} 組 × {per} samples "
          f"(batch={batch_size})", flush=True)

    explainers = [shap.GradientExplainer(wrapper, g.to(device), batch_size=batch_size)
                  for g in groups]

    parts = []
    for s in range(0, X.shape[0], chunk):
        xb = X[s:min(s + chunk, X.shape[0])].float().to(device)
        acc = None
        for ex in explainers:
            sv = ex.shap_values(xb, nsamples=per)
            if isinstance(sv, list):
                sv = sv[0]
            sv = np.asarray(sv, dtype=np.float32)
            if sv.ndim == xb.dim() + 1:      # 尾端多一個 output 維
                sv = sv[..., 0]
            acc = sv if acc is None else acc + sv
        parts.append(acc / len(explainers))
        del xb
        if device != 'cpu':
            torch.cuda.empty_cache()
        print(f"      grad-SHAP {min(s + chunk, X.shape[0])}/{X.shape[0]}", flush=True)

    del explainers
    if device != 'cpu':
        torch.cuda.empty_cache()
    return np.concatenate(parts, axis=0)


# ===========================================================================
# 載入 stitched fusion head
# ===========================================================================
def load_fusion_head(fusion, ckpt_path, args, device):
    if fusion == 'crossattn':
        head = _STITCH.StitchedFusionModel(
            fusion_dim=args.fusion_dim, fusion_heads=args.fusion_heads,
            dropout=args.dropout)
    elif fusion == 'symmetric':
        # 對稱 self-attn fusion（三模態輪流當 Q，concat→risk head）。
        # 與 crossattn 同一個 StitchedFusionModel，只切 fusion_mode；
        # risk_head 首層為 3*fusion_dim→fusion_dim//2，strict-load 才對得上。
        head = _STITCH.StitchedFusionModel(
            fusion_dim=args.fusion_dim, fusion_heads=args.fusion_heads,
            dropout=args.dropout, fusion_mode='symmetric')
    else:
        head = _STITCH_GATED.StitchedGatedFusionModel(
            fusion_dim=args.fusion_dim, attn_hidden=args.attn_hidden,
            dropout=args.dropout)
    sd = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    if isinstance(sd, dict) and 'model_state_dict' in sd:
        sd = sd['model_state_dict']
    head.load_state_dict(sd, strict=True)
    return head.to(device).eval()


# ===========================================================================
# 單折
# ===========================================================================
def run_fold(args, fold, shared, device):
    out_dir = os.path.join(shared['output_dir'], f'fold_{fold}')
    os.makedirs(out_dir, exist_ok=True)

    tr_idx, te_idx = shared['folds'][fold - 1]
    masks      = shared['masks']
    n_pw       = masks['n_pathways']
    valid_pws  = shared['valid_pathways']
    gene_arr   = shared['gene_arr']
    expr_arr   = shared['expr_arr']
    cat_arr    = shared['cat_arr']
    num_arr    = shared['num_arr']
    pids       = shared['pids']

    print(f"\n{'='*68}\n  Fold {fold}/{args.n_folds}   train={len(tr_idx)}  test={len(te_idx)}\n{'='*68}")

    # ── fold-wise 前處理（與 stitched 訓練腳本逐字一致）──
    tr_e_raw, te_e_raw = expr_arr[tr_idx], expr_arr[te_idx]
    col_mean = np.nanmean(tr_e_raw, axis=0)
    col_mean = np.where(np.isnan(col_mean), 0.0, col_mean)
    tr_e_raw = np.where(np.isnan(tr_e_raw), col_mean, tr_e_raw)
    te_e_raw = np.where(np.isnan(te_e_raw), col_mean, te_e_raw)
    tr_expr = U.foldwise_standardize(tr_e_raw, tr_e_raw)
    te_expr = U.foldwise_standardize(tr_e_raw, te_e_raw)
    tr_num  = U.foldwise_standardize(num_arr[tr_idx], num_arr[tr_idx])
    te_num  = U.foldwise_standardize(num_arr[tr_idx], num_arr[te_idx])

    def T(a, dt=torch.float32):
        return torch.tensor(a, dtype=dt)

    tr_gene, te_gene = T(gene_arr[tr_idx]), T(gene_arr[te_idx])
    tr_cat,  te_cat  = T(cat_arr[tr_idx], torch.long), T(cat_arr[te_idx], torch.long)
    tr_exprT, te_exprT = T(tr_expr), T(te_expr)
    tr_numT,  te_numT  = T(tr_num),  T(te_num)
    test_pids = [pids[i] for i in te_idx]

    # ── 組模型：frozen encoders (fold k) + stitched head (fold k) ──
    print("  [1] 載入 frozen encoders + stitched fusion head...")
    encs = {}
    for mod, tmpl in [('mut', args.mut_ckpt_tmpl), ('expr', args.expr_ckpt_tmpl),
                      ('clin', args.clin_ckpt_tmpl)]:
        encs[mod] = _STITCH.load_frozen_encoder(
            mod, shared['abspath'](tmpl.format(fold=fold)),
            emb_dim=shared['emb_dim'], masks=masks,
            cat_cardinals=shared['cat_cardinals'], device=device,
            enc_cfg=shared['enc_cfg'][mod])

    head_ckpt = os.path.join(shared['results_dir'], 'models',
                             f'{args.exp_name}_fold{fold}.pt')
    if not os.path.exists(head_ckpt):
        raise FileNotFoundError(f"stitched checkpoint 不存在: {head_ckpt}")
    head = load_fusion_head(args.fusion, head_ckpt, args, device)

    model = StitchedShim(encs['mut'], encs['expr'], encs['clin'], head).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # ── 中介表徵 ──
    print("  [2] 計算 train/test 中介表徵...")
    tr_reps = compute_reps(model, tr_gene, tr_exprT, tr_cat, tr_numT, device, args.enc_batch)
    te_reps = compute_reps(model, te_gene, te_exprT, te_cat, te_numT, device, args.enc_batch)

    d = tr_reps['mut_pathway_repr'].shape[2] if tr_reps['mut_pathway_repr'].dim() == 3 else 1
    print(f"      mut pathway repr: {tuple(tr_reps['mut_pathway_repr'].shape)}  (d={d})")

    z_mut_mean  = tr_reps['z_mut'].mean(0)
    z_expr_mean = tr_reps['z_expr'].mean(0)
    z_clin_mean = tr_reps['z_clin'].mean(0)
    m_uncov_mean = (tr_reps['mut_uncov_h'].mean(0)
                    if tr_reps['mut_uncov_h'] is not None else None)
    e_uncov_mean = (tr_reps['expr_uncov_h'].mean(0)
                    if tr_reps['expr_uncov_h'] is not None else None)

    tr_clin45 = compute_clin_post_emb(model, tr_cat, tr_numT, device)
    te_clin45 = compute_clin_post_emb(model, te_cat, te_numT, device)

    flat = lambda t: t.reshape(t.shape[0], -1)
    tr_mut_flat, te_mut_flat = flat(tr_reps['mut_pathway_repr']), flat(te_reps['mut_pathway_repr'])

    results = {}

    # ── ② mut pathway-level（DeepExplainer）──
    print(f"  [3] ② mut pathway-level  (dim={tr_mut_flat.shape[1]}, DeepExplainer)...")
    w2 = MutPathwayReprWrapper(model, z_expr_mean, z_clin_mean, m_uncov_mean, n_pw, d)
    sv, _ = SA.run_shap(w2, te_mut_flat, tr_mut_flat,
                        n_background=args.n_background, device=device)
    sv_mut_pw = sv.reshape(len(te_idx), n_pw, d).sum(-1) if d > 1 else sv
    results['mut_pathway'] = (sv_mut_pw, shared['mut_burden'][te_idx], valid_pws)

    # ── ④ expr pathway-level ──
    print(f"  [4] ④ expr pathway-level  (dim={n_pw}, DeepExplainer)...")
    w4 = SA.ExprPathwayLevelWrapper(model, z_mut_mean, z_clin_mean, e_uncov_mean)
    sv, fv = SA.run_shap(w4, te_reps['expr_pathway_acts'], tr_reps['expr_pathway_acts'],
                         n_background=args.n_background, device=device)
    results['expr_pathway'] = (sv, fv, valid_pws)

    # ── ③ expr gene-level ──
    print(f"  [5] ③ expr gene-level  (dim={te_exprT.shape[1]}, DeepExplainer)...")
    w3 = SA.ExprGeneLevelWrapper(model, z_mut_mean, z_clin_mean, e_uncov_mean)
    sv, fv = SA.run_shap(w3, te_exprT, tr_exprT,
                         n_background=args.n_background, device=device)
    results['expr_gene'] = (sv, fv, shared['expr_genes'])

    # ── ⑤ unified pathway ──
    print(f"  [6] ⑤ unified pathway  (DeepExplainer)...")
    w5 = UnifiedStitchedWrapper(model, z_clin_mean, n_pw, d, m_uncov_mean, e_uncov_mean)
    te_uni = torch.cat([te_mut_flat, te_reps['expr_pathway_acts']], dim=1)
    tr_uni = torch.cat([tr_mut_flat, tr_reps['expr_pathway_acts']], dim=1)
    sv, _ = SA.run_shap(w5, te_uni, tr_uni,
                        n_background=args.n_background, device=device)
    split = n_pw * d
    sv_uni_mut = sv[:, :split].reshape(len(te_idx), n_pw, d).sum(-1) if d > 1 else sv[:, :split]
    sv_uni = np.concatenate([sv_uni_mut, sv[:, split:]], axis=1)
    fv_uni = np.concatenate([shared['mut_burden'][te_idx],
                             te_reps['expr_pathway_acts'].numpy()], axis=1)
    uni_names = [f"mut::{p}" for p in valid_pws] + [f"expr::{p}" for p in valid_pws]
    results['unified'] = (sv_uni, fv_uni, uni_names)

    # ── ① mut gene-level（GradientExplainer）──
    del w2, w4, w5, te_uni, tr_uni
    if device != 'cpu':
        torch.cuda.empty_cache()
    print(f"  [7] ① mut gene-level  (dim={tuple(te_gene.shape[1:])}, "
          f"GradientExplainer nsamples={args.grad_nsamples} batch={args.grad_batch})...")
    w1 = MutGeneEmbWrapper(model, z_expr_mean, z_clin_mean)
    sv_raw = run_grad_shap(w1, te_gene, tr_gene,
                           nsamples=args.grad_nsamples, batch_size=args.grad_batch,
                           n_background=args.grad_background, chunk=args.grad_chunk,
                           device=device, seed=args.seed + fold)
    sv_mut_gene = sv_raw.sum(-1)                       # [B, 1000]：對 emb 維加總
    results['mut_gene'] = (sv_mut_gene, shared['mut_mult'][te_idx], U.GENE_LIST)
    del sv_raw

    # ── ⑥ clinical ──
    print(f"  [8] ⑥ clinical post-emb  (dim=45 → agg 10)...")
    w6 = SA.ClinPostEmbWrapper(model, z_mut_mean, z_expr_mean)
    sv_clin_raw, _ = SA.run_shap(w6, te_clin45, tr_clin45,
                                 n_background=args.n_background, device=device)
    sv_clin = SA.aggregate_clin_shap(sv_clin_raw)
    fv_clin = np.concatenate([cat_arr[te_idx].astype(np.float32), te_num], axis=1)

    # ── ⑦ modality-level ──
    print(f"  [9] ⑦ modality-level  (dim={3 * args.fusion_dim})...")
    w7 = SA.ModalityLevelWrapper(model, args.fusion_dim)
    te_modal = torch.cat([te_reps['z_mut'], te_reps['z_expr'], te_reps['z_clin']], dim=1)
    tr_modal = torch.cat([tr_reps['z_mut'], tr_reps['z_expr'], tr_reps['z_clin']], dim=1)
    sv_modal_raw, _ = SA.run_shap(w7, te_modal, tr_modal,
                                  n_background=args.n_background, device=device)
    fd = args.fusion_dim
    sv_modal = np.stack([sv_modal_raw[:, :fd].sum(1),
                         sv_modal_raw[:, fd:2 * fd].sum(1),
                         sv_modal_raw[:, 2 * fd:].sum(1)], axis=1)

    # ── 落盤：per-fold CSV + PDF ──
    print("  [10] 輸出 per-fold CSV / PDF...")
    for key, color in [('mut_gene', '#2166ac'), ('mut_pathway', '#2166ac'),
                       ('expr_gene', '#d6604d'), ('expr_pathway', '#d6604d'),
                       ('unified', '#555555')]:
        sv_k, fv_k, names = results[key]
        top_k = (args.top_k_gene if 'gene' in key else
                 args.top_k_unified if key == 'unified' else args.top_k_pw)
        label = key.replace('_', ' ').title()
        SA.save_csv(sv_k, names, test_pids, os.path.join(out_dir, f'shap_{key}.csv'))
        SA.plot_bar(np.abs(sv_k).mean(0), names, f'Fold {fold} — {label} Mean |SHAP|',
                    os.path.join(out_dir, f'shap_{key}_bar.pdf'), top_k=top_k, color=color)
        SA.plot_directional_bar(sv_k.mean(0), names, f'Fold {fold} — {label} Directional',
                                os.path.join(out_dir, f'shap_{key}_directional.pdf'), top_k=top_k)
        SA.plot_beeswarm(sv_k, fv_k, names, f'Fold {fold} — {label} Beeswarm',
                         os.path.join(out_dir, f'shap_{key}_beeswarm.pdf'), top_k=top_k)

    SA.plot_comparison(results['mut_pathway'][0], results['expr_pathway'][0], valid_pws,
                       os.path.join(out_dir, 'shap_pathway_comparison.pdf'), top_k=args.top_k_pw)

    SA.save_csv(sv_clin, SA.CLIN_AGG_NAMES, test_pids, os.path.join(out_dir, 'shap_clin.csv'))
    SA.plot_bar(np.abs(sv_clin).mean(0), SA.CLIN_AGG_NAMES,
                f'Fold {fold} — Clinical Mean |SHAP|',
                os.path.join(out_dir, 'shap_clin_bar.pdf'), top_k=10, color='#4dac26')
    SA.plot_directional_bar(sv_clin.mean(0), SA.CLIN_AGG_NAMES,
                            f'Fold {fold} — Clinical Directional',
                            os.path.join(out_dir, 'shap_clin_directional.pdf'), top_k=10)
    SA.plot_beeswarm(sv_clin, fv_clin, SA.CLIN_AGG_NAMES, f'Fold {fold} — Clinical Beeswarm',
                     os.path.join(out_dir, 'shap_clin_beeswarm.pdf'), top_k=10)

    SA.save_csv(sv_modal, SA.MODALITY_NAMES, test_pids,
                os.path.join(out_dir, 'shap_modality.csv'))
    SA.plot_modality_contribution(np.abs(sv_modal).mean(0), sv_modal.mean(0),
                                  f'Fold {fold} — Modality Contribution',
                                  os.path.join(out_dir, 'shap_modality.pdf'))

    m_abs = np.abs(sv_modal).mean(0)
    print(f"      modality |SHAP|:  Mut={m_abs[0]:.4e}  Expr={m_abs[1]:.4e}  Clin={m_abs[2]:.4e}")

    del encs, head, model
    if device != 'cpu':
        torch.cuda.empty_cache()

    return dict(
        n_samples  = len(te_idx),
        shap       = {k: v[0] for k, v in results.items()},
        feat       = {k: v[1] for k, v in results.items()},
        names      = {k: v[2] for k, v in results.items()},
        clin_shap  = sv_clin, clin_feat = fv_clin,
        modal_shap = sv_modal,
    )


# ===========================================================================
# 跨折彙整
# ===========================================================================
def aggregate(args, fold_results, shared):
    agg_out = os.path.join(shared['output_dir'], 'aggregated')
    os.makedirs(agg_out, exist_ok=True)
    print(f"\n{'='*68}\n  跨 {args.n_folds} 折彙整 → {agg_out}\n{'='*68}")

    total = sum(r['n_samples'] for r in fold_results)
    w = [r['n_samples'] / total for r in fold_results]
    names = fold_results[0]['names']
    valid_pws = shared['valid_pathways']

    for key, color in [('mut_gene', '#2166ac'), ('mut_pathway', '#2166ac'),
                       ('expr_gene', '#d6604d'), ('expr_pathway', '#d6604d'),
                       ('unified', '#555555')]:
        abs_k = sum(wi * np.abs(r['shap'][key]).mean(0) for wi, r in zip(w, fold_results))
        dir_k = sum(wi * r['shap'][key].mean(0)         for wi, r in zip(w, fold_results))
        raw_s = np.concatenate([r['shap'][key] for r in fold_results], axis=0)
        raw_f = np.concatenate([r['feat'][key] for r in fold_results], axis=0)
        fn    = names[key]
        top_k = (args.top_k_gene if 'gene' in key else
                 args.top_k_unified if key == 'unified' else args.top_k_pw)
        label = key.replace('_', ' ').title()

        pd.DataFrame({'feature': fn, 'mean_abs_shap': abs_k, 'mean_shap': dir_k}) \
            .sort_values('mean_abs_shap', ascending=False) \
            .to_csv(os.path.join(agg_out, f'shap_{key}_aggregated.csv'), index=False)
        SA.plot_bar(abs_k, fn, f'All {args.n_folds} Folds — {label} Mean |SHAP|',
                    os.path.join(agg_out, f'shap_{key}_bar_aggregated.pdf'),
                    top_k=top_k, color=color)
        SA.plot_directional_bar(dir_k, fn, f'All {args.n_folds} Folds — {label} Directional',
                                os.path.join(agg_out, f'shap_{key}_directional_aggregated.pdf'),
                                top_k=top_k)
        SA.plot_beeswarm(raw_s, raw_f, fn, f'All {args.n_folds} Folds — {label} Beeswarm',
                         os.path.join(agg_out, f'shap_{key}_beeswarm_aggregated.pdf'),
                         top_k=top_k)
        if key == 'mut_pathway':
            mut_abs = abs_k
        if key == 'expr_pathway':
            expr_abs = abs_k

    SA.plot_comparison(mut_abs.reshape(1, -1), expr_abs.reshape(1, -1), valid_pws,
                       os.path.join(agg_out, 'shap_pathway_comparison_aggregated.pdf'),
                       top_k=args.top_k_pw)

    # clinical
    c_abs = sum(wi * np.abs(r['clin_shap']).mean(0) for wi, r in zip(w, fold_results))
    c_dir = sum(wi * r['clin_shap'].mean(0)         for wi, r in zip(w, fold_results))
    c_raw = np.concatenate([r['clin_shap'] for r in fold_results], axis=0)
    c_fv  = np.concatenate([r['clin_feat'] for r in fold_results], axis=0)
    pd.DataFrame({'feature': SA.CLIN_AGG_NAMES, 'mean_abs_shap': c_abs, 'mean_shap': c_dir}) \
        .sort_values('mean_abs_shap', ascending=False) \
        .to_csv(os.path.join(agg_out, 'shap_clin_aggregated.csv'), index=False)
    SA.plot_bar(c_abs, SA.CLIN_AGG_NAMES, f'All {args.n_folds} Folds — Clinical Mean |SHAP|',
                os.path.join(agg_out, 'shap_clin_bar_aggregated.pdf'), top_k=10, color='#4dac26')
    SA.plot_directional_bar(c_dir, SA.CLIN_AGG_NAMES,
                            f'All {args.n_folds} Folds — Clinical Directional',
                            os.path.join(agg_out, 'shap_clin_directional_aggregated.pdf'), top_k=10)
    SA.plot_beeswarm(c_raw, c_fv, SA.CLIN_AGG_NAMES,
                     f'All {args.n_folds} Folds — Clinical Beeswarm',
                     os.path.join(agg_out, 'shap_clin_beeswarm_aggregated.pdf'), top_k=10)

    # modality
    m_abs = sum(wi * np.abs(r['modal_shap']).mean(0) for wi, r in zip(w, fold_results))
    m_dir = sum(wi * r['modal_shap'].mean(0)         for wi, r in zip(w, fold_results))
    pd.DataFrame({'modality': SA.MODALITY_NAMES, 'mean_abs_shap': m_abs, 'mean_shap': m_dir,
                  'contribution_pct': m_abs / (m_abs.sum() + 1e-12) * 100}) \
        .sort_values('mean_abs_shap', ascending=False) \
        .to_csv(os.path.join(agg_out, 'shap_modality_aggregated.csv'), index=False)
    SA.plot_modality_contribution(m_abs, m_dir,
                                  f'All {args.n_folds} Folds — Modality Contribution',
                                  os.path.join(agg_out, 'shap_modality_aggregated.pdf'))

    print("  Modality contribution:")
    for nm, v in zip(SA.MODALITY_NAMES, m_abs):
        print(f"    {nm:<12}: {v:.4e}  ({v / m_abs.sum() * 100:.1f}%)")

    # 複製代表性 PDF 到 results/figures/
    import shutil
    fig_dir = os.path.join(shared['results_dir'], 'figures')
    os.makedirs(fig_dir, exist_ok=True)
    for f in ['shap_modality_aggregated.pdf', 'shap_mut_gene_bar_aggregated.pdf',
              'shap_mut_pathway_bar_aggregated.pdf', 'shap_expr_gene_bar_aggregated.pdf',
              'shap_expr_pathway_bar_aggregated.pdf', 'shap_clin_bar_aggregated.pdf',
              'shap_unified_bar_aggregated.pdf', 'shap_pathway_comparison_aggregated.pdf']:
        src = os.path.join(agg_out, f)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(fig_dir, f'{args.exp_name}_internal_{f}'))


# ===========================================================================
# Main
# ===========================================================================
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fusion", required=True,
                   choices=['crossattn', 'gated', 'symmetric'])
    p.add_argument("--results_dir", required=True)
    p.add_argument("--exp_name", required=True, help="stitched checkpoint 前綴")
    p.add_argument("--output_dir", default=None, help="預設 {results_dir}/shap_internal")

    p.add_argument("--data", default="LIHC/data/LIHC_mutation_clinical_1000genes.csv")
    p.add_argument("--expression",
                   default="LIHC/data/TCGA-LIHC_filtered_1000genes_intersection.csv")
    p.add_argument("--npz", default="LIHC/data/gene_embeddings_1000genes.npz")
    p.add_argument("--gmt", default="pathway_db/msigdb/c5.all.v2026.1.Hs.symbols.gmt")
    p.add_argument("--min_mut_genes", type=int, default=15)

    p.add_argument("--mut_ckpt_tmpl", default=(
        "LIHC/results/sa_gated_dropout_tuning/do0.0_ln/models/"
        "sa_gated_do0.0_ln_unimodal_mut_mut_fold{fold}.pt"))
    p.add_argument("--expr_ckpt_tmpl", default=(
        "LIHC/results/c5all_cos_v14/ablation/models/"
        "c5all_cos_v14_unimodal_expr_expr_fold{fold}.pt"))
    p.add_argument("--clin_ckpt_tmpl", default=(
        "LIHC/results/c5all_cos_v14/ablation/models/"
        "c5all_cos_v14_unimodal_clin_clin_fold{fold}.pt"))

    # encoder config（與訓練腳本一致）
    p.add_argument("--mut_aggregation", default="sa_gated")
    p.add_argument("--mut_hidden", type=int, default=64)
    p.add_argument("--agg_proj_dim", type=int, default=64)
    p.add_argument("--agg_n_heads", type=int, default=4)
    p.add_argument("--expr_hidden", type=int, default=128)
    p.add_argument("--clin_hidden", type=int, default=64)
    p.add_argument("--enc_n_heads", type=int, default=4)
    p.add_argument("--uncovered_hidden", type=int, default=64)
    p.add_argument("--gene_proj_hidden", type=int, default=256)

    # fusion head config
    p.add_argument("--fusion_dim", type=int, default=128)
    p.add_argument("--fusion_heads", type=int, default=4, help="crossattn 用")
    p.add_argument("--attn_hidden", type=int, default=64, help="gated 用")
    p.add_argument("--dropout", type=float, default=0.35)

    # SHAP
    p.add_argument("--n_background", type=int, default=50, help="DeepExplainer background")
    p.add_argument("--grad_nsamples", type=int, default=64,
                   help="GradientExplainer 每個樣本的插值取樣數（mut gene-level）")
    p.add_argument("--grad_background", type=int, default=32)
    p.add_argument("--grad_batch", type=int, default=4,
                   help="aggregator MHA 安全批次；勿調大（fused-kernel int32 問題）")
    p.add_argument("--grad_chunk", type=int, default=8, help="一次歸因幾個 test 樣本")
    p.add_argument("--enc_batch", type=int, default=4)
    p.add_argument("--top_k_gene", type=int, default=20)
    p.add_argument("--top_k_pw", type=int, default=20)
    p.add_argument("--top_k_unified", type=int, default=30)

    p.add_argument("--n_folds", type=int, default=5)
    p.add_argument("--limit_folds", type=int, default=0,
                   help="只跑前 N 折（冒煙測試用；不改變 5-way 切法）")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu", type=int, default=0)
    args = p.parse_args()

    def abspath(rel):
        return os.path.join(_HERE, "..", "..", rel) if not os.path.isabs(rel) else rel

    results_dir = abspath(args.results_dir)
    output_dir  = args.output_dir or os.path.join(results_dir, 'shap_internal')
    output_dir  = abspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    device = (f"cuda:{args.gpu}" if torch.cuda.is_available() and args.gpu >= 0 else "cpu")
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print("=" * 68)
    print(f"  Stitched intra-modality SHAP  |  fusion={args.fusion}  |  {args.exp_name}")
    print(f"  device={device}  folds={args.n_folds}  deep_bg={args.n_background}  "
          f"grad_nsamples={args.grad_nsamples}")
    print(f"  output: {output_dir}")
    print("=" * 68)

    # ── 資料（與 stitched 訓練逐字一致）──
    df = pd.read_csv(abspath(args.data))
    df = U.three_way_intersect(df, abspath(args.expression))
    pids = df["Patient ID"].astype(str).tolist()
    event_times = df["OS_time"].values.astype(np.float32)
    event_flags = df["OS_event"].values.astype(np.float32)

    mappings, cat_cardinals = U.build_cat_mappings(df, U.CAT_COLS)
    cat_arr  = U.encode_categorical(df, mappings, U.CAT_COLS)
    num_arr  = df[U.NUM_COLS].fillna(0).values.astype(np.float32)
    gene_arr, emb_dim = U.load_embeddings_from_npz(abspath(args.npz), pids)
    expr_arr, expr_genes = U.load_expression(abspath(args.expression), pids)
    masks, valid_pathways = U.build_pathway_masks(
        abspath(args.gmt), U.GENE_LIST, expr_genes, min_mut_genes=args.min_mut_genes)
    n_pw = masks['n_pathways']

    # beeswarm 用的 feature value：每基因突變 multiplicity、每 pathway 突變負荷
    mult_cols = [f"{g}_multiplicity" for g in U.GENE_LIST]
    missing   = [c for c in mult_cols if c not in df.columns]
    if missing:
        raise KeyError(f"缺少 {len(missing)} 個 *_multiplicity 欄位，例如 {missing[:3]}")
    mut_mult = df[mult_cols].fillna(0).values.astype(np.float32)      # [N, 1000]

    binm = np.zeros((len(U.GENE_LIST), n_pw), dtype=np.float32)
    for g, pw in masks['mut_mask_idx']:
        binm[g, pw] = 1.0
    pw_sizes  = np.maximum(binm.sum(0), 1.0)
    mut_burden = ((mut_mult > 0).astype(np.float32) @ binm) / pw_sizes  # [N, n_pw] 成員突變比例

    # ── fold split（與訓練同一套）──
    strat = (event_flags * 2 + (event_times > np.median(event_times))).astype(int)
    skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    folds = list(skf.split(np.zeros(len(df)), strat))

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

    shared = dict(
        abspath=abspath, results_dir=results_dir, output_dir=output_dir,
        folds=folds, masks=masks, valid_pathways=valid_pathways,
        gene_arr=gene_arr, expr_arr=expr_arr, cat_arr=cat_arr, num_arr=num_arr,
        expr_genes=expr_genes, pids=pids, emb_dim=emb_dim,
        cat_cardinals=cat_cardinals, enc_cfg=enc_cfg,
        mut_mult=mut_mult, mut_burden=mut_burden,
    )

    n_run = args.limit_folds if args.limit_folds > 0 else args.n_folds
    fold_results = [run_fold(args, f, shared, device) for f in range(1, n_run + 1)]
    aggregate(args, fold_results, shared)

    print(f"\n{'='*68}\n  完成。結果: {output_dir}/\n{'='*68}")


if __name__ == '__main__':
    main()
