# -*- coding: utf-8 -*-
"""
shap_analysis.py
================
TCGA-LIHC 三模態 Cox 模型的 SHAP 特徵重要性分析。
基於 pathway_encoders.py 與 03_train_pathway_trimodal_selfattn.py。

模型架構：
  pathway_encoders.py
    - PathwaySelfAttentionPooling  (multi-head self-attention + mean pooling)
    - MutationPathwayEncoder
    - ExpressionPathwayEncoder
  訓練腳本
    - ClinicalEncoder
    - TrimodalIlseGatedAttnFusion  (Ilse et al. 2018 gated attention, softmax across modalities)
    - TrimodalCoxModel
    - Checkpoint: {results_dir}/models/{exp_name}_fold{fold}.pt

五個分析層次：
  ① MutGeneLevelWrapper
        SHAP 輸入: gene_scores [B, 352]   (gene_proj 輸出後的純量)
        固定:      z_expr_mean, z_clin_mean
        回答: 哪個突變基因（embedding 壓縮後）對 risk 最重要？

  ② MutPathwayLevelWrapper
        SHAP 輸入: mut_pathway_acts [B, N_pw]  (KEGG mask aggregation 後)
        固定:      uncov_h_mean, z_expr_mean, z_clin_mean
        回答: 哪條 KEGG pathway 的突變訊號對 risk 最重要？

  ③ ExprGeneLevelWrapper
        SHAP 輸入: expr [B, N_expr]        (fold-wise 標準化後的 RNA-seq)
        固定:      z_mut_mean, z_clin_mean
        回答: 哪個基因的表現量對 risk 最重要？（語義最直接）

  ④ ExprPathwayLevelWrapper
        SHAP 輸入: expr_pathway_acts [B, N_pw] (sparse weighted aggregation 後)
        固定:      uncov_h_mean, z_mut_mean, z_clin_mean
        回答: 哪條 KEGG pathway 的表現量訊號對 risk 最重要？

  ⑤ UnifiedPathwayWrapper
        SHAP 輸入: concat([mut_pw, expr_pw]) [B, N_pw x 2]
        固定:      z_clin_mean
        回答: 跨模態統一排名，突變端與表現量端 pathway 的相對重要性？

Background/Baseline：各層輸入的訓練集均值（n_background 個樣本抽樣）。
SHAP 方法：shap.GradientExplainer（適合含 self-attention + LayerNorm 的架構）。

使用方式：
    python shap_analysis.py \\
        --data        data/LIHC_mutation_clinical.csv \\
        --expression  data/TCGALIHC_filtered_1000genes.csv \\
        --npz         data/gene_embeddings_352genes.npz \\
        --gmt         data/20230205_kegg_hsa.gmt \\
        --results_dir results/trimodal_gatedattn_v1 \\
        --exp_name    trimodal_gatedattn_v1 \\
        --fold        1 \\
        --output_dir  shap_results/
"""

import argparse
import importlib.util
import os
import random
import sys
import warnings
from typing import Dict, List, Optional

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

# pathway_encoders.py 與此腳本放同一目錄
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pathway_encoders import (
    build_kegg_masks,
    MutationPathwayEncoder,
    ExpressionPathwayEncoder,
)


# ============================================================
# 常數（與 03_train_pathway_trimodal_selfattn.py 完全一致）
# ============================================================

GENE_LIST = [
    "ABCA13","ABL1","ACVR1","AGO2","AKT2","AKT3","ALB","ALK","ALOX12B","ANKRD11",
    "APC","APOB","ARID1A","ARID1B","ARID2","ARID5B","ASXL1","ASXL2","ATM","ATR",
    "AURKA","AXIN1","AXIN2","B2M","BAP1","BARD1","BCL2","BCL6","BLM","BMPR1A",
    "BRCA1","BRCA2","BRD4","BRIP1","CALR","CARD11","CASP8","CBFB","CBL","CCND1",
    "CCND2","CCNE1","CD276","CD79B","CDC42","CDC73","CDH1","CDK12","CDKN1A","CDKN1B",
    "CDKN2A","CDKN2B","CDKN2C","CENPA","CHEK1","CHEK2","CIC","CREBBP","CSDE1","CSF3R",
    "CSMD3","CTCF","CTLA4","CTNNB1","CXCR4","CYLD","CYSLTR2","DAXX","DCUN1D1","DDR2",
    "DICER1","DIS3","DNAJB1","DNMT1","DNMT3A","DNMT3B","DOT1L","DROSHA","DUSP4","E2F3",
    "EED","EGFL7","EGFR","EIF4A2","ELF3","EP300","EPAS1","EPHA3","EPHA5","EPHA7",
    "EPHB1","ERBB2","ERBB3","ERBB4","ERCC2","ERCC3","ERCC4","ERF","ERG","ERRFI1",
    "ESR1","ETV6","EZH1","EZH2","FANCA","FANCC","FAT1","FBXW7","FGF3","FGFR1",
    "FGFR2","FGFR3","FGFR4","FH","FLCN","FLG","FLT1","FLT3","FLT4","FOXL2",
    "FOXO1","FOXP1","FUBP1","FYN","GATA2","GATA3","GLI1","GNAQ","GNAS","GPS2",
    "GREM1","GRIN2A","GSK3B","HGF","HLA-A","HLA-B","HNF1A","HOXB13","ICOSLG","IDH1",
    "IDH2","IFNGR1","IGF1R","IGF2","IKBKE","IKZF1","IL10","INHA","INHBA","INPP4A",
    "INPP4B","INPPL1","INSR","IRF4","IRS1","IRS2","JAK1","JAK2","JAK3","JUN",
    "KDM5A","KDR","KEAP1","KIT","KMT2A","KMT2B","KMT2C","KMT2D","KNSTRN","KRAS",
    "LATS1","LATS2","LRP1B","LYN","MALT1","MAP2K1","MAP2K2","MAP2K4","MAP3K1","MAP3K13",
    "MAPK1","MAPKAP1","MCL1","MDC1","MDM2","MEN1","MET","MGA","MITF","MLH1",
    "MSH2","MSH3","MSH6","MST1","MST1R","MTOR","MUC16","MUTYH","MYC","MYCL",
    "MYCN","MYD88","MYOD1","NBN","NCOA3","NCOR1","NEGR1","NF1","NF2","NFE2L2",
    "NFKBIA","NKX2-1","NKX3-1","NOTCH1","NOTCH2","NOTCH3","NOTCH4","NPM1","NRAS","NSD1",
    "NTHL1","NTRK1","NTRK2","NTRK3","NUF2","NUP93","OBSCN","PAK1","PALB2","PARP1",
    "PBRM1","PCLO","PDCD1","PDCD1LG2","PDGFRA","PDGFRB","PGR","PIK3C2G","PIK3CA","PIK3CB",
    "PIK3CD","PIK3CG","PIK3R1","PIK3R2","PIK3R3","PIM1","PLCG2","PMS1","PMS2","PNRC1",
    "POLD1","POLE","PPARG","PPM1D","PPP2R1A","PPP6C","PRDM1","PRDM14","PREX2","PRKD1",
    "PTCH1","PTEN","PTP4A1","PTPN11","PTPRD","PTPRS","PTPRT","RAC2","RAD21","RAD50",
    "RAD51","RAD51B","RAD51D","RAF1","RARA","RASA1","RB1","RECQL","RECQL4","REL",
    "RET","RHEB","RICTOR","RIT1","RNF43","ROS1","RPS6KA4","RPS6KB2","RPTOR","RTEL1",
    "RXRA","RYR2","SDHA","SDHAF2","SDHB","SESN1","SESN2","SESN3","SETD2","SF3B1",
    "SH2B3","SHOC2","SHQ1","SLX4","SMAD3","SMAD4","SMARCA4","SMARCB1","SMARCD1","SMO",
    "SMYD3","SOS1","SOX9","SPEN","SPOP","SRC","STAT3","STAT5A","STAT5B","STK11",
    "STK19","STK40","SUFU","SUZ12","SYK","TAP1","TBX3","TCF3","TCF7L2","TEK",
    "TERT","TET1","TET2","TGFBR1","TGFBR2","TMEM127","TMPRSS2","TOP1","TP53","TP53BP1",
    "TP63","TRAF7","TSC1","TSC2","TTN","UPF1","VEGFA","WT1","XIRP2","XPO1",
    "YES1","ZFHX3",
]
N_GENES = len(GENE_LIST)  # 352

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

# ClinicalEncoder 固定超參（與訓練腳本一致）
CAT_EMB_DIM = 8   # 每個類別特徵的 embedding 維度
N_CAT_FEATS = len(CAT_COLS)   # 5

# SHAP ⑥ 聚合後的 10 個臨床特徵名稱（5 cat + 5 num）
CLIN_AGG_NAMES = [
    'Sex', 'AJCC Stage', 'AJCC T-Stage', 'AJCC N-Stage', 'AJCC M-Stage',
] + NUM_COLS


# ============================================================
# 資料載入工具（與訓練腳本邏輯完全一致）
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
    df_aligned   = df_mut[
        df_mut['Patient ID'].astype(str).isin(common)
    ].reset_index(drop=True)
    print(f"  突變資料樣本   : {len(df_mut)}")
    print(f"  表現量資料樣本 : {len(expr_pid_set)}")
    print(f"  三方交集樣本   : {len(df_aligned)}")
    return df_aligned


def load_embeddings_from_npz(npz_path, patient_ids):
    print(f"  載入 NPZ: {npz_path}")
    data    = np.load(npz_path, allow_pickle=True)
    sample  = data[data.files[0]]
    emb_dim = sample.shape[1]
    assert sample.shape[0] == N_GENES, \
        f"NPZ gene 數 {sample.shape[0]} 與 GENE_LIST {N_GENES} 不符"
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
        df_expr = df_expr.groupby(level=0).mean()
    expr_genes = list(df_expr.columns)
    out        = np.full((len(patient_ids), len(expr_genes)), np.nan, dtype=np.float32)
    missing    = 0
    for i, pid in enumerate(patient_ids):
        if pid in df_expr.index:
            out[i] = df_expr.loc[pid].values.astype(np.float32)
        else:
            missing += 1
    if missing:
        print(f"  ⚠  {missing} 個 patient 無表現量")
    return out, expr_genes


def fill_expr_missing(expr_raw, train_idx):
    """用訓練集均值補缺失值。"""
    train_mean = np.nanmean(expr_raw[train_idx], axis=0)
    for i in range(len(expr_raw)):
        nan_mask = np.isnan(expr_raw[i])
        if nan_mask.any():
            expr_raw[i, nan_mask] = train_mean[nan_mask]
    return expr_raw


# ============================================================
# 計算中間表示
# ============================================================

@torch.no_grad()
def compute_intermediate_representations(
    model:    nn.Module,
    gene_emb: torch.Tensor,
    expr:     torch.Tensor,
    cat_feat: torch.Tensor,
    num_feat: torch.Tensor,
    device:   torch.device,
) -> Dict:
    """
    逐步拆解兩個 encoder，擷取 KEGG mask aggregation 後的 pathway activation。

    回傳鍵值：
      mut_gene_scores    [N, 352]         gene_proj 輸出（SHAP ① 的輸入介面）
      mut_pathway_acts   [N, N_pw]        KEGG mask aggregation 後（SHAP ② 的輸入介面）
      mut_uncov_h        [N, hidden//2] or None
      z_mut              [N, fusion_dim]

      expr_pathway_acts  [N, N_pw]        sparse weight aggregation + leaky_relu 後（SHAP ④ 的輸入介面）
      expr_uncov_h       [N, hidden//2] or None
      z_expr             [N, fusion_dim]

      z_clin             [N, fusion_dim]
    """
    model.eval()
    enc_m = model.mut_encoder
    enc_e = model.expr_encoder

    gene_emb = gene_emb.to(device)
    expr     = expr.to(device)
    cat_feat = cat_feat.to(device)
    num_feat = num_feat.to(device)

    # ── Mutation encoder ─────────────────────────────────────
    # Step 1: gene_proj → [N, 352]
    gene_scores = enc_m.gene_proj(gene_emb).squeeze(-1)

    # Step 2: KEGG mask aggregation → [N, N_pw]
    mut_pathway_acts = torch.matmul(gene_scores, enc_m.mut_kegg_mask)

    # Step 3+4: pathway_emb + PathwaySelfAttentionPooling
    pw_h_m  = enc_m.pathway_emb(mut_pathway_acts.unsqueeze(-1))
    pooled_m, _ = enc_m.pathway_attn(pw_h_m)

    # Step 5: uncovered branch
    if enc_m.has_uncovered:
        uncov_scores = gene_scores[:, enc_m.uncovered_idx]
        mut_uncov_h  = enc_m.uncovered_branch(uncov_scores)
        merged_m     = torch.cat([pooled_m, mut_uncov_h], dim=1)
    else:
        mut_uncov_h = None
        merged_m    = pooled_m

    z_mut = enc_m.output_proj(merged_m)

    # ── Expression encoder ───────────────────────────────────
    # Step 1+2: sparse weight aggregation + leaky_relu → [N, N_pw]
    W_e               = enc_e._sparse_weight_matrix(device)
    expr_pathway_acts = torch.matmul(expr, W_e) + enc_e.pathway_bias
    expr_pathway_acts = F.leaky_relu(expr_pathway_acts, negative_slope=0.1)

    # Step 3+4
    pw_h_e  = enc_e.pathway_emb(expr_pathway_acts.unsqueeze(-1))
    pooled_e, _ = enc_e.pathway_attn(pw_h_e)

    # Step 5
    if enc_e.has_uncovered:
        uncov_e      = expr[:, enc_e.uncovered_idx]
        expr_uncov_h = enc_e.uncovered_branch(uncov_e)
        merged_e     = torch.cat([pooled_e, expr_uncov_h], dim=1)
    else:
        expr_uncov_h = None
        merged_e     = pooled_e

    z_expr = enc_e.output_proj(merged_e)

    # ── Clinical encoder ─────────────────────────────────────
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
def compute_clin_post_emb(
    model:    nn.Module,
    cat_feat: torch.Tensor,
    num_feat: torch.Tensor,
    device:   torch.device,
) -> torch.Tensor:
    """
    擷取 ClinicalEncoder Embedding 層輸出後的 45 維連續向量。

    ClinicalEncoder.forward() 的前半段：
      cat_feat [B, 5] → 5 × Embedding(card, 8) → [B, 40]
      num_feat [B, 5] → 直接拼接
      combined → [B, 45]   ← 本函式回傳此向量

    此向量對 MLP 全可微，可直接作為 GradientExplainer 的輸入。
    """
    model.eval()
    cat_feat = cat_feat.to(device)
    num_feat = num_feat.to(device)
    enc_c = model.clin_encoder
    embs  = [emb(cat_feat[:, i]) for i, emb in enumerate(enc_c.cat_embs)]
    combined = torch.cat(embs + [num_feat], dim=1)  # [B, 45]
    return combined.cpu()


def aggregate_clin_shap(
    shap_raw: np.ndarray,
    n_cat: int = N_CAT_FEATS,
    emb_dim: int = CAT_EMB_DIM,
) -> np.ndarray:
    """
    將 [B, 45] 的原始 clinical post-embedding SHAP 聚合為 [B, 10]。

    前 n_cat * emb_dim 欄（=40）對應 5 個類別特徵的 embedding 向量，
    每 emb_dim 個維度代表同一類別特徵 → 以 signed sum 聚合：
      agg[b, j] = sign(mean(chunk)) × L2_norm(chunk)
    後 5 欄（數值特徵）直接保留。
    """
    B   = shap_raw.shape[0]
    agg = np.zeros((B, n_cat + 5), dtype=np.float32)
    for j in range(n_cat):
        chunk      = shap_raw[:, j * emb_dim:(j + 1) * emb_dim]  # [B, 8]
        signs      = np.sign(chunk.mean(axis=1))                   # [B]
        l2_norms   = np.sqrt((chunk ** 2).sum(axis=1))             # [B]
        agg[:, j]  = signs * l2_norms
    agg[:, n_cat:] = shap_raw[:, n_cat * emb_dim:]                 # 數值特徵直接保留
    return agg


# ============================================================
# SHAP Wrapper 基礎類別
# ============================================================

class _WrapperBase(nn.Module):
    """
    所有 SHAP wrapper 的基礎類別。
    被「固定」的 modality 以訓練集均值的 latent vector 代入，儲存為 buffer
    以自動跟隨 device 移動。
    """

    def __init__(self):
        super().__init__()

    def _set_fixed(self, name: str, mean_vec: torch.Tensor):
        """儲存 1D 均值向量為 [1, D] buffer。"""
        self.register_buffer(name, mean_vec.unsqueeze(0))

    def _expand(self, name: str, B: int) -> torch.Tensor:
        """把 [1, D] buffer broadcast 到 [B, D]。"""
        return getattr(self, name).expand(B, -1)


# ============================================================
# Wrapper ①：Gene-level SHAP — Mutation modality
# ============================================================

class MutGeneLevelWrapper(_WrapperBase):
    """
    SHAP 輸入 : gene_scores [B, 352]
    固定       : z_expr_mean, z_clin_mean
    輸出       : risk score [B]
    """

    def __init__(self, model, z_expr_mean, z_clin_mean,
                 mut_uncov_h_mean=None):
        super().__init__()
        self.enc_m     = model.mut_encoder
        self.fusion    = model.fusion
        self.risk_head = model.risk_head
        self._set_fixed('z_expr_mean', z_expr_mean)
        self._set_fixed('z_clin_mean', z_clin_mean)
        if mut_uncov_h_mean is not None:
            self._set_fixed('uncov_h_mean', mut_uncov_h_mean)
        self.has_uncov = mut_uncov_h_mean is not None

    def forward(self, gene_scores: torch.Tensor) -> torch.Tensor:
        B = gene_scores.shape[0]
        pathway_acts  = torch.matmul(gene_scores, self.enc_m.mut_kegg_mask)
        pw_h          = self.enc_m.pathway_emb(pathway_acts.unsqueeze(-1))
        pooled, _     = self.enc_m.pathway_attn(pw_h)
        if self.has_uncov:
            merged = torch.cat([pooled, self._expand('uncov_h_mean', B)], dim=1)
        else:
            merged = pooled
        z_mut         = self.enc_m.output_proj(merged)
        z_fused, _    = self.fusion(z_mut,
                                    self._expand('z_expr_mean', B),
                                    self._expand('z_clin_mean', B))
        return self.risk_head(z_fused)


# ============================================================
# Wrapper ②：Pathway-level SHAP — Mutation modality
# ============================================================

class MutPathwayLevelWrapper(_WrapperBase):
    """
    SHAP 輸入 : mut_pathway_acts [B, N_pw]
    固定       : mut_uncov_h_mean, z_expr_mean, z_clin_mean
    輸出       : risk score [B]
    """

    def __init__(self, model, z_expr_mean, z_clin_mean,
                 mut_uncov_h_mean=None):
        super().__init__()
        self.enc_m     = model.mut_encoder
        self.fusion    = model.fusion
        self.risk_head = model.risk_head
        self._set_fixed('z_expr_mean', z_expr_mean)
        self._set_fixed('z_clin_mean', z_clin_mean)
        if mut_uncov_h_mean is not None:
            self._set_fixed('uncov_h_mean', mut_uncov_h_mean)
        self.has_uncov = mut_uncov_h_mean is not None

    def forward(self, pathway_acts: torch.Tensor) -> torch.Tensor:
        B             = pathway_acts.shape[0]
        pw_h          = self.enc_m.pathway_emb(pathway_acts.unsqueeze(-1))
        pooled, _     = self.enc_m.pathway_attn(pw_h)
        if self.has_uncov:
            merged = torch.cat([pooled, self._expand('uncov_h_mean', B)], dim=1)
        else:
            merged = pooled
        z_mut         = self.enc_m.output_proj(merged)
        z_fused, _    = self.fusion(z_mut,
                                    self._expand('z_expr_mean', B),
                                    self._expand('z_clin_mean', B))
        return self.risk_head(z_fused)


# ============================================================
# Wrapper ③：Gene-level SHAP — Expression modality
# ============================================================

class ExprGeneLevelWrapper(_WrapperBase):
    """
    SHAP 輸入 : expr [B, N_expr]（fold-wise 標準化後的 RNA-seq）
    固定       : z_mut_mean, z_clin_mean
    輸出       : risk score [B]
    五個 wrapper 中語義最直接：輸入是真實的表現量值。
    """

    def __init__(self, model, z_mut_mean, z_clin_mean):
        super().__init__()
        self.enc_e     = model.expr_encoder
        self.fusion    = model.fusion
        self.risk_head = model.risk_head
        self._set_fixed('z_mut_mean',  z_mut_mean)
        self._set_fixed('z_clin_mean', z_clin_mean)

    def forward(self, expr: torch.Tensor) -> torch.Tensor:
        B             = expr.shape[0]
        z_expr, _     = self.enc_e(expr)
        z_fused, _    = self.fusion(self._expand('z_mut_mean', B),
                                    z_expr,
                                    self._expand('z_clin_mean', B))
        return self.risk_head(z_fused)


# ============================================================
# Wrapper ④：Pathway-level SHAP — Expression modality
# ============================================================

class ExprPathwayLevelWrapper(_WrapperBase):
    """
    SHAP 輸入 : expr_pathway_acts [B, N_pw]（已過 leaky_relu）
    固定       : expr_uncov_h_mean, z_mut_mean, z_clin_mean
    輸出       : risk score [B]
    """

    def __init__(self, model, z_mut_mean, z_clin_mean,
                 expr_uncov_h_mean=None):
        super().__init__()
        self.enc_e     = model.expr_encoder
        self.fusion    = model.fusion
        self.risk_head = model.risk_head
        self._set_fixed('z_mut_mean',  z_mut_mean)
        self._set_fixed('z_clin_mean', z_clin_mean)
        if expr_uncov_h_mean is not None:
            self._set_fixed('uncov_h_mean', expr_uncov_h_mean)
        self.has_uncov = expr_uncov_h_mean is not None

    def forward(self, pathway_acts: torch.Tensor) -> torch.Tensor:
        B             = pathway_acts.shape[0]
        pw_h          = self.enc_e.pathway_emb(pathway_acts.unsqueeze(-1))
        pooled, _     = self.enc_e.pathway_attn(pw_h)
        if self.has_uncov:
            merged = torch.cat([pooled, self._expand('uncov_h_mean', B)], dim=1)
        else:
            merged = pooled
        z_expr        = self.enc_e.output_proj(merged)
        z_fused, _    = self.fusion(self._expand('z_mut_mean', B),
                                    z_expr,
                                    self._expand('z_clin_mean', B))
        return self.risk_head(z_fused)


# ============================================================
# Wrapper ⑤：統一跨模態 Pathway-level SHAP
# ============================================================

class UnifiedPathwayWrapper(_WrapperBase):
    """
    SHAP 輸入 : concat([mut_pathway_acts, expr_pathway_acts]) [B, N_pw x 2]
    固定       : z_clin_mean
    輸出       : risk score [B]

    前 N_pw 維對應 "mut::{pathway_name}"，後 N_pw 維對應 "expr::{pathway_name}"。
    """

    def __init__(self, model, z_clin_mean, n_pw,
                 mut_uncov_h_mean=None, expr_uncov_h_mean=None):
        super().__init__()
        self.enc_m     = model.mut_encoder
        self.enc_e     = model.expr_encoder
        self.fusion    = model.fusion
        self.risk_head = model.risk_head
        self.n_pw      = n_pw
        self._set_fixed('z_clin_mean', z_clin_mean)
        if mut_uncov_h_mean is not None:
            self._set_fixed('mut_uncov_h_mean',  mut_uncov_h_mean)
        if expr_uncov_h_mean is not None:
            self._set_fixed('expr_uncov_h_mean', expr_uncov_h_mean)
        self.has_mut_uncov  = mut_uncov_h_mean  is not None
        self.has_expr_uncov = expr_uncov_h_mean is not None

    def forward(self, combined: torch.Tensor) -> torch.Tensor:
        B       = combined.shape[0]
        mut_pw  = combined[:, :self.n_pw]
        expr_pw = combined[:, self.n_pw:]

        pw_h_m  = self.enc_m.pathway_emb(mut_pw.unsqueeze(-1))
        pooled_m, _ = self.enc_m.pathway_attn(pw_h_m)
        if self.has_mut_uncov:
            merged_m = torch.cat([pooled_m, self._expand('mut_uncov_h_mean', B)], dim=1)
        else:
            merged_m = pooled_m
        z_mut = self.enc_m.output_proj(merged_m)

        pw_h_e  = self.enc_e.pathway_emb(expr_pw.unsqueeze(-1))
        pooled_e, _ = self.enc_e.pathway_attn(pw_h_e)
        if self.has_expr_uncov:
            merged_e = torch.cat([pooled_e, self._expand('expr_uncov_h_mean', B)], dim=1)
        else:
            merged_e = pooled_e
        z_expr = self.enc_e.output_proj(merged_e)

        z_fused, _ = self.fusion(z_mut, z_expr, self._expand('z_clin_mean', B))
        return self.risk_head(z_fused)


# ============================================================
# Wrapper ⑥：Post-Embedding SHAP — Clinical modality
# ============================================================

class ClinPostEmbWrapper(_WrapperBase):
    """
    SHAP 輸入 : combined_clin_emb [B, 45]
                  = concat(cat_emb_0..4, num_feat)
                  由 compute_clin_post_emb() 預先計算
    固定       : z_mut_mean, z_expr_mean
    輸出       : risk score [B]

    繞過 nn.Embedding（對整數 index 不可微），直接從 post-embedding
    的 45 維連續向量開始，對 MLP → Fusion → RiskHead 進行梯度傳播。
    SHAP [B, 45] 再透過 aggregate_clin_shap() 聚合為可解釋的 [B, 10]。
    """

    def __init__(self, model, z_mut_mean, z_expr_mean):
        super().__init__()
        self.clin_mlp  = model.clin_encoder.mlp
        self.fusion    = model.fusion
        self.risk_head = model.risk_head
        self._set_fixed('z_mut_mean',  z_mut_mean)
        self._set_fixed('z_expr_mean', z_expr_mean)

    def forward(self, clin_emb: torch.Tensor) -> torch.Tensor:
        B      = clin_emb.shape[0]
        z_clin = self.clin_mlp(clin_emb)
        z_fused, _ = self.fusion(
            self._expand('z_mut_mean',  B),
            self._expand('z_expr_mean', B),
            z_clin,
        )
        return self.risk_head(z_fused)


# ============================================================
# Wrapper ⑦：Modality-Level SHAP（方案 A）
# ============================================================

class ModalityLevelWrapper(_WrapperBase):
    """
    SHAP 輸入 : concat([z_mut, z_expr, z_clin]) [B, 3 * fusion_dim]
    固定       : 無（三個模態同時輸入）
    輸出       : risk score [B]

    在同一個 SHAP 分析框架中計算三個模態的 SHAP 值，
    保證加法性：φ_mut + φ_expr + φ_clin = f(x) - E[f(x)]
    聚合時對各 fusion_dim 維度加總得到各模態的淨貢獻。
    """

    def __init__(self, model, fusion_dim: int):
        super().__init__()
        self.fusion     = model.fusion
        self.risk_head  = model.risk_head
        self.fusion_dim = fusion_dim

    def forward(self, modal_embs: torch.Tensor) -> torch.Tensor:
        d      = self.fusion_dim
        z_mut  = modal_embs[:, :d]
        z_expr = modal_embs[:, d:2 * d]
        z_clin = modal_embs[:, 2 * d:]
        z_fused, _ = self.fusion(z_mut, z_expr, z_clin)
        return self.risk_head(z_fused)


# ============================================================
# Wrapper ⑧：Joint Pathway + Clinical SHAP（一致基準線）
# ============================================================

class JointPathwayClinicWrapper(_WrapperBase):
    """
    SHAP 輸入 : concat([mut_pathway_acts, expr_pathway_acts, clin_emb])
                [B, N_pw + N_pw + 45]
    固定       : mut_uncov_h_mean, expr_uncov_h_mean（若有）
    輸出       : risk score [B]

    三個模態特徵同時變動、在同一個 SHAP 分析中計算：
      ‧ SHAP baseline 完全一致（無 mean-context 不對等問題）
      ‧ sv[:, :N_pw]        → mutation pathway-level SHAP
      ‧ sv[:, N_pw:2*N_pw]  → expression pathway-level SHAP
      ‧ sv[:, 2*N_pw:]      → clinical post-emb SHAP（再聚合 45→10）
    可直接對三部分加總得到各模態淨貢獻，且特徵排序跨模態可比。
    """

    def __init__(self, model, n_pw: int,
                 mut_uncov_h_mean=None, expr_uncov_h_mean=None):
        super().__init__()
        self.enc_m     = model.mut_encoder
        self.enc_e     = model.expr_encoder
        self.clin_mlp  = model.clin_encoder.mlp
        self.fusion    = model.fusion
        self.risk_head = model.risk_head
        self.n_pw      = n_pw
        if mut_uncov_h_mean is not None:
            self._set_fixed('mut_uncov_h_mean',  mut_uncov_h_mean)
        if expr_uncov_h_mean is not None:
            self._set_fixed('expr_uncov_h_mean', expr_uncov_h_mean)
        self.has_mut_uncov  = mut_uncov_h_mean  is not None
        self.has_expr_uncov = expr_uncov_h_mean is not None

    def forward(self, combined: torch.Tensor) -> torch.Tensor:
        B        = combined.shape[0]
        n_pw     = self.n_pw
        mut_pw   = combined[:, :n_pw]
        expr_pw  = combined[:, n_pw:2 * n_pw]
        clin_emb = combined[:, 2 * n_pw:]

        # ── Mutation pathway ───────────────────────────────────
        pw_h_m      = self.enc_m.pathway_emb(mut_pw.unsqueeze(-1))
        pooled_m, _ = self.enc_m.pathway_attn(pw_h_m)
        merged_m    = (torch.cat([pooled_m, self._expand('mut_uncov_h_mean', B)], dim=1)
                       if self.has_mut_uncov else pooled_m)
        z_mut        = self.enc_m.output_proj(merged_m)

        # ── Expression pathway ─────────────────────────────────
        pw_h_e      = self.enc_e.pathway_emb(expr_pw.unsqueeze(-1))
        pooled_e, _ = self.enc_e.pathway_attn(pw_h_e)
        merged_e    = (torch.cat([pooled_e, self._expand('expr_uncov_h_mean', B)], dim=1)
                       if self.has_expr_uncov else pooled_e)
        z_expr       = self.enc_e.output_proj(merged_e)

        # ── Clinical ────────────────────────────────────────────
        z_clin = self.clin_mlp(clin_emb)

        z_fused, _ = self.fusion(z_mut, z_expr, z_clin)
        return self.risk_head(z_fused)


# ============================================================
# 執行 SHAP
# ============================================================

def run_gradient_shap(wrapper, shap_input, background,
                      n_background=50, device=torch.device('cpu')):
    """
    shap.GradientExplainer。
    選擇此方法的理由：DeepExplainer 對 softmax（Ilse gated attention 和
    pathway self-attention）做線性近似，誤差較大；GradientExplainer 使用
    實際梯度，對含 attention 的架構更可靠。
    """
    wrapper.eval()
    wrapper.to(device)

    K = background.shape[0]
    if K > n_background:
        idx = np.random.choice(K, n_background, replace=False)
        bg  = background[idx].to(device)
    else:
        bg = background.to(device)

    explainer   = shap.GradientExplainer(wrapper, bg)
    shap_values = explainer.shap_values(shap_input.to(device))

    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    sv = np.array(shap_values)
    if sv.ndim == 3 and sv.shape[-1] == 1:
        sv = sv.squeeze(-1)
    return sv


# ============================================================
# 視覺化
# ============================================================

def plot_bar(mean_abs, feature_names, title, output_path,
             top_k=20, color='#2166ac'):
    order  = np.argsort(mean_abs)[::-1][:top_k]
    names  = [feature_names[i][:65] for i in order]
    values = mean_abs[order]
    fig, ax = plt.subplots(figsize=(10, max(4, 0.38 * top_k + 1.2)))
    ax.barh(range(top_k), values[::-1], color='#2166ac', alpha=0.85)
    ax.set_yticks(range(top_k))
    ax.set_yticklabels(names[::-1], fontsize=8)
    ax.set_xlabel('Mean |SHAP value|', fontsize=10)
    ax.spines[['top', 'right']].set_visible(False)
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%.1e'))
    x_max = values.max()
    ax.set_xlim(0, x_max * 1.35)
    for i, val in enumerate(values[::-1]):
        ax.text(val + x_max * 0.01, i, f'{val:.2e}',
                va='center', ha='left', fontsize=7)
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
    print(f"  儲存: {output_path}")


def plot_unified(mean_abs, pathway_names, title, output_path, top_k=30):
    n_pw   = len(pathway_names)
    names  = ([f"mut::{pw}"  for pw in pathway_names] +
              [f"expr::{pw}" for pw in pathway_names])
    order  = np.argsort(mean_abs)[::-1][:top_k]
    vals_ordered = mean_abs[order]
    fig, ax = plt.subplots(figsize=(10, max(4, 0.38 * top_k + 1.2)))
    for i, idx in enumerate(order[::-1]):
        ax.barh(i, mean_abs[idx], color='#2166ac', alpha=0.85)
    ax.set_yticks(range(top_k))
    ax.set_yticklabels([names[i][:65] for i in order[::-1]], fontsize=7.5)
    ax.set_xlabel('Mean |SHAP value|', fontsize=10)
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%.1e'))
    x_max = vals_ordered.max()
    ax.set_xlim(0, x_max * 1.35)
    for i, val in enumerate(vals_ordered[::-1]):
        ax.text(val + x_max * 0.01, i, f'{val:.2e}',
                va='center', ha='left', fontsize=7)
    ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
    print(f"  儲存: {output_path}")


def plot_comparison(shap_mut, shap_expr, pathway_names, output_path, top_k=20):
    """
    雙模態 pathway 重要性比較。
    左：散佈圖（每點一條 pathway）。右：Top-K 並排長條圖。
    回答：突變端和表現量端識別出的重要 pathway 是否一致？
    """
    ma_m  = np.abs(shap_mut).mean(axis=0)
    ma_e  = np.abs(shap_expr).mean(axis=0)
    combined = ma_m + ma_e

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    ax = axes[0]
    ax.scatter(ma_m, ma_e, alpha=0.4, s=18, color='#4d9221')
    for i in np.argsort(combined)[::-1][:10]:
        ax.annotate(pathway_names[i][:30], (ma_m[i], ma_e[i]),
                    fontsize=6, alpha=0.85,
                    xytext=(3, 3), textcoords='offset points')
    ax.set_xlabel('Mutation Mean |SHAP|',   fontsize=10)
    ax.set_ylabel('Expression Mean |SHAP|', fontsize=10)
    ax.spines[['top', 'right']].set_visible(False)

    ax2   = axes[1]
    top_i = np.argsort(combined)[::-1][:top_k]
    y     = np.arange(top_k)
    ax2.barh(y - 0.2, ma_m[top_i][::-1], height=0.35,
             color='#2166ac', alpha=0.85, label='Mutation')
    ax2.barh(y + 0.2, ma_e[top_i][::-1], height=0.35,
             color='#5b9bd5', alpha=0.85, label='Expression')
    ax2.set_yticks(y)
    ax2.set_yticklabels([pathway_names[i][:40] for i in top_i[::-1]], fontsize=7.5)
    ax2.set_xlabel('Mean |SHAP value|', fontsize=10)
    ax2.legend(fontsize=9)
    ax2.spines[['top', 'right']].set_visible(False)

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
    print(f"  儲存: {output_path}")


def plot_directional_bar(mean_shap, feature_names, title, output_path, top_k=20):
    """
    帶方向性的 SHAP 長條圖：按 |mean SHAP| 排序，
    正值（藍）＝增加風險，負值（紅）＝降低風險。
    """
    from matplotlib.patches import Patch
    order  = np.argsort(np.abs(mean_shap))[::-1][:top_k]
    names  = [feature_names[i][:65] for i in order]
    values = mean_shap[order]
    colors = ['#3f4fa8' if v >= 0 else '#8b2020' for v in values]

    fig, ax = plt.subplots(figsize=(10, max(4, 0.38 * top_k + 1.2)))
    bars = ax.barh(range(top_k), values[::-1], color=colors[::-1], alpha=0.85)
    ax.set_yticks(range(top_k))
    ax.set_yticklabels(names[::-1], fontsize=8)
    ax.axvline(0, color='black', linewidth=0.8)

    for i, (v, _) in enumerate(zip(values[::-1], bars)):
        offset = abs(values).max() * 0.01
        ha = 'left' if v >= 0 else 'right'
        ax.text(v + (offset if v >= 0 else -offset), i,
                f'{v:.4f}', va='center', ha=ha, fontsize=7)

    ax.set_xlabel('Mean SHAP Value (Directional Impact)', fontsize=10)
    ax.legend(handles=[
        Patch(facecolor='#3f4fa8', alpha=0.85, label='Increases Risk (Positive Impact)'),
        Patch(facecolor='#8b2020', alpha=0.85, label='Decreases Risk (Negative Impact)'),
    ], loc='lower right', fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
    print(f"  儲存: {output_path}")


def plot_beeswarm(shap_values, feature_values, feature_names, title, output_path,
                  top_k=20):
    """
    Beeswarm 圖：每個點為一個樣本，
    x = SHAP 值，y = feature rank，顏色 = 特徵值高低（藍→紅）。
    """
    import matplotlib.cm as cm
    from matplotlib.colors import Normalize, LinearSegmentedColormap
    from matplotlib.cm import ScalarMappable

    mean_abs = np.abs(shap_values).mean(0)
    top_idx  = np.argsort(mean_abs)[::-1][:top_k]
    cmap     = LinearSegmentedColormap.from_list("shap_beeswarm", ["#1E88E5", "#FF0052"])

    fig, ax = plt.subplots(figsize=(11, max(5, 0.45 * top_k + 1.8)))

    rng = np.random.default_rng(0)
    for rank, feat_i in enumerate(top_idx[::-1]):
        sv = shap_values[:, feat_i]
        fv = feature_values[:, feat_i]

        fv_min, fv_max = fv.min(), fv.max()
        fv_norm = (fv - fv_min) / (fv_max - fv_min) if fv_max > fv_min \
                  else np.full_like(fv, 0.5)

        jitter = rng.uniform(-0.25, 0.25, size=len(sv))
        ax.scatter(sv, rank + jitter, c=cmap(fv_norm),
                   s=30, alpha=0.85, linewidths=0.3,
                   edgecolors='white')

    ax.set_yticks(range(top_k))
    ax.set_yticklabels([feature_names[i][:65] for i in top_idx[::-1]], fontsize=8)
    ax.axvline(0, color='#444444', linewidth=1.0, linestyle='--')
    ax.set_xlabel('SHAP value (impact on model output)', fontsize=10)
    ax.spines[['top', 'right']].set_visible(False)

    sm = ScalarMappable(cmap=cmap, norm=Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, shrink=0.5, pad=0.02)
    cbar.set_label('Feature value', fontsize=9)
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(['Low', 'High'])

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
    print(f"  儲存: {output_path}")


def save_csv(shap_values, feature_names, sample_ids, path):
    pd.DataFrame(shap_values, columns=feature_names, index=sample_ids).to_csv(path)
    print(f"  儲存: {path}")


MODALITY_NAMES  = ['Mutation', 'Expression', 'Clinical']
MODALITY_COLORS = ['#2166ac',  '#d6604d',    '#4dac26']


def plot_modality_contribution(mean_abs, mean_shap, title, output_path):
    """
    三模態整體貢獻度圖（方案 A）。
    左：mean |SHAP|（模態總貢獻大小）。右：directional mean SHAP（方向）。
    SHAP 加法性保證三個值可直接比大小。
    """
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(1, 2, figsize=(13, 3.5))

    # ── 左：mean |SHAP| ───────────────────────────────────────
    ax = axes[0]
    bars_order = np.argsort(mean_abs)  # 小→大（barh 從下到上）
    vals_sorted = mean_abs[bars_order]
    nms_sorted  = [MODALITY_NAMES[i]  for i in bars_order]

    ax.barh(range(3), vals_sorted, color='#2166ac', alpha=0.85)
    ax.set_yticks(range(3))
    ax.set_yticklabels(nms_sorted, fontsize=10)
    ax.set_xlabel('Mean |SHAP value|', fontsize=10)
    ax.spines[['top', 'right']].set_visible(False)
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%.1e'))
    x_max = vals_sorted.max()
    ax.set_xlim(0, x_max * 1.45)
    for i, val in enumerate(vals_sorted):
        ax.text(val + x_max * 0.02, i, f'{val:.3e}',
                va='center', ha='left', fontsize=9, fontweight='bold')
    # 百分比標籤
    total = vals_sorted.sum()
    if total > 0:
        for i, val in enumerate(vals_sorted):
            ax.text(x_max * 1.42, i, f'({val/total*100:.1f}%)',
                    va='center', ha='right', fontsize=8, color='#555555')

    # ── 右：directional ───────────────────────────────────────
    ax2 = axes[1]
    dir_order = np.argsort(np.abs(mean_shap))  # 小→大
    dir_vals  = mean_shap[dir_order]
    dir_clrs  = ['#3f4fa8' if v >= 0 else '#8b2020' for v in dir_vals]
    dir_nms   = [MODALITY_NAMES[i] for i in dir_order]

    ax2.barh(range(3), dir_vals, color=dir_clrs, alpha=0.85)
    ax2.set_yticks(range(3))
    ax2.set_yticklabels(dir_nms, fontsize=10)
    ax2.axvline(0, color='black', linewidth=0.8)
    ax2.set_xlabel('Mean SHAP Value', fontsize=10)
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

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
    print(f"  儲存: {output_path}")


def plot_joint_unified(mean_abs_all, feat_names_all, n_pw, clin_agg_names,
                       title, output_path, top_k=30):
    """
    Joint SHAP 統一排名圖：三個模態的特徵放在同一軸，可直接跨模態比大小。
    藍 = mutation pathway，紅 = expression pathway，綠 = clinical。
    """
    from matplotlib.patches import Patch

    order = np.argsort(mean_abs_all)[::-1][:top_k]
    vals  = mean_abs_all[order]
    nms   = [feat_names_all[i][:60] for i in order]

    fig, ax = plt.subplots(figsize=(11, max(4, 0.38 * top_k + 1.2)))
    for i in range(top_k - 1, -1, -1):
        ax.barh(top_k - 1 - i, vals[i], color='#2166ac', alpha=0.85)
    ax.set_yticks(range(top_k))
    ax.set_yticklabels(nms[::-1], fontsize=7.5)
    ax.set_xlabel('Mean |SHAP value|', fontsize=10)
    ax.spines[['top', 'right']].set_visible(False)
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%.1e'))
    x_max = vals.max()
    ax.set_xlim(0, x_max * 1.35)
    for i in range(top_k):
        ax.text(vals[top_k - 1 - i] + x_max * 0.01, i,
                f'{vals[top_k - 1 - i]:.2e}', va='center', ha='left', fontsize=7)
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
    print(f"  儲存: {output_path}")


# ============================================================
# 共用資料載入（Steps 1–3，所有 fold 只需執行一次）
# ============================================================

def _load_shared_data(args):
    """載入所有 fold 共用的模型類別、資料集與 KEGG Masks。"""
    # Step 1
    print("\n[1] 載入訓練腳本模型類別...")
    _script = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        '03_train_pathway_trimodal_selfattn.py'
    )
    if not os.path.exists(_script):
        raise FileNotFoundError(
            f"找不到訓練腳本: {_script}\n"
            "請確認 shap_analysis.py 與訓練腳本在同一目錄。"
        )
    _spec = importlib.util.spec_from_file_location("train_mod", _script)
    _mod  = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    TrimodalCoxModel = _mod.TrimodalCoxModel
    assert hasattr(_mod, 'TrimodalIlseGatedAttnFusion'), \
        "訓練腳本中找不到 TrimodalIlseGatedAttnFusion，請確認使用正確版本"
    print(f"  ✓ 訓練腳本 : {os.path.basename(_script)}")
    print(f"  ✓ Fusion   : TrimodalIlseGatedAttnFusion")
    print(f"  ✓ Model    : TrimodalCoxModel")

    # Step 2
    print("\n[2] 載入資料...")
    df_mut      = pd.read_csv(args.data)
    df_mut      = three_way_intersect(df_mut, args.expression)
    patient_ids = df_mut['Patient ID'].tolist()

    event_arr = df_mut['OS_event'].astype(float).values.astype(np.float32)

    cat_mappings, cat_cardinals = build_cat_mappings(df_mut, CAT_COLS)
    X_cat = encode_categorical(df_mut, cat_mappings, CAT_COLS)
    X_num = df_mut[NUM_COLS].to_numpy().astype(np.float32)

    gene_emb_np, emb_dim = load_embeddings_from_npz(args.npz, patient_ids)
    expr_raw, expr_genes  = load_expression(args.expression, patient_ids)

    # Step 3
    print("\n[3] 建立 KEGG Pathway Masks...")
    masks, pathway_names = build_kegg_masks(
        gmt_path       = args.gmt,
        mut_gene_list  = GENE_LIST,
        expr_gene_list = expr_genes,
        min_mut_genes  = args.min_mut_genes,
    )
    n_pw = masks['n_pathways']

    return dict(
        TrimodalCoxModel = TrimodalCoxModel,
        patient_ids      = patient_ids,
        event_arr        = event_arr,
        cat_cardinals    = cat_cardinals,
        X_cat            = X_cat,
        X_num            = X_num,
        gene_emb_np      = gene_emb_np,
        emb_dim          = emb_dim,
        expr_raw         = expr_raw,
        expr_genes       = expr_genes,
        masks            = masks,
        n_pw             = n_pw,
        pathway_names    = pathway_names,
    )


# ============================================================
# 單一 fold 核心分析（Steps 4–10）
# ============================================================

def _run_fold_core(args, fold, shared, device):
    """
    對單一 fold 執行完整 SHAP 分析，儲存 per-fold CSV 與圖表。
    回傳 dict 供跨 fold 聚合：
        n_samples  : int
        mean_abs   : {key: np.ndarray}   ← mean |SHAP| over test samples
        feat_names : {key: list[str]}
    """
    fold_out = os.path.join(args.output_dir, f'fold_{fold}')
    os.makedirs(fold_out, exist_ok=True)

    TrimodalCoxModel = shared['TrimodalCoxModel']
    patient_ids      = shared['patient_ids']
    gene_emb_np      = shared['gene_emb_np']
    emb_dim          = shared['emb_dim']
    expr_raw         = shared['expr_raw']
    expr_genes       = shared['expr_genes']
    event_arr        = shared['event_arr']
    X_cat            = shared['X_cat']
    X_num            = shared['X_num']
    cat_cardinals    = shared['cat_cardinals']
    masks            = shared['masks']
    n_pw             = shared['n_pw']
    pathway_names    = shared['pathway_names']

    # Step 4: fold split + 標準化
    print(f"\n[4] 重現 Fold {fold} 資料分割...")
    skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True,
                          random_state=args.seed)
    splits         = list(skf.split(gene_emb_np, event_arr.astype(int)))
    tr_idx, te_idx = splits[fold - 1]
    print(f"  Train: {len(tr_idx)}  |  Test: {len(te_idx)}")

    num_tr      = foldwise_standardize(X_num[tr_idx], X_num[tr_idx])
    num_te      = foldwise_standardize(X_num[tr_idx], X_num[te_idx])
    expr_filled = fill_expr_missing(expr_raw.copy(), tr_idx)
    expr_tr     = foldwise_standardize(expr_filled[tr_idx], expr_filled[tr_idx])
    expr_te     = foldwise_standardize(expr_filled[tr_idx], expr_filled[te_idx])

    def to_t(arr, dtype=torch.float32):
        return torch.tensor(arr, dtype=dtype)

    tr_gene = to_t(gene_emb_np[tr_idx]);  te_gene = to_t(gene_emb_np[te_idx])
    tr_expr = to_t(expr_tr);              te_expr = to_t(expr_te)
    tr_cat  = to_t(X_cat[tr_idx], torch.long)
    te_cat  = to_t(X_cat[te_idx], torch.long)
    tr_num  = to_t(num_tr);              te_num  = to_t(num_te)

    # Step 5: 載入 checkpoint
    print(f"\n[5] 載入 Fold {fold} checkpoint...")
    ckpt_path = os.path.join(
        args.results_dir, 'models',
        f'{args.exp_name}_fold{fold}.pt'
    )
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"找不到 checkpoint: {ckpt_path}\n"
            "請確認 --results_dir 與 --exp_name 與訓練時一致。"
        )
    model = TrimodalCoxModel(
        emb_dim       = emb_dim,
        masks         = masks,
        cat_cardinals = cat_cardinals,
        mut_hidden    = args.mut_hidden,
        expr_hidden   = args.expr_hidden,
        clin_hidden   = args.clin_hidden,
        fusion_dim    = args.fusion_dim,
        dropout       = args.dropout,
        n_heads       = args.attn_heads,
        attn_hidden   = args.attn_hidden,
    )
    model.load_state_dict(torch.load(ckpt_path, map_location='cpu'))
    model.eval()
    model.to(device)
    print(f"  ✓ checkpoint: {ckpt_path}")

    # Steps 6–7: 中間表示
    print("\n[6] 計算訓練集中間表示（固定值 & background）...")
    tr_reps = compute_intermediate_representations(
        model, tr_gene, tr_expr, tr_cat, tr_num, device)

    z_mut_mean        = tr_reps['z_mut'].mean(0)
    z_expr_mean       = tr_reps['z_expr'].mean(0)
    z_clin_mean       = tr_reps['z_clin'].mean(0)
    mut_uncov_h_mean  = (tr_reps['mut_uncov_h'].mean(0)
                         if tr_reps['mut_uncov_h']  is not None else None)
    expr_uncov_h_mean = (tr_reps['expr_uncov_h'].mean(0)
                         if tr_reps['expr_uncov_h'] is not None else None)

    print("\n[7] 計算測試集中間表示（SHAP 分析對象）...")
    te_reps   = compute_intermediate_representations(
        model, te_gene, te_expr, te_cat, te_num, device)
    test_pids = [patient_ids[i] for i in te_idx]

    shap_inputs = {
        'mut_gene'    : te_reps['mut_gene_scores'],
        'mut_pathway' : te_reps['mut_pathway_acts'],
        'expr_gene'   : te_expr,
        'expr_pathway': te_reps['expr_pathway_acts'],
        'unified'     : torch.cat(
            [te_reps['mut_pathway_acts'], te_reps['expr_pathway_acts']], dim=1),
    }
    backgrounds = {
        'mut_gene'    : tr_reps['mut_gene_scores'],
        'mut_pathway' : tr_reps['mut_pathway_acts'],
        'expr_gene'   : tr_expr,
        'expr_pathway': tr_reps['expr_pathway_acts'],
        'unified'     : torch.cat(
            [tr_reps['mut_pathway_acts'], tr_reps['expr_pathway_acts']], dim=1),
    }

    # modality-level inputs: concat([z_mut, z_expr, z_clin])
    te_modal = torch.cat([te_reps['z_mut'], te_reps['z_expr'], te_reps['z_clin']], dim=1)
    tr_modal = torch.cat([tr_reps['z_mut'], tr_reps['z_expr'], tr_reps['z_clin']], dim=1)

    # Step 7c: clinical post-embedding representation
    print("\n[7c] 計算 Clinical post-embedding 表示...")
    tr_clin_emb = compute_clin_post_emb(model, tr_cat, tr_num, device)
    te_clin_emb = compute_clin_post_emb(model, te_cat, te_num, device)
    print(f"  tr_clin_emb: {tr_clin_emb.shape}  te_clin_emb: {te_clin_emb.shape}")

    # Step 8: wrappers
    print("\n[8] 建立 SHAP wrappers...")
    w1 = MutGeneLevelWrapper(model, z_expr_mean, z_clin_mean, mut_uncov_h_mean)
    w2 = MutPathwayLevelWrapper(model, z_expr_mean, z_clin_mean, mut_uncov_h_mean)
    w3 = ExprGeneLevelWrapper(model, z_mut_mean, z_clin_mean)
    w4 = ExprPathwayLevelWrapper(model, z_mut_mean, z_clin_mean, expr_uncov_h_mean)
    w5 = UnifiedPathwayWrapper(model, z_clin_mean, n_pw, mut_uncov_h_mean, expr_uncov_h_mean)
    w6 = ClinPostEmbWrapper(model, z_mut_mean, z_expr_mean)
    w7 = ModalityLevelWrapper(model, args.fusion_dim)

    unified_feat_names = (
        [f"mut::{pw}"  for pw in pathway_names] +
        [f"expr::{pw}" for pw in pathway_names]
    )
    analyses = [
        ('① Mut Gene-level',     w1, 'mut_gene',     GENE_LIST,          '#2166ac'),
        ('② Mut Pathway-level',  w2, 'mut_pathway',  pathway_names,      '#2166ac'),
        ('③ Expr Gene-level',    w3, 'expr_gene',    expr_genes,         '#d6604d'),
        ('④ Expr Pathway-level', w4, 'expr_pathway', pathway_names,      '#d6604d'),
        ('⑤ Unified Pathway',    w5, 'unified',      unified_feat_names, None),
    ]

    # Step 9: SHAP
    print("\n[9] 執行 SHAP 分析...")
    shap_results = {}
    feat_names_map = {}
    for label, wrapper, key, feat_names, color in analyses:
        print(f"\n  {label}  (input dim: {shap_inputs[key].shape[1]})...")
        sv = run_gradient_shap(
            wrapper=wrapper, shap_input=shap_inputs[key],
            background=backgrounds[key],
            n_background=args.n_background, device=device,
        )
        shap_results[key]   = sv
        feat_names_map[key] = list(feat_names)
        print(f"  SHAP shape: {sv.shape}")
        save_csv(sv, feat_names, test_pids,
                 os.path.join(fold_out, f'shap_{key}.csv'))

    # 特徵值矩陣（供 beeswarm 著色用）
    feature_vals = {k: v.cpu().numpy() for k, v in shap_inputs.items()}

    # Step 10: 繪圖
    print("\n[10] 繪製圖表...")

    # ── (a) 現有：Mean |SHAP| bar ─────────────────────────────
    plot_bar(np.abs(shap_results['mut_gene']).mean(0),
             GENE_LIST,
             f'Fold {fold} — Gene-level SHAP (Mutation)',
             os.path.join(fold_out, 'shap_mut_gene.pdf'),
             top_k=args.top_k_gene, color='#2166ac')

    plot_bar(np.abs(shap_results['mut_pathway']).mean(0),
             pathway_names,
             f'Fold {fold} — Pathway-level SHAP (Mutation)',
             os.path.join(fold_out, 'shap_mut_pathway.pdf'),
             top_k=args.top_k_pw, color='#2166ac')

    plot_bar(np.abs(shap_results['expr_gene']).mean(0),
             expr_genes,
             f'Fold {fold} — Gene-level SHAP (Expression)',
             os.path.join(fold_out, 'shap_expr_gene.pdf'),
             top_k=args.top_k_gene, color='#d6604d')

    plot_bar(np.abs(shap_results['expr_pathway']).mean(0),
             pathway_names,
             f'Fold {fold} — Pathway-level SHAP (Expression)',
             os.path.join(fold_out, 'shap_expr_pathway.pdf'),
             top_k=args.top_k_pw, color='#d6604d')

    plot_unified(np.abs(shap_results['unified']).mean(0),
                 pathway_names,
                 f'Fold {fold} — Unified Cross-Modal Pathway SHAP',
                 os.path.join(fold_out, 'shap_unified_pathway.pdf'),
                 top_k=args.top_k_unified)

    plot_comparison(shap_results['mut_pathway'],
                    shap_results['expr_pathway'],
                    pathway_names,
                    os.path.join(fold_out, 'shap_pathway_comparison.pdf'),
                    top_k=args.top_k_pw)

    # ── (b) 新增：Directional bar ─────────────────────────────
    plot_directional_bar(shap_results['mut_gene'].mean(0),
                         GENE_LIST,
                         f'Fold {fold} — Gene-level SHAP Directional (Mutation)',
                         os.path.join(fold_out, 'shap_mut_gene_directional.pdf'),
                         top_k=args.top_k_gene)

    plot_directional_bar(shap_results['mut_pathway'].mean(0),
                         pathway_names,
                         f'Fold {fold} — Pathway-level SHAP Directional (Mutation)',
                         os.path.join(fold_out, 'shap_mut_pathway_directional.pdf'),
                         top_k=args.top_k_pw)

    plot_directional_bar(shap_results['expr_gene'].mean(0),
                         expr_genes,
                         f'Fold {fold} — Gene-level SHAP Directional (Expression)',
                         os.path.join(fold_out, 'shap_expr_gene_directional.pdf'),
                         top_k=args.top_k_gene)

    plot_directional_bar(shap_results['expr_pathway'].mean(0),
                         pathway_names,
                         f'Fold {fold} — Pathway-level SHAP Directional (Expression)',
                         os.path.join(fold_out, 'shap_expr_pathway_directional.pdf'),
                         top_k=args.top_k_pw)

    plot_directional_bar(shap_results['unified'].mean(0),
                         unified_feat_names,
                         f'Fold {fold} — Unified Pathway SHAP Directional',
                         os.path.join(fold_out, 'shap_unified_directional.pdf'),
                         top_k=args.top_k_unified)

    # ── (c) 新增：Beeswarm ────────────────────────────────────
    plot_beeswarm(shap_results['mut_gene'],
                  feature_vals['mut_gene'],
                  GENE_LIST,
                  f'Fold {fold} — Gene-level SHAP Beeswarm (Mutation)',
                  os.path.join(fold_out, 'shap_mut_gene_beeswarm.pdf'),
                  top_k=args.top_k_gene)

    plot_beeswarm(shap_results['mut_pathway'],
                  feature_vals['mut_pathway'],
                  pathway_names,
                  f'Fold {fold} — Pathway-level SHAP Beeswarm (Mutation)',
                  os.path.join(fold_out, 'shap_mut_pathway_beeswarm.pdf'),
                  top_k=args.top_k_pw)

    plot_beeswarm(shap_results['expr_gene'],
                  feature_vals['expr_gene'],
                  expr_genes,
                  f'Fold {fold} — Gene-level SHAP Beeswarm (Expression)',
                  os.path.join(fold_out, 'shap_expr_gene_beeswarm.pdf'),
                  top_k=args.top_k_gene)

    plot_beeswarm(shap_results['expr_pathway'],
                  feature_vals['expr_pathway'],
                  pathway_names,
                  f'Fold {fold} — Pathway-level SHAP Beeswarm (Expression)',
                  os.path.join(fold_out, 'shap_expr_pathway_beeswarm.pdf'),
                  top_k=args.top_k_pw)

    plot_beeswarm(shap_results['unified'],
                  feature_vals['unified'],
                  unified_feat_names,
                  f'Fold {fold} — Unified Pathway SHAP Beeswarm',
                  os.path.join(fold_out, 'shap_unified_beeswarm.pdf'),
                  top_k=args.top_k_unified)

    # ── (d) Clinical post-embedding SHAP ──────────────────────
    print(f"\n  ⑥ Clin Post-Emb  (input dim: {te_clin_emb.shape[1]}, agg→10)...")
    sv_clin_raw = run_gradient_shap(
        wrapper=w6, shap_input=te_clin_emb,
        background=tr_clin_emb,
        n_background=args.n_background, device=device,
    )
    print(f"  SHAP raw shape: {sv_clin_raw.shape}")

    # 儲存原始 [B, 45] CSV
    clin_45_names = (
        [f"{col}_emb{i}" for col in CAT_COLS for i in range(CAT_EMB_DIM)]
        + NUM_COLS
    )
    save_csv(sv_clin_raw, clin_45_names, test_pids,
             os.path.join(fold_out, 'shap_clin_raw45.csv'))

    # 聚合為 [B, 10]
    sv_clin_agg = aggregate_clin_shap(sv_clin_raw)
    print(f"  SHAP aggregated shape: {sv_clin_agg.shape}")
    save_csv(sv_clin_agg, CLIN_AGG_NAMES, test_pids,
             os.path.join(fold_out, 'shap_clin.csv'))

    # 特徵值矩陣（供 beeswarm 著色）
    cat_fv   = X_cat[te_idx].astype(np.float32)
    for j in range(N_CAT_FEATS):
        mn, mx = X_cat[tr_idx, j].min(), X_cat[tr_idx, j].max()
        cat_fv[:, j] = (cat_fv[:, j] - mn) / (mx - mn + 1e-8)
    clin_feat_vals_agg = np.concatenate([cat_fv, num_te], axis=1)  # [B, 10]

    # 繪圖（bar / directional / beeswarm）
    plot_bar(np.abs(sv_clin_agg).mean(0),
             CLIN_AGG_NAMES,
             f'Fold {fold} — Clinical Feature SHAP',
             os.path.join(fold_out, 'shap_clin.pdf'),
             top_k=10, color='#4dac26')

    plot_directional_bar(sv_clin_agg.mean(0),
                         CLIN_AGG_NAMES,
                         f'Fold {fold} — Clinical Feature SHAP Directional',
                         os.path.join(fold_out, 'shap_clin_directional.pdf'),
                         top_k=10)

    plot_beeswarm(sv_clin_agg, clin_feat_vals_agg,
                  CLIN_AGG_NAMES,
                  f'Fold {fold} — Clinical Feature SHAP Beeswarm',
                  os.path.join(fold_out, 'shap_clin_beeswarm.pdf'),
                  top_k=10)

    # ── (e) Modality-Level SHAP（方案 A）──────────────────────
    print(f"\n  ⑦ Modality-Level  (input dim: {te_modal.shape[1]}, agg→3)...")
    sv_modal_raw = run_gradient_shap(
        wrapper=w7, shap_input=te_modal,
        background=tr_modal,
        n_background=args.n_background, device=device,
    )
    print(f"  SHAP raw shape: {sv_modal_raw.shape}")

    # 各 fusion_dim 維度加總 → 各模態淨貢獻 [B, 3]
    d = args.fusion_dim
    sv_modal_agg = np.stack([
        sv_modal_raw[:, :d].sum(axis=1),
        sv_modal_raw[:, d:2 * d].sum(axis=1),
        sv_modal_raw[:, 2 * d:].sum(axis=1),
    ], axis=1)  # [B, 3]

    save_csv(sv_modal_agg, MODALITY_NAMES, test_pids,
             os.path.join(fold_out, 'shap_modality.csv'))

    modal_mean_abs  = np.abs(sv_modal_agg).mean(0)  # [3]
    modal_mean_shap = sv_modal_agg.mean(0)            # [3]

    plot_modality_contribution(
        modal_mean_abs, modal_mean_shap,
        f'Fold {fold} — Modality-Level SHAP Contribution',
        os.path.join(fold_out, 'shap_modality.pdf'),
    )

    print(f"\n  ✓ 所有結果儲存至: {fold_out}/")
    print("=" * 65)

    result = dict(
        n_samples      = len(te_idx),
        mean_abs       = {k: np.abs(v).mean(0) for k, v in shap_results.items()},
        mean_shap      = {k: v.mean(0)         for k, v in shap_results.items()},
        raw_shap       = {k: v.copy()          for k, v in shap_results.items()},
        raw_feat       = {k: v.copy()          for k, v in feature_vals.items()},
        feat_names     = feat_names_map,
        # Clinical post-embedding SHAP（聚合後）
        clin_mean_abs  = np.abs(sv_clin_agg).mean(0),
        clin_mean_shap = sv_clin_agg.mean(0),
        clin_raw_shap  = sv_clin_agg.copy(),
        clin_raw_feat  = clin_feat_vals_agg.copy(),
        # Modality-level SHAP（聚合後）
        modal_mean_abs  = modal_mean_abs,
        modal_mean_shap = modal_mean_shap,
        modal_raw_shap  = sv_modal_agg.copy(),
        # joint SHAP（若未執行則為 None）
        joint           = None,
    )

    # ── (f) Joint Pathway + Clinical SHAP（新做法，--run_joint 時執行）──
    if getattr(args, 'run_joint', False):
        joint_fold_out = os.path.join(args.joint_output_dir, f'fold_{fold}')
        os.makedirs(joint_fold_out, exist_ok=True)
        joint_res = _run_joint_for_fold(
            args=args, fold=fold, n_pw=n_pw, pathway_names=pathway_names,
            model=model, device=device,
            tr_reps=tr_reps, te_reps=te_reps,
            tr_clin_emb=tr_clin_emb, te_clin_emb=te_clin_emb,
            mut_uncov_h_mean=mut_uncov_h_mean,
            expr_uncov_h_mean=expr_uncov_h_mean,
            test_pids=test_pids, fold_out=joint_fold_out,
        )
        result['joint'] = joint_res

    return result


# ============================================================
# Joint Pathway + Clinical SHAP（單一 fold，由 _run_fold_core 呼叫）
# ============================================================

def _run_joint_for_fold(args, fold, n_pw, pathway_names,
                        model, device,
                        tr_reps, te_reps,
                        tr_clin_emb, te_clin_emb,
                        mut_uncov_h_mean, expr_uncov_h_mean,
                        test_pids, fold_out):
    """
    在 _run_fold_core 已完成中間表示計算後，執行 Joint SHAP 分析。
    所有中間表示已準備好，此函式只處理 Joint 部分。
    """
    print(f"\n  ⑧ Joint Pathway+Clin  (N_pw={n_pw}, clin=45)...")

    # 建立 wrapper
    w8 = JointPathwayClinicWrapper(
        model, n_pw, mut_uncov_h_mean, expr_uncov_h_mean)

    # 拼接 joint 輸入：[mut_pw | expr_pw | clin_emb]
    te_joint = torch.cat([
        te_reps['mut_pathway_acts'],
        te_reps['expr_pathway_acts'],
        te_clin_emb,
    ], dim=1)
    tr_joint = torch.cat([
        tr_reps['mut_pathway_acts'],
        tr_reps['expr_pathway_acts'],
        tr_clin_emb,
    ], dim=1)
    print(f"  joint input dim: {te_joint.shape[1]}")

    sv_joint = run_gradient_shap(
        wrapper=w8, shap_input=te_joint,
        background=tr_joint,
        n_background=args.n_background, device=device,
    )
    print(f"  SHAP raw shape: {sv_joint.shape}")

    # 拆回三部分
    sv_mut_pw   = sv_joint[:, :n_pw]
    sv_expr_pw  = sv_joint[:, n_pw:2 * n_pw]
    sv_clin_raw = sv_joint[:, 2 * n_pw:]        # [B, 45]

    # Clinical 聚合 45→10
    sv_clin_agg = aggregate_clin_shap(sv_clin_raw)  # [B, 10]

    # 模態貢獻（每個樣本先加總各維度，再取 mean |.|）
    sv_modal_joint = np.stack([
        sv_mut_pw.sum(axis=1),
        sv_expr_pw.sum(axis=1),
        sv_clin_raw.sum(axis=1),
    ], axis=1)  # [B, 3]
    modal_mean_abs  = np.abs(sv_modal_joint).mean(0)
    modal_mean_shap = sv_modal_joint.mean(0)

    # 統一特徵名稱（用於 joint unified 圖）
    clin_45_names = (
        [f"{col}_emb{i}" for col in CAT_COLS for i in range(CAT_EMB_DIM)]
        + NUM_COLS
    )
    joint_feat_names_full = (
        [f"mut::{pw}" for pw in pathway_names]
        + [f"expr::{pw}" for pw in pathway_names]
        + clin_45_names
    )
    # 供 unified 圖使用的聚合後特徵名稱
    joint_feat_names_agg = (
        [f"mut::{pw}" for pw in pathway_names]
        + [f"expr::{pw}" for pw in pathway_names]
        + CLIN_AGG_NAMES
    )
    sv_joint_agg = np.concatenate(
        [sv_mut_pw, sv_expr_pw, sv_clin_agg], axis=1)  # [B, N_pw+N_pw+10]
    mean_abs_all = np.abs(sv_joint_agg).mean(0)
    mean_shap_all = sv_joint_agg.mean(0)

    # ── 儲存 CSV ──────────────────────────────────────────────
    save_csv(sv_mut_pw,   [f"mut::{pw}" for pw in pathway_names],
             test_pids, os.path.join(fold_out, 'shap_joint_mut_pathway.csv'))
    save_csv(sv_expr_pw,  [f"expr::{pw}" for pw in pathway_names],
             test_pids, os.path.join(fold_out, 'shap_joint_expr_pathway.csv'))
    save_csv(sv_clin_agg, CLIN_AGG_NAMES,
             test_pids, os.path.join(fold_out, 'shap_joint_clin.csv'))
    save_csv(np.stack([
        sv_modal_joint[:, 0], sv_modal_joint[:, 1], sv_modal_joint[:, 2],
    ], axis=1), MODALITY_NAMES,
             test_pids, os.path.join(fold_out, 'shap_joint_modality.csv'))

    # ── 繪圖 ──────────────────────────────────────────────────
    # 各模態內部排名（bar + directional）
    plot_bar(np.abs(sv_mut_pw).mean(0),
             pathway_names,
             f'Fold {fold} — Joint SHAP: Mutation Pathway',
             os.path.join(fold_out, 'shap_joint_mut_pathway.pdf'),
             top_k=args.top_k_pw, color='#2166ac')
    plot_directional_bar(sv_mut_pw.mean(0),
                         pathway_names,
                         f'Fold {fold} — Joint SHAP: Mutation Pathway (Directional)',
                         os.path.join(fold_out, 'shap_joint_mut_pathway_directional.pdf'),
                         top_k=args.top_k_pw)

    plot_bar(np.abs(sv_expr_pw).mean(0),
             pathway_names,
             f'Fold {fold} — Joint SHAP: Expression Pathway',
             os.path.join(fold_out, 'shap_joint_expr_pathway.pdf'),
             top_k=args.top_k_pw, color='#d6604d')
    plot_directional_bar(sv_expr_pw.mean(0),
                         pathway_names,
                         f'Fold {fold} — Joint SHAP: Expression Pathway (Directional)',
                         os.path.join(fold_out, 'shap_joint_expr_pathway_directional.pdf'),
                         top_k=args.top_k_pw)

    plot_bar(np.abs(sv_clin_agg).mean(0),
             CLIN_AGG_NAMES,
             f'Fold {fold} — Joint SHAP: Clinical',
             os.path.join(fold_out, 'shap_joint_clin.pdf'),
             top_k=10, color='#4dac26')
    plot_directional_bar(sv_clin_agg.mean(0),
                         CLIN_AGG_NAMES,
                         f'Fold {fold} — Joint SHAP: Clinical (Directional)',
                         os.path.join(fold_out, 'shap_joint_clin_directional.pdf'),
                         top_k=10)

    # 模態貢獻（一致 baseline）
    plot_modality_contribution(
        modal_mean_abs, modal_mean_shap,
        f'Fold {fold} — Joint SHAP: Modality Contribution',
        os.path.join(fold_out, 'shap_joint_modality.pdf'),
    )

    # 統一跨模態排名
    plot_joint_unified(
        mean_abs_all, joint_feat_names_agg, n_pw, CLIN_AGG_NAMES,
        f'Fold {fold} — Joint SHAP: Unified Cross-Modal Ranking',
        os.path.join(fold_out, 'shap_joint_unified.pdf'),
        top_k=args.top_k_unified,
    )

    return dict(
        n_samples       = len(test_pids),
        mut_mean_abs    = np.abs(sv_mut_pw).mean(0),
        mut_mean_shap   = sv_mut_pw.mean(0),
        mut_raw_shap    = sv_mut_pw.copy(),
        expr_mean_abs   = np.abs(sv_expr_pw).mean(0),
        expr_mean_shap  = sv_expr_pw.mean(0),
        expr_raw_shap   = sv_expr_pw.copy(),
        clin_mean_abs   = np.abs(sv_clin_agg).mean(0),
        clin_mean_shap  = sv_clin_agg.mean(0),
        clin_raw_shap   = sv_clin_agg.copy(),
        modal_mean_abs  = modal_mean_abs,
        modal_mean_shap = modal_mean_shap,
        mean_abs_all    = mean_abs_all,
        mean_shap_all   = mean_shap_all,
        feat_names_agg  = joint_feat_names_agg,
    )


# ============================================================
# 全 fold 聚合執行
# ============================================================

def run_all_folds(args, shared, device):
    """
    依序執行每個 fold 的 SHAP 分析，最後以 test-set-size 加權平均
    彙整成跨 fold 的聚合結果，儲存至 <output_dir>/aggregated/。
    """
    fold_results = []
    for fold in range(1, args.n_folds + 1):
        print(f"\n{'='*65}")
        print(f"  SHAP 分析 | Fold {fold}/{args.n_folds} | Device: {device}")
        print(f"  Experiment : {args.exp_name}")
        print(f"{'='*65}")
        fold_results.append(_run_fold_core(args, fold, shared, device))

    # ── 聚合：以 test set 樣本數加權平均 ────────────────────
    print(f"\n{'='*65}")
    print(f"  [聚合] 跨 {args.n_folds} Folds 彙整 SHAP 結果")
    print(f"{'='*65}")

    agg_out = os.path.join(args.output_dir, 'aggregated')
    os.makedirs(agg_out, exist_ok=True)

    total_n = sum(r['n_samples'] for r in fold_results)
    weights = [r['n_samples'] / total_n for r in fold_results]
    ns_str  = [r['n_samples'] for r in fold_results]
    ws_str  = [f"{w:.3f}" for w in weights]
    print(f"  Fold 樣本數 : {ns_str}")
    print(f"  加權權重   : {ws_str}")

    keys       = list(fold_results[0]['mean_abs'].keys())
    feat_names = fold_results[0]['feat_names']
    pathway_names = shared['pathway_names']
    expr_genes    = shared['expr_genes']

    # ── mean_abs：加權平均（用於 bar 圖） ───────────────────────
    agg_abs = {
        key: sum(w * r['mean_abs'][key] for w, r in zip(weights, fold_results))
        for key in keys
    }

    # ── mean_shap：加權平均帶符號（用於 directional bar） ────────
    agg_dir = {
        key: sum(w * r['mean_shap'][key] for w, r in zip(weights, fold_results))
        for key in keys
    }

    # ── raw concat：所有 fold test 樣本拼接（用於 beeswarm） ────
    agg_raw_shap = {
        key: np.concatenate([r['raw_shap'][key] for r in fold_results], axis=0)
        for key in keys
    }
    agg_raw_feat = {
        key: np.concatenate([r['raw_feat'][key] for r in fold_results], axis=0)
        for key in keys
    }

    # ── 儲存聚合 CSV ─────────────────────────────────────────
    print("\n  儲存聚合 CSV...")
    for key in keys:
        df = pd.DataFrame({
            'feature'        : feat_names[key],
            'mean_abs_shap'  : agg_abs[key],
            'mean_shap'      : agg_dir[key],
        }).sort_values('mean_abs_shap', ascending=False)
        path = os.path.join(agg_out, f'shap_{key}_aggregated.csv')
        df.to_csv(path, index=False)
        print(f"    {path}")

    # ── 繪製聚合圖表 ─────────────────────────────────────────
    print("\n  繪製聚合圖表...")

    # (a) Mean |SHAP| bar
    plot_bar(agg_abs['mut_gene'], GENE_LIST,
             f'All {args.n_folds} Folds — Gene-level SHAP (Mutation)',
             os.path.join(agg_out, 'shap_mut_gene_aggregated.pdf'),
             top_k=args.top_k_gene, color='#2166ac')

    plot_bar(agg_abs['mut_pathway'], pathway_names,
             f'All {args.n_folds} Folds — Pathway-level SHAP (Mutation)',
             os.path.join(agg_out, 'shap_mut_pathway_aggregated.pdf'),
             top_k=args.top_k_pw, color='#2166ac')

    plot_bar(agg_abs['expr_gene'], expr_genes,
             f'All {args.n_folds} Folds — Gene-level SHAP (Expression)',
             os.path.join(agg_out, 'shap_expr_gene_aggregated.pdf'),
             top_k=args.top_k_gene, color='#d6604d')

    plot_bar(agg_abs['expr_pathway'], pathway_names,
             f'All {args.n_folds} Folds — Pathway-level SHAP (Expression)',
             os.path.join(agg_out, 'shap_expr_pathway_aggregated.pdf'),
             top_k=args.top_k_pw, color='#d6604d')

    plot_unified(agg_abs['unified'], pathway_names,
                 f'All {args.n_folds} Folds — Unified Cross-Modal Pathway SHAP',
                 os.path.join(agg_out, 'shap_unified_pathway_aggregated.pdf'),
                 top_k=args.top_k_unified)

    plot_comparison(agg_abs['mut_pathway'].reshape(1, -1),
                    agg_abs['expr_pathway'].reshape(1, -1),
                    pathway_names,
                    os.path.join(agg_out, 'shap_pathway_comparison_aggregated.pdf'),
                    top_k=args.top_k_pw)

    # (b) Directional bar
    plot_directional_bar(agg_dir['mut_gene'], GENE_LIST,
                         f'All {args.n_folds} Folds — Gene-level SHAP Directional (Mutation)',
                         os.path.join(agg_out, 'shap_mut_gene_directional_aggregated.pdf'),
                         top_k=args.top_k_gene)

    plot_directional_bar(agg_dir['mut_pathway'], pathway_names,
                         f'All {args.n_folds} Folds — Pathway-level SHAP Directional (Mutation)',
                         os.path.join(agg_out, 'shap_mut_pathway_directional_aggregated.pdf'),
                         top_k=args.top_k_pw)

    plot_directional_bar(agg_dir['expr_gene'], expr_genes,
                         f'All {args.n_folds} Folds — Gene-level SHAP Directional (Expression)',
                         os.path.join(agg_out, 'shap_expr_gene_directional_aggregated.pdf'),
                         top_k=args.top_k_gene)

    plot_directional_bar(agg_dir['expr_pathway'], pathway_names,
                         f'All {args.n_folds} Folds — Pathway-level SHAP Directional (Expression)',
                         os.path.join(agg_out, 'shap_expr_pathway_directional_aggregated.pdf'),
                         top_k=args.top_k_pw)

    plot_directional_bar(agg_dir['unified'], feat_names['unified'],
                         f'All {args.n_folds} Folds — Unified Pathway SHAP Directional',
                         os.path.join(agg_out, 'shap_unified_directional_aggregated.pdf'),
                         top_k=args.top_k_unified)

    # (c) Beeswarm（全部 fold test 樣本 concat，≈全資料集）
    plot_beeswarm(agg_raw_shap['mut_gene'], agg_raw_feat['mut_gene'],
                  GENE_LIST,
                  f'All {args.n_folds} Folds — Gene-level SHAP Beeswarm (Mutation)',
                  os.path.join(agg_out, 'shap_mut_gene_beeswarm_aggregated.pdf'),
                  top_k=args.top_k_gene)

    plot_beeswarm(agg_raw_shap['mut_pathway'], agg_raw_feat['mut_pathway'],
                  pathway_names,
                  f'All {args.n_folds} Folds — Pathway-level SHAP Beeswarm (Mutation)',
                  os.path.join(agg_out, 'shap_mut_pathway_beeswarm_aggregated.pdf'),
                  top_k=args.top_k_pw)

    plot_beeswarm(agg_raw_shap['expr_gene'], agg_raw_feat['expr_gene'],
                  expr_genes,
                  f'All {args.n_folds} Folds — Gene-level SHAP Beeswarm (Expression)',
                  os.path.join(agg_out, 'shap_expr_gene_beeswarm_aggregated.pdf'),
                  top_k=args.top_k_gene)

    plot_beeswarm(agg_raw_shap['expr_pathway'], agg_raw_feat['expr_pathway'],
                  pathway_names,
                  f'All {args.n_folds} Folds — Pathway-level SHAP Beeswarm (Expression)',
                  os.path.join(agg_out, 'shap_expr_pathway_beeswarm_aggregated.pdf'),
                  top_k=args.top_k_pw)

    plot_beeswarm(agg_raw_shap['unified'], agg_raw_feat['unified'],
                  feat_names['unified'],
                  f'All {args.n_folds} Folds — Unified Pathway SHAP Beeswarm',
                  os.path.join(agg_out, 'shap_unified_beeswarm_aggregated.pdf'),
                  top_k=args.top_k_unified)

    # ── Clinical post-embedding SHAP 聚合 ────────────────────
    print("\n  [Clinical 聚合] 跨 fold 彙整 Clinical SHAP...")
    agg_clin_abs  = sum(w * r['clin_mean_abs']  for w, r in zip(weights, fold_results))
    agg_clin_dir  = sum(w * r['clin_mean_shap'] for w, r in zip(weights, fold_results))
    agg_clin_shap = np.concatenate([r['clin_raw_shap'] for r in fold_results], axis=0)
    agg_clin_feat = np.concatenate([r['clin_raw_feat'] for r in fold_results], axis=0)

    # 儲存聚合 CSV
    df_clin = pd.DataFrame({
        'feature'       : CLIN_AGG_NAMES,
        'mean_abs_shap' : agg_clin_abs,
        'mean_shap'     : agg_clin_dir,
    }).sort_values('mean_abs_shap', ascending=False)
    clin_csv = os.path.join(agg_out, 'shap_clin_aggregated.csv')
    df_clin.to_csv(clin_csv, index=False)
    print(f"    {clin_csv}")

    # 繪製聚合圖表
    plot_bar(agg_clin_abs, CLIN_AGG_NAMES,
             f'All {args.n_folds} Folds — Clinical Feature SHAP',
             os.path.join(agg_out, 'shap_clin_aggregated.pdf'),
             top_k=10, color='#4dac26')

    plot_directional_bar(agg_clin_dir, CLIN_AGG_NAMES,
                         f'All {args.n_folds} Folds — Clinical Feature SHAP Directional',
                         os.path.join(agg_out, 'shap_clin_directional_aggregated.pdf'),
                         top_k=10)

    plot_beeswarm(agg_clin_shap, agg_clin_feat, CLIN_AGG_NAMES,
                  f'All {args.n_folds} Folds — Clinical Feature SHAP Beeswarm',
                  os.path.join(agg_out, 'shap_clin_beeswarm_aggregated.pdf'),
                  top_k=10)

    # ── Modality-Level SHAP 聚合 ──────────────────────────────
    print("\n  [Modality 聚合] 跨 fold 彙整 Modality-Level SHAP...")
    agg_modal_abs  = sum(w * r['modal_mean_abs']  for w, r in zip(weights, fold_results))
    agg_modal_dir  = sum(w * r['modal_mean_shap'] for w, r in zip(weights, fold_results))
    agg_modal_shap = np.concatenate([r['modal_raw_shap'] for r in fold_results], axis=0)

    # 儲存聚合 CSV
    df_modal = pd.DataFrame({
        'modality'      : MODALITY_NAMES,
        'mean_abs_shap' : agg_modal_abs,
        'mean_shap'     : agg_modal_dir,
        'contribution_pct': agg_modal_abs / (agg_modal_abs.sum() + 1e-12) * 100,
    }).sort_values('mean_abs_shap', ascending=False)
    modal_csv = os.path.join(agg_out, 'shap_modality_aggregated.csv')
    df_modal.to_csv(modal_csv, index=False)
    print(f"    {modal_csv}")
    print(f"    Mutation   : {agg_modal_abs[0]:.4e}  ({agg_modal_abs[0]/agg_modal_abs.sum()*100:.1f}%)")
    print(f"    Expression : {agg_modal_abs[1]:.4e}  ({agg_modal_abs[1]/agg_modal_abs.sum()*100:.1f}%)")
    print(f"    Clinical   : {agg_modal_abs[2]:.4e}  ({agg_modal_abs[2]/agg_modal_abs.sum()*100:.1f}%)")

    # 繪製聚合圖表
    plot_modality_contribution(
        agg_modal_abs, agg_modal_dir,
        f'All {args.n_folds} Folds — Modality-Level SHAP Contribution',
        os.path.join(agg_out, 'shap_modality_aggregated.pdf'),
    )

    print(f"\n  ✓ 聚合結果儲存至: {agg_out}/")

    # ── Joint SHAP 聚合（--run_joint 時執行）─────────────────
    if getattr(args, 'run_joint', False) and fold_results[0]['joint'] is not None:
        print(f"\n{'='*65}")
        print(f"  [Joint 聚合] 跨 {args.n_folds} Folds 彙整 Joint SHAP 結果")
        print(f"{'='*65}")

        joint_agg_out = os.path.join(args.joint_output_dir, 'aggregated')
        os.makedirs(joint_agg_out, exist_ok=True)

        jrs = [r['joint'] for r in fold_results]
        feat_names_agg = jrs[0]['feat_names_agg']
        n_pw_j = shared['n_pw']

        # 加權平均
        agg_j_mut_abs   = sum(w * j['mut_mean_abs']   for w, j in zip(weights, jrs))
        agg_j_mut_dir   = sum(w * j['mut_mean_shap']  for w, j in zip(weights, jrs))
        agg_j_expr_abs  = sum(w * j['expr_mean_abs']  for w, j in zip(weights, jrs))
        agg_j_expr_dir  = sum(w * j['expr_mean_shap'] for w, j in zip(weights, jrs))
        agg_j_clin_abs  = sum(w * j['clin_mean_abs']  for w, j in zip(weights, jrs))
        agg_j_clin_dir  = sum(w * j['clin_mean_shap'] for w, j in zip(weights, jrs))
        agg_j_modal_abs = sum(w * j['modal_mean_abs'] for w, j in zip(weights, jrs))
        agg_j_modal_dir = sum(w * j['modal_mean_shap']for w, j in zip(weights, jrs))
        agg_j_all_abs   = sum(w * j['mean_abs_all']   for w, j in zip(weights, jrs))
        agg_j_all_dir   = sum(w * j['mean_shap_all']  for w, j in zip(weights, jrs))

        # 儲存 CSV
        for key, vals, names in [
            ('mut_pathway',  agg_j_mut_abs,  [f"mut::{pw}" for pw in pathway_names]),
            ('expr_pathway', agg_j_expr_abs, [f"expr::{pw}" for pw in pathway_names]),
            ('clin',         agg_j_clin_abs, CLIN_AGG_NAMES),
        ]:
            df_j = pd.DataFrame({
                'feature': names,
                'mean_abs_shap': vals,
                'mean_shap': (agg_j_mut_dir if key == 'mut_pathway'
                               else agg_j_expr_dir if key == 'expr_pathway'
                               else agg_j_clin_dir),
            }).sort_values('mean_abs_shap', ascending=False)
            p = os.path.join(joint_agg_out, f'shap_joint_{key}_aggregated.csv')
            df_j.to_csv(p, index=False)
            print(f"    {p}")

        df_modal = pd.DataFrame({
            'modality'        : MODALITY_NAMES,
            'mean_abs_shap'   : agg_j_modal_abs,
            'mean_shap'       : agg_j_modal_dir,
            'contribution_pct': agg_j_modal_abs / (agg_j_modal_abs.sum() + 1e-12) * 100,
        }).sort_values('mean_abs_shap', ascending=False)
        modal_p = os.path.join(joint_agg_out, 'shap_joint_modality_aggregated.csv')
        df_modal.to_csv(modal_p, index=False)
        print(f"    {modal_p}")
        print(f"    Mutation   : {agg_j_modal_abs[0]:.4e}  "
              f"({agg_j_modal_abs[0]/agg_j_modal_abs.sum()*100:.1f}%)")
        print(f"    Expression : {agg_j_modal_abs[1]:.4e}  "
              f"({agg_j_modal_abs[1]/agg_j_modal_abs.sum()*100:.1f}%)")
        print(f"    Clinical   : {agg_j_modal_abs[2]:.4e}  "
              f"({agg_j_modal_abs[2]/agg_j_modal_abs.sum()*100:.1f}%)")

        # 繪圖
        plot_bar(agg_j_mut_abs, pathway_names,
                 f'All {args.n_folds} Folds — Joint SHAP: Mutation Pathway',
                 os.path.join(joint_agg_out, 'shap_joint_mut_pathway_aggregated.pdf'),
                 top_k=args.top_k_pw, color='#2166ac')
        plot_directional_bar(agg_j_mut_dir, pathway_names,
                             f'All {args.n_folds} Folds — Joint SHAP: Mutation Pathway (Directional)',
                             os.path.join(joint_agg_out, 'shap_joint_mut_pathway_directional_aggregated.pdf'),
                             top_k=args.top_k_pw)

        plot_bar(agg_j_expr_abs, pathway_names,
                 f'All {args.n_folds} Folds — Joint SHAP: Expression Pathway',
                 os.path.join(joint_agg_out, 'shap_joint_expr_pathway_aggregated.pdf'),
                 top_k=args.top_k_pw, color='#d6604d')
        plot_directional_bar(agg_j_expr_dir, pathway_names,
                             f'All {args.n_folds} Folds — Joint SHAP: Expression Pathway (Directional)',
                             os.path.join(joint_agg_out, 'shap_joint_expr_pathway_directional_aggregated.pdf'),
                             top_k=args.top_k_pw)

        plot_bar(agg_j_clin_abs, CLIN_AGG_NAMES,
                 f'All {args.n_folds} Folds — Joint SHAP: Clinical',
                 os.path.join(joint_agg_out, 'shap_joint_clin_aggregated.pdf'),
                 top_k=10, color='#4dac26')
        plot_directional_bar(agg_j_clin_dir, CLIN_AGG_NAMES,
                             f'All {args.n_folds} Folds — Joint SHAP: Clinical (Directional)',
                             os.path.join(joint_agg_out, 'shap_joint_clin_directional_aggregated.pdf'),
                             top_k=10)

        plot_modality_contribution(
            agg_j_modal_abs, agg_j_modal_dir,
            f'All {args.n_folds} Folds — Joint SHAP: Modality Contribution',
            os.path.join(joint_agg_out, 'shap_joint_modality_aggregated.pdf'),
        )

        plot_joint_unified(
            agg_j_all_abs, feat_names_agg, n_pw_j, CLIN_AGG_NAMES,
            f'All {args.n_folds} Folds — Joint SHAP: Unified Cross-Modal Ranking',
            os.path.join(joint_agg_out, 'shap_joint_unified_aggregated.pdf'),
            top_k=args.top_k_unified,
        )

        print(f"\n  ✓ Joint 聚合結果儲存至: {joint_agg_out}/")

    print("=" * 65)


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description='SHAP 分析 — 基於 03_train_pathway_trimodal_selfattn.py')

    parser.add_argument('--data',         type=str, required=True)
    parser.add_argument('--expression',   type=str, required=True)
    parser.add_argument('--npz',          type=str, required=True)
    parser.add_argument('--gmt',          type=str, required=True)
    parser.add_argument('--results_dir',  type=str, required=True,
                        help='訓練結果根目錄（含 models/ 子目錄）')
    parser.add_argument('--exp_name',     type=str, required=True,
                        help='實驗名稱（與訓練時 --experiment 一致）')
    parser.add_argument('--fold',         type=int, default=1,
                        help='單一 fold 模式時使用的 fold 編號（--all_folds 時忽略）')
    parser.add_argument('--all_folds',    action='store_true',
                        help='對所有 fold 執行 SHAP 並輸出聚合結果')
    parser.add_argument('--output_dir',   type=str, default='shap_results')
    parser.add_argument('--run_joint',    action='store_true',
                        help='同時執行 JointPathwayClinicWrapper SHAP（一致基準線，結果存入 --joint_output_dir）')
    parser.add_argument('--joint_output_dir', type=str, default='shap_results_joint',
                        help='Joint SHAP 結果輸出目錄（預設: shap_results_joint）')
    parser.add_argument('--n_background', type=int, default=50)
    parser.add_argument('--top_k_pw',     type=int, default=20)
    parser.add_argument('--top_k_gene',   type=int, default=30)
    parser.add_argument('--top_k_unified',type=int, default=30)
    # 模型超參（必須與訓練時一致）
    parser.add_argument('--fusion_dim',   type=int,   default=128)
    parser.add_argument('--mut_hidden',   type=int,   default=64)
    parser.add_argument('--expr_hidden',  type=int,   default=64)
    parser.add_argument('--clin_hidden',  type=int,   default=64)
    parser.add_argument('--dropout',      type=float, default=0.3)
    parser.add_argument('--attn_heads',   type=int,   default=2)
    parser.add_argument('--attn_hidden',  type=int,   default=64,
                        help='Ilse Gated Attention hidden dim L')
    parser.add_argument('--min_mut_genes',type=int,   default=3)
    parser.add_argument('--gpu',          type=int,   default=0)
    parser.add_argument('--seed',         type=int,   default=42)
    parser.add_argument('--n_folds',      type=int,   default=5)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = (torch.device(f'cuda:{args.gpu}')
              if torch.cuda.is_available() and args.gpu >= 0
              else torch.device('cpu'))

    if args.all_folds:
        print("=" * 65)
        print(f"  SHAP 分析 | All {args.n_folds} Folds | Device: {device}")
        print(f"  Experiment : {args.exp_name}")
        print(f"  Output     : {args.output_dir}")
        print("=" * 65)
        shared = _load_shared_data(args)
        run_all_folds(args, shared, device)
    else:
        fold_out = os.path.join(args.output_dir, f'fold_{args.fold}')
        os.makedirs(fold_out, exist_ok=True)
        print("=" * 65)
        print(f"  SHAP 分析 | Fold {args.fold} | Device: {device}")
        print(f"  Experiment : {args.exp_name}")
        print(f"  Output     : {fold_out}")
        print("=" * 65)
        shared = _load_shared_data(args)
        _run_fold_core(args, args.fold, shared, device)


if __name__ == '__main__':
    main()
