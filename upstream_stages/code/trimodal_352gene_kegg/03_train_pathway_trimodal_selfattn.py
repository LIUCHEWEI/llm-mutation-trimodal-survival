# -*- coding: utf-8 -*-
"""
03_train_pathway_trimodal_gatedattn.py
=======================================
TCGA-LIHC 三模態 KEGG Pathway Cox 生存預測模型

三個 modality：
  1. Mutation  : LLM gene embeddings [N, 352, 1024] → KEGG pathway encoder → z_mut  [N, F]
  2. Expression: RNA-seq 表現量     [N, 1000]       → KEGG pathway encoder → z_expr [N, F]
  3. Clinical  : 類別+數值特徵       [N, 45]         → Deep MLP             → z_clin [N, F]

Pathway Encoder 架構（self-attention 版）：
  gene/expr → KEGG mask aggregation → [B, N_pathways, hidden]
  → Multi-Head Self-Attention (Q=K=V, cross-pathway interaction)
  → Residual + LayerNorm → FFN → Residual + LayerNorm
  → Mean Pooling → [B, hidden]

Ilse Gated Attention Fusion（取代原本 Tanh×Sigmoid Fusion）：
  H = stack([z_mut, z_expr, z_clin])           → [B, 3, D]
  e_k = w^T ( tanh(V·h_k) ⊙ sigm(U·h_k) )    → scalar per modality
  a   = softmax([e_1, e_2, e_3])               → [B, 3]（三個 modality 競爭）
  z_fused = Σ a_k · h_k                        → [B, D]

  V, U ∈ R^{L×D}，L=attn_hidden=64，D=fusion_dim=128
  w   ∈ R^L

執行方式：
    # Step 0：一次性轉換 parquet（若尚未執行）
    python 00_prepare_embeddings.py \\
        --parquet path/to/gene_embeddings_dim1024_new.parquet \\
        --output  data/gene_embeddings_352genes.npz --verify

    # Step 1：訓練（預設 n_heads=2）
    python 03_train_pathway_trimodal_gatedattn.py \\
        --data       data/LIHC_mutation_clinical.csv \\
        --expression data/TCGALIHC_filtered_1000genes.csv \\
        --npz        data/gene_embeddings_352genes.npz \\
        --gmt        data/20230205_kegg_hsa.gmt \\
        --experiment trimodal_gatedattn_v1

    # 使用 n_heads=1（最保守，小樣本推薦）
    python 03_train_pathway_trimodal_gatedattn.py ... --attn_heads 1

    # 調整 attention hidden dim（預設 L=64）
    python 03_train_pathway_trimodal_gatedattn.py ... --attn_hidden 32

    # Step 2：評估
    python 04_evaluate_results.py \\
        --results_dir results/trimodal_gatedattn_v1 \\
        --experiment  trimodal_gatedattn_v1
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

# pathway_encoders.py 與此檔案放同一目錄
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pathway_encoders import (
    build_kegg_masks,
    MutationPathwayEncoder,
    ExpressionPathwayEncoder,
    sanity_check,
)


# ============================================================
# 常數：特徵定義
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
# Ilse Gated Attention Fusion（3 modalities）
# ============================================================

class TrimodalIlseGatedAttnFusion(nn.Module):

    def __init__(self, fusion_dim: int, attn_hidden: int = 64):
        super().__init__()
        # V, U：從 fusion_dim 投影到 attn_hidden
        self.V = nn.Linear(fusion_dim, attn_hidden, bias=False)
        self.U = nn.Linear(fusion_dim, attn_hidden, bias=False)
        # w：從 attn_hidden 得到 scalar score
        self.w = nn.Linear(attn_hidden, 1, bias=False)

        nn.init.xavier_uniform_(self.V.weight, gain=0.5)
        nn.init.xavier_uniform_(self.U.weight, gain=0.5)
        nn.init.xavier_uniform_(self.w.weight, gain=0.5)

    def forward(self, z_mut: torch.Tensor, z_expr: torch.Tensor,
                z_clin: torch.Tensor):
        """
        Parameters
        ----------
        z_mut, z_expr, z_clin : [B, fusion_dim]

        Returns
        -------
        z_fused    : [B, fusion_dim]
        gate_stats : dict  — 每個 modality 的平均 attention weight（可解釋性）
        """
        # Stack 三個 modality → [B, 3, D]
        H = torch.stack([z_mut, z_expr, z_clin], dim=1)

        # Gated attention score：tanh branch ⊙ sigmoid branch → [B, 3, L]
        # → 點積 w → [B, 3, 1] → squeeze → [B, 3]
        A_tanh = torch.tanh   (self.V(H))   # [B, 3, L]
        A_sigm = torch.sigmoid(self.U(H))   # [B, 3, L]
        e      = self.w(A_tanh * A_sigm).squeeze(-1)   # [B, 3]

        # Softmax over 3 modalities（競爭式）
        a = torch.softmax(e, dim=1)          # [B, 3]，sum=1 per sample

        # Weighted sum
        z_fused = (a.unsqueeze(-1) * H).sum(dim=1)   # [B, D]

        # Attention stats（用於 logging 與 plot）
        a_mean = a.detach().mean(dim=0)   # [3]，對 batch 取平均
        a_std  = a.detach().std (dim=0)   # [3]
        gate_stats = {
            'attn_mut'     : float(a_mean[0].item()),
            'attn_expr'    : float(a_mean[1].item()),
            'attn_clin'    : float(a_mean[2].item()),
            'attn_mut_std' : float(a_std[0].item()),
            'attn_expr_std': float(a_std[1].item()),
            'attn_clin_std': float(a_std[2].item()),
        }
        return z_fused, gate_stats


# ============================================================
# Full Trimodal Cox Model
# ============================================================

class TrimodalCoxModel(nn.Module):
    """
    三模態 KEGG Pathway Cox 生存預測模型。
    Pathway encoder：multi-head self-attention（n_heads 可調）。
    Fusion：Ilse Gated Attention（modality-level softmax attention）。
    """

    def __init__(self, emb_dim: int, masks: dict, cat_cardinals: dict,
                 mut_hidden: int = 64, expr_hidden: int = 64,
                 clin_hidden: int = 64, fusion_dim: int = 128,
                 dropout: float = 0.3, n_heads: int = 2,
                 attn_hidden: int = 64):
        super().__init__()

        self.mut_encoder  = MutationPathwayEncoder(
            emb_dim=emb_dim, masks=masks,
            hidden_dim=mut_hidden, output_dim=fusion_dim,
            dropout=dropout, n_heads=n_heads)

        self.expr_encoder = ExpressionPathwayEncoder(
            masks=masks,
            hidden_dim=expr_hidden, output_dim=fusion_dim,
            dropout=dropout, n_heads=n_heads)

        self.clin_encoder = ClinicalEncoder(
            cat_cardinals=cat_cardinals, num_dim=len(NUM_COLS),
            cat_emb_dim=8, hidden_dim=clin_hidden,
            output_dim=fusion_dim, dropout=dropout)

        self.fusion = TrimodalIlseGatedAttnFusion(
            fusion_dim=fusion_dim, attn_hidden=attn_hidden)

        # Fusion 輸出直接進 risk head（不額外 projection）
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

    def forward(self, gene_emb, expr, cat_feat, num_feat):
        z_mut,  pw_att_m = self.mut_encoder (gene_emb)
        z_expr, pw_att_e = self.expr_encoder(expr)
        z_clin           = self.clin_encoder (cat_feat, num_feat)

        z_fused, gate_stats = self.fusion(z_mut, z_expr, z_clin)
        risk = self.risk_head(z_fused).squeeze(-1)   # [B]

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
        attn_hidden=config['attn_hidden'],
    ).to(device)

    if fold == 1:
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        ratio    = n_tr / n_params
        warn     = '  -- 低，注意 overfitting' if ratio < 0.005 else ''
        print(f"\n  模型參數數  : {n_params:,}")
        print(f"  樣本/參數比 : {ratio:.5f}{warn}")
        print(f"  Attention heads  : {config['n_heads']} "
              f"(每 head {config['mut_hidden'] // config['n_heads']} dim)")
        print(f"  Fusion attn_hidden: {config['attn_hidden']}\n")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])

    warmup_sched = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0,
        total_iters=config['warmup_epochs'])
    plateau_sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=config['scheduler_factor'],
        patience=config['scheduler_patience'], min_lr=1e-6)

    tr_losses, tr_cis, va_losses, va_cis = [], [], [], []
    best_ci, best_epoch, best_gate = 0.0, 0, None
    patience_cnt = 0

    for epoch in range(1, config['epochs'] + 1):
        # ── Train ────────────────────────────────────────────
        model.train()
        optimizer.zero_grad(set_to_none=True)
        risk, *_, gate_stats = model(tr['gene'], tr['expr'], tr['cat'], tr['num'])
        loss = cox_ph_loss(risk, tr['time'], tr['event'])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config['grad_clip'])
        optimizer.step()
        tr_losses.append(loss.item())
        tr_cis.append(compute_cindex(risk.detach(), tr['time'], tr['event']))

        # ── Validate ─────────────────────────────────────────
        model.eval()
        with torch.no_grad():
            v_risk, *_, v_gate = model(va['gene'], va['expr'], va['cat'], va['num'])
            v_loss = cox_ph_loss(v_risk, va['time'], va['event']).item()
            v_ci   = compute_cindex(v_risk, va['time'], va['event'])
        va_losses.append(v_loss)
        va_cis.append(v_ci)

        if epoch <= config['warmup_epochs']:
            warmup_sched.step()
        else:
            plateau_sched.step(v_ci)

        if epoch == 1 or epoch % 10 == 0:
            lr = optimizer.param_groups[0]['lr']
            print(f"  Ep {epoch:4d} | loss={loss.item():.4f}  "
                  f"tr_ci={tr_cis[-1]:.4f}  val_ci={v_ci:.4f}  "
                  f"attn[m={v_gate['attn_mut']:.3f} "
                  f"e={v_gate['attn_expr']:.3f} "
                  f"c={v_gate['attn_clin']:.3f}]  lr={lr:.2e}")

        # ── Early stopping ───────────────────────────────────
        if v_ci > best_ci:
            best_ci, best_epoch, best_gate = v_ci, epoch, v_gate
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
    print(f"    Attn: mut={gs['attn_mut']:.3f}+-{gs['attn_mut_std']:.3f}  "
          f"expr={gs['attn_expr']:.3f}+-{gs['attn_expr_std']:.3f}  "
          f"clin={gs['attn_clin']:.3f}+-{gs['attn_clin_std']:.3f}  "
          f"(sum={gs['attn_mut']+gs['attn_expr']+gs['attn_clin']:.3f})")

    _plot_fold_curves(fold, tr_losses, tr_cis, va_losses, va_cis,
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
    繪製每個 fold 的三個 modality Ilse Gated Attention 權重。
    因為是 softmax，三條 bar 加總必定 = 1，可直觀比較 modality 重要性。
    """
    folds  = [r['fold'] for r in fold_results]
    labels = ['Mutation', 'Expression', 'Clinical']
    keys   = ['attn_mut',  'attn_expr',  'attn_clin']
    stkeys = ['attn_mut_std', 'attn_expr_std', 'attn_clin_std']
    colors = ['#4C72B0', '#55A868', '#DD8452']

    x, w   = np.arange(len(folds)), 0.25
    fig, ax = plt.subplots(figsize=(11, 5))
    for j, (lbl, km, ks, col) in enumerate(zip(labels, keys, stkeys, colors)):
        means = [r['gate_stats'][km] for r in fold_results]
        stds  = [r['gate_stats'][ks] for r in fold_results]
        offset = (j - 1) * w
        ax.bar(x + offset, means, w, label=f'{lbl} (avg={np.mean(means):.3f})',
               color=col, alpha=0.85, yerr=stds, capsize=4,
               error_kw=dict(elinewidth=1.5))
        ax.axhline(np.mean(means), color=col, ls='--', lw=1.2, alpha=0.6)

    # 理論均值基準線（1/3）
    ax.axhline(1/3, color='gray', ls=':', lw=1.5, alpha=0.7, label='Uniform (1/3)')

    ax.set_xticks(x)
    ax.set_xticklabels([f'Fold {f}' for f in folds])
    ax.set_ylabel('Mean Ilse Gated Attention Weight (softmax)', fontsize=11)
    ax.set_ylim(0, 0.8)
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
        description='Trimodal KEGG Pathway Cox -- Self-Attention + Ilse Gated Attention Fusion')

    # 資料路徑
    parser.add_argument('--data',        type=str, required=True,
                        help='LIHC mutation clinical CSV')
    parser.add_argument('--expression',  type=str, required=True,
                        help='TCGALIHC_filtered_1000genes.csv')
    parser.add_argument('--npz',         type=str, required=True,
                        help='Gene embedding NPZ（由 00_prepare_embeddings.py 產生）')
    parser.add_argument('--gmt',         type=str, required=True,
                        help='KEGG GMT 檔案（20230205_kegg_hsa.gmt）')
    parser.add_argument('--experiment',  type=str, default='trimodal_gatedattn_v1')
    parser.add_argument('--results_dir', type=str, default='results/trimodal_gatedattn_v1')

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

    # 模型架構
    parser.add_argument('--fusion_dim',   type=int, default=128,
                        help='三個 encoder 的輸出維度（必須相同）')
    parser.add_argument('--mut_hidden',   type=int, default=64)
    parser.add_argument('--expr_hidden',  type=int, default=64)
    parser.add_argument('--clin_hidden',  type=int, default=64)
    parser.add_argument('--min_mut_genes',type=int, default=3,
                        help='KEGG pathway 篩選閾值')

    # Self-Attention（pathway encoder）
    parser.add_argument('--attn_heads',   type=int, default=2,
                        help='Pathway self-attention 的 head 數。'
                             'hidden_dim=64 時：1→64dim/head, 2→32dim/head, 4→16dim/head')

    # Ilse Gated Attention（fusion）
    parser.add_argument('--attn_hidden',  type=int, default=64,
                        help='Ilse Gated Attention 的 hidden dim L。'
                             '原論文建議 L << D（D=fusion_dim=128），預設 64。'
                             '若擔心過擬合可設為 32。')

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
        attn_hidden=args.attn_hidden,
        results_dir=args.results_dir,
    )

    print("=" * 70)
    print("  Trimodal KEGG Pathway Cox")
    print("  Self-Attention Pathway Encoder + Ilse Gated Attention Fusion")
    print("  TCGA-LIHC  |  357 samples  |  Full-Batch")
    print("=" * 70)
    print(f"  Experiment    : {args.experiment}")
    print(f"  Device        : {device}")
    print(f"  Epochs        : {args.epochs}  (patience={args.patience})")
    print(f"  LR / WD       : {args.lr} / {args.weight_decay}")
    print(f"  Fusion dim    : {args.fusion_dim}  Dropout={args.dropout}")
    print(f"  Pathway heads : {args.attn_heads}  "
          f"(每 head {args.mut_hidden // args.attn_heads} dim)")
    print(f"  Fusion L      : {args.attn_hidden}  "
          f"(V,U: {args.fusion_dim}->{args.attn_hidden}, w: {args.attn_hidden}->1)")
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

    # ── Step 3: 建立 KEGG Masks ──────────────────────────────
    print(f"\n[3] Building KEGG Pathway Masks...")
    masks, valid_pathways = build_kegg_masks(
        gmt_path=args.gmt,
        mut_gene_list=GENE_LIST,
        expr_gene_list=expr_genes,
        min_mut_genes=args.min_mut_genes,
    )

    # Encoder sanity check
    if not args.no_sanity:
        sanity_check(masks, output_dim=args.fusion_dim, emb_dim=emb_dim,
                     n_heads=args.attn_heads)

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
        print(f"  Fold {r['fold']}: C={r['best_c_index']:.4f}  ep={r['best_epoch']:4d}  "
              f"attn[m={gs['attn_mut']:.3f} e={gs['attn_expr']:.3f} "
              f"c={gs['attn_clin']:.3f}  sum={gs['attn_mut']+gs['attn_expr']+gs['attn_clin']:.3f}]")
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
        'fusion_type' : 'trimodal_selfatt_ilse_gated_attn',
        'attn_heads'  : args.attn_heads,
        'attn_hidden' : args.attn_hidden,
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
            'avg_attn_expr'  : float(np.mean([r['gate_stats']['attn_expr'] for r in fold_results])),
            'avg_attn_clin'  : float(np.mean([r['gate_stats']['attn_clin'] for r in fold_results])),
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