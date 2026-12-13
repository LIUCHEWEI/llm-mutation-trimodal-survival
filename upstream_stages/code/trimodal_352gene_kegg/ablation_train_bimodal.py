# -*- coding: utf-8 -*-
"""
ablation_train_bimodal.py
===========================
Ablation Study：雙模態 Cox 生存預測模型。

支援三種組合，透過 --modality 指定：
  clin_expr — Clinical + Expression  (排除 Mutation)
  clin_mut  — Clinical + Mutation    (排除 Expression)
  expr_mut  — Expression + Mutation  (排除 Clinical)

與三模態 (03_train_pathway_trimodal_selfattn.py) 的差異：
  - Fusion 層只有 2 個 modality（Ilse Gated Attention 在 2 modalities 上 softmax）
  - 訓練設定與超參數保持一致，確保 ablation 公平可比

使用方式：
    # Clinical + Expression
    python ablation_train_bimodal.py \
        --modality   clin_expr \
        --data       data/LIHC_mutation_clinical_intersection.csv \
        --expression data/TCGA-LIHC_filtered_1000genes_intersection.csv \
        --gmt        data/20230205_kegg_hsa.gmt \
        --experiment ablation_clin_expr

    # Clinical + Mutation
    python ablation_train_bimodal.py \
        --modality   clin_mut \
        --data       data/LIHC_mutation_clinical_intersection.csv \
        --expression data/TCGA-LIHC_filtered_1000genes_intersection.csv \
        --npz        data/gene_embeddings_352genes.npz \
        --gmt        data/20230205_kegg_hsa.gmt \
        --experiment ablation_clin_mut

    # Expression + Mutation
    python ablation_train_bimodal.py \
        --modality   expr_mut \
        --data       data/LIHC_mutation_clinical_intersection.csv \
        --expression data/TCGA-LIHC_filtered_1000genes_intersection.csv \
        --npz        data/gene_embeddings_352genes.npz \
        --gmt        data/20230205_kegg_hsa.gmt \
        --experiment ablation_expr_mut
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pathway_encoders import (
    build_kegg_masks,
    MutationPathwayEncoder,
    ExpressionPathwayEncoder,
)


# ============================================================
# 特徵定義（與主訓練腳本一致）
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

N_GENES = len(GENE_LIST)   # 352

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
# Data Utilities（與主訓練腳本相同）
# ============================================================

def set_seed(seed: int, benchmark: bool = False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = not benchmark
    torch.backends.cudnn.benchmark     = benchmark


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
        raise FileNotFoundError(f"找不到 embedding NPZ: {npz_path}")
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
        n_dup = df_expr.index.duplicated().sum()
        print(f"  ⚠  偵測到重複 patient_id: {n_dup} 個（將以 mean 聚合）")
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
# Clinical Encoder（與主訓練腳本相同）
# ============================================================

class ClinicalEncoder(nn.Module):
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
# Bimodal Ilse Gated Attention Fusion（2 modalities）
# ============================================================

class BimodalIlseGatedAttnFusion(nn.Module):
    def __init__(self, fusion_dim: int, attn_hidden: int = 64):
        super().__init__()
        self.V = nn.Linear(fusion_dim, attn_hidden, bias=False)
        self.U = nn.Linear(fusion_dim, attn_hidden, bias=False)
        self.w = nn.Linear(attn_hidden, 1, bias=False)

        nn.init.xavier_uniform_(self.V.weight, gain=0.5)
        nn.init.xavier_uniform_(self.U.weight, gain=0.5)
        nn.init.xavier_uniform_(self.w.weight, gain=0.5)

    def forward(self, z_a: torch.Tensor, z_b: torch.Tensor,
                label_a: str, label_b: str):
        H = torch.stack([z_a, z_b], dim=1)  # [B, 2, D]
        A_tanh = torch.tanh(self.V(H))
        A_sigm = torch.sigmoid(self.U(H))
        e      = self.w(A_tanh * A_sigm).squeeze(-1)  # [B, 2]
        a      = torch.softmax(e, dim=1)               # [B, 2]
        z_fused = (a.unsqueeze(-1) * H).sum(dim=1)     # [B, D]

        a_mean = a.detach().mean(dim=0)
        a_std  = a.detach().std(dim=0)
        gate_stats = {
            f'attn_{label_a}'     : float(a_mean[0].item()),
            f'attn_{label_b}'     : float(a_mean[1].item()),
            f'attn_{label_a}_std' : float(a_std[0].item()),
            f'attn_{label_b}_std' : float(a_std[1].item()),
        }
        return z_fused, gate_stats


# ============================================================
# Bimodal Cox Model
# ============================================================

MODALITY_CONFIG = {
    'clin_expr': {'branches': ['clin', 'expr'], 'label': 'Clinical + Expression'},
    'clin_mut' : {'branches': ['clin', 'mut'],  'label': 'Clinical + Mutation'},
    'expr_mut' : {'branches': ['expr', 'mut'],  'label': 'Expression + Mutation'},
}


class BimodalCoxModel(nn.Module):
    def __init__(self, modality: str, fusion_dim: int = 128,
                 hidden_dim: int = 64, dropout: float = 0.3,
                 n_heads: int = 2, attn_hidden: int = 64,
                 emb_dim: int = None, masks: dict = None,
                 cat_cardinals: dict = None):
        super().__init__()
        self.modality = modality
        self.branches = MODALITY_CONFIG[modality]['branches']

        if 'mut' in self.branches:
            self.mut_encoder = MutationPathwayEncoder(
                emb_dim=emb_dim, masks=masks,
                hidden_dim=hidden_dim, output_dim=fusion_dim,
                dropout=dropout, n_heads=n_heads)

        if 'expr' in self.branches:
            self.expr_encoder = ExpressionPathwayEncoder(
                masks=masks,
                hidden_dim=hidden_dim, output_dim=fusion_dim,
                dropout=dropout, n_heads=n_heads)

        if 'clin' in self.branches:
            self.clin_encoder = ClinicalEncoder(
                cat_cardinals=cat_cardinals, num_dim=len(NUM_COLS),
                cat_emb_dim=8, hidden_dim=hidden_dim,
                output_dim=fusion_dim, dropout=dropout)

        self.fusion = BimodalIlseGatedAttnFusion(
            fusion_dim=fusion_dim, attn_hidden=attn_hidden)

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
            return z
        elif branch == 'expr':
            z, _ = self.expr_encoder(expr)
            return z
        elif branch == 'clin':
            return self.clin_encoder(cat_feat, num_feat)

    def forward(self, gene_emb=None, expr=None, cat_feat=None, num_feat=None):
        z_a = self._encode(self.branches[0], gene_emb, expr, cat_feat, num_feat)
        z_b = self._encode(self.branches[1], gene_emb, expr, cat_feat, num_feat)
        z_fused, gate_stats = self.fusion(z_a, z_b, self.branches[0], self.branches[1])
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
    return -((risk_s - log_cumsum) * event_s).sum() / (event_s.sum() + 1e-8)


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


def bootstrap_ci(values, n_boot=1000, ci=0.95):
    arr  = np.array(values, dtype=float)
    boot = np.array([
        np.mean(np.random.choice(arr, size=len(arr), replace=True))
        for _ in range(n_boot)
    ])
    alpha = 1.0 - ci
    lo    = float(np.percentile(boot, 100 * alpha / 2))
    hi    = float(np.percentile(boot, 100 * (1 - alpha / 2)))
    return float(arr.mean()), lo, hi


# ============================================================
# Training Loop (single fold)
# ============================================================

def train_fold(fold, train_data, val_data, modality,
               cat_cardinals, emb_dim, masks, config, exp_name):
    device   = config['device']
    branches = MODALITY_CONFIG[modality]['branches']
    n_tr = train_data['time'].shape[0]
    n_va = val_data['time'].shape[0]
    print(f"\n{'='*70}")
    print(f"Fold {fold}/{config['n_folds']}  |  train={n_tr}  val={n_va}  modality={modality}")
    print(f"{'='*70}")

    def to_tensor(d):
        out = {}
        for k, v in d.items():
            dtype = torch.long if k == 'cat' else torch.float32
            out[k] = torch.tensor(v, dtype=dtype, device=device)
        return out

    tr = to_tensor(train_data)
    va = to_tensor(val_data)

    model = BimodalCoxModel(
        modality=modality,
        fusion_dim=config['fusion_dim'],
        hidden_dim=config['hidden_dim'],
        dropout=config['dropout'],
        n_heads=config['n_heads'],
        attn_hidden=config['attn_hidden'],
        emb_dim=emb_dim,
        masks=masks,
        cat_cardinals=cat_cardinals,
    ).to(device)

    if fold == 1:
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        ratio    = n_tr / n_params
        warn     = '  -- 低，注意 overfitting' if ratio < 0.005 else ''
        print(f"\n  模型參數數  : {n_params:,}")
        print(f"  樣本/參數比 : {ratio:.5f}{warn}")
        print(f"  Attention heads  : {config['n_heads']}")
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
    best_ci, best_epoch, patience_cnt = 0.0, 0, 0
    best_gate_stats = {}

    for epoch in range(1, config['epochs'] + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        risk, gate_stats = model(
            gene_emb=tr.get('gene'),
            expr=tr.get('expr'),
            cat_feat=tr.get('cat'),
            num_feat=tr.get('num'),
        )
        loss = cox_ph_loss(risk, tr['time'], tr['event'])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config['grad_clip'])
        optimizer.step()
        tr_losses.append(loss.item())
        tr_cis.append(compute_cindex(risk.detach(), tr['time'], tr['event']))

        model.eval()
        with torch.no_grad():
            v_risk, v_gate = model(
                gene_emb=va.get('gene'),
                expr=va.get('expr'),
                cat_feat=va.get('cat'),
                num_feat=va.get('num'),
            )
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
            attn_str = '  '.join(f'{k}={v:.3f}' for k, v in gate_stats.items()
                                  if not k.endswith('_std'))
            print(f"  Ep {epoch:4d} | loss={loss.item():.4f}  "
                  f"tr_ci={tr_cis[-1]:.4f}  val_ci={v_ci:.4f}  "
                  f"attn[{attn_str}]  lr={lr:.2e}")

        if v_ci > best_ci:
            best_ci, best_epoch = v_ci, epoch
            best_gate_stats = gate_stats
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
    attn_str = '  '.join(f'{k}={v:.3f}' for k, v in best_gate_stats.items())
    print(f"    Attn: {attn_str}")

    _plot_fold_curves(fold, tr_losses, tr_cis, va_losses, va_cis,
                      best_epoch, best_ci, config['results_dir'])

    return {
        'fold'        : fold,
        'best_c_index': best_ci,
        'best_epoch'  : best_epoch,
        'gate_stats'  : best_gate_stats,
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
# Plotting utilities
# ============================================================

COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']


def _plot_fold_curves(fold, tr_loss, tr_ci, va_loss, va_ci,
                      best_ep, best_ci, results_dir):
    ep  = range(1, len(tr_loss) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(ep, smooth_ema(tr_loss), label='Train', color='steelblue', lw=2)
    axes[0].plot(ep, smooth_ema(va_loss), label='Val',   color='tomato',    lw=2)
    axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Cox PH Loss')
    axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(ep, smooth_ema(tr_ci), label='Train (EMA)', color='steelblue', lw=1.8, alpha=0.85)
    axes[1].plot(ep, va_ci,             label='Val',          color='tomato',    lw=1.8)
    axes[1].axhline(y=best_ci, color='green',  ls='--', lw=1.5, label=f'Best={best_ci:.4f}')
    axes[1].axvline(x=best_ep, color='orange', ls=':',  lw=1.2, alpha=0.7)
    axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('C-Index')
    axes[1].set_ylim(0, 1); axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.tight_layout()
    os.makedirs(f"{results_dir}/figures", exist_ok=True)
    plt.savefig(f"{results_dir}/figures/fold_{fold}_curves.pdf", bbox_inches='tight')
    plt.close()


def plot_cv_summary(fold_results, summary, results_dir, exp_name,
                    n_bootstrap=0):
    folds    = [r['fold']         for r in fold_results]
    c_values = [r['best_c_index'] for r in fold_results]
    mean_ci  = summary['mean_c_index']
    std_ci   = summary['std_c_index']

    fig, ax = plt.subplots(figsize=(8, 5))
    colors  = plt.cm.Blues(np.linspace(0.4, 0.85, len(folds)))
    bars    = ax.bar([f'Fold {f}' for f in folds], c_values,
                     color=colors, edgecolor='black', linewidth=0.8, alpha=0.88)
    for bar, val in zip(bars, c_values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f'{val:.4f}', ha='center', va='bottom', fontsize=10)

    ax.axhline(mean_ci, color='crimson', ls='--', lw=2,
               label=f'Mean={mean_ci:.4f}±{std_ci:.4f}')

    if n_bootstrap > 0:
        np.random.seed(0)
        _, lo, hi = bootstrap_ci(c_values, n_boot=n_bootstrap)
        ax.axhspan(lo, hi, alpha=0.12, color='crimson',
                   label=f'Bootstrap 95% CI [{lo:.4f}, {hi:.4f}]')

    ax.set_ylabel('Validation C-Index', fontsize=12)
    ax.set_ylim(max(0.0, min(c_values) - 0.10), min(1.0, max(c_values) + 0.08))
    ax.legend(fontsize=10); ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    path = os.path.join(results_dir, 'figures', f'{exp_name}_cv_summary.pdf')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  ✓ CV Summary:     {path}")


def plot_cindex_curves(fold_results, results_dir, exp_name):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    all_ci = []
    for r in fold_results:
        all_ci.extend(smooth_ema(r['history']['train_cindexes']))
        all_ci.extend(r['history']['val_cindexes'])
    ci_pad      = (max(all_ci) - min(all_ci)) * 0.05
    shared_ylim = (max(0.0, min(all_ci) - ci_pad), min(1.0, max(all_ci) + ci_pad))

    for ax, key in [
        (axes[0], 'train_cindexes'),
        (axes[1], 'val_cindexes'),
    ]:
        best_list = []
        for i, r in enumerate(fold_results):
            ci_raw = r['history'][key]
            ci     = smooth_ema(ci_raw) if key == 'train_cindexes' else ci_raw
            ep     = range(1, len(ci) + 1)
            bv     = max(ci); be = list(ci).index(bv) + 1
            lbl    = (f"Fold {r['fold']} (best={r['best_c_index']:.4f}@{r['best_epoch']})"
                      if 'val' in key else f"Fold {r['fold']} (max={bv:.4f}@{be})")
            ax.plot(ep, ci, color=COLORS[i], lw=1.8, alpha=0.85, label=lbl)
            ax.plot(r['best_epoch'] if 'val' in key else be,
                    r['best_c_index'] if 'val' in key else bv,
                    marker='*', ms=12, color=COLORS[i], mec='black', mew=0.5)
            best_list.append(r['best_c_index'])

        if 'val' in key:
            ax.text(0.05, 0.97,
                    f'Mean±Std: {np.mean(best_list):.4f}±{np.std(best_list):.4f}',
                    transform=ax.transAxes, fontsize=11, va='top', fontweight='bold',
                    bbox=dict(boxstyle='round', fc='wheat', alpha=0.88))

        ax.set_ylim(*shared_ylim)
        ax.set_xlabel('Epoch'); ax.set_ylabel('C-Index')
        ax.legend(fontsize=9); ax.grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(results_dir, 'figures', f'{exp_name}_cindex_curves.pdf')
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  ✓ C-Index Curves: {path}")


def plot_loss_curves(fold_results, results_dir, exp_name):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    all_loss = []
    for r in fold_results:
        all_loss.extend(smooth_ema(r['history']['train_losses']))
        all_loss.extend(smooth_ema(r['history']['val_losses']))
    loss_rng  = max(all_loss) - min(all_loss)
    loss_pad  = max(loss_rng * 0.03, 0.005)
    shared_ylim = (min(all_loss) - loss_pad, max(all_loss) + loss_pad)

    for ax, key in [
        (axes[0], 'train_losses'),
        (axes[1], 'val_losses'),
    ]:
        for i, r in enumerate(fold_results):
            sm = smooth_ema(r['history'][key])
            ax.plot(range(1, len(sm) + 1), sm, color=COLORS[i], lw=2.2,
                    alpha=0.85, label=f"Fold {r['fold']}")
        ax.set_ylim(*shared_ylim)
        ax.set_xlabel('Epoch'); ax.set_ylabel('Cox PH Loss')
        ax.legend(fontsize=9); ax.grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(results_dir, 'figures', f'{exp_name}_loss_curves.pdf')
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Loss Curves:    {path}")


def plot_gate_stats(fold_results, results_dir, exp_name, branches):
    folds  = [r['fold'] for r in fold_results]
    labels = [b.capitalize() for b in branches]
    m_keys = [f'attn_{b}' for b in branches]
    s_keys = [f'attn_{b}_std' for b in branches]
    colors_g = ['#4C72B0', '#55A868', '#DD8452']

    x, w = np.arange(len(folds)), 0.30
    fig, ax = plt.subplots(figsize=(10, 5))

    for j, (lbl, mk, sk, col) in enumerate(zip(labels, m_keys, s_keys, colors_g)):
        means  = [r['gate_stats'][mk] for r in fold_results]
        stds   = [r['gate_stats'][sk] for r in fold_results]
        offset = (j - 0.5) * w
        ax.bar(x + offset, means, w, yerr=stds, capsize=4,
               label=f'{lbl} (avg={np.mean(means):.3f})',
               color=col, alpha=0.85, error_kw=dict(elinewidth=1.5))
        ax.axhline(np.mean(means), color=col, ls='--', lw=1.2, alpha=0.6)

    ax.axhline(0.5, color='gray', ls=':', lw=1.5, alpha=0.7, label='Uniform (1/2)')
    ax.set_xticks(x)
    ax.set_xticklabels([f'Fold {f}' for f in folds])
    ax.set_ylabel('Mean Ilse Gated Attention Weight (softmax)', fontsize=11)
    ax.set_ylim(0, 1.0)
    ax.legend(fontsize=9); ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    path = os.path.join(results_dir, 'figures', f'{exp_name}_gate_stats.pdf')
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Gate Stats:     {path}")


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description='Bimodal KEGG Pathway Cox -- Ablation Study')

    parser.add_argument('--modality', type=str, required=True,
                        choices=['clin_expr', 'clin_mut', 'expr_mut'])
    parser.add_argument('--data',        type=str, required=True)
    parser.add_argument('--expression',  type=str, required=True)
    parser.add_argument('--npz',         type=str, default=None)
    parser.add_argument('--gmt',         type=str, default=None)
    parser.add_argument('--experiment',  type=str, default='ablation_bimodal')
    parser.add_argument('--results_dir', type=str, default=None)

    # v2_exp13 hyperparams
    parser.add_argument('--epochs',             type=int,   default=350)
    parser.add_argument('--folds',              type=int,   default=5)
    parser.add_argument('--lr',                 type=float, default=7e-5)
    parser.add_argument('--dropout',            type=float, default=0.5)
    parser.add_argument('--weight_decay',       type=float, default=0.2)
    parser.add_argument('--patience',           type=int,   default=70)
    parser.add_argument('--grad_clip',          type=float, default=0.5)
    parser.add_argument('--warmup_epochs',      type=int,   default=30)
    parser.add_argument('--scheduler_patience', type=int,   default=15)
    parser.add_argument('--scheduler_factor',   type=float, default=0.5)

    parser.add_argument('--fusion_dim',    type=int, default=128)
    parser.add_argument('--hidden_dim',    type=int, default=64)
    parser.add_argument('--min_mut_genes', type=int, default=3)
    parser.add_argument('--attn_heads',    type=int, default=4)
    parser.add_argument('--attn_hidden',   type=int, default=64)

    parser.add_argument('--gpu',       type=int, default=0)
    parser.add_argument('--seed',      type=int, default=42)
    parser.add_argument('--benchmark', action='store_true')
    args = parser.parse_args()

    cfg = MODALITY_CONFIG[args.modality]
    branches = cfg['branches']

    if 'mut' in branches and args.npz is None:
        parser.error("--npz 為包含 mut 的 modality 時的必填參數")
    if ('mut' in branches or 'expr' in branches) and args.gmt is None:
        parser.error("--gmt 為包含 mut/expr 的 modality 時的必填參數")
    if args.hidden_dim % args.attn_heads != 0:
        parser.error(f"--attn_heads {args.attn_heads} 無法整除 hidden_dim {args.hidden_dim}")

    results_dir = args.results_dir or f"results/{args.experiment}"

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
        hidden_dim=args.hidden_dim,
        n_heads=args.attn_heads,
        attn_hidden=args.attn_hidden,
        results_dir=results_dir,
    )

    print("=" * 70)
    print("  Bimodal KEGG Pathway Cox  [Ablation Study]")
    print(f"  Modality : {cfg['label']}")
    print("  TCGA-LIHC  |  Self-Attention Pathway Encoder | Ilse Gated Attention")
    print("  Hyperparams: v2_exp13 best config")
    print("=" * 70)
    print(f"  Experiment   : {args.experiment}")
    print(f"  Device       : {device}")
    print(f"  Epochs       : {args.epochs}  (patience={args.patience})")
    print(f"  LR / WD      : {args.lr} / {args.weight_decay}")
    print(f"  Dropout      : {args.dropout}  grad_clip={args.grad_clip}")
    print(f"  fusion_dim   : {args.fusion_dim}  hidden_dim={args.hidden_dim}  "
          f"attn_heads={args.attn_heads}  attn_hidden={args.attn_hidden}")
    print("=" * 70)

    # Load data
    print(f"\n[1] Loading clinical & survival data...")
    df_mut = pd.read_csv(args.data)
    df_mut = three_way_intersect(df_mut, args.expression)

    patient_ids = df_mut['Patient ID'].tolist()
    time_arr    = df_mut['OS_time'].values.astype(np.float32)
    event_arr   = df_mut['OS_event'].astype(float).values.astype(np.float32)
    print(f"  Events: {int(event_arr.sum())} / {len(df_mut)}")

    cat_mappings, cat_cardinals = build_cat_mappings(df_mut, CAT_COLS)
    X_cat = encode_categorical(df_mut, cat_mappings, CAT_COLS)
    X_num = df_mut[NUM_COLS].to_numpy().astype(np.float32)

    gene_emb, emb_dim, expr_raw, masks = None, None, None, None

    if 'mut' in branches or 'expr' in branches:
        print(f"\n[2] Loading expression data...")
        expr_raw, expr_genes = load_expression(args.expression, patient_ids)

        print(f"\n[3] Building KEGG Pathway Masks...")
        masks, valid_pathways = build_kegg_masks(
            gmt_path=args.gmt,
            mut_gene_list=GENE_LIST,
            expr_gene_list=expr_genes,
            min_mut_genes=args.min_mut_genes,
        )
        print(f"  Valid pathways: {len(valid_pathways)}")

    if 'mut' in branches:
        print(f"\n[2b] Loading mutation embeddings (NPZ)...")
        gene_emb, emb_dim = load_embeddings_from_npz(args.npz, patient_ids)

    # 5-Fold CV
    print(f"\n[4] Starting 5-Fold Stratified CV  [{cfg['label']}]...")
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    split_X = gene_emb if gene_emb is not None else (expr_raw if expr_raw is not None else X_num)
    fold_results = []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(split_X, event_arr.astype(int)), 1):
        num_tr = foldwise_standardize(X_num[tr_idx], X_num[tr_idx])
        num_va = foldwise_standardize(X_num[tr_idx], X_num[va_idx])

        train_data = dict(time=time_arr[tr_idx], event=event_arr[tr_idx],
                          cat=X_cat[tr_idx], num=num_tr)
        val_data   = dict(time=time_arr[va_idx], event=event_arr[va_idx],
                          cat=X_cat[va_idx], num=num_va)

        if 'mut' in branches:
            train_data['gene'] = gene_emb[tr_idx]
            val_data  ['gene'] = gene_emb[va_idx]

        if 'expr' in branches:
            expr_tr = foldwise_standardize(expr_raw[tr_idx], expr_raw[tr_idx])
            expr_va = foldwise_standardize(expr_raw[tr_idx], expr_raw[va_idx])
            train_data['expr'] = expr_tr
            val_data  ['expr'] = expr_va

        result = train_fold(
            fold=fold, train_data=train_data, val_data=val_data,
            modality=args.modality, cat_cardinals=cat_cardinals,
            emb_dim=emb_dim, masks=masks, config=config, exp_name=args.experiment,
        )
        fold_results.append(result)

    # Summary
    c_indices = [r['best_c_index'] for r in fold_results]
    mean_ci   = float(np.mean(c_indices))
    std_ci    = float(np.std(c_indices))

    print("\n" + "=" * 70)
    print(f"  5-Fold CV Final Results  [{cfg['label']}]")
    print("=" * 70)
    for r in fold_results:
        attn_str = '  '.join(f'{k}={v:.3f}' for k, v in r['gate_stats'].items()
                              if not k.endswith('_std'))
        print(f"  Fold {r['fold']}: C={r['best_c_index']:.4f}  ep={r['best_epoch']:4d}  "
              f"attn[{attn_str}]")
    print(f"\n  Mean C-index : {mean_ci:.4f} +- {std_ci:.4f}")

    # Save JSON
    os.makedirs(f"{results_dir}/logs", exist_ok=True)
    summary = {
        'experiment'  : args.experiment,
        'modality'    : args.modality,
        'modality_label': cfg['label'],
        'branches'    : branches,
        'n_samples'   : len(df_mut),
        'n_events'    : int(event_arr.sum()),
        'n_genes'     : N_GENES,
        'n_pathways'  : masks['n_pathways'] if masks else None,
        'emb_dim'     : emb_dim,
        'config'      : {k: str(v) if not isinstance(v, (int, float, str, bool)) else v
                         for k, v in config.items()},
        'fold_results': fold_results,
        'summary'     : {
            'mean_c_index': mean_ci,
            'std_c_index' : std_ci,
            'c_indices'   : c_indices,
        },
    }
    json_path = f"{results_dir}/logs/{args.experiment}_results.json"
    with open(json_path, 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\n  Results JSON: {json_path}")

    # Plots
    print(f"\n[7] Generating summary plots...")
    os.makedirs(f"{results_dir}/figures", exist_ok=True)
    plot_cv_summary(fold_results, summary['summary'], results_dir, args.experiment)
    plot_cindex_curves(fold_results, results_dir, args.experiment)
    plot_loss_curves(fold_results, results_dir, args.experiment)
    plot_gate_stats(fold_results, results_dir, args.experiment, branches)
    print(f"\n  ✓ 全部圖表儲存於: {results_dir}/figures/")


if __name__ == "__main__":
    main()
