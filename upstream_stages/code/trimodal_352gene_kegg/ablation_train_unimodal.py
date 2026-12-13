# -*- coding: utf-8 -*-
"""
ablation_train_unimodal.py
===========================
Ablation Study 2：單模態 Cox 生存預測模型。

支援三種模態，透過 --modality 指定：
  mut   — MutationPathwayEncoder  → risk head  (對照組：僅突變 embedding)
  expr  — ExpressionPathwayEncoder → risk head (對照組：僅基因表現量)
  clin  — ClinicalEncoder          → risk head (對照組：僅臨床特徵)

與三模態 (03_train_pathway_trimodal_selfattn.py) 的差異：
  - 無 Fusion 層（只有一個 Encoder 直接接 risk head）
  - 訓練設定與超參數保持一致，確保 ablation 公平可比

使用方式：
    # Mutation-only
    python ablation_train_unimodal.py \
        --modality   mut \
        --data       data/LIHC_mutation_clinical_intersection.csv \
        --expression data/TCGA-LIHC_filtered_1000genes_intersection.csv \
        --npz        data/gene_embeddings_352genes.npz \
        --gmt        data/20230205_kegg_hsa.gmt \
        --experiment ablation_mut_only

    # Expression-only
    python ablation_train_unimodal.py \
        --modality   expr \
        --data       data/LIHC_mutation_clinical_intersection.csv \
        --expression data/TCGA-LIHC_filtered_1000genes_intersection.csv \
        --gmt        data/20230205_kegg_hsa.gmt \
        --experiment ablation_expr_only

    # Clinical-only
    python ablation_train_unimodal.py \
        --modality   clin \
        --data       data/LIHC_mutation_clinical_intersection.csv \
        --expression data/TCGA-LIHC_filtered_1000genes_intersection.csv \
        --experiment ablation_clin_only

    # 使用 no_tumor_chars embedding（Ablation 1 + 2 組合）
    python ablation_train_unimodal.py \
        --modality   mut \
        --data       data/LIHC_mutation_clinical_intersection.csv \
        --expression data/TCGA-LIHC_filtered_1000genes_intersection.csv \
        --npz        data/gene_embeddings_352genes_no_tumor_chars.npz \
        --gmt        data/20230205_kegg_hsa.gmt \
        --experiment ablation_mut_only_no_tumor_chars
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
        raise FileNotFoundError(
            f"找不到 embedding NPZ: {npz_path}\n"
            "請先執行: python 00_prepare_embeddings.py"
        )
    print(f"  載入 NPZ: {npz_path}")
    data    = np.load(npz_path, allow_pickle=True)
    sample  = data[data.files[0]]
    emb_dim = sample.shape[1]
    assert sample.shape[0] == N_GENES, \
        f"NPZ gene 數 {sample.shape[0]} 與預期 {N_GENES} 不符"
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
    """臨床特徵編碼器：類別 Embedding + 數值 MLP。"""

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
# Unimodal Cox Model
# ============================================================

class UnimodalCoxModel(nn.Module):
    """
    單模態 Cox 存活預測模型。

    modality='mut'  : MutationPathwayEncoder  → risk_head
    modality='expr' : ExpressionPathwayEncoder → risk_head
    modality='clin' : ClinicalEncoder          → risk_head
    """

    def __init__(self, modality: str, output_dim: int = 128,
                 dropout: float = 0.3, n_heads: int = 2,
                 hidden_dim: int = 64,
                 emb_dim: int = None, masks: dict = None,
                 cat_cardinals: dict = None):
        super().__init__()
        self.modality = modality

        if modality == 'mut':
            assert emb_dim is not None and masks is not None
            self.encoder = MutationPathwayEncoder(
                emb_dim=emb_dim, masks=masks,
                hidden_dim=hidden_dim, output_dim=output_dim,
                dropout=dropout, n_heads=n_heads,
            )
        elif modality == 'expr':
            assert masks is not None
            self.encoder = ExpressionPathwayEncoder(
                masks=masks,
                hidden_dim=hidden_dim, output_dim=output_dim,
                dropout=dropout, n_heads=n_heads,
            )
        elif modality == 'clin':
            assert cat_cardinals is not None
            self.encoder = ClinicalEncoder(
                cat_cardinals=cat_cardinals, num_dim=len(NUM_COLS),
                cat_emb_dim=8, hidden_dim=hidden_dim,
                output_dim=output_dim, dropout=dropout,
            )
        else:
            raise ValueError(f"Unknown modality: {modality}. Choose from: mut, expr, clin")

        self.risk_head = nn.Sequential(
            nn.Linear(output_dim, output_dim // 2),
            nn.LayerNorm(output_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(output_dim // 2, 1),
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

    def forward(self, gene_emb=None, expr=None, cat_feat=None, num_feat=None):
        if self.modality == 'mut':
            z, _ = self.encoder(gene_emb)
        elif self.modality == 'expr':
            z, _ = self.encoder(expr)
        elif self.modality == 'clin':
            z = self.encoder(cat_feat, num_feat)

        risk = self.risk_head(z).squeeze(-1)
        return risk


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
    loss       = -((risk_s - log_cumsum) * event_s).sum() / (event_s.sum() + 1e-8)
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

def train_fold(fold, train_data, val_data, modality,
               cat_cardinals, emb_dim, masks, config, exp_name):
    device = config['device']
    n_tr   = train_data['gene'].shape[0] if 'gene' in train_data else train_data['expr'].shape[0]
    n_va   = val_data  ['gene'].shape[0] if 'gene' in val_data   else val_data  ['expr'].shape[0]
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

    model = UnimodalCoxModel(
        modality=modality,
        output_dim=config['output_dim'],
        dropout=config['dropout'],
        n_heads=config['n_heads'],
        hidden_dim=config['hidden_dim'],
        emb_dim=emb_dim,
        masks=masks,
        cat_cardinals=cat_cardinals,
    ).to(device)

    if fold == 1:
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        ratio    = n_tr / n_params
        warn     = '  -- 低，注意 overfitting' if ratio < 0.005 else ''
        print(f"\n  模型參數數  : {n_params:,}")
        print(f"  樣本/參數比 : {ratio:.5f}{warn}\n")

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

    for epoch in range(1, config['epochs'] + 1):
        # ── Train ────────────────────────────────────────────
        model.train()
        optimizer.zero_grad(set_to_none=True)
        risk = model(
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

        # ── Validate ─────────────────────────────────────────
        model.eval()
        with torch.no_grad():
            v_risk = model(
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
            print(f"  Ep {epoch:4d} | loss={loss.item():.4f}  "
                  f"tr_ci={tr_cis[-1]:.4f}  val_ci={v_ci:.4f}  lr={lr:.2e}")

        # ── Early stopping ───────────────────────────────────
        if v_ci > best_ci:
            best_ci, best_epoch = v_ci, epoch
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

    _plot_fold_curves(fold, tr_losses, tr_cis, va_losses, va_cis,
                      best_epoch, best_ci, config['results_dir'], modality)

    return {
        'fold'        : fold,
        'best_c_index': best_ci,
        'best_epoch'  : best_epoch,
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

def bootstrap_ci(values: list, n_boot: int = 1000, ci: float = 0.95):
    arr  = np.array(values, dtype=float)
    boot = np.array([
        np.mean(np.random.choice(arr, size=len(arr), replace=True))
        for _ in range(n_boot)
    ])
    alpha = 1.0 - ci
    lo    = float(np.percentile(boot, 100 * alpha / 2))
    hi    = float(np.percentile(boot, 100 * (1 - alpha / 2)))
    return float(arr.mean()), lo, hi


def _plot_fold_curves(fold, tr_loss, tr_ci, va_loss, va_ci,
                      best_ep, best_ci, results_dir, modality):
    """每個 fold 訓練完後立即輸出的快速診斷圖（EMA 平滑）。"""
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


# ============================================================
# Summary plots（與 04_evaluate_results.py 同等品質）
# ============================================================

MODALITY_LABEL = {
    'mut' : 'Mutation Only',
    'expr': 'Expression Only',
    'clin': 'Clinical Only',
}
COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']


def plot_cv_summary(fold_results, summary, results_dir, exp_name, modality,
                    n_bootstrap: int = 0):
    """長條圖：每個 fold 的 best val C-index + 均值線（可選 bootstrap CI）。"""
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


def plot_cindex_curves(fold_results, results_dir, exp_name, modality):
    """Train / Val C-index 曲線（Training 端 EMA 平滑，共享 Y 軸範圍）。"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # 計算共享 Y 軸範圍
    all_ci = []
    for r in fold_results:
        all_ci.extend(smooth_ema(r['history']['train_cindexes']))
        all_ci.extend(r['history']['val_cindexes'])
    ci_pad      = (max(all_ci) - min(all_ci)) * 0.05
    shared_ylim = (max(0.0, min(all_ci) - ci_pad), min(1.0, max(all_ci) + ci_pad))

    for ax, key, title in [
        (axes[0], 'train_cindexes', 'Training C-Index'),
        (axes[1], 'val_cindexes',   'Validation C-Index'),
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


def plot_loss_curves(fold_results, results_dir, exp_name, modality):
    """Train / Val Cox PH Loss 曲線（EMA 平滑，共享 Y 軸範圍）。"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # 計算共享 Y 軸範圍
    all_loss = []
    for r in fold_results:
        all_loss.extend(smooth_ema(r['history']['train_losses']))
        all_loss.extend(smooth_ema(r['history']['val_losses']))
    loss_rng  = max(all_loss) - min(all_loss)
    loss_pad  = max(loss_rng * 0.03, 0.005)
    shared_ylim = (min(all_loss) - loss_pad, max(all_loss) + loss_pad)

    for ax, key, title in [
        (axes[0], 'train_losses', 'Training Loss'),
        (axes[1], 'val_losses',   'Validation Loss'),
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


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description='Unimodal KEGG Pathway Cox -- Ablation Study')

    # 模態選擇
    parser.add_argument('--modality', type=str, required=True,
                        choices=['mut', 'expr', 'clin'],
                        help='使用哪個單一模態: mut / expr / clin')

    # 資料路徑
    parser.add_argument('--data',        type=str, required=True,
                        help='LIHC mutation clinical CSV')
    parser.add_argument('--expression',  type=str, required=True,
                        help='TCGALIHC_filtered_1000genes CSV（mut/expr 需要）')
    parser.add_argument('--npz',         type=str, default=None,
                        help='Gene embedding NPZ（modality=mut 時必填）')
    parser.add_argument('--gmt',         type=str, default=None,
                        help='KEGG GMT 檔案（modality=mut/expr 時必填）')
    parser.add_argument('--experiment',  type=str, default='ablation_unimodal')
    parser.add_argument('--results_dir', type=str, default=None,
                        help='預設為 results/{experiment}')

    # 訓練超參（預設值 = v2_exp13 最佳配置）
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

    # 模型架構（預設值 = v2_exp13 最佳配置）
    parser.add_argument('--output_dim',    type=int, default=128,
                        help='Encoder 輸出維度')
    parser.add_argument('--hidden_dim',    type=int, default=64,
                        help='Encoder 內部隱藏層維度')
    parser.add_argument('--min_mut_genes', type=int, default=3,
                        help='KEGG pathway 篩選閾值')
    parser.add_argument('--attn_heads',    type=int, default=4,
                        help='Pathway self-attention head 數')

    # 其他
    parser.add_argument('--gpu',       type=int, default=0)
    parser.add_argument('--seed',      type=int, default=42)
    parser.add_argument('--benchmark', action='store_true')
    args = parser.parse_args()

    # ── 驗證必要參數 ──────────────────────────────────────────
    if args.modality in ('mut', 'expr') and args.gmt is None:
        parser.error(f"--gmt 為 modality={args.modality} 時的必填參數")
    if args.modality == 'mut' and args.npz is None:
        parser.error("--npz 為 modality=mut 時的必填參數")
    if args.hidden_dim % args.attn_heads != 0:
        parser.error(
            f"--attn_heads {args.attn_heads} 無法整除 hidden_dim {args.hidden_dim}。"
            f"hidden_dim=64 時可用 1, 2, 4。"
        )

    results_dir = args.results_dir or f"results/{args.experiment}"

    # ── 環境 ──────────────────────────────────────────────────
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
        output_dim=args.output_dim,
        hidden_dim=args.hidden_dim,
        n_heads=args.attn_heads,
        results_dir=results_dir,
    )

    modality_label = {'mut': 'Mutation Only', 'expr': 'Expression Only',
                      'clin': 'Clinical Only'}[args.modality]

    print("=" * 70)
    print("  Unimodal KEGG Pathway Cox  [Ablation Study]")
    print(f"  Modality : {modality_label}")
    print("  TCGA-LIHC  |  Self-Attention Pathway Encoder")
    print("  Hyperparams: v2_exp13 best config")
    print("=" * 70)
    print(f"  Experiment   : {args.experiment}")
    print(f"  Device       : {device}")
    print(f"  Epochs       : {args.epochs}  (patience={args.patience})")
    print(f"  LR / WD      : {args.lr} / {args.weight_decay}")
    print(f"  Dropout      : {args.dropout}  grad_clip={args.grad_clip}")
    print(f"  Warmup       : {args.warmup_epochs}  sched_patience={args.scheduler_patience}  factor={args.scheduler_factor}")
    print(f"  output_dim   : {args.output_dim}  hidden_dim={args.hidden_dim}  attn_heads={args.attn_heads}")
    print("=" * 70)

    # ── Step 1: 載入共同資料（臨床 + 存活）──────────────────
    print(f"\n[1] Loading clinical & survival data...")
    df_mut = pd.read_csv(args.data)
    df_mut = three_way_intersect(df_mut, args.expression)

    patient_ids = df_mut['Patient ID'].tolist()
    time_arr    = df_mut['OS_time'].values.astype(np.float32)
    event_arr   = df_mut['OS_event'].astype(float).values.astype(np.float32)
    print(f"  Events: {int(event_arr.sum())} / {len(df_mut)}")

    for c in CAT_COLS + NUM_COLS:
        assert c in df_mut.columns, f"Missing column: {c}"

    cat_mappings, cat_cardinals = build_cat_mappings(df_mut, CAT_COLS)
    X_cat = encode_categorical(df_mut, cat_mappings, CAT_COLS)
    X_num = df_mut[NUM_COLS].to_numpy().astype(np.float32)

    # ── Step 2: 依模態載入資料 ───────────────────────────────
    gene_emb, emb_dim, expr_raw, masks = None, None, None, None

    if args.modality in ('mut', 'expr'):
        print(f"\n[2] Loading expression data (for KEGG mask alignment)...")
        expr_raw, expr_genes = load_expression(args.expression, patient_ids)

        print(f"\n[3] Building KEGG Pathway Masks...")
        masks, valid_pathways = build_kegg_masks(
            gmt_path=args.gmt,
            mut_gene_list=GENE_LIST,
            expr_gene_list=expr_genes,
            min_mut_genes=args.min_mut_genes,
        )
        print(f"  Valid pathways: {len(valid_pathways)}")

    if args.modality == 'mut':
        print(f"\n[2b] Loading mutation embeddings (NPZ)...")
        gene_emb, emb_dim = load_embeddings_from_npz(args.npz, patient_ids)

    # ── Step 4: 5-Fold CV ─────────────────────────────────────
    print(f"\n[4] Starting 5-Fold Stratified CV  [{modality_label}]...")
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)

    # 以基因 embedding（若存在）作為 split 基準，否則以臨床資料
    split_X = gene_emb if gene_emb is not None else (expr_raw if expr_raw is not None else X_num)
    fold_results = []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(split_X, event_arr.astype(int)), 1):
        num_tr  = foldwise_standardize(X_num[tr_idx], X_num[tr_idx])
        num_va  = foldwise_standardize(X_num[tr_idx], X_num[va_idx])

        train_data = dict(
            time=time_arr[tr_idx],
            event=event_arr[tr_idx],
            cat=X_cat[tr_idx],
            num=num_tr,
        )
        val_data = dict(
            time=time_arr[va_idx],
            event=event_arr[va_idx],
            cat=X_cat[va_idx],
            num=num_va,
        )

        if args.modality == 'mut':
            train_data['gene'] = gene_emb[tr_idx]
            val_data  ['gene'] = gene_emb[va_idx]

        if args.modality in ('mut', 'expr'):
            expr_tr = foldwise_standardize(expr_raw[tr_idx], expr_raw[tr_idx])
            expr_va = foldwise_standardize(expr_raw[tr_idx], expr_raw[va_idx])
            # mut modality: expr only used to build masks (not passed to model)
            if args.modality == 'expr':
                train_data['expr'] = expr_tr
                val_data  ['expr'] = expr_va
            else:
                # placeholder so to_tensor won't fail (mut model doesn't use expr)
                train_data.setdefault('expr', np.zeros((len(tr_idx), 1), dtype=np.float32))
                val_data  .setdefault('expr', np.zeros((len(va_idx), 1), dtype=np.float32))
        else:
            # clin: no gene / expr needed
            train_data['gene'] = np.zeros((len(tr_idx), N_GENES, 1), dtype=np.float32)
            val_data  ['gene'] = np.zeros((len(va_idx), N_GENES, 1), dtype=np.float32)
            train_data['expr'] = np.zeros((len(tr_idx), 1), dtype=np.float32)
            val_data  ['expr'] = np.zeros((len(va_idx), 1), dtype=np.float32)

        result = train_fold(
            fold=fold,
            train_data=train_data,
            val_data=val_data,
            modality=args.modality,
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
    print(f"  5-Fold CV Final Results  [{modality_label}]")
    print("=" * 70)
    for r in fold_results:
        print(f"  Fold {r['fold']}: C={r['best_c_index']:.4f}  ep={r['best_epoch']:4d}")
    print(f"\n  Mean C-index : {mean_ci:.4f} +- {std_ci:.4f}")

    # ── Step 6: 儲存 JSON ─────────────────────────────────────
    os.makedirs(f"{results_dir}/logs", exist_ok=True)
    summary = {
        'experiment'  : args.experiment,
        'modality'    : args.modality,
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

    # ── Step 7: 產生三種彙總圖 ─────────────────────────────────
    print(f"\n[7] Generating summary plots...")
    os.makedirs(f"{results_dir}/figures", exist_ok=True)
    plot_cv_summary   (fold_results, summary['summary'], results_dir,
                       args.experiment, args.modality, n_bootstrap=0)
    plot_cindex_curves(fold_results, results_dir, args.experiment, args.modality)
    plot_loss_curves  (fold_results, results_dir, args.experiment, args.modality)
    print(f"\n  ✓ 全部圖表儲存於: {results_dir}/figures/")


if __name__ == "__main__":
    main()
