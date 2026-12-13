# train_lihc_gene_attention_cox.py
# ------------------------------------------------------------
# Gene-state embedding (shared MLP + gene_id embedding) +
# patient attention pooling + clinical encoder + CoxPH head
# ------------------------------------------------------------
import os
import json
import random
import argparse
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import matplotlib.pyplot as plt

import os as _os  # portable paths (added for public release)
DATA_ROOT = _os.environ.get("DATA_ROOT", "external_data")  # raw TCGA / intermediate files not shipped in this repo


# =========================
# 0) Utilities
# =========================
def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda:3" if torch.cuda.is_available() else "cpu")


def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def get_series(df: pd.DataFrame, col: str, default=0.0) -> pd.Series:
    """Safe column getter: if missing, return a constant series."""
    if col in df.columns:
        return df[col]
    return pd.Series([default] * len(df), index=df.index)


# =========================
# 1) Dataset-specific feature builder
# =========================
GENES = [
    "TP53", "TTN", "CTNNB1", "MUC16", "ALB", "PCLO", "OBSCN", "APOB", "RYR2",
    "ABCA13", "LRP1B", "FLG", "CSMD3", "XIRP2", "ARID1A"
]

CAT_COLS = [
    "Sex",
    "AJCC Pathologic Stage",
    "AJCC Pathologic T-Stage",
    "AJCC Pathologic N-Stage",
    "AJCC Pathologic M-Stage",
]

NUM_COLS = ["Diagnosis Age", "TMB", "pTMB", "purity", "ploidy"]


def build_gene_tensor(df: pd.DataFrame, genes: List[str]) -> np.ndarray:
    """
    Return X_gene: [N, G, 5] where features are:
      [persistent, non_persistent, clonal, log1p(multiplicity), present]
    Note: ARID1A_multiplicity is missing in your CSV, we safely fill 0.
    """
    N = len(df)
    G = len(genes)
    X = np.zeros((N, G, 5), dtype=np.float32)

    for gi, g in enumerate(genes):
        persistent = get_series(df, f"{g}_persistent", 0).fillna(0).astype(np.float32).to_numpy()
        non_persistent = get_series(df, f"{g}_non_persistent", 0).fillna(0).astype(np.float32).to_numpy()
        clonal = get_series(df, f"{g}_clonal", 0).fillna(0).astype(np.float32).to_numpy()
        multiplicity = get_series(df, f"{g}_multiplicity", 0).fillna(0).astype(np.float32).to_numpy()

        multiplicity_log = np.log1p(multiplicity)
        present = ((persistent + non_persistent + clonal + (multiplicity > 0).astype(np.float32)) > 0).astype(np.float32)

        X[:, gi, 0] = persistent
        X[:, gi, 1] = non_persistent
        X[:, gi, 2] = clonal
        X[:, gi, 3] = multiplicity_log
        X[:, gi, 4] = present

    return X


def build_cat_mappings(df: pd.DataFrame, cat_cols: List[str]) -> Tuple[Dict[str, Dict[str, int]], Dict[str, int]]:
    """
    Build categorical vocab mapping. This does NOT use labels, so it's safe to use full df.
    """
    mappings = {}
    cardinals = {}
    for c in cat_cols:
        s = df[c].fillna("Unknown").astype(str)
        cats = sorted(s.unique().tolist())
        if "Unknown" not in cats:
            cats.append("Unknown")
        mappings[c] = {k: i for i, k in enumerate(cats)}
        cardinals[c] = len(cats)
    return mappings, cardinals


def encode_cats(df: pd.DataFrame, mappings: Dict[str, Dict[str, int]], cat_cols: List[str]) -> np.ndarray:
    X = np.zeros((len(df), len(cat_cols)), dtype=np.int64)
    for i, c in enumerate(cat_cols):
        mp = mappings[c]
        s = df[c].fillna("Unknown").astype(str)
        unk = mp.get("Unknown", 0)
        X[:, i] = np.array([mp.get(v, unk) for v in s], dtype=np.int64)
    return X


def prepare_numeric_foldwise(train_num: np.ndarray, any_num: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Fold-wise preprocessing for numeric features:
      - median impute (fit on train)
      - z-score standardize (fit on train)
    Returns: processed_any, median, (mean,std)
    """
    train_num = train_num.copy()
    med = np.nanmedian(train_num, axis=0)
    train_num = np.where(np.isnan(train_num), med, train_num)

    mean = train_num.mean(axis=0)
    std = train_num.std(axis=0) + 1e-6

    any_num = any_num.copy()
    any_num = np.where(np.isnan(any_num), med, any_num)
    any_num = (any_num - mean) / std
    return any_num.astype(np.float32), med.astype(np.float32), np.stack([mean, std]).astype(np.float32)


# =========================
# 2) Survival loss + metric
# =========================
def cox_ph_loss(risk: torch.Tensor, time: torch.Tensor, event: torch.Tensor) -> torch.Tensor:
    """
    Cox partial likelihood negative log loss (Breslow approximation), full-batch.
    risk: shape [N] (higher means higher hazard -> earlier event)
    time: shape [N]
    event: shape [N] (0/1)
    """
    order = torch.argsort(time, descending=True)
    r = risk[order]
    e = event[order]

    log_cumsum = torch.logcumsumexp(r, dim=0)
    # Only uncensored events contribute
    loss = -((r - log_cumsum) * e).sum() / (e.sum() + 1e-8)
    return loss


@torch.no_grad()
def concordance_index(time: np.ndarray, risk: np.ndarray, event: np.ndarray) -> float:
    """
    Simple C-index (O(N^2), OK for N~364).
    Comparable pairs: (i,j) where time_i < time_j and event_i==1
    Concordant if risk_i > risk_j (higher risk -> earlier event)
    """
    n = len(time)
    conc = 0.0
    ties = 0.0
    comparable = 0.0
    for i in range(n):
        if event[i] != 1:
            continue
        ti = time[i]
        ri = risk[i]
        for j in range(n):
            if ti < time[j]:
                comparable += 1.0
                rj = risk[j]
                if ri > rj:
                    conc += 1.0
                elif ri == rj:
                    ties += 1.0
    if comparable == 0:
        return float("nan")
    return (conc + 0.5 * ties) / comparable


# =========================
# 3) Model
# =========================
class GeneStateEncoder(nn.Module):
    """
    Shared gene-state encoder:
      e_{p,g} = MLP([Embed(gene_id); x_{p,g}])
    """
    def __init__(
        self,
        n_genes: int,
        gene_id_dim: int = 16,
        in_state_dim: int = 5,
        hidden: int = 64,
        out_dim: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.gene_emb = nn.Embedding(n_genes, gene_id_dim)
        self.mlp = nn.Sequential(
            nn.Linear(gene_id_dim + in_state_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
            nn.ReLU(),
        )

    def forward(self, x_state: torch.Tensor) -> torch.Tensor:
        # x_state: [B, G, F]
        B, G, _ = x_state.shape
        gene_ids = torch.arange(G, device=x_state.device).unsqueeze(0).expand(B, G)
        gemb = self.gene_emb(gene_ids)  # [B,G,gene_id_dim]
        x = torch.cat([gemb, x_state], dim=-1)
        return self.mlp(x)  # [B,G,out_dim]


class AttentionPooling(nn.Module):
    """
    z = sum softmax(score(e_g)) * e_g
    """
    def __init__(self, dim: int, hidden: int = 64):
        super().__init__()
        self.scorer = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, E: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        # E: [B,G,D]
        logits = self.scorer(E).squeeze(-1)  # [B,G]
        if mask is not None:
            logits = logits.masked_fill(~mask, -1e9)
        w = torch.softmax(logits, dim=1)  # [B,G]
        z = (w.unsqueeze(-1) * E).sum(dim=1)  # [B,D]
        return z, w


class ClinicalEncoder(nn.Module):
    """
    Categorical embeddings + numeric MLP (lightweight).
    """
    def __init__(
        self,
        cardinals: Dict[str, int],
        num_dim: int,
        cat_cols: List[str],
        emb_dim: int = 8,
        hidden: int = 64,
        out_dim: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.cat_cols = cat_cols
        self.embs = nn.ModuleList([nn.Embedding(cardinals[c], emb_dim) for c in cat_cols])
        in_dim = len(cat_cols) * emb_dim + num_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
            nn.ReLU(),
        )

    def forward(self, x_cat: torch.Tensor, x_num: torch.Tensor) -> torch.Tensor:
        parts = [emb(x_cat[:, i]) for i, emb in enumerate(self.embs)]
        x = torch.cat(parts + [x_num], dim=1)
        return self.mlp(x)


class GeneAttentionCoxModel(nn.Module):
    """
    Full model:
      - gene-state -> gene embeddings -> attention pooling => z_mut
      - clinical(cat+num) => z_clin
      - concat -> Cox risk score
    """
    def __init__(
        self,
        n_genes: int,
        cardinals: Dict[str, int],
        num_dim: int,
        cat_cols: List[str],
        d_gene: int = 64,
        d_clin: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.gene_encoder = GeneStateEncoder(
            n_genes=n_genes,
            gene_id_dim=16,
            in_state_dim=5,
            hidden=64,
            out_dim=d_gene,
            dropout=dropout,
        )
        self.pool = AttentionPooling(dim=d_gene, hidden=64)
        self.clin = ClinicalEncoder(
            cardinals=cardinals,
            num_dim=num_dim,
            cat_cols=cat_cols,
            emb_dim=8,
            hidden=64,
            out_dim=d_clin,
            dropout=dropout,
        )
        self.head = nn.Linear(d_gene + d_clin, 1)

    def forward(self, x_gene: torch.Tensor, x_cat: torch.Tensor, x_num: torch.Tensor):
        # x_gene: [B,G,5] with last dim present flag at [:,:,4]
        E = self.gene_encoder(x_gene)  # [B,G,d_gene]
        mask = (x_gene[:, :, 4] > 0.5)  # present only
        z_mut, att = self.pool(E, mask=mask)  # [B,d_gene], [B,G]
        z_clin = self.clin(x_cat, x_num)      # [B,d_clin]
        z_all = torch.cat([z_mut, z_clin], dim=1)
        risk = self.head(z_all).squeeze(-1)   # [B]
        return risk, z_mut, z_clin, z_all, att


# =========================
# 4) Training / CV
# =========================
@dataclass
class TrainConfig:
    seed: int = 42
    n_splits: int = 5
    max_epochs: int = 300
    patience: int = 40
    lr: float = 3e-3
    weight_decay: float = 1e-4
    dropout: float = 0.1
    grad_clip: float = 1.0
    task: str = "OS"  # "OS" or "DFS"
    use_scheduler: bool = True  # Use ReduceLROnPlateau
    scheduler_patience: int = 10  # LR scheduler patience
    scheduler_factor: float = 0.5  # LR reduction factor


def train_one_fold(
    fold: int,
    device: torch.device,
    X_gene: np.ndarray,
    X_cat: np.ndarray,
    X_num: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    cardinals: Dict[str, int],
    cfg: TrainConfig,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    out_dir: str,
):
    # Fold-wise numeric preprocessing (median impute + z-score)
    X_num_train = X_num[train_idx]
    X_num_val = X_num[val_idx]

    X_num_train_proc, med, meanstd = prepare_numeric_foldwise(X_num_train, X_num_train)
    X_num_val_proc, _, _ = prepare_numeric_foldwise(X_num_train, X_num_val)

    # Torch tensors (full-batch training)
    xtr_gene = torch.tensor(X_gene[train_idx], dtype=torch.float32, device=device)
    xtr_cat = torch.tensor(X_cat[train_idx], dtype=torch.long, device=device)
    xtr_num = torch.tensor(X_num_train_proc, dtype=torch.float32, device=device)
    ttr = torch.tensor(time[train_idx], dtype=torch.float32, device=device)
    etr = torch.tensor(event[train_idx], dtype=torch.float32, device=device)

    xva_gene = torch.tensor(X_gene[val_idx], dtype=torch.float32, device=device)
    xva_cat = torch.tensor(X_cat[val_idx], dtype=torch.long, device=device)
    xva_num = torch.tensor(X_num_val_proc, dtype=torch.float32, device=device)

    tva = time[val_idx]
    eva = event[val_idx]

    model = GeneAttentionCoxModel(
        n_genes=X_gene.shape[1],
        cardinals=cardinals,
        num_dim=X_num.shape[1],
        cat_cols=CAT_COLS,
        dropout=cfg.dropout,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    
    # Optional learning rate scheduler
    scheduler = None
    if cfg.use_scheduler:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode='max', factor=cfg.scheduler_factor, 
            patience=cfg.scheduler_patience, verbose=False, min_lr=1e-6
        )

    best_ci = -1.0
    best_state = None
    best_epoch = -1
    bad = 0
    
    # Track training history (all 4 metrics)
    train_losses = []
    train_cindexes = []
    val_losses = []
    val_cindexes = []

    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        opt.zero_grad()

        risk, _, _, _, _ = model(xtr_gene, xtr_cat, xtr_num)
        loss = cox_ph_loss(risk, ttr, etr)
        loss.backward()

        if cfg.grad_clip is not None and cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)

        opt.step()
        
        # Record training metrics
        train_losses.append(float(loss.item()))

        # Evaluate on both train and val
        model.eval()
        with torch.no_grad():
            # Training C-index
            rtr_eval = model(xtr_gene, xtr_cat, xtr_num)[0].detach().cpu().numpy()
            train_ci = concordance_index(ttr.cpu().numpy(), rtr_eval, etr.cpu().numpy())
            train_cindexes.append(float(train_ci))
            
            # Validation predictions
            rva = model(xva_gene, xva_cat, xva_num)[0].detach().cpu().numpy()
            # Validation loss
            rva_tensor = torch.tensor(rva, device=device)
            val_loss = cox_ph_loss(rva_tensor, torch.tensor(tva, device=device), torch.tensor(eva, device=device))
            val_losses.append(float(val_loss.item()))
            # Validation C-index
            val_ci = concordance_index(tva, rva, eva)
            val_cindexes.append(float(val_ci))
        
        # Update learning rate scheduler
        if scheduler is not None:
            scheduler.step(val_ci)

        # Relaxed early stopping: any improvement counts (removed threshold)
        if val_ci > best_ci:
            best_ci = val_ci
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1

        if bad >= cfg.patience:
            break

    # Restore best
    if best_state is not None:
        model.load_state_dict(best_state)
    
    # Plot training curves (2x2 grid for all 4 metrics)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Training Loss
    axes[0, 0].plot(range(1, len(train_losses) + 1), train_losses, 'b-', linewidth=1.5)
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Cox Loss')
    axes[0, 0].set_title(f'Fold {fold}: Training Loss')
    axes[0, 0].set_ylim(0, 5)
    axes[0, 0].grid(True, alpha=0.3)
    
    # Training C-index
    axes[0, 1].plot(range(1, len(train_cindexes) + 1), train_cindexes, 'b-', linewidth=1.5, alpha=0.7)
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('C-index')
    axes[0, 1].set_title(f'Fold {fold}: Training C-index')
    axes[0, 1].set_ylim(0, 1)
    axes[0, 1].grid(True, alpha=0.3)
    
    # Validation Loss
    axes[1, 0].plot(range(1, len(val_losses) + 1), val_losses, 'g-', linewidth=1.5)
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Cox Loss')
    axes[1, 0].set_title(f'Fold {fold}: Validation Loss')
    axes[1, 0].set_ylim(0, 5)
    axes[1, 0].grid(True, alpha=0.3)
    
    # Validation C-index
    axes[1, 1].plot(range(1, len(val_cindexes) + 1), val_cindexes, 'g-', linewidth=1.5)
    axes[1, 1].axhline(y=best_ci, color='r', linestyle='--', linewidth=1, label=f'Best: {best_ci:.4f}')
    axes[1, 1].axvline(x=best_epoch, color='orange', linestyle='--', linewidth=1, alpha=0.5, label=f'Best epoch: {best_epoch}')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('C-index')
    axes[1, 1].set_title(f'Fold {fold}: Validation C-index')
    axes[1, 1].set_ylim(0, 1)
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"fold_{fold}_curves.png"), dpi=150, bbox_inches='tight')
    plt.close()

    # Save fold info
    fold_info = {
        "fold": fold,
        "best_cindex": float(best_ci),
        "best_epoch": int(best_epoch),
        "num_train": int(len(train_idx)),
        "num_val": int(len(val_idx)),
        "num_impute_median": med.tolist(),
        "num_mean": meanstd[0].tolist(),
        "num_std": meanstd[1].tolist(),
        "train_losses": train_losses,
        "train_cindexes": train_cindexes,
        "val_losses": val_losses,
        "val_cindexes": val_cindexes,
    }
    with open(os.path.join(out_dir, f"fold_{fold}_info.json"), "w", encoding="utf-8") as f:
        json.dump(fold_info, f, indent=2)

    # Final val prediction for this fold (best model)
    model.eval()
    with torch.no_grad():
        rva = model(xva_gene, xva_cat, xva_num)[0].detach().cpu().numpy()

    return best_ci, fold_info


def train_final_and_export(
    device: torch.device,
    X_gene: np.ndarray,
    X_cat: np.ndarray,
    X_num: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    cardinals: Dict[str, int],
    cfg: TrainConfig,
    out_dir: str,
):
    """
    Train on full data (using numeric fit on full data) and export embeddings.
    Useful after CV.
    """
    # Fit numeric preprocessing on full data
    X_num_proc, med, meanstd = prepare_numeric_foldwise(X_num, X_num)

    x_gene = torch.tensor(X_gene, dtype=torch.float32, device=device)
    x_cat = torch.tensor(X_cat, dtype=torch.long, device=device)
    x_num = torch.tensor(X_num_proc, dtype=torch.float32, device=device)
    t = torch.tensor(time, dtype=torch.float32, device=device)
    e = torch.tensor(event, dtype=torch.float32, device=device)

    model = GeneAttentionCoxModel(
        n_genes=X_gene.shape[1],
        cardinals=cardinals,
        num_dim=X_num.shape[1],
        cat_cols=CAT_COLS,
        dropout=cfg.dropout,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    
    # Optional learning rate scheduler
    scheduler = None
    if cfg.use_scheduler:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode='max', factor=cfg.scheduler_factor, 
            patience=cfg.scheduler_patience, verbose=False, min_lr=1e-6
        )

    best_ci = -1.0
    best_state = None
    best_epoch = -1
    bad = 0
    
    # Track training history (only training set available here)
    train_losses = []
    train_cindexes = []

    # We do a simple internal early stopping using training C-index (since no val here)
    # If你希望更嚴謹：用 CV 的 out-of-fold 風格來存 embeddings 也可以再擴充。
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        opt.zero_grad()
        risk, _, _, _, _ = model(x_gene, x_cat, x_num)
        loss = cox_ph_loss(risk, t, e)
        loss.backward()
        if cfg.grad_clip is not None and cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        
        # Record training metrics
        train_losses.append(float(loss.item()))

        model.eval()
        with torch.no_grad():
            r = model(x_gene, x_cat, x_num)[0].detach().cpu().numpy()
        ci = concordance_index(time, r, event)
        train_cindexes.append(float(ci))
        
        # Update learning rate scheduler
        if scheduler is not None:
            scheduler.step(ci)

        # Relaxed early stopping: any improvement counts (removed threshold)
        if ci > best_ci:
            best_ci = ci
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1

        if bad >= cfg.patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    
    # Plot training curves for final model (only training set available)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Training Loss
    axes[0].plot(range(1, len(train_losses) + 1), train_losses, 'b-', linewidth=1.5)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Cox Loss')
    axes[0].set_title(f'Final Model ({cfg.task}): Training Loss')
    axes[0].set_ylim(0, 5)
    axes[0].grid(True, alpha=0.3)
    
    # Training C-index
    axes[1].plot(range(1, len(train_cindexes) + 1), train_cindexes, 'b-', linewidth=1.5)
    axes[1].axhline(y=best_ci, color='r', linestyle='--', linewidth=1, label=f'Best: {best_ci:.4f}')
    axes[1].axvline(x=best_epoch, color='orange', linestyle='--', linewidth=1, alpha=0.5, label=f'Best epoch: {best_epoch}')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('C-index')
    axes[1].set_title(f'Final Model ({cfg.task}): Training C-index')
    axes[1].set_ylim(0, 1)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"final_model_{cfg.task}_curves.png"), dpi=150, bbox_inches='tight')
    plt.close()
    
    # Save training history
    history_info = {
        "task": cfg.task,
        "best_cindex": float(best_ci),
        "best_epoch": int(best_epoch),
        "train_losses": train_losses,
        "train_cindexes": train_cindexes,
    }
    with open(os.path.join(out_dir, f"final_model_{cfg.task}_history.json"), "w", encoding="utf-8") as f:
        json.dump(history_info, f, indent=2)

    model.eval()
    with torch.no_grad():
        risk, z_mut, z_clin, z_all, att = model(x_gene, x_cat, x_num)
        risk = risk.detach().cpu().numpy()
        z_mut = z_mut.detach().cpu().numpy()
        z_clin = z_clin.detach().cpu().numpy()
        z_all = z_all.detach().cpu().numpy()
        att = att.detach().cpu().numpy()

    np.savez_compressed(
        os.path.join(out_dir, f"final_embeddings_{cfg.task}.npz"),
        risk=risk,
        z_mut=z_mut,
        z_clin=z_clin,
        z_all=z_all,
        att=att,
        time=time,
        event=event,
        genes=np.array(GENES),
        cat_cols=np.array(CAT_COLS),
        num_cols=np.array(NUM_COLS),
        num_impute_median=med,
        num_mean=meanstd[0],
        num_std=meanstd[1],
    )

    return float(best_ci)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default=f"{DATA_ROOT}/gene_embeddings_survival/LIHC_mutation_clinical.csv")
    parser.add_argument("--task", type=str, default="OS", choices=["OS", "DFS"])
    parser.add_argument("--out_dir", type=str, default=f"{DATA_ROOT}/gene_embeddings_survival")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--max_epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--use_scheduler", action="store_true", help="Use ReduceLROnPlateau scheduler")
    parser.add_argument("--scheduler_patience", type=int, default=10, help="LR scheduler patience")
    parser.add_argument("--scheduler_factor", type=float, default=0.5, help="LR reduction factor")
    parser.add_argument("--export_final", action="store_true", help="Train on full data and export embeddings npz")
    args = parser.parse_args()

    cfg = TrainConfig(
        seed=args.seed,
        n_splits=args.n_splits,
        max_epochs=args.max_epochs,
        patience=args.patience,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        grad_clip=args.grad_clip,
        task=args.task,
        use_scheduler=args.use_scheduler,
        scheduler_patience=args.scheduler_patience,
        scheduler_factor=args.scheduler_factor,
    )

    seed_everything(cfg.seed)
    device = get_device()
    ensure_dir(args.out_dir)

    df = pd.read_csv(args.csv)

    # Build inputs
    X_gene = build_gene_tensor(df, GENES)  # [N,15,5]
    mappings, cardinals = build_cat_mappings(df, CAT_COLS)
    X_cat = encode_cats(df, mappings, CAT_COLS)  # [N,5]
    X_num = df[NUM_COLS].to_numpy().astype(np.float32)  # [N,5]

    # Labels
    if cfg.task.upper() == "OS":
        time = df["OS_time"].to_numpy().astype(np.float32)
        event = df["OS_event"].to_numpy().astype(np.float32)
    else:
        time = df["DFS_time"].to_numpy().astype(np.float32)
        event = df["DFS_event"].to_numpy().astype(np.float32)

    # Save metadata
    meta = {
        "csv": args.csv,
        "task": cfg.task,
        "N": int(len(df)),
        "X_gene_shape": list(X_gene.shape),
        "X_cat_shape": list(X_cat.shape),
        "X_num_shape": list(X_num.shape),
        "genes": GENES,
        "cat_cols": CAT_COLS,
        "num_cols": NUM_COLS,
        "cardinals": cardinals,
        "train_config": cfg.__dict__,
        "device": str(device),
    }
    with open(os.path.join(args.out_dir, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    # 5-fold CV (stratify by event)
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=cfg.n_splits, shuffle=True, random_state=cfg.seed)

    fold_scores = []
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_gene, event.astype(int)), start=1):
        ci, info = train_one_fold(
            fold=fold,
            device=device,
            X_gene=X_gene,
            X_cat=X_cat,
            X_num=X_num,
            time=time,
            event=event,
            cardinals=cardinals,
            cfg=cfg,
            train_idx=train_idx,
            val_idx=val_idx,
            out_dir=args.out_dir,
        )
        fold_scores.append(ci)
        print(f"[Fold {fold}] best C-index = {ci:.4f} (best_epoch={info['best_epoch']})")

    fold_scores = np.array(fold_scores, dtype=np.float32)
    print("\n==== CV Summary ====")
    print(f"Task: {cfg.task}")
    print(f"C-index mean ± std: {fold_scores.mean():.4f} ± {fold_scores.std():.4f}")
    with open(os.path.join(args.out_dir, "cv_summary.json"), "w", encoding="utf-8") as f:
        json.dump(
            {"task": cfg.task, "fold_cindex": fold_scores.tolist(),
             "mean": float(fold_scores.mean()), "std": float(fold_scores.std())},
            f, indent=2
        )

    if args.export_final:
        final_ci = train_final_and_export(
            device=device,
            X_gene=X_gene,
            X_cat=X_cat,
            X_num=X_num,
            time=time,
            event=event,
            cardinals=cardinals,
            cfg=cfg,
            out_dir=args.out_dir,
        )
        print(f"\n[Final Train] training-set C-index (for monitoring) = {final_ci:.4f}")
        print(f"Embeddings saved to: {os.path.join(args.out_dir, f'final_embeddings_{cfg.task}.npz')}")


if __name__ == "__main__":
    main()
