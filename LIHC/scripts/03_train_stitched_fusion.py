#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
03_train_stitched_fusion.py
===========================================================================
方案 (B)「純拼接 / frozen 單模態預訓練 + 訓 fusion」

把三個**各自單模態訓練好的 encoder**（mut / expr / clin）凍結，
取其 [B,128] embedding，接上原本三模態的 Cross-Attention fusion + Cox risk head，
只訓練 fusion（含 mut_norm）與 risk_head。

關鍵正確性保證
---------------------------------------------------------------------------
1. **Fold 內閉環、無洩漏**：本腳本沿用 ablation_train_unimodal.py 完全相同的
   StratifiedKFold(random_state=seed) 切法 + 同一份資料（three_way_intersect），
   且三個單模態 run 都用 default seed=42 → fold partition 逐位元相同。
   對 fold k，載入的是各 encoder 的 *fold_k* checkpoint（只在 fold-k-train 訓練、
   沒看過 fold-k-test），用 fold-k-train 訓 fusion、在 fold-k-test 評估 → 乾淨。

2. **凍結 encoder = 確定性 embedding**（eval 模式關掉 dropout / gene-noise），
   故每折先用小 batch（避開 sa_gated 的 fused-MHA int32 illegal-access）把三組
   embedding 算好快取一次，再在快取上 full-batch 訓 fusion。與 on-the-fly 數學等價。

3. **encoder config 已用 strict-load 驗證對得上**：
     mut  : sa_gated, mut_hidden=64, agg_proj_dim=64, agg_n_heads=4, agg_out_layernorm=True
     expr : weighted_mean, expr_hidden=128, n_heads=4, uncovered_hidden=64
     clin : clin_hidden=64, cat_emb_dim=8
   （min_mut_genes=15, gmt=c5.all.v2026.1 → 1828 pathways）

用法範例
---------------------------------------------------------------------------
    PY=python
    $PY LIHC/scripts/03_train_stitched_fusion.py \
        --data        LIHC/data/LIHC_mutation_clinical_1000genes.csv \
        --expression  LIHC/data/TCGA-LIHC_filtered_1000genes_intersection.csv \
        --npz         LIHC/data/gene_embeddings_1000genes.npz \
        --gmt         pathway_db/msigdb/c5.all.v2026.1.Hs.symbols.gmt \
        --experiment  stitched_B_do0ln_c5all \
        --results_dir LIHC/results/stitched_B_do0ln_c5all \
        --gpu 2

    # 評估（沿用既有 04）
    $PY LIHC/scripts/04_evaluate_results.py \
        --results_dir LIHC/results/stitched_B_do0ln_c5all \
        --experiment  stitched_B_do0ln_c5all_stitched --bootstrap 1000
"""
import os
import sys
import json
import argparse
import importlib.util
import warnings

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

# ── 重用單模態腳本的資料工具 / encoder 包裝 / loss / metric ──────────────
import ablation_train_unimodal as U  # noqa: E402

# ── 從 cross-attn fusion 腳本載入 TrimodalCrossAttnFusion（檔名以數字開頭，用 importlib）──
_fusion_path = os.path.join(_HERE, "03_train_cross_attn_fusion.py")
_spec = importlib.util.spec_from_file_location("cross_attn_fusion_mod", _fusion_path)
_caf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_caf)
TrimodalCrossAttnFusion = _caf.TrimodalCrossAttnFusion
TrimodalSymmetricAttnFusion = _caf.TrimodalSymmetricAttnFusion


# ===========================================================================
# Stitched fusion head（只有這部分會被訓練）
# ===========================================================================
class StitchedFusionModel(nn.Module):
    """凍結 encoder 之後的整合部分：mut_norm + Attn fusion + risk head。

    fusion_mode:
      'expr_query'（預設）：與 TrimodalCoxModel 對齊（Q=expr, K/V=[mut, clin]），
                            risk head 吃單一 [B, D]。
      'symmetric'        ：對稱 self-attn（三模態輪流當 Q），concat → risk head
                            吃 [B, 3D]。與 03_train_cross_attn_fusion.py 同一套實作。
    """

    def __init__(self, fusion_dim: int = 128, fusion_heads: int = 4,
                 dropout: float = 0.35, fusion_mode: str = 'expr_query'):
        super().__init__()
        self.fusion_mode = fusion_mode
        self.mut_norm = nn.LayerNorm(fusion_dim)
        if fusion_mode == 'symmetric':
            self.fusion = TrimodalSymmetricAttnFusion(
                fusion_dim=fusion_dim, n_heads=fusion_heads, dropout=dropout)
            risk_in = self.fusion.out_dim          # 3 * fusion_dim（concat 三模態）
        elif fusion_mode == 'expr_query':
            self.fusion = TrimodalCrossAttnFusion(
                fusion_dim=fusion_dim, n_heads=fusion_heads, dropout=dropout)
            risk_in = fusion_dim
        else:
            raise ValueError(
                f"未知 fusion_mode='{fusion_mode}'（可用：expr_query / symmetric）")
        self.risk_head = nn.Sequential(
            nn.Linear(risk_in, fusion_dim // 2),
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

    def forward(self, z_mut, z_expr, z_clin):
        z_mut = self.mut_norm(z_mut)
        z_fused, attn_stats = self.fusion(z_mut, z_expr, z_clin)
        risk = self.risk_head(z_fused).squeeze(-1)
        return risk, attn_stats


# ===========================================================================
# 載入單模態 encoder（strict）+ 凍結
# ===========================================================================
def load_frozen_encoder(modality, ckpt_path, *, emb_dim, masks, cat_cardinals,
                        device, enc_cfg):
    """建 UnimodalCoxModel → strict load → 取 .encoder → 凍結 + eval。"""
    model = U.UnimodalCoxModel(
        modality=modality, output_dim=enc_cfg['fusion_dim'],
        masks=masks, emb_dim=emb_dim, cat_cardinals=cat_cardinals,
        dropout=enc_cfg['dropout'], n_heads=enc_cfg['n_heads'],
        hidden_dim=enc_cfg['hidden_dim'],
        gene_proj_hidden=enc_cfg.get('gene_proj_hidden', 256),
        uncovered_hidden=enc_cfg.get('uncovered_hidden', 64),
        normalize_pathway=enc_cfg.get('normalize_pathway', True),
        mut_aggregation=enc_cfg.get('mut_aggregation', 'weighted_mean'),
        agg_proj_dim=enc_cfg.get('agg_proj_dim', None),
        agg_n_heads=enc_cfg.get('agg_n_heads', 4),
        agg_pool_layernorm=enc_cfg.get('agg_pool_layernorm', False),
    )
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    res = model.load_state_dict(sd, strict=True)  # 任何 key 不符會直接報錯
    assert not res.missing_keys and not res.unexpected_keys
    enc = model.encoder.to(device)
    for p in enc.parameters():
        p.requires_grad_(False)
    enc.eval()
    return enc


@torch.no_grad()
def encode_in_batches(modality, encoder, arrays, device, bs=4):
    """凍結 encoder 上小批 inference → 快取 [N,128]（避開 sa_gated fused-MHA 問題）。"""
    N = arrays["n"]
    zs = []
    for i in range(0, N, bs):
        sl = slice(i, min(i + bs, N))
        if modality == "mut":
            x = torch.tensor(arrays["gene"][sl], dtype=torch.float32, device=device)
            z = encoder(x)[0]
        elif modality == "expr":
            x = torch.tensor(arrays["expr"][sl], dtype=torch.float32, device=device)
            z = encoder(x)[0]
        elif modality == "clin":
            cat = torch.tensor(arrays["cat"][sl], dtype=torch.long, device=device)
            num = torch.tensor(arrays["num"][sl], dtype=torch.float32, device=device)
            z = encoder(cat, num)
        zs.append(z.detach())
    return torch.cat(zs, dim=0)


# ===========================================================================
# 單折訓練（只訓 fusion，embedding 已快取）
# ===========================================================================
def train_fold_stitched(fold, z_tr, z_va, y_tr, y_va, config):
    device = config["device"]
    model = StitchedFusionModel(
        fusion_dim=config["fusion_dim"], fusion_heads=config["fusion_heads"],
        dropout=config["dropout"],
        fusion_mode=config.get("fusion_mode", "expr_query")).to(device)

    if fold == 1:
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  [stitched] 可訓練參數（fusion+head）: {n_params:,}")

    # attention 權重用 2× weight decay（對齊 baseline 防 collapse）
    # symmetric 的 fusion MHA 命名為 fusion.attn.*（不含 self_attn/cross_attn 字樣），
    # 以 ".attn." 補抓，讓兩種 fusion_mode 的 attention 權重待遇一致。
    attn_ids = {id(p) for n, p in model.named_parameters() if "self_attn" in n
                or "cross_attn" in n or ".attn." in n}
    attn_params = [p for p in model.parameters() if id(p) in attn_ids]
    other_params = [p for p in model.parameters() if id(p) not in attn_ids]
    optimizer = torch.optim.AdamW([
        {"params": other_params, "weight_decay": config["weight_decay"]},
        {"params": attn_params, "weight_decay": config["weight_decay"] * 2.0},
    ], lr=config["lr"])

    if config["lr_schedule"] == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=config["cosine_t0"], T_mult=1)
    else:
        scheduler = None

    t_tr, e_tr = y_tr["time"], y_tr["event"]
    t_va, e_va = y_va["time"], y_va["event"]

    best_ci, best_epoch, best_state, best_gate = -1.0, 0, None, {}
    bad = 0
    hist = {"train_losses": [], "val_losses": [],
            "train_cindexes": [], "val_cindexes": []}

    for epoch in range(1, config["epochs"] + 1):
        model.train()
        optimizer.zero_grad()
        risk, _ = model(z_tr["mut"], z_tr["expr"], z_tr["clin"])
        loss = U.cox_ph_loss(risk, t_tr, e_tr)
        if config["risk_l2"] > 0:
            loss = loss + config["risk_l2"] * risk.pow(2).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        tr_ci = U.compute_cindex(risk.detach(), t_tr, e_tr)

        model.eval()
        with torch.no_grad():
            v_risk, v_gate = model(z_va["mut"], z_va["expr"], z_va["clin"])
            v_loss = U.cox_ph_loss(v_risk, t_va, e_va).item()
            v_ci = U.compute_cindex(v_risk, t_va, e_va)

        hist["train_losses"].append(float(loss.item()))
        hist["val_losses"].append(float(v_loss))
        hist["train_cindexes"].append(float(tr_ci))
        hist["val_cindexes"].append(float(v_ci))

        if v_ci > best_ci:
            best_ci, best_epoch = v_ci, epoch
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            best_gate = v_gate
            bad = 0
        else:
            bad += 1
            if bad >= config["patience"]:
                print(f"    early stop @epoch {epoch} (best {best_ci:.4f}@{best_epoch})")
                break

    if best_state is not None and config.get("save_dir"):
        os.makedirs(config["save_dir"], exist_ok=True)
        torch.save(best_state, os.path.join(
            config["save_dir"], f"{config['exp_name']}_fold{fold}.pt"))

    print(f"  Fold {fold} best val C-index: {best_ci:.4f} (epoch {best_epoch})")
    return {
        "fold": fold,
        "best_c_index": float(best_ci),
        "best_epoch": int(best_epoch),
        "num_train": int(t_tr.shape[0]),
        "num_val": int(t_va.shape[0]),
        "history": hist,
        "gate_stats": {
            "attn_mut": float(best_gate.get("attn_mut", 0.0)),
            "attn_mut_std": float(best_gate.get("attn_mut_std", 0.0)),
            "attn_expr": float(best_gate.get("attn_expr", 0.0)),
            "attn_expr_std": float(best_gate.get("attn_expr_std", 0.0)),
            "attn_clin": float(best_gate.get("attn_clin", 0.0)),
            "attn_clin_std": float(best_gate.get("attn_clin_std", 0.0)),
        },
    }


# ===========================================================================
# Main
# ===========================================================================
def main():
    warnings.filterwarnings("ignore")
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    # 資料
    p.add_argument("--data", default="LIHC/data/LIHC_mutation_clinical_1000genes.csv")
    p.add_argument("--expression",
                   default="LIHC/data/TCGA-LIHC_filtered_1000genes_intersection.csv")
    p.add_argument("--npz", default="LIHC/data/gene_embeddings_1000genes.npz")
    p.add_argument("--gmt", default="pathway_db/msigdb/c5.all.v2026.1.Hs.symbols.gmt")
    p.add_argument("--min_mut_genes", type=int, default=15)

    # 單模態 checkpoint 模板（{fold} 會被替換成 1..folds）
    p.add_argument("--mut_ckpt_tmpl", default=(
        "LIHC/results/sa_gated_dropout_tuning/do0.0_ln/models/"
        "sa_gated_do0.0_ln_unimodal_mut_mut_fold{fold}.pt"))
    p.add_argument("--expr_ckpt_tmpl", default=(
        "LIHC/results/c5all_cos_v14/ablation/models/"
        "c5all_cos_v14_unimodal_expr_expr_fold{fold}.pt"))
    p.add_argument("--clin_ckpt_tmpl", default=(
        "LIHC/results/c5all_cos_v14/ablation/models/"
        "c5all_cos_v14_unimodal_clin_clin_fold{fold}.pt"))

    # encoder config（已用 strict-load 驗證；通常不用改）
    p.add_argument("--mut_aggregation", default="sa_gated")
    p.add_argument("--mut_hidden", type=int, default=64)
    p.add_argument("--agg_proj_dim", type=int, default=64)
    p.add_argument("--agg_n_heads", type=int, default=4)
    p.add_argument("--mut_agg_out_layernorm", action="store_true", default=True)
    p.add_argument("--expr_hidden", type=int, default=128)
    p.add_argument("--clin_hidden", type=int, default=64)
    p.add_argument("--enc_n_heads", type=int, default=4)
    p.add_argument("--uncovered_hidden", type=int, default=64)
    p.add_argument("--gene_proj_hidden", type=int, default=256)

    # fusion 訓練超參（對齊 cross_attn_expr_query_h4 baseline）
    p.add_argument("--fusion_dim", type=int, default=128)
    p.add_argument("--fusion_heads", type=int, default=4)
    p.add_argument("--fusion_mode", default="expr_query",
                   choices=["expr_query", "symmetric"],
                   help="expr_query=非對稱(Q=expr,K/V=mut+clin,預設)；"
                        "symmetric=對稱 self-attn(三模態輪流當 Q,concat→risk head)")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--lr", type=float, default=1.0e-4)
    p.add_argument("--dropout", type=float, default=0.35)
    p.add_argument("--weight_decay", type=float, default=0.08)
    p.add_argument("--patience", type=int, default=45)
    p.add_argument("--grad_clip", type=float, default=0.4)
    p.add_argument("--lr_schedule", default="cosine", choices=["cosine", "none"])
    p.add_argument("--cosine_t0", type=int, default=50)
    p.add_argument("--risk_l2", type=float, default=0.005)

    # 其它
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--encoder_batch", type=int, default=4,
                   help="凍結 encoder inference 的 batch（sa_gated 建議 4）")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--experiment", required=True)
    p.add_argument("--results_dir", required=True)
    args = p.parse_args()

    device = (torch.device(f"cuda:{args.gpu}")
              if torch.cuda.is_available() and args.gpu >= 0 else torch.device("cpu"))
    results_dir = (os.path.join(_HERE, "..", "..", args.results_dir)
                   if not os.path.isabs(args.results_dir) else args.results_dir)
    exp_name = f"{args.experiment}_stitched"

    def abspath(rel):
        return os.path.join(_HERE, "..", "..", rel) if not os.path.isabs(rel) else rel

    _fmode_desc = ("Q=expr,K/V=mut+clin (非對稱)" if args.fusion_mode == "expr_query"
                   else "symmetric self-attn (三模態輪流當 Q,concat→risk head)")
    print("=" * 70)
    print(f"  Stitched fusion (frozen encoders + train fusion)  |  {exp_name}")
    print(f"  fusion_mode={args.fusion_mode} — {_fmode_desc}")
    print(f"  device={device}  seed={args.seed}  folds={args.folds}")
    print("=" * 70)

    # ── 載入資料（與 ablation_train_unimodal 完全一致）────────────────
    import pandas as pd
    df = pd.read_csv(abspath(args.data))
    df = U.three_way_intersect(df, abspath(args.expression))
    pids = df["Patient ID"].astype(str).tolist()
    event_times = df["OS_time"].values.astype(np.float32)
    event_flags = df["OS_event"].values.astype(np.float32)

    mappings, cat_cardinals = U.build_cat_mappings(df, U.CAT_COLS)
    cat_arr = U.encode_categorical(df, mappings, U.CAT_COLS)
    num_arr = df[U.NUM_COLS].fillna(0).values.astype(np.float32)
    gene_arr, emb_dim = U.load_embeddings_from_npz(abspath(args.npz), pids)
    expr_arr, expr_genes = U.load_expression(abspath(args.expression), pids)

    masks, _ = U.build_pathway_masks(
        abspath(args.gmt), U.GENE_LIST, expr_genes, min_mut_genes=args.min_mut_genes)
    print(f"  n_pathways={masks['n_pathways']}  emb_dim={emb_dim}")

    enc_cfg = {
        "mut": dict(fusion_dim=args.fusion_dim, dropout=0.0, n_heads=args.enc_n_heads,
                    hidden_dim=args.mut_hidden, gene_proj_hidden=args.gene_proj_hidden,
                    uncovered_hidden=args.uncovered_hidden, normalize_pathway=True,
                    mut_aggregation=args.mut_aggregation, agg_proj_dim=args.agg_proj_dim,
                    agg_n_heads=args.agg_n_heads,
                    agg_pool_layernorm=args.mut_agg_out_layernorm),
        "expr": dict(fusion_dim=args.fusion_dim, dropout=0.45, n_heads=args.enc_n_heads,
                     hidden_dim=args.expr_hidden, uncovered_hidden=args.uncovered_hidden,
                     normalize_pathway=True),
        "clin": dict(fusion_dim=args.fusion_dim, dropout=0.45, n_heads=args.enc_n_heads,
                     hidden_dim=args.clin_hidden),
    }

    # ── Fold split（與單模態同 seed → 同 partition → fold 內閉環）──────
    strat = (event_flags * 2 + (event_times > np.median(event_times))).astype(int)
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    folds = list(skf.split(np.zeros(len(df)), strat))

    train_cfg = dict(
        device=device, fusion_dim=args.fusion_dim, fusion_heads=args.fusion_heads,
        dropout=args.dropout, lr=args.lr, weight_decay=args.weight_decay,
        epochs=args.epochs, patience=args.patience, grad_clip=args.grad_clip,
        lr_schedule=args.lr_schedule, cosine_t0=args.cosine_t0,
        risk_l2=args.risk_l2, n_folds=args.folds, exp_name=exp_name,
        fusion_mode=args.fusion_mode,
        save_dir=os.path.join(results_dir, "models"))

    fold_results = []
    for fold, (tr_idx, va_idx) in enumerate(folds, 1):
        U.set_seed(args.seed + fold)
        print(f"\n{'='*70}\nFold {fold}/{args.folds}  train={len(tr_idx)} val={len(va_idx)}")

        # 前處理：完全複製 ablation_train_unimodal.py 的 fold-wise 流程
        tr_expr_raw, va_expr_raw = expr_arr[tr_idx], expr_arr[va_idx]
        col_mean = np.nanmean(tr_expr_raw, axis=0)
        col_mean = np.where(np.isnan(col_mean), 0.0, col_mean)
        tr_expr_raw = np.where(np.isnan(tr_expr_raw), col_mean, tr_expr_raw)
        va_expr_raw = np.where(np.isnan(va_expr_raw), col_mean, va_expr_raw)
        tr_expr = U.foldwise_standardize(tr_expr_raw, tr_expr_raw)
        va_expr = U.foldwise_standardize(tr_expr_raw, va_expr_raw)
        tr_num = U.foldwise_standardize(num_arr[tr_idx], num_arr[tr_idx])
        va_num = U.foldwise_standardize(num_arr[tr_idx], num_arr[va_idx])

        # 載入 + 凍結三個 fold-k encoder
        encs = {}
        for mod, tmpl in [("mut", args.mut_ckpt_tmpl), ("expr", args.expr_ckpt_tmpl),
                          ("clin", args.clin_ckpt_tmpl)]:
            ckpt = abspath(tmpl.format(fold=fold))
            if not os.path.exists(ckpt):
                raise FileNotFoundError(f"[{mod}] fold {fold} checkpoint 不存在: {ckpt}")
            encs[mod] = load_frozen_encoder(
                mod, ckpt, emb_dim=emb_dim, masks=masks, cat_cardinals=cat_cardinals,
                device=device, enc_cfg=enc_cfg[mod])

        # 快取 embedding（小批 inference）
        tr_arr = dict(n=len(tr_idx), gene=gene_arr[tr_idx], expr=tr_expr,
                      cat=cat_arr[tr_idx], num=tr_num)
        va_arr = dict(n=len(va_idx), gene=gene_arr[va_idx], expr=va_expr,
                      cat=cat_arr[va_idx], num=va_num)
        z_tr = {m: encode_in_batches(m, encs[m], tr_arr, device, args.encoder_batch)
                for m in ("mut", "expr", "clin")}
        z_va = {m: encode_in_batches(m, encs[m], va_arr, device, args.encoder_batch)
                for m in ("mut", "expr", "clin")}
        # encoder 用完即釋放顯存
        del encs
        torch.cuda.empty_cache() if device.type == "cuda" else None

        y_tr = dict(time=torch.tensor(event_times[tr_idx], device=device),
                    event=torch.tensor(event_flags[tr_idx], device=device))
        y_va = dict(time=torch.tensor(event_times[va_idx], device=device),
                    event=torch.tensor(event_flags[va_idx], device=device))

        res = train_fold_stitched(fold, z_tr, z_va, y_tr, y_va, train_cfg)
        fold_results.append(res)

    bests = [r["best_c_index"] for r in fold_results]
    # avg gate（跨折平均，給 04_evaluate 的 gate 圖）
    avg = lambda k: float(np.mean([r["gate_stats"][k] for r in fold_results]))
    save_obj = {
        "experiment": exp_name,
        "modality": "trimodal-stitched",
        "fusion_type": ("symmetric-attn-frozen-encoders"
                        if args.fusion_mode == "symmetric"
                        else "crossattn-frozen-encoders"),
        "fusion_mode": args.fusion_mode,
        "mut_aggregation": args.mut_aggregation,
        "n_pathways": masks["n_pathways"],
        "fold_results": fold_results,
        "summary": {
            "mean_c_index": float(np.mean(bests)),
            "std_c_index": float(np.std(bests)),
            "avg_attn_mut": avg("attn_mut"),
            "avg_attn_expr": avg("attn_expr"),
            "avg_attn_clin": avg("attn_clin"),
        },
    }
    os.makedirs(os.path.join(results_dir, "logs"), exist_ok=True)
    log_path = os.path.join(results_dir, "logs", f"{exp_name}_results.json")
    with open(log_path, "w") as f:
        json.dump(save_obj, f, indent=2, default=str)

    print("\n" + "=" * 70)
    print("  === STITCHED FUSION (B) SUMMARY ===")
    for r in fold_results:
        print(f"    Fold {r['fold']}: {r['best_c_index']:.4f} (epoch {r['best_epoch']})")
    print(f"  Mean C-index: {np.mean(bests):.4f} +- {np.std(bests):.4f}")
    print(f"  baseline 對照: cross_attn_expr_query_h4 = 0.7337 (端到端)")
    print(f"  Results saved: {log_path}")


if __name__ == "__main__":
    main()
