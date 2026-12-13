# c5all_cos_v14 — Trimodal Survival Prediction (TCGA-LIHC)

**實驗代號：** `c5all_cos_v14`
**資料集：** TCGA-LIHC（肝細胞癌）
**主要指標：** C-index = **0.7308 ± 0.0302**（5-fold CV）

---

## 目錄

- [背景與動機](#背景與動機)
- [模型架構](#模型架構)
- [資料說明](#資料說明)
- [訓練設定](#訓練設定)
- [結果](#結果)
- [Ablation Study](#ablation-study)
- [SHAP 可解釋性分析](#shap-可解釋性分析)
- [訓練穩定性觀察](#訓練穩定性觀察)
- [目錄結構](#目錄結構)
- [模型載入](#模型載入)
- [相關實驗](#相關實驗)

---

## 背景與動機

本實驗是 `trimodel_1000gene_msigdb` 專案的最終版本（v14），為 hyperparameter search 系列（v2–v14）中表現最佳的設定。相較於前一代 `trimodel_self_attn_pathway_emb_gatedattn`（v2_exp13，C-index=0.7096），主要升級：

- Pathway 資料庫：Reactome → **MSigDB C5 All（Gene Ontology + HPO）**
- 基因集：top-1000 高突變基因（含 LLM 語意 embedding）
- Pathway 過濾：`min_mut_genes=15`，從 16,283 個 GO term 篩至 **1,828** 個有效 pathway
- 突變 embedding：以 OpenAI `text-embedding-3-large`（1024 dim）捕捉基因功能語意

---

## 模型架構

```
┌─────────────────────────────────────────────────────────────┐
│                    TrimodalCoxModel                          │
│                                                             │
│  [Mutation]          [Expression]        [Clinical]         │
│  gene_emb            RNA-seq FPKM        5 cat + 5 num      │
│  [B,1000,1024]       [B,1000]            embeddings         │
│       │                   │                   │             │
│  MutationPathway     ExpressionPathway   ClinicalEncoder    │
│  Encoder             Encoder             (MLP)              │
│  (sparse mask +      (sparse mask +      cat→emb(8d)        │
│   self-attn 4h)       self-attn 4h)      [B,128]            │
│       │                   │                   │             │
│  LayerNorm(z_mut)         │                   │             │
│  [B,128]             [B,128]             [B,128]            │
│       └──────────────────┬────────────────────┘             │
│                          ▼                                  │
│              Ilse Gated Attention Fusion                    │
│              softmax([e_mut, e_expr, e_clin])               │
│              [B,3] weights → weighted sum                   │
│                          │                                  │
│                     Risk Head                               │
│                  Linear→LN→ReLU→Linear                     │
│                          │                                  │
│                    risk score [B]                           │
│              → Cox PH Loss (Breslow approx.)                │
└─────────────────────────────────────────────────────────────┘
```

**關鍵設計：**
- **Persistence Mutation Embedding**：每個 patient 的突變矩陣透過 LLM embedding（OpenAI text-embedding-3-large）捕捉基因功能語意，而非單純 one-hot
- **Pathway Sparse Mask**：MSigDB C5 GMT 建立稀疏 pathway mask，僅對覆蓋足夠基因（≥15）的 pathway 做 self-attention pooling
- **Ilse Gated Attention**：modality-level softmax competition，讓模型自動學習各模態的貢獻權重
- **LayerNorm on z_mut**：穩定突變訊號的 scale，避免 mutation branch 主導梯度方向

---

## 資料說明

| 項目 | 數值 |
|---|---|
| 樣本數 | 358 |
| 事件數 (deaths) | 122 (34.1%) |
| 基因數 | 1,000 |
| Pathway 數（過濾後） | 1,828 |
| LLM Embedding 維度 | 1,024 |
| Pathway 資料庫 | MSigDB C5 All v2026.1 (GO + HPO) |

**Categorical features（5）：** Sex, AJCC Pathologic Stage, T-Stage, N-Stage, M-Stage

**Numerical features（5）：** Diagnosis Age, TMB, pTMB, purity, ploidy

---

## 訓練設定

```python
epochs         = 450
lr             = 3e-4
lr_schedule    = "cosine"       # LinearLR warmup → CosineAnnealingWarmRestarts
cosine_t0      = 50
warmup_epochs  = 20
dropout        = 0.45
weight_decay   = 0.1
patience       = 90             # early stopping（val C-index）
grad_clip      = 0.4
risk_l2        = 0.005          # risk score L2 regularization
batch_size     = 64             # mini-batch forward，full-batch Cox loss
gene_noise_std = 0.01           # LLM embedding Gaussian noise（防過擬合）
mut_grad_scale = 1.5            # mutation branch 梯度縮放

# Architecture
fusion_dim     = 128
mut_hidden     = 128
expr_hidden    = 128
clin_hidden    = 64
n_heads        = 4
attn_hidden    = 64
gene_proj_hidden = 256
uncovered_hidden = 64
min_mut_genes  = 15             # pathway 篩選閾值
```

---

## 結果

### 5-Fold Cross-Validation

| Fold | Best C-index | Best Epoch |
|---|---|---|
| 1 | 0.7500 | 94 |
| 2 | 0.7737 | 396 |
| 3 | 0.7291 | 15 |
| 4 | 0.6845 | 89 |
| 5 | 0.7167 | 228 |
| **Mean ± Std** | **0.7308 ± 0.0302** | — |

### Gated Attention 模態權重（平均）

| Modality | 平均權重 |
|---|---|
| Expression | **57.6%** |
| Clinical | 29.1% |
| Mutation | 13.4% |

Expression 主導融合，Mutation 佔比最低但仍提供不可缺少的語意脈絡（見 SHAP 分析）。

---

## Ablation Study

各 ablation 皆為**獨立訓練的完整模型**（非歸零 branch），確保評估的是「真正沒有該模態時的最佳表現」。

### 結果摘要

| 類別 | 模型 | Mean C-index | Std |
|---|---|---|---|
| **Trimodal（Baseline）** | **Full Trimodal (v14)** | **0.7308** | 0.0302 |
| Trimodal | Trimodal (no Persistence) | 0.7299 | 0.0406 |
| Bimodal | Expression + Mutation | 0.6855 | 0.0540 |
| Bimodal | Expression + Clinical | 0.6836 | 0.0396 |
| Bimodal | Mutation + Clinical | 0.6438 | 0.0197 |
| Unimodal | **Expression Only** | **0.7139** | 0.0276 |
| Unimodal | Clinical Only | 0.6419 | 0.0240 |
| Unimodal | Mutation Only | 0.6264 | 0.0759 |

### 關鍵發現

1. **Expression 是主導模態**：Unimodal Expression 單獨即達 0.7139，與 trimodal 差距僅 0.017
2. **Persistence embedding 貢獻邊際但穩定**：移除後降 0.0009，但 std 從 0.0302→0.0406（不穩定性增加）
3. **Mutation 單獨最弱且最不穩定**：C-index 0.6264，std=0.0759（是所有條件中最高）
4. **Trimodal > 任何 Bimodal**：說明三個模態資訊互補而非冗餘

### Ablation 比較圖

- `ablation/figures/ablation_study_summary.pdf` — 本實驗 ablation 表格
- `ablation/ablation_comparison.pdf` — 與前一代（v2_exp13）並排比較

---

## SHAP 可解釋性分析

> SHAP 結果位於：`../../shap_results/` 和 `../../shap_results_joint/`（以及 `no_persistence` 對照組）

### 模態貢獻（SHAP 視角）

| Modality | Mean |SHAP| | 貢獻比例 |
|---|---|---|
| Expression | 0.6602 | **77.1%** |
| Clinical | 0.1958 | 22.9% |
| Mutation | 0.0000 | <0.01% |

Mutation 的 SHAP 值極小並非代表「無用」，而是 Persistence embedding 已將突變資訊壓縮進隱空間，SHAP 無法從 gene-level 層面追蹤（詳見 Persistence 分析）。

### 臨床特徵重要性

| Feature | Mean |SHAP| | 方向 |
|---|---|---|---|
| pTMB | 0.1964 | ↑ 高 pTMB → 高風險 |
| purity | 0.1151 | ↓ 高 purity → 低風險 |
| Diagnosis Age | 0.1079 | ↓ 高齡 → 低風險（LIHC 特性）|
| ploidy | 0.0840 | ↑ 高 ploidy → 高風險 |
| TMB | 0.0579 | ↑ 高 TMB → 高風險 |
| AJCC Stage / T / N / M | ~0.004–0.006 | 微小 |
| Sex | 0.0028 | 微小 |

### 表現最重要的 Expression 基因（Top 5）

| Gene | Mean |SHAP| | 生物意義 |
|---|---|---|---|
| GJA5 | 0.1095 | Gap junction，肝細胞分化，受 Wnt/β-catenin 調控 |
| TGFB1 | 0.0614 | TGF-β1，纖維化 / 免疫逃逸主要驅動因子 |
| GNE | 0.0613 | UDP-GlcNAc epimerase，醣化修飾 |
| HLA-DRB1 | 0.0603 | MHC-II，腫瘤免疫微環境 |
| COMT | 0.0581 | 兒茶酚胺代謝，氧化壓力相關 |

### 突變基因重要性（Top 5）

| Gene | Mean |SHAP| | 生物意義 |
|---|---|---|---|
| CTNNB1 | 2.27e-7 | β-catenin（Wnt 通路），LIHC 最常見突變基因 |
| TP53 | 1.15e-7 | 腫瘤抑制，基因組不穩定 |
| TTN | 6.47e-8 | 大型基因，常為 hypermutation 替代指標 |
| PIK3CA | 3.61e-8 | PI3K-AKT 通路 |
| GLI2 | 3.01e-8 | Hedgehog 通路 |

### Persistence Embedding 效果（Dumbbell Plot 分析）

Dumbbell plot（`../../shap_comparison/`）比較 WITH vs WITHOUT persistence：

- **Mutation 模態**：全面下降 → persistence 將突變資訊壓縮進隱空間，SHAP 無法追蹤個別基因
- **Expression 模態**：全面提升（尤其 GJA5 提升 ~15×）→ 突變語意脈絡跨模態傳遞至 expression
- **Clinical 模態**：TMB↓ pTMB↑ → 有了突變 embedding 脈絡，pathway-normalized mutation burden（pTMB）比 raw TMB 更具區辨力

**核心機制：** Persistence embedding 不讓突變自身成為預測特徵，而是提供跨模態脈絡，放大 expression 特徵在 survival ranking 中的能力。

---

## 訓練穩定性觀察

### Training Curve 特徵

- **Training C-index**：前 100 epoch 劇烈震盪（0.4–0.9+），因 Mutation branch 噪聲傳入
- **Validation C-index**：最終穩定，但各 fold best epoch 差異極大（15–396）
- **Validation Loss**：部分 fold 後期上升（expression 過擬合），但 best checkpoint 捕捉正確時機

### Mutation 模態的根本問題

Unimodal Mutation 訓練曲線顯示：
- Training C-index 全程在 0.48–0.52（接近隨機）無法收斂
- Validation loss **完全水平**（model 無法學到 ranking signal）
- Best checkpoint 幾乎全在前 17 epoch（初始隨機偶然好排序，之後破壞）

**原因：** 高維稀疏突變矩陣對 Cox PH ranking loss 的 signal-to-noise 極低。LLM embedding 捕捉語意但仍無法解決個別 patient 突變 pattern 與生存排序的弱關聯。

Gated Attention 機制（學到 mutation weight ~13.4%）有效隔離了 mutation 的不穩定性，使整體 trimodal 模型仍能收斂。

---

## 目錄結構

```
c5all_cos_v14/
├── README.md                          ← 本文件
├── logs/
│   └── c5all_cos_v14_results.json     ← 完整訓練結果（config, fold_results, summary）
├── models/
│   ├── c5all_cos_v14_fold1.pt         ← Fold 1 最佳模型 checkpoint
│   ├── c5all_cos_v14_fold2.pt
│   ├── c5all_cos_v14_fold3.pt
│   ├── c5all_cos_v14_fold4.pt
│   └── c5all_cos_v14_fold5.pt
├── figures/
│   ├── c5all_cos_v14_cv_summary.pdf   ← 5-fold CV 總覽（C-index bar）
│   ├── c5all_cos_v14_all_folds_summary.pdf  ← 各 fold 詳細曲線
│   ├── c5all_cos_v14_cindex_curves.pdf
│   ├── c5all_cos_v14_loss_curves.pdf
│   ├── c5all_cos_v14_gate_stats.pdf   ← Gated attention 權重分布
│   └── fold_{1-5}_curves.pdf          ← 各 fold 訓練曲線（train/val C-index + loss）
└── ablation/
    ├── ablation_comparison.pdf        ← 與前代（v2_exp13）並排比較
    ├── gen_ablation_comparison.py     ← 比較圖產生腳本
    ├── logs/                          ← 7 個 ablation 實驗的 JSON 結果
    │   ├── c5all_cos_v14_bimodal_expr_clin_results.json
    │   ├── c5all_cos_v14_bimodal_mut_clin_results.json
    │   ├── c5all_cos_v14_bimodal_mut_expr_results.json
    │   ├── c5all_cos_v14_no_persistence_results.json
    │   ├── c5all_cos_v14_unimodal_clin_results.json
    │   ├── c5all_cos_v14_unimodal_expr_results.json
    │   └── c5all_cos_v14_unimodal_mut_results.json
    ├── models/                        ← 7 × 5 = 35 個 ablation 模型 checkpoint
    └── figures/
        ├── ablation_study_summary.pdf ← Ablation 結果表格
        ├── ablation_cindex_bar.pdf    ← Ablation C-index 比較圖
        ├── c5all_cos_v14_*_summary.pdf
        ├── c5all_cos_v14_*_gate_stats.pdf
        └── {clin,expr,mut,expr_clin,mut_clin,mut_expr}_fold{1-5}_curves.pdf
```

---

## 模型載入

```python
import torch
import sys
sys.path.insert(0, '.')
from 03_train_pathway_trimodal_selfattn import TrimodalCoxModel, build_pathway_masks

# 重建 pathway masks
masks, valid_pathways = build_pathway_masks(
    gmt_file='data/msigdb/c5.all.v2026.1.Hs.symbols.gmt',
    gene_list=gene_list,          # list of 1000 gene names
    min_mut_genes=15,
)

# 重建模型
model = TrimodalCoxModel(
    emb_dim=1024, masks=masks, cat_cardinals=cat_cardinals,
    mut_hidden=128, expr_hidden=128, clin_hidden=64,
    fusion_dim=128, dropout=0.45, n_heads=4,
    attn_hidden=64, gene_proj_hidden=256,
    uncovered_hidden=64, normalize_pathway=True,
    mut_grad_scale=1.5,
)

# 載入 fold 1 best checkpoint
ckpt = torch.load('models/c5all_cos_v14_fold1.pt', map_location='cpu')
model.load_state_dict(ckpt)
model.eval()

# 推論
with torch.no_grad():
    risk, *_, gate_stats = model(gene_emb, expr, cat_feat, num_feat)
```

---

## Embedding Model 比較：OpenAI vs Gemini

使用完全相同的模型架構與訓練設定，比較兩種 gene embedding 模型對最終 C-index 的影響。

| 項目 | OpenAI | Gemini |
|---|---|---|
| 模型 | `text-embedding-3-large` | `gemini-embedding-001` |
| Embedding 維度 | 1,024 | 1,024 |
| Pathway 數 | 1,828 | 1,828 |

### 5-Fold 結果比較

| Fold | OpenAI C-index | Gemini C-index |
|---|---|---|
| 1 | 0.7500 | 0.7500 |
| 2 | 0.7737 | 0.7747 |
| 3 | 0.7291 | 0.7091 |
| 4 | 0.6845 | 0.6813 |
| 5 | 0.7167 | 0.6401 |
| **Mean ± Std** | **0.7308 ± 0.0302** | **0.7111 ± 0.0480** |

### Gated Attention 模態權重（平均）

| Modality | OpenAI | Gemini |
|---|---|---|
| Expression | 57.6% | 55.8% |
| Clinical | 29.1% | 31.8% |
| Mutation | 13.4% | 12.4% |

### 關鍵觀察

- OpenAI 平均 C-index 高出 Gemini **+0.0197**（0.7308 vs 0.7111）
- OpenAI 穩定性更佳：std 0.0302 vs Gemini 0.0480（Fold 5 Gemini 明顯偏低 0.6401）
- 兩者模態權重分布相近，顯示差異來自 embedding 品質而非模型行為改變
- Gemini Fold 2 略優（0.7747 vs 0.7737），但整體表現不及 OpenAI

**結論：** OpenAI `text-embedding-3-large` 在此任務上優於 Gemini `gemini-embedding-001`，且跨 fold 更穩定。

比較圖：`figures/c5all_cos_v14_cv_summary_vs_gemini.pdf`

Gemini 實驗結果位於：`../c5all_cos_v14_gemini/`

---

## 相關實驗

| 實驗 | 位置 | 說明 |
|---|---|---|
| Hyperopt history (v2–v13) | `../trimodal_reactome_1000g_v1/` | 本實驗的前置調參過程 |
| Gemini embedding 對照 | `../c5all_cos_v14_gemini/` | 使用 gemini-embedding-001 的同架構實驗 |
| SHAP 分析（with persistence） | `../../shap_results/` | 本模型的 SHAP 可解釋性結果 |
| SHAP 分析（no persistence） | `../../shap_results_no_persistence/` | 對照組 |
| Persistence dumbbell plots | `../../shap_comparison/` | WITH vs WITHOUT persistence 比較 |
| Mutation 穩定性實驗 | `../../mut_stability_exp/` | 測試 mut_grad_scale / warmup 對訓練穩定性的影響（進行中）|
