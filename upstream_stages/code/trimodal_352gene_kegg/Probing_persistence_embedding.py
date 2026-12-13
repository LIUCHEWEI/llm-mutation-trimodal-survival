# -*- coding: utf-8 -*-
"""
probing_persistence_embedding.py
=================================
Probing Classifier 實驗：驗證 LLM Embedding 是否編碼了 PERSISTENCE 語義資訊。

實驗設計：
  - 控制組 (Controlled)：固定 CLONALITY、MULT_PRESENT、MULT_LOG1P_BIN，
    GENE 與 PERSISTENCE 隨機變動。僅有 GENE 一個干擾源。
  - 混淆組 (Confounded)：所有欄位皆隨機變動，測試 PERSISTENCE 在多重雜訊時是否仍可被提取。

每組生成 N_SAMPLES 筆 prompt，透過 Google gemini-embedding-001 取得 embedding，
再用 LogisticRegression 做 probing classification，並產出：
  1. Classification Report (Accuracy, Precision, Recall, F1)
  2. Confusion Matrix
  3. PCA / t-SNE 視覺化
  4. Embedding 方向分析（persistent vs non_persistent 的平均差向量）

使用方式：
    export GEMINI_API_KEY='your-api-key-here'
    python probing_persistence_embedding.py [--n_samples 20000] [--seed 42]

輸出資料夾：
    probing_results/
"""

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

# =============================================================================
# Config & Constants
# =============================================================================

MODEL = "gemini-embedding-001"
DIMENSIONS = 3072
BATCH_SIZE = 100  # Gemini batch size (最多 100)

# 352 cancer driver genes（與主專案完全一致）
GENES = [
    "ABCA13", "ABL1", "ACVR1", "AGO2", "AKT2", "AKT3", "ALB", "ALK", "ALOX12B", "ANKRD11",
    "APC", "APOB", "ARID1A", "ARID1B", "ARID2", "ARID5B", "ASXL1", "ASXL2", "ATM", "ATR",
    "AURKA", "AXIN1", "AXIN2", "B2M", "BAP1", "BARD1", "BCL2", "BCL6", "BLM", "BMPR1A",
    "BRCA1", "BRCA2", "BRD4", "BRIP1", "CALR", "CARD11", "CASP8", "CBFB", "CBL", "CCND1",
    "CCND2", "CCNE1", "CD276", "CD79B", "CDC42", "CDC73", "CDH1", "CDK12", "CDKN1A", "CDKN1B",
    "CDKN2A", "CDKN2B", "CDKN2C", "CENPA", "CHEK1", "CHEK2", "CIC", "CREBBP", "CSDE1", "CSF3R",
    "CSMD3", "CTCF", "CTLA4", "CTNNB1", "CXCR4", "CYLD", "CYSLTR2", "DAXX", "DCUN1D1", "DDR2",
    "DICER1", "DIS3", "DNAJB1", "DNMT1", "DNMT3A", "DNMT3B", "DOT1L", "DROSHA", "DUSP4", "E2F3",
    "EED", "EGFL7", "EGFR", "EIF4A2", "ELF3", "EP300", "EPAS1", "EPHA3", "EPHA5", "EPHA7",
    "EPHB1", "ERBB2", "ERBB3", "ERBB4", "ERCC2", "ERCC3", "ERCC4", "ERF", "ERG", "ERRFI1",
    "ESR1", "ETV6", "EZH1", "EZH2", "FANCA", "FANCC", "FAT1", "FBXW7", "FGF3", "FGFR1",
    "FGFR2", "FGFR3", "FGFR4", "FH", "FLCN", "FLG", "FLT1", "FLT3", "FLT4", "FOXL2",
    "FOXO1", "FOXP1", "FUBP1", "FYN", "GATA2", "GATA3", "GLI1", "GNAQ", "GNAS", "GPS2",
    "GREM1", "GRIN2A", "GSK3B", "HGF", "HLA-A", "HLA-B", "HNF1A", "HOXB13", "ICOSLG", "IDH1",
    "IDH2", "IFNGR1", "IGF1R", "IGF2", "IKBKE", "IKZF1", "IL10", "INHA", "INHBA", "INPP4A",
    "INPP4B", "INPPL1", "INSR", "IRF4", "IRS1", "IRS2", "JAK1", "JAK2", "JAK3", "JUN",
    "KDM5A", "KDR", "KEAP1", "KIT", "KMT2A", "KMT2B", "KMT2C", "KMT2D", "KNSTRN", "KRAS",
    "LATS1", "LATS2", "LRP1B", "LYN", "MALT1", "MAP2K1", "MAP2K2", "MAP2K4", "MAP3K1", "MAP3K13",
    "MAPK1", "MAPKAP1", "MCL1", "MDC1", "MDM2", "MEN1", "MET", "MGA", "MITF", "MLH1",
    "MSH2", "MSH3", "MSH6", "MST1", "MST1R", "MTOR", "MUC16", "MUTYH", "MYC", "MYCL",
    "MYCN", "MYD88", "MYOD1", "NBN", "NCOA3", "NCOR1", "NEGR1", "NF1", "NF2", "NFE2L2",
    "NFKBIA", "NKX2-1", "NKX3-1", "NOTCH1", "NOTCH2", "NOTCH3", "NOTCH4", "NPM1", "NRAS", "NSD1",
    "NTHL1", "NTRK1", "NTRK2", "NTRK3", "NUF2", "NUP93", "OBSCN", "PAK1", "PALB2", "PARP1",
    "PBRM1", "PCLO", "PDCD1", "PDCD1LG2", "PDGFRA", "PDGFRB", "PGR", "PIK3C2G", "PIK3CA", "PIK3CB",
    "PIK3CD", "PIK3CG", "PIK3R1", "PIK3R2", "PIK3R3", "PIM1", "PLCG2", "PMS1", "PMS2", "PNRC1",
    "POLD1", "POLE", "PPARG", "PPM1D", "PPP2R1A", "PPP6C", "PRDM1", "PRDM14", "PREX2", "PRKD1",
    "PTCH1", "PTEN", "PTP4A1", "PTPN11", "PTPRD", "PTPRS", "PTPRT", "RAC2", "RAD21", "RAD50",
    "RAD51", "RAD51B", "RAD51D", "RAF1", "RARA", "RASA1", "RB1", "RECQL", "RECQL4", "REL",
    "RET", "RHEB", "RICTOR", "RIT1", "RNF43", "ROS1", "RPS6KA4", "RPS6KB2", "RPTOR", "RTEL1",
    "RXRA", "RYR2", "SDHA", "SDHAF2", "SDHB", "SESN1", "SESN2", "SESN3", "SETD2", "SF3B1",
    "SH2B3", "SHOC2", "SHQ1", "SLX4", "SMAD3", "SMAD4", "SMARCA4", "SMARCB1", "SMARCD1", "SMO",
    "SMYD3", "SOS1", "SOX9", "SPEN", "SPOP", "SRC", "STAT3", "STAT5A", "STAT5B", "STK11",
    "STK19", "STK40", "SUFU", "SUZ12", "SYK", "TAP1", "TBX3", "TCF3", "TCF7L2", "TEK",
    "TERT", "TET1", "TET2", "TGFBR1", "TGFBR2", "TMEM127", "TMPRSS2", "TOP1", "TP53", "TP53BP1",
    "TP63", "TRAF7", "TSC1", "TSC2", "TTN", "UPF1", "VEGFA", "WT1", "XIRP2", "XPO1",
    "YES1", "ZFHX3",
]

# PERSISTENCE 三種合法值
PERSISTENCE_VALUES = ["persistent", "non_persistent", "none"]

# 其他欄位的合法值（與主專案一致）
CLONALITY_VALUES = ["clonal", "not_clonal", "unknown"]
MULT_PRESENT_VALUES = ["0", "1", "unknown"]
MULT_LOG1P_BIN_VALUES = ["zero", "(0,0.22]", "(0.22,0.41]", "(0.41,0.69]",
                         "(0.69,1.10]", "(1.10,1.61]", ">1.61", "unknown"]

# 控制組固定值（GENE 不固定，隨機抽取；僅固定其餘欄位）
CTRL_CLONALITY = "clonal"
CTRL_MULT_PRESENT = "1"
CTRL_MULT_LOG1P_BIN = "(0.41,0.69]"


# =============================================================================
# Helpers
# =============================================================================

def sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def build_prompt(gene: str, persistence: str, clonality: str,
                 mult_present: str, mult_log1p_bin: str) -> str:
    """與主專案 lihc_embed_genes.py 完全相同的 prompt 格式。"""
    return (
        f"CANCER=LIHC | "
        f"GENE={gene} | "
        f"PERSISTENCE={persistence} | "
        f"CLONALITY={clonality} | "
        f"MULT_PRESENT={mult_present} | "
        f"MULT_LOG1P_BIN={mult_log1p_bin}"
    )


# =============================================================================
# Step 1: 合成資料生成
# =============================================================================

def generate_controlled_data(n_samples: int, rng: np.random.Generator) -> pd.DataFrame:
    """
    控制組：GENE 隨機、PERSISTENCE 隨機，其餘欄位固定。
    僅有 GENE + PERSISTENCE 兩個變異來源，測試在 GENE 造成的 embedding
    變異下，PERSISTENCE 信號是否仍線性可分。
    確保三個 class 各 n_samples // 3 筆（均勻分佈）。
    """
    samples_per_class = n_samples // len(PERSISTENCE_VALUES)
    records = []

    for label in PERSISTENCE_VALUES:
        for _ in range(samples_per_class):
            gene = rng.choice(GENES)
            prompt = build_prompt(
                gene=gene,
                persistence=label,
                clonality=CTRL_CLONALITY,
                mult_present=CTRL_MULT_PRESENT,
                mult_log1p_bin=CTRL_MULT_LOG1P_BIN,
            )
            records.append({"prompt": prompt, "label": label, "gene": gene})

    df = pd.DataFrame(records)
    # Shuffle
    df = df.sample(frac=1, random_state=int(rng.integers(1e9))).reset_index(drop=True)
    return df


def generate_confounded_data(n_samples: int, rng: np.random.Generator) -> pd.DataFrame:
    """
    混淆組：所有欄位隨機生成，PERSISTENCE 均勻隨機。
    測試在其他欄位都在變的情況下，PERSISTENCE 是否仍可被線性分離。
    """
    samples_per_class = n_samples // len(PERSISTENCE_VALUES)
    records = []

    for label in PERSISTENCE_VALUES:
        for _ in range(samples_per_class):
            gene = rng.choice(GENES)
            clonality = rng.choice(CLONALITY_VALUES)
            mult_present = rng.choice(MULT_PRESENT_VALUES)
            mult_log1p_bin = rng.choice(MULT_LOG1P_BIN_VALUES)

            prompt = build_prompt(
                gene=gene,
                persistence=label,
                clonality=clonality,
                mult_present=mult_present,
                mult_log1p_bin=mult_log1p_bin,
            )
            records.append({
                "prompt": prompt,
                "label": label,
                "gene": gene,
                "clonality": clonality,
                "mult_present": mult_present,
                "mult_log1p_bin": mult_log1p_bin,
            })

    df = pd.DataFrame(records)
    df = df.sample(frac=1, random_state=int(rng.integers(1e9))).reset_index(drop=True)
    return df


# =============================================================================
# Step 2: Embedding 取得（含斷點續傳）
# =============================================================================

def get_embeddings(df: pd.DataFrame, cache_path: str, client, backend: str = "gemini") -> np.ndarray:
    """
    對 df["prompt"] 取得 embedding，支援斷點續傳。
    回傳 shape = [len(df), DIMENSIONS] 的 numpy array。

    策略：
      1. 先去重（同一個 prompt 只呼叫一次 API）
      2. 檢查 cache 檔案，已有的 sha1 跳過
      3. 批次呼叫 API，每批完成後立即寫入 cache
      4. 最後按 df 順序組裝完整 embedding matrix
    """
    # 建立 sha1 -> prompt 映射
    df = df.copy()
    df["prompt_sha1"] = df["prompt"].apply(sha1)

    unique_prompts = df[["prompt_sha1", "prompt"]].drop_duplicates().reset_index(drop=True)
    print(f"  Total prompts: {len(df)}, Unique prompts: {len(unique_prompts)}")

    # 載入已有 cache
    cache = {}
    if os.path.exists(cache_path):
        cached_data = np.load(cache_path, allow_pickle=True)
        cache = dict(cached_data["cache"].item()) if "cache" in cached_data else {}
        print(f"  Loaded {len(cache)} cached embeddings from {cache_path}")

    # 找出尚未 embed 的 prompt
    todo = unique_prompts[~unique_prompts["prompt_sha1"].isin(cache)].reset_index(drop=True)
    print(f"  Need to embed: {len(todo)} new unique prompts")

    if len(todo) > 0:
        for i in tqdm(range(0, len(todo), BATCH_SIZE), desc="  Embedding"):
            chunk = todo.iloc[i:i + BATCH_SIZE]
            prompts = chunk["prompt"].tolist()

            # Retry with exponential backoff
            for attempt in range(5):
                try:
                    if backend == "gemini":
                        resp = client.models.embed_content(
                            model=MODEL,
                            contents=prompts,
                            config={"task_type": "CLASSIFICATION"},
                        )
                        embeddings_batch = [e.values for e in resp.embeddings]
                    else:
                        resp = client.embeddings.create(
                            model="text-embedding-3-large",
                            input=prompts,
                            dimensions=1024,
                        )
                        embeddings_batch = [item.embedding for item in resp.data]
                    break
                except Exception as e:
                    wait = 2 ** attempt
                    print(f"\n  API error: {e}. Retrying in {wait}s...")
                    time.sleep(wait)
            else:
                raise RuntimeError("API failed after 5 retries.")

            for j, emb_vec in enumerate(embeddings_batch):
                cache[chunk.iloc[j]["prompt_sha1"]] = emb_vec

            # 每 10 個 batch 存一次 cache（斷點續傳）
            if (i // BATCH_SIZE) % 10 == 0:
                np.savez_compressed(cache_path, cache=cache)

        # 最終存檔
        np.savez_compressed(cache_path, cache=cache)
        print(f"  Cache saved: {cache_path} ({len(cache)} entries)")

    # 組裝 embedding matrix
    embeddings = np.array([cache[s] for s in df["prompt_sha1"]], dtype=np.float32)
    return embeddings


# =============================================================================
# Step 3: Probing Classifier
# =============================================================================

def run_probing(X: np.ndarray, y: np.ndarray, label_names: list,
                experiment_name: str, out_dir: str):
    """
    執行 LogisticRegression probing + 評估。
    回傳 classification_report dict。
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
    from sklearn.preprocessing import LabelEncoder, StandardScaler

    print(f"\n{'='*60}")
    print(f"  Probing Experiment: {experiment_name}")
    print(f"  Samples: {len(X)}, Dimensions: {X.shape[1]}, Classes: {len(label_names)}")
    print(f"{'='*60}")

    # Encode labels
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    # StandardScaler（LogisticRegression 對 scale 敏感）
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 5-Fold Stratified Cross-Validation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    clf = LogisticRegression(
        max_iter=2000,
        solver="lbfgs",
        multi_class="multinomial",
        C=1.0,
        random_state=42,
        n_jobs=-1,
    )

    y_pred = cross_val_predict(clf, X_scaled, y_enc, cv=skf, n_jobs=-1)

    # Classification Report
    report = classification_report(
        y_enc, y_pred,
        target_names=le.classes_,
        output_dict=True,
    )
    report_str = classification_report(
        y_enc, y_pred,
        target_names=le.classes_,
    )
    acc = accuracy_score(y_enc, y_pred)

    print(f"\n  Overall Accuracy: {acc:.4f}")
    print(f"\n{report_str}")

    # Confusion Matrix
    cm = confusion_matrix(y_enc, y_pred)
    print("  Confusion Matrix:")
    print(f"  {'':>16s} ", "  ".join(f"{c:>14s}" for c in le.classes_))
    for i, row in enumerate(cm):
        print(f"  {le.classes_[i]:>16s} ", "  ".join(f"{v:>14d}" for v in row))

    # ----- 儲存文字報告 -----
    os.makedirs(out_dir, exist_ok=True)
    report_path = os.path.join(out_dir, f"{experiment_name}_report.txt")
    with open(report_path, "w") as f:
        f.write(f"Probing Experiment: {experiment_name}\n")
        f.write(f"Samples: {len(X)}, Dimensions: {X.shape[1]}, Classes: {len(label_names)}\n")
        f.write(f"Overall Accuracy: {acc:.4f}\n\n")
        f.write("Classification Report:\n")
        f.write(report_str)
        f.write("\n\nConfusion Matrix:\n")
        f.write(f"{'':>16s} " + "  ".join(f"{c:>14s}" for c in le.classes_) + "\n")
        for i, row in enumerate(cm):
            f.write(f"{le.classes_[i]:>16s} " + "  ".join(f"{v:>14d}" for v in row) + "\n")

    print(f"  Report saved: {report_path}")

    # ----- 儲存 JSON 結果 -----
    json_path = os.path.join(out_dir, f"{experiment_name}_metrics.json")
    with open(json_path, "w") as f:
        json.dump({
            "experiment": experiment_name,
            "n_samples": len(X),
            "n_dimensions": X.shape[1],
            "accuracy": acc,
            "report": report,
            "confusion_matrix": cm.tolist(),
            "class_names": list(le.classes_),
        }, f, indent=2, ensure_ascii=False)

    # ----- 訓練完整模型取得 coefficients（用於方向分析）-----
    clf_full = LogisticRegression(
        max_iter=2000, solver="lbfgs", multi_class="multinomial",
        C=1.0, random_state=42, n_jobs=-1,
    )
    clf_full.fit(X_scaled, y_enc)

    # 儲存 coefficients
    coef_path = os.path.join(out_dir, f"{experiment_name}_coefficients.npz")
    np.savez_compressed(coef_path,
                        coef=clf_full.coef_,           # [n_classes, n_features]
                        intercept=clf_full.intercept_,
                        classes=le.classes_)
    print(f"  Coefficients saved: {coef_path}")

    return report, acc, le, scaler


# =============================================================================
# Step 4: 視覺化
# =============================================================================

def visualize_embeddings(X: np.ndarray, y: np.ndarray, label_names: list,
                         experiment_name: str, out_dir: str):
    """PCA + t-SNE 視覺化 embedding 空間中 PERSISTENCE 的分佈。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import LabelEncoder

    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    classes = le.classes_

    # 顏色
    colors = {"persistent": "#e74c3c", "non_persistent": "#3498db", "none": "#95a5a6"}
    color_list = [colors.get(c, "#333333") for c in classes]

    os.makedirs(out_dir, exist_ok=True)

    # --- PCA ---
    print(f"  Computing PCA for {experiment_name}...")
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X)
    var_ratio = pca.explained_variance_ratio_

    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    for i, cls in enumerate(classes):
        mask = y_enc == i
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
                   c=color_list[i], label=cls, alpha=0.4, s=8, edgecolors="none")
    ax.set_xlabel(f"PC1 ({var_ratio[0]:.1%} variance)")
    ax.set_ylabel(f"PC2 ({var_ratio[1]:.1%} variance)")
    ax.set_title(f"PCA — {experiment_name}")
    ax.legend(markerscale=3, fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    pca_path = os.path.join(out_dir, f"{experiment_name}_pca.png")
    fig.savefig(pca_path, dpi=200)
    plt.close(fig)
    print(f"  PCA saved: {pca_path}")

    # --- t-SNE ---
    # t-SNE 在大資料量下很慢，取子集
    max_tsne = 6000
    if len(X) > max_tsne:
        rng_tsne = np.random.default_rng(42)
        idx = rng_tsne.choice(len(X), max_tsne, replace=False)
        X_sub, y_sub = X[idx], y_enc[idx]
        print(f"  Computing t-SNE on {max_tsne} samples (subsampled from {len(X)})...")
    else:
        X_sub, y_sub = X, y_enc
        print(f"  Computing t-SNE on {len(X)} samples...")

    tsne = TSNE(n_components=2, perplexity=30, random_state=42,
                max_iter=1000, learning_rate="auto", init="pca")
    X_tsne = tsne.fit_transform(X_sub)

    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    for i, cls in enumerate(classes):
        mask = y_sub == i
        ax.scatter(X_tsne[mask, 0], X_tsne[mask, 1],
                   c=color_list[i], label=cls, alpha=0.4, s=8, edgecolors="none")
    ax.set_xlabel("t-SNE dim 1")
    ax.set_ylabel("t-SNE dim 2")
    ax.set_title(f"t-SNE — {experiment_name}")
    ax.legend(markerscale=3, fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    tsne_path = os.path.join(out_dir, f"{experiment_name}_tsne.png")
    fig.savefig(tsne_path, dpi=200)
    plt.close(fig)
    print(f"  t-SNE saved: {tsne_path}")

    return pca, var_ratio


# =============================================================================
# Step 5: 語義方向分析
# =============================================================================

def direction_analysis(X: np.ndarray, y: np.ndarray, experiment_name: str,
                       out_dir: str):
    """
    分析 persistent vs non_persistent 的 embedding 方向差異。
    計算：
      1. 各 class 的 centroid
      2. persistent - non_persistent 方向向量
      3. Cosine similarity 分佈
      4. 各 class 在 direction 上的投影分佈
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.spatial.distance import cosine

    os.makedirs(out_dir, exist_ok=True)

    # 計算各 class centroid
    centroids = {}
    for label in PERSISTENCE_VALUES:
        mask = y == label
        if mask.sum() > 0:
            centroids[label] = X[mask].mean(axis=0)

    # 方向向量：persistent - non_persistent
    if "persistent" in centroids and "non_persistent" in centroids:
        direction = centroids["persistent"] - centroids["non_persistent"]
        direction_norm = direction / (np.linalg.norm(direction) + 1e-12)
    else:
        print("  Warning: Cannot compute direction vector (missing classes)")
        return

    # Centroid 間距離
    print(f"\n  === Direction Analysis: {experiment_name} ===")
    for a in PERSISTENCE_VALUES:
        for b in PERSISTENCE_VALUES:
            if a < b and a in centroids and b in centroids:
                cos_sim = 1 - cosine(centroids[a], centroids[b])
                l2_dist = np.linalg.norm(centroids[a] - centroids[b])
                print(f"  {a:>16s} vs {b:<16s}  "
                      f"cosine_sim={cos_sim:.6f}  L2_dist={l2_dist:.6f}")

    # 各 class 在 direction 上的投影
    fig, ax = plt.subplots(1, 1, figsize=(12, 5))
    colors = {"persistent": "#e74c3c", "non_persistent": "#3498db", "none": "#95a5a6"}

    for label in PERSISTENCE_VALUES:
        mask = y == label
        if mask.sum() > 0:
            projections = X[mask] @ direction_norm
            ax.hist(projections, bins=80, alpha=0.5, label=label,
                    color=colors[label], density=True)

    ax.set_xlabel("Projection onto (persistent - non_persistent) direction")
    ax.set_ylabel("Density")
    ax.set_title(f"Embedding Projection Distribution — {experiment_name}")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    proj_path = os.path.join(out_dir, f"{experiment_name}_projection.png")
    fig.savefig(proj_path, dpi=200)
    plt.close(fig)
    print(f"  Projection plot saved: {proj_path}")

    # 儲存 centroids 和 direction
    np.savez_compressed(
        os.path.join(out_dir, f"{experiment_name}_direction.npz"),
        direction=direction,
        direction_norm=direction_norm,
        centroid_persistent=centroids.get("persistent"),
        centroid_non_persistent=centroids.get("non_persistent"),
        centroid_none=centroids.get("none"),
    )


# =============================================================================
# Step 6: 彙總比較圖
# =============================================================================

def plot_comparison(results: dict, out_dir: str):
    """將控制組和混淆組的結果並排比較。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for idx, (exp_name, res) in enumerate(results.items()):
        ax = axes[idx]
        report = res["report"]
        classes = PERSISTENCE_VALUES
        metrics = ["precision", "recall", "f1-score"]

        x = np.arange(len(classes))
        width = 0.25

        for j, metric in enumerate(metrics):
            values = [report[c][metric] for c in classes]
            bars = ax.bar(x + j * width, values, width, label=metric.capitalize())
            for bar, val in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.01,
                        f"{val:.3f}", ha="center", va="bottom", fontsize=8)

        ax.set_xlabel("PERSISTENCE Class")
        ax.set_ylabel("Score")
        ax.set_title(f"{exp_name}\n(Accuracy: {res['accuracy']:.4f})")
        ax.set_xticks(x + width)
        ax.set_xticklabels(classes, fontsize=9)
        ax.set_ylim(0, 1.15)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3, axis="y")

    plt.suptitle("Probing Classifier: Controlled vs Confounded", fontsize=14, y=1.02)
    plt.tight_layout()
    comp_path = os.path.join(out_dir, "comparison_metrics.png")
    fig.savefig(comp_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  Comparison plot saved: {comp_path}")


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Probing Classifier: 驗證 LLM Embedding 是否編碼 PERSISTENCE 語義"
    )
    parser.add_argument("--n_samples", type=int, default=20000,
                        help="每組實驗的樣本數（預設 20000，會均分給三個 class）")
    parser.add_argument("--seed", type=int, default=42,
                        help="隨機種子")
    parser.add_argument("--out_dir", type=str, default=None,
                        help="輸出資料夾（預設依 backend 自動命名）")
    parser.add_argument("--backend", type=str, default="gemini",
                        choices=["openai", "gemini"],
                        help="Embedding backend: openai 或 gemini（預設 gemini）")
    parser.add_argument("--skip_embedding", action="store_true",
                        help="跳過 embedding 步驟（使用已有 cache）")
    args = parser.parse_args()

    # 輸出路徑（相對於此 script 所在目錄）
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if args.out_dir is None:
        args.out_dir = f"probing_results_{args.backend}"
    out_dir = os.path.join(script_dir, args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    rng = np.random.default_rng(args.seed)

    # ---------- API Client ----------
    if not args.skip_embedding:
        if args.backend == "gemini":
            from google import genai
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                print("ERROR: 請設置 GEMINI_API_KEY 環境變數。")
                print("  export GEMINI_API_KEY='your-api-key-here'")
                sys.exit(1)
            client = genai.Client(api_key=api_key)
        else:
            from openai import OpenAI
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                print("ERROR: 請設置 OPENAI_API_KEY 環境變數。")
                print("  export OPENAI_API_KEY='your-api-key-here'")
                sys.exit(1)
            client = OpenAI(api_key=api_key)
    else:
        client = None

    print("=" * 60)
    print("  Probing Classifier Experiment")
    print(f"  Backend:           {args.backend}")
    print(f"  Samples per group: {args.n_samples}")
    print(f"  Seed: {args.seed}")
    print(f"  Output: {out_dir}")
    print("=" * 60)

    results = {}

    # ==========================================
    # Experiment 1: 控制組 (Controlled)
    # ==========================================
    print("\n" + "=" * 60)
    print("  [1/2] Generating CONTROLLED data...")
    print("=" * 60)
    print(f"  Randomized: GENE (352 genes)")
    print(f"  Fixed: CLONALITY={CTRL_CLONALITY}, "
          f"MULT_PRESENT={CTRL_MULT_PRESENT}, MULT_LOG1P_BIN={CTRL_MULT_LOG1P_BIN}")

    df_ctrl = generate_controlled_data(args.n_samples, rng)
    print(f"  Generated {len(df_ctrl)} samples")
    print(f"  Label distribution:\n{df_ctrl['label'].value_counts().to_string()}")

    # 控制組：GENE 隨機 + PERSISTENCE 隨機，其餘固定
    # 最多 352 genes × 3 persistence = 1056 unique prompts
    n_unique_ctrl = df_ctrl["prompt"].nunique()
    print(f"  Unique prompts: {n_unique_ctrl}")

    cache_ctrl = os.path.join(out_dir, "cache_controlled.npz")
    X_ctrl = get_embeddings(df_ctrl, cache_ctrl, client, backend=args.backend)
    y_ctrl = df_ctrl["label"].values

    report_ctrl, acc_ctrl, _, _ = run_probing(
        X_ctrl, y_ctrl, PERSISTENCE_VALUES, "Controlled", out_dir)
    visualize_embeddings(X_ctrl, y_ctrl, PERSISTENCE_VALUES, "Controlled", out_dir)
    direction_analysis(X_ctrl, y_ctrl, "Controlled", out_dir)
    results["Controlled"] = {"report": report_ctrl, "accuracy": acc_ctrl}

    # ==========================================
    # Experiment 2: 混淆組 (Confounded)
    # ==========================================
    print("\n" + "=" * 60)
    print("  [2/2] Generating CONFOUNDED data...")
    print("=" * 60)
    print("  All fields randomized: GENE, CLONALITY, MULT_PRESENT, MULT_LOG1P_BIN")

    df_conf = generate_confounded_data(args.n_samples, rng)
    print(f"  Generated {len(df_conf)} samples")
    print(f"  Label distribution:\n{df_conf['label'].value_counts().to_string()}")
    print(f"  Unique prompts: {df_conf['prompt'].nunique()}")

    cache_conf = os.path.join(out_dir, "cache_confounded.npz")
    X_conf = get_embeddings(df_conf, cache_conf, client, backend=args.backend)
    y_conf = df_conf["label"].values

    report_conf, acc_conf, _, _ = run_probing(
        X_conf, y_conf, PERSISTENCE_VALUES, "Confounded", out_dir)
    visualize_embeddings(X_conf, y_conf, PERSISTENCE_VALUES, "Confounded", out_dir)
    direction_analysis(X_conf, y_conf, "Confounded", out_dir)
    results["Confounded"] = {"report": report_conf, "accuracy": acc_conf}

    # ==========================================
    # 彙總比較
    # ==========================================
    plot_comparison(results, out_dir)

    # ---------- Final Summary ----------
    print("\n" + "=" * 60)
    print("  FINAL SUMMARY")
    print("=" * 60)
    print(f"  {'Experiment':<20s} {'Accuracy':>10s} {'Macro F1':>10s}")
    print(f"  {'-'*20} {'-'*10} {'-'*10}")
    for exp_name, res in results.items():
        macro_f1 = res["report"]["macro avg"]["f1-score"]
        print(f"  {exp_name:<20s} {res['accuracy']:>10.4f} {macro_f1:>10.4f}")

    print(f"\n  All outputs saved to: {out_dir}/")
    print("  Done!")

    # 儲存完整 summary
    summary_path = os.path.join(out_dir, "summary.json")
    summary = {}
    for exp_name, res in results.items():
        summary[exp_name] = {
            "accuracy": res["accuracy"],
            "macro_f1": res["report"]["macro avg"]["f1-score"],
            "per_class": {
                cls: {
                    "precision": res["report"][cls]["precision"],
                    "recall": res["report"][cls]["recall"],
                    "f1": res["report"][cls]["f1-score"],
                }
                for cls in PERSISTENCE_VALUES
            },
        }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"  Summary JSON: {summary_path}")


if __name__ == "__main__":
    main()