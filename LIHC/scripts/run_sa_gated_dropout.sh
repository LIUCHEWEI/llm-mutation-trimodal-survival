#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# LIHC sa_gated (無 FFN) 單模態 — dropout tuning 用雙卡 driver
#
#   把 5-fold CV 拆兩張 A6000 並行：
#     cuda:0 → fold 1,2,3      cuda:1 → fold 4,5
#   兩個 process 寫不同 part JSON / 不同 fold 的 checkpoint，互不衝突；
#   都跑完後用 merge_fold_parts.py 合併成標準 {exp}_results.json + summary 圖。
#
#   fold split 由 StratifiedKFold(random_state=seed) 決定、每個 fold 內部用
#   set_seed(seed+fold_idx) 重設 → 子集拆卡跑 == 單 process 跑（可重現）。
#
#   用法: run_sa_gated_dropout.sh <dropout> <results_subdir> <experiment> [epochs]
#     epochs 省略 → 450（正式）；給小值（如 2）= smoke test。
# ---------------------------------------------------------------------------
set -u
cd "$(dirname "$0")/../.."

PY=python   # torch 2.5.1+cu121（對齊既有 sa_gated baseline）
DATA=LIHC/data/LIHC_mutation_clinical_1000genes.csv
EXPR=LIHC/data/TCGA-LIHC_filtered_1000genes_intersection.csv
NPZ=LIHC/data/gene_embeddings_1000genes.npz
GMT=pathway_db/msigdb/c5.all.v2026.1.Hs.symbols.gmt

DROPOUT=$1; RDIR=$2; EXP=$3; EPOCHS=${4:-450}; EXTRA="${5:-}"
LOG="${RDIR}.runlog.txt"
mkdir -p "$RDIR/logs"

common_args() {
  echo "--modality mut \
    --data $DATA --expression $EXPR --npz $NPZ --gmt $GMT \
    --min_mut_genes 15 \
    --mut_aggregation sa_gated \
    --mut_hidden 64 --agg_proj_dim 64 --agg_n_heads 4 \
    --batch_size 4 \
    --dropout $DROPOUT \
    --epochs $EPOCHS \
    --experiment $EXP \
    --results_dir $RDIR $EXTRA"
}

echo "[$(date '+%F %T')] START sa_gated dropout=$DROPOUT exp=$EXP epochs=$EPOCHS" | tee "$LOG"

# GPU A (cuda:0) — folds 1,2,3
$PY LIHC/scripts/ablation_train_unimodal.py $(common_args) \
    --gpu 0 --fold_subset "1,2,3" >> "${RDIR}.gpu0.log" 2>&1 &
PID0=$!
# GPU B (cuda:1) — folds 4,5
$PY LIHC/scripts/ablation_train_unimodal.py $(common_args) \
    --gpu 1 --fold_subset "4,5" >> "${RDIR}.gpu1.log" 2>&1 &
PID1=$!

echo "[$(date '+%F %T')] launched gpu0(pid=$PID0, folds 1-3) gpu1(pid=$PID1, folds 4-5)" | tee -a "$LOG"

wait $PID0; RC0=$?
wait $PID1; RC1=$?
echo "[$(date '+%F %T')] train done rc0=$RC0 rc1=$RC1" | tee -a "$LOG"
if [ $RC0 -ne 0 ] || [ $RC1 -ne 0 ]; then
    echo "[$(date '+%F %T')] TRAIN FAILED (see ${RDIR}.gpu{0,1}.log) — skip merge" | tee -a "$LOG"
    exit 1
fi

# Merge two part JSONs → standard results.json + summary chart
$PY LIHC/scripts/merge_fold_parts.py \
    --results_dir "$RDIR" --experiment "$EXP" --modality mut --folds 5 \
    >> "$LOG" 2>&1
MRC=$?
echo "[$(date '+%F %T')] merge rc=$MRC" | tee -a "$LOG"
if [ $MRC -ne 0 ]; then echo "[$(date '+%F %T')] MERGE FAILED — skip 04_evaluate" | tee -a "$LOG"; exit $MRC; fi

# 04_evaluate_results.py → CV summary / C-index / loss / gate-stats PDFs + bootstrap CI
$PY LIHC/scripts/04_evaluate_results.py \
    --results_dir "$RDIR" --experiment "${EXP}_unimodal_mut" --bootstrap 1000 \
    >> "$LOG" 2>&1
ERC=$?
echo "[$(date '+%F %T')] 04_evaluate rc=$ERC" | tee -a "$LOG"
echo "[$(date '+%F %T')] ALL DONE $EXP" | tee -a "$LOG"
exit $ERC
