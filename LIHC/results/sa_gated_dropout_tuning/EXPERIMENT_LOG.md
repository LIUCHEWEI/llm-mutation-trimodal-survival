# LIHC sa_gated (無 FFN) 單模態 — Dropout Tuning Campaign

## 目標
修正 mutation-only `sa_gated` 模型的 **underfitting**（先前 dropout=0.45 跑出
train_cindex 卡 ~0.55、val_loss 從第 1 個 epoch 就不再下降）。流程：

1. **Run #1**：把所有 dropout 拿掉（`--dropout 0.0`），看 loss curve 是否下降、
   C-index 是否上升、underfitting（val 比 train 好）是否消失。
2. 若轉為 **overfitting**，dropout 從 **0.1** 開始慢慢加回、逐步調整。
3. **停止條件**：既不明顯 underfit、也不明顯 overfit。

## 固定 config（唯一變因 = `--dropout`）
對齊既有 `unimodal_mut_sa_gated` baseline：

| 參數 | 值 |
|---|---|
| modality | mut（單模態，無 expr/clin/fusion）|
| mut_aggregation | `sa_gated`（SelfAttention only, 無 FFN → gated pool）|
| mut_hidden / agg_proj_dim / agg_n_heads | 64 / 64 / 4 |
| batch_size | 4（**僅為 forward 記憶體切塊，非 mini-batch SGD**，見下方說明）|
| epochs / patience | 450 / 90 |
| folds / seed | 5 / 42（per-fold 重設 seed+fold_idx）|
| min_mut_genes / gmt | 15 / c5.all.v2026.1 |
| lr / lr_schedule | 3e-4 / cosine(warmup 20, t0 50) |
| grad_clip | 0.4 |
| **其他正則化（本次不動）** | weight_decay=0.1, risk_l2=0.005, gene_noise_std=0.01 |
| env | `llm_emb`（torch 2.5.1+cu121）|

> ⚠ 「拿掉 dropout」只關 dropout；weight_decay / risk_l2 / gene_noise 仍在。
> 若 dropout=0 後仍 underfit，下一個要降的是 weight_decay=0.1。

### Full-batch gradient（重要：別被 batch_size=4 誤導）
本模型是 **full-batch gradient descent**：每個 epoch 只做一次 `optimizer.step()`，
其梯度來自對「整個 training fold（n_tr≈287）所有樣本」算出的單一 Cox PH loss
（`train_fold` line 393 zero_grad → line 429 cox_ph_loss(full set) → line 435 step）。

`batch_size=4` **不是 mini-batch SGD**，而是 forward 的記憶體切塊旋鈕：
- `train_fold` line 404-416 的 `for start in range(0, n_tr, batch_size)` 迴圈裡
  **沒有** backward/step，只是把 forward 拆成 size-4 小塊 + gradient checkpointing
  省顯存，再 `torch.cat` 還原成完整 risk 向量後才一次算 loss。
- Cox loss 是 risk set 的排序損失、一次吃全 set → **batch_size 對梯度/結果零影響**，
  只改變 forward 速度與顯存（batch4 / batch8 / batch16 梯度完全相同）。
- 雙卡拆的是 **fold**（CV 層級並行），不是把一個 fold 的 batch 拆兩張卡，
  因此每個 fold 仍是完整 full-batch、loss 不受拆卡影響。

## 雙卡加速
`run_sa_gated_dropout.sh` 把 5-fold 拆 **cuda:0(fold 1-3) + cuda:1(fold 4-5)**
並行（兩張 A6000），跑完 `merge_fold_parts.py` 合併。fold split 決定性 +
per-fold `set_seed(seed+fold_idx)` → 拆卡跑 == 單 process 跑、可重現。

## 判讀指標（每輪都看）
- **train_cindex 最高點**：能否明顯 > 0.55（先前卡住的值）→ 有沒有在 fit。
- **train vs val loss/C-index 落差**：
  - val > train 很多 → underfit（正則化過重）。
  - train >> val 且 val 隨後下滑 → overfit。
- **mean val C-index ± std**（5-fold）對比 baseline 0.6319。

## Baseline 對照
| 實驗 | dropout | mean val C-index | 備註 |
|---|---|---|---|
| `unimodal_mut_sa_gated`（舊）| 0.45 | 0.6319 ± 0.0470 | underfit，train_ci~0.55 |

---

## Runs

### Run #1 — dropout = 0.0  ✅ 完成（2026-06-12）
- results_dir: `LIHC/results/sa_gated_dropout_tuning/do0.0`
- **mean val C-index: 0.6302 ± 0.0163**（baseline do=0.45: 0.6319）→ 持平

| Fold | epochs | best_ep | train_ci_max | val_ci_best | train-val gap |
|---|---|---|---|---|---|
| 1 | 96  | **6**   | 0.763 | 0.623 | 0.14 |
| 2 | 180 | 90      | 0.749 | 0.629 | 0.12 |
| 3 | 172 | 82      | 0.755 | 0.662 | 0.09 |
| 4 | 97  | **7**   | 0.762 | 0.617 | 0.15 |
| 5 | 220 | 130     | 0.819 | 0.620 | 0.20 |

- **判讀**：
  - ✅ **underfit 倒置已修正**：baseline 是 `val(0.63) > train(0.55)`（連 train 都 fit 不起來）；
    Run#1 變 `train(0.75-0.82) > train_loss 真的降(4.89→4.47)`。**證實病根 = dropout 過重**，
    非 init/lr/訊號。
  - ⚠ **但翻成明顯 overfit**：平均 train-val gap 0.14，fold 1/4 的 val 在 ep6-7 見頂後下滑。
  - mean val 幾乎沒動（0.6302 vs 0.6319）→ 拿掉 dropout 沒提升泛化，只是 underfit→overfit；
    val 天花板 ~0.63（可能是 mutation-only LIHC 的訊號上限）。
- **下一步決策**：do=0.45→underfit、do=0.0→overfit，甜蜜點在中間。依計畫從 dropout=0.1 起加回。

### ⚠ 方法學修正：train_ci 要用 eval 模式量才可跨 dropout 比較
`train_fold` 內的 train_cindex 在 `model.train()`（dropout 啟用）下計算 → 高 dropout
會**人為壓低** train_ci，不同 dropout 之間不可比。正確做法：載入 best checkpoint，
用 **eval 模式（dropout inert）** 重算 train-set c-index。
工具：`eval_clean_train_gap.py`（載 checkpoint → eval 模式 train/val c-index → 乾淨 gap）。
**所有 overfit/underfit 判讀以此 clean gap 為準，不看訓練 log 的 train_ci。**

### Run #2 — dropout = 0.1  ✅ 完成（2026-06-12）
- results_dir: `LIHC/results/sa_gated_dropout_tuning/do0.1`
- **mean val C-index: 0.6265 ± 0.0081**（std 最緊）

Clean eval-mode（best-val checkpoint，dropout 關閉）：

| dropout | clean_train_ci | val_ci | gap | val_loss 動態 |
|---|---|---|---|---|
| 0.0 | 0.653 | 0.630 | **+0.023** | 上升 3.43→3.9+（overfit 動態，靠 early-stop 救）|
| 0.1 | 0.596 | 0.627 | **−0.031** | 完全平（無 overfit，但 train<val=輕微 underfit）|

- **判讀**：
  - do=0.0 的「train_ci 0.78」是訓練末期值；best-val checkpoint 的 clean_train 只 0.653、
    gap +0.023 → 沒先前說的那麼 overfit，但 val_loss 會爬（overfit 動態存在）。
  - do=0.1 clean 模式下 **train(0.596) < val(0.627)** → 輕微 underfit；val_loss 平。
  - val 天花板兩者都 ~0.63 → dropout 不會把 val 推過 0.63（疑為 mutation-only LIHC 訊號上限）。
- **下一步決策**：甜蜜點在 0.0~0.1 之間，目標 clean_gap≈0、val_loss 只微升 → 跑 **do=0.05**。

### Run #3 — dropout = 0.05  ✅ 完成（2026-06-12）
- results_dir: `LIHC/results/sa_gated_dropout_tuning/do0.05`
- **mean val 0.6257 ± 0.0107**；val_loss 全平；clean gap **−0.0275**（train 0.598 < val 0.626）= 輕微 underfit
- **判讀**：do=0.05 幾乎等同 do=0.1（沒落在 0.0~0.1 中間）→ fit 曲線是**跳變**的：
  只要 dropout>0 就掉進 underfit（best-val 在 ep4-17 見頂、存下欠訓練 checkpoint）。
- **關鍵結論**：① val 天花板釘死 ~0.63，跨 dropout(0.0/0.05/0.1/0.45) 全在 1 std 內；
  ② 沒有任何 dropout>0 給「平衡」regime —— 訊號太薄，一 fit 起 train 就開始 overfit。
  do=0.0 是唯一 train≥val（gap+0.023）且 val 最高(0.6302)者，overfit 動態由 early-stop 擋。
- **下一步決策**：使用者指示——**不提升 dropout，改用 LayerNorm** 對抗 do=0 的 overfit 動態。

### Run #4 — dropout = 0.0 + gated-pool LayerNorm  ⏳ 進行中
- results_dir: `LIHC/results/sa_gated_dropout_tuning/do0.0_ln`
- 改動：`_GatedPool` pooled 輸出加 `nn.LayerNorm(64)`（`--agg_out_layernorm`）。這是 sa_gated
  路徑上**唯一缺 LayerNorm** 的點（其餘 gene_proj/SA-norm1/output_proj/risk_head 早有）。
- 對照：Run #1（do=0.0 無 LN，val 0.6302、clean gap +0.023、val_loss 上升）。
- 預期（誠實）：LayerNorm 是**弱**抗 overfit 工具（約束 activation 尺度、穩定訓練），
  do=0 的 overfit 本就輕且集中在 fold2/fold5 → 觀察 val_loss 上升是否收斂、clean gap 是否縮小、
  val 是否維持 ~0.63。
- **mean val 0.6385 ± 0.0491（campaign 最高）；clean train-val gap +0.0094（最平衡）**
- **判讀**：
  - 兩目標都改善：mean val 0.6385 > baseline 0.6319 > do=0.0 的 0.6302；clean gap +0.009
    （train 0.648≈val 0.639）是所有實驗最平衡點 → 既不 underfit 也不明顯 overfit。
  - 機制：LayerNorm 不消除 overfit 動態（val_loss 在 fold1/3/4 仍回升），而是**改變最佳化地形**
    → 讓 fold2 穩定訓練到 ep235 衝 0.709、fold3 到 0.675。
  - 代價：variance 0.0163→0.0491（fold2 主導，fold5 反塌到 0.568）；val_loss 動態回升未解（靠 early-stop）。
  - 附帶：~0.63「天花板」是 mean 假象，fold2/3 個別破 0.67-0.71；被弱 fold5 拖累。
  - 印證使用者直覺：用正規化（LN）而非隨機 dropout，可改善平衡且**不induce underfit**。
- **下一步**：見下方「Campaign 統整」§下一步。

### Run #5 — dropout = 0.05 + gated-pool LayerNorm  ✅ 完成（2026-06-15）
- results_dir: `LIHC/results/sa_gated_dropout_tuning/do0.05_ln`
- 動機：測試使用者假設——「LN 撐著時加一點 dropout，能否壓住 do0.0_ln 殘留的 val_loss
  回升（fold1/4/5）而**不**回到 underfit」。config = do0.0_ln 唯一改 dropout 0.0→0.05。
- **mean val 0.6260 ± 0.0133；clean train-val gap −0.0455（全 campaign 最嚴重 underfit）**

Clean eval-mode（best-val checkpoint）:

| Fold | clean_train_ci | val_ci | gap | best_ep | val_loss rise |
|---|---|---|---|---|---|
| 1 | 0.5959 | 0.6208 | −0.025 | 32 | ≈0.000 |
| 2 | 0.5969 | 0.6022 | −0.005 | 18 | ≈0.000 |
| 3 | 0.5968 | 0.6361 | −0.039 | 11 | ≈0.000 |
| 4 | 0.6007 | 0.6378 | −0.037 | 3  | ≈0.001 |
| 5 | 0.5126 | 0.6332 | −0.121 | 2  | ≈0.000 |
| mean | **0.5806** | **0.6260** | **−0.0455** | — | **全平** |

- **判讀（假設未成立）**：
  - ✅ overfit 動態確實消失：val_loss rise 從 do0.0_ln 的 0.07~0.50 → **全部 ≈0.000**（loss 全平），
    variance 從 0.0491 大幅收緊到 0.0133。
  - ❌ 但代價是整體掉進 **明顯 underfit**：clean gap −0.0455 比純 do=0.1(−0.031)、do=0.05(−0.028)、
    baseline(−0.032) 都差；fold5 clean train 只 0.513（≈隨機，完全沒 fit train）。
  - ❌ **砍掉唯一增益來源**：do0.0_ln 的高 mean 靠 fold2 訓練到 ep235 衝 0.704 撐起；dropout 0.05
    把 fold2 在 ep18 就掐死（0.593）。mean 因此回落 0.6385→0.6260。
- **關鍵結論**：**即使底下有 LN，只要 dropout>0 仍掉進 underfit**——再次坐實 §A.3「dropout 是
  跳變函數」。LN+dropout 不是甜蜜點；訊號太薄，一施加隨機正則化，有訊號的 fold 連 train 都 fit 不起來。
- **下一步決策**：放棄「加正則化」軸。do0.0_ln 仍是最佳 config。改善 do0.0_ln 殘留 overfit 的正確
  方向是**換軸、不加正則化**：① EMA/SWA 選點（修 best 落在極早 epoch 的雜訊選點，不 induce underfit）；
  ② 多 seed 驗證 do0.0_ln（本輪證明 fold2 很脆弱，更需驗）；③ 降 LR / 拉長 warmup。

---

# Campaign 統整（截至 Run #5，2026-06-15）

## A. 幾個已確立的常識（lessons）

1. **train_ci 必須用 eval 模式量才可跨 dropout 比較**。訓練 log 的 train_ci 在 `model.train()`
   下計算、被 dropout 壓低；高 dropout 會人為壓低 train_ci。本 campaign 所有 train_ci 一律用
   `eval_clean_train_gap.py`（載 best checkpoint → eval 模式）重算。
2. **原始 do=0.45 是真 underfit**：clean train 0.60 < val 0.63（gap −0.032）→ 病根 = 過度正則化，
   非 init/lr/訊號。
3. **dropout 對 fit 是「跳變」的**：do=0 → train≥val（gap +）；只要 do≥0.05 → underfit（gap −），
   且 do=0.05 ≈ do=0.1 ≈ do=0.45。沒有中間平衡 regime —— 訊號太薄，一 fit 起 train 就開始 overfit。
4. **val 的 mean 天花板 ~0.63，dropout 推不動**（0.0/0.05/0.1/0.45 全在 1 std 內）。但這是 **mean 假象**：
   LayerNorm 下 fold2/3 個別可破 0.67-0.71，是被 collapse 的 fold5 拉低。
5. **LayerNorm（取代提升 dropout）是正向改動**：給最高 mean val + 最平衡 clean gap，且**不induce underfit**；
   但放大 fold 間 variance、未解 val_loss 動態回升。
6. **fold5 是穩定的 weak/collapse fold**：多個 config 下 best_epoch 極早、val 最低，持續拖累 mean。

## B. 全 config 比較（per-fold clean train / val，eval 模式）

> 每格 = `clean_train_ci`（eval 模式，dropout 關閉）/ `val_ci`（=best checkpoint）。
> gap = mean clean_train − mean val。**粗體** = 該 config 表現突出的 fold。

| Fold | baseline do=0.45 | do=0.0 (#1) | do=0.05 (#3) | do=0.1 (#2) | **do=0.0+LN (#4)** | do=0.05+LN (#5) |
|---|---|---|---|---|---|---|
| 1 | 0.607 / 0.667 | 0.592 / 0.623 | 0.591 / 0.624 | 0.591 / 0.630 | 0.592 / 0.625 | 0.596 / 0.621 |
| 2 | 0.602 / 0.634 | 0.696 / 0.629 | 0.599 / 0.611 | 0.604 / 0.616 | **0.787 / 0.709** | 0.597 / 0.602 |
| 3 | 0.596 / 0.666 | 0.631 / 0.662 | 0.593 / 0.644 | 0.587 / 0.632 | **0.649 / 0.675** | 0.597 / 0.636 |
| 4 | 0.593 / 0.651 | 0.594 / 0.617 | 0.598 / 0.621 | 0.598 / 0.637 | 0.593 / 0.616 | 0.601 / 0.638 |
| 5 | 0.601 / **0.541** | 0.754 / 0.620 | 0.609 / 0.628 | 0.600 / 0.618 | 0.619 / **0.568** | **0.513** / 0.633 |
| **mean train** | 0.600 | 0.653 | 0.598 | 0.596 | **0.648** | 0.581 |
| **mean val** | 0.6319 | 0.6302 | 0.6257 | 0.6265 | **0.6385** | 0.6260 |
| **std val** | 0.058* | 0.0163 | 0.0107 | 0.0081 | 0.0491 | **0.0133** |
| **clean gap** | −0.032 | +0.023 | −0.028 | −0.031 | **+0.009** | **−0.046** |
| 性質 | underfit | overfit 動態 | underfit | underfit | **最平衡 + 最高 val** | 最嚴重 underfit（val_loss 全平）|

\* baseline std 取自原始 5-fold（含 fold5=0.541 collapse）。

## C. 分析

- **路徑清楚**：baseline（underfit, gap −0.032）→ 拿掉 dropout（do=0.0, gap +0.023, 有 overfit 動態）
  → 加 LayerNorm（gap +0.009, mean val 最高）。LayerNorm 把「拿掉 dropout 後的 overfit 動態」
  在 saved-checkpoint 層級拉回平衡，同時讓有訊號的 fold（2/3）訓練更久、突破 0.63。
- **增益來源不均**：do=0.0+LN 的 mean 改善主要由 fold2（0.709）驅動，fold5 反而更差（0.568）。
  → 統計上不穩（std 0.049），需多 seed 驗證才能宣稱 LayerNorm 真的提升 mean。
- **dropout 軸已飽和**：在這個模型/cohort，dropout 只能在 underfit↔overfit 間切換，無法提升泛化 mean。
- **LN + dropout 0.05（Run #5）已試、否決**：overfit 動態確實被壓死（val_loss rise 全 ≈0.000、
  std 收到 0.0133），但整體掉進最嚴重 underfit（gap −0.046），且把 do0.0_ln 唯一增益來源 fold2
  從 0.709@ep235 砍到 0.602@ep18。坐實「即使有 LN，dropout>0 仍跳進 underfit」。→ **加正則化這條路走死了。**
- **真正的限制是訊號**：mutation-only LIHC 的 per-fold val 上限約 0.67-0.71（好 fold），mean ~0.64。

## D. 下一步可朝的方向

> ~~LN + 小 dropout(0.05)~~ 已由 Run #5 否決（見上）。剩下的方向都**不再加隨機正則化**。

1. **EMA / SWA 選點**（do=0.0+LN 之上）：do0.0_ln 殘留問題是 best-val checkpoint 落在極早 epoch
   （fold4=ep3、fold5=ep1）= 高 variance 的雜訊選點。改成權重平均（訓練後段窗口）可在**不加正則化、
   不 induce underfit** 的前提下穩定選點、壓低 fold 間 variance。最對症的下一步。
2. **多 seed 重複 do=0.0+LN**（seed 42/0/1）：確認 mean 0.6385 與 fold2 的 0.709 不是運氣；
   Run #5 證明 fold2 很脆弱（dropout 一上就崩），更需此驗證才能宣稱「LayerNorm 提升」。
3. **降 LR / 拉長 warmup**：do0.0_ln 殘留 overfit 的 fold(1/4/5) best_ep=1~5 → 前幾個 full-batch
   更新就 overshoot 泛化點。降 peak lr(3e-4→1~1.5e-4)、拉長 warmup 可把 best_ep 往後推、緩和回升。
4. **換正則化軸（非 dropout）**：weight_decay=0.1 偏高、gene_noise_std=0.01、risk_l2=0.005 仍全開；
   降 weight_decay 可能開出比 dropout 更健康的 fit regime。
5. **追 fold5 collapse**：多個 config 下 fold5 都 best_ep 極早、clean train 最低（Run #5 僅 0.513）
   → 看該 fold 的 event 分佈/樣本，是否 split 造成的難 fold。
6. **接受 mean ~0.64 上限 → 轉攻訊號本身**：換 input representation（非 LLM embedding）、
   移到 pan-cancer 大 cohort、或回 trimodal fusion（mutation 作為輔助模態）。

**建議優先序**：先 (2) 多 seed 驗證 do=0.0+LN 的穩健性（避免在運氣上加碼），再做 (1) EMA/SWA 或 (3) LR。

## E. 評估圖表（04_evaluate_results.py）

2026-06-14 對 4 個 run 補跑 `04_evaluate_results.py --bootstrap 1000`。每個 run 的
`figures/` 內各有 4 張：`*_cv_summary.pdf`（含 per-fold bootstrap 95% CI）、
`*_cindex_curves.pdf`、`*_loss_curves.pdf`、`*_gate_stats.pdf`（單模態 → Mut Gate=1.000）。

| Run | figures 路徑（exp 前綴 = 下表）|
|---|---|
| do=0.0 | `do0.0/figures/sa_gated_do0.0_unimodal_mut_*` |
| do=0.05 | `do0.05/figures/sa_gated_do0.05_unimodal_mut_*` |
| do=0.1 | `do0.1/figures/sa_gated_do0.1_unimodal_mut_*` |
| do=0.0+LN | `do0.0_ln/figures/sa_gated_do0.0_ln_unimodal_mut_*` |
| do=0.05+LN | `do0.05_ln/figures/sa_gated_do0.05_ln_unimodal_mut_*`（Run #5，driver 一條龍自動產）|

**driver 已更新**：`run_sa_gated_dropout.sh` 現在 train→merge→**04_evaluate** 一條龍，
未來每輪自動產這 4 張圖（先前漏接，故 #1-#4 是事後補跑）。
