import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold

import os as _os  # portable paths (added for public release)
DATA_ROOT = _os.environ.get("DATA_ROOT", "external_data")  # raw TCGA / intermediate files not shipped in this repo

# 載入數據
df = pd.read_csv(f'{DATA_ROOT}/gene_embeddings_survival/LIHC_mutation_clinical.csv')
time = df['OS_time'].to_numpy()
event = df['OS_event'].to_numpy()

print("=" * 60)
print("Fold Data Distribution Analysis")
print("=" * 60)

# 重現 fold split
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for fold, (train_idx, val_idx) in enumerate(skf.split(df, event.astype(int)), start=1):
    train_event_rate = event[train_idx].mean()
    val_event_rate = event[val_idx].mean()
    train_time_median = np.median(time[train_idx])
    val_time_median = np.median(time[val_idx])
    train_time_mean = np.mean(time[train_idx])
    val_time_mean = np.mean(time[val_idx])
    
    print(f'\nFold {fold}:')
    print(f'  Train: n={len(train_idx)}, event_rate={train_event_rate:.3f}, time_median={train_time_median:.1f}, time_mean={train_time_mean:.1f}')
    print(f'  Val:   n={len(val_idx)}, event_rate={val_event_rate:.3f}, time_median={val_time_median:.1f}, time_mean={val_time_mean:.1f}')
    
    # 計算分布差異
    event_diff = abs(train_event_rate - val_event_rate)
    time_diff = abs(train_time_median - val_time_median)
    print(f'  Difference: event_rate_diff={event_diff:.3f}, time_median_diff={time_diff:.1f}')

