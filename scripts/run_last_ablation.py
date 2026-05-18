#!/usr/bin/env python3
"""Запускає тільки конфігурацію no_lang_country_product (6-та, остання)."""
import sys, json, datetime, numpy as np, pandas as pd, copy
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Підключаємо всі константи та функції з головного скрипта
exec(open(PROJECT_ROOT / 'scripts' / 'ablation_node_types.py').read().replace(
    "if __name__ == \"__main__\":\n    main()", ""))

import torch

device = torch.device('cpu')
data_dir = PROJECT_ROOT / 'data' / 'processed' / 'tabular'
train_df = pd.read_csv(data_dir / 'train.csv')
val_df   = pd.read_csv(data_dir / 'validation.csv')
test_df  = pd.read_csv(data_dir / 'test.csv')
rich_df  = pd.read_csv(data_dir / 'person_rich_features.csv')
train_df = train_df.merge(rich_df, on='candidate_id', how='left').fillna(0)
val_df   = val_df.merge(rich_df,   on='candidate_id', how='left').fillna(0)
test_df  = test_df.merge(rich_df,  on='candidate_id', how='left').fillna(0)

out_dir = PROJECT_ROOT / 'results'
cfg = ABLATION_CONFIGS[-1]  # no_lang_country_product
result = train_config(cfg, train_df, val_df, test_df, device, out_dir)
print(f"\nРезультат: {result['config_name']}  AUC={result['auc_roc']:.4f}  F1={result['f1']:.4f}")
