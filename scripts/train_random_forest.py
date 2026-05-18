"""
Random Forest baseline for candidate-vacancy matching.

Trains a Random Forest classifier on flattened person+vacancy
feature vectors (dim=40) using the same 70/15/15 split as Schema GNN v9.
Results are saved to results/random_forest_results.json.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
import sys

sys.path.append(str(Path(__file__).parent.parent))

from utils.helpers import set_seed
from utils.metrics import compute_metrics, print_metrics_table


DATA_DIR = Path('data/processed/tabular')
RESULTS_DIR = Path('results')
RANDOM_SEED = 42


def load_tabular_data():
    """Load train/val/test CSVs and return feature matrices and labels."""
    train_df = pd.read_csv(DATA_DIR / 'train.csv')
    val_df   = pd.read_csv(DATA_DIR / 'validation.csv')
    test_df  = pd.read_csv(DATA_DIR / 'test.csv')

    drop_cols = ['candidate_id', 'vacancy_id', 'match_label', 'match_score']
    feature_cols = [c for c in train_df.columns if c not in drop_cols]

    X_train, y_train = train_df[feature_cols].values, train_df['match_label'].values
    X_val,   y_val   = val_df[feature_cols].values,   val_df['match_label'].values
    X_test,  y_test  = test_df[feature_cols].values,  test_df['match_label'].values

    print(f'Train : {X_train.shape}  |  Val : {X_val.shape}  |  Test : {X_test.shape}')
    return X_train, y_train, X_val, y_val, X_test, y_test


def main():
    set_seed(RANDOM_SEED)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print('\n' + '=' * 60)
    print('RANDOM FOREST BASELINE')
    print('=' * 60 + '\n')

    X_train, y_train, X_val, y_val, X_test, y_test = load_tabular_data()

    model = RandomForestClassifier(
        n_estimators=500,
        max_depth=10,
        min_samples_leaf=4,
        n_jobs=-1,
        random_state=RANDOM_SEED
    )

    print('Training...')
    model.fit(X_train, y_train)

    # Validation
    val_probs = model.predict_proba(X_val)[:, 1]
    val_preds = (val_probs >= 0.5).astype(int)
    val_metrics = compute_metrics(y_val, val_preds, val_probs)

    # Test
    test_probs = model.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= 0.5).astype(int)
    test_metrics = compute_metrics(y_test, test_preds, test_probs)

    # Feature importance (top-10)
    importances = model.feature_importances_
    top10_idx = np.argsort(importances)[::-1][:10].tolist()

    print('\nValidation metrics:')
    print_metrics_table({'Random Forest': val_metrics})
    print('Test metrics:')
    print_metrics_table({'Random Forest': test_metrics})

    results = {
        'model': 'Random Forest',
        'hyperparameters': {
            'n_estimators': 500,
            'max_depth': 10,
            'min_samples_leaf': 4
        },
        'random_seed': RANDOM_SEED,
        'top10_feature_indices': top10_idx,
        'val_metrics': val_metrics,
        'test_metrics': test_metrics
    }

    out_path = RESULTS_DIR / 'random_forest_results.json'
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'\nResults saved to {out_path}')


if __name__ == '__main__':
    main()
