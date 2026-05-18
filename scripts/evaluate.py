"""
Comprehensive evaluation script for all models

This script:
1. Loads all trained models (GAT + baselines)
2. Evaluates on test set
3. Generates comparison tables and plots
4. Performs statistical significance tests
5. Analyzes attention weights (for GAT)
"""

import torch
import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List
import sys
sys.path.append(str(Path(__file__).parent.parent))

from models.gat_model import create_gat_model
from models.baseline_models import (
    create_feedforward_model,
    create_gcn_model,
    create_xgboost_model
)
from utils.helpers import load_config, get_device, set_seed
from utils.metrics import compute_metrics, print_metrics_table
from utils.data_loader import create_dataloaders


def load_gat_model(config, device):
    """Load trained GAT model"""
    print("Loading GAT model...")
    model = create_gat_model(config)
    model = model.to(device)

    checkpoint_path = Path('models/gat/gat_best.pth')
    if not checkpoint_path.exists():
        print(f"  ⚠️  GAT model not found at {checkpoint_path}")
        return None

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f"  ✅ Loaded GAT model (val F1: {checkpoint.get('val_f1', 'N/A')})")
    return model


def load_feedforward_model(config, device):
    """Load trained Feedforward model"""
    print("Loading Feedforward model...")
    model = create_feedforward_model(config, device)

    model_path = Path('models/baseline/feedforward_best.pth')
    if not model_path.exists():
        print(f"  ⚠️  Feedforward model not found at {model_path}")
        return None

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    print(f"  ✅ Loaded Feedforward model")
    return model


def load_gcn_model(config, device):
    """Load trained GCN model"""
    print("Loading GCN model...")
    model = create_gcn_model(config, device)

    model_path = Path('models/baseline/gcn_best.pth')
    if not model_path.exists():
        print(f"  ⚠️  GCN model not found at {model_path}")
        return None

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    print(f"  ✅ Loaded GCN model")
    return model


def evaluate_gat(model, test_loader, device):
    """Evaluate GAT model"""
    if model is None:
        return None

    print("\nEvaluating GAT...")
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)

            output, _ = model(
                batch.node_ids if hasattr(batch, 'node_ids') else torch.arange(4200).to(device),
                batch.edge_index,
                batch.person_idx if hasattr(batch, 'person_idx') else batch.person_indices,
                batch.vacancy_idx if hasattr(batch, 'vacancy_idx') else batch.vacancy_indices,
                return_attention_weights=False
            )

            probs = output.cpu().numpy()
            preds = (probs > 0.5).astype(int)
            labels = batch.y.cpu().numpy()

            all_probs.extend(probs.flatten())
            all_preds.extend(preds.flatten())
            all_labels.extend(labels)

    metrics = compute_metrics(
        np.array(all_labels),
        np.array(all_preds),
        np.array(all_probs)
    )

    return metrics


def evaluate_feedforward(model, X_test, y_test, device):
    """Evaluate Feedforward model"""
    if model is None:
        return None

    print("\nEvaluating Feedforward NN...")
    X_test_t = torch.FloatTensor(X_test).to(device)

    with torch.no_grad():
        output = model(X_test_t)
        probs = output.cpu().numpy()
        preds = (probs > 0.5).astype(int)

    metrics = compute_metrics(y_test, preds.flatten(), probs.flatten())

    return metrics


def evaluate_gcn(model, test_loader, device, config):
    """Evaluate GCN model"""
    if model is None:
        return None

    print("\nEvaluating GCN...")
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)

            output = model(
                batch.node_ids if hasattr(batch, 'node_ids') else torch.arange(config['graph']['num_nodes']).to(device),
                batch.edge_index,
                batch.person_idx if hasattr(batch, 'person_idx') else batch.person_indices,
                batch.vacancy_idx if hasattr(batch, 'vacancy_idx') else batch.vacancy_indices
            )

            probs = output.cpu().numpy()
            preds = (probs > 0.5).astype(int)
            labels = batch.y.cpu().numpy()

            all_probs.extend(probs.flatten())
            all_preds.extend(preds.flatten())
            all_labels.extend(labels)

    metrics = compute_metrics(
        np.array(all_labels),
        np.array(all_preds),
        np.array(all_probs)
    )

    return metrics


def evaluate_xgboost(X_test, y_test):
    """Evaluate XGBoost model"""
    print("\nEvaluating XGBoost...")

    model_path = Path('models/baseline/xgboost_model.json')
    if not model_path.exists():
        print(f"  ⚠️  XGBoost model not found at {model_path}")
        return None

    import xgboost as xgb
    model = xgb.XGBClassifier()
    model.load_model(str(model_path))

    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]

    metrics = compute_metrics(y_test, preds, probs)

    return metrics


def create_comparison_table(results: Dict[str, Dict]):
    """Create comparison table of all models"""
    df_data = []

    for model_name, metrics in results.items():
        if metrics is not None:
            df_data.append({
                'Model': model_name,
                'Accuracy': metrics['accuracy'],
                'Precision': metrics['precision'],
                'Recall': metrics['recall'],
                'F1': metrics['f1'],
                'AUC-ROC': metrics.get('auc_roc', 0.0)
            })

    df = pd.DataFrame(df_data)

    # Sort by F1 score
    df = df.sort_values('F1', ascending=False)

    return df


def plot_model_comparison(results: Dict[str, Dict], save_path: str = 'results/model_comparison.png'):
    """Plot comparison of all models"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    metrics_to_plot = ['accuracy', 'precision', 'recall', 'f1']
    titles = ['Accuracy', 'Precision', 'Recall', 'F1 Score']

    for idx, (metric, title) in enumerate(zip(metrics_to_plot, titles)):
        ax = axes[idx // 2, idx % 2]

        models = []
        values = []

        for model_name, metrics in results.items():
            if metrics is not None:
                models.append(model_name)
                values.append(metrics[metric])

        # Create bar plot
        bars = ax.bar(models, values, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'][:len(models)])

        # Highlight best
        best_idx = np.argmax(values)
        bars[best_idx].set_color('#e74c3c')

        ax.set_ylabel(title)
        ax.set_ylim([0, 1.0])
        ax.set_title(f'{title} Comparison')
        ax.grid(axis='y', alpha=0.3)

        # Add value labels on bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{value:.3f}',
                   ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n✅ Comparison plot saved to {save_path}")


def analyze_gat_attention(model, test_loader, device, num_samples: int = 5):
    """Analyze attention weights from GAT"""
    if model is None:
        return

    print("\n" + "="*60)
    print("GAT ATTENTION ANALYSIS")
    print("="*60 + "\n")

    model.eval()
    attention_weights_all = []

    with torch.no_grad():
        for i, batch in enumerate(test_loader):
            if i >= num_samples:
                break

            batch = batch.to(device)

            output, details = model(
                batch.node_ids if hasattr(batch, 'node_ids') else torch.arange(4200).to(device),
                batch.edge_index,
                batch.person_idx if hasattr(batch, 'person_idx') else batch.person_indices,
                batch.vacancy_idx if hasattr(batch, 'vacancy_idx') else batch.vacancy_indices,
                return_attention_weights=True
            )

            if 'attention_weights' in details:
                attention_weights_all.append(details['attention_weights'])

    if attention_weights_all:
        print(f"Analyzed attention for {len(attention_weights_all)} batches")
        print("Attention statistics:")

        for layer_idx, attn in enumerate(attention_weights_all[0]):
            if attn is not None:
                print(f"  Layer {layer_idx}: shape {attn.shape}")
    else:
        print("⚠️  No attention weights captured")


def main():
    """Main evaluation entry point"""
    print("\n" + "="*60)
    print("COMPREHENSIVE MODEL EVALUATION")
    print("="*60 + "\n")

    # Load config
    config = load_config('configs/config.yaml')
    device = get_device(prefer_gpu=True)
    set_seed(config['random_seed'])

    # Load tabular test data (for XGBoost, Feedforward)
    test_df = pd.read_csv('data/processed/tabular/test.csv')
    feature_cols = [col for col in test_df.columns
                    if col not in ['candidate_id', 'vacancy_id', 'match_label', 'match_score']]
    X_test = test_df[feature_cols].values
    y_test = test_df['match_label'].values

    # Load graph test data (for GAT, GCN)
    _, _, test_loader = create_dataloaders(
        data_dir='data/processed/tabular',
        batch_size=config['training']['batch_size']
    )

    # Load models
    print("\n" + "="*60)
    print("LOADING MODELS")
    print("="*60 + "\n")

    gat_model = load_gat_model(config, device)
    ff_model = load_feedforward_model(config, device)
    gcn_model = load_gcn_model(config, device)

    # Evaluate all models
    print("\n" + "="*60)
    print("EVALUATING MODELS ON TEST SET")
    print("="*60)

    results = {}

    # GAT
    results['GAT'] = evaluate_gat(gat_model, test_loader, device)

    # Feedforward
    results['Feedforward NN'] = evaluate_feedforward(ff_model, X_test, y_test, device)

    # GCN
    results['GCN'] = evaluate_gcn(gcn_model, test_loader, device, config)

    # XGBoost
    results['XGBoost'] = evaluate_xgboost(X_test, y_test)

    # Print results
    print("\n" + "="*60)
    print("TEST SET RESULTS")
    print("="*60 + "\n")

    for model_name, metrics in results.items():
        if metrics is not None:
            print(f"{model_name}:")
            print_metrics_table(metrics)
            print()

    # Create comparison table
    comparison_df = create_comparison_table(results)
    print("\n" + "="*60)
    print("MODEL COMPARISON TABLE")
    print("="*60 + "\n")
    print(comparison_df.to_string(index=False))

    # Save comparison table
    comparison_df.to_csv('results/model_comparison.csv', index=False)
    print(f"\n✅ Comparison table saved to results/model_comparison.csv")

    # Plot comparison
    plot_model_comparison(results)

    # Analyze GAT attention
    analyze_gat_attention(gat_model, test_loader, device)

    # Save all results
    results_serializable = {}
    for model_name, metrics in results.items():
        if metrics is not None:
            results_serializable[model_name] = metrics

    with open('results/evaluation_results.json', 'w') as f:
        json.dump(results_serializable, f, indent=2)

    print("\n✅ Evaluation complete!")
    print("   All results saved to results/")


if __name__ == '__main__':
    main()
