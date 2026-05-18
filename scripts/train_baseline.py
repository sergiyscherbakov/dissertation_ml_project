"""
Training script for baseline models

This script trains:
1. XGBoost (non-neural)
2. Feedforward Neural Network (MLP)
3. GCN (graph baseline without attention)
4. GraphSAGE (graph baseline)

All models are saved to models/baseline/ directory
"""

import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import json
from pathlib import Path
from tqdm import tqdm
import sys
sys.path.append(str(Path(__file__).parent.parent))

from models.baseline_models import (
    create_xgboost_model,
    create_feedforward_model,
    create_gcn_model,
    create_graphsage_model
)
from utils.helpers import set_seed, load_config, get_device, create_directory_structure
from utils.metrics import compute_metrics, print_metrics_table
from utils.data_loader import create_dataloaders


def load_tabular_data(data_dir: str = 'data/processed/tabular'):
    """
    Load tabular data for non-graph models (XGBoost, FNN)

    Returns:
        Tuple of (X_train, y_train, X_val, y_val, X_test, y_test)
    """
    data_path = Path(data_dir)

    print("Loading tabular data...")
    train_df = pd.read_csv(data_path / 'train.csv')
    val_df = pd.read_csv(data_path / 'validation.csv')
    test_df = pd.read_csv(data_path / 'test.csv')

    # Select feature columns (exclude IDs and labels)
    feature_cols = [col for col in train_df.columns
                    if col not in ['candidate_id', 'vacancy_id', 'match_label', 'match_score']]

    # Extract features and labels
    X_train = train_df[feature_cols].values
    y_train = train_df['match_label'].values

    X_val = val_df[feature_cols].values
    y_val = val_df['match_label'].values

    X_test = test_df[feature_cols].values
    y_test = test_df['match_label'].values

    print(f"  Train: {X_train.shape}")
    print(f"  Val:   {X_val.shape}")
    print(f"  Test:  {X_test.shape}")

    return X_train, y_train, X_val, y_val, X_test, y_test


def train_xgboost(config):
    """Train XGBoost model"""
    print("\n" + "="*60)
    print("TRAINING XGBOOST")
    print("="*60 + "\n")

    set_seed(config['random_seed'])

    # Load data
    X_train, y_train, X_val, y_val, X_test, y_test = load_tabular_data()

    # Create model
    model = create_xgboost_model(config)

    # Train
    print("Training...")
    model.fit(X_train, y_train, X_val, y_val)

    # Evaluate on validation
    print("\nValidation evaluation:")
    val_preds = model.predict(X_val)
    val_probs = model.predict_proba(X_val)
    val_metrics = compute_metrics(y_val, val_preds, val_probs)
    print_metrics_table(val_metrics)

    # Evaluate on test
    print("\nTest evaluation:")
    test_preds = model.predict(X_test)
    test_probs = model.predict_proba(X_test)
    test_metrics = compute_metrics(y_test, test_preds, test_probs)
    print_metrics_table(test_metrics)

    # Save model
    save_path = Path('models/baseline/xgboost_model.json')
    save_path.parent.mkdir(parents=True, exist_ok=True)
    model.model.save_model(str(save_path))
    print(f"\n✅ Model saved to {save_path}")

    # Save results
    results = {
        'model': 'XGBoost',
        'val_metrics': val_metrics,
        'test_metrics': test_metrics
    }

    with open('results/xgboost_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    return test_metrics


def train_feedforward(config, device):
    """Train Feedforward Neural Network"""
    print("\n" + "="*60)
    print("TRAINING FEEDFORWARD NN")
    print("="*60 + "\n")

    set_seed(config['random_seed'])

    # Load data
    X_train, y_train, X_val, y_val, X_test, y_test = load_tabular_data()

    # Convert to tensors
    X_train_t = torch.FloatTensor(X_train).to(device)
    y_train_t = torch.FloatTensor(y_train).to(device)
    X_val_t = torch.FloatTensor(X_val).to(device)
    y_val_t = torch.FloatTensor(y_val).to(device)
    X_test_t = torch.FloatTensor(X_test).to(device)
    y_test_t = torch.FloatTensor(y_test).to(device)

    # Create model
    model = create_feedforward_model(config, device)

    # Loss and optimizer
    criterion = nn.BCELoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay']
    )

    # Training loop
    num_epochs = config['training']['max_epochs']
    batch_size = config['training']['batch_size']

    print(f"Training for {num_epochs} epochs...\n")

    best_val_f1 = 0.0

    for epoch in range(num_epochs):
        model.train()

        # Mini-batch training
        indices = torch.randperm(len(X_train_t))
        for i in range(0, len(X_train_t), batch_size):
            batch_indices = indices[i:i+batch_size]
            batch_X = X_train_t[batch_indices]
            batch_y = y_train_t[batch_indices].unsqueeze(1)

            # Forward
            output = model(batch_X)
            loss = criterion(output, batch_y)

            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # Validation
        if (epoch + 1) % 5 == 0:
            model.eval()
            with torch.no_grad():
                val_output = model(X_val_t)
                val_probs = val_output.cpu().numpy()
                val_preds = (val_probs > 0.5).astype(int)
                val_metrics = compute_metrics(y_val, val_preds.flatten(), val_probs.flatten())

                print(f"Epoch {epoch+1}/{num_epochs} - Val F1: {val_metrics['f1']:.4f}, "
                      f"Acc: {val_metrics['accuracy']:.4f}")

                # Save best
                if val_metrics['f1'] > best_val_f1:
                    best_val_f1 = val_metrics['f1']
                    torch.save(model.state_dict(), 'models/baseline/feedforward_best.pth')

    # Load best model
    model.load_state_dict(torch.load('models/baseline/feedforward_best.pth'))

    # Test evaluation
    print("\nTest evaluation:")
    model.eval()
    with torch.no_grad():
        test_output = model(X_test_t)
        test_probs = test_output.cpu().numpy()
        test_preds = (test_probs > 0.5).astype(int)
        test_metrics = compute_metrics(y_test, test_preds.flatten(), test_probs.flatten())
        print_metrics_table(test_metrics)

    # Save results
    results = {
        'model': 'Feedforward NN',
        'test_metrics': test_metrics
    }

    with open('results/feedforward_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n✅ Model saved to models/baseline/feedforward_best.pth")

    return test_metrics


def train_gcn(config, device):
    """Train GCN baseline"""
    print("\n" + "="*60)
    print("TRAINING GCN")
    print("="*60 + "\n")

    set_seed(config['random_seed'])

    # Load graph data
    train_loader, val_loader, test_loader = create_dataloaders(
        data_dir='data/processed/tabular',
        batch_size=config['training']['batch_size']
    )

    # Create model
    model = create_gcn_model(config, device)

    # Loss and optimizer
    criterion = nn.BCELoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay']
    )

    # Training loop
    num_epochs = config['training']['max_epochs']
    print(f"Training for {num_epochs} epochs...\n")

    best_val_f1 = 0.0

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0

        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()

            # Forward
            output = model(
                batch.node_ids if hasattr(batch, 'node_ids') else torch.arange(config['graph']['num_nodes']).to(device),
                batch.edge_index,
                batch.person_idx if hasattr(batch, 'person_idx') else batch.person_indices,
                batch.vacancy_idx if hasattr(batch, 'vacancy_idx') else batch.vacancy_indices
            )

            loss = criterion(output, batch.y.unsqueeze(1).float())

            # Backward
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        # Validation
        if (epoch + 1) % 5 == 0:
            model.eval()
            all_preds = []
            all_labels = []
            all_probs = []

            with torch.no_grad():
                for batch in val_loader:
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

            val_metrics = compute_metrics(
                np.array(all_labels),
                np.array(all_preds),
                np.array(all_probs)
            )

            print(f"Epoch {epoch+1}/{num_epochs} - Val F1: {val_metrics['f1']:.4f}, "
                  f"Acc: {val_metrics['accuracy']:.4f}")

            # Save best
            if val_metrics['f1'] > best_val_f1:
                best_val_f1 = val_metrics['f1']
                torch.save(model.state_dict(), 'models/baseline/gcn_best.pth')

    # Load best model
    model.load_state_dict(torch.load('models/baseline/gcn_best.pth'))

    # Test evaluation
    print("\nTest evaluation:")
    model.eval()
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

    test_metrics = compute_metrics(
        np.array(all_labels),
        np.array(all_preds),
        np.array(all_probs)
    )
    print_metrics_table(test_metrics)

    # Save results
    results = {
        'model': 'GCN',
        'test_metrics': test_metrics
    }

    with open('results/gcn_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n✅ Model saved to models/baseline/gcn_best.pth")

    return test_metrics


def main():
    """Main entry point"""
    # Load config
    config = load_config('configs/config.yaml')

    # Get device
    device = get_device(prefer_gpu=True)

    # Create directories
    create_directory_structure()

    # Train all baselines
    all_results = {}

    # 1. XGBoost
    all_results['xgboost'] = train_xgboost(config)

    # 2. Feedforward NN
    all_results['feedforward'] = train_feedforward(config, device)

    # 3. GCN
    all_results['gcn'] = train_gcn(config, device)

    # Summary
    print("\n" + "="*60)
    print("BASELINE MODELS SUMMARY")
    print("="*60 + "\n")

    for model_name, metrics in all_results.items():
        print(f"{model_name.upper()}:")
        print(f"  F1: {metrics['f1']:.4f}")
        print(f"  Accuracy: {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall: {metrics['recall']:.4f}")
        print()

    # Save summary
    with open('results/baseline_summary.json', 'w') as f:
        json.dump(all_results, f, indent=2)

    print("✅ All baseline models trained and saved!")


if __name__ == '__main__':
    main()
