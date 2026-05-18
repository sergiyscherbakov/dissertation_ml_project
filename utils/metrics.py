"""Metrics and visualization utilities"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix
)
from typing import Dict, List, Tuple
import torch


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, 
                   y_pred_proba: np.ndarray = None) -> Dict[str, float]:
    """
    Compute all evaluation metrics
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels (binary)
        y_pred_proba: Predicted probabilities (for AUC-ROC)
        
    Returns:
        Dictionary with all metrics
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0)
    }
    
    if y_pred_proba is not None:
        try:
            metrics['auc_roc'] = roc_auc_score(y_true, y_pred_proba)
        except ValueError:
            metrics['auc_roc'] = 0.0
    
    return metrics


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                          save_path: str = None, title: str = 'Confusion Matrix'):
    """
    Plot confusion matrix
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        save_path: Path to save figure (optional)
        title: Plot title
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Not Match', 'Match'],
                yticklabels=['Not Match', 'Match'])
    plt.title(title)
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    
    # Add percentages
    for i in range(2):
        for j in range(2):
            percentage = cm[i, j] / cm.sum() * 100
            plt.text(j + 0.5, i + 0.7, f'({percentage:.1f}%)',
                    ha='center', va='center', color='gray', fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Confusion matrix saved to {save_path}")
    
    plt.show()


def plot_roc_curve(y_true: np.ndarray, y_pred_proba: np.ndarray,
                   save_path: str = None, title: str = 'ROC Curve'):
    """
    Plot ROC curve
    
    Args:
        y_true: Ground truth labels
        y_pred_proba: Predicted probabilities
        save_path: Path to save figure (optional)
        title: Plot title
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
    auc = roc_auc_score(y_true, y_pred_proba)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, linewidth=2, label=f'ROC curve (AUC = {auc:.4f})')
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
    
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ ROC curve saved to {save_path}")
    
    plt.show()


def plot_learning_curves(history: Dict[str, List[float]], 
                         save_path: str = None):
    """
    Plot training and validation learning curves
    
    Args:
        history: Dictionary with keys 'train_loss', 'val_loss', etc.
        save_path: Path to save figure (optional)
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Loss curve
    axes[0].plot(epochs, history['train_loss'], 'b-o', label='Train Loss', markersize=4)
    axes[0].plot(epochs, history['val_loss'], 'r-s', label='Val Loss', markersize=4)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Loss Curves')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy curve
    if 'train_acc' in history and 'val_acc' in history:
        axes[1].plot(epochs, history['train_acc'], 'b-o', label='Train Acc', markersize=4)
        axes[1].plot(epochs, history['val_acc'], 'r-s', label='Val Acc', markersize=4)
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].set_title('Accuracy Curves')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
    
    # F1 curve
    if 'train_f1' in history and 'val_f1' in history:
        axes[2].plot(epochs, history['train_f1'], 'b-o', label='Train F1', markersize=4)
        axes[2].plot(epochs, history['val_f1'], 'r-s', label='Val F1', markersize=4)
        axes[2].set_xlabel('Epoch')
        axes[2].set_ylabel('F1 Score')
        axes[2].set_title('F1 Curves')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Learning curves saved to {save_path}")
    
    plt.show()


def print_metrics_table(metrics_dict: Dict[str, Dict[str, float]], 
                       title: str = "Model Comparison"):
    """
    Print formatted metrics comparison table
    
    Args:
        metrics_dict: Nested dict with model names and their metrics
        title: Table title
    """
    print("\n" + "=" * 80)
    print(f"{title:^80}")
    print("=" * 80)
    
    # Header
    print(f"{'Model':<20} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'AUC-ROC':>10}")
    print("-" * 80)
    
    # Rows
    for model_name, metrics in metrics_dict.items():
        print(f"{model_name:<20} "
              f"{metrics.get('accuracy', 0):.4f}     "
              f"{metrics.get('precision', 0):.4f}     "
              f"{metrics.get('recall', 0):.4f}     "
              f"{metrics.get('f1', 0):.4f}     "
              f"{metrics.get('auc_roc', 0):.4f}")
    
    print("=" * 80 + "\n")
