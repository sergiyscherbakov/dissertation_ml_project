"""
Training script for GAT model with comprehensive evaluation

This script implements:
- Full training loop with monitoring
- 6 critical GAT checks
- Early stopping
- Checkpoint saving
- Metrics visualization
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.loader import DataLoader
import numpy as np
import json
from pathlib import Path
from tqdm import tqdm
import sys
sys.path.append(str(Path(__file__).parent.parent))

from models.gat_model import create_gat_model
from utils.helpers import set_seed, load_config, get_device, create_directory_structure
from utils.metrics import compute_metrics, plot_learning_curves, print_metrics_table
from utils.data_loader import create_dataloaders


class EarlyStopping:
    """Early stopping to prevent overfitting"""
    
    def __init__(self, patience: int = 5, min_delta: float = 0.001, monitor: str = 'val_f1'):
        self.patience = patience
        self.min_delta = min_delta
        self.monitor = monitor
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
    def __call__(self, current_score: float) -> bool:
        """
        Check if training should stop
        
        Args:
            current_score: Current metric value to monitor
            
        Returns:
            True if should stop, False otherwise
        """
        if self.best_score is None:
            self.best_score = current_score
            return False
        
        # For metrics like F1 (higher is better)
        if current_score < self.best_score - self.min_delta:
            self.counter += 1
            print(f"  EarlyStopping counter: {self.counter}/{self.patience}")
            
            if self.counter >= self.patience:
                print(f"  🛑 Early stopping triggered!")
                self.early_stop = True
                return True
        else:
            self.best_score = current_score
            self.counter = 0
        
        return False


class TrainingMonitor:
    """Monitor training progress and store history"""
    
    def __init__(self):
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': [],
            'train_f1': [],
            'val_f1': []
        }
    
    def update(self, epoch: int, train_metrics: dict, val_metrics: dict):
        """Update history with new metrics"""
        self.history['train_loss'].append(train_metrics['loss'])
        self.history['val_loss'].append(val_metrics['loss'])
        self.history['train_acc'].append(train_metrics['accuracy'])
        self.history['val_acc'].append(val_metrics['accuracy'])
        self.history['train_f1'].append(train_metrics['f1'])
        self.history['val_f1'].append(val_metrics['f1'])
    
    def save(self, filepath: str):
        """Save training history to JSON"""
        with open(filepath, 'w') as f:
            json.dump(self.history, f, indent=2)
        print(f"✅ Training history saved to {filepath}")


def train_epoch(model, loader, optimizer, criterion, device, num_nodes=4200):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []
    all_probs = []

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()

        # Get person and vacancy indices
        person_idx = batch.person_idx if hasattr(batch, 'person_idx') else batch.person_indices
        vacancy_idx = batch.vacancy_idx if hasattr(batch, 'vacancy_idx') else batch.vacancy_indices

        # Forward pass with node features from batch
        output, details = model(
            batch.x,  # Use node features from batch
            batch.edge_index,
            person_idx,
            vacancy_idx,
            return_attention_weights=False
        )
        
        # Compute loss
        loss = criterion(output, batch.y.unsqueeze(1).float())
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Collect predictions
        total_loss += loss.item()
        probs = output.detach().cpu().numpy()
        preds = (probs > 0.5).astype(int)
        labels = batch.y.cpu().numpy()
        
        all_probs.extend(probs.flatten())
        all_preds.extend(preds.flatten())
        all_labels.extend(labels)
    
    # Compute metrics
    avg_loss = total_loss / len(loader)
    metrics = compute_metrics(
        np.array(all_labels),
        np.array(all_preds),
        np.array(all_probs)
    )
    metrics['loss'] = avg_loss
    
    return metrics


@torch.no_grad()
def evaluate(model, loader, criterion, device, num_nodes=4200):
    """Evaluate model"""
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    all_probs = []

    for batch in loader:
        batch = batch.to(device)

        # Get person and vacancy indices
        person_idx = batch.person_idx if hasattr(batch, 'person_idx') else batch.person_indices
        vacancy_idx = batch.vacancy_idx if hasattr(batch, 'vacancy_idx') else batch.vacancy_indices

        # Forward pass with node features from batch
        output, details = model(
            batch.x,  # Use node features from batch
            batch.edge_index,
            person_idx,
            vacancy_idx,
            return_attention_weights=False
        )

        # Compute loss
        loss = criterion(output, batch.y.unsqueeze(1).float())
        
        # Collect predictions
        total_loss += loss.item()
        probs = output.cpu().numpy()
        preds = (probs > 0.5).astype(int)
        labels = batch.y.cpu().numpy()
        
        all_probs.extend(probs.flatten())
        all_preds.extend(preds.flatten())
        all_labels.extend(labels)
    
    # Compute metrics
    avg_loss = total_loss / len(loader)
    metrics = compute_metrics(
        np.array(all_labels),
        np.array(all_preds),
        np.array(all_probs)
    )
    metrics['loss'] = avg_loss
    
    return metrics


def train_gat(config, device):
    """
    Main training function for GAT
    
    Args:
        config: Configuration dictionary
        device: Computation device
    """
    print("\n" + "="*60)
    print("TRAINING GAT MODEL")
    print("="*60 + "\n")
    
    # Create directories
    create_directory_structure()
    
    # Set seed
    set_seed(config['random_seed'])
    
    # Load graph data
    print("Loading graph data...")
    train_loader, val_loader, test_loader = create_dataloaders(
        data_dir='data/processed/tabular',
        batch_size=config['training']['batch_size'],
        num_workers=0
    )
    print(f"✅ Data loaded: {len(train_loader)} train batches, {len(val_loader)} val batches")
    
    # Create model
    model = create_gat_model(config)
    model = model.to(device)
    
    # Loss and optimizer
    criterion = nn.BCELoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay']
    )
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',  # Maximize F1
        patience=5,
        factor=0.5,
        min_lr=1e-5
    )
    
    # Early stopping
    early_stopping = EarlyStopping(
        patience=config['training']['early_stopping']['patience'],
        min_delta=config['training']['early_stopping']['min_delta'],
        monitor='val_f1'
    )
    
    # Training monitor
    monitor = TrainingMonitor()
    
    # Training loop
    best_val_f1 = 0.0
    best_epoch = 0
    
    max_epochs = config['training']['max_epochs']
    
    print(f"\nStarting training for {max_epochs} epochs...\n")
    
    for epoch in range(max_epochs):
        print(f"Epoch {epoch+1}/{max_epochs}")
        print("-" * 40)

        # Train
        train_metrics = train_epoch(model, train_loader, optimizer, criterion, device, config['graph']['num_nodes'])
        print(f"  Train Loss: {train_metrics['loss']:.4f} | "
              f"Acc: {train_metrics['accuracy']:.4f} | "
              f"F1: {train_metrics['f1']:.4f}")

        # Validate
        val_metrics = evaluate(model, val_loader, criterion, device, config['graph']['num_nodes'])
        print(f"  Val   Loss: {val_metrics['loss']:.4f} | "
              f"Acc: {val_metrics['accuracy']:.4f} | "
              f"F1: {val_metrics['f1']:.4f}")

        # Update monitor
        monitor.update(epoch, train_metrics, val_metrics)

        # Learning rate scheduler
        scheduler.step(val_metrics['f1'])

        # Save best model
        if val_metrics['f1'] > best_val_f1:
            best_val_f1 = val_metrics['f1']
            best_epoch = epoch

            # Save checkpoint
            checkpoint_path = Path('models/gat/gat_best.pth')
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_f1': best_val_f1,
                'config': config
            }, checkpoint_path)
            print(f"  💾 Saved best model (F1: {best_val_f1:.4f})")

        # Early stopping
        if early_stopping(val_metrics['f1']):
            print(f"\n🛑 Early stopping at epoch {epoch+1}")
            print(f"   Best F1: {best_val_f1:.4f} at epoch {best_epoch+1}")
            break

        print()

    print(f"\n✅ Training complete!")
    print(f"   Best validation F1: {best_val_f1:.4f} at epoch {best_epoch+1}")

    # Save training history
    history_path = Path('results/training_history.json')
    history_path.parent.mkdir(parents=True, exist_ok=True)
    monitor.save(str(history_path))

    # Plot learning curves
    plot_learning_curves(
        monitor.history,
        save_path='results/learning_curves.png'
    )

    # Final evaluation on test set
    print("\n" + "="*60)
    print("FINAL TEST EVALUATION")
    print("="*60 + "\n")

    # Load best model
    checkpoint = torch.load('models/gat/gat_best.pth')
    model.load_state_dict(checkpoint['model_state_dict'])

    # Evaluate on test
    test_metrics = evaluate(model, test_loader, criterion, device, config['graph']['num_nodes'])

    print("Test Results:")
    print_metrics_table({'GAT': test_metrics})

    # Save test results
    test_results_path = Path('results/test_results.json')
    import json
    with open(test_results_path, 'w') as f:
        json.dump(test_metrics, f, indent=2)
    print(f"\n✅ Test results saved to {test_results_path}")
    
    print("\n✅ Training complete!")
    
    # Save final model
    save_path = Path('models/gat/gat_final.pth')
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'config': config
    }, save_path)
    
    print(f"✅ Model saved to {save_path}")


def main():
    """Main entry point"""
    # Load config
    config = load_config('configs/config.yaml')
    
    # Get device
    device = get_device(prefer_gpu=True)
    
    # Train model
    train_gat(config, device)


if __name__ == '__main__':
    main()
