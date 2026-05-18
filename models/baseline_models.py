"""
Baseline models for comparison with GAT

Models:
1. XGBoost (non-neural, tree-based)
2. Feedforward Neural Network (MLP)
3. Graph Convolutional Network (GCN) - graph baseline
4. GraphSAGE - graph baseline
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, SAGEConv
import xgboost as xgb
from typing import Dict


# ════════════════════════════════════════════════════════
# 1. FEEDFORWARD NEURAL NETWORK (MLP)
# ════════════════════════════════════════════════════════

class FeedforwardNN(nn.Module):
    """
    Simple feedforward neural network for tabular data
    
    Architecture: Input(40) -> Dense(128) -> Dense(64) -> Dense(32) -> Output(1)
    """
    
    def __init__(self, input_dim: int = 40, hidden_dims: list = [128, 64, 32], dropout: float = 0.3):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        
        # Build layers
        layers = []
        prev_dim = input_dim
        
        for i, hidden_dim in enumerate(hidden_dims):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            if i < len(hidden_dims) - 1:  # Don't dropout after last hidden layer
                layers.append(nn.Dropout(dropout if i == 0 else 0.2))
            prev_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.Sigmoid())
        
        self.model = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: [batch, input_dim] - Input features
            
        Returns:
            output: [batch, 1] - Match probability
        """
        return self.model(x)
    
    def get_num_parameters(self) -> int:
        """Get total number of trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ════════════════════════════════════════════════════════
# 2. GRAPH CONVOLUTIONAL NETWORK (GCN)
# ════════════════════════════════════════════════════════

class GCNBaseline(nn.Module):
    """
    GCN baseline (NO attention, unlike GAT)
    
    This is the key comparison for GAT - does attention help?
    """
    
    def __init__(self,
                 num_nodes: int = 4200,
                 in_channels: int = 64,
                 hidden_channels: int = 128,
                 num_layers: int = 3,
                 dropout: float = 0.3):
        super().__init__()
        
        self.num_nodes = num_nodes
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        
        # Node embeddings
        self.node_embedding = nn.Embedding(num_nodes, in_channels)
        
        # GCN layers
        self.convs = nn.ModuleList()
        self.convs.append(GCNConv(in_channels, hidden_channels))
        
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_channels, hidden_channels))
        
        self.convs.append(GCNConv(hidden_channels, 64))
        
        # Output layer
        self.output = nn.Sequential(
            nn.Linear(128, 64),  # person + vacancy = 128
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self,
                node_ids: torch.Tensor,
                edge_index: torch.Tensor,
                person_indices: torch.Tensor,
                vacancy_indices: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            node_ids: [num_nodes] - Node IDs
            edge_index: [2, num_edges] - Graph edges
            person_indices: [batch] - Person node indices
            vacancy_indices: [batch] - Vacancy node indices
            
        Returns:
            output: [batch, 1] - Match probability
        """
        # Initial embeddings
        x = self.node_embedding(node_ids)
        
        # GCN layers
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.relu(x)
                x = self.dropout(x)
        
        # Extract person and vacancy embeddings
        person_emb = x[person_indices]
        vacancy_emb = x[vacancy_indices]
        
        # Concatenate and predict
        combined = torch.cat([person_emb, vacancy_emb], dim=-1)
        output = self.output(combined)
        
        return output
    
    def get_num_parameters(self) -> int:
        """Get total number of trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ════════════════════════════════════════════════════════
# 3. GraphSAGE
# ════════════════════════════════════════════════════════

class GraphSAGEBaseline(nn.Module):
    """
    GraphSAGE baseline - alternative graph model
    """
    
    def __init__(self,
                 num_nodes: int = 4200,
                 in_channels: int = 64,
                 hidden_channels: int = 128,
                 num_layers: int = 3,
                 dropout: float = 0.3):
        super().__init__()
        
        self.num_nodes = num_nodes
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        
        # Node embeddings
        self.node_embedding = nn.Embedding(num_nodes, in_channels)
        
        # SAGEConv layers
        self.convs = nn.ModuleList()
        self.convs.append(SAGEConv(in_channels, hidden_channels))
        
        for _ in range(num_layers - 2):
            self.convs.append(SAGEConv(hidden_channels, hidden_channels))
        
        self.convs.append(SAGEConv(hidden_channels, 64))
        
        # Output layer
        self.output = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self,
                node_ids: torch.Tensor,
                edge_index: torch.Tensor,
                person_indices: torch.Tensor,
                vacancy_indices: torch.Tensor) -> torch.Tensor:
        """Forward pass"""
        x = self.node_embedding(node_ids)
        
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.relu(x)
                x = self.dropout(x)
        
        person_emb = x[person_indices]
        vacancy_emb = x[vacancy_indices]
        
        combined = torch.cat([person_emb, vacancy_emb], dim=-1)
        output = self.output(combined)
        
        return output
    
    def get_num_parameters(self) -> int:
        """Get total number of trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ════════════════════════════════════════════════════════
# 4. XGBoost wrapper
# ════════════════════════════════════════════════════════

class XGBoostModel:
    """
    XGBoost baseline (non-neural)
    
    This is the simplest baseline - tree-based model
    """
    
    def __init__(self, config: Dict = None):
        """Initialize XGBoost classifier"""
        if config is None:
            config = {
                'n_estimators': 200,
                'max_depth': 5,
                'learning_rate': 0.05,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'random_state': 42
            }
        
        self.model = xgb.XGBClassifier(**config)
    
    def fit(self, X_train, y_train, X_val=None, y_val=None):
        """Train XGBoost model"""
        if X_val is not None and y_val is not None:
            eval_set = [(X_train, y_train), (X_val, y_val)]
            self.model.fit(
                X_train, y_train,
                eval_set=eval_set,
                verbose=False
            )
        else:
            self.model.fit(X_train, y_train)
        
        return self
    
    def predict(self, X):
        """Predict class labels"""
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Predict class probabilities"""
        return self.model.predict_proba(X)[:, 1]
    
    def get_feature_importance(self):
        """Get feature importances"""
        return self.model.feature_importances_


# ════════════════════════════════════════════════════════
# Factory functions
# ════════════════════════════════════════════════════════

def create_feedforward_model(config: Dict, device: torch.device) -> FeedforwardNN:
    """Create feedforward NN from config"""
    ff_config = config['baselines']['feedforward']
    
    model = FeedforwardNN(
        input_dim=config['dataset']['total_features'],
        hidden_dims=ff_config['hidden_layers'],
        dropout=ff_config['dropout'][0]
    ).to(device)
    
    print(f"✅ Created Feedforward NN")
    print(f"   Parameters: {model.get_num_parameters():,}")
    
    return model


def create_gcn_model(config: Dict, device: torch.device) -> GCNBaseline:
    """Create GCN baseline from config"""
    gcn_config = config['baselines']['gcn']
    graph_config = config['graph']
    
    model = GCNBaseline(
        num_nodes=graph_config['num_nodes'],
        in_channels=64,
        hidden_channels=gcn_config['hidden_channels'],
        num_layers=gcn_config['num_layers'],
        dropout=gcn_config['dropout']
    ).to(device)
    
    print(f"✅ Created GCN baseline")
    print(f"   Parameters: {model.get_num_parameters():,}")
    
    return model


def create_graphsage_model(config: Dict, device: torch.device) -> GraphSAGEBaseline:
    """Create GraphSAGE baseline from config"""
    graph_config = config['graph']
    
    model = GraphSAGEBaseline(
        num_nodes=graph_config['num_nodes'],
        in_channels=64,
        hidden_channels=128,
        num_layers=3,
        dropout=0.3
    ).to(device)
    
    print(f"✅ Created GraphSAGE baseline")
    print(f"   Parameters: {model.get_num_parameters():,}")
    
    return model


def create_xgboost_model(config: Dict) -> XGBoostModel:
    """Create XGBoost model from config"""
    xgb_config = config['baselines']['xgboost']
    
    model = XGBoostModel(xgb_config)
    
    print(f"✅ Created XGBoost baseline")
    
    return model


# Example usage
if __name__ == '__main__':
    # Test models
    print("Testing baseline models...\n")
    
    # Feedforward NN
    ff_model = FeedforwardNN(input_dim=40, hidden_dims=[128, 64, 32])
    print(f"FeedforwardNN parameters: {ff_model.get_num_parameters():,}")
    
    # Test forward
    x = torch.randn(32, 40)
    output = ff_model(x)
    print(f"  Output shape: {output.shape}\n")
    
    # GCN
    gcn_model = GCNBaseline(num_nodes=4200)
    print(f"GCN parameters: {gcn_model.get_num_parameters():,}")
    
    # Test forward
    node_ids = torch.arange(4200)
    edge_index = torch.randint(0, 4200, (2, 1000))
    person_idx = torch.randint(0, 2000, (32,))
    vacancy_idx = torch.randint(2000, 3500, (32,))
    output = gcn_model(node_ids, edge_index, person_idx, vacancy_idx)
    print(f"  Output shape: {output.shape}\n")
    
    print("✅ All baseline models working!")
