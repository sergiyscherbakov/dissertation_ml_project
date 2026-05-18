"""
Graph Attention Network (GAT) for candidate-vacancy matching

This is the main model for the dissertation:
- Multi-head attention mechanism
- Multi-head output for interpretability
- Learnable aggregation weights
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from typing import Tuple, Dict


class SkillsMatchingGAT(nn.Module):
    """
    GAT model for matching candidates to vacancies
    
    Features:
    - 3-layer GAT with multi-head attention
    - Multi-head output (skills, experience, endorsements, education)
    - Learnable aggregation of outputs
    - Returns attention weights for interpretability
    """
    
    def __init__(self,
                 num_nodes: int,
                 in_channels: int = 64,
                 hidden_channels: int = 128,
                 num_heads: int = 8,
                 dropout: float = 0.3):
        """
        Initialize GAT model
        
        Args:
            num_nodes: Total number of nodes in graph
            in_channels: Input feature dimension
            hidden_channels: Hidden layer dimension
            num_heads: Number of attention heads
            dropout: Dropout rate
        """
        super().__init__()
        
        self.num_nodes = num_nodes
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.num_heads = num_heads
        self.dropout = dropout
        
        # Node embeddings (learnable)
        self.node_embedding = nn.Embedding(num_nodes, in_channels)
        
        # GAT Layer 1: in_channels -> hidden_channels with num_heads
        self.gat1 = GATConv(
            in_channels=in_channels,
            out_channels=hidden_channels,
            heads=num_heads,
            dropout=dropout,
            concat=True  # Concatenate attention heads
        )
        # Output: [num_nodes, hidden_channels * num_heads]
        
        # GAT Layer 2: (hidden_channels * num_heads) -> hidden_channels with num_heads
        self.gat2 = GATConv(
            in_channels=hidden_channels * num_heads,
            out_channels=hidden_channels,
            heads=num_heads,
            dropout=dropout,
            concat=True
        )
        # Output: [num_nodes, hidden_channels * num_heads]
        
        # GAT Layer 3 (final): (hidden_channels * num_heads) -> 64 with 1 head
        self.gat3 = GATConv(
            in_channels=hidden_channels * num_heads,
            out_channels=64,
            heads=1,
            dropout=dropout,
            concat=False  # Don't concatenate (only 1 head)
        )
        # Output: [num_nodes, 64]
        
        # ════════════════════════════════════════════
        # MULTI-HEAD OUTPUT (key innovation!)
        # ════════════════════════════════════════════
        combined_dim = 64 * 2  # person embedding + vacancy embedding
        
        # Head 1: Skills matching
        self.skills_head = nn.Sequential(
            nn.Linear(combined_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
        # Head 2: Experience evaluation
        self.experience_head = nn.Sequential(
            nn.Linear(combined_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
        # Head 3: Endorsement quality
        self.endorsement_head = nn.Sequential(
            nn.Linear(combined_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
        # Head 4: Education level
        self.education_head = nn.Sequential(
            nn.Linear(combined_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
        # Learnable aggregation weights
        self.head_weights = nn.Parameter(torch.ones(4))
        
        self.dropout_layer = nn.Dropout(dropout)
    
    def forward(self,
                node_ids: torch.Tensor,
                edge_index: torch.Tensor,
                person_indices: torch.Tensor,
                vacancy_indices: torch.Tensor,
                return_attention_weights: bool = False) -> Tuple[torch.Tensor, Dict]:
        """
        Forward pass through GAT

        Args:
            node_ids: [num_nodes] - Node IDs or node features [num_nodes, in_channels]
            edge_index: [2, num_edges] - Graph edges
            person_indices: [batch] - Indices of person nodes
            vacancy_indices: [batch] - Indices of vacancy nodes
            return_attention_weights: Whether to return attention weights

        Returns:
            final_score: [batch, 1] - Match probability
            details: Dict with individual scores and attention weights
        """
        # Get initial node embeddings
        # If node_ids is 2D, it's already features; otherwise embed
        if node_ids.dim() == 2:
            x = node_ids  # [num_nodes, in_channels] - already features
        else:
            x = self.node_embedding(node_ids)  # [num_nodes, in_channels]
        
        # ════════════════════════════════════════════
        # GAT MESSAGE PASSING
        # ════════════════════════════════════════════
        
        # Layer 1
        if return_attention_weights:
            x, (edge_index_1, alpha_1) = self.gat1(
                x, edge_index, return_attention_weights=True
            )
        else:
            x = self.gat1(x, edge_index)
        
        x = F.elu(x)
        x = self.dropout_layer(x)
        
        # Layer 2
        if return_attention_weights:
            x, (edge_index_2, alpha_2) = self.gat2(
                x, edge_index, return_attention_weights=True
            )
        else:
            x = self.gat2(x, edge_index)
        
        x = F.elu(x)
        x = self.dropout_layer(x)
        
        # Layer 3 (final)
        if return_attention_weights:
            x, (edge_index_3, alpha_3) = self.gat3(
                x, edge_index, return_attention_weights=True
            )
        else:
            x = self.gat3(x, edge_index)
        
        # Now x = [num_nodes, 64] - final node embeddings
        
        # ════════════════════════════════════════════
        # EXTRACT EMBEDDINGS FOR PERSON AND VACANCY
        # ════════════════════════════════════════════
        person_emb = x[person_indices]      # [batch, 64]
        vacancy_emb = x[vacancy_indices]    # [batch, 64]
        
        # Concatenate person and vacancy embeddings
        combined = torch.cat([person_emb, vacancy_emb], dim=-1)  # [batch, 128]
        
        # ════════════════════════════════════════════
        # MULTI-HEAD PREDICTIONS
        # ════════════════════════════════════════════
        skills_score = self.skills_head(combined)           # [batch, 1]
        experience_score = self.experience_head(combined)   # [batch, 1]
        endorsement_score = self.endorsement_head(combined) # [batch, 1]
        education_score = self.education_head(combined)     # [batch, 1]
        
        # Stack all scores
        all_scores = torch.cat([
            skills_score,
            experience_score,
            endorsement_score,
            education_score
        ], dim=-1)  # [batch, 4]
        
        # ════════════════════════════════════════════
        # LEARNED WEIGHTED AGGREGATION
        # ════════════════════════════════════════════
        weights = F.softmax(self.head_weights, dim=0)  # [4], sum=1
        
        # Weighted sum
        final_score = torch.sum(
            all_scores * weights.unsqueeze(0), 
            dim=-1, 
            keepdim=True
        )  # [batch, 1]
        
        # ════════════════════════════════════════════
        # PREPARE RETURN DICTIONARY
        # ════════════════════════════════════════════
        details = {
            'skills': skills_score.squeeze(),
            'experience': experience_score.squeeze(),
            'endorsements': endorsement_score.squeeze(),
            'education': education_score.squeeze(),
            'weights': weights.detach().cpu().numpy()
        }
        
        if return_attention_weights:
            details['attention'] = {
                'layer1': (edge_index_1, alpha_1),
                'layer2': (edge_index_2, alpha_2),
                'layer3': (edge_index_3, alpha_3)
            }
        
        return final_score, details
    
    def get_num_parameters(self) -> int:
        """Get total number of trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def create_gat_model(config: Dict) -> SkillsMatchingGAT:
    """
    Factory function to create GAT model from config
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Initialized GAT model
    """
    gat_config = config['gat']
    graph_config = config['graph']
    
    model = SkillsMatchingGAT(
        num_nodes=graph_config['num_nodes'],
        in_channels=gat_config['in_channels'],
        hidden_channels=gat_config['hidden_channels'],
        num_heads=gat_config['num_heads'],
        dropout=gat_config['dropout']
    )
    
    print(f"✅ GAT Model created")
    print(f"   Total parameters: {model.get_num_parameters():,}")
    
    return model


if __name__ == '__main__':
    # Test model creation
    model = SkillsMatchingGAT(
        num_nodes=4200,
        in_channels=64,
        hidden_channels=128,
        num_heads=8,
        dropout=0.3
    )
    
    print(f"Model created successfully!")
    print(f"Total parameters: {model.get_num_parameters():,}")
    
    # Test forward pass
    batch_size = 32
    num_nodes = 4200
    num_edges = 1000
    
    node_ids = torch.arange(num_nodes)
    edge_index = torch.randint(0, num_nodes, (2, num_edges))
    person_indices = torch.randint(0, 2000, (batch_size,))
    vacancy_indices = torch.randint(2000, 3500, (batch_size,))
    
    output, details = model(node_ids, edge_index, person_indices, vacancy_indices)
    
    print(f"\nForward pass successful!")
    print(f"Output shape: {output.shape}")
    print(f"Skills score shape: {details['skills'].shape}")
    print(f"Aggregation weights: {details['weights']}")
