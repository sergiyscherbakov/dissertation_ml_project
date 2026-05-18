"""
Data loader for converting tabular CSV data to PyTorch Geometric graphs

This module:
- Loads CSV files (train.csv, validation.csv, test.csv)
- Constructs bipartite graph: candidates <-> vacancies
- Creates PyTorch Geometric Data objects
- Provides DataLoader for batching
"""

import torch
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, List
from torch_geometric.data import Data, Batch
from torch_geometric.loader import DataLoader as PyGDataLoader


class CandidateVacancyDataset:
    """
    Dataset for candidate-vacancy matching as a graph

    Graph structure:
    - Nodes: candidates (0-1999) + vacancies (2000-3499) = 3500 nodes
    - Edges: candidate-vacancy pairs based on data rows
    - Features: node embeddings (initialized randomly, then learned)
    - Labels: match (1) or no match (0)
    """

    def __init__(self, csv_path: str, num_candidates: int = 2000,
                 num_vacancies: int = 1500, feature_dim: int = 64):
        """
        Initialize dataset

        Args:
            csv_path: Path to CSV file (train.csv, validation.csv, or test.csv)
            num_candidates: Maximum number of unique candidates
            num_vacancies: Maximum number of unique vacancies
            feature_dim: Dimension of node features
        """
        self.csv_path = Path(csv_path)
        self.num_candidates = num_candidates
        self.num_vacancies = num_vacancies
        self.feature_dim = feature_dim
        self.num_nodes = num_candidates + num_vacancies

        # Load data
        print(f"Loading data from {csv_path}...")
        self.df = pd.read_csv(csv_path)
        print(f"  Loaded {len(self.df)} rows")

        # Map candidate/vacancy IDs to node indices
        self.candidate_to_idx = {}
        self.vacancy_to_idx = {}

        self._build_mappings()

    def _build_mappings(self):
        """Build mappings from candidate/vacancy IDs to node indices"""
        unique_candidates = self.df['candidate_id'].unique()
        unique_vacancies = self.df['vacancy_id'].unique()

        # Candidates: indices 0 to num_candidates-1
        for i, cand_id in enumerate(unique_candidates[:self.num_candidates]):
            self.candidate_to_idx[cand_id] = i

        # Vacancies: indices num_candidates to num_candidates+num_vacancies-1
        for i, vac_id in enumerate(unique_vacancies[:self.num_vacancies]):
            self.vacancy_to_idx[vac_id] = self.num_candidates + i

        print(f"  Mapped {len(self.candidate_to_idx)} candidates")
        print(f"  Mapped {len(self.vacancy_to_idx)} vacancies")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int) -> Data:
        """
        Get a single data point as PyTorch Geometric Data object

        Returns:
            Data object with:
            - x: node features [num_nodes, feature_dim]
            - edge_index: edges [2, num_edges]
            - y: label (0 or 1)
            - person_idx: candidate node index
            - vacancy_idx: vacancy node index
        """
        row = self.df.iloc[idx]

        # Get candidate and vacancy indices
        cand_id = row['candidate_id']
        vac_id = row['vacancy_id']

        # Skip if not in mappings
        if cand_id not in self.candidate_to_idx or vac_id not in self.vacancy_to_idx:
            # Return dummy data
            return self._get_dummy_data()

        person_idx = self.candidate_to_idx[cand_id]
        vacancy_idx = self.vacancy_to_idx[vac_id]

        # Create node features (simple: random init for now, will be learned)
        # In practice, you can initialize with tabular features
        node_features = torch.randn(self.num_nodes, self.feature_dim)

        # Create edge: bidirectional edge between candidate and vacancy
        edge_index = torch.tensor([
            [person_idx, vacancy_idx],
            [vacancy_idx, person_idx]
        ], dtype=torch.long).t()

        # Label
        label = torch.tensor(row['match_label'], dtype=torch.long)

        # Create Data object
        data = Data(
            x=node_features,
            edge_index=edge_index,
            y=label,
            person_idx=torch.tensor([person_idx], dtype=torch.long),
            vacancy_idx=torch.tensor([vacancy_idx], dtype=torch.long),
            num_nodes=self.num_nodes
        )

        return data

    def _get_dummy_data(self) -> Data:
        """Return dummy data for skipped rows"""
        return Data(
            x=torch.randn(self.num_nodes, self.feature_dim),
            edge_index=torch.tensor([[0], [1]], dtype=torch.long),
            y=torch.tensor(0, dtype=torch.long),
            person_idx=torch.tensor([0], dtype=torch.long),
            vacancy_idx=torch.tensor([self.num_candidates], dtype=torch.long),
            num_nodes=self.num_nodes
        )


class GraphDataset:
    """
    Complete graph dataset with all edges

    This version creates a single large graph with all candidates and vacancies,
    and all edges from the CSV data.
    """

    def __init__(self, csv_path: str, num_candidates: int = 2000,
                 num_vacancies: int = 1500, feature_dim: int = 64):
        """Initialize complete graph dataset"""
        self.csv_path = Path(csv_path)
        self.num_candidates = num_candidates
        self.num_vacancies = num_vacancies
        self.feature_dim = feature_dim
        self.num_nodes = num_candidates + num_vacancies

        # Load data
        print(f"Loading data from {csv_path}...")
        self.df = pd.read_csv(csv_path)
        print(f"  Loaded {len(self.df)} rows")

        # Build graph
        self.graph_data = self._build_complete_graph()

    def _build_complete_graph(self) -> Data:
        """Build complete graph with all nodes and edges"""
        # Create mappings
        unique_candidates = self.df['candidate_id'].unique()
        unique_vacancies = self.df['vacancy_id'].unique()

        candidate_to_idx = {}
        vacancy_to_idx = {}

        for i, cand_id in enumerate(unique_candidates[:self.num_candidates]):
            candidate_to_idx[cand_id] = i

        for i, vac_id in enumerate(unique_vacancies[:self.num_vacancies]):
            vacancy_to_idx[vac_id] = self.num_candidates + i

        # Initialize node features (random for now)
        node_features = torch.randn(self.num_nodes, self.feature_dim)

        # Build edges from all rows
        edges = []
        labels = []
        person_indices = []
        vacancy_indices = []

        for idx, row in self.df.iterrows():
            cand_id = row['candidate_id']
            vac_id = row['vacancy_id']

            if cand_id in candidate_to_idx and vac_id in vacancy_to_idx:
                person_idx = candidate_to_idx[cand_id]
                vacancy_idx = vacancy_to_idx[vac_id]

                # Add bidirectional edge
                edges.append([person_idx, vacancy_idx])
                edges.append([vacancy_idx, person_idx])

                labels.append(row['match_label'])
                person_indices.append(person_idx)
                vacancy_indices.append(vacancy_idx)

        # Convert to tensors
        edge_index = torch.tensor(edges, dtype=torch.long).t()

        print(f"  Created graph: {self.num_nodes} nodes, {edge_index.shape[1]} edges")

        # Create node IDs
        node_ids = torch.arange(self.num_nodes, dtype=torch.long)

        # Store as Data object
        graph_data = Data(
            x=node_features,
            edge_index=edge_index,
            node_ids=node_ids,
            num_nodes=self.num_nodes
        )

        # Store sample info separately
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.person_indices = torch.tensor(person_indices, dtype=torch.long)
        self.vacancy_indices = torch.tensor(vacancy_indices, dtype=torch.long)

        return graph_data

    def __len__(self):
        return len(self.labels)

    def get_batch(self, indices: List[int]) -> Data:
        """
        Get a batch of samples

        Args:
            indices: List of sample indices

        Returns:
            Data object with selected samples
        """
        batch_labels = self.labels[indices]
        batch_person_idx = self.person_indices[indices]
        batch_vacancy_idx = self.vacancy_indices[indices]

        # Create batch data
        data = Data(
            node_ids=self.graph_data.node_ids,
            edge_index=self.graph_data.edge_index,
            y=batch_labels,
            person_indices=batch_person_idx,
            vacancy_indices=batch_vacancy_idx,
            num_nodes=self.num_nodes
        )

        return data


def create_dataloaders(data_dir: str = 'data/processed/tabular',
                       batch_size: int = 32,
                       num_workers: int = 0) -> Tuple[PyGDataLoader, PyGDataLoader, PyGDataLoader]:
    """
    Create train, validation, and test dataloaders

    Args:
        data_dir: Directory containing CSV files
        batch_size: Batch size
        num_workers: Number of workers for data loading

    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    data_path = Path(data_dir)

    print("\n" + "="*60)
    print("CREATING DATALOADERS")
    print("="*60 + "\n")

    # Create datasets
    train_dataset = CandidateVacancyDataset(data_path / 'train.csv')
    val_dataset = CandidateVacancyDataset(data_path / 'validation.csv')
    test_dataset = CandidateVacancyDataset(data_path / 'test.csv')

    # Create dataloaders
    train_loader = PyGDataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )

    val_loader = PyGDataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    test_loader = PyGDataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    print(f"✅ Dataloaders created")
    print(f"   Train batches: {len(train_loader)}")
    print(f"   Val batches: {len(val_loader)}")
    print(f"   Test batches: {len(test_loader)}")

    return train_loader, val_loader, test_loader


def create_graph_datasets(data_dir: str = 'data/processed/tabular') -> Tuple[GraphDataset, GraphDataset, GraphDataset]:
    """
    Create complete graph datasets (alternative approach)

    This approach creates single large graphs instead of per-sample graphs

    Args:
        data_dir: Directory containing CSV files

    Returns:
        Tuple of (train_dataset, val_dataset, test_dataset)
    """
    data_path = Path(data_dir)

    print("\n" + "="*60)
    print("CREATING GRAPH DATASETS")
    print("="*60 + "\n")

    train_dataset = GraphDataset(data_path / 'train.csv')
    val_dataset = GraphDataset(data_path / 'validation.csv')
    test_dataset = GraphDataset(data_path / 'test.csv')

    print(f"\n✅ Graph datasets created")

    return train_dataset, val_dataset, test_dataset


# Example usage
if __name__ == '__main__':
    # Test dataloaders
    print("Testing data loaders...\n")

    # Create dataloaders
    train_loader, val_loader, test_loader = create_dataloaders(
        data_dir='data/processed/tabular',
        batch_size=32
    )

    # Test batch
    print("\nTesting batch loading...")
    for batch in train_loader:
        print(f"  Batch:")
        print(f"    Node features: {batch.x.shape if hasattr(batch, 'x') else 'N/A'}")
        print(f"    Edge index: {batch.edge_index.shape if hasattr(batch, 'edge_index') else 'N/A'}")
        print(f"    Labels: {batch.y.shape if hasattr(batch, 'y') else 'N/A'}")
        break

    print("\n✅ Data loaders working!")
