"""Models package for dissertation project"""

from .gat_model import SkillsMatchingGAT, create_gat_model
from .baseline_models import (
    FeedforwardNN,
    GCNBaseline,
    GraphSAGEBaseline,
    XGBoostModel,
    create_feedforward_model,
    create_gcn_model,
    create_graphsage_model,
    create_xgboost_model
)

__all__ = [
    'SkillsMatchingGAT',
    'create_gat_model',
    'FeedforwardNN',
    'GCNBaseline',
    'GraphSAGEBaseline',
    'XGBoostModel',
    'create_feedforward_model',
    'create_gcn_model',
    'create_graphsage_model',
    'create_xgboost_model'
]
