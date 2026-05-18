"""Helper functions for dissertation project"""

import random
import numpy as np
import torch
import yaml
from pathlib import Path
from typing import Dict, Any


def set_seed(seed: int = 42):
    """
    Set random seed for reproducibility
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_config(config_path: str = 'configs/config.yaml') -> Dict[str, Any]:
    """
    Load configuration from YAML file
    
    Args:
        config_path: Path to config file
        
    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def get_device(prefer_gpu: bool = True) -> torch.device:
    """
    Get computation device (GPU or CPU)
    
    Args:
        prefer_gpu: Whether to prefer GPU if available
        
    Returns:
        torch.device object
    """
    if prefer_gpu and torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("Using CPU")
    
    return device


def calculate_ees(experiences: list, endorsements: int, 
                   skills: list, config: Dict[str, Any]) -> float:
    """
    Calculate Experience Equivalence Score (EES) using nonlinear model
    
    Args:
        experiences: List of experience dicts with keys:
                    - 'type': 'internship', 'project', 'commercial', etc.
                    - 'duration_months': int
                    - 'intensity': float (0-1)
                    - 'years_ago': float
        endorsements: Number of endorsements
        skills: List of skills (for synergy detection)
        config: Configuration dictionary with EES parameters
        
    Returns:
        EES score (equivalent years of commercial experience)
    """
    ees_config = config['ees_model']
    
    # 1. BASE EXPERIENCE (logarithmic growth)
    base = 0.0
    for exp in experiences:
        exp_type = exp.get('type', 'university_project')
        duration = exp.get('duration_months', 0)
        intensity = exp.get('intensity', 1.0)
        
        weight = ees_config['weights'].get(exp_type, 0.3)
        
        # Logarithmic: first months matter more
        contribution = weight * intensity * np.log(1 + duration)
        base += contribution
    
    # 2. ENDORSEMENT FACTOR (exponential saturation)
    end_config = ees_config['endorsement']
    endorsement_factor = (end_config['base'] + 
                         end_config['multiplier'] * 
                         (1 - np.exp(-end_config['decay_rate'] * endorsements)))
    
    # 3. SYNERGY SCORE (skill complementarity)
    synergy = 1.0
    skills_set = set(skills)
    
    # Backend stack
    if {'Python', 'Django', 'PostgreSQL'}.issubset(skills_set):
        synergy *= ees_config['synergy']['backend_stack']
    
    # ML stack
    if {'Python', 'TensorFlow', 'Machine Learning'}.issubset(skills_set) or \
       {'Python', 'PyTorch', 'Machine Learning'}.issubset(skills_set):
        synergy *= ees_config['synergy']['ml_stack']
    
    # Blockchain stack
    if {'Solidity', 'Web3', 'Blockchain'}.issubset(skills_set):
        synergy *= ees_config['synergy']['blockchain_stack']
    
    # 4. TIME DECAY (exponential decay)
    if experiences:
        recent_exp = min(exp.get('years_ago', 0) for exp in experiences)
        time_decay = np.exp(-ees_config['time_decay_rate'] * recent_exp)
    else:
        time_decay = 1.0
    
    # 5. THRESHOLD BONUS (sigmoid for 2-year threshold)
    threshold_bonus = 1.0
    if base > 1.5:
        threshold_bonus = 1 + 0.2 / (1 + np.exp(-5 * (base - 2.0)))
    
    # FINAL EES CALCULATION (nonlinear combination)
    ees = (base ** 0.8) * endorsement_factor * synergy * time_decay * threshold_bonus
    
    # Cap at 5 years
    ees = min(ees, 5.0)
    
    return ees


def create_directory_structure():
    """Create necessary directories if they don't exist"""
    dirs = [
        'data/processed/tabular',
        'data/processed/graph',
        'data/raw',
        'models/gat',
        'models/baseline',
        'results',
        'logs'
    ]
    
    for dir_path in dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
    
    print("✅ Directory structure created")
