import torch
import torch.nn as nn
from typing import List, Optional, Dict

class MLPHead(nn.Module):
    def __init__(self, in_dim: int, hidden: List[int], dropout: float):
        super().__init__()
        layers = []
        dims = [in_dim] + hidden
        for i in range(len(dims) - 1):
            layers += [
                nn.Linear(dims[i], dims[i + 1]),
                nn.GELU(),
                nn.Dropout(dropout),
            ]
        self.trunk = nn.Sequential(*layers)

    def forward(self, x):
        return self.trunk(x)

class DistanceEstimator(nn.Module):
    """
    MLP trunk + two classification heads:
      - dist_head -> n_dist_bins
      - conf_head -> n_conf_bins
    """
    def __init__(self, in_dim: int, hidden: List[int], dropout: float, n_dist: int, n_conf: int):
        super().__init__()
        self.backbone = MLPHead(in_dim, hidden, dropout)
        last_dim = hidden[-1] if len(hidden) > 0 else in_dim
        self.dist_head = nn.Linear(last_dim, n_dist)
        self.conf_head = nn.Linear(last_dim, n_conf)

    def forward(self, x):
        z = self.backbone(x)
        dist_logits = self.dist_head(z)
        conf_logits = self.conf_head(z)
        return dist_logits, conf_logits
