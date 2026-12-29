"""Shared Representation Trunk for Dual-Head Architecture.

Architecture: 4-layer fully connected network with LayerNorm and SiLU non-linearities.
Processes observable inputs z into a shared latent representation.
"""
from typing import List, Optional
import torch
import torch.nn as nn


class SharedRepresentationTrunk(nn.Module):
    """4-layer dense trunk with LayerNorm and SiLU non-linearities."""
    def __init__(
        self,
        in_features: int = 7,
        hidden_dims: Optional[List[int]] = None,
        dropout: float = 0.0,
        use_layer_norm: bool = True
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 128, 128, 128]
        
        layers = []
        prev_dim = in_features
        for dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, dim))
            if use_layer_norm:
                layers.append(nn.LayerNorm(dim))
            layers.append(nn.SiLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            prev_dim = dim
            
        self.net = nn.Sequential(*layers)
        self.out_dim = prev_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through representation trunk.
        
        Args:
            x: Input tensor [batch_size, in_features]
            
        Returns:
            Latent features [batch_size, out_dim]
        """
        return self.net(x)
