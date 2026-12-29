"""Specialized Heads: Latent Aerothermal States and Component Health Vectors.

Head 1 (LatentStateHead):
  Predicts unmeasured internal aerothermal states [Tt4 (TIT), Pt4, m_dot_a].
  Uses positive-bounded softplus or linear projection with physical offsets.

Head 2 (HealthDegradationHead):
  Predicts component degradation parameters [Delta_eta_c, Delta_Gamma_c, Delta_eta_t, Delta_eps_rec].
  Uses Tanh activation scaled by physical degradation envelopes (+/- 15%, +/- 10%, +/- 10%, +/- 15%).
"""
from typing import List, Optional, Tuple
import torch
import torch.nn as nn


class LatentStateHead(nn.Module):
    """Head 1: Predicts unmeasured internal aerothermal states [Tt4 (TIT), Pt4, m_dot_a]."""
    def __init__(
        self,
        in_features: int = 128,
        hidden_dims: Optional[List[int]] = None,
        out_features: int = 3,
        use_layer_norm: bool = True,
        # Default physical anchors: Tt4 ~ 1300 K, Pt4 ~ 2.5 bar, m_dot_a ~ 0.050 kg/s
        base_anchors: Optional[Tuple[float, float, float]] = (1300.0, 2.5, 0.050),
        scale_spans: Optional[Tuple[float, float, float]] = (300.0, 1.5, 0.035)
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [64]

        layers = []
        prev_dim = in_features
        for dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, dim))
            if use_layer_norm:
                layers.append(nn.LayerNorm(dim))
            layers.append(nn.SiLU())
            prev_dim = dim
        
        layers.append(nn.Linear(prev_dim, out_features))
        self.net = nn.Sequential(*layers)

        # Register anchors for stable dimensional output: out = base + scale * tanh(raw)
        if base_anchors is not None and scale_spans is not None:
            self.register_buffer("base_anchors", torch.tensor(base_anchors, dtype=torch.float32))
            self.register_buffer("scale_spans", torch.tensor(scale_spans, dtype=torch.float32))
            self.use_anchors = True
        else:
            self.use_anchors = False

    def set_anchors(
        self,
        base_anchors: Tuple[float, float, float],
        scale_spans: Tuple[float, float, float]
    ):
        """Dynamically re-calibrates latent output anchors (e.g. for engine class upgrade)."""
        base_tensor = torch.tensor(base_anchors, dtype=torch.float32, device=self.base_anchors.device)
        span_tensor = torch.tensor(scale_spans, dtype=torch.float32, device=self.scale_spans.device)
        self.base_anchors.copy_(base_tensor)
        self.scale_spans.copy_(span_tensor)
        self.use_anchors = True

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        """Maps shared trunk features to physical latent states.
        
        Args:
            feat: Latent feature tensor [B, in_features]
            
        Returns:
            Latent states [B, 3] representing [Tt4 (K), Pt4 (bar), m_dot_a (kg/s)]
        """
        raw = self.net(feat)
        if self.use_anchors:
            return self.base_anchors + self.scale_spans * torch.tanh(raw)
        return raw


class HealthDegradationHead(nn.Module):
    """Head 2: Predicts component health parameters [Delta_eta_c, Delta_Gamma_c, Delta_eta_t, Delta_eps_rec]."""
    def __init__(
        self,
        in_features: int = 128,
        hidden_dims: Optional[List[int]] = None,
        out_features: int = 4,
        scaling_factors: Optional[List[float]] = None,
        use_layer_norm: bool = True
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [64]
        if scaling_factors is None:
            scaling_factors = [0.15, 0.10, 0.10, 0.15]

        layers = []
        prev_dim = in_features
        for dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, dim))
            if use_layer_norm:
                layers.append(nn.LayerNorm(dim))
            layers.append(nn.SiLU())
            prev_dim = dim
        
        layers.append(nn.Linear(prev_dim, out_features))
        self.net = nn.Sequential(*layers)
        
        self.register_buffer("scaling_factors", torch.tensor(scaling_factors, dtype=torch.float32))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        """Maps shared trunk features to bounded component health degradation.
        
        Args:
            feat: Latent feature tensor [B, in_features]
            
        Returns:
            Health degradation vector [B, 4] bounded by +/- scaling factors:
            [d_eta_c, d_Gamma_c, d_eta_t, d_eps_rec]
        """
        raw = self.net(feat)
        return self.scaling_factors * torch.tanh(raw)
