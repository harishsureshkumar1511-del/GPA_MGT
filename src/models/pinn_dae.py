"""Master DualHeadMGT_PINN Composite Module.

Integrates:
  1. SharedRepresentationTrunk: Deep feature extractor with LayerNorm and SiLU.
  2. LatentStateHead: Unmeasured aerothermal states [Tt4, Pt4, m_dot_a].
  3. HealthDegradationHead: Bounded component degradation parameters [d_eta_c, d_Gamma_c, d_eta_t, d_eps_rec].
"""
from typing import Any, Dict, Optional, Tuple, Union
import os
import yaml
import torch
import torch.nn as nn

from .trunk import SharedRepresentationTrunk
from .heads import LatentStateHead, HealthDegradationHead


class DualHeadMGT_PINN(nn.Module):
    """Integrates Trunk, Head 1 (Latent), Head 2 (Health), and Optional Input Normalization."""
    def __init__(
        self,
        config: Optional[Union[str, dict]] = None,
        engine_profile: Optional[Union[Any, str]] = None,
        in_features: int = 7,
        trunk_hidden_dims: Optional[list] = None,
        head_hidden_dims: Optional[list] = None,
        use_layer_norm: bool = True,
        dropout: float = 0.0,
        scaling_factors: Optional[list] = None,
        latent_base_anchors: Optional[Tuple[float, float, float]] = None,
        latent_scale_spans: Optional[Tuple[float, float, float]] = None
    ):
        super().__init__()
        
        # Resolve engine profile if specified
        resolved_profile = None
        if engine_profile is not None:
            from src.physics.engine_profile import EngineProfile
            if isinstance(engine_profile, EngineProfile):
                resolved_profile = engine_profile
            elif isinstance(engine_profile, str):
                resolved_profile = EngineProfile.get_profile(engine_profile)

        # Load configuration if provided as a YAML file path or dict
        if isinstance(config, str):
            if os.path.exists(config):
                with open(config, "r", encoding="utf-8") as f:
                    cfg = yaml.safe_load(f)
                net_cfg = cfg.get("network", {})
                in_features = net_cfg.get("input_dim", in_features)
                trunk_cfg = net_cfg.get("trunk", {})
                trunk_hidden_dims = trunk_cfg.get("hidden_dims", [128, 128, 128, 128])
                use_layer_norm = trunk_cfg.get("use_layer_norm", True)
                dropout = trunk_cfg.get("dropout", 0.0)
                h_health = net_cfg.get("head_health", {})
                scaling_factors = h_health.get("scaling_factors", [0.15, 0.10, 0.10, 0.15])
                if "latent_anchors" in cfg:
                    anchors_dict = cfg["latent_anchors"]
                    latent_base_anchors = tuple(anchors_dict.get("base", [1300.0, 2.5, 0.050]))
                    latent_scale_spans = tuple(anchors_dict.get("spans", [300.0, 1.5, 0.035]))
        elif isinstance(config, dict):
            net_cfg = config.get("network", {})
            in_features = net_cfg.get("input_dim", in_features)
            trunk_cfg = net_cfg.get("trunk", {})
            trunk_hidden_dims = trunk_cfg.get("hidden_dims", [128, 128, 128, 128])
            use_layer_norm = trunk_cfg.get("use_layer_norm", True)
            dropout = trunk_cfg.get("dropout", 0.0)
            h_health = net_cfg.get("head_health", {})
            scaling_factors = h_health.get("scaling_factors", [0.15, 0.10, 0.10, 0.15])
            if "latent_anchors" in config:
                anchors_dict = config["latent_anchors"]
                latent_base_anchors = tuple(anchors_dict.get("base", [1300.0, 2.5, 0.050]))
                latent_scale_spans = tuple(anchors_dict.get("spans", [300.0, 1.5, 0.035]))

        # Override with resolved EngineProfile if provided
        if resolved_profile is not None:
            latent_base_anchors = resolved_profile.latent_base_anchors
            latent_scale_spans = resolved_profile.latent_scale_spans
            scaling_factors = list(resolved_profile.health_scaling_factors)

        # Fallback defaults (calibrated for 3 kWe MTT EnerTwin baseline)
        if latent_base_anchors is None:
            latent_base_anchors = (1300.0, 2.5, 0.050)
        if latent_scale_spans is None:
            latent_scale_spans = (300.0, 1.5, 0.035)

        if trunk_hidden_dims is None:
            trunk_hidden_dims = [128, 128, 128, 128]
        if head_hidden_dims is None:
            head_hidden_dims = [64]
        if scaling_factors is None:
            scaling_factors = [0.15, 0.10, 0.10, 0.15]

        # 1. Feature Extraction Trunk
        self.trunk = SharedRepresentationTrunk(
            in_features=in_features,
            hidden_dims=trunk_hidden_dims,
            dropout=dropout,
            use_layer_norm=use_layer_norm
        )
        
        trunk_out = self.trunk.out_dim

        # 2. Specialized Output Heads
        self.latent_head = LatentStateHead(
            in_features=trunk_out,
            hidden_dims=head_hidden_dims,
            out_features=3,
            use_layer_norm=use_layer_norm,
            base_anchors=latent_base_anchors,
            scale_spans=latent_scale_spans
        )
        
        self.health_head = HealthDegradationHead(
            in_features=trunk_out,
            hidden_dims=head_hidden_dims,
            out_features=4,
            scaling_factors=scaling_factors,
            use_layer_norm=use_layer_norm
        )

        # Buffers for optional input feature normalization: z_norm = (z - mu) / sigma
        self.register_buffer("input_mean", torch.zeros(in_features, dtype=torch.float32))
        self.register_buffer("input_std", torch.ones(in_features, dtype=torch.float32))
        self.normalize_input = False

    def apply_engine_profile(self, profile: Union[Any, str]):
        """Dynamically reconfigures head anchors and degradation envelopes for an engine class."""
        from src.physics.engine_profile import EngineProfile
        if not isinstance(profile, EngineProfile):
            profile = EngineProfile.get_profile(profile)

        self.latent_head.set_anchors(profile.latent_base_anchors, profile.latent_scale_spans)
        new_factors = torch.tensor(list(profile.health_scaling_factors), dtype=torch.float32, device=self.health_head.scaling_factors.device)
        self.health_head.scaling_factors.copy_(new_factors)

    def set_normalization_parameters(self, mean: torch.Tensor, std: torch.Tensor):
        """Sets input feature normalization statistics."""
        self.input_mean.copy_(mean.view(-1))
        self.input_std.copy_(std.view(-1))
        self.normalize_input = True

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Dual-head forward pass.
        
        Args:
            z: Input observable sensor tensor [B, in_features]
            
        Returns:
            Tuple of:
              latent: [B, 3] -> [Tt4, Pt4, m_dot_a]
              health: [B, 4] -> [d_eta_c, d_Gamma_c, d_eta_t, d_eps_rec]
        """
        x = (z - self.input_mean) / (self.input_std + 1e-8) if self.normalize_input else z
        feat = self.trunk(x)
        latent = self.latent_head(feat)
        health = self.health_head(feat)
        return latent, health

    def predict_dict(self, z: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Convenience method returning named predictions."""
        latent, health = self.forward(z)
        return {
            "Tt4": latent[..., 0:1],
            "Pt4": latent[..., 1:2],
            "m_dot_a": latent[..., 2:3],
            "d_eta_c": health[..., 0:1],
            "d_Gamma_c": health[..., 1:2],
            "d_eta_t": health[..., 2:3],
            "d_eps_rec": health[..., 3:4],
        }
