"""Engine Profile Abstraction for Multi-Class Micro Gas Turbine Diagnostics.

Encapsulates all aerothermal, geometric, parasitic loss, non-dimensional scale,
and physical operating boundary specifications for:
  - MTT EnerTwin (3 kWe Class, 240,000 RPM, 0.0535 kg/s)
  - Turbec T100 (100 kWe Class, 70,000 RPM, 0.800 kg/s)

Enables dynamic parameterization across:
  - LatentStateHead anchors and physical spans
  - AerothermalResidualEngine DAE physical closure equations
  - MGTPINNDataset telemetry standardizers
  - PINNTrainer multi-objective loss scaling
"""

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any, Union
import numpy as np
import torch
import yaml


@dataclass
class EngineProfile:
    """Aerothermal, mechanical, and neural parameter specification for an MGT class."""

    name: str = "MTT EnerTwin"
    engine_class: str = "3 kWe"
    rated_power_kWe: float = 3.0
    rated_speed_rpm: float = 240000.0
    rated_air_mass_flow_kgs: float = 0.0535
    rated_pressure_ratio: float = 3.05
    rated_tit_K: float = 1330.0
    rated_egt_K: float = 1095.2
    rated_stack_temp_K: float = 537.3
    rated_fuel_flow_kgs: float = 0.00055

    # Design Efficiencies
    eta_c_base: float = 0.745
    eta_t_base: float = 0.825
    eps_rec_base: float = 0.880
    eta_comb: float = 0.990
    eta_mech: float = 0.980
    eta_gen: float = 0.930

    # Geometry & Choking
    A4_throat: float = 0.000175 # [m^2]
    diffuser_recovery: float = 1.045
    LHV: float = 43100.0 # [kJ/kg] Natural gas

    # Rotor Parasitic Dissipation: P_loss = ploss_nominal_kW * (N / rated_speed_rpm) ** ploss_exponent
    ploss_nominal_kW: float = 4.65
    ploss_exponent: float = 2.8

    # Compressor Flow Map Characteristic
    capacity_speed_exp: float = 1.25
    capacity_pr_exp: float = 0.35
    capacity_m_dot_nom: float = 0.054
    capacity_pr_nom: float = 3.05
    capacity_speed_nom: float = 240000.0

    # Latent Head Output Anchoring: out = base + span * tanh(raw)
    latent_base_anchors: Tuple[float, float, float] = (1300.0, 2.5, 0.050)
    latent_scale_spans: Tuple[float, float, float] = (300.0, 1.5, 0.035)

    # Health Degradation Bounds: Tanh scaling factors
    health_scaling_factors: Tuple[float, float, float, float] = (0.15, 0.10, 0.10, 0.15)

    # Physical Operating Boundaries for L_bounds penalty
    tit_min_K: float = 900.0
    tit_max_K: float = 1500.0
    pt4_min_bar: float = 0.65
    pt4_max_bar: float = 4.50
    m_dot_min_kgs: float = 0.010
    m_dot_max_kgs: float = 0.090

    # Non-Dimensional GPA Scaling Vector
    reference_scales: Dict[str, float] = field(default_factory=lambda: {
        "Pt": 1.01325,
        "Ps": 1.01325,
        "Tt": 288.15,
        "N": 240000.0,
        "Wf": 0.00055,
        "Pelec": 3.0,
        "Tt4": 1330.0,
        "Pt4": 2.85,
        "W_air": 0.0535
    })

    # Diagnostic Acceptance Thresholds
    ac01_mass_closure: float = 1.0e-3
    ac02_power_closure_kW: float = 0.015
    ac03_tit_mae_K: float = 8.0
    ac04_crosstalk_max: float = 0.008

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "EngineProfile":
        """Loads an EngineProfile from a YAML configuration file."""
        if not os.path.exists(yaml_path):
            raise FileNotFoundError(f"Engine profile config not found at: {yaml_path}")

        with open(yaml_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        eng = cfg.get("engine", {})
        geom = cfg.get("geometry", {})
        bearing = cfg.get("bearing_loss", {})
        cap = cfg.get("capacity_map", {})
        anchors = cfg.get("latent_anchors", {})
        bounds = cfg.get("operating_bounds", {})
        scales = cfg.get("reference_scales", {})
        ac = cfg.get("ac_thresholds", {})

        return cls(
            name=eng.get("name", "Unknown Engine"),
            engine_class=eng.get("class", "3 kWe"),
            rated_power_kWe=float(eng.get("rated_power_kWe", 3.0)),
            rated_speed_rpm=float(eng.get("rated_speed_rpm", 240000.0)),
            rated_air_mass_flow_kgs=float(eng.get("rated_air_mass_flow_kgs", 0.0535)),
            rated_pressure_ratio=float(eng.get("rated_pressure_ratio", 3.05)),
            rated_tit_K=float(eng.get("rated_tit_K", 1330.0)),
            rated_egt_K=float(eng.get("rated_egt_K", 1095.2)),
            rated_stack_temp_K=float(eng.get("rated_stack_temp_K", 537.3)),
            rated_fuel_flow_kgs=float(eng.get("rated_fuel_flow_kgs", 0.00055)),
            eta_c_base=float(eng.get("compressor_efficiency_nominal", 0.745)),
            eta_t_base=float(eng.get("turbine_efficiency_nominal", 0.825)),
            eps_rec_base=float(eng.get("recuperator_effectiveness_nominal", 0.880)),
            eta_comb=float(eng.get("combustor_efficiency_nominal", 0.990)),
            eta_mech=float(eng.get("mechanical_efficiency_nominal", 0.980)),
            eta_gen=float(eng.get("generator_efficiency_nominal", 0.930)),
            A4_throat=float(geom.get("throat_area_m2", 0.000175)),
            diffuser_recovery=float(geom.get("diffuser_recovery", 1.045)),
            ploss_nominal_kW=float(bearing.get("ploss_nominal_kW", 4.65)),
            ploss_exponent=float(bearing.get("ploss_exponent", 2.8)),
            capacity_speed_exp=float(cap.get("speed_exp", 1.25)),
            capacity_pr_exp=float(cap.get("pr_exp", 0.35)),
            capacity_m_dot_nom=float(cap.get("m_dot_nom", 0.054)),
            capacity_pr_nom=float(cap.get("pr_nom", 3.05)),
            capacity_speed_nom=float(cap.get("speed_nom", 240000.0)),
            latent_base_anchors=tuple(anchors.get("base", [1300.0, 2.5, 0.050])),
            latent_scale_spans=tuple(anchors.get("spans", [300.0, 1.5, 0.035])),
            tit_min_K=float(bounds.get("tit_min_K", 900.0)),
            tit_max_K=float(bounds.get("tit_max_K", 1500.0)),
            pt4_min_bar=float(bounds.get("pt4_min_bar", 0.65)),
            pt4_max_bar=float(bounds.get("pt4_max_bar", 4.5)),
            m_dot_min_kgs=float(bounds.get("m_dot_min_kgs", 0.010)),
            m_dot_max_kgs=float(bounds.get("m_dot_max_kgs", 0.090)),
            reference_scales=scales if scales else {
                "Pt": 1.01325, "Ps": 1.01325, "Tt": 288.15,
                "N": 240000.0, "Wf": 0.00055, "Pelec": 3.0,
                "Tt4": 1330.0, "Pt4": 2.85, "W_air": 0.0535
            },
            ac01_mass_closure=float(ac.get("ac01_mass_closure", 1.0e-3)),
            ac02_power_closure_kW=float(ac.get("ac02_power_closure_kW", 0.015)),
            ac03_tit_mae_K=float(ac.get("ac03_tit_mae_K", 8.0)),
            ac04_crosstalk_max=float(ac.get("ac04_crosstalk_max", 0.008)),
        )

    @classmethod
    def get_profile(cls, name_or_path: Optional[str] = None) -> "EngineProfile":
        """Factory method to get an engine profile by keyword or YAML path.
        
        Args:
            name_or_path: "mtt_enertwin", "turbec_t100", or a path to a YAML file.
                          If None, defaults to "mtt_enertwin".
        """
        if name_or_path is None or name_or_path.lower() in ("mtt_enertwin", "mtt", "3kwe", "default"):
            default_path = os.path.join("config", "mtt_enertwin_config.yaml")
            if os.path.exists(default_path):
                return cls.from_yaml(default_path)
            return cls() # Pure fallback dataclass defaults

        if name_or_path.lower() in ("turbec_t100", "turbec", "t100", "100kwe"):
            turbec_path = os.path.join("config", "turbec_t100_config.yaml")
            if os.path.exists(turbec_path):
                return cls.from_yaml(turbec_path)
            raise FileNotFoundError(f"Turbec config not found at {turbec_path}")

        aliases = {
            "capstone_c30": os.path.join("config", "capstone_c30_config.yaml"),
            "c30": os.path.join("config", "capstone_c30_config.yaml"),
            "30kwe": os.path.join("config", "capstone_c30_config.yaml"),
            "capstone_c65": os.path.join("config", "capstone_c65_config.yaml"),
            "c65": os.path.join("config", "capstone_c65_config.yaml"),
            "65kwe": os.path.join("config", "capstone_c65_config.yaml"),
            "capstone_c200": os.path.join("config", "capstone_c200_config.yaml"),
            "c200": os.path.join("config", "capstone_c200_config.yaml"),
            "200kwe": os.path.join("config", "capstone_c200_config.yaml"),
        }
        key = name_or_path.lower()
        if key in aliases:
            if os.path.exists(aliases[key]):
                return cls.from_yaml(aliases[key])
            raise FileNotFoundError(f"Engine config not found at {aliases[key]}")

        if os.path.exists(name_or_path):
            return cls.from_yaml(name_or_path)

        raise ValueError(f"Unknown engine profile or path: '{name_or_path}'")

    def get_obs_scale_vector(self) -> np.ndarray:
        """Returns 9-channel observable scaling vector for input normalizer."""
        return np.array([
            self.reference_scales.get("Pt", 1.01325),
            self.reference_scales.get("Tt", 288.15),
            self.reference_scales.get("N", self.rated_speed_rpm),
            self.reference_scales.get("Ps", 1.01325),
            self.reference_scales.get("Tt", 288.15),
            self.reference_scales.get("Tt", 288.15),
            self.reference_scales.get("Wf", self.rated_fuel_flow_kgs),
            self.reference_scales.get("Tt", 288.15),
            self.reference_scales.get("Pelec", self.rated_power_kWe)
        ], dtype=np.float32)

    def get_latent_scale_tensor(self, device: Optional[torch.device] = None) -> torch.Tensor:
        """Returns [Tt4, Pt4, W_air] reference scale tensor for trainer latent error normalization."""
        scales = [
            self.reference_scales.get("Tt4", self.rated_tit_K),
            self.reference_scales.get("Pt4", self.rated_pressure_ratio * 0.95),
            self.reference_scales.get("W_air", self.rated_air_mass_flow_kgs)
        ]
        return torch.tensor(scales, dtype=torch.float32, device=device)

    def get_health_scale_tensor(self, device: Optional[torch.device] = None) -> torch.Tensor:
        """Returns component health degradation envelope scale tensor."""
        return torch.tensor(list(self.health_scaling_factors), dtype=torch.float32, device=device)
