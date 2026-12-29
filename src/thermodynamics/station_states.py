"""Aerothermal Station States and Total-to-Static Dynamic Head Transformations.

Standard: SAE ARP 755A Gas Turbine Engine Station Numbering.
Calibrated for MTT EnerTwin (3 kWe), Turbec T100 (100 kWe), and Capstone C30/C200.
"""
from typing import NamedTuple, Tuple, Union, Optional, Dict
import torch
import torch.nn as nn

# Standard indices for the 7-channel observable measurement vector z
IDX_PT1 = 0   # Inlet total pressure [bar]
IDX_TT1 = 1   # Inlet total temperature [K]
IDX_N   = 2   # Shaft rotational speed [RPM]
IDX_PS3 = 3   # Compressor exit casing static pressure [bar]
IDX_TT3 = 4   # Compressor exit total temperature [K]
IDX_TT5 = 5   # Turbine exit EGT [K]
IDX_WF  = 6   # Fuel mass flow [kg/s]

# Extended optional indices for 9-channel observable vector
IDX_TT6 = 7   # Recuperator gas exit stack temperature [K]
IDX_PELEC = 8 # Net electrical power [kW]

# Indices for 3-channel latent aerothermal state vector y
IDX_LAT_TT4 = 0   # Combustor exit / Turbine inlet total temperature TIT [K]
IDX_LAT_PT4 = 1   # Combustor exit total pressure [bar]
IDX_LAT_MA  = 2   # Compressor air mass flow [kg/s]

# Indices for 4-channel health degradation vector x
# Note: Degradation parameters represent fractional deltas relative to baseline (e.g., -0.05 = -5% degradation)
IDX_HLT_ETA_C   = 0 # Compressor isentropic efficiency degradation fraction [delta_eta_c in -0.15, 0.15]
IDX_HLT_GAMMA_C = 1 # Compressor flow capacity degradation fraction [delta_Gamma_c in -0.10, 0.10]
IDX_HLT_ETA_T   = 2 # Turbine isentropic efficiency degradation fraction [delta_eta_t in -0.10, 0.10]
IDX_HLT_EPS_REC = 3 # Recuperator effectiveness degradation fraction [delta_eps_rec in -0.15, 0.15]

class DiffuserDynamicHeadModel(nn.Module):
    """Converts measured casing static pressure Ps3 to total stagnation pressure Pt3
    using diffuser dynamic head recovery and discharge Mach number.
    
    Equation: Pt3 = Ps3 * [1 + (gamma - 1)/2 * M3^2]^(gamma / (gamma - 1))
    For MTT EnerTwin design point: M3 ~ 0.22, area recovery ratio ~ 1.045
    """
    def __init__(self, default_recovery_ratio: float = 1.045):
        super().__init__()
        self.register_buffer("recovery_ratio", torch.tensor(default_recovery_ratio, dtype=torch.float32))

    def forward(self, Ps3: torch.Tensor, M3: Optional[torch.Tensor] = None, gamma: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Converts Ps3 to Pt3."""
        if M3 is not None and gamma is not None:
            # Full isentropic dynamic head transformation
            mach_term = 1.0 + 0.5 * (gamma - 1.0) * (M3 ** 2)
            exponent = gamma / (gamma - 1.0)
            return Ps3 * (mach_term ** exponent)
        # Empirical calibrated area recovery ratio
        return Ps3 * self.recovery_ratio

class AerothermalStationVector:
    """Manages packing, unpacking, and validation of MGT station measurements and states."""
    
    @staticmethod
    def unpack_observables(z: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Unpacks observable vector z [B, 7] into named aerothermal sensor channels."""
        if z.shape[-1] < 7:
            raise ValueError(f"Observable vector z must have at least 7 channels, got {z.shape[-1]}")
        
        channels = {
            "Pt1": z[..., IDX_PT1:IDX_PT1+1],
            "Tt1": z[..., IDX_TT1:IDX_TT1+1],
            "N":   z[..., IDX_N:IDX_N+1],
            "Ps3": z[..., IDX_PS3:IDX_PS3+1],
            "Tt3": z[..., IDX_TT3:IDX_TT3+1],
            "Tt5": z[..., IDX_TT5:IDX_TT5+1],
            "Wf":  z[..., IDX_WF:IDX_WF+1],
        }
        if z.shape[-1] >= 9:
            channels["Tt6"] = z[..., IDX_TT6:IDX_TT6+1]
            channels["Pelec"] = z[..., IDX_PELEC:IDX_PELEC+1]
        return channels

    @staticmethod
    def pack_observables(Pt1: torch.Tensor, Tt1: torch.Tensor, N: torch.Tensor,
                         Ps3: torch.Tensor, Tt3: torch.Tensor, Tt5: torch.Tensor,
                         Wf: torch.Tensor, Tt6: Optional[torch.Tensor] = None,
                         Pelec: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Packs individual sensor channels into batched tensor z."""
        tensors = [Pt1, Tt1, N, Ps3, Tt3, Tt5, Wf]
        if Tt6 is not None and Pelec is not None:
            tensors.extend([Tt6, Pelec])
        return torch.cat(tensors, dim=-1)

    @staticmethod
    def unpack_latent_states(y: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Unpacks latent aerothermal state vector y [B, 3] into Tt4, Pt4, and m_dot_a."""
        if y.shape[-1] != 3:
            raise ValueError(f"Latent state vector y must have 3 channels, got {y.shape[-1]}")
        return {
            "Tt4":     y[..., IDX_LAT_TT4:IDX_LAT_TT4+1],
            "Pt4":     y[..., IDX_LAT_PT4:IDX_LAT_PT4+1],
            "m_dot_a": y[..., IDX_LAT_MA:IDX_LAT_MA+1],
        }

    @staticmethod
    def pack_latent_states(Tt4: torch.Tensor, Pt4: torch.Tensor, m_dot_a: torch.Tensor) -> torch.Tensor:
        """Packs latent states into batched tensor y."""
        return torch.cat([Tt4, Pt4, m_dot_a], dim=-1)

    @staticmethod
    def unpack_health_vector(x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Unpacks component degradation vector x [B, 4]."""
        if x.shape[-1] != 4:
            raise ValueError(f"Health vector x must have 4 channels, got {x.shape[-1]}")
        return {
            "d_eta_c":   x[..., IDX_HLT_ETA_C:IDX_HLT_ETA_C+1],
            "d_Gamma_c": x[..., IDX_HLT_GAMMA_C:IDX_HLT_GAMMA_C+1],
            "d_eta_t":   x[..., IDX_HLT_ETA_T:IDX_HLT_ETA_T+1],
            "d_eps_rec": x[..., IDX_HLT_EPS_REC:IDX_HLT_EPS_REC+1],
        }

    @staticmethod
    def pack_health_vector(d_eta_c: torch.Tensor, d_Gamma_c: torch.Tensor,
                           d_eta_t: torch.Tensor, d_eps_rec: torch.Tensor) -> torch.Tensor:
        """Packs component degradation parameters into batched tensor x."""
        return torch.cat([d_eta_c, d_Gamma_c, d_eta_t, d_eps_rec], dim=-1)
