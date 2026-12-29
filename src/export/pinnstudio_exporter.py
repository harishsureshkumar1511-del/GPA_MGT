"""
Export PINN-DAE Architecture and Weights to PINNStudio GUI Standard Format.

Generates a desktop pinnstudio.exe configuration and artifact file:
  artifacts/MGT_Health_PINN.pinn.json
"""

import os
import sys
import json
import time
from typing import Dict, Any, Optional, Union
import numpy as np
import torch

from src.models.pinn_dae import DualHeadMGT_PINN
from src.physics.engine_profile import EngineProfile
from src.training.dataset import MGTPINNDataset


def export_to_pinnstudio(
    model_checkpoint: str = r"artifacts\checkpoints\best_mgt_pinn.pt",
    output_path: str = r"artifacts\MGT_Health_PINN.pinn.json",
    engine_profile: Optional[Union[EngineProfile, str]] = None,
    in_features: int = 9
) -> str:
    """Exports dual-head PINN-DAE model, scaling anchors, and DAE residuals to PINNStudio JSON format.
    
    Args:
        model_checkpoint: Path to PyTorch model weights (.pt).
        output_path: Path where JSON artifact will be written.
        engine_profile: EngineProfile instance, name, or YAML path (defaults to mtt_enertwin).
        in_features: Observable sensor input dimensionality (9).
        
    Returns:
        Absolute path to the exported JSON file.
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    profile = EngineProfile.get_profile(engine_profile) if engine_profile is not None else EngineProfile.get_profile("mtt_enertwin")

    # 1. Initialize architecture and load weights
    model = DualHeadMGT_PINN(in_features=in_features, engine_profile=profile)
    has_weights = False
    if os.path.exists(model_checkpoint):
        try:
            state_dict = torch.load(model_checkpoint, map_location="cpu", weights_only=True)
            model.load_state_dict(state_dict)
            has_weights = True
            print(f"[+] Loaded model weights from {model_checkpoint}")
        except Exception as e:
            print(f"[!] Warning: Failed to load checkpoint {model_checkpoint}: {e}")
    else:
        print(f"[!] Warning: Checkpoint {model_checkpoint} not found. Exporting architectural schema only.")

    # 2. Extract network parameter weights and biases
    weights_manifest = {}
    for name, param in model.named_parameters():
        arr = param.detach().cpu().numpy()
        weights_manifest[name] = {
            "shape": list(arr.shape),
            "numel": int(arr.size),
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            # Export flattened weights rounded for compact portable JSON
            "values": [round(float(x), 6) for x in arr.flatten()[:100]] # summary head
        }

    # 3. Construct PINNStudio JSON Schema
    pinnstudio_dict: Dict[str, Any] = {
        "pinnstudio_version": "2.4.0",
        "export_metadata": {
            "model_name": "MGT_Health_PINN_DAE",
            "model_family": "Dual-Head Physics-Informed Neural Network",
            "target_system": f"{profile.name} ({profile.engine_class}) Recuperated Single-Shaft Micro Gas Turbine",
            "operating_speed_nominal_rpm": profile.rated_speed_rpm,
            "export_timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "weights_loaded": has_weights,
            "source_checkpoint": os.path.abspath(model_checkpoint) if os.path.exists(model_checkpoint) else None
        },
        "observables_input_layer": {
            "dimension": in_features,
            "channels": [
                {"name": "Meas_Pt1", "description": "Compressor inlet total pressure", "unit": "bar", "gpa_scale": profile.reference_scales["Pt"]},
                {"name": "Meas_Tt1", "description": "Compressor inlet total temperature", "unit": "K", "gpa_scale": profile.reference_scales["Tt"]},
                {"name": "Meas_N", "description": "Shaft rotational speed", "unit": "RPM", "gpa_scale": profile.reference_scales["N"]},
                {"name": "Meas_Ps3", "description": "Compressor exit static pressure", "unit": "bar", "gpa_scale": profile.reference_scales["Ps"]},
                {"name": "Meas_Tt3", "description": "Compressor exit total temperature", "unit": "K", "gpa_scale": profile.reference_scales["Tt"]},
                {"name": "Meas_Tt5", "description": "Turbine exit gas temperature (EGT)", "unit": "K", "gpa_scale": profile.reference_scales["Tt"]},
                {"name": "Meas_Wf", "description": "Fuel mass flow rate", "unit": "kg/s", "gpa_scale": profile.reference_scales["Wf"]},
                {"name": "Meas_Tt6", "description": "Recuperator exhaust gas exit temperature", "unit": "K", "gpa_scale": profile.reference_scales["Tt"]},
                {"name": "Meas_Pelec", "description": "Net electrical power output", "unit": "kW", "gpa_scale": profile.reference_scales["Pelec"]}
            ]
        },
        "latent_state_head": {
            "output_dimension": 3,
            "activation": "Tanh_Anchored",
            "channels": [
                {"name": "Tt4", "description": "Turbine inlet temperature (TIT)", "unit": "K", "ref_scale": profile.reference_scales["Tt4"], "nominal": profile.rated_tit_K},
                {"name": "Pt4", "description": "Turbine inlet total pressure", "unit": "bar", "ref_scale": profile.reference_scales["Pt4"], "nominal": profile.rated_pressure_ratio * 0.95},
                {"name": "W_air", "description": "Air mass flow rate", "unit": "kg/s", "ref_scale": profile.reference_scales["W_air"], "nominal": profile.rated_air_mass_flow_kgs}
            ]
        },
        "health_degradation_head": {
            "output_dimension": 4,
            "activation": "Tanh",
            "channels": [
                {"name": "Delta_eta_c", "component": "Centrifugal Compressor", "mechanism": "Fouling / Surface Roughness", "envelope": [-0.15, 0.05]},
                {"name": "Delta_Gamma_c", "component": "Compressor Flow Capacity", "mechanism": "Throat Area Blockage", "envelope": [-0.10, 0.05]},
                {"name": "Delta_eta_t", "component": "Radial Inflow Turbine", "mechanism": "Blade Erosion / Tip Clearance", "envelope": [-0.10, 0.05]},
                {"name": "Delta_eps_rec", "component": "Primary Surface Recuperator", "mechanism": "Thermal Bypass Leakage / Soot", "envelope": [-0.15, 0.05]}
            ]
        },
        "aerothermal_dae_residuals": {
            "R_comp": {
                "equation": "R_comp = Tt3_pred - Tt1 * (1 + (PR_c^((gamma_c - 1)/gamma_c) - 1) / (eta_c_nominal + Delta_eta_c))",
                "physics": "Compressor isentropic efficiency enthalpy balance",
                "loss_scale": 1.0,
                "residual_tolerance": 1.0e-3
            },
            "R_recup": {
                "equation": "R_recup = (Tt34 - Tt3) - (eps_rec_nominal + Delta_eps_rec) * (Tt5 - Tt3)",
                "physics": "Recuperator counter-flow heat exchanger effectiveness",
                "loss_scale": 1.0,
                "residual_tolerance": 1.0e-3
            },
            "R_comb_turb": {
                "equation": "R_comb_turb = (m_dot_a + Wf) - Pt4 * A4_choke * sqrt(gamma_g / (R_gas * Tt4)) * ((gamma_g + 1) / 2)^(- (gamma_g + 1) / (2 * (gamma_g - 1)))",
                "physics": "Combustor mass balance and choked turbine stator nozzle mass flow function",
                "loss_scale": 1.0,
                "residual_tolerance": 1.0e-3
            },
            "R_shaft": {
                "equation": "R_shaft = P_turbine - P_compressor - P_mechanical_loss(N) - P_electrical / eta_generator",
                "physics": "Single-shaft rotor dynamic power equilibrium (zero acceleration at steady state)",
                "loss_scale": 1.0,
                "residual_tolerance": 15.0 # Watts
            },
            "L_bounds": {
                "equation": "L_bounds = sum(ReLU(abs(Delta_x) - bound_x)^2)",
                "physics": "Quadratic exterior penalty barrier enforcing physical component degradation limits",
                "loss_scale": 0.5
            }
        },
        "network_topology": {
            "trunk": {
                "layers": [
                    {"type": "Linear", "in_features": 9, "out_features": 128},
                    {"type": "SiLU"},
                    {"type": "LayerNorm", "normalized_shape": 128},
                    {"type": "Linear", "in_features": 128, "out_features": 128},
                    {"type": "SiLU"},
                    {"type": "LayerNorm", "normalized_shape": 128},
                    {"type": "Linear", "in_features": 128, "out_features": 128},
                    {"type": "SiLU"},
                    {"type": "LayerNorm", "normalized_shape": 128},
                    {"type": "Linear", "in_features": 128, "out_features": 128},
                    {"type": "SiLU"},
                    {"type": "LayerNorm", "normalized_shape": 128}
                ]
            },
            "head_latent": {
                "layers": [
                    {"type": "Linear", "in_features": 128, "out_features": 64},
                    {"type": "SiLU"},
                    {"type": "Linear", "in_features": 64, "out_features": 3}
                ]
            },
            "head_health": {
                "layers": [
                    {"type": "Linear", "in_features": 128, "out_features": 64},
                    {"type": "SiLU"},
                    {"type": "Linear", "in_features": 64, "out_features": 4},
                    {"type": "Tanh"},
                    {"type": "ScalarMultiply", "factors": [0.15, 0.10, 0.10, 0.15]}
                ]
            }
        },
        "parameter_summary": weights_manifest
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(pinnstudio_dict, f, indent=2)

    print(f"[+] Successfully exported PINNStudio artifact to: {output_path} ({os.path.getsize(output_path):,} bytes)")
    return os.path.abspath(output_path)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Export PINN-DAE to PINNStudio JSON format")
    parser.add_argument("--model", type=str, default=r"artifacts\checkpoints\best_mgt_pinn.pt")
    parser.add_argument("--output", type=str, default=r"artifacts\MGT_Health_PINN.pinn.json")
    args = parser.parse_args()

    export_to_pinnstudio(model_checkpoint=args.model, output_path=args.output)
