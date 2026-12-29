"""
Acceptance Criteria Evaluation Engine for MGT PINN-DAE Health Diagnostics.

Implements rigorous numerical evaluation for:
- AC-01: Aerothermal Mass Continuity Closure (< 1.0e-3 relative error)
- AC-02: Shaft Rotor Dynamic Power Balance Closure (< 15.0 W absolute error)
- AC-03: Unmeasured Latent Turbine Inlet Temperature (TIT Tt4) Accuracy (< 8.0 K MAE)
- AC-04: Fault Isolation & Decoupling (Isolates compressor fouling with < 0.8% cross-talk)
"""

from typing import Dict, Tuple, Optional, Union, Any
import numpy as np
import torch
from src.physics.engine_profile import EngineProfile

class PerformanceMetricsEvaluator:
    """Vectorized numerical evaluator for aerothermal PINN diagnostic benchmarks."""

    def __init__(
        self,
        thresholds: Optional[Dict[str, float]] = None,
        engine_profile: Optional[Union[EngineProfile, str]] = None
    ):
        if thresholds is not None:
            self.thresholds = thresholds
        elif engine_profile is not None:
            profile = EngineProfile.get_profile(engine_profile) if isinstance(engine_profile, str) else engine_profile
            self.thresholds = {
                "ac01_mass_closure": profile.ac01_mass_closure,
                "ac02_power_closure_kW": profile.ac02_power_closure_kW,
                "ac03_tit_mae_K": profile.ac03_tit_mae_K,
                "ac03_tit_max_K": 15.0,
                "ac04_crosstalk_max": profile.ac04_crosstalk_max,
            }
        else:
            self.thresholds = {
                "ac01_mass_closure": 1.0e-3,       # < 0.1% relative mass error
                "ac02_power_closure_kW": 0.015,    # < 15 W shaft residual (MTT EnerTwin 3 kWe)
                "ac03_tit_mae_K": 8.0,             # < 8 K mean absolute TIT error
                "ac03_tit_max_K": 15.0,            # < 15 K peak TIT error
                "ac04_crosstalk_max": 0.008,       # < 0.8% cross-contamination
            }

    def evaluate_ac01_mass_closure(
        self,
        predicted_air_flow: torch.Tensor,
        fuel_flow: torch.Tensor,
        choked_turbine_flow: torch.Tensor
    ) -> Dict[str, float]:
        """AC-01: Mass Continuity Closure.
        R_mass = |(m_dot_a + W_f) - m_dot_choke| / m_dot_a
        Threshold: Mean < 1e-3.
        """
        if not isinstance(predicted_air_flow, torch.Tensor):
            predicted_air_flow = torch.tensor(predicted_air_flow, dtype=torch.float32)
        if not isinstance(fuel_flow, torch.Tensor):
            fuel_flow = torch.tensor(fuel_flow, dtype=torch.float32)
        if not isinstance(choked_turbine_flow, torch.Tensor):
            choked_turbine_flow = torch.tensor(choked_turbine_flow, dtype=torch.float32)

        total_inflow = predicted_air_flow + fuel_flow
        abs_err = torch.abs(total_inflow - choked_turbine_flow)
        rel_err = abs_err / torch.clamp(predicted_air_flow, min=0.01)

        mean_err = float(torch.mean(rel_err).item())
        max_err = float(torch.max(rel_err).item())
        p95_err = float(torch.quantile(rel_err, 0.95).item())
        passed = mean_err <= self.thresholds["ac01_mass_closure"]

        return {
            "mean_relative_error": mean_err,
            "max_relative_error": max_err,
            "p95_relative_error": p95_err,
            "threshold": self.thresholds["ac01_mass_closure"],
            "status": "PASS" if passed else "FAIL"
        }

    def evaluate_ac02_power_closure(
        self,
        shaft_residuals_kW: torch.Tensor
    ) -> Dict[str, float]:
        """AC-02: Single-Shaft Dynamic Rotor Power Closure.
        Residual: |P_turb - P_comp - P_loss(N) - P_elec/eta_gen|
        Threshold: Mean < 0.015 kW (15 Watts).
        """
        if not isinstance(shaft_residuals_kW, torch.Tensor):
            shaft_residuals_kW = torch.tensor(shaft_residuals_kW, dtype=torch.float32)

        abs_res_kW = torch.abs(shaft_residuals_kW)
        abs_res_W = abs_res_kW * 1000.0

        mean_W = float(torch.mean(abs_res_W).item())
        max_W = float(torch.max(abs_res_W).item())
        p95_W = float(torch.quantile(abs_res_W, 0.95).item())
        threshold_W = self.thresholds["ac02_power_closure_kW"] * 1000.0
        passed = mean_W <= threshold_W

        return {
            "mean_power_closure_W": mean_W,
            "max_power_closure_W": max_W,
            "p95_power_closure_W": p95_W,
            "threshold_W": threshold_W,
            "status": "PASS" if passed else "FAIL"
        }

    def evaluate_ac03_tit_accuracy(
        self,
        pred_Tt4_K: torch.Tensor,
        true_Tt4_K: torch.Tensor
    ) -> Dict[str, float]:
        """AC-03: Unmeasured Latent Turbine Inlet Temperature (Tt4) Accuracy.
        Threshold: MAE < 8.0 K, Max Error < 15.0 K.
        """
        if not isinstance(pred_Tt4_K, torch.Tensor):
            pred_Tt4_K = torch.tensor(pred_Tt4_K, dtype=torch.float32)
        if not isinstance(true_Tt4_K, torch.Tensor):
            true_Tt4_K = torch.tensor(true_Tt4_K, dtype=torch.float32)

        diff = torch.abs(pred_Tt4_K - true_Tt4_K)
        mae = float(torch.mean(diff).item())
        max_err = float(torch.max(diff).item())
        rmse = float(torch.sqrt(torch.mean((pred_Tt4_K - true_Tt4_K) ** 2)).item())
        mape_pct = float(torch.mean(diff / torch.clamp(true_Tt4_K, min=300.0)).item() * 100.0)

        passed = (mae <= self.thresholds["ac03_tit_mae_K"]) and (max_err <= self.thresholds["ac03_tit_max_K"])

        return {
            "mae_K": mae,
            "rmse_K": rmse,
            "max_error_K": max_err,
            "mape_pct": mape_pct,
            "threshold_mae_K": self.thresholds["ac03_tit_mae_K"],
            "threshold_max_K": self.thresholds["ac03_tit_max_K"],
            "status": "PASS" if passed else "FAIL"
        }

    def evaluate_ac04_fault_isolation(
        self,
        pred_delta_eta_c: torch.Tensor,
        pred_delta_eps_rec: torch.Tensor,
        true_delta_eta_c: torch.Tensor,
        true_delta_eps_rec: torch.Tensor,
        case_type: str = "compressor_fouling"
    ) -> Dict[str, float]:
        """AC-04: Component Fault Isolation & Decoupling.
        Verifies that when compressor fouling is present, recuperator cross-talk remains < 0.8%,
        and vice-versa.
        """
        if not isinstance(pred_delta_eta_c, torch.Tensor):
            pred_delta_eta_c = torch.tensor(pred_delta_eta_c, dtype=torch.float32)
        if not isinstance(pred_delta_eps_rec, torch.Tensor):
            pred_delta_eps_rec = torch.tensor(pred_delta_eps_rec, dtype=torch.float32)
        if not isinstance(true_delta_eta_c, torch.Tensor):
            true_delta_eta_c = torch.tensor(true_delta_eta_c, dtype=torch.float32)
        if not isinstance(true_delta_eps_rec, torch.Tensor):
            true_delta_eps_rec = torch.tensor(true_delta_eps_rec, dtype=torch.float32)

        err_eta_c = torch.abs(pred_delta_eta_c - true_delta_eta_c)
        err_eps_rec = torch.abs(pred_delta_eps_rec - true_delta_eps_rec)

        mean_err_eta_c = float(torch.mean(err_eta_c).item())
        mean_err_eps_rec = float(torch.mean(err_eps_rec).item())

        if case_type == "compressor_fouling":
            # True recuperator degradation is zero -> predicted recuperator drop is pure cross-talk
            cross_talk = float(torch.mean(torch.abs(pred_delta_eps_rec)).item())
            primary_detected = float(torch.mean(pred_delta_eta_c).item())
            passed = (cross_talk <= self.thresholds["ac04_crosstalk_max"]) and (primary_detected <= -0.025)
        elif case_type == "recuperator_leak":
            # True compressor degradation is zero -> predicted compressor drop is pure cross-talk
            cross_talk = float(torch.mean(torch.abs(pred_delta_eta_c)).item())
            primary_detected = float(torch.mean(pred_delta_eps_rec).item())
            passed = (cross_talk <= self.thresholds["ac04_crosstalk_max"]) and (primary_detected <= -0.025)
        else:
            cross_talk = float(torch.mean(err_eps_rec + err_eta_c).item()) / 2.0
            passed = cross_talk <= self.thresholds["ac04_crosstalk_max"]

        return {
            "primary_fault_detected": float(torch.mean(pred_delta_eta_c).item()),
            "cross_talk_error": cross_talk,
            "threshold_max_cross_talk": self.thresholds["ac04_crosstalk_max"],
            "case_type": case_type,
            "status": "PASS" if passed else "FAIL"
        }

    def generate_comprehensive_scorecard(
        self,
        pred_states: Dict[str, torch.Tensor],
        true_states: Dict[str, torch.Tensor]
    ) -> Dict[str, Dict]:
        """Runs the entire battery of AC-01 through AC-04 checks."""
        scorecard = {}

        # AC-01
        if "W_air" in pred_states and "Wf" in true_states and "W_choke" in true_states:
            scorecard["AC-01 (Mass Closure)"] = self.evaluate_ac01_mass_closure(
                pred_states["W_air"], true_states["Wf"], true_states["W_choke"]
            )

        # AC-02
        if "R_shaft_kW" in pred_states:
            scorecard["AC-02 (Power Closure)"] = self.evaluate_ac02_power_closure(
                pred_states["R_shaft_kW"]
            )

        # AC-03
        if "Tt4" in pred_states and "Tt4" in true_states:
            scorecard["AC-03 (Latent TIT Accuracy)"] = self.evaluate_ac03_tit_accuracy(
                pred_states["Tt4"], true_states["Tt4"]
            )

        # AC-04
        if "d_eta_c" in pred_states and "d_eps_rec" in pred_states:
            scorecard["AC-04 (Fault Isolation)"] = self.evaluate_ac04_fault_isolation(
                pred_states["d_eta_c"], pred_states["d_eps_rec"],
                true_states.get("d_eta_c", torch.zeros_like(pred_states["d_eta_c"])),
                true_states.get("d_eps_rec", torch.zeros_like(pred_states["d_eps_rec"])),
                case_type="compressor_fouling"
            )

        return scorecard
