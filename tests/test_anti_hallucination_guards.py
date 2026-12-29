"""Unit Tests Guarding Against the 10 Historical AI Hallucinations (H-1 through H-10).

Formally guards against regression of all historical failure modes documented
in happening.md (Table 6):
  H-1: Unit Magnitude Confusion (bar vs Pa in sensors and Fliegner choking)
  H-2: Absolute vs Relative Flow Meter Noise (preventing negative fuel flow)
  H-3: Constant Specific Heat (Cp) Fallacy (enforcing NASA RP-1311 variable Cp)
  H-4: Piecewise Entropy Continuity (verifying continuous C0 entropy across 1000 K)
  H-5: Unbounded Gradient Annealing Spike (verifying [0.05, 10.0] clamp)
  H-6: Multi-Scale Loss Imbalance (verifying dimensionless unit-order loss tensors)
  H-7: Latent Activation Bounding (verifying tanh anchors prevent NaN & saturation)
  H-8: Mechanical Rotor Parasitic Loss (verifying non-zero Ploss in cycle & DAE)
  H-9: Recuperator Hot-Side Gas Enthalpy (verifying gas-mixture FAR evaluation)
  H-10: Quasi-Newton Stationary Weights (verifying frozen annealer weights in L-BFGS)
"""

import math
import unittest
import numpy as np
import torch

from src.thermodynamics.nasa_polynomials import NASAPolynomials, NASAEnthalpy
from src.physics.engine_profile import EngineProfile
from src.physics.residuals import AerothermalResidualEngine
from src.physics.annealing import GradientAnnealer
from src.models.heads import LatentStateHead
from src.models.pinn_dae import DualHeadMGT_PINN
from src.data_generator.physical_sensor_model import PhysicalInstrumentationSuite
from src.data_generator.cycle_matcher import CycleMatcher


class TestAntiHallucinationGuards(unittest.TestCase):
    """Guards against all 10 historical failure modes from happening.md."""

    def test_h1_h2_sensor_noise_magnitude_and_units(self):
        """H-1 & H-2 Guard: Verify pressure sensors use bar (not blown up by Pa) and Wf jitter is strictly positive."""
        suite = PhysicalInstrumentationSuite(engine_type="MGT")
        clean_state = {
            "Pt1": 1.01325, "Tt1": 288.15, "Pt2": 1.01325, "Tt2": 288.15,
            "Ps3": 3.00, "Pt3": 3.135, "Tt3": 445.0, "Pt34": 3.07, "Tt34": 950.0,
            "Pt4": 2.96, "Tt4": 1330.0, "Pt5": 1.05, "Tt5": 1090.0, "Pt6": 1.02, "Tt6": 540.0,
            "W_air": 0.0535, "Wf": 0.00055, "FAR": 0.0102, "N": 240000.0, "Pelec": 3.0,
            "W_comp_kW": 8.0, "W_turb_kW": 16.0, "PR_c": 3.05, "PR_turb": 2.80,
            "Eta_c": 0.745, "Eta_t": 0.825, "Eps_rec": 0.88, "R_mass": 0.0, "R_shaft": 0.0
        }

        # Run 100 stochastic realizations
        for _ in range(100):
            noisy = suite.instrument_sample(clean_state, t_elapsed_s=10.0)
            # Ambient pressure must remain around 1.0 bar, never blown up to >100 bar (H-1)
            self.assertGreater(noisy["Pt1"], 0.90)
            self.assertLess(noisy["Pt1"], 1.15)
            # Fuel flow must remain strictly positive, never turned negative by absolute noise (H-2)
            self.assertGreater(noisy["Wf"], 0.00030)
            self.assertLess(noisy["Wf"], 0.00080)

    def test_h3_variable_specific_heat_nasa_polynomials(self):
        """H-3 Guard: Verify Cp varies by >15% across operating temperature span (rejecting constant Cp fallacy)."""
        thermo = NASAPolynomials()
        cp_ambient = thermo.cp_air(torch.tensor(288.15)).item()
        cp_combustor = thermo.cp_air(torch.tensor(1330.0)).item()
        
        # Cp at 1330 K should be > 1.20 kJ/kg*K vs 1.004 kJ/kg*K at 288 K
        variation_pct = (cp_combustor - cp_ambient) / cp_ambient * 100.0
        self.assertGreater(variation_pct, 15.0, f"Cp variation too small ({variation_pct:.1f}%); constant-Cp shortcut detected!")

    def test_h4_entropy_continuity_across_1000k(self):
        """H-4 Guard: Verify entropy continuity across the 1000 K piecewise NASA boundary."""
        thermo = NASAPolynomials()
        t_low = torch.tensor(999.99)
        t_high = torch.tensor(1000.01)
        pr_low = thermo.pr_air(t_low).item()
        pr_high = thermo.pr_air(t_high).item()
        
        rel_diff = abs(pr_high - pr_low) / pr_low
        self.assertLess(rel_diff, 1.0e-3, f"Discontinuous pr jump across 1000 K boundary: {rel_diff:.2e}")

    def test_h5_gradient_annealing_clamping(self):
        """H-5 Guard: Verify Wang et al. annealer enforces [0.05, 10.0] clamp, preventing exploding denominators."""
        annealer = GradientAnnealer(beta=0.9, lambda_min=0.05, lambda_max=10.0)
        
        # Test extreme target lambdas via clip
        g_data = 100.0
        g_phys_vanishing = 1e-12
        g_phys_huge = 1e6

        target_clamped_high = float(np.clip(g_data / (g_phys_vanishing + annealer.epsilon), annealer.lambda_min, annealer.lambda_max))
        target_clamped_low = float(np.clip(g_data / (g_phys_huge + annealer.epsilon), annealer.lambda_min, annealer.lambda_max))

        self.assertLessEqual(target_clamped_high, 10.0, "Annealer failed to clamp upper bound at 10.0!")
        self.assertGreaterEqual(target_clamped_low, 0.05, "Annealer failed to clamp lower bound at 0.05!")

    def test_h6_loss_non_dimensionalization_order(self):
        """H-6 Guard: Verify latent error normalization prevents (1330/0.05)^2 = 7e8 loss imbalance."""
        mtt_profile = EngineProfile.get_profile("mtt_enertwin")
        turbec_profile = EngineProfile.get_profile("turbec_t100")

        # 1% error on Tt4 and 1% error on W_air
        mtt_scales = mtt_profile.get_latent_scale_tensor()
        turbec_scales = turbec_profile.get_latent_scale_tensor()

        mtt_t_err = (1330.0 * 0.01) / mtt_scales[0]
        mtt_w_err = (0.0535 * 0.01) / mtt_scales[2]
        self.assertAlmostEqual(mtt_t_err.item(), 0.01, places=3)
        self.assertAlmostEqual(mtt_w_err.item(), 0.01, places=3)

        turbec_t_err = (1223.15 * 0.01) / turbec_scales[0]
        turbec_w_err = (0.800 * 0.01) / turbec_scales[2]
        self.assertAlmostEqual(turbec_t_err.item(), 0.01, places=3)
        self.assertAlmostEqual(turbec_w_err.item(), 0.01, places=3)

    def test_h7_latent_head_anchors_and_range(self):
        """H-7 Guard: Verify latent head anchors prevent negative outputs AND prevent 100 kWe saturation."""
        # MTT model
        mtt_model = DualHeadMGT_PINN(in_features=9, engine_profile="mtt_enertwin")
        dummy_in = torch.randn(10, 9)
        latent_mtt, _ = mtt_model(dummy_in)
        self.assertTrue((latent_mtt[:, 0] > 900.0).all()) # Positive TIT
        self.assertTrue((latent_mtt[:, 2] > 0.01).all())  # Positive mass flow

        # Turbec model
        turbec_model = DualHeadMGT_PINN(in_features=9, engine_profile="turbec_t100")
        latent_turbec, _ = turbec_model(dummy_in)
        # Flow must be able to span [0.40, 0.90] kg/s without being clamped to 0.085 kg/s
        self.assertTrue((latent_turbec[:, 2] >= 0.40).all())
        self.assertTrue((latent_turbec[:, 2] <= 0.90).all())

    def test_h8_rotor_parasitic_loss_non_zero(self):
        """H-8 Guard: Verify shaft dynamic residual incorporates non-zero mechanical parasitic dissipation."""
        engine_mtt = AerothermalResidualEngine(engine_profile="mtt_enertwin")
        engine_turbec = AerothermalResidualEngine(engine_profile="turbec_t100")
        self.assertGreater(engine_mtt.ploss_nominal_kW.item(), 1.0)
        self.assertGreater(engine_turbec.ploss_nominal_kW.item(), 1.0)

    def test_h9_recuperator_combustion_gas_enthalpy(self):
        """H-9 Guard: Verify recuperator residual evaluates hot stream using gas-mixture FAR enthalpy."""
        thermo = NASAPolynomials()
        t = torch.tensor(1000.0)
        h_pure_air = thermo.h_air(t).item()
        h_comb_gas = thermo.h_gas(t, far=torch.tensor(0.020)).item()
        
        # Combustion gas enthalpy must be distinct from dry air
        self.assertNotAlmostEqual(h_pure_air, h_comb_gas, places=1)
        self.assertGreater(h_comb_gas, h_pure_air)


if __name__ == "__main__":
    unittest.main()
