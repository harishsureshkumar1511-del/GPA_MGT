"""Unit Tests for Multi-Class EngineProfile Abstraction and Dual-Engine PINN Scaling.

Verifies:
  1. EngineProfile loading and parameter integrity for MTT EnerTwin (3 kWe) and Turbec T100 (100 kWe).
  2. Dynamic head anchoring in DualHeadMGT_PINN across both engine scales.
  3. Parameterized AerothermalResidualEngine residual evaluation and bounds.
  4. Automatic engine profile detection in MGTPINNDataset.
  5. Physical mass and shaft power closure in synthetic Turbec T100 datasets (< 1e-5).
"""

import os
import unittest
import numpy as np
import pandas as pd
import torch

from src.physics.engine_profile import EngineProfile
from src.physics.residuals import AerothermalResidualEngine
from src.models.pinn_dae import DualHeadMGT_PINN
from src.training.dataset import MGTPINNDataset


class TestMultiEngineProfiles(unittest.TestCase):
    """Test suite verifying seamless scaling from 3 kWe to 100 kWe class."""

    def test_engine_profile_loading(self):
        """Verify EngineProfile loads both MTT EnerTwin and Turbec T100 configs correctly."""
        mtt = EngineProfile.get_profile("mtt_enertwin")
        self.assertEqual(mtt.rated_power_kWe, 3.0)
        self.assertEqual(mtt.rated_speed_rpm, 240000.0)
        self.assertAlmostEqual(mtt.A4_throat, 0.000175, places=6)
        self.assertAlmostEqual(mtt.ploss_nominal_kW, 4.65, places=2)

        turbec = EngineProfile.get_profile("turbec_t100")
        self.assertEqual(turbec.rated_power_kWe, 100.0)
        self.assertEqual(turbec.rated_speed_rpm, 70000.0)
        self.assertAlmostEqual(turbec.A4_throat, 0.001655, places=6)
        self.assertAlmostEqual(turbec.ploss_nominal_kW, 2.50, places=2)
        self.assertAlmostEqual(turbec.rated_air_mass_flow_kgs, 0.800, places=3)

    def test_dynamic_head_anchoring(self):
        """Verify DualHeadMGT_PINN configures correct latent bounds for both engine classes."""
        # MTT EnerTwin default
        m_mtt = DualHeadMGT_PINN(in_features=9, engine_profile="mtt_enertwin")
        self.assertAlmostEqual(m_mtt.latent_head.base_anchors[2].item(), 0.050, places=3)
        self.assertAlmostEqual(m_mtt.latent_head.scale_spans[2].item(), 0.035, places=3)

        # Turbec T100
        m_turbec = DualHeadMGT_PINN(in_features=9, engine_profile="turbec_t100")
        self.assertAlmostEqual(m_turbec.latent_head.base_anchors[2].item(), 0.650, places=3)
        self.assertAlmostEqual(m_turbec.latent_head.scale_spans[2].item(), 0.250, places=3)

        # Verify forward pass does not saturate on 100 kWe mass flows (~0.80 kg/s)
        dummy_in = torch.ones((4, 9), dtype=torch.float32)
        latent_out, health_out = m_turbec(dummy_in)
        # Flow prediction should be within [0.40, 0.90] kg/s
        self.assertTrue((latent_out[:, 2] >= 0.40).all())
        self.assertTrue((latent_out[:, 2] <= 0.90).all())

    def test_parameterized_residuals_evaluation(self):
        """Verify AerothermalResidualEngine correctly parameterizes for Turbec T100."""
        e_turbec = AerothermalResidualEngine(engine_profile="turbec_t100")
        self.assertAlmostEqual(e_turbec.A4_throat.item(), 0.001655, places=6)
        self.assertAlmostEqual(e_turbec.ploss_nominal_kW.item(), 2.50, places=2)
        self.assertAlmostEqual(e_turbec.capacity_m_dot_nom.item(), 0.800, places=3)

        # Nominal operating point for Turbec T100:
        # Pt1=1.013, Tt1=288.15, N=70000, Ps3=4.30, Tt3=490, Tt5=920, Wf=0.00720, Tt6=545, Pelec=100.0
        z_turbec = torch.tensor([[
            1.01325, 288.15, 70000.0, 4.30, 490.0, 920.0, 0.00720, 545.0, 100.0
        ]], dtype=torch.float32)
        latent_turbec = torch.tensor([[1223.15, 4.30, 0.800]], dtype=torch.float32)
        health_clean = torch.tensor([[0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)

        res_dict = e_turbec(z_turbec, latent_turbec, health_clean)
        for k, v in res_dict.items():
            self.assertFalse(torch.isnan(v).any(), f"Residual {k} produced NaN!")
            self.assertFalse(torch.isinf(v).any(), f"Residual {k} produced Inf!")
        
        # Bounds penalty for valid nominal state must be zero
        self.assertAlmostEqual(res_dict["L_bounds"].item(), 0.0, places=3)

    def test_dataset_auto_detection(self):
        """Verify MGTPINNDataset automatically detects Turbec T100 based on telemetry magnitude."""
        train_path = os.path.join("data", "synthetic", "turbec_t100", "Turbec_T100_Train.csv")
        if os.path.exists(train_path):
            ds = MGTPINNDataset(train_path)
            self.assertEqual(ds.engine_profile.name, "Turbec T100")
            self.assertEqual(ds.engine_profile.rated_power_kWe, 100.0)
            # Power normalizer must be 100.0, not 3.0
            self.assertAlmostEqual(ds.scale_vector[8], 100.0, places=2)
            self.assertAlmostEqual(ds.scale_vector[2], 70000.0, places=0)

    def test_turbec_dataset_physical_closure(self):
        """Verify generated Turbec dataset strictly satisfies First Law and choking conservation."""
        train_path = os.path.join("data", "synthetic", "turbec_t100", "Turbec_T100_Train.csv")
        test_path = os.path.join("data", "synthetic", "turbec_t100", "Turbec_T100_Test.csv")
        
        for p in [train_path, test_path]:
            if os.path.exists(p):
                df = pd.read_csv(p)
                self.assertGreater(len(df), 0)
                self.assertTrue((df["Converged"] == True).all(), f"Non-converged rows found in {p}")
                max_mass = df["Truth_R_mass"].abs().max()
                max_shaft = df["Truth_R_shaft"].abs().max()
                self.assertLess(max_mass, 1.0e-5, f"Mass residual exceeded 1e-5: {max_mass:.2e}")
                self.assertLess(max_shaft, 1.0e-5, f"Shaft power residual exceeded 1e-5: {max_shaft:.2e}")


if __name__ == "__main__":
    unittest.main()
