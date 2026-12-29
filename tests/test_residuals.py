"""Unit Tests for Physics DAE Residual Functions and Gradient Annealer."""
import unittest
import torch
import torch.nn as nn

from src.thermodynamics.nasa_polynomials import NASAPolynomials
from src.physics.residuals import AerothermalResidualEngine
from src.physics.annealing import GradientAnnealer
from src.models.pinn_dae import DualHeadMGT_PINN


class TestResiduals(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.thermo = NASAPolynomials()
        self.engine = AerothermalResidualEngine(thermo=self.thermo)

        # Calibrated MTT EnerTwin 3 kWe nominal design point operating conditions:
        # Pt1 = 1.0079 bar, Tt1 = 288.15 K, N = 240,000 RPM, Ps3 = 2.877 bar (Pt3 = 3.006 bar),
        # Tt3 = 429.10 K, Tt5 = 1095.23 K, Wf = 0.0005543 kg/s, Tt6 = 537.30 K, Pelec = 3.0 kW
        self.z_nominal = torch.tensor([[
            1.007935, 288.15, 240000.0, 2.87700, 429.097, 1095.235, 0.0005543, 537.295, 3.0
        ]], dtype=torch.float32)

        # Baseline clean engine health (zero degradation)
        self.health_clean = torch.tensor([[0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)

        # Nominal latent states: Tt4 ~ 1333.4 K, Pt4 ~ 2.843 bar, m_dot_a ~ 0.05358 kg/s
        self.latent_nominal = torch.tensor([[1333.415, 2.8432, 0.05358]], dtype=torch.float32)

    def test_residual_evaluation_and_shapes(self):
        """Verify all 5 residual terms evaluate without NaN/Inf and return expected shapes."""
        res_dict = self.engine(self.z_nominal, self.latent_nominal, self.health_clean)
        
        expected_keys = ["R_comp", "R_recup", "R_comb_turb", "R_shaft", "L_bounds"]
        for k in expected_keys:
            self.assertIn(k, res_dict)
            val = res_dict[k]
            self.assertEqual(val.shape, (1, 1))
            self.assertFalse(torch.isnan(val).any(), f"{k} produced NaN!")
            self.assertFalse(torch.isinf(val).any(), f"{k} produced Inf!")

    def test_clean_engine_residuals_magnitude(self):
        """Verify that at calibrated design point, dimensionless residuals are small (< 0.20)."""
        res_dict = self.engine(self.z_nominal, self.latent_nominal, self.health_clean)
        
        self.assertLess(torch.abs(res_dict["R_comp"]).item(), 0.20)
        self.assertLess(torch.abs(res_dict["R_recup"]).item(), 0.20)
        self.assertLess(torch.abs(res_dict["R_shaft"]).item(), 0.20)
        # Clean engine within physical bounds should have zero bounds penalty
        self.assertAlmostEqual(res_dict["L_bounds"].item(), 0.0, places=4)

    def test_thermodynamic_bounds_penalty_trigger(self):
        """Verify that violating 2nd Law or efficiency limits heavily triggers L_bounds penalty."""
        # Inject unphysical 40% compressor efficiency degradation
        health_violation = torch.tensor([[-0.40, 0.0, -0.30, 0.0]], dtype=torch.float32)
        latent_violation = torch.tensor([[2000.0, 6.0, 0.150]], dtype=torch.float32) # Extreme TIT and flow

        penalty = self.engine.compute_thermodynamic_bounds_penalty(health_violation, latent_violation)
        self.assertGreater(penalty.item(), 1.0, "Bounds penalty failed to trigger on physical violations!")

    def test_autograd_differentiability_through_residuals(self):
        """Verify that physics residuals propagate non-zero autograd gradients into PINN weights."""
        model = DualHeadMGT_PINN(in_features=9)
        latent, health = model(self.z_nominal)
        
        residuals = self.engine(self.z_nominal, latent, health)
        
        # Loss as sum of squared physics residuals
        loss = (
            torch.sum(residuals["R_comp"] ** 2) +
            torch.sum(residuals["R_recup"] ** 2) +
            torch.sum(residuals["R_comb_turb"] ** 2) +
            torch.sum(residuals["R_shaft"] ** 2) +
            torch.sum(residuals["L_bounds"])
        )
        loss.backward()

        has_grad = any(p.grad is not None and torch.sum(torch.abs(p.grad)) > 0 for p in model.parameters())
        self.assertTrue(has_grad, "Physics residuals failed to backpropagate gradients to model parameters!")

    def test_gradient_annealing_update(self):
        """Verify GradientAnnealer computes positive non-zero adaptive loss weights."""
        model = DualHeadMGT_PINN(in_features=9)
        latent, health = model(self.z_nominal)
        residuals = self.engine(self.z_nominal, latent, health)

        loss_data = torch.sum(latent ** 2)
        residual_losses = {k: torch.sum(v ** 2) for k, v in residuals.items()}

        annealer = GradientAnnealer(beta=0.9, epsilon=1e-6)
        shared_params = list(model.trunk.parameters())
        
        weights = annealer.update_weights(loss_data, residual_losses, shared_params)
        
        for k in annealer.keys:
            self.assertIn(k, weights)
            self.assertGreater(weights[k], 0.0)
            self.assertFalse(torch.isnan(torch.tensor(weights[k])))


if __name__ == "__main__":
    unittest.main()
