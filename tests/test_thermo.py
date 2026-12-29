"""Unit Tests for NASA Glenn Polynomial Enthalpies, Specific Heat, and Inversion Solvers.

Tests Gordon & McBride (1994) NASA RP-1311 benchmarks, temperature continuity,
combustion gas zero-reference states, and PyTorch autograd differentiability.
"""
import unittest
import torch
import os
import sys

# Ensure src is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.thermodynamics.nasa_polynomials import NASAEnthalpy

class TestNASAPolynomials(unittest.TestCase):
    def setUp(self):
        self.thermo = NASAEnthalpy()

    def test_reference_sensible_enthalpy(self):
        """Test that sensible enthalpy of air at T_ref = 298.15 K is identically 0.0 kJ/kg."""
        T_ref = torch.tensor(298.15)
        h_val = self.thermo.h_air(T_ref)
        self.assertAlmostEqual(float(h_val), 0.0, places=3,
                               msg=f"h_air(298.15) should be 0.0, got {float(h_val)}")

    def test_combustion_gas_reference_sensible_enthalpy(self):
        """Test that sensible enthalpy of combustion products at T_ref = 298.15 K is identically 0.0 kJ/kg."""
        T_ref = torch.tensor(298.15)
        far_values = [0.005, 0.015, 0.025, 0.058]
        for far in far_values:
            h_gas_ref = float(self.thermo.h_gas(T_ref, far))
            self.assertAlmostEqual(h_gas_ref, 0.0, places=3,
                                   msg=f"h_gas(298.15, far={far}) must be 0.0 kJ/kg, got {h_gas_ref}")

    def test_gordon_mcbride_1000k_benchmark(self):
        """Test Gordon & McBride benchmark at 1000 K within 0.15% (Target ~ 747.9 kJ/kg)."""
        T_1000 = torch.tensor(1000.0)
        h_1000 = float(self.thermo.h_air(T_1000))
        expected = 747.93
        pct_err = abs(h_1000 - expected) / expected * 100.0
        self.assertLess(pct_err, 0.1,
                        msg=f"At 1000K, expected ~{expected:.2f} kJ/kg, got {h_1000:.2f} kJ/kg (Error: {pct_err:.3f}%)")

    def test_temperature_continuity_at_1000k(self):
        """Verify C0 continuity of enthalpy and specific heat across the 1000 K piecewise boundary."""
        T_below = torch.tensor(999.999)
        T_above = torch.tensor(1000.001)
        
        h_below = float(self.thermo.h_air(T_below))
        h_above = float(self.thermo.h_air(T_above))
        self.assertAlmostEqual(h_below, h_above, places=2,
                               msg="Enthalpy discontinuity detected across 1000K boundary")

        cp_below = float(self.thermo.cp_air(T_below))
        cp_above = float(self.thermo.cp_air(T_above))
        self.assertAlmostEqual(cp_below, cp_above, places=3,
                               msg="cp discontinuity detected across 1000K boundary")

    def test_autograd_differentiability(self):
        """Verify that autograd d(h_air)/dT identically equals cp_air(T)."""
        T = torch.tensor([300.0, 500.0, 800.0, 1200.0], requires_grad=True)
        h = self.thermo.h_air(T)
        
        # Compute gradient via autograd
        grad_dh_dT = torch.autograd.grad(outputs=h.sum(), inputs=T, create_graph=True)[0]
        cp_analytical = self.thermo.cp_air(T)
        
        diff = torch.abs(grad_dh_dT - cp_analytical)
        max_diff = float(diff.detach().max())
        self.assertLess(max_diff, 1e-4,
                        msg=f"Autograd gradient d(h)/dT does not match cp(T). Max diff: {max_diff}")

    def test_temperature_from_enthalpy_inversion(self):
        """Verify that temperature_from_enthalpy recovers original temperature within 0.05 K."""
        T_orig = torch.tensor([350.0, 480.0, 750.0, 1050.0, 1300.0])
        h_vals = self.thermo.h_air(T_orig)
        T_recovered = self.thermo.temperature_from_enthalpy(h_vals)
        
        max_err = float(torch.abs(T_recovered - T_orig).max())
        self.assertLess(max_err, 0.05,
                        msg=f"Enthalpy temperature inversion error too high: {max_err:.4f} K")

    def test_temperature_from_pr_inversion(self):
        """Verify that temperature_from_pr recovers original temperature within 0.05 K."""
        T_orig = torch.tensor([320.0, 450.0, 600.0, 900.0, 1250.0])
        pr_vals = self.thermo.pr_air(T_orig)
        T_recovered = self.thermo.temperature_from_pr(pr_vals)
        
        max_err = float(torch.abs(T_recovered - T_orig).max())
        self.assertLess(max_err, 0.05,
                        msg=f"Relative pressure temperature inversion error too high: {max_err:.4f} K")

    def test_batched_tensor_operations(self):
        """Verify batched 2D tensor operations [256, 1] for neural network training compatibility."""
        batch_T = torch.linspace(300.0, 1400.0, 256).unsqueeze(1)
        batch_far = torch.linspace(0.01, 0.03, 256).unsqueeze(1)
        
        h_gas_batch = self.thermo.h_gas(batch_T, batch_far)
        self.assertEqual(h_gas_batch.shape, (256, 1))
        self.assertFalse(torch.isnan(h_gas_batch).any())
        
        T_rec = self.thermo.temperature_from_enthalpy(h_gas_batch, is_gas=True, far=batch_far)
        max_err = float(torch.abs(T_rec - batch_T).max())
        self.assertLess(max_err, 0.05, msg=f"Batched gas inversion error: {max_err} K")

if __name__ == "__main__":
    unittest.main()
