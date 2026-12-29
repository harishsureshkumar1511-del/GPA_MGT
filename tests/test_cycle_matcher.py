"""Unit Tests for 0D Non-Linear Newton-Raphson MGT Cycle Matcher.

Tests design point convergence, compressor fouling, recuperator leakage,
ambient temperature sweeps, and First Law energy closure.
"""
import unittest
import os
import sys

# Ensure src is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data_generator.cycle_matcher import CycleMatcher

class TestCycleMatcher(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.matcher = CycleMatcher()

    def test_design_point_convergence(self):
        """Test clean engine design point (240k RPM, 3.0 kW, ISA) converges within tolerance."""
        res = self.matcher.solve_operating_point(Tamb=288.15, Pamb=1.01325, N_rpm=240000.0, Pelec_kW=3.0)
        self.assertTrue(res.get("Converged"), "Design point failed to converge!")
        self.assertLess(abs(res["Truth_R_mass"]), 1e-4, f"Mass residual too high: {res['Truth_R_mass']}")
        self.assertLess(abs(res["Truth_R_shaft"]), 1e-4, f"Shaft power residual too high: {res['Truth_R_shaft']}")
        
        # Verify physical thermodynamic ranges for MTT EnerTwin
        self.assertGreater(res["Truth_Pt3"], 2.8)
        self.assertLess(res["Truth_Pt3"], 3.3)
        self.assertGreater(res["Truth_Tt4"], 1200.0)
        self.assertLess(res["Truth_Tt4"], 1400.0)
        self.assertGreater(res["Truth_Tt5"], 980.0)
        self.assertLess(res["Truth_Tt5"], 1150.0)
        self.assertGreater(res["Truth_Tt34"], 900.0)
        self.assertLess(res["Truth_Tt34"], 1100.0)

    def test_recuperator_energy_closure(self):
        """Verify First Law energy conservation across the recuperator shell."""
        res = self.matcher.solve_operating_point(Tamb=288.15, Pamb=1.01325, N_rpm=240000.0, Pelec_kW=3.0)
        
        m_a = res["Truth_W_air"]
        Wf = res["Truth_Wf"]
        Tt3 = res["Truth_Tt3"]
        Tt34 = res["Truth_Tt34"]
        Tt5 = res["Truth_Tt5"]
        Tt6 = res["Truth_Tt6"]
        
        # Q_air = m_a * (h(T34) - h(T3))
        h_t34 = float(self.matcher.thermo.h_air(Tt34))
        h_t3 = float(self.matcher.thermo.h_air(Tt3))
        q_air = m_a * (h_t34 - h_t3)
        
        # Q_gas = (m_a + Wf) * (h_gas(T5) - h_gas(T6))
        far = res["Truth_FAR"]
        h_t5 = float(self.matcher.thermo.h_gas(Tt5, far))
        h_t6 = float(self.matcher.thermo.h_gas(Tt6, far))
        q_gas = (m_a + Wf) * (h_t5 - h_t6) * 0.985 # Including 1.5% shell loss
        
        err_pct = abs(q_air - q_gas) / q_air * 100.0
        self.assertLess(err_pct, 1.0, f"Recuperator First-Law energy mismatch: {err_pct:.3f}% (Q_air={q_air:.2f} kW, Q_gas={q_gas:.2f} kW)")

    def test_compressor_fouling_response(self):
        """Verify that compressor fouling correctly increases fuel burn and decreases PR."""
        clean = self.matcher.solve_operating_point(Tamb=288.15, Pamb=1.01325, N_rpm=240000.0, Pelec_kW=3.0)
        fouled = self.matcher.solve_operating_point(
            Tamb=288.15, Pamb=1.01325, N_rpm=240000.0, Pelec_kW=3.0,
            d_eta_c=-0.05, d_Gamma_c=-0.04
        )
        self.assertTrue(fouled.get("Converged"))
        # Fouling must decrease pressure ratio
        self.assertLess(fouled["Truth_Pt3"], clean["Truth_Pt3"])
        # Fouling must increase fuel flow to maintain 3 kW load
        self.assertGreater(fouled["Truth_Wf"], clean["Truth_Wf"])

    def test_ambient_temperature_sweep(self):
        """Verify solver convergence across extreme hot and cold days (-10 C to +35 C)."""
        for Tamb in [263.15, 288.15, 308.15]:
            res = self.matcher.solve_operating_point(Tamb=Tamb, Pamb=1.01325, N_rpm=240000.0, Pelec_kW=2.5)
            self.assertTrue(res.get("Converged"), f"Failed to converge at Tamb={Tamb} K")

    def test_high_altitude_extreme_cold_envelope(self):
        """Verify solver convergence and physical density scaling at High Altitude (3000m, 0.70-0.94 bar)
        and Extreme Cold (-30 C to 0 C, 243 K - 273 K).
        """
        for Pamb in [0.70, 0.85, 0.94]:
            for Tamb in [243.15, 260.0, 273.15]:
                res = self.matcher.solve_operating_point(Tamb=Tamb, Pamb=Pamb, N_rpm=240000.0, Pelec_kW=2.0)
                self.assertTrue(res.get("Converged"), f"Failed to converge at high alt/cold: Pamb={Pamb} bar, Tamb={Tamb} K")
                # Air mass flow across high altitude and cold envelope spans ~0.030 to ~0.065 kg/s
                self.assertLess(res["Truth_W_air"], 0.065)
                self.assertGreater(res["Truth_W_air"], 0.030)

if __name__ == "__main__":
    unittest.main()
