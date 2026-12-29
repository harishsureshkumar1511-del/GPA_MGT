"""Unit Tests for Aerothermal Station States and Diffuser Dynamic Head Transformations.

Tests SAE ARP 755A station vector packing/unpacking, diffuser total-to-static
conversions, and batched PyTorch tensor compatibility.
"""
import unittest
import torch
import os
import sys

# Ensure src is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.thermodynamics.station_states import (
    DiffuserDynamicHeadModel,
    AerothermalStationVector,
    IDX_PT1, IDX_TT1, IDX_N, IDX_PS3, IDX_TT3, IDX_TT5, IDX_WF,
    IDX_LAT_TT4, IDX_LAT_PT4, IDX_LAT_MA,
    IDX_HLT_ETA_C, IDX_HLT_GAMMA_C, IDX_HLT_ETA_T, IDX_HLT_EPS_REC
)

class TestStationStates(unittest.TestCase):
    def setUp(self):
        self.diffuser = DiffuserDynamicHeadModel(default_recovery_ratio=1.045)

    def test_diffuser_default_recovery(self):
        """Test empirical diffuser recovery: Pt3 = Ps3 * 1.045."""
        Ps3 = torch.tensor([3.004]) # MTT EnerTwin baseline casing static pressure [bar]
        Pt3 = self.diffuser(Ps3)
        expected = 3.004 * 1.045
        self.assertAlmostEqual(float(Pt3), expected, places=4,
                               msg=f"Expected Pt3={expected:.4f}, got {float(Pt3):.4f}")

    def test_diffuser_mach_number_isentropic_relation(self):
        """Test isentropic Mach dynamic head: Pt3 = Ps3 * (1 + (gamma-1)/2 * M^2)^(gamma/(gamma-1))."""
        Ps3 = torch.tensor([3.004])
        M3 = torch.tensor([0.25])
        gamma = torch.tensor([1.385])
        
        Pt3 = self.diffuser(Ps3, M3=M3, gamma=gamma)
        expected = float(Ps3 * (1.0 + 0.5 * (1.385 - 1.0) * (0.25 ** 2)) ** (1.385 / (1.385 - 1.0)))
        self.assertAlmostEqual(float(Pt3), expected, places=4,
                               msg=f"Expected Pt3={expected:.4f}, got {float(Pt3):.4f}")

    def test_pack_unpack_observables_roundtrip(self):
        """Test packing and unpacking of 7-channel observable measurement vector z."""
        B = 64
        Pt1 = torch.full((B, 1), 1.013)
        Tt1 = torch.full((B, 1), 288.15)
        N   = torch.full((B, 1), 240000.0)
        Ps3 = torch.full((B, 1), 3.004)
        Tt3 = torch.full((B, 1), 446.9)
        Tt5 = torch.full((B, 1), 1055.0)
        Wf  = torch.full((B, 1), 0.000635)

        z = AerothermalStationVector.pack_observables(Pt1, Tt1, N, Ps3, Tt3, Tt5, Wf)
        self.assertEqual(z.shape, (B, 7))

        unpacked = AerothermalStationVector.unpack_observables(z)
        self.assertTrue(torch.allclose(unpacked["Pt1"], Pt1))
        self.assertTrue(torch.allclose(unpacked["Tt1"], Tt1))
        self.assertTrue(torch.allclose(unpacked["N"], N))
        self.assertTrue(torch.allclose(unpacked["Ps3"], Ps3))
        self.assertTrue(torch.allclose(unpacked["Tt3"], Tt3))
        self.assertTrue(torch.allclose(unpacked["Tt5"], Tt5))
        self.assertTrue(torch.allclose(unpacked["Wf"], Wf))

    def test_pack_unpack_latent_states_roundtrip(self):
        """Test packing and unpacking of 3-channel latent state vector y."""
        B = 64
        Tt4 = torch.full((B, 1), 1320.0)
        Pt4 = torch.full((B, 1), 2.955)
        m_dot_a = torch.full((B, 1), 0.0563)

        y = AerothermalStationVector.pack_latent_states(Tt4, Pt4, m_dot_a)
        self.assertEqual(y.shape, (B, 3))

        unpacked = AerothermalStationVector.unpack_latent_states(y)
        self.assertTrue(torch.allclose(unpacked["Tt4"], Tt4))
        self.assertTrue(torch.allclose(unpacked["Pt4"], Pt4))
        self.assertTrue(torch.allclose(unpacked["m_dot_a"], m_dot_a))

    def test_pack_unpack_health_vector_roundtrip(self):
        """Test packing and unpacking of 4-channel health degradation vector x."""
        B = 64
        d_eta_c   = torch.full((B, 1), -0.042)
        d_Gamma_c = torch.full((B, 1), -0.035)
        d_eta_t   = torch.full((B, 1), -0.028)
        d_eps_rec = torch.full((B, 1), -0.050)

        x = AerothermalStationVector.pack_health_vector(d_eta_c, d_Gamma_c, d_eta_t, d_eps_rec)
        self.assertEqual(x.shape, (B, 4))

        unpacked = AerothermalStationVector.unpack_health_vector(x)
        self.assertTrue(torch.allclose(unpacked["d_eta_c"], d_eta_c))
        self.assertTrue(torch.allclose(unpacked["d_Gamma_c"], d_Gamma_c))
        self.assertTrue(torch.allclose(unpacked["d_eta_t"], d_eta_t))
        self.assertTrue(torch.allclose(unpacked["d_eps_rec"], d_eps_rec))

if __name__ == "__main__":
    unittest.main()
