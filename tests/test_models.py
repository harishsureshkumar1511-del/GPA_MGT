"""Unit Tests for Dual-Head Network Architecture and Gradients."""
import unittest
import torch
import torch.nn as nn

from src.models.trunk import SharedRepresentationTrunk
from src.models.heads import LatentStateHead, HealthDegradationHead
from src.models.pinn_dae import DualHeadMGT_PINN


class TestModelArchitecture(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.batch_size = 16
        self.in_features = 7
        self.dummy_input = torch.randn(self.batch_size, self.in_features)

    def test_trunk_output_shape(self):
        """Verify trunk processes input tensor to 128-dim feature representation."""
        trunk = SharedRepresentationTrunk(in_features=self.in_features, hidden_dims=[128, 128, 128, 128])
        feat = trunk(self.dummy_input)
        self.assertEqual(feat.shape, (self.batch_size, 128))
        self.assertFalse(torch.isnan(feat).any())

    def test_latent_head_output_shape_and_range(self):
        """Verify latent state head outputs [B, 3] within realistic physical bounds."""
        head = LatentStateHead(in_features=128, out_features=3)
        dummy_feat = torch.randn(self.batch_size, 128)
        latent = head(dummy_feat)
        self.assertEqual(latent.shape, (self.batch_size, 3))
        # Tt4 (TIT) should be positive and around 1000-1600 K
        self.assertTrue((latent[:, 0] > 900.0).all() and (latent[:, 0] < 1700.0).all())
        # Pt4 should be positive and around 1-4 bar
        self.assertTrue((latent[:, 1] > 0.5).all() and (latent[:, 1] < 4.5).all())
        # m_dot_a should be positive and around 0.01-0.10 kg/s
        self.assertTrue((latent[:, 2] > 0.01).all() and (latent[:, 2] < 0.10).all())

    def test_health_head_output_bounds(self):
        """Verify health degradation head is strictly bounded by scaling factors."""
        scaling = [0.15, 0.10, 0.10, 0.15]
        head = HealthDegradationHead(in_features=128, scaling_factors=scaling)
        dummy_feat = torch.randn(100, 128) * 10.0 # Extreme activations
        health = head(dummy_feat)
        self.assertEqual(health.shape, (100, 4))
        for i, bound in enumerate(scaling):
            self.assertTrue((torch.abs(health[:, i]) <= bound + 1e-5).all())

    def test_composite_dual_head_pinn_forward_and_backward(self):
        """Verify full DualHeadMGT_PINN forward pass and non-zero autograd gradients."""
        model = DualHeadMGT_PINN(in_features=7)
        latent, health = model(self.dummy_input)
        
        self.assertEqual(latent.shape, (self.batch_size, 3))
        self.assertEqual(health.shape, (self.batch_size, 4))

        # Check autograd backpropagation
        loss = torch.sum(latent ** 2) + torch.sum(health ** 2)
        loss.backward()

        # Verify non-zero gradients on trunk and both heads
        has_trunk_grad = any(p.grad is not None and torch.sum(torch.abs(p.grad)) > 0 for p in model.trunk.parameters())
        has_latent_grad = any(p.grad is not None and torch.sum(torch.abs(p.grad)) > 0 for p in model.latent_head.parameters())
        has_health_grad = any(p.grad is not None and torch.sum(torch.abs(p.grad)) > 0 for p in model.health_head.parameters())

        self.assertTrue(has_trunk_grad, "Trunk received zero gradients!")
        self.assertTrue(has_latent_grad, "Latent head received zero gradients!")
        self.assertTrue(has_health_grad, "Health head received zero gradients!")


if __name__ == "__main__":
    unittest.main()
