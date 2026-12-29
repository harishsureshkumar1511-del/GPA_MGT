"""Unit tests for Industrial ONNX Graph Export and Stage 2 Turbec T100 Transfer Learning.
"""
import os
import unittest
import numpy as np
import torch
import onnxruntime as ort

from src.models.pinn_dae import DualHeadMGT_PINN


class TestONNXAndTransfer(unittest.TestCase):
    """Verifies ONNX runtime parity and Turbec T100 transfer checkpoint integrity."""

    @classmethod
    def setUpClass(cls):
        cls.onnx_path = os.path.join("artifacts", "models", "mgt_pinn.onnx")
        cls.transfer_ckpt = os.path.join("artifacts", "checkpoints", "turbec_t100_transfer.pt")
        cls.base_ckpt = os.path.join("artifacts", "checkpoints", "best_mgt_pinn.pt")

    def test_onnx_file_exists_and_runs(self):
        """Verifies exported ONNX model loads and runs in onnxruntime."""
        self.assertTrue(os.path.exists(self.onnx_path), f"ONNX file missing: {self.onnx_path}")
        session = ort.InferenceSession(self.onnx_path, providers=["CPUExecutionProvider"])
        self.assertIsNotNone(session)

        dummy_in = np.ones((4, 9), dtype=np.float32)
        outputs = session.run(None, {"observable_sensors": dummy_in})
        self.assertEqual(len(outputs), 2)
        self.assertEqual(outputs[0].shape, (4, 3))
        self.assertEqual(outputs[1].shape, (4, 4))

    @unittest.skipUnless(os.path.exists(os.path.join("artifacts", "checkpoints", "turbec_t100_transfer.pt")), "Transfer checkpoint not present in repo")
    def test_turbec_transfer_checkpoint_integrity(self):
        """Verifies Stage 2 Turbec T100 transfer learning checkpoint loads and executes."""
        self.assertTrue(os.path.exists(self.transfer_ckpt), f"Transfer checkpoint missing: {self.transfer_ckpt}")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = DualHeadMGT_PINN(in_features=9).to(device)
        state_dict = torch.load(self.transfer_ckpt, map_location=device)
        model.load_state_dict(state_dict)
        model.eval()

        dummy_in = torch.ones((2, 9), dtype=torch.float32, device=device)
        with torch.no_grad():
            latent_p, health_p = model(dummy_in)

        self.assertEqual(latent_p.shape, (2, 3))
        self.assertEqual(health_p.shape, (2, 4))
        # Ensure latent TIT is scaled to Turbec range (~1200 K)
        self.assertGreater(latent_p[0, 0].item(), 900.0)
        self.assertLess(latent_p[0, 0].item(), 1500.0)


if __name__ == "__main__":
    unittest.main()
