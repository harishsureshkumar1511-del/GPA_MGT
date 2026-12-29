"""Unit Tests for Residual-Based Adaptive Sampling (RAD, Wu et al., 2023)."""
import os
import tempfile
import unittest
import numpy as np

from src.data_generator.lhs_sampler import ResidualAdaptiveSampler
from src.training.trainer import PINNTrainer


class TestRADSampling(unittest.TestCase):
    def test_rad_probability_concentration(self):
        """Verify RAD assigns higher sampling probability to high-residual points."""
        sampler = ResidualAdaptiveSampler(k=1.0, c=1.0, seed=42)
        residuals = np.array([0.01, 0.01, 0.01, 10.0], dtype=np.float64)
        probs = sampler.compute_sampling_weights(residuals)

        self.assertAlmostEqual(float(np.sum(probs)), 1.0, places=6)
        self.assertGreater(probs[3], probs[0] * 2.0)

        indices = sampler.sample_indices(residuals, n_samples=100)
        self.assertEqual(len(indices), 100)
        # High-residual index (3) should be sampled most frequently
        self.assertGreater(int(np.sum(indices == 3)), 40)

    @unittest.skipUnless(os.path.exists("data/synthetic/MGT_PINN_Train_quick.csv"), "Synthetic quick CSVs not present in repo")
    def test_trainer_with_rad_enabled(self):
        """Verify PINNTrainer executes cleanly with rad_interval=1."""
        with tempfile.TemporaryDirectory(prefix="mgt_rad_test_") as tmp_dir:
            trainer = PINNTrainer(
                train_csv="data/synthetic/MGT_PINN_Train_quick.csv",
                test_csv="data/synthetic/MGT_PINN_Test_quick.csv",
                checkpoint_dir=tmp_dir,
                device="cpu",
                rad_interval=1,
            )
            history = trainer.train(max_epochs=2, max_epochs_lbfgs=1)
            self.assertEqual(len(history["total_loss"]), 3)
            self.assertFalse(np.isnan(history["total_loss"]).any())


if __name__ == "__main__":
    unittest.main()
