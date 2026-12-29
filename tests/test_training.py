"""Unit Tests for Dataset Loader and PINN GPU Training Loop.

Checkpoint Isolation Policy
----------------------------
Unit tests MUST NOT read from or write to the production checkpoint directory
``artifacts/checkpoints/``.  Every test that instantiates PINNTrainer is given
an isolated ``tempfile.TemporaryDirectory`` as its checkpoint_dir; the directory
is automatically deleted (even on test failure) by tearDown.
"""
import os
import tempfile
import unittest

import torch

from src.training.dataset import MGTPINNDataset
from src.training.trainer import PINNTrainer


class TestTrainingHarness(unittest.TestCase):
    def setUp(self):
        self.train_csv = "data/synthetic/MGT_PINN_Train_quick.csv"
        self.test_csv  = "data/synthetic/MGT_PINN_Test_quick.csv"
        # Isolated temp directory — never touches artifacts/checkpoints/
        self._tmp_dir = tempfile.TemporaryDirectory(prefix="mgt_pinn_test_ckpt_")
        self.test_checkpoint_dir = self._tmp_dir.name

    def tearDown(self):
        # Guaranteed cleanup regardless of test outcome
        self._tmp_dir.cleanup()

    @unittest.skipUnless(os.path.exists("data/synthetic/MGT_PINN_Train_quick.csv"), "Synthetic quick CSVs not present in repo")
    def test_dataset_loader_shapes_and_values(self):
        """Verify MGTPINNDataset parses synthetic CSV and returns valid standardized tensors."""
        dataset = MGTPINNDataset(self.train_csv, is_train=True)
        self.assertGreater(len(dataset), 0)

        item = dataset[0]
        self.assertIn("z_norm", item)
        self.assertIn("z_phys", item)
        self.assertIn("latent_true", item)
        self.assertIn("health_true", item)

        self.assertEqual(item["z_norm"].shape, (9,))
        self.assertEqual(item["z_phys"].shape, (9,))
        self.assertEqual(item["latent_true"].shape, (3,))
        self.assertEqual(item["health_true"].shape, (4,))

        # Verify no NaNs
        for k, v in item.items():
            self.assertFalse(torch.isnan(v).any(), f"{k} contains NaN!")

    @unittest.skipUnless(os.path.exists("data/synthetic/MGT_PINN_Train_quick.csv"), "Synthetic quick CSVs not present in repo")
    def test_trainer_short_execution(self):
        """Verify PINNTrainer executes AdamW pretraining and L-BFGS fine-tuning
        without touching the production checkpoint directory."""
        trainer = PINNTrainer(
            train_csv=self.train_csv,
            test_csv=self.test_csv,
            checkpoint_dir=self.test_checkpoint_dir,  # isolated temp dir
            device="cpu",  # run on CPU for unit-test speed
        )
        history = trainer.train(max_epochs=2, max_epochs_lbfgs=1)
        self.assertGreaterEqual(len(history["total_loss"]), 3)
        for loss_val in history["total_loss"]:
            self.assertFalse(torch.isnan(torch.tensor(loss_val)), "Training loss produced NaN!")
            self.assertGreater(loss_val, 0.0)

        # --- Checkpoint isolation assertion ---
        # Confirm PINNTrainer wrote into the isolated temp dir (not production).
        temp_ckpt = os.path.join(self.test_checkpoint_dir, "best_mgt_pinn.pt")
        self.assertTrue(
            os.path.exists(temp_ckpt),
            "PINNTrainer did not write best_mgt_pinn.pt to the isolated test checkpoint dir."
        )

        # Confirm the production checkpoint dir path is NOT the same as the temp dir.
        prod_ckpt_dir = os.path.abspath(os.path.join("artifacts", "checkpoints"))
        self.assertNotEqual(
            os.path.abspath(self.test_checkpoint_dir),
            prod_ckpt_dir,
            "Test checkpoint_dir resolves to the production artifacts directory!"
        )


if __name__ == "__main__":
    unittest.main()
