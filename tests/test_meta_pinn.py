"""Unit Tests for Multi-Scale Engine Profiles (C30, C65, C200) and Meta-PINN Pipeline."""
import os
import tempfile
import unittest
import pandas as pd

from src.physics.engine_profile import EngineProfile
from src.training.meta_pinn import train_meta_pinn, eval_few_shot_unseen
from src.evaluation.validate_capstone_field import validate_field_operational_data, DEFAULT_FIELD_CSV
from src.evaluation.validate_turbec_fleet import validate_turbec_fleet, DEFAULT_TURBEC_FLEET_CSV


class TestMetaPINNPipeline(unittest.TestCase):
    def test_capstone_profiles_loaded(self):
        """Verify Capstone C30, C65, and C200 YAML profiles load with valid power and speed specs."""
        for name, expected_kw in [("capstone_c30", 30.0), ("capstone_c65", 65.0), ("capstone_c200", 200.0)]:
            prof = EngineProfile.get_profile(name)
            self.assertAlmostEqual(prof.rated_power_kWe, expected_kw, places=1)
            self.assertGreater(prof.A4_throat, 0.0)

    @unittest.skipUnless(os.path.exists("data/synthetic/capstone_c30/CAPSTONE_C30_Train.csv"), "Synthetic cohort CSVs not present in repo")
    def test_capstone_synthetic_cohorts_physical_closure(self):
        """Verify generated 30/65/200 kWe datasets satisfy strict 0D mass and shaft conservation."""
        expected_paths = [
            "data/synthetic/capstone_c30/CAPSTONE_C30_Train.csv",
            "data/synthetic/capstone_c65/CAPSTONE_C65_Train.csv",
            "data/synthetic/capstone_c200/CAPSTONE_C200_Train.csv",
        ]
        for p in expected_paths:
            self.assertTrue(os.path.exists(p), f"Missing cohort CSV: {p}")
            df = pd.read_csv(p)
            self.assertGreaterEqual(len(df), 200)
            self.assertLess(df["Truth_R_mass"].abs().max(), 1e-4)
            self.assertLess(df["Truth_R_shaft"].abs().max(), 1e-4)

    @unittest.skipUnless(os.path.exists("data/synthetic/capstone_c30/CAPSTONE_C30_Train.csv"), "Synthetic cohort CSVs not present in repo")
    def test_meta_pinn_dry_run_isolated(self):
        """Verify Meta-PINN Reptile training & unseen C200 evaluation run cleanly in temp dir."""
        with tempfile.TemporaryDirectory(prefix="mgt_meta_test_") as tmp:
            ckpt = os.path.join(tmp, "meta_init.pt")
            rpt = os.path.join(tmp, "meta_report.json")
            train_meta_pinn(
                source_engines=["capstone_c30", "capstone_c65"],
                meta_epochs=2,
                shots=16,
                inner_steps=2,
                checkpoint_path=ckpt,
                init_checkpoint=None,
                device_str="cpu",
            )
            self.assertTrue(os.path.exists(ckpt))
            res = eval_few_shot_unseen(
                target_engine="capstone_c200",
                checkpoint_path=ckpt,
                shots_list=(16,),
                adapt_steps=2,
                report_path=rpt,
                device_str="cpu",
            )
            self.assertIn("16_shot", res["few_shot"])
            self.assertGreater(res["few_shot"]["16_shot"]["latent_mape_pct"], 0.0)

    def test_capstone_and_turbec_field_validators_isolated(self):
        """Verify Capstone C30/C200 and Turbec T100 real-fleet validators run cleanly when data is present."""
        with tempfile.TemporaryDirectory(prefix="mgt_field_test_") as tmp:
            if os.path.exists(DEFAULT_FIELD_CSV) and os.path.exists("artifacts/checkpoints/meta_pinn_init.pt"):
                cap_out = os.path.join(tmp, "capstone_val.csv")
                df_cap = validate_field_operational_data(
                    field_csv=DEFAULT_FIELD_CSV,
                    checkpoint="artifacts/checkpoints/meta_pinn_init.pt",
                    adapt_shots=16,
                    adapt_steps=5,
                    physics_refine=False,
                    output_csv=cap_out,
                    device_str="cpu",
                )
                self.assertEqual(len(df_cap), 10)
                self.assertTrue(os.path.exists(cap_out))

            if os.path.exists(DEFAULT_TURBEC_FLEET_CSV) and os.path.exists("artifacts/checkpoints/turbec_t100_transfer.pt"):
                tur_out = os.path.join(tmp, "turbec_val.csv")
                df_tur = validate_turbec_fleet(
                    fleet_csv=DEFAULT_TURBEC_FLEET_CSV,
                    checkpoint="artifacts/checkpoints/turbec_t100_transfer.pt",
                    output_csv=tur_out,
                    device_str="cpu",
                )
                self.assertEqual(len(df_tur), 15)
                healthy = df_tur[df_tur["Operating_Mode"] == "Nominal_CHP"]
                self.assertEqual(int((healthy["False_Alarm"] == "YES").sum()), 0)


if __name__ == "__main__":
    unittest.main()
