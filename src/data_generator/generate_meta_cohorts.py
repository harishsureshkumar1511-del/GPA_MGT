"""Multi-Scale Synthetic Cohort Generator for Meta-PINN Few-Shot Adaptation.

Generates steady-state 0D Newton-Raphson cycle datasets (250-300 rows per engine)
across multiple power classes (30 kWe Capstone C30, 65 kWe Capstone C65, 200 kWe Capstone C200)
with steady_state=True sensor instrumentation (no inter-row transient lag contamination).
"""
import argparse
import os
import sys
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from scipy.stats import qmc

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "..", ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.data_generator.cycle_matcher import CycleMatcher
from src.physics.engine_profile import EngineProfile


DEFAULT_META_ENGINES = ("capstone_c30", "capstone_c65", "capstone_c200")


def generate_engine_dataset(
    profile_name: str,
    n_target: int = 400,
    seed: int = 2026,
    output_base_dir: str = os.path.join(project_root, "data", "synthetic")
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, float]]:
    """Generates `n_target` converged steady-state operating points for the requested EngineProfile."""
    profile = EngineProfile.get_profile(profile_name)
    matcher = CycleMatcher(engine_profile=profile, steady_state=True)

    # Oversample slightly (1.35x) so exactly >= n_target converged rows are retained across wide envelope
    n_draw = max(n_target, int(np.ceil(n_target * 1.35)))
    sampler = qmc.LatinHypercube(d=8, seed=seed)
    unit_samples = sampler.random(n=n_draw)

    N_nom = profile.rated_speed_rpm
    P_nom = profile.rated_power_kWe

    records = []
    for i in range(n_draw):
        if len(records) >= n_target:
            break
        u = unit_samples[i]

        # Operational envelope: -15 C to +45 C ambient, 0.80 to 1.04 bar altitude
        Tamb = 258.15 + u[0] * 60.0
        Pamb = 0.800 + u[1] * 0.240

        # Wide speed & dispatch envelope: 58% to 115% rated speed, 18% to 140% load (covers derate & uprate OEM points)
        speed_frac = 0.58 + u[2] * 0.57
        N_rpm = speed_frac * N_nom
        norm_s = float(np.clip((speed_frac - 0.58) / 0.42, 0.0, 1.30))
        Pelec = P_nom * (0.20 + 0.80 * (norm_s ** 1.15) + (u[3] - 0.5) * 0.50)
        Pelec = float(np.clip(Pelec, 0.18 * P_nom, 1.40 * P_nom))

        # 40% clean healthy points, 60% single & coupled component faults
        d_eta_c, d_Gamma_c, d_eta_t, d_eps_rec, d_A4 = 0.0, 0.0, 0.0, 0.0, 0.0
        if u[4] > 0.40:
            fault_mode = int((u[4] - 0.40) / 0.15) # 4 bins across 0.40..1.00
            if fault_mode == 0:
                d_eta_c = float(-0.01 - u[5] * 0.07)
                d_Gamma_c = float(1.5 * d_eta_c)
            elif fault_mode == 1:
                d_eta_t = float(-0.01 - u[6] * 0.05)
            elif fault_mode == 2:
                d_eps_rec = float(-0.02 - u[7] * 0.09)
            else:
                d_eta_c = float(-0.01 - u[5] * 0.05)
                d_Gamma_c = float(1.5 * d_eta_c)
                d_eta_t = float(-0.01 - u[6] * 0.04)
                d_eps_rec = float(-0.02 - u[7] * 0.06)

        res = matcher.solve_operating_point(
            Tamb=Tamb,
            Pamb=Pamb,
            N_rpm=N_rpm,
            Pelec_kW=Pelec,
            d_eta_c=d_eta_c,
            d_Gamma_c=d_Gamma_c,
            d_eta_t=d_eta_t,
            d_A4=d_A4,
            d_eps_rec=d_eps_rec,
            max_iter=40,
            tol=1e-5
        )
        if res.get("Converged", False):
            records.append(res)

    df = pd.DataFrame(records)
    if df.empty:
        raise RuntimeError(f"CycleMatcher failed to converge any rows for profile '{profile_name}'.")

    out_dir = os.path.join(output_base_dir, profile_name)
    os.makedirs(out_dir, exist_ok=True)

    n_train = int(len(df) * 0.80)
    df_train = df.iloc[:n_train].copy()
    df_test = df.iloc[n_train:].copy()

    tag = profile_name.upper()
    train_path = os.path.join(out_dir, f"{tag}_Train.csv")
    test_path = os.path.join(out_dir, f"{tag}_Test.csv")
    df_train.to_csv(train_path, index=False)
    df_test.to_csv(test_path, index=False)

    stats = {
        "profile": profile_name,
        "engine_name": profile.name,
        "rated_power_kWe": profile.rated_power_kWe,
        "total_rows": int(len(df)),
        "train_rows": int(len(df_train)),
        "test_rows": int(len(df_test)),
        "max_r_mass": float(df["Truth_R_mass"].abs().max()),
        "max_r_shaft": float(df["Truth_R_shaft"].abs().max()),
        "train_path": train_path,
        "test_path": test_path,
    }
    return df_train, df_test, stats


def main():
    parser = argparse.ArgumentParser(description="Generate Multi-Scale Meta-PINN Engine Cohorts")
    parser.add_argument("--engines", nargs="+", default=list(DEFAULT_META_ENGINES),
                        help="Engine profile names to generate")
    parser.add_argument("--samples", type=int, default=400, help="Target converged rows per engine")
    parser.add_argument("--seed", type=int, default=2026, help="Base LHS random seed")
    args = parser.parse_args()

    print("=" * 80)
    print("MULTI-SCALE CYCLEMATCHER SYNTHETIC DATASET GENERATION")
    print("=" * 80)
    for idx, eng in enumerate(args.engines):
        _, _, st = generate_engine_dataset(eng, n_target=args.samples, seed=args.seed + idx * 17)
        print(
            f"[+] {st['engine_name']:14s} ({st['rated_power_kWe']:5.1f} kWe) | "
            f"Rows={st['total_rows']} ({st['train_rows']} train / {st['test_rows']} test) | "
            f"Max|R_mass|={st['max_r_mass']:.2e} | Max|R_shaft|={st['max_r_shaft']:.2e}"
        )


if __name__ == "__main__":
    main()
