"""
Turbec T100 (100 kWe) Aerothermal Cycle Data Generator with High-Fidelity NASA Polynomials.

Generates physically consistent synthetic dataset for the 100 kWe class:
  - Rotational Speed: 50,000 to 70,000 RPM
  - Electrical Power: 25 to 105 kWe
  - Air Mass Flow: ~0.50 to 0.85 kg/s
  - Pressure Ratio: 3.0 to 4.6
  - TIT (Tt4): 1,120 to 1,235 K
  - Rigorous Thermodynamics: NASA Glenn 7-coefficient polynomials, Picard iteration on FAR,
    and 2-variable Newton-Raphson solver enforcing |R_mass| < 1e-5 and |R_shaft| < 1e-5.

Outputs:
  data/synthetic/turbec_t100/Turbec_T100_Train.csv (~960 samples)
  data/synthetic/turbec_t100/Turbec_T100_Test.csv  (~240 samples)
"""

import argparse
import os
import sys
from typing import Tuple
import numpy as np
import pandas as pd
from scipy.stats import qmc

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "..", ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.data_generator.cycle_matcher import CycleMatcher

OUTPUT_DIR = os.path.join(project_root, "data", "synthetic", "turbec_t100")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def generate_turbec_cycle(
    n_samples: int = 1200,
    seed: int = 100
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generates aerothermal cycle points matching Turbec T100 performance curves using 0D Newton-Raphson solver."""
    sampler = qmc.LatinHypercube(d=8, seed=seed)
    unit_samples = sampler.random(n=n_samples)

    # Initialize 0D cycle solver parameterized for Turbec T100 100 kWe (steady-state snapshots)
    matcher = CycleMatcher(engine_profile="turbec_t100", steady_state=True)
    records = []
    converged_count = 0

    print(f"[*] Solving 0D Newton-Raphson Aerothermal Cycles for Turbec T100 ({n_samples} samples)...")

    for i in range(n_samples):
        u = unit_samples[i]
        # 1. Extended off-design ambient envelope: -20 C to +45 C, 0.80 to 1.04 bar
        Tamb = 253.15 + u[0] * 65.0  # -20 to +45 C
        Pamb = 0.800 + u[1] * 0.240   # 0.80 to 1.04 bar

        # 2. Operational state (50,000 to 70,000 RPM)
        N_rpm = 50000.0 + u[2] * 20000.0
        speed_frac = (N_rpm - 50000.0) / 20000.0

        # Turbec T100 Dispatch Line: Pelec in [20, 105] kWe
        Pelec = 20.0 + 80.0 * (speed_frac ** 1.30) + (u[3] - 0.5) * 10.0
        Pelec = float(np.clip(Pelec, 20.0, 105.0))

        # 3. Degradation injection (half clean, half degraded)
        is_degraded = (u[4] > 0.40)
        if is_degraded:
            d_eta_c = float(-0.01 - u[5] * 0.07)    # -1% to -8%
            d_Gamma_c = float(1.5 * d_eta_c)        # Saravanamuttoo coupled flow restriction
            d_eta_t = float(-0.01 - u[6] * 0.05)    # -1% to -6%
            d_eps_rec = float(-0.02 - u[7] * 0.08)  # -2% to -10%
            d_A4 = 0.0
            d_Ploss = 0.0
        else:
            d_eta_c = 0.0
            d_Gamma_c = 0.0
            d_eta_t = 0.0
            d_eps_rec = 0.0
            d_A4 = 0.0
            d_Ploss = 0.0

        # 4. Rigorous 0D Newton-Raphson Solver with NASA Enthalpy Polynomials
        res = matcher.solve_operating_point(
            Tamb=Tamb, Pamb=Pamb,
            N_rpm=N_rpm, Pelec_kW=Pelec,
            d_eta_c=d_eta_c, d_Gamma_c=d_Gamma_c,
            d_eta_t=d_eta_t, d_A4=d_A4,
            d_eps_rec=d_eps_rec, d_Ploss=d_Ploss,
            max_iter=35, tol=1e-5
        )

        if res.get("Converged", False):
            converged_count += 1
            records.append(res)

    df = pd.DataFrame(records)
    print(f"[+] 0D Cycle Matching Finished: {converged_count} / {n_samples} converged ({converged_count/n_samples*100:.1f}%)")
    max_mass_res = df["Truth_R_mass"].abs().max()
    max_shaft_res = df["Truth_R_shaft"].abs().max()
    print(f"    • Max |R_mass|  : {max_mass_res:.2e} (Strict target < 1e-5)")
    print(f"    • Max |R_shaft| : {max_shaft_res:.2e} (Strict target < 1e-5)")

    n_train = int(len(df) * 0.80)
    df_train = df.iloc[:n_train].copy()
    df_test = df.iloc[n_train:].copy()

    p_tr = os.path.join(OUTPUT_DIR, "Turbec_T100_Train.csv")
    p_te = os.path.join(OUTPUT_DIR, "Turbec_T100_Test.csv")
    df_train.to_csv(p_tr, index=False)
    df_test.to_csv(p_te, index=False)

    print(f"[+] Successfully generated NASA-polynomial Turbec T100 Dataset:")
    print(f"    • Train Split : {len(df_train)} rows -> {p_tr}")
    print(f"    • Test Split  : {len(df_test)} rows -> {p_te}")
    return df_train, df_test


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Turbec T100 (100 kWe) synthetic dataset")
    parser.add_argument("--samples", type=int, default=1200, help="Total LHS operating points to sample")
    parser.add_argument("--seed", type=int, default=100, help="Random seed for LHS sampler")
    args = parser.parse_args()
    generate_turbec_cycle(n_samples=args.samples, seed=args.seed)
