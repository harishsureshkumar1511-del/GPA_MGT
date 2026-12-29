"""
Isolated Single-Component Fault Cohort Generator for MGT PINN-DAE.

Synthesizes strictly isolated degradation datasets to evaluate fault decoupling
and prevent cross-contamination (Acceptance Criterion AC-04):
- Cohort 2A: Pure Compressor Fouling (d_eta_c in [-10%, -1%], all other Delta = 0)
- Cohort 2B: Pure Recuperator Leak / Degradation (d_eps_rec in [-15%, -2%], all other Delta = 0)
- Cohort 2C: Pure Turbine Erosion (d_eta_t in [-8%, -1%], all other Delta = 0)
"""

import os
import sys
# Set thread limits before loading numpy/scipy
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
from typing import Tuple, Dict, Optional
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.stats import qmc
from tqdm import tqdm

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "..", ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.data_generator.cycle_matcher import CycleMatcher

_global_matcher = None

def _init_worker():
    global _global_matcher
    _global_matcher = CycleMatcher()

def _solve_single_sample(p):
    global _global_matcher
    if _global_matcher is None:
        _global_matcher = CycleMatcher()
    Tamb, Pamb, N_rpm, Pelec_kW = p[0], p[1], p[2], p[3]
    d_eta_c, d_Gamma_c, d_eta_t, d_A4, d_eps_rec = p[4], p[5], p[6], p[7], p[8]

    try:
        res = _global_matcher.solve_operating_point(
            Tamb=Tamb, Pamb=Pamb, N_rpm=N_rpm, Pelec_kW=Pelec_kW,
            d_eta_c=d_eta_c, d_Gamma_c=d_Gamma_c, d_eta_t=d_eta_t,
            d_A4=d_A4, d_eps_rec=d_eps_rec
        )
        if res.get("Converged", False):
            return res
    except Exception:
        pass
    return None

def generate_isolated_cohort(
    cohort_type: str,
    n_samples: int = 1500,
    seed: int = 42,
    max_workers: int = 8,
    output_dir: str = r"E:\MGT_PINN\data\synthetic\cohorts"
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    os.makedirs(output_dir, exist_ok=True)
    sampler = qmc.LatinHypercube(d=5, seed=seed)
    unit_samples = sampler.random(n=n_samples)

    # Operational bounds: Tamb (263.15, 313.15), Pamb (0.95, 1.04), N (180k, 240k), Pelec (1.0, 3.2)
    ops_lower = [263.15, 0.950, 180000.0, 1.0]
    ops_upper = [313.15, 1.040, 240000.0, 3.2]

    c_type = cohort_type.upper().strip()
    if c_type == "2A":
        # Pure Compressor Fouling
        desc = "Cohort 2A: Pure Compressor Fouling (d_eta_c in [-10%, -1%])"
        deg_lower = -0.10
        deg_upper = -0.01
    elif c_type == "2B":
        # Pure Recuperator Leak
        desc = "Cohort 2B: Pure Recuperator Leak (d_eps_rec in [-15%, -2%])"
        deg_lower = -0.15
        deg_upper = -0.02
    elif c_type == "2C":
        # Pure Turbine Erosion
        desc = "Cohort 2C: Pure Turbine Erosion (d_eta_t in [-8%, -1%])"
        deg_lower = -0.08
        deg_upper = -0.01
    else:
        raise ValueError(f"Unknown cohort type: {cohort_type}. Choose from '2A', '2B', '2C'.")

    # Scale operational space
    ops_matrix = qmc.scale(unit_samples[:, :4], ops_lower, ops_upper)
    # Scale single degradation parameter
    deg_param = unit_samples[:, 4] * (deg_upper - deg_lower) + deg_lower

    param_list = []
    for i in range(n_samples):
        Tamb, Pamb, N_rpm, Pelec_kW = ops_matrix[i]
        d_val = float(deg_param[i])
        
        d_eta_c, d_Gamma_c, d_eta_t, d_A4, d_eps_rec = 0.0, 0.0, 0.0, 0.0, 0.0
        if c_type == "2A":
            d_eta_c = d_val
        elif c_type == "2B":
            d_eps_rec = d_val
        elif c_type == "2C":
            d_eta_t = d_val
            
        param_list.append([Tamb, Pamb, N_rpm, Pelec_kW, d_eta_c, d_Gamma_c, d_eta_t, d_A4, d_eps_rec])

    records = []
    converged_count = 0
    if max_workers <= 1:
        _init_worker()
        for p in tqdm(param_list, total=n_samples, desc=desc, ncols=90):
            res = _solve_single_sample(p)
            if res is not None:
                converged_count += 1
                records.append(res)
    else:
        with ProcessPoolExecutor(max_workers=max_workers, initializer=_init_worker) as executor:
            for res in tqdm(executor.map(_solve_single_sample, param_list, chunksize=5), total=n_samples, desc=desc, ncols=90):
                if res is not None:
                    converged_count += 1
                    records.append(res)

    df_cohort = pd.DataFrame(records)
    print(f"\n[+] {desc} Completed: {converged_count} / {n_samples} converged ({converged_count / n_samples * 100:.1f}%)")

    # Split 80/20 train/test
    n_train = int(len(df_cohort) * 0.80)
    df_train = df_cohort.iloc[:n_train].copy()
    df_test = df_cohort.iloc[n_train:].copy()

    file_base = f"Cohort_{c_type}_{'CompressorFouling' if c_type=='2A' else ('RecuperatorLeak' if c_type=='2B' else 'TurbineErosion')}"
    p_train = os.path.join(output_dir, f"{file_base}_Train.csv")
    p_test = os.path.join(output_dir, f"{file_base}_Test.csv")

    df_train.to_csv(p_train, index=False)
    df_test.to_csv(p_test, index=False)
    print(f"  -> Saved Train: {len(df_train)} rows to {p_train}")
    print(f"  -> Saved Test : {len(df_test)} rows to {p_test}")
    return df_train, df_test

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Generate isolated single-component fault cohorts.")
    parser.add_argument("--cohort", type=str, choices=["2A", "2B", "2C", "all"], default="all", help="Target cohort to synthesize")
    parser.add_argument("--samples", type=int, default=1000, help="Number of LHS attempts per cohort")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker threads")
    parser.add_argument("--output-dir", type=str, default=r"E:\MGT_PINN\data\synthetic\cohorts", help="Output directory")
    args = parser.parse_args()

    cohorts_to_run = ["2A", "2B", "2C"] if args.cohort == "all" else [args.cohort]
    for c in cohorts_to_run:
        generate_isolated_cohort(
            cohort_type=c,
            n_samples=args.samples,
            max_workers=args.workers,
            output_dir=args.output_dir
        )
