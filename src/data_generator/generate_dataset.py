"""Master Dataset Synthesis CLI Pipeline for Micro Gas Turbine PINN-DAE.

Executes Latin Hypercube Sampling and non-linear Newton-Raphson cycle matching
across the operational and component health degradation envelope.
Exports master CSV training and testing datasets to data/synthetic/.
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from tqdm import tqdm

# Ensure src is on path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "..", ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.data_generator.lhs_sampler import LHSSampler
from src.data_generator.cycle_matcher import CycleMatcher

_global_matcher = None

def _init_worker():
    global _global_matcher
    _global_matcher = CycleMatcher()

def _solve_single_sample(p):
    global _global_matcher
    Tamb, Pamb, N_rpm, Pelec_kW = p[0], p[1], p[2], p[3]
    d_eta_c, d_Gamma_c, d_eta_t, d_A4, d_eps_rec = p[4], p[5], p[6], p[7], p[8]

    res = _global_matcher.solve_operating_point(
        Tamb=Tamb, Pamb=Pamb, N_rpm=N_rpm, Pelec_kW=Pelec_kW,
        d_eta_c=d_eta_c, d_Gamma_c=d_Gamma_c, d_eta_t=d_eta_t,
        d_A4=d_A4, d_eps_rec=d_eps_rec
    )
    if res.get("Converged", False):
        return res
    return None

def generate_cohort(n_samples: int, sampler: LHSSampler, max_workers: int = 12, desc: str = "Generating Dataset", high_altitude_cold: bool = False) -> pd.DataFrame:
    """Generates a dataset cohort using Latin Hypercube Sampling and parallel Newton-Raphson matching."""
    params = sampler.sample_full_dataset_parameters(n_samples=n_samples, healthy_fraction=0.20, high_altitude_cold=high_altitude_cold)
    param_list = [params[i] for i in range(n_samples)]
    
    records = []
    converged_count = 0

    with ProcessPoolExecutor(max_workers=max_workers, initializer=_init_worker) as executor:
        for res in tqdm(executor.map(_solve_single_sample, param_list, chunksize=50), total=n_samples, desc=desc, ncols=100):
            if res is not None:
                converged_count += 1
                records.append(res)

    print(f"\n[{desc}] Completed: {converged_count} / {n_samples} converged ({converged_count / n_samples * 100:.1f}%)")
    return pd.DataFrame(records)

def main():
    parser = argparse.ArgumentParser(description="MGT PINN Synthetic Dataset Generator")
    parser.add_argument("--train-samples", type=int, default=20000, help="Number of training samples")
    parser.add_argument("--test-samples", type=int, default=5000, help="Number of testing samples")
    parser.add_argument("--output-dir", type=str, default="data/synthetic", help="Output directory")
    parser.add_argument("--quick-test", action="store_true", help="Quick run with 50 samples for validation")
    parser.add_argument("--high-altitude-cold", action="store_true", help="Synthesize specifically for High-Altitude (up to 3,000 m / 10,000 ft) & Extreme Cold (-30 C to 0 C)")
    parser.add_argument("--workers", type=int, default=14, help="Number of parallel worker processes")
    args = parser.parse_args()

    n_train = 50 if args.quick_test else args.train_samples
    n_test = 20 if args.quick_test else args.test_samples
    workers = 2 if args.quick_test else args.workers

    output_dir = os.path.join(project_root, args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    sampler = LHSSampler(seed=42)

    print("=" * 80)
    print("MGT PINN 0D THERMODYNAMIC DATASET GENERATOR (PARALLEL MULTIPROCESSING)")
    print(f"Target Directory : {output_dir}")
    print(f"Train Samples    : {n_train}")
    print(f"Test Samples     : {n_test}")
    print(f"Parallel Workers : {workers}")
    print("=" * 80)

    start_t = time.time()
    
    # 1. Generate Training Set
    df_train = generate_cohort(n_train, sampler, max_workers=workers, desc="Train Cohort", high_altitude_cold=args.high_altitude_cold)
    suffix = "_HighAlt" if args.high_altitude_cold else ""
    train_filename = f"MGT_PINN_Train{suffix}_quick.csv" if args.quick_test else f"MGT_PINN_Train{suffix}.csv"
    train_path = os.path.join(output_dir, train_filename)
    df_train.to_csv(train_path, index=False)
    print(f"Saved Train Set to: {train_path} ({len(df_train)} rows)")

    # 2. Generate Testing Set
    test_sampler = LHSSampler(seed=999) # Independent test seed
    df_test = generate_cohort(n_test, test_sampler, max_workers=workers, desc="Test Cohort", high_altitude_cold=args.high_altitude_cold)
    test_filename = f"MGT_PINN_Test{suffix}_quick.csv" if args.quick_test else f"MGT_PINN_Test{suffix}.csv"
    test_path = os.path.join(output_dir, test_filename)
    df_test.to_csv(test_path, index=False)
    print(f"Saved Test Set to: {test_path} ({len(df_test)} rows)")

    elapsed = time.time() - start_t
    print(f"\nTotal Synthesis Time: {elapsed:.2f} seconds ({len(df_train) + len(df_test)} total samples generated).")

if __name__ == "__main__":
    main()
