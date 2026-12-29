"""MGT PINN-DAE Comprehensive Dataset Portfolio Blueprint Generator.

Synthesizes and slices specialized operational and isolated fault cohorts
for clean fault decoupling (AC-04) and publication-grade PINN benchmarking.

Cohorts Generated:
- Cohort 1A      : Clean Baseline (All Weathers: Tamb in [-10, 40] C, all Delta = 0)
- Cohort 1A-ISO  : Strict ISO Standard Day (288.15 K, 1.01325 bar, all Delta = 0)
- Cohort 2A      : Pure Compressor Fouling (d_eta_c in [-10%, -1%], all other Delta = 0)
- Cohort 2B      : Pure Recuperator Leak / Thermal Ashing (d_eps_rec in [-15%, -2%], all other Delta = 0)
- Cohort 2C      : Pure Turbine Erosion (d_eta_t in [-8%, -1%], all other Delta = 0)
- Cohort 2D      : Pure NGV Throat Distortion (d_A4 in [+1%, +5%], all other Delta = 0)
- Cohort 2E      : Pure Compressor Filter Clogging (d_Gamma_c in [-12%, -1%], all other Delta = 0)
- Cohort 3-Sev   : Severity-Graded Compound Multi-Fault (Mild, Moderate, Severe)
- Cohort 4A      : Dirty Site Compounding (d_eta_c + d_eps_rec coupled)
- Cohort 4B      : Classic Aerodynamic Compressor Fouling (d_Gamma_c = 1.8 * d_eta_c)
- Cohort 4C      : High-Speed Foil Bearing Wear (d_Ploss in [+5%, +25%])
- Cohort 5A      : Governor Operating Line (P_elec tightly dispatched along real Pelec(N) curve)
- Cohort 6A      : High-Altitude & Cold Mountain Microgrid (Pamb in [0.70, 0.94] bar, Tamb in [-30, 0] C)
"""

import os
import sys

# Set thread limits before loading numpy/scipy to prevent OpenBLAS thread contention
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import time
from typing import Dict, List, Tuple, Any, Optional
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

DEFAULT_DATA_DIR = os.path.join(project_root, "data", "synthetic")
DEFAULT_COHORTS_DIR = os.path.join(DEFAULT_DATA_DIR, "cohorts")

_global_matcher = None

def _init_worker():
    global _global_matcher
    _global_matcher = CycleMatcher()

def _solve_sample(p):
    global _global_matcher
    if _global_matcher is None:
        _global_matcher = CycleMatcher()
    
    Tamb, Pamb, N_rpm, Pelec_kW = p[0], p[1], p[2], p[3]
    d_eta_c, d_Gamma_c, d_eta_t, d_A4, d_eps_rec = p[4], p[5], p[6], p[7], p[8]
    d_Ploss = p[9] if len(p) > 9 else 0.0

    try:
        res = _global_matcher.solve_operating_point(
            Tamb=Tamb, Pamb=Pamb, N_rpm=N_rpm, Pelec_kW=Pelec_kW,
            d_eta_c=d_eta_c, d_Gamma_c=d_Gamma_c, d_eta_t=d_eta_t,
            d_A4=d_A4, d_eps_rec=d_eps_rec, d_Ploss=d_Ploss
        )
        if res.get("Converged", False):
            return res
    except Exception:
        pass
    return None

# ==============================================================================
# PHASE 1: SLICE EXTRACTABLE COHORTS FROM MASTER DATASET
# ==============================================================================

def slice_master_datasets(data_dir: str = DEFAULT_DATA_DIR, output_dir: str = DEFAULT_COHORTS_DIR) -> Dict[str, Tuple[int, int]]:
    """Slices extractable clean baseline and severity-graded cohorts directly from master CSVs."""
    os.makedirs(output_dir, exist_ok=True)
    train_csv = os.path.join(data_dir, "MGT_PINN_Train.csv")
    test_csv = os.path.join(data_dir, "MGT_PINN_Test.csv")

    if not os.path.exists(train_csv):
        print(f"[-] Master dataset {train_csv} not found. Skipping slice.")
        return {}

    print(f"\n================================================================================")
    print(f"PHASE 1: SLICING EXTRACTABLE COHORTS FROM MASTER DATASET (15,779 SAMPLES)")
    print(f"================================================================================")
    df_train = pd.read_csv(train_csv)
    df_test = pd.read_csv(test_csv) if os.path.exists(test_csv) else pd.DataFrame()

    results = {}
    tol = 1e-5

    for df, split_name in [(df_train, "Train"), (df_test, "Test")]:
        if df.empty:
            continue

        # 1. Clean Baseline (Cohort 1A)
        c_clean = (
            (df['d_eta_c'].abs() < tol) &
            (df['d_Gamma_c'].abs() < tol) &
            (df['d_eta_t'].abs() < tol) &
            (df['d_A4'].abs() < tol) &
            (df['d_eps_rec'].abs() < tol)
        )
        df_clean = df[c_clean].copy()
        df_dirty = df[~c_clean].copy()

        # Save 1A Clean Baseline
        p_clean = os.path.join(output_dir, f"Cohort_1A_Clean_Baseline_{split_name}.csv")
        df_clean.to_csv(p_clean, index=False)

        # 2. Compound Multi-Fault (Cohort 3)
        p_comp = os.path.join(output_dir, f"Cohort_3_Compound_Faults_{split_name}.csv")
        df_dirty.to_csv(p_comp, index=False)

        # 3. Severity-Graded Sub-Cohorts
        max_deg = df_dirty[['d_eta_c', 'd_Gamma_c', 'd_eta_t', 'd_eps_rec']].abs().max(axis=1)
        df_mild = df_dirty[max_deg < 0.035].copy()
        df_moderate = df_dirty[(max_deg >= 0.035) & (max_deg < 0.070)].copy()
        df_severe = df_dirty[max_deg >= 0.070].copy()

        p_mild = os.path.join(output_dir, f"Cohort_3_Mild_Faults_{split_name}.csv")
        p_mod = os.path.join(output_dir, f"Cohort_3_Moderate_Faults_{split_name}.csv")
        p_sev = os.path.join(output_dir, f"Cohort_3_Severe_Faults_{split_name}.csv")

        df_mild.to_csv(p_mild, index=False)
        df_moderate.to_csv(p_mod, index=False)
        df_severe.to_csv(p_sev, index=False)

        # 4. Balanced 3-Sev Portfolio Cohort (Sampled proportionally: 20% mild, 50% mod, 30% sev)
        if split_name == "Train":
            n_target = min(6000, len(df_dirty))
            n_m = min(len(df_mild), int(0.20 * n_target))
            n_s = min(len(df_severe), int(0.30 * n_target))
            n_d = min(len(df_moderate), n_target - n_m - n_s)
            df_3sev = pd.concat([
                df_mild.sample(n=n_m, random_state=42),
                df_moderate.sample(n=n_d, random_state=42),
                df_severe.sample(n=n_s, random_state=42)
            ]).sample(frac=1.0, random_state=42)
        else:
            n_target = min(1500, len(df_dirty))
            n_m = min(len(df_mild), int(0.20 * n_target))
            n_s = min(len(df_severe), int(0.30 * n_target))
            n_d = min(len(df_moderate), n_target - n_m - n_s)
            df_3sev = pd.concat([
                df_mild.sample(n=n_m, random_state=42),
                df_moderate.sample(n=n_d, random_state=42),
                df_severe.sample(n=n_s, random_state=42)
            ]).sample(frac=1.0, random_state=42)

        p_3sev = os.path.join(output_dir, f"Cohort_3_Severity_Graded_{split_name}.csv")
        df_3sev.to_csv(p_3sev, index=False)

        print(f"[{split_name} Split Sliced]:")
        print(f"  • Cohort 1A (Clean Baseline)     : {len(df_clean):5d} rows -> {os.path.basename(p_clean)}")
        print(f"  • Cohort 3  (Compound Master)    : {len(df_dirty):5d} rows -> {os.path.basename(p_comp)}")
        print(f"  • Cohort 3-Mild (<3.5% deg)      : {len(df_mild):5d} rows -> {os.path.basename(p_mild)}")
        print(f"  • Cohort 3-Moderate (3.5-7% deg) : {len(df_moderate):5d} rows -> {os.path.basename(p_mod)}")
        print(f"  • Cohort 3-Severe (>7% deg)      : {len(df_severe):5d} rows -> {os.path.basename(p_sev)}")
        print(f"  • Cohort 3-Sev (Balanced 6k)     : {len(df_3sev):5d} rows -> {os.path.basename(p_3sev)}")

        results[f"1A_{split_name}"] = len(df_clean)
        results[f"3Sev_{split_name}"] = len(df_3sev)

    return results

# ==============================================================================
# PHASE 2: SYNTHESIZE ISOLATED, COUPLED & OPERATIONAL COHORTS
# ==============================================================================

COHORT_CONFIGS = {
    "1A-ISO": {
        "name": "Cohort_1A_ISO_Standard",
        "desc": "Strict ISO Standard Day Baseline (288.15 K, 1.013 bar, Clean)",
        "samples": 600,
        "mode": "iso_clean"
    },
    "2A": {
        "name": "Cohort_2A_CompressorFouling",
        "desc": "Pure Compressor Fouling (d_eta_c in [-10%, -1%], all other d=0)",
        "samples": 2200,
        "mode": "pure_d_eta_c",
        "deg_range": (-0.10, -0.01)
    },
    "2B": {
        "name": "Cohort_2B_RecuperatorLeak",
        "desc": "Pure Recuperator Leak (d_eps_rec in [-15%, -2%], all other d=0)",
        "samples": 2200,
        "mode": "pure_d_eps_rec",
        "deg_range": (-0.15, -0.02)
    },
    "2C": {
        "name": "Cohort_2C_TurbineErosion",
        "desc": "Pure Turbine Erosion (d_eta_t in [-8%, -1%], all other d=0)",
        "samples": 2200,
        "mode": "pure_d_eta_t",
        "deg_range": (-0.08, -0.01)
    },
    "2D": {
        "name": "Cohort_2D_NGVThroatDistortion",
        "desc": "Pure NGV Throat Area Distortion (d_A4 in [+1%, +5%], all other d=0)",
        "samples": 300,
        "mode": "pure_d_A4",
        "deg_range": (0.01, 0.05)
    },
    "2E": {
        "name": "Cohort_2E_IntakeFilterClogging",
        "desc": "Pure Compressor Intake Restriction (d_Gamma_c in [-12%, -1%], all other d=0)",
        "samples": 300,
        "mode": "pure_d_Gamma_c",
        "deg_range": (-0.12, -0.01)
    },
    "4A": {
        "name": "Cohort_4A_DirtySiteCompounding",
        "desc": "Urban/Industrial Combined Fouling (d_eta_c + d_eps_rec coupled)",
        "samples": 300,
        "mode": "coupled_c_recup"
    },
    "4B": {
        "name": "Cohort_4B_ClassicCompressorFouling",
        "desc": "Saravanamuttoo Coupled Compressor Fouling (d_Gamma_c = 1.8 * d_eta_c)",
        "samples": 300,
        "mode": "coupled_comp_saravanamuttoo"
    },
    "4C": {
        "name": "Cohort_4C_FoilBearingDegradation",
        "desc": "High-Speed Rotor Foil Bearing Friction (d_Ploss in [+5%, +25%])",
        "samples": 300,
        "mode": "bearing_friction"
    },
    "5A": {
        "name": "Cohort_5A_GovernorDispatchLine",
        "desc": "Governor Operating Line Dispatch Curve Pelec(N)",
        "samples": 300,
        "mode": "governor_dispatch"
    },
    "6A": {
        "name": "Cohort_6A_MountainMicrogrid",
        "desc": "High-Altitude & Extreme Cold Envelope (0.70-0.94 bar, -30 to 0 C)",
        "samples": 300,
        "mode": "high_altitude_cold"
    }
}

def generate_cohort_parameters(c_code: str, n_samples: int, seed: int = 42) -> List[List[float]]:
    """Constructs aerodynamic parameter vectors tuned to maximize physical convergence."""
    cfg = COHORT_CONFIGS[c_code]
    mode = cfg["mode"]
    rng = np.random.default_rng(seed)
    sampler = qmc.LatinHypercube(d=5, seed=seed)
    unit_samples = sampler.random(n=n_samples)

    params = []
    for i in range(n_samples):
        u0, u1, u2, u3, u4 = unit_samples[i]

        # 1. Operational Parameters
        if mode == "iso_clean":
            Tamb = 288.15
            Pamb = 1.01325
            N_rpm = 180000.0 + u2 * 60000.0
            # Aerodynamic load compatibility bound: Pelec <= 0.8 + 2.4 * ((N-180k)/60k)
            max_p = 1.0 + 2.2 * ((N_rpm - 180000.0) / 60000.0)
            Pelec = 0.8 + u3 * (max_p - 0.8)
            d_eta_c, d_Gamma_c, d_eta_t, d_A4, d_eps_rec, d_Ploss = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

        elif mode == "high_altitude_cold":
            Tamb = 243.15 + u0 * 30.0   # -30 C to 0 C
            Pamb = 0.700 + u1 * 0.240   # 0.70 to 0.94 bar
            N_rpm = 180000.0 + u2 * 60000.0
            max_p = 0.8 + 1.7 * ((N_rpm - 180000.0) / 60000.0)
            Pelec = 0.6 + u3 * (max_p - 0.6)
            # Mixed minor degradation
            d_eta_c = -0.05 * u4
            d_Gamma_c = -0.03 * u4
            d_eta_t = -0.03 * u4
            d_A4 = 0.01 * u4
            d_eps_rec = -0.05 * u4
            d_Ploss = 0.0

        elif mode == "governor_dispatch":
            Tamb = 263.15 + u0 * 50.0   # -10 C to +40 C
            Pamb = 0.960 + u1 * 0.080   # 0.96 to 1.04 bar
            N_rpm = 180000.0 + u2 * 60000.0
            # Real-world dispatch line with +/-0.10 kW control jitter
            speed_fraction = (N_rpm - 180000.0) / 60000.0
            p_gov = 0.90 + 2.15 * (speed_fraction ** 1.35)
            Pelec = np.clip(p_gov + (u3 - 0.5) * 0.20, 0.8, 3.1)
            # Clean or light drift
            deg_intensity = u4 * 0.03
            d_eta_c = -deg_intensity
            d_Gamma_c = -0.5 * deg_intensity
            d_eta_t = -0.5 * deg_intensity
            d_A4 = 0.0
            d_eps_rec = -deg_intensity
            d_Ploss = 0.0

        else:
            # Standard temperate envelope: Tamb in [-10, 40] C, Pamb in [0.95, 1.04] bar
            Tamb = 263.15 + u0 * 50.0
            Pamb = 0.950 + u1 * 0.090
            
            if mode == "pure_d_A4":
                # NGV throat distortion requires adequate turbine nozzle expansion ratio to remain choked
                N_rpm = 205000.0 + u2 * 35000.0
                max_p = 1.2 + 1.9 * ((N_rpm - 205000.0) / 35000.0)
                Pelec = 1.0 + u3 * (max_p - 1.0)
            else:
                N_rpm = 180000.0 + u2 * 60000.0
                # Aerodynamic power matching:
                max_p = 1.0 + 2.2 * ((N_rpm - 180000.0) / 60000.0)
                Pelec = 0.8 + u3 * (max_p - 0.8)

            d_eta_c, d_Gamma_c, d_eta_t, d_A4, d_eps_rec, d_Ploss = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

            if mode == "pure_d_eta_c":
                d_eta_c = cfg["deg_range"][0] + u4 * (cfg["deg_range"][1] - cfg["deg_range"][0])
            elif mode == "pure_d_eps_rec":
                d_eps_rec = cfg["deg_range"][0] + u4 * (cfg["deg_range"][1] - cfg["deg_range"][0])
            elif mode == "pure_d_eta_t":
                d_eta_t = cfg["deg_range"][0] + u4 * (cfg["deg_range"][1] - cfg["deg_range"][0])
            elif mode == "pure_d_A4":
                d_A4 = cfg["deg_range"][0] + u4 * (cfg["deg_range"][1] - cfg["deg_range"][0])
            elif mode == "pure_d_Gamma_c":
                d_Gamma_c = cfg["deg_range"][0] + u4 * (cfg["deg_range"][1] - cfg["deg_range"][0])
            elif mode == "coupled_c_recup":
                d_eta_c = -0.08 + u4 * 0.07  # -8% to -1%
                d_eps_rec = -0.12 + (1.0 - u4) * 0.10 # -12% to -2%
            elif mode == "coupled_comp_saravanamuttoo":
                d_eta_c = -0.08 + u4 * 0.07  # -8% to -1%
                d_Gamma_c = 1.8 * d_eta_c     # -14.4% to -1.8%
            elif mode == "bearing_friction":
                d_Ploss = 0.05 + u4 * 0.20    # +5% to +25% rotor parasitic loss

        params.append([Tamb, Pamb, N_rpm, Pelec, d_eta_c, d_Gamma_c, d_eta_t, d_A4, d_eps_rec, d_Ploss])

    return params

def synthesize_cohort(c_code: str, output_dir: str = DEFAULT_COHORTS_DIR, max_workers: int = 16, override_samples: Optional[int] = None) -> Tuple[int, int]:
    """Executes parallel synthesis of a specific portfolio cohort."""
    cfg = COHORT_CONFIGS[c_code]
    file_prefix = cfg["name"]
    desc = f"[{c_code}] {cfg['desc']}"
    n_samples = override_samples if override_samples is not None else cfg["samples"]

    print(f"\n---> Starting Synthesis: {desc} ({n_samples} samples across {max_workers} workers)")
    params = generate_cohort_parameters(c_code, n_samples)

    records = []
    converged_count = 0
    t0 = time.time()

    with ProcessPoolExecutor(max_workers=max_workers, initializer=_init_worker) as executor:
        for res in tqdm(executor.map(_solve_sample, params, chunksize=2), total=n_samples, desc=f"Cohort {c_code}", ncols=90):
            if res is not None:
                converged_count += 1
                records.append(res)

    dt = time.time() - t0
    df = pd.DataFrame(records)
    conv_rate = (converged_count / n_samples) * 100.0
    print(f"[+] {c_code} Completed: {converged_count} / {n_samples} converged ({conv_rate:.1f}%) in {dt:.1f}s")

    if df.empty:
        print(f"[-] Warning: 0 samples converged for {c_code}")
        return 0, 0

    # Split 80/20 train/test
    n_train = int(len(df) * 0.80)
    df_train = df.iloc[:n_train].copy()
    df_test = df.iloc[n_train:].copy()

    p_train = os.path.join(output_dir, f"{file_prefix}_Train.csv")
    p_test = os.path.join(output_dir, f"{file_prefix}_Test.csv")

    df_train.to_csv(p_train, index=False)
    df_test.to_csv(p_test, index=False)

    print(f"  -> Saved Train: {len(df_train):5d} rows to {os.path.basename(p_train)}")
    print(f"  -> Saved Test : {len(df_test):5d} rows to {os.path.basename(p_test)}")
    return len(df_train), len(df_test)

# ==============================================================================
# MAIN WORKFLOW CONTROLLER
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description="MGT PINN Comprehensive Dataset Portfolio Blueprint Generator")
    parser.add_argument("--action", type=str, choices=["all", "slice", "synth"], default="all",
                        help="Action to perform: slice master dataset, synth cohorts, or all")
    parser.add_argument("--cohort", type=str, choices=list(COHORT_CONFIGS.keys()) + ["all"], default="all",
                        help="Target cohort to synthesize if action=synth")
    parser.add_argument("--samples", type=int, default=None,
                        help="Override sample count for cohorts")
    parser.add_argument("--workers", type=int, default=16, help="Parallel worker processes (default: 16)")
    parser.add_argument("--data-dir", type=str, default=DEFAULT_DATA_DIR, help="Master dataset directory")
    parser.add_argument("--output-dir", type=str, default=DEFAULT_COHORTS_DIR, help="Output cohorts directory")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    t_start = time.time()

    print(f"================================================================================")
    print(f"MGT PINN-DAE DATASET PORTFOLIO BLUEPRINT GENERATOR")
    print(f"Target Directory : {args.output_dir}")
    print(f"Parallel Workers : {args.workers}")
    print(f"Action Selected  : {args.action.upper()}")
    print(f"================================================================================")

    # Step 1: Slice extractable cohorts
    if args.action in ["all", "slice"]:
        slice_master_datasets(data_dir=args.data_dir, output_dir=args.output_dir)

    # Step 2: Synthesize isolated & custom cohorts
    if args.action in ["all", "synth"]:
        cohorts_to_run = list(COHORT_CONFIGS.keys()) if args.cohort == "all" else [args.cohort]
        print(f"\n================================================================================")
        print(f"PHASE 2: SYNTHESIZING {len(cohorts_to_run)} ISOLATED & SPECIALIZED COHORTS")
        print(f"Cohorts: {', '.join(cohorts_to_run)}")
        print(f"================================================================================")

        summary = {}
        for c in cohorts_to_run:
            n_tr, n_te = synthesize_cohort(c_code=c, output_dir=args.output_dir, max_workers=args.workers, override_samples=args.samples)
            summary[c] = (n_tr, n_te)

        print(f"\n================================================================================")
        print(f"PORTFOLIO SYNTHESIS SUMMARY REPORT")
        print(f"================================================================================")
        total_tr = sum(v[0] for v in summary.values())
        total_te = sum(v[1] for v in summary.values())
        for c, (tr, te) in summary.items():
            cfg = COHORT_CONFIGS[c]
            print(f"  • {c:8s} | {cfg['name']:36s} | Train: {tr:5d} | Test: {te:4d} | Total: {tr+te:5d}")
        print(f"  ------------------------------------------------------------------------------")
        print(f"  TOTAL NEW SYNTHETIC DATA: Train = {total_tr:,} | Test = {total_te:,} | Combined = {total_tr+total_te:,} rows")

    t_total = time.time() - t_start
    print(f"\n[+] Portfolio generation complete in {t_total:.1f}s ({t_total/60.0:.2f} mins).")

if __name__ == '__main__':
    main()
