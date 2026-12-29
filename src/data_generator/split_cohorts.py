"""
Dataset Cohort Slicer & Operating Condition Analyzer.
Analyzes MGT_PINN_Train.csv and MGT_PINN_Test.csv, extracting targeted cohorts:
- Cohort 1A: Clean Engine Baseline (Ideal conditions, all Delta = 0)
- Cohort 1A-ISO: Strict ISO Standard Day Baseline (288.15 K, 1.013 bar, Clean)
- Cohort 3: Compound Multi-Component Degradation
- Sub-cohorts by severity (Mild, Moderate, Severe degradation)
"""

import os
import argparse
import pandas as pd
import numpy as np

DEFAULT_DATA_DIR = r"E:\MGT_PINN\data\synthetic"
COHORTS_DIR = os.path.join(DEFAULT_DATA_DIR, "cohorts")

def analyze_and_split(data_dir: str = DEFAULT_DATA_DIR, output_dir: str = COHORTS_DIR):
    os.makedirs(output_dir, exist_ok=True)
    train_path = os.path.join(data_dir, "MGT_PINN_Train.csv")
    test_path = os.path.join(data_dir, "MGT_PINN_Test.csv")

    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Missing {train_path}")

    print(f"[*] Loading datasets from {data_dir}...")
    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path) if os.path.exists(test_path) else pd.DataFrame()

    def process_split(df: pd.DataFrame, prefix: str):
        if df.empty:
            return {}

        tol = 1e-5
        # Clean baseline filter
        c_clean = (
            (df['d_eta_c'].abs() < tol) &
            (df['d_Gamma_c'].abs() < tol) &
            (df['d_eta_t'].abs() < tol) &
            (df['d_A4'].abs() < tol) &
            (df['d_eps_rec'].abs() < tol)
        )
        df_clean = df[c_clean].copy()
        df_dirty = df[~c_clean].copy()

        # ISO clean: 288.15 K +- 2K, 1.013 bar +- 0.015 bar
        c_iso = (
            df_clean['Truth_Tt1'].between(286.15, 290.15) &
            df_clean['Truth_Pt1'].between(0.998, 1.028)
        )
        df_iso = df_clean[c_iso].copy()

        # Severity splits for dirty
        max_deg = df_dirty[['d_eta_c', 'd_Gamma_c', 'd_eta_t', 'd_eps_rec']].abs().max(axis=1)
        df_mild = df_dirty[max_deg < 0.035].copy()
        df_moderate = df_dirty[(max_deg >= 0.035) & (max_deg < 0.070)].copy()
        df_severe = df_dirty[max_deg >= 0.070].copy()

        # Save files
        files_created = {}
        
        # 1A Clean
        p_clean = os.path.join(output_dir, f"Cohort_1A_Clean_Baseline_{prefix}.csv")
        df_clean.to_csv(p_clean, index=False)
        files_created["Cohort 1A (Clean Baseline)"] = (p_clean, len(df_clean))

        # 1A ISO
        p_iso = os.path.join(output_dir, f"Cohort_1A_ISO_Standard_{prefix}.csv")
        df_iso.to_csv(p_iso, index=False)
        files_created["Cohort 1A-ISO (Standard Day Clean)"] = (p_iso, len(df_iso))

        # 3 Compound
        p_comp = os.path.join(output_dir, f"Cohort_3_Compound_Faults_{prefix}.csv")
        df_dirty.to_csv(p_comp, index=False)
        files_created["Cohort 3 (Compound Faults)"] = (p_comp, len(df_dirty))

        # Severity
        p_mild = os.path.join(output_dir, f"Cohort_3_Mild_Faults_{prefix}.csv")
        df_mild.to_csv(p_mild, index=False)
        files_created["Cohort 3-Mild (<3.5% deg)"] = (p_mild, len(df_mild))

        p_mod = os.path.join(output_dir, f"Cohort_3_Moderate_Faults_{prefix}.csv")
        df_moderate.to_csv(p_mod, index=False)
        files_created["Cohort 3-Mod (3.5%-7% deg)"] = (p_mod, len(df_moderate))

        p_sev = os.path.join(output_dir, f"Cohort_3_Severe_Faults_{prefix}.csv")
        df_severe.to_csv(p_sev, index=False)
        files_created["Cohort 3-Severe (>7% deg)"] = (p_sev, len(df_severe))

        return files_created

    print("\n--- PROCESSING TRAINING SET ---")
    train_res = process_split(df_train, "Train")
    for k, (p, count) in train_res.items():
        print(f"  [+] {k:35s}: {count:5d} rows -> {os.path.basename(p)}")

    print("\n--- PROCESSING TESTING SET ---")
    test_res = process_split(df_test, "Test")
    for k, (p, count) in test_res.items():
        print(f"  [+] {k:35s}: {count:5d} rows -> {os.path.basename(p)}")

    print(f"\n[+] All cohorts extracted to {output_dir}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Split synthetic datasets into specialized operational cohorts.")
    parser.add_argument("--data-dir", type=str, default=DEFAULT_DATA_DIR, help="Path to raw synthetic CSVs")
    parser.add_argument("--output-dir", type=str, default=COHORTS_DIR, help="Output directory for cohort CSVs")
    args = parser.parse_args()
    analyze_and_split(data_dir=args.data_dir, output_dir=args.output_dir)
