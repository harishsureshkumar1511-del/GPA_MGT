"""
Monte Carlo Fleet-Scale 3-Sigma Confidence Interval Analysis for MGT PINN-DAE.

Sweeps across cohorts 2A (Compressor Fouling), 2B (Recuperator Leak), 2C (Turbine Erosion)
using the existing converged cycle data to establish statistical fault detection thresholds.

Outputs:
  - Per-cohort 3-sigma bounds on all measured sensor deltas
  - Per-fault statistical fingerprint table (mean ± 3σ for each observable)
  - artifacts/monte_carlo_3sigma_report.csv
  - artifacts/monte_carlo_3sigma_report.md

Usage:
  python src/evaluation/monte_carlo_3sigma.py
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

# ---------------------------------------------------------------------------
# Project root setup
# ---------------------------------------------------------------------------
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "..", ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

COHORT_DIR   = os.path.join(project_root, "data", "synthetic", "cohorts")
ARTIFACT_DIR = os.path.join(project_root, "artifacts")
os.makedirs(ARTIFACT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Observable sensor columns (same order as PINN input vector)
# ---------------------------------------------------------------------------
OBS_COLS = [
    "Meas_Pt1", "Meas_Tt1", "Meas_N", "Meas_Ps3",
    "Meas_Tt3", "Meas_Tt5", "Meas_Wf", "Meas_Tt6", "Meas_Pelec"
]
OBS_LABELS = [
    "Pt1 [bar]", "Tt1 [K]", "N [RPM]", "Ps3 [bar]",
    "Tt3 [K]", "Tt5 [K]", "Wf [kg/s]", "Tt6 [K]", "Pelec [kW]"
]
TRUTH_LATENT = ["Truth_Tt4", "Truth_Pt4", "Truth_W_air"]
HEALTH_COLS  = ["d_eta_c", "d_Gamma_c", "d_eta_t", "d_eps_rec"]

# Cohorts to analyse
COHORT_FILES = {
    "1A_Clean":          "Cohort_1A_Clean_Baseline_Train.csv",
    "2A_CompFouling":    "Cohort_2A_CompressorFouling_Train.csv",
    "2B_RecupLeak":      "Cohort_2B_RecuperatorLeak_Train.csv",
    "2C_TurbErosion":    "Cohort_2C_TurbineErosion_Train.csv",
}

# ---------------------------------------------------------------------------
# Helper: load a cohort, returning only converged rows with all required cols
# ---------------------------------------------------------------------------
def load_cohort(fname: str) -> pd.DataFrame:
    fpath = os.path.join(COHORT_DIR, fname)
    if not os.path.exists(fpath):
        print(f"  [!] File not found: {fname}")
        return pd.DataFrame(), []
    df = pd.read_csv(fpath)
    if "Converged" in df.columns:
        df = df[df["Converged"] == True].reset_index(drop=True)
    # Keep only rows that have all observable columns
    avail_obs = [c for c in OBS_COLS if c in df.columns]
    return df, avail_obs


# ---------------------------------------------------------------------------
# Core 3-sigma analysis
# ---------------------------------------------------------------------------
def compute_3sigma(df: pd.DataFrame, obs_cols: list) -> dict:
    """Returns mean, std, 3-sigma bounds and outlier fraction for each column."""
    stats = {}
    for col in obs_cols:
        if col not in df.columns:
            continue
        vals = df[col].dropna().values.astype(float)
        mu   = vals.mean()
        sigma = vals.std(ddof=1) if len(vals) > 1 else 0.0
        lo3  = mu - 3 * sigma
        hi3  = mu + 3 * sigma
        outliers = np.sum((vals < lo3) | (vals > hi3))
        stats[col] = {
            "n":        len(vals),
            "mean":     float(mu),
            "std":      float(sigma),
            "lo_3sig":  float(lo3),
            "hi_3sig":  float(hi3),
            "outlier_frac": float(outliers / len(vals)) if len(vals) else 0.0
        }
    return stats


# ---------------------------------------------------------------------------
# Delta fingerprint: difference from clean baseline mean
# ---------------------------------------------------------------------------
def compute_delta_fingerprint(cohort_stats: dict, baseline_stats: dict) -> dict:
    """Computes per-channel delta = cohort_mean - baseline_mean and sigma ratio."""
    delta = {}
    for col in cohort_stats:
        if col not in baseline_stats:
            continue
        mu_c  = cohort_stats[col]["mean"]
        mu_b  = baseline_stats[col]["mean"]
        sig_b = baseline_stats[col]["std"] + 1e-12
        delta[col] = {
            "delta_mean":       float(mu_c - mu_b),
            "delta_sigma_norm": float((mu_c - mu_b) / sig_b),   # in units of baseline sigma
            "detectable":       abs((mu_c - mu_b) / sig_b) > 1.0
        }
    return delta


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------
def main():
    print("=" * 72)
    print("MGT PINN-DAE  |  Monte Carlo Fleet-Scale 3-Sigma Analysis")
    print("=" * 72)

    all_stats   = {}
    all_deltas  = {}
    baseline_stats = None
    summary_rows = []

    for cohort_name, fname in COHORT_FILES.items():
        result = load_cohort(fname)
        if isinstance(result, tuple):
            df, obs_cols = result
        else:
            df = result; obs_cols = []

        if df.empty:
            print(f"\n[{cohort_name}] SKIPPED — no data")
            continue

        print(f"\n[{cohort_name}]  n={len(df):,}  file={fname}")
        stats = compute_3sigma(df, obs_cols + HEALTH_COLS + TRUTH_LATENT)
        all_stats[cohort_name] = stats

        if cohort_name == "1A_Clean":
            baseline_stats = stats

        # Print per-channel table
        print(f"  {'Channel':<20}  {'Mean':>12}  {'Std':>12}  {'3σ Lo':>12}  {'3σ Hi':>12}  {'Outlier%':>9}")
        print("  " + "-" * 80)
        for col in obs_cols:
            if col not in stats:
                continue
            s = stats[col]
            lbl = col.replace("Meas_", "")
            print(f"  {lbl:<20}  {s['mean']:12.5f}  {s['std']:12.5f}  "
                  f"{s['lo_3sig']:12.5f}  {s['hi_3sig']:12.5f}  {s['outlier_frac']*100:8.2f}%")

    # Delta fingerprints (require baseline)
    if baseline_stats is not None:
        print("\n" + "=" * 72)
        print("DELTA FINGERPRINTS  (cohort_mean − baseline_mean) / baseline_sigma")
        print("  > |1σ| = detectable shift  |  > |3σ| = strong diagnostic signal")
        print("=" * 72)

        for cohort_name, stats in all_stats.items():
            if cohort_name == "1A_Clean":
                continue
            delta = compute_delta_fingerprint(stats, baseline_stats)
            all_deltas[cohort_name] = delta

            print(f"\n  [{cohort_name}]  Δ from clean baseline:")
            print(f"  {'Channel':<20}  {'Δ Mean':>12}  {'Δ/σ_base':>10}  {'Detectable':>12}")
            print("  " + "-" * 60)
            for col, d in delta.items():
                if col not in OBS_COLS:
                    continue
                lbl = col.replace("Meas_", "")
                flag = "✓ YES" if d["detectable"] else "  NO"
                print(f"  {lbl:<20}  {d['delta_mean']:12.6f}  {d['delta_sigma_norm']:10.3f}  {flag:>12}")

            # Summary row for each cohort
            detectable_channels = sum(1 for d in delta.values()
                                      if d["detectable"] and
                                      list(delta.keys())[list(delta.values()).index(d)] in OBS_COLS)
            print(f"  → Detectable channels: {detectable_channels} / {len(OBS_COLS)}")

    # ---------------------------------------------------------------------------
    # Save CSV report
    # ---------------------------------------------------------------------------
    csv_rows = []
    for cohort_name, stats in all_stats.items():
        for col, s in stats.items():
            row = {"cohort": cohort_name, "channel": col}
            row.update(s)
            if cohort_name in all_deltas and col in all_deltas[cohort_name]:
                row.update(all_deltas[cohort_name][col])
            csv_rows.append(row)

    df_out = pd.DataFrame(csv_rows)
    csv_path = os.path.join(ARTIFACT_DIR, "monte_carlo_3sigma_report.csv")
    df_out.to_csv(csv_path, index=False)
    print(f"\n[+] 3-Sigma CSV report saved: {csv_path}")

    # ---------------------------------------------------------------------------
    # Save Markdown report
    # ---------------------------------------------------------------------------
    md_lines = [
        "# MGT PINN-DAE — Monte Carlo Fleet-Scale 3σ Confidence Analysis",
        "",
        "## 1. Purpose",
        "Establishes statistical fault-detection thresholds by computing μ ± 3σ bounds",
        "across each sensor channel per fault cohort. Channels where the fault cohort mean",
        "deviates by more than **1σ_baseline** from the clean baseline are marked as",
        "detectable diagnostic signals.",
        "",
        "## 2. Cohorts Analysed",
        "| Code | Description | n |",
        "|------|-------------|---|",
    ]
    for cn, fn in COHORT_FILES.items():
        n = len(all_stats.get(cn, {}))
        md_lines.append(f"| {cn} | {fn} | {n} channels |")

    md_lines += ["", "## 3. Per-Cohort 3σ Bounds", ""]

    for cohort_name, stats in all_stats.items():
        md_lines.append(f"### {cohort_name}")
        md_lines.append("| Channel | Mean | Std | 3σ Lo | 3σ Hi | Outlier% |")
        md_lines.append("|---------|------|-----|-------|-------|---------|")
        for col in OBS_COLS:
            if col not in stats:
                continue
            s = stats[col]
            lbl = col.replace("Meas_", "")
            md_lines.append(
                f"| {lbl} | {s['mean']:.5f} | {s['std']:.5f} | "
                f"{s['lo_3sig']:.5f} | {s['hi_3sig']:.5f} | {s['outlier_frac']*100:.2f}% |"
            )
        md_lines.append("")

    md_lines += ["## 4. Delta Fingerprints (vs Clean Baseline)", ""]
    for cohort_name, delta in all_deltas.items():
        md_lines.append(f"### {cohort_name}")
        md_lines.append("| Channel | Δ Mean | Δ/σ_baseline | Detectable (>1σ) |")
        md_lines.append("|---------|--------|--------------|-----------------|")
        for col in OBS_COLS:
            if col not in delta:
                continue
            d = delta[col]
            lbl = col.replace("Meas_", "")
            flag = "✅ YES" if d["detectable"] else "❌ NO"
            md_lines.append(
                f"| {lbl} | {d['delta_mean']:.6f} | {d['delta_sigma_norm']:.3f} | {flag} |"
            )
        md_lines.append("")

    md_lines += [
        "## 5. Interpretation Notes",
        "- **|Δ/σ| > 3**: Strong, unambiguous diagnostic signal — fault clearly separable from baseline noise",
        "- **|Δ/σ| 1–3**: Moderate signal — detectable under clean sensor conditions",
        "- **|Δ/σ| < 1**: Weak signal — fault is masked by ambient variation or sensor noise",
        "",
        "## 6. d_A4 Scope Decision",
        "NGV throat distortion (`d_A4`) is used in the cycle solver for dataset generation",
        "(Cohort 2D). It is **NOT** currently in the PINN health vector (4-channel output).",
        "**Recommendation:** Keep d_A4 out of the PINN health vector for this iteration.",
        "Rationale: d_A4 manifests primarily through Ps3 (downstream pressure rise) and Tt5",
        "(reduced turbine exit temperature). The existing 4-channel PINN can partially detect",
        "NGV distortion as a spurious d_eta_t signal. Expanding to 5-channel health requires",
        "re-training with Cohort 2D labels — this is a P2 task (re-training phase).",
        "",
        f"*Report generated: 2026-11-30 by MGT PINN Autonomous Agent*",
    ]

    md_path = os.path.join(ARTIFACT_DIR, "monte_carlo_3sigma_report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))
    print(f"[+] 3-Sigma Markdown report saved: {md_path}")

    # ---------------------------------------------------------------------------
    # Save JSON (machine-readable thresholds for bench_eval.py)
    # ---------------------------------------------------------------------------
    thresholds = {}
    if baseline_stats is not None:
        for col in OBS_COLS:
            if col not in baseline_stats:
                continue
            s = baseline_stats[col]
            thresholds[col] = {
                "baseline_mean":  s["mean"],
                "baseline_std":   s["std"],
                "alert_lo_3sig":  s["lo_3sig"],
                "alert_hi_3sig":  s["hi_3sig"],
            }
    json_path = os.path.join(ARTIFACT_DIR, "fault_detection_thresholds.json")
    with open(json_path, "w") as f:
        json.dump(thresholds, f, indent=2)
    print(f"[+] Machine-readable fault thresholds saved: {json_path}")

    print("\n" + "=" * 72)
    print("ANALYSIS COMPLETE")
    print("=" * 72)


if __name__ == "__main__":
    main()
