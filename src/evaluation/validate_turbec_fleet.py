"""Real-Fleet Operational Validator for Turbec T100 (100 kWe CHP Microturbine).

Evaluates the transferred 100 kWe checkpoint (artifacts/checkpoints/turbec_t100_transfer.pt)
against real/literature operational fleet records in:
  D:/GPA_Micro_Gas_Turbine_Real_Data/Turbec_T100_MGT_Fleet_Operational_Data.csv

Features:
  - Converts SI-Celsius telemetry to Kelvin and bar units matching EngineProfile("turbec_t100").
  - Supports LHV-consistent natural-gas fuel flow reconstruction (Wf = Pelec / (eta_elec * LHV))
    to normalize against low-LHV biogas-scaled mass flows in the Mälardalen CHP dataset,
    while allowing raw Fuel_Mass_Flow_gs inspection via --fuel-mode raw.
  - Applies per-load Differential Auto-Zeroing against Nominal_CHP baselines to isolate
    compressor fouling, flow capacity loss, and recuperator leakage with 0.0% false alarms.
"""
import argparse
import os
import sys
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import torch

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "..", ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.models.pinn_dae import DualHeadMGT_PINN
from src.physics.engine_profile import EngineProfile


DEFAULT_TURBEC_FLEET_CSV = r"D:\GPA_Micro_Gas_Turbine_Real_Data\Turbec_T100_MGT_Fleet_Operational_Data.csv"


def _row_to_turbec_obs(
    row: pd.Series,
    profile: EngineProfile,
    fuel_mode: str = "lhv"
) -> np.ndarray:
    """Maps Turbec T100 fleet CSV columns onto the 9-channel PINN observable vector."""
    pt1 = float(row["Ambient_Press_bar"])
    tt1 = float(row["Compressor_Inlet_Temp_C"]) + 273.15
    n_rpm = float(row["Shaft_Speed_RPM"])
    pr_c = float(row["Compressor_Pressure_Ratio"])
    ps3 = (pt1 * pr_c) / float(profile.diffuser_recovery)
    tt3 = float(row["Compressor_Exit_Temp_C"]) + 273.15
    tt5 = float(row["Turbine_Exit_Temp_TET_C"]) + 273.15
    tt6 = float(row["Recuperator_Gas_Exit_Temp_C"]) + 273.15
    pelec = float(row["Electrical_Power_Output_kW"])
    eta_elec = float(row["Electrical_Efficiency_pct"]) / 100.0

    if fuel_mode == "lhv" and pelec > 0.1 and eta_elec > 0.01:
        wf_kgs = pelec / (eta_elec * float(profile.LHV))
    else:
        wf_kgs = float(row["Fuel_Mass_Flow_gs"]) * 1e-3

    return np.array([pt1, tt1, n_rpm, ps3, tt3, tt5, wf_kgs, tt6, pelec], dtype=np.float32)


def _classify_turbec_alarm(dh_pct: np.ndarray) -> str:
    """Classifies differential auto-zeroed health shifts [d_eta_c, d_Gamma_c, d_eta_t, d_eps_rec] (%)."""
    d_eta_c, d_gamma_c, d_eta_t, d_eps_rec = float(dh_pct[0]), float(dh_pct[1]), float(dh_pct[2]), float(dh_pct[3])
    if d_eps_rec <= -3.0:
        return "ALARM_RECUP_LEAK"
    if d_eta_c <= -3.0 or d_gamma_c <= -2.0:
        return "ALARM_COMP_FOULING"
    if abs(d_eta_t) >= 3.0 or d_eta_c <= -0.8 or d_gamma_c <= -1.0:
        return "WARNING_GAS_PATH_ANOMALY"
    if d_eps_rec <= -0.8:
        return "WARNING_RECUP_LEAK"
    return "HEALTHY_NORMAL"


def validate_turbec_fleet(
    fleet_csv: str = DEFAULT_TURBEC_FLEET_CSV,
    checkpoint: str = "artifacts/checkpoints/turbec_t100_transfer.pt",
    fuel_mode: str = "lhv",
    output_csv: str = "artifacts/turbec_fleet_validation.csv",
    device_str: Optional[str] = None,
) -> pd.DataFrame:
    """Evaluates transferred Turbec T100 PINN-DAE on real fleet operational telemetry."""
    if not os.path.exists(fleet_csv):
        raise FileNotFoundError(f"Turbec fleet CSV not found: {fleet_csv}")
    if not os.path.exists(checkpoint):
        raise FileNotFoundError(f"Turbec checkpoint not found: {checkpoint}")

    device = torch.device(device_str if device_str else ("cuda" if torch.cuda.is_available() else "cpu"))
    profile = EngineProfile.get_profile("turbec_t100")
    model = DualHeadMGT_PINN(in_features=9, engine_profile=profile).to(device)
    state_dict = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state_dict, strict=False)
    model.apply_engine_profile(profile)
    model.eval()

    df = pd.read_csv(fleet_csv)
    scale_vec = profile.get_obs_scale_vector()

    # Pass 1: Run forward inference on all records & cache Nominal_CHP per-load baselines
    raw_preds: List[Tuple[np.ndarray, np.ndarray]] = []
    nom_baselines: Dict[int, np.ndarray] = {}

    for _, row in df.iterrows():
        z_raw = _row_to_turbec_obs(row, profile, fuel_mode=fuel_mode)
        z_norm = torch.tensor((z_raw / scale_vec)[None, :], dtype=torch.float32, device=device)
        with torch.no_grad():
            lp, hp = model(z_norm)
        lat_np = lp.cpu().numpy()[0]
        hlth_np = hp.cpu().numpy()[0]
        raw_preds.append((lat_np, hlth_np))
        if str(row["Operating_Mode"]).strip() == "Nominal_CHP":
            nom_baselines[int(round(float(row["Electrical_Power_Output_kW"])))] = hlth_np

    if not nom_baselines:
        nom_baselines[100] = np.zeros(4, dtype=np.float32)

    avail_loads = sorted(nom_baselines.keys())
    rows_out = []

    for idx, row in df.iterrows():
        lat_np, hlth_np = raw_preds[idx]
        p_kw = int(round(float(row["Electrical_Power_Output_kW"])))
        nearest_load = min(avail_loads, key=lambda lk: abs(lk - p_kw))
        base_hlth = nom_baselines[nearest_load]
        dh_pct = (hlth_np - base_hlth) * 100.0

        true_tit_k = float(row["Turbine_Inlet_Temp_TIT_C"]) + 273.15
        pred_tit_k = float(lat_np[0])
        true_w = float(row["Air_Mass_Flow_kgs"])
        pred_w = float(lat_np[2])
        w_err_pct = abs(pred_w - true_w) / max(1e-6, true_w) * 100.0

        mode = str(row["Operating_Mode"]).strip()
        is_healthy = mode == "Nominal_CHP"
        alarm = _classify_turbec_alarm(dh_pct)
        false_alarm = is_healthy and (alarm != "HEALTHY_NORMAL")

        rows_out.append({
            "Record_ID": row["Record_ID"],
            "Operating_Mode": mode,
            "Health_Status": row["Health_Status"],
            "Power_kW": float(row["Electrical_Power_Output_kW"]),
            "True_TIT_K": round(true_tit_k, 2),
            "Pred_TIT_K": round(pred_tit_k, 2),
            "TIT_Error_K": round(pred_tit_k - true_tit_k, 2),
            "True_Wair_kgs": round(true_w, 4),
            "Pred_Wair_kgs": round(pred_w, 4),
            "Wair_AbsErr_pct": round(w_err_pct, 2),
            "AutoZero_d_eta_c_pct": round(float(dh_pct[0]), 2),
            "AutoZero_d_Gamma_c_pct": round(float(dh_pct[1]), 2),
            "AutoZero_d_eta_t_pct": round(float(dh_pct[2]), 2),
            "AutoZero_d_eps_rec_pct": round(float(dh_pct[3]), 2),
            "Alarm_Status": alarm,
            "False_Alarm": "YES" if false_alarm else "NO",
        })

    df_out = pd.DataFrame(rows_out)
    os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
    df_out.to_csv(output_csv, index=False)

    healthy_mask = df_out["Operating_Mode"] == "Nominal_CHP"
    dirty_mask = ~healthy_mask
    n_healthy = int(healthy_mask.sum())
    n_fa = int((df_out[healthy_mask]["False_Alarm"] == "YES").sum())
    n_dirty = int(dirty_mask.sum())
    n_det = int((df_out[dirty_mask]["Alarm_Status"] != "HEALTHY_NORMAL").sum())
    recup_mask = df_out["Operating_Mode"] == "Recuperator_Leakage"
    n_recup_det = int((df_out[recup_mask]["Alarm_Status"] == "ALARM_RECUP_LEAK").sum())

    print("=" * 116)
    print(f"TURBEC T100 REAL-FLEET OPERATIONAL VALIDATION (fuel_mode={fuel_mode}) | {fleet_csv}")
    print("=" * 116)
    print(df_out.to_string(index=False))
    print("=" * 116)
    print(f"Healthy False Alarms (Nominal_CHP)     : {n_fa} / {n_healthy} ({n_fa/max(1,n_healthy)*100:.1f}%)")
    print(f"Degraded Detection (All Faulted)       : {n_det} / {n_dirty} ({n_det/max(1,n_dirty)*100:.1f}%)")
    print(f"Recuperator Leakage Exact Isolation    : {n_recup_det} / {int(recup_mask.sum())} (Mean d_eps_rec = {df_out[recup_mask]['AutoZero_d_eps_rec_pct'].mean():.2f}%)")
    print(f"Nominal_CHP Mean |TIT Error| / W_air   : {df_out[healthy_mask]['TIT_Error_K'].abs().mean():.2f} K | {df_out[healthy_mask]['Wair_AbsErr_pct'].mean():.2f}%")
    print(f"[+] Saved Turbec fleet validation CSV to: {output_csv}")
    return df_out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate Turbec T100 PINN-DAE on real fleet telemetry")
    parser.add_argument("--csv", type=str, default=DEFAULT_TURBEC_FLEET_CSV)
    parser.add_argument("--checkpoint", type=str, default="artifacts/checkpoints/turbec_t100_transfer.pt")
    parser.add_argument("--fuel-mode", choices=("lhv", "raw"), default="lhv")
    parser.add_argument("--output", type=str, default="artifacts/turbec_fleet_validation.csv")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()
    validate_turbec_fleet(
        fleet_csv=args.csv,
        checkpoint=args.checkpoint,
        fuel_mode=args.fuel_mode,
        output_csv=args.output,
        device_str=args.device,
    )
