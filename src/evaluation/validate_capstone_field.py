"""Field Operational Data Validator for Capstone C30 (30 kWe) & C200 (200 kWe).

Evaluates Meta-PINN (adapted on wide-envelope CycleMatcher support points + optional
zero-label DAE physics test-time refinement) against real OEM/DOE operational test points
in Capstone_C30_C200_MicroTurbine_Operational_Data.csv.
"""
import argparse
import os
import sys
from typing import Optional, Tuple
import numpy as np
import pandas as pd
import torch

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "..", ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.models.pinn_dae import DualHeadMGT_PINN
from src.physics.engine_profile import EngineProfile
from src.physics.residuals import AerothermalResidualEngine
from src.training.meta_pinn import (
    DEFAULT_TASK_SPECS,
    _load_task_tensors,
    inner_adapt,
    select_stratified_indices,
)


DEFAULT_FIELD_CSV = r"D:\GPA_Micro_Gas_Turbine_Real_Data\Capstone_C30_C200_MicroTurbine_Operational_Data.csv"


def _row_to_obs_vector(row: pd.Series, profile: EngineProfile) -> np.ndarray:
    """Maps real Capstone field columns onto the 9-channel PINN observable vector."""
    pt1 = 1.01325
    tt1 = float(row["Compressor_Inlet_Temp_T2_K"])
    n_rpm = float(row["Shaft_Speed_RPM"])
    pr_c = float(row["Compressor_Pressure_Ratio"])
    ps3 = (pt1 * pr_c) / float(profile.diffuser_recovery)
    tt3 = float(row["Compressor_Exit_Temp_T3_K"])
    tt5 = float(row["Turbine_Exit_Temp_TET_K"])
    tt6 = float(row["Exhaust_Gas_Temp_EGT_K"])
    pelec = float(row["Net_Power_Output_kWe"])
    eta_lhv = float(row["LHV_Electrical_Efficiency_pct"]) / 100.0
    if pelec > 0.1 and eta_lhv > 0.01:
        wf = pelec / (eta_lhv * float(profile.LHV))
    else:
        wf = float(profile.rated_fuel_flow_kgs) * 0.25
    return np.array([pt1, tt1, n_rpm, ps3, tt3, tt5, wf, tt6, pelec], dtype=np.float32)


def _refine_field_point_with_dae(
    z_raw: np.ndarray,
    lp_init: torch.Tensor,
    profile: EngineProfile,
    physics: AerothermalResidualEngine,
    steps: int = 80,
) -> Tuple[np.ndarray, np.ndarray]:
    """Zero-label test-time DAE physics refinement on measured 9-channel field sensors.

    Starts from the adapted Meta-PINN latent estimate and minimizes First-Law conservation
    residuals (R_comb_turb, R_shaft, R_recup, L_bounds) with a soft prior toward lp_init,
    never accessing ground-truth TIT or W_air labels.
    """
    dev = lp_init.device
    base = torch.tensor(profile.latent_base_anchors, dtype=torch.float32, device=dev)
    span = torch.tensor(profile.latent_scale_spans, dtype=torch.float32, device=dev)
    ratio = torch.clamp((lp_init[0] - base) / (span + 1e-6), -0.95, 0.95)
    u_init = torch.atanh(ratio).detach()

    lat_u = torch.nn.Parameter(u_init.unsqueeze(0).clone())
    hlth_zero = torch.zeros((1, 4), dtype=torch.float32, device=dev)
    z_t = torch.tensor(z_raw[None, :], dtype=torch.float32, device=dev)
    opt = torch.optim.Adam([lat_u], lr=0.04)

    for _ in range(steps):
        opt.zero_grad()
        lat = base + span * torch.tanh(lat_u)
        res = physics(z_t, lat, hlth_zero)
        prior = torch.mean(((lat - lp_init.detach()) / (span + 1e-6)) ** 2)
        loss = (
            res["R_comb_turb"].pow(2).mean()
            + res["R_shaft"].pow(2).mean()
            + 0.25 * res["R_recup"].pow(2).mean()
            + res["L_bounds"].mean()
            + 0.02 * prior
        )
        loss.backward()
        opt.step()

    with torch.no_grad():
        lat_refined = (base + span * torch.tanh(lat_u))[0].cpu().numpy()
        hlth_refined = hlth_zero[0].cpu().numpy()
    return lat_refined, hlth_refined


def validate_field_operational_data(
    field_csv: str = DEFAULT_FIELD_CSV,
    checkpoint: str = "artifacts/checkpoints/meta_pinn_init.pt",
    adapt_shots: int = 64,
    adapt_steps: int = 150,
    physics_refine: bool = True,
    output_csv: str = "artifacts/capstone_field_validation.csv",
    device_str: Optional[str] = None,
) -> pd.DataFrame:
    if not os.path.exists(field_csv):
        raise FileNotFoundError(f"Field operational CSV not found: {field_csv}")
    if not os.path.exists(checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    device = torch.device(device_str if device_str else ("cuda" if torch.cuda.is_available() else "cpu"))
    df_field = pd.read_csv(field_csv)

    base_model = DualHeadMGT_PINN(in_features=9).to(device)
    base_model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True), strict=False)

    model_map = {"Capstone_C30": "capstone_c30", "Capstone_C200": "capstone_c200"}
    rows_out = []

    print("=" * 98)
    print(f"CAPSTONE FIELD OPERATIONAL VALIDATION (physics_refine={physics_refine}) | {field_csv}")
    print("=" * 98)

    for field_tag, profile_key in model_map.items():
        sub = df_field[df_field["Model"] == field_tag].copy()
        if sub.empty:
            continue

        profile = EngineProfile.get_profile(profile_key)
        support_pool = _load_task_tensors(profile_key, DEFAULT_TASK_SPECS[profile_key][0], device=device)
        k_eff = min(adapt_shots, support_pool["z_norm"].size(0))
        idx = select_stratified_indices(support_pool, k_eff, seed=42, prefer_healthy=True)
        adapted, _ = inner_adapt(
            base_model,
            support_pool,
            support_idx=idx,
            inner_steps=adapt_steps,
            inner_lr=4e-3,
            phys_weight=0.05,
        )
        adapted.apply_engine_profile(profile)
        adapted.eval()

        physics = support_pool["physics"]
        scale_vec = profile.get_obs_scale_vector()
        for _, r in sub.iterrows():
            z_raw = _row_to_obs_vector(r, profile)
            z_norm = torch.tensor((z_raw / scale_vec)[None, :], dtype=torch.float32, device=device)
            with torch.no_grad():
                lat_p, hlth_p = adapted(z_norm)
            pred_tt4 = float(lat_p[0, 0].item())
            pred_w = float(lat_p[0, 2].item())
            pred_d_eta_c = float(hlth_p[0, 0].item())
            pred_d_eps_rec = float(hlth_p[0, 3].item())

            if physics_refine and float(r["Load_Fraction_pct"]) >= 10.0:
                lat_ref, _ = _refine_field_point_with_dae(z_raw, lat_p, profile, physics, steps=80)
                pred_tt4 = float(lat_ref[0])
                pred_w = float(lat_ref[2])

            true_tt4 = float(r["Turbine_Inlet_Temp_TIT_K"])
            true_w = float(r["Air_Mass_Flow_kg_s"])
            tt4_err = pred_tt4 - true_tt4
            w_err_pct = abs(pred_w - true_w) / max(1e-6, true_w) * 100.0
            rows_out.append({
                "Model": field_tag,
                "Test_Point": r["Test_Point"],
                "Load_pct": float(r["Load_Fraction_pct"]),
                "Net_kWe": float(r["Net_Power_Output_kWe"]),
                "True_TIT_K": true_tt4,
                "Pred_TIT_K": round(pred_tt4, 2),
                "TIT_Error_K": round(tt4_err, 2),
                "True_Wair_kgs": true_w,
                "Pred_Wair_kgs": round(pred_w, 4),
                "Wair_AbsErr_pct": round(w_err_pct, 2),
                "Pred_d_eta_c_pct": round(pred_d_eta_c * 100.0, 2),
                "Pred_d_eps_rec_pct": round(pred_d_eps_rec * 100.0, 2),
            })

    df_out = pd.DataFrame(rows_out)
    os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
    df_out.to_csv(output_csv, index=False)
    print(df_out.to_string(index=False))

    loaded = df_out[df_out["Load_pct"] >= 50.0]
    c200 = df_out[df_out["Model"] == "Capstone_C200"]
    print("-" * 98)
    print(f"All Points ({len(df_out)}) MAE -> TIT: {df_out['TIT_Error_K'].abs().mean():.2f} K | W_air MAPE: {df_out['Wair_AbsErr_pct'].mean():.2f}%")
    if not loaded.empty:
        print(f"Loaded (>=50%, n={len(loaded)}) MAE -> TIT: {loaded['TIT_Error_K'].abs().mean():.2f} K | W_air MAPE: {loaded['Wair_AbsErr_pct'].mean():.2f}%")
    if not c200.empty:
        print(f"Capstone C200 Unseen (n={len(c200)}) MAE -> TIT: {c200['TIT_Error_K'].abs().mean():.2f} K | W_air MAPE: {c200['Wair_AbsErr_pct'].mean():.2f}%")
    print(f"[+] Saved validation CSV to: {output_csv}")
    return df_out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate Meta-PINN against real Capstone operational telemetry")
    parser.add_argument("--csv", type=str, default=DEFAULT_FIELD_CSV)
    parser.add_argument("--checkpoint", type=str, default="artifacts/checkpoints/meta_pinn_init.pt")
    parser.add_argument("--adapt-shots", type=int, default=64)
    parser.add_argument("--adapt-steps", type=int, default=150)
    parser.add_argument("--no-physics-refine", action="store_true")
    parser.add_argument("--output", type=str, default="artifacts/capstone_field_validation.csv")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()
    validate_field_operational_data(
        field_csv=args.csv,
        checkpoint=args.checkpoint,
        adapt_shots=args.adapt_shots,
        adapt_steps=args.adapt_steps,
        physics_refine=not args.no_physics_refine,
        output_csv=args.output,
        device_str=args.device,
    )
