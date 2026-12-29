"""Local HTTP UI server for running MGT PINN-DAE on any CSV file."""

from __future__ import annotations

import io
import json
import os
import sys
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.pinn_dae import DualHeadMGT_PINN  # noqa: E402
from src.physics.engine_profile import EngineProfile  # noqa: E402


UI_HTML = ROOT / "src" / "ui" / "index.html"


def _classify_alarm(d_eta_c_pct: float, d_eps_rec_pct: float) -> str:
    if d_eps_rec_pct <= -2.5:
        return "ALARM_RECUP_LEAK"
    if d_eta_c_pct <= -2.5:
        return "ALARM_COMP_FOULING"
    if d_eps_rec_pct <= -1.0:
        return "WARNING_RECUP_LEAK"
    if d_eta_c_pct <= -1.0:
        return "WARNING_COMP_FOULING"
    return "HEALTHY_NORMAL"


def analyze_csv(
    csv_text: str,
    engine_profile: str,
    checkpoint: str,
    fuel_mode: str,
) -> dict:
    df = pd.read_csv(io.StringIO(csv_text))
    ckpt_path = ROOT / checkpoint
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    # Route Turbec T100 real-fleet format through validate_turbec_fleet for exact °C->K, LHV & Auto-Zeroing
    if engine_profile == "turbec_t100" and "Operating_Mode" in df.columns and "Power_kW" in df.columns:
        import tempfile
        from src.evaluation.validate_turbec_fleet import validate_turbec_fleet

        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, encoding="utf-8") as tmp_in:
            tmp_in.write(csv_text)
            tmp_in_path = tmp_in.name
        tmp_out_path = tmp_in_path.replace(".csv", "_out.csv")
        t0 = time.perf_counter()
        out_df = validate_turbec_fleet(
            csv_path=tmp_in_path,
            checkpoint_path=str(ckpt_path),
            fuel_mode=fuel_mode,
            output_csv=tmp_out_path,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        rows_out = []
        alarms = 0
        for i, row in out_df.iterrows():
            status = str(row.get("Alarm_Status", "HEALTHY_NORMAL"))
            if status != "HEALTHY_NORMAL":
                alarms += 1
            rows_out.append({
                "Record_ID": str(row.get("Record_ID", f"Row_{i+1}")),
                "Alarm_Status": status,
                "Pred_TIT_K": float(row["Pred_TIT_K"]),
                "Pred_Wair_kgs": float(row["Pred_Wair_kgs"]),
                "d_eta_c_pct": float(row.get("AutoZero_d_eta_c_pct", 0.0)),
                "d_eps_rec_pct": float(row.get("AutoZero_d_eps_rec_pct", 0.0)),
            })
        mean_tit = float(np.mean(np.abs(out_df["TIT_Error_K"].to_numpy()))) if "TIT_Error_K" in out_df.columns else None
        mean_wair = float(np.mean(out_df["Wair_AbsErr_pct"].to_numpy())) if "Wair_AbsErr_pct" in out_df.columns else None
        return {
            "summary": {
                "rows": len(rows_out),
                "latency_ms": latency_ms,
                "mean_tit_err_k": mean_tit,
                "mean_wair_mape_pct": mean_wair,
                "alarms": alarms,
            },
            "rows": rows_out,
            "csv_output": out_df.to_csv(index=False),
        }

    profile = EngineProfile.get_profile(engine_profile)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    state_dict = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    input_dim = int(state_dict["input_mean"].shape[0]) if "input_mean" in state_dict else 7
    model = DualHeadMGT_PINN(in_features=input_dim, engine_profile=profile).to(device)
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    # Map common column aliases to 7-channel observable vector
    n_rows = len(df)
    t_amb = df.get("T_amb_K", df.get("Tamb_K", pd.Series(np.full(n_rows, 288.15)))).to_numpy(dtype=np.float32)
    p_amb = df.get("P_amb_bar", df.get("Pamb_bar", pd.Series(np.full(n_rows, 1.01325)))).to_numpy(dtype=np.float32)
    n_rpm = df.get("N_rpm", df.get("Speed_rpm", pd.Series(np.full(n_rows, profile.rated_speed_rpm)))).to_numpy(dtype=np.float32)
    p_elec = df.get("P_elec_kW", df.get("Power_kW", pd.Series(np.full(n_rows, profile.rated_power_kWe)))).to_numpy(dtype=np.float32)
    t_t3 = df.get("Tt3_K", pd.Series(np.full(n_rows, 480.0))).to_numpy(dtype=np.float32)
    p_t3 = df.get("Pt3_bar", pd.Series(np.full(n_rows, 4.0))).to_numpy(dtype=np.float32)
    t_t6 = df.get("Tt6_K", pd.Series(np.full(n_rows, 560.0))).to_numpy(dtype=np.float32)

    z = np.stack([t_amb, p_amb, n_rpm, p_elec, t_t3, p_t3, t_t6], axis=1)
    if z.shape[1] < input_dim:
        wf = df.get("Wf_kgs", df.get("Fuel_Flow_kgs", pd.Series(np.full(n_rows, profile.rated_fuel_flow_kgs)))).to_numpy(dtype=np.float32)
        extra = np.zeros((n_rows, input_dim - z.shape[1]), dtype=np.float32)
        extra[:, 0] = wf
        z = np.concatenate([z, extra], axis=1)
    z_tensor = torch.tensor(z[:, :input_dim], dtype=torch.float32, device=device)

    t0 = time.perf_counter()
    with torch.no_grad():
        latent, health = model(z_tensor)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    latent_np = latent.cpu().numpy()
    health_np = health.cpu().numpy()

    rows_out = []
    alarms = 0
    for i in range(n_rows):
        d_eta_c = float(health_np[i, 0]) * 100.0
        d_eps_rec = float(health_np[i, 3]) * 100.0 if health_np.shape[1] > 3 else 0.0
        status = _classify_alarm(d_eta_c, d_eps_rec)
        if status != "HEALTHY_NORMAL":
            alarms += 1
        rows_out.append({
            "Record_ID": str(df["Record_ID"].iloc[i]) if "Record_ID" in df.columns else f"Row_{i+1}",
            "Alarm_Status": status,
            "Pred_TIT_K": float(latent_np[i, 0]),
            "Pred_Wair_kgs": float(latent_np[i, 1]),
            "d_eta_c_pct": d_eta_c,
            "d_eps_rec_pct": d_eps_rec,
        })

    out_df = pd.DataFrame(rows_out)
    mean_tit_err = None
    if "True_TIT_K" in df.columns:
        mean_tit_err = float(np.mean(np.abs(out_df["Pred_TIT_K"].to_numpy() - df["True_TIT_K"].to_numpy())))
    mean_wair_mape = None
    if "True_Wair_kgs" in df.columns:
        true_w = df["True_Wair_kgs"].to_numpy()
        mean_wair_mape = float(np.mean(np.abs(out_df["Pred_Wair_kgs"].to_numpy() - true_w) / np.maximum(true_w, 1e-6)) * 100.0)

    return {
        "summary": {
            "rows": n_rows,
            "latency_ms": latency_ms,
            "mean_tit_err_k": mean_tit_err,
            "mean_wair_mape_pct": mean_wair_mape,
            "alarms": alarms,
        },
        "rows": rows_out,
        "csv_output": out_df.to_csv(index=False),
    }


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            html = UI_HTML.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return
        self.send_error(404)

    def do_POST(self) -> None:
        if self.path != "/api/analyze":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        try:
            result = analyze_csv(
                csv_text=body["csv_text"],
                engine_profile=body.get("engine_profile", "turbec_t100"),
                checkpoint=body.get("checkpoint", "artifacts/checkpoints/best_mgt_pinn.pt"),
                fuel_mode=body.get("fuel_mode", "lhv"),
            )
            payload = json.dumps(result).encode("utf-8")
            self.send_response(200)
        except Exception as exc:
            payload = json.dumps({"error": str(exc)}).encode("utf-8")
            self.send_response(400)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def main() -> None:
    port = int(os.environ.get("MGT_UI_PORT", "8050"))
    server = ReusableThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}"
    print(f"[+] MGT PINN-DAE Local UI running at {url}")
    webbrowser.open(url)
    server.serve_forever()


if __name__ == "__main__":
    main()
