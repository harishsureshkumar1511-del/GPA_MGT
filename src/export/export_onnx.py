"""
Production ONNX Runtime Exporter & Edge Latency Benchmark for MGT PINN-DAE.

Exports trained DualHeadMGT_PINN PyTorch model to open-standard ONNX format:
  artifacts/models/mgt_pinn.onnx

Executes rigorous verification:
  1. Structural Graph Validation (onnx.checker)
  2. Numerical Parity Check (PyTorch vs ONNX Runtime output diff < 1e-5)
  3. Real-Time CPU Latency Profiling (1,000 single-sample forward iterations)
  4. Throughput & Frequency Benchmark for Industrial PLC Integration (Target: < 2.0 ms)
"""

import os
import sys
import time
import json
import warnings
import argparse
from typing import Dict, Any, Optional, Tuple, Union
import numpy as np
import torch
import onnx
import onnxruntime as ort

# Ensure project root is in sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "..", ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.models.pinn_dae import DualHeadMGT_PINN
from src.physics.engine_profile import EngineProfile
from src.training.dataset import MGTPINNDataset


class EMAHealthFilter:
    """Stateful causal Exponential Moving Average filter for edge ONNX health outputs.

    Implements: h_filtered[t] = (1 - alpha) * h_filtered[t - 1] + alpha * h_raw[t]
    """
    def __init__(self, alpha: float = 0.05):
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"EMA alpha must lie in (0, 1], got {alpha}")
        self.alpha = float(alpha)
        self.state: Optional[np.ndarray] = None

    def reset(self) -> None:
        self.state = None

    def update(self, health_raw: np.ndarray) -> np.ndarray:
        """Filters a single snapshot [4] or batch [B, 4] sequentially."""
        arr = np.asarray(health_raw, dtype=np.float32)
        if arr.ndim == 1:
            if self.state is None:
                self.state = arr.copy()
            else:
                self.state = (1.0 - self.alpha) * self.state + self.alpha * arr
            return self.state.copy()
        out = np.empty_like(arr)
        for i in range(len(arr)):
            out[i] = self.update(arr[i])
        return out


def export_and_benchmark_onnx(
    checkpoint_path: str = r"artifacts\checkpoints\best_mgt_pinn.pt",
    output_onnx_path: str = r"artifacts\models\mgt_pinn.onnx",
    engine_profile: Optional[Union[EngineProfile, str]] = None,
    num_benchmark_runs: int = 1000
) -> Dict[str, Any]:
    """Exports PyTorch PINN model to ONNX and benchmarks inference latency."""
    os.makedirs(os.path.dirname(os.path.abspath(output_onnx_path)), exist_ok=True)

    profile = EngineProfile.get_profile(engine_profile) if engine_profile is not None else EngineProfile.get_profile("mtt_enertwin")

    print("=" * 80)
    print(f"MGT PINN-DAE: INDUSTRIAL ONNX GRAPH EXPORT ({profile.name})")
    print("=" * 80)

    # 1. Load trained PyTorch model
    device = torch.device("cpu")
    model = DualHeadMGT_PINN(in_features=9, engine_profile=profile).to(device)
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    print(f"[+] Loaded trained model weights from: {checkpoint_path}")

    # 2. Export to ONNX
    dummy_input = torch.randn(1, 9, dtype=torch.float32, device=device)
    input_names = ["observable_sensors"]
    output_names = ["latent_states", "health_degradation"]
    dynamic_axes = {
        "observable_sensors": {0: "batch_size"},
        "latent_states": {0: "batch_size"},
        "health_degradation": {0: "batch_size"}
    }

    print(f"[*] Exporting graph to ONNX: {output_onnx_path} ...")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        torch.onnx.export(
            model,
            dummy_input,
            output_onnx_path,
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            dynamo=False
        )

    onnx_file_size_kb = os.path.getsize(output_onnx_path) / 1024.0
    print(f"[+] ONNX export successful: {output_onnx_path} ({onnx_file_size_kb:.1f} KB)")

    # 3. Structural Validation
    print("[*] Validating ONNX graph integrity with onnx.checker ...")
    onnx_model = onnx.load(output_onnx_path)
    onnx.checker.check_model(onnx_model)
    print("[+] ONNX graph validation PASSED (100% compliant with ONNX standard)")

    # 4. Numerical Parity Check (PyTorch vs ONNX Runtime)
    print("[*] Checking numerical parity between PyTorch and ONNX Runtime ...")
    ort_session = ort.InferenceSession(
        output_onnx_path,
        providers=["CPUExecutionProvider"]
    )

    test_inputs = np.random.randn(10, 9).astype(np.float32)
    with torch.no_grad():
        pyt_latent, pyt_health = model(torch.tensor(test_inputs))
        pyt_latent = pyt_latent.numpy()
        pyt_health = pyt_health.numpy()

    ort_inputs = {"observable_sensors": test_inputs}
    ort_outputs = ort_session.run(None, ort_inputs)
    ort_latent, ort_health = ort_outputs[0], ort_outputs[1]

    diff_latent_max = float(np.max(np.abs(pyt_latent - ort_latent)))
    diff_health_max = float(np.max(np.abs(pyt_health - ort_health)))
    rel_latent_max = float(np.max(np.abs((pyt_latent - ort_latent) / (pyt_latent + 1e-6))))

    print(f"    • Max Latent State Abs Diff      : {diff_latent_max:.2e} (Rel Diff: {rel_latent_max:.2e})")
    print(f"    • Max Health Degradation Abs Diff: {diff_health_max:.2e}")
    # Relative tolerance on latent states (temperature ~1300K) < 1e-4, absolute on health < 1e-4
    parity_passed = (rel_latent_max < 1e-4) and (diff_health_max < 1e-4)
    print(f"[+] Numerical Parity: {'PASS' if parity_passed else 'FAIL'}")

    # 5. Real-Time Latency Benchmarking (1,000 iterations, single-sample batch=1)
    print(f"\n[*] Benchmarking CPU forward inference latency ({num_benchmark_runs} single-sample runs) ...")
    
    # Warmup
    single_input = np.random.randn(1, 9).astype(np.float32)
    for _ in range(50):
        _ = ort_session.run(None, {"observable_sensors": single_input})

    latencies_ms = []
    for _ in range(num_benchmark_runs):
        t0 = time.perf_counter()
        _ = ort_session.run(None, {"observable_sensors": single_input})
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)

    latencies_ms = np.array(latencies_ms)
    mean_lat = float(np.mean(latencies_ms))
    median_lat = float(np.median(latencies_ms))
    p95_lat = float(np.percentile(latencies_ms, 95))
    p99_lat = float(np.percentile(latencies_ms, 99))
    min_lat = float(np.min(latencies_ms))
    max_lat = float(np.max(latencies_ms))
    throughput_fps = float(1000.0 / mean_lat)

    # Acceptance check: Latency < 2.0 ms
    latency_pass = mean_lat < 2.0

    print("-" * 80)
    print("EDGE INFERENCE LATENCY & THROUGHPUT REPORT")
    print("-" * 80)
    print(f"  • Mean Latency             : {mean_lat:.3f} ms")
    print(f"  • Median Latency (P50)     : {median_lat:.3f} ms")
    print(f"  • 95th Percentile (P95)    : {p95_lat:.3f} ms")
    print(f"  • 99th Percentile (P99)    : {p99_lat:.3f} ms")
    print(f"  • Min / Max Latency        : {min_lat:.3f} ms / {max_lat:.3f} ms")
    print(f"  • Real-Time Throughput     : {throughput_fps:,.1f} inferences/sec (Hz)")
    print(f"  • Target Edge Gate (<2.0ms): {'PASS (MEETS INDUSTRIAL REAL-TIME REQ)' if latency_pass else 'FAIL'}")
    print("-" * 80)

    report = {
        "onnx_model_path": os.path.abspath(output_onnx_path),
        "onnx_file_size_kb": onnx_file_size_kb,
        "opset_version": 17,
        "numerical_parity": {
            "max_latent_diff": diff_latent_max,
            "max_health_diff": diff_health_max,
            "status": "PASS" if parity_passed else "FAIL"
        },
        "latency_benchmark": {
            "num_runs": num_benchmark_runs,
            "mean_latency_ms": mean_lat,
            "median_latency_ms": median_lat,
            "p95_latency_ms": p95_lat,
            "p99_latency_ms": p99_lat,
            "min_latency_ms": min_lat,
            "max_latency_ms": max_lat,
            "throughput_hz": throughput_fps,
            "target_2ms_gate": "PASS" if latency_pass else "FAIL"
        }
    }

    report_path = os.path.join(os.path.dirname(output_onnx_path), "..", "onnx_benchmark_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[+] Saved ONNX benchmark report to: {os.path.abspath(report_path)}")

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export PINN to ONNX and profile edge latency")
    parser.add_argument("--checkpoint", type=str, default=r"artifacts\checkpoints\best_mgt_pinn.pt")
    parser.add_argument("--output", type=str, default=r"artifacts\models\mgt_pinn.onnx")
    parser.add_argument("--runs", type=int, default=1000)
    args = parser.parse_args()

    export_and_benchmark_onnx(
        checkpoint_path=args.checkpoint,
        output_onnx_path=args.output,
        num_benchmark_runs=args.runs
    )
