# GPA_MGT — Gas Path Analysis & Physics-Informed Neural Network for Micro Gas Turbines

A physics-informed machine learning framework for **Gas Path Analysis (GPA)**, fault diagnostics, and degradation estimation (compressor fouling, recuperator leakage, turbine inlet temperature $T_{T4}$ estimation) in **Micro Gas Turbines (MGT)**.

---

## Key Capabilities
- **Physics-Informed Neural Network (PINN):** Combines thermodynamic cycle conservation laws with data-driven learning for robust fault isolation under sparse sensor suites.
- **Degradation & Fault Diagnostics:** Estimates compressor efficiency drop ($\Delta \eta_c$), recuperator leakage, and $T_{T4}$ across healthy baselines (`FI_0`) and fouled/degraded operating regimes (`FI_1`–`FI_5`).
- **Auto-Zeroing & Alarm Logic:** Built-in baseline auto-zeroing and false-alarm-free warning/alarm thresholds (`HEALTHY_NORMAL`, `WARNING_RECUP_LEAK`, `ALARM_RECUP_LEAK`).
- **Interactive Local UI & Benchmarking:** Includes `scripts/run_local_ui.py` for interactive diagnostics and `artifacts/bench_eval_report.csv` for quantitative validation against MLP baselines.

---

## Repository Structure
```text
GPA_MGT/
├── src/            # Core PINN models, thermodynamic equations, and UI modules
├── scripts/        # Training, smoke tests, UI launcher, and utility scripts
├── tests/          # Automated unit and integration tests
├── config/         # Model and simulation configuration files
├── artifacts/      # Benchmark evaluation CSVs (PINN vs. MLP) and reports
├── formulae/       # Thermodynamic & PINN mathematical formulations
└── requirements.txt
```

---

## Quickstart

### 1. Install Dependencies
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run Smoke Test
```powershell
python scripts/run_smoke_test.py
```

### 3. Launch Local Diagnostic UI
```powershell
python scripts/run_local_ui.py
```

---

## Tech Stack
- **Deep Learning:** PyTorch (CUDA 12.x), Physics-Informed Loss Formulations
- **Scientific Computing:** NumPy, SciPy, Pandas, Scikit-Learn
- **Visualization & Config:** Matplotlib, PyYAML
