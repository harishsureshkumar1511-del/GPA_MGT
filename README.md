# GPA_MGT — Gas Path Analysis & Physics-Informed Neural Network (PINN) for Micro Gas Turbines

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c.svg)](https://pytorch.org/)
[![ONNX](https://img.shields.io/badge/ONNX-Runtime-005CED.svg)](https://onnxruntime.ai/)

**GPA_MGT** is a physics-informed deep learning framework for **Gas Path Analysis (GPA)**, fault diagnostics, and component degradation estimation in **Micro Gas Turbines (MGT)**. It combines thermodynamic cycle conservation laws (NASA 7-term polynomials, 0D mass/momentum/energy/shaft balances) with a Dual-Head Physics-Informed Neural Network (`DualHeadMGT_PINN`) to isolate compressor fouling, recuperator leakage, and unmeasured turbine inlet temperature ($T_{T4}$) under sparse sensor suites.

---

## Table of Contents
- [Key Features](#key-features)
- [Supported Engine Profiles](#supported-engine-profiles)
- [Architecture & Physics Formulation](#architecture--physics-formulation)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Usage Guide](#usage-guide)
  - [1. Run Verification & Smoke Tests](#1-run-verification--smoke-tests)
  - [2. Generate Synthetic Datasets](#2-generate-synthetic-datasets)
  - [3. Train the PINN Model](#3-train-the-pinn-model)
  - [4. Evaluate & Benchmark (PINN vs. MLP)](#4-evaluate--benchmark-pinn-vs-mlp)
  - [5. Export to ONNX](#5-export-to-onnx)
  - [6. Launch Local Diagnostic UI](#6-launch-local-diagnostic-ui)
- [Validation & Artifacts](#validation--artifacts)
- [License](#license)

---

## Key Features
- **Dual-Head PINN-DAE (`src/models/pinn_dae.py`):** Simultaneously predicts latent thermodynamic states ($T_{T4}$, mass flow, pressure ratios) and bounded component health parameters ($\Delta \eta_c$, $\Delta \eta_t$, recuperator leakage, fouling index).
- **Thermodynamic & Cycle Physics (`src/thermodynamics/`, `src/physics/`):**
  - Variable specific heat ($c_p(T)$, $h(T)$, $s(T)$) via NASA 7-term polynomials with $C^0$ continuity across the 1000 K boundary.
  - Dimensionless residual losses for compressor, combustor, turbine, recuperator, and rotor shaft dynamics (including mechanical parasitic dissipation).
  - Wang et al. gradient-annealing loss balancing (`[0.05, 10.0]` clamped) and Residual-Based Adaptive Sampling (RAD).
- **Cross-Engine Meta-Learning & Transfer (`src/training/meta_pinn.py`, `transfer_turbec.py`):** Reptile-based Meta-PINN initialization across multi-scale engines (30 kWe → 65 kWe → 200 kWe) and few-shot transfer to Turbec T100.
- **Auto-Zeroing & Alarm Logic:** Built-in baseline auto-zeroing and false-alarm-free thresholds (`HEALTHY_NORMAL`, `WARNING_RECUP_LEAK`, `ALARM_RECUP_LEAK`).
- **ONNX Deployment & Local UI:** Pre-exported ONNX models (`artifacts/models/`) and an interactive local web UI (`scripts/run_local_ui.py`).

---

## Supported Engine Profiles
Configured via YAML files in `config/`:
- **Capstone C30** (`config/capstone_c30_config.yaml`) — 30 kWe microturbine
- **Capstone C65** (`config/capstone_c65_config.yaml`) — 65 kWe microturbine
- **Capstone C200** (`config/capstone_c200_config.yaml`) — 200 kWe microturbine
- **Turbec T100** (`config/turbec_t100_config.yaml`) — 100 kWe microturbine
- **MTT EnerTwin** (`config/mtt_enertwin_config.yaml`) — 3.2 kWe micro-CHP turbine

---

## MGT vs. Conventional Industrial GT: Technical & Parameter Differences
Developing Gas Path Analysis (GPA) for Micro Gas Turbines (MGT) requires fundamentally different physics modeling and parameter scaling than conventional large-scale industrial/aero Gas Turbines (GT):

| Technical Dimension | Conventional Industrial / Aero GT | Micro Gas Turbine (MGT) — This Repo | Impact on PINN & GPA Formulation |
| :--- | :--- | :--- | :--- |
| **Power & Mass Flow** | 1 MW – 400+ MW; high mass flow | 3 kWe – 200 kWe; very low mass flow | Higher surface-to-volume ratio; heat transfer & tip-clearance losses are non-negligible. |
| **Cycle Architecture** | Simple or intercooled/reheat Brayton | **Recuperated Brayton** (air-to-gas heat exchanger) | Strong thermal coupling between turbine exhaust ($T_5$) and combustor inlet; recuperator leakage mimics compressor fouling without decoupling. |
| **Pressure Ratio ($PR$)** | 15 : 1 to 35 : 1 | **3.0 : 1 to 4.5 : 1** | Lower $PR$ makes cycle efficiency highly sensitive to recuperator effectiveness and pressure drops. |
| **Shaft Speed ($N$)** | 3,000 – 15,000 RPM | **60,000 – 240,000 RPM** | High-speed rotor dynamics require explicit mechanical parasitic dissipation in the shaft residual (`R_shaft`). |
| **Sensor Suite** | Rich instrumentation (multi-stage $P, T$, vibration) | **Sparse, low-cost sensors** ($T_1, P_1, N, W_f, T_3, P_3, T_5, P_{elec}$) | $T_{T4}$ (Turbine Inlet Temp) is unmeasured; PINN must infer latent $T_{T4}$ via First/Second Law closure. |
| **Thermodynamics** | Often approximated with constant $c_p$ in simple 0D models | **Variable $c_p(T)$ via NASA 7-term polynomials** | Rejects constant-$c_p$ fallacy (>15% $c_p$ variation across operating span) with $C^0$ continuity at 1000 K. |

---

## Architecture & Physics Formulation
1. **Observable Inputs ($z \in \mathbb{R}^9$):** Ambient conditions ($T_1, P_1$), shaft speed ($N$), fuel flow ($W_f$), compressor discharge ($T_3, P_3$), turbine exhaust ($T_5$), and electrical power ($P_{elec}$).
2. **Trunk Network (`src/models/trunk.py`):** Shared 128-dim feature extractor.
3. **Latent & Health Heads (`src/models/heads.py`):** Bounded physical outputs preventing negative temperatures or saturation.
4. **Physics Residuals (`src/physics/residuals.py`):** Enforces 1st & 2nd Law closure across all stations.

Detailed mathematical derivations are available in `formulae/MGT_PINN_Mathematical_Formulations_Handbook.pdf` and `docs/`.

---

## Repository Structure
```text
GPA_MGT/
├── src/
│   ├── data_generator/   # Cycle matcher, LHS/RAD samplers, synthetic cohort builders
│   ├── thermodynamics/   # NASA 7-term polynomials & station state packers
│   ├── physics/          # Engine profiles, cycle residuals, gradient annealing
│   ├── models/           # Trunk, latent/health heads, DualHeadMGT_PINN
│   ├── training/         # Dataset loader, PINNTrainer, Meta-PINN, Turbec transfer
│   ├── evaluation/       # Bench eval, decoupling, 3-sigma Monte Carlo, field validators
│   ├── export/           # ONNX graph exporter & PinnStudio exporter
│   └── ui/               # Interactive local diagnostic web interface
├── scripts/              # Smoke test runner, local UI launcher, PDF formula generator
├── tests/                # 50 unit & integration tests (anti-hallucination, thermo, models)
├── config/               # YAML configurations for engines, thermo, sampling, and model
├── artifacts/            # Benchmark CSVs, 3-sigma reports, thresholds, and ONNX models
├── formulae/             # Mathematical formulation handbooks (PDF)
├── docs/                 # Project review presentations & validation reports
├── requirements.txt
└── LICENSE
```

---

## Installation

### Prerequisites
- Python 3.10+ (tested on Python 3.12)
- Optional: NVIDIA GPU with CUDA 12.x for accelerated training (CPU is fully supported for inference and smoke tests)

### Setup
```powershell
git clone https://github.com/harishsureshkumar1511-del/GPA_MGT.git
cd GPA_MGT

python -m venv .venv
.venv\Scripts\activate        # On Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

---

## Usage Guide

### 1. Run Verification & Smoke Tests
Runs the automated CI test suite (thermodynamics, physics residuals, cycle matcher, model architecture, and anti-hallucination guards):
```powershell
python scripts/run_smoke_test.py
```
*(Note: Tests that depend on large generated synthetic datasets or `.pt` checkpoints are automatically skipped if `data/synthetic/` is not yet generated.)*

### 2. Generate Synthetic Datasets
Generate LHS-sampled thermodynamic cohorts for training and testing:
```powershell
python -m src.data_generator.generate_dataset
```
For multi-engine Meta-PINN cohorts (Capstone C30/C65/C200):
```powershell
python -m src.data_generator.generate_meta_cohorts
```

### 3. Train the PINN Model
Train using AdamW pretraining + L-BFGS fine-tuning with `config/model_config.yaml`:
```powershell
python -m src.training.trainer
```

### 4. Evaluate & Benchmark (PINN vs. MLP)
Run benchmark evaluation, decoupling analysis, and 3-sigma Monte Carlo uncertainty quantification:
```powershell
python -m src.evaluation.bench_eval
python -m src.evaluation.monte_carlo_3sigma
```

### 5. Export to ONNX
Export trained PyTorch weights to ONNX for edge/production inference:
```powershell
python -m src.export.export_onnx
```

### 6. Launch Local Diagnostic UI
Start the interactive web-based diagnostic dashboard:
```powershell
python scripts/run_local_ui.py
```

---

## Validation & Artifacts
Pre-computed validation results are included in `artifacts/`:
- `artifacts/bench_eval_report.csv` — PINN vs. MLP accuracy & alarm status across healthy (`FI_0`) and fouled (`FI_1`–`FI_5`) regimes
- `artifacts/monte_carlo_3sigma_report.md` — 3-sigma sensor noise robustness analysis
- `artifacts/ac04_decoupling_report.md` — Fault decoupling performance
- `artifacts/models/*.onnx` — Pre-exported ONNX models for MGT, Capstone C200, and Turbec T100

---

## License
This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
