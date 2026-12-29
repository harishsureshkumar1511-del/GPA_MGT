# Taskflow Specification: MGT PINN-DAE Health Diagnostics Engine

**System:** Micro Gas Turbine Physics-Informed Neural Network (Differential-Algebraic Equations)  
**Target Benchmarks:** MTT EnerTwin (3 kWe), Turbec T100 (100 kWe)  
**Workstation Base:** `C:\Users\Admin\Projects\mgt_pinn_taskflow\`  
**Execution Paradigm:** Multi-Model Orchestrated Pipeline (Antigravity Coordinator + Codex Builder + OpenCode/Ollama Verifier)  
**Strict Rule:** No feature code until stage gates pass and explicit user confirmation is received.

---

## 1. Project Directory Matrix

```
C:\Users\Admin\Projects\mgt_pinn_taskflow\
├── TASKFLOW.md                   # Complete stage-by-stage task execution blueprint
├── requirements.txt              # Pinned Python package environment
├── config\
│   ├── thermo_config.yaml        # NASA Glenn 7-coeff polynomials, gas constants, component baselines
│   ├── model_config.yaml         # Dual-Head topology, activation functions, annealing hyperparams
│   └── sampling_config.yaml      # Latin Hypercube bounds for Tamb, Pamb, N, and fault spectrum
├── data\
│   ├── raw\                      # Experimental test bench telemetry (MTT EnerTwin, Turbec T100)
│   ├── synthetic\                # Target directory for 25k-row 0D non-linear cycle datasets
│   └── processed\                # Scalers, GPA non-dimensional transforms, PyTorch tensors
├── src\
│   ├── __init__.py
│   ├── thermodynamics\          # Aerothermal calculation routines
│   │   ├── __init__.py
│   │   ├── nasa_polynomials.py   # Variable enthalpy h(T), cp(T), s0(T), pr(T)
│   │   └── station_states.py     # SAE ARP 755A stations & dynamic head (Ps3 -> Pt3)
│   ├── data_generator\           # Synthetic dataset synthesis
│   │   ├── __init__.py
│   │   ├── lhs_sampler.py        # Latin Hypercube Sampling across operational envelope
│   │   ├── cycle_matcher.py      # Non-linear Newton-Raphson 0D matching solver
│   │   └── generate_dataset.py   # CLI entrypoint for train/val CSV export
│   ├── models\                   # PyTorch neural architectures
│   │   ├── __init__.py
│   │   ├── trunk.py              # Shared 4x128 Dense + LayerNorm + SiLU representation
│   │   ├── heads.py              # Dual Heads: Latent States & Health Degradation
│   │   └── pinn_dae.py           # Master DualHeadMGT_PINN module
│   ├── physics\                  # DAE loss engine & dynamic gradient balancing
│   │   ├── __init__.py
│   │   ├── residuals.py          # R_comp, R_recup, R_comb_turb, R_shaft, L_bounds
│   │   └── annealing.py          # Gradient-Normalized Learning Rate Annealing
│   ├── training\                 # Training execution pipelines
│   │   ├── __init__.py
│   │   ├── dataset.py            # GPA-normalized PyTorch Dataset & DataLoader
│   │   └── trainer.py            # Two-stage optimizer (AdamW + L-BFGS)
│   ├── evaluation\               # Benchmark verification
│   │   ├── __init__.py
│   │   ├── metrics.py            # Mass closure, shaft power error, fault MAPE
│   │   └── bench_eval.py         # Real telemetry validation on MTT & Turbec datasets
│   └── export\                   # Deployment artifacts
│       ├── __init__.py
│       └── pinnstudio_exporter.py# Export to desktop PINNStudio JSON format
├── tests\                        # Unit & thermodynamic contract test harness
│   ├── test_thermo.py
│   ├── test_residuals.py
│   └── test_models.py
└── artifacts\                    # Generated checkpoints, logs, and plots
    ├── checkpoints\
    └── logs\
```

---

## 2. Multi-Stage Pipeline & Model Allocation Matrix

| Phase | Task Description | Primary Agent Lane | Model / Engine | Effort Tier | Fallback Agent | Acceptance Gate |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **01** | Thermodynamic Engine & Station Models | `builder` | Codex (`0.167`) | `high` | `opencode` (Qwen 2.5) | NASA enthalpy matches Gordon-McBride within $0.05\%$ |
| **02** | 0D Newton-Raphson Synthetic Dataset Generator | `builder` | Codex (`0.167`) | `xhigh` | `opencode` (DeepSeek-R1) | 25k samples generated, mass residual $< 10^{-6}$ |
| **03** | Dual-Head PINN-DAE Architecture & DAE Loss | `builder` | Codex (`0.167`) | `xhigh` | `agy` (Gemini) | Backprop gradients non-zero for both heads |
| **04** | GPU Training Pipeline & LR Annealing | `builder` | `agy` (Gemini) | `high` | `opencode` (Local GPU) | Loss convergence: Data MAPE $< 2.0\%$, Physics $< 10^{-3}$ |
| **05** | Experimental Bench Validation & Export | `code-reviewer` | `opencode` (Qwen 2.5) | `medium` | `agy` (Gemini) | AC-01 through AC-05 verified; PINNStudio JSON valid |

---

## 3. Strict Acceptance Criteria (AC-01 through AC-05)

- **AC-01 [Mass Continuity Closure]:** $\left\| \dot{m}_{in} + \dot{m}_f - \dot{m}_{out} \right\| / \dot{m}_{in} < 10^{-3}$ across all predicted operating points.
- **AC-02 [Shaft Power Closure]:** $|P_{turb}\eta_{mech} - (P_{comp} + P_{elec}/\eta_{gen} + P_{loss})| < 15\text{ W}$.
- **AC-03 [Latent TIT Estimation]:** Predicted latent $T_{t4}$ error $< 8.0\text{ K}$ against simulated ground truth.
- **AC-04 [Dirty Engine Fault Isolation]:** Accurately distinguish MTT Engine 12 fouled compressor ($\eta_c = 68\%$) from recuperator fouling/leakage with zero cross-contamination.
- **AC-05 [Inference Latency]:** Batch size 1 forward inference time $< 5.0\text{ ms}$ on local NVIDIA RTX 3060.
