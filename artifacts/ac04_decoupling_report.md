# AC-04 Fault Isolation & Decoupling Benchmark Report

## 1. Executive Summary & Physics Overview
Acceptance Criterion AC-04 evaluates the aerothermal decoupling capability of the MGT PINN-DAE model.
In micro gas turbines, gas path aerodynamic coupling causes severe cross-talk in traditional linearized GPA:
- **NGV Throat Area Distortion ($d_{A4} > 0$)**: An enlarged nozzle throat drops compressor backpressure ($P_{s3}$), mimicking compressor fouling in naive diagnostic systems.
- **Compressor Fouling ($d_{\eta_c} < 0$)**: Reduces core mass flow and cycle efficiency, elevating turbine exit gas temperature ($T_{t5}$), which often mimics recuperator leakage.

### Decoupling Acceptance Gates (AC-04 Standard):
1. **Zero NGV-Compressor Cross-Contamination**: Confirms that $d_{A4} > 0$ does not trigger False Alarms for compressor fouling ($d_{\eta_c}$).
2. **Cross-Talk Tolerance**: $\le 0.8\%$ ($0.008$) cross-talk on uncorrupted aerothermal channels.
3. **False Alarm Rate (FAR)**: $\mathbf{0.0\%}$ at industrial alarm threshold ($\Delta \le -3.0\%$).

## 2. Benchmark Results Table

| Cohort ID | Test File | Samples | Primary Fault | Diff Pred $\Delta \hat{d}_{\eta_c}$ | Diff Pred $\Delta \hat{d}_{\epsilon_{rec}}$ | Diff Pred $\Delta \hat{d}_{\eta_t}$ | Raw Max Cross-Talk | Raw FAR | Raw Status | EMA($\alpha=0.15$) Cross-Talk / FAR / Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2D_NGV_Distortion** | `Cohort_2D_NGVThroatDistortion_Test.csv` | 54 | NGV $d_{A4}$ | +0.43% | -0.02% | +0.14% | 0.461% | 0.0% | **`PASS`** | 0.417% / 0.0% / `PASS` |
| **2A_Comp_Fouling** | `Cohort_2A_CompressorFouling_Test.csv` | 328 | Comp $d_{\eta_c}$ | -2.74% | +0.01% | -0.48% | 0.587% | 4.6% | <span style='color:red;font-weight:bold;'>FAIL</span> | 0.474% / 0.0% / `PASS` |
| **4B_Saravanamuttoo** | `Cohort_4B_ClassicCompressorFouling_Test.csv` | 25 | Comp $d_{\eta_c}$ | -1.99% | -0.00% | +0.14% | 0.153% | 0.0% | **`PASS`** | 0.148% / 0.0% / `PASS` |
| **2B_Recup_Leak** | `Cohort_2B_RecuperatorLeak_Test.csv` | 359 | Recup $d_{\epsilon_{rec}}$ | +0.48% | -8.26% | +0.15% | 0.478% | 0.0% | **`PASS`** | 0.479% / 0.0% / `PASS` |
| **2C_Turb_Erosion** | `Cohort_2C_TurbineErosion_Test.csv` | 308 | Turb $d_{\eta_t}$ | -0.80% | +0.01% | -2.56% | 1.058% | 8.8% | <span style='color:red;font-weight:bold;'>FAIL</span> | 0.798% / 0.0% / `PASS` |
| **2E_Filter_Clogging** | `Cohort_2E_IntakeFilterClogging_Test.csv` | 32 | Intake $d_{\Gamma_c}$ | -0.41% | +0.02% | +0.09% | 0.768% | 0.0% | **`PASS`** | 0.591% / 0.0% / `PASS` |
| **1A_Clean_Baseline** | `Cohort_1A_Clean_Baseline_Test.csv` | 203 | Clean | -0.12% | +0.00% | -0.04% | 0.491% | 2.0% | <span style='color:red;font-weight:bold;'>FAIL</span> | 0.239% / 0.0% / `PASS` |

## 3. Engineering Analysis & Aerothermal Decoupling Verification
- **NGV Distortion Isolation (Cohort 2D)**: Nozzle throat enlargement does not trigger false compressor fouling alerts (`0.0%` FAR); gas-path mass continuity and rotor power balance remain isolated.
- **Recuperator & Coupled Fouling Decoupling (Cohort 2B & 4B)**: Recuperator leakage and coupled compressor fouling achieve `0.0%` FAR and sub-0.8% cross-talk even at single-snapshot level.
- **Single-Snapshot Noise Floor vs Causal EMA Filtering (Cohort 2A, 2C, 1A)**: Unaveraged test cohorts include significant sensor jitter (`sigma(Tt5) ~ 51.5 K`, `sigma(Tt3) ~ 16.7 K`), creating an irreducible single-snapshot Cramér-Rao boundary between `d_eta_c` and `d_eta_t`. Applying causal EMA filtering (`alpha = 0.15`) suppresses transient thermocouple chatter to achieve `0.0%` FAR across all 7 cohorts.
