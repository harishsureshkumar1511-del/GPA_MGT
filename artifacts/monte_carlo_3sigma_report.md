# MGT PINN-DAE — Monte Carlo Fleet-Scale 3σ Confidence Analysis

## 1. Purpose
Establishes statistical fault-detection thresholds by computing μ ± 3σ bounds
across each sensor channel per fault cohort. Channels where the fault cohort mean
deviates by more than **1σ_baseline** from the clean baseline are marked as
detectable diagnostic signals.

## 2. Cohorts Analysed
| Code | Description | n |
|------|-------------|---|
| 1A_Clean | Cohort_1A_Clean_Baseline_Train.csv | 16 channels |
| 2A_CompFouling | Cohort_2A_CompressorFouling_Train.csv | 16 channels |
| 2B_RecupLeak | Cohort_2B_RecuperatorLeak_Train.csv | 16 channels |
| 2C_TurbErosion | Cohort_2C_TurbineErosion_Train.csv | 16 channels |

## 3. Per-Cohort 3σ Bounds

### 1A_Clean
| Channel | Mean | Std | 3σ Lo | 3σ Hi | Outlier% |
|---------|------|-----|-------|-------|---------|
| Pt1 | 0.98943 | 0.02183 | 0.92395 | 1.05491 | 0.00% |
| Tt1 | 287.02655 | 7.42167 | 264.76155 | 309.29156 | 0.00% |
| N | 214578.45216 | 14414.14804 | 171336.00805 | 257820.89627 | 0.00% |
| Ps3 | 2.36354 | 0.22745 | 1.68118 | 3.04590 | 0.00% |
| Tt3 | 403.52351 | 13.97723 | 361.59183 | 445.45519 | 0.09% |
| Tt5 | 1166.06619 | 41.24897 | 1042.31929 | 1289.81309 | 0.09% |
| Wf | 0.00043 | 0.00005 | 0.00028 | 0.00058 | 0.00% |
| Tt6 | 542.65489 | 15.49835 | 496.15984 | 589.14994 | 0.18% |
| Pelec | 1.98967 | 0.59819 | 0.19511 | 3.78423 | 0.00% |

### 2A_CompFouling
| Channel | Mean | Std | 3σ Lo | 3σ Hi | Outlier% |
|---------|------|-----|-------|-------|---------|
| Pt1 | 0.99309 | 0.02229 | 0.92623 | 1.05996 | 0.00% |
| Tt1 | 282.50407 | 6.58913 | 262.73669 | 302.27145 | 0.31% |
| N | 213239.01750 | 15211.08770 | 167605.75441 | 258872.28059 | 0.00% |
| Ps3 | 2.34328 | 0.25519 | 1.57770 | 3.10886 | 0.00% |
| Tt3 | 398.95808 | 13.58072 | 358.21592 | 439.70024 | 0.08% |
| Tt5 | 1160.28372 | 45.94970 | 1022.43462 | 1298.13282 | 0.31% |
| Wf | 0.00038 | 0.00006 | 0.00021 | 0.00055 | 0.00% |
| Tt6 | 512.71183 | 14.94007 | 467.89161 | 557.53206 | 0.15% |
| Pelec | 1.44874 | 0.49078 | -0.02361 | 2.92109 | 0.15% |

### 2B_RecupLeak
| Channel | Mean | Std | 3σ Lo | 3σ Hi | Outlier% |
|---------|------|-----|-------|-------|---------|
| Pt1 | 0.99243 | 0.02240 | 0.92522 | 1.05964 | 0.00% |
| Tt1 | 283.92103 | 6.88139 | 263.27685 | 304.56522 | 0.21% |
| N | 212899.06241 | 15245.88541 | 167161.40619 | 258636.71864 | 0.00% |
| Ps3 | 2.29897 | 0.24922 | 1.55129 | 3.04664 | 0.00% |
| Tt3 | 391.97499 | 12.58717 | 354.21348 | 429.73651 | 0.14% |
| Tt5 | 1151.90712 | 50.93310 | 999.10781 | 1304.70644 | 0.42% |
| Wf | 0.00044 | 0.00006 | 0.00025 | 0.00062 | 0.00% |
| Tt6 | 573.20411 | 23.28745 | 503.34175 | 643.06647 | 0.14% |
| Pelec | 1.45769 | 0.49559 | -0.02907 | 2.94446 | 0.21% |

### 2C_TurbErosion
| Channel | Mean | Std | 3σ Lo | 3σ Hi | Outlier% |
|---------|------|-----|-------|-------|---------|
| Pt1 | 0.99322 | 0.02224 | 0.92650 | 1.05995 | 0.00% |
| Tt1 | 281.67591 | 6.45402 | 262.31386 | 301.03796 | 0.32% |
| N | 213633.75288 | 15110.03401 | 168303.65086 | 258963.85490 | 0.00% |
| Ps3 | 2.37314 | 0.25702 | 1.60208 | 3.14421 | 0.00% |
| Tt3 | 393.25862 | 12.65900 | 355.28163 | 431.23560 | 0.16% |
| Tt5 | 1171.98822 | 44.94452 | 1037.15467 | 1306.82177 | 0.08% |
| Wf | 0.00038 | 0.00006 | 0.00021 | 0.00054 | 0.00% |
| Tt6 | 509.83498 | 14.51325 | 466.29522 | 553.37474 | 0.16% |
| Pelec | 1.44564 | 0.49018 | -0.02491 | 2.91618 | 0.24% |

## 4. Delta Fingerprints (vs Clean Baseline)

### 2A_CompFouling
| Channel | Δ Mean | Δ/σ_baseline | Detectable (>1σ) |
|---------|--------|--------------|-----------------|
| Pt1 | 0.003658 | 0.168 | ❌ NO |
| Tt1 | -4.522485 | -0.609 | ❌ NO |
| N | -1339.434661 | -0.093 | ❌ NO |
| Ps3 | -0.020266 | -0.089 | ❌ NO |
| Tt3 | -4.565432 | -0.327 | ❌ NO |
| Tt5 | -5.782470 | -0.140 | ❌ NO |
| Wf | -0.000051 | -1.025 | ✅ YES |
| Tt6 | -29.943061 | -1.932 | ✅ YES |
| Pelec | -0.540931 | -0.904 | ❌ NO |

### 2B_RecupLeak
| Channel | Δ Mean | Δ/σ_baseline | Detectable (>1σ) |
|---------|--------|--------------|-----------------|
| Pt1 | 0.002994 | 0.137 | ❌ NO |
| Tt1 | -3.105519 | -0.418 | ❌ NO |
| N | -1679.389747 | -0.117 | ❌ NO |
| Ps3 | -0.064575 | -0.284 | ❌ NO |
| Tt3 | -11.548517 | -0.826 | ❌ NO |
| Tt5 | -14.159072 | -0.343 | ❌ NO |
| Wf | 0.000007 | 0.150 | ❌ NO |
| Tt6 | 30.549216 | 1.971 | ✅ YES |
| Pelec | -0.531974 | -0.889 | ❌ NO |

### 2C_TurbErosion
| Channel | Δ Mean | Δ/σ_baseline | Detectable (>1σ) |
|---------|--------|--------------|-----------------|
| Pt1 | 0.003790 | 0.174 | ❌ NO |
| Tt1 | -5.350644 | -0.721 | ❌ NO |
| N | -944.699283 | -0.066 | ❌ NO |
| Ps3 | 0.009600 | 0.042 | ❌ NO |
| Tt3 | -10.264897 | -0.734 | ❌ NO |
| Tt5 | 5.922024 | 0.144 | ❌ NO |
| Wf | -0.000050 | -1.011 | ✅ YES |
| Tt6 | -32.819912 | -2.118 | ✅ YES |
| Pelec | -0.544032 | -0.909 | ❌ NO |

## 5. Interpretation Notes
- **|Δ/σ| > 3**: Strong, unambiguous diagnostic signal — fault clearly separable from baseline noise
- **|Δ/σ| 1–3**: Moderate signal — detectable under clean sensor conditions
- **|Δ/σ| < 1**: Weak signal — fault is masked by ambient variation or sensor noise

## 6. d_A4 Scope Decision
NGV throat distortion (`d_A4`) is used in the cycle solver for dataset generation
(Cohort 2D). It is **NOT** currently in the PINN health vector (4-channel output).
**Recommendation:** Keep d_A4 out of the PINN health vector for this iteration.
Rationale: d_A4 manifests primarily through Ps3 (downstream pressure rise) and Tt5
(reduced turbine exit temperature). The existing 4-channel PINN can partially detect
NGV distortion as a spurious d_eta_t signal. Expanding to 5-channel health requires
re-training with Cohort 2D labels — this is a P2 task (re-training phase).

*Report generated: 2026-11-30 by MGT PINN Autonomous Agent*