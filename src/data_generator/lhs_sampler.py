"""Latin Hypercube Space-Filling Sampler for MGT Operational & Degradation Envelopes.

Utilizes scipy.stats.qmc for stratified quasi-random sampling across ambient weather,
shaft rotational speed, electrical demand, and multi-component degradation space.
Integrates progressive fault onset ramps harvested from E:/HSK/EngineDatasetGeneratorupdated.py.
"""
from typing import Dict, Tuple, Optional
import numpy as np
from scipy.stats import qmc
import yaml
import os

class LHSSampler:
    """Generates space-filling Latin Hypercube experimental designs for MGT simulation."""
    def __init__(self, seed: int = 42):
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        # Comprehensive operational bounds covering Sea-Level, High-Altitude (up to 3,000 m / 10,000 ft),
        # and Extreme Cold Arctic/Mountain environments
        self.bounds_operational = {
            "Tamb_K": (243.15, 313.15),   # -30 C to +40 C (extreme cold mountain to hot summer)
            "Pamb_bar": (0.700, 1.040),   # 0.70 bar (3,000 m sub-atmospheric) to 1.04 bar (sea-level high)
            "N_rpm": (180000.0, 240000.0),# 75% to 100% rated shaft speed
            "Pelec_kW": (1.0, 3.2),       # Part-load to rated electrical load
        }

        # Dedicated high-altitude & extreme cold envelope bounds
        self.bounds_high_altitude_cold = {
            "Tamb_K": (243.15, 273.15),   # -30 C to 0 C (243 K - 273 K)
            "Pamb_bar": (0.700, 0.940),   # 0.70 to 0.94 bar (altitudes up to 3,000 m / 10,000 ft)
            "N_rpm": (180000.0, 240000.0),
            "Pelec_kW": (0.8, 2.5),       # De-rated electrical power capacity at altitude
        }

        # Multi-component health degradation parameter bounds
        self.bounds_degradation = {
            "d_eta_c": (-0.08, 0.00),     # Compressor aerodynamic fouling: up to -8% efficiency
            "d_Gamma_c": (-0.06, 0.00),   # Compressor flow capacity: up to -6% flow
            "d_eta_t": (-0.06, 0.00),     # Turbine blade erosion: up to -6% efficiency
            "d_A4": (0.00, 0.04),         # Turbine nozzle throat opening: up to +4% area
            "d_eps_rec": (-0.10, 0.00),   # Recuperator seal leakage/fouling: up to -10% effectiveness
        }

    def sample_operational_envelope(self, n_samples: int, high_altitude_cold: bool = False) -> np.ndarray:
        """Generates [n_samples, 4] LHS samples for [Tamb_K, Pamb_bar, N_rpm, Pelec_kW].
        
        Args:
            n_samples: Number of parameter points to sample.
            high_altitude_cold: If True, specifically targets Pamb in [0.70, 0.94] bar
                                and Tamb in [-30 C, 0 C] (243 K - 273 K).
        """
        sampler = qmc.LatinHypercube(d=4, seed=self.seed)
        sample_unit = sampler.random(n=n_samples)

        bounds = self.bounds_high_altitude_cold if high_altitude_cold else self.bounds_operational
        lower_bounds = [bounds[k][0] for k in ["Tamb_K", "Pamb_bar", "N_rpm", "Pelec_kW"]]
        upper_bounds = [bounds[k][1] for k in ["Tamb_K", "Pamb_bar", "N_rpm", "Pelec_kW"]]

        return qmc.scale(sample_unit, lower_bounds, upper_bounds)

    def sample_degradation_envelope(self, n_samples: int, healthy_fraction: float = 0.20) -> np.ndarray:
        """Generates [n_samples, 5] samples for [d_eta_c, d_Gamma_c, d_eta_t, d_A4, d_eps_rec].
        Ensures healthy_fraction (default 20%) has exactly zero degradation for baseline calibration.
        """
        n_healthy = int(n_samples * healthy_fraction)
        n_degraded = n_samples - n_healthy

        # Zero degradation for healthy baseline cohort
        healthy_matrix = np.zeros((n_healthy, 5), dtype=float)

        if n_degraded > 0:
            sampler = qmc.LatinHypercube(d=5, seed=self.seed + 1)
            unit_samples = sampler.random(n=n_degraded)
            
            lower = [self.bounds_degradation[k][0] for k in ["d_eta_c", "d_Gamma_c", "d_eta_t", "d_A4", "d_eps_rec"]]
            upper = [self.bounds_degradation[k][1] for k in ["d_eta_c", "d_Gamma_c", "d_eta_t", "d_A4", "d_eps_rec"]]
            degraded_matrix = qmc.scale(unit_samples, lower, upper)
            
            full_matrix = np.vstack([healthy_matrix, degraded_matrix])
        else:
            full_matrix = healthy_matrix

        # Shuffle rows so healthy and degraded points are uniformly distributed
        self.rng.shuffle(full_matrix)
        return full_matrix

    def sample_full_dataset_parameters(self, n_samples: int, healthy_fraction: float = 0.20, high_altitude_cold: bool = False) -> np.ndarray:
        """Returns [n_samples, 9] combined design matrix:
        Columns: [Tamb, Pamb, N, Pelec, d_eta_c, d_Gamma_c, d_eta_t, d_A4, d_eps_rec]
        """
        ops = self.sample_operational_envelope(n_samples, high_altitude_cold=high_altitude_cold)
        degs = self.sample_degradation_envelope(n_samples, healthy_fraction=healthy_fraction)
        return np.hstack([ops, degs])


class ResidualAdaptiveSampler:
    """Residual-Based Adaptive Distribution (RAD) Sampler (Wu et al., CMAME 2023).

    Concentrates training/collocation samples in high-residual off-design regions
    using the adaptive probability density:
        p(x) proportional to (eps(x)^k / E[eps(x)^k]) + c
    where eps(x) is the per-sample physics residual magnitude, k >= 0 controls
    concentration sharpness, and c >= 0 ensures non-zero coverage of low-residual regions.
    """

    def __init__(self, k: float = 1.0, c: float = 1.0, seed: int = 42):
        self.k = float(k)
        self.c = float(c)
        self.rng = np.random.default_rng(seed)

    def compute_sampling_weights(self, residuals: np.ndarray) -> np.ndarray:
        """Computes normalized RAD sampling probabilities from per-sample residual magnitudes."""
        eps = np.asarray(residuals, dtype=np.float64).reshape(-1)
        eps = np.nan_to_num(np.abs(eps), nan=0.0, posinf=0.0, neginf=0.0)
        if eps.size == 0:
            return eps

        eps_k = np.power(eps, self.k)
        mean_eps_k = float(np.mean(eps_k))
        if mean_eps_k < 1e-12:
            # Uniform fallback when all residuals are near zero
            return np.full_like(eps_k, 1.0 / eps_k.size, dtype=np.float64)

        unnorm = (eps_k / mean_eps_k) + self.c
        total = float(np.sum(unnorm))
        if total <= 0.0:
            return np.full_like(eps_k, 1.0 / eps_k.size, dtype=np.float64)
        return unnorm / total

    def sample_indices(self, residuals: np.ndarray, n_samples: Optional[int] = None) -> np.ndarray:
        """Draws sample indices according to the RAD probability distribution."""
        probs = self.compute_sampling_weights(residuals)
        n = len(probs) if n_samples is None else int(n_samples)
        return self.rng.choice(len(probs), size=n, replace=True, p=probs)
