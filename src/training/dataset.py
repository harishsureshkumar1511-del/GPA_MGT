"""PyTorch Dataset with Non-Dimensional GPA Scaling and Physics Metadata.

Standardizes sensor telemetry for neural network training while preserving
raw dimensional channels for thermodynamic DAE physics loss evaluation.
"""
from typing import Dict, List, Optional, Tuple, Union
import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from src.physics.engine_profile import EngineProfile


class MGTPINNDataset(Dataset):
    """Prepares non-dimensionalized gas path observable vectors and ground truth degradation."""
    
    # Standard observable sensor column names in dataset
    OBS_COLS = [
        "Meas_Pt1", "Meas_Tt1", "Meas_N", "Meas_Ps3",
        "Meas_Tt3", "Meas_Tt5", "Meas_Wf", "Meas_Tt6", "Meas_Pelec"
    ]
    
    # Ground truth latent states to reconstruct
    LATENT_COLS = ["Truth_Tt4", "Truth_Pt4", "Truth_W_air"]
    
    # Ground truth component degradation
    HEALTH_COLS = ["d_eta_c", "d_Gamma_c", "d_eta_t", "d_eps_rec"]

    # Default GPA reference scaling factors (MTT EnerTwin 3 kWe nominal reference state)
    GPA_REF = {
        "Pt": 1.01325,    # bar
        "Ps": 1.01325,    # bar
        "Tt": 288.15,     # K
        "N": 240000.0,    # RPM
        "Wf": 0.00055,    # kg/s
        "Pelec": 3.0,     # kW
        "Tt4": 1330.0,    # K
        "Pt4": 2.85,      # bar
        "W_air": 0.0535   # kg/s
    }

    def __init__(
        self,
        csv_path: str,
        engine_profile: Optional[Union[EngineProfile, str]] = None,
        is_train: bool = True,
        gpa_normalize: bool = True,
        stats: Optional[Dict[str, np.ndarray]] = None,
        use_clean_physics: bool = False
    ):
        super().__init__()
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Dataset CSV not found at: {csv_path}")

        self.df = pd.read_csv(csv_path)
        if "Converged" in self.df.columns:
            # Filter only physically converged cycle solver solutions
            self.df = self.df[self.df["Converged"] == True].reset_index(drop=True)

        self.is_train = is_train
        self.gpa_normalize = gpa_normalize
        self.use_clean_physics = use_clean_physics

        # Resolve or auto-detect engine profile
        if engine_profile is not None:
            self.engine_profile = EngineProfile.get_profile(engine_profile) if isinstance(engine_profile, str) else engine_profile
        else:
            # Auto-detect Turbec T100 if Pelec or flow indicates 100 kWe class
            pelec_col = "Meas_Pelec" if "Meas_Pelec" in self.df.columns else ("Truth_Pelec" if "Truth_Pelec" in self.df.columns else None)
            if pelec_col is not None and len(self.df) > 0 and self.df[pelec_col].mean() > 20.0:
                self.engine_profile = EngineProfile.get_profile("turbec_t100")
            else:
                self.engine_profile = EngineProfile.get_profile("mtt_enertwin")

        self.GPA_REF = self.engine_profile.reference_scales
        self.scale_vector = self.engine_profile.get_obs_scale_vector()

        # Extract raw physical numpy matrices (network input ALWAYS uses noisy Meas_* observables)
        self.raw_z = self._extract_observables()
        self.phys_z = self._extract_truth_observables() if self.use_clean_physics else self.raw_z
        self.raw_latent = self._extract_latent()
        self.raw_health = self._extract_health()

        # Compute or apply normalization statistics
        if stats is not None:
            self.mean_z = stats["mean_z"]
            self.std_z = stats["std_z"]
        else:
            self.mean_z = np.mean(self.raw_z, axis=0)
            self.std_z = np.std(self.raw_z, axis=0)
            # Prevent zero variance on static channels
            self.std_z[self.std_z < 1e-6] = 1.0

        if self.gpa_normalize:
            # Dimensionless Gas Path Analysis scaling: z / z_ref
            self.norm_z = (self.raw_z / self.scale_vector).astype(np.float32)
        else:
            # Standard z-score normalization
            self.norm_z = ((self.raw_z - self.mean_z) / self.std_z).astype(np.float32)

    def _extract_observables(self) -> np.ndarray:
        data = []
        for col in self.OBS_COLS:
            if col in self.df.columns:
                data.append(self.df[col].to_numpy(dtype=np.float32))
            else:
                # Fallback to truth or nominal if sensor column omitted
                fallback = col.replace("Meas_", "Truth_")
                if fallback in self.df.columns:
                    data.append(self.df[fallback].to_numpy(dtype=np.float32))
                else:
                    data.append(np.zeros(len(self.df), dtype=np.float32))
        return np.column_stack(data)

    def _extract_truth_observables(self) -> np.ndarray:
        """Extracts noise-free Truth_* observables for physics residual enforcement when available."""
        data = []
        for idx, col in enumerate(self.OBS_COLS):
            truth_col = col.replace("Meas_", "Truth_")
            if truth_col in self.df.columns:
                data.append(self.df[truth_col].to_numpy(dtype=np.float32))
            else:
                data.append(self.raw_z[:, idx])
        return np.column_stack(data)

    def _extract_latent(self) -> np.ndarray:
        data = []
        for col in self.LATENT_COLS:
            if col in self.df.columns:
                data.append(self.df[col].to_numpy(dtype=np.float32))
            else:
                data.append(np.zeros(len(self.df), dtype=np.float32))
        return np.column_stack(data)

    def _extract_health(self) -> np.ndarray:
        data = []
        for col in self.HEALTH_COLS:
            if col in self.df.columns:
                data.append(self.df[col].to_numpy(dtype=np.float32))
            else:
                data.append(np.zeros(len(self.df), dtype=np.float32))
        return np.column_stack(data)

    def get_normalization_stats(self) -> Dict[str, np.ndarray]:
        return {"mean_z": self.mean_z, "std_z": self.std_z}

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "z_norm": torch.from_numpy(self.norm_z[idx]),
            "z_phys": torch.from_numpy(self.phys_z[idx]),
            "latent_true": torch.from_numpy(self.raw_latent[idx]),
            "health_true": torch.from_numpy(self.raw_health[idx]),
        }
