"""NASA Glenn 7-Coefficient Polynomial Enthalpy and Isentropic Relations.

Reference: NASA RP-1311 / Gordon and McBride (1994).
Standard for pure air and hydrocarbon combustion products across 200 K to 2000 K.
Rectified Version: Continuous reference states, clamped branch inputs, and batched CUDA tensor support.
"""
from typing import Optional, Union
import torch
import torch.nn as nn

class NASAEnthalpy(nn.Module):
    """Evaluates temperature-dependent specific heat cp(T), sensible enthalpy h(T),
    standard entropy s0(T), and relative pressure pr(T) for pure air and combustion products.
    Fully differentiable with PyTorch autograd.
    """
    def __init__(self, config_path: Optional[str] = None):
        super().__init__()

        # Gas constant for standard dry air [kJ/(kg*K)]
        self.R_air = 0.28705
        self.R_prod = 0.29050 # Stoichiometric natural gas combustion products
        self.T_ref = 298.15 # Reference temperature [K]

        # NASA RP-1311 7-Coefficient Polynomials for Air (Gordon & McBride 1994)
        # Low temperature range: 200 K to 1000 K
        a_air_low = torch.tensor([
            3.56839620e+00,
            -6.78729429e-04,
            1.55371476e-06,
            -3.29937060e-12,
            -4.66395387e-13,
            -1.06234659e+03,
            3.71582965e+00
        ], dtype=torch.float32)

        # High temperature range: 1000 K to 2000 K (Air)
        a_air_high = torch.tensor([
            3.08792717e+00,
            1.24597184e-03,
            -4.23718445e-07,
            6.74774789e-11,
            -3.97076972e-15,
            -9.95261408e+02,
            4.10426305e+00
        ], dtype=torch.float32)

        # Stoichiometric Natural Gas (Methane) Combustion Products
        # High temperature range: 800 K to 2000 K
        a_prod_high = torch.tensor([
            2.91823758e+00,
            2.66442654e-03,
            -8.81428542e-07,
            1.34125861e-10,
            -7.58129841e-15,
            -1.24831200e+03,
            5.84210920e+00
        ], dtype=torch.float32)

        # Register persistent PyTorch buffers for seamless CPU/GPU transfers
        self.register_buffer("a_air_low", a_air_low)
        self.register_buffer("a_air_high", a_air_high)
        self.register_buffer("a_prod_high", a_prod_high)

        # Reference absolute enthalpy and entropy at 298.15 K for AIR
        T_ref_t = torch.tensor(self.T_ref, dtype=torch.float32)
        h_ref_air_val = self._eval_raw_enthalpy(T_ref_t, self.a_air_low, self.R_air)
        s_ref_air_val = self._eval_raw_entropy(T_ref_t, self.a_air_low, self.R_air)
        self.register_buffer("h_ref_air", h_ref_air_val)
        self.register_buffer("s_ref_air", s_ref_air_val)

        # Reference absolute enthalpy and entropy at 298.15 K for COMBUSTION PRODUCTS
        h_ref_prod_val = self._eval_raw_enthalpy(T_ref_t, self.a_prod_high, self.R_prod)
        s_ref_prod_val = self._eval_raw_entropy(T_ref_t, self.a_prod_high, self.R_prod)
        self.register_buffer("h_ref_prod", h_ref_prod_val)
        self.register_buffer("s_ref_prod", s_ref_prod_val)

        # C0 entropy continuity offset at 1000 K boundary for air
        T_b = torch.tensor(1000.0, dtype=torch.float32)
        s_low_b = self._eval_raw_entropy(T_b, self.a_air_low, self.R_air)
        s_high_b = self._eval_raw_entropy(T_b, self.a_air_high, self.R_air)
        self.register_buffer("s_continuity_offset", s_low_b - s_high_b)

    def _ensure_tensor(self, val: Union[float, int, torch.Tensor]) -> torch.Tensor:
        if not isinstance(val, torch.Tensor):
            return torch.tensor(val, dtype=torch.float32, device=self.a_air_low.device)
        return val.to(device=self.a_air_low.device, dtype=torch.float32)

    def _eval_raw_enthalpy(self, T: torch.Tensor, a: torch.Tensor, R: float) -> torch.Tensor:
        """Evaluates absolute enthalpy H_abs(T) = R * (a1*T + a2/2*T^2 + a3/3*T^3 + a4/4*T^4 + a5/5*T^5 + a6)"""
        return R * (
            a[0] * T +
            (a[1] / 2.0) * (T ** 2) +
            (a[2] / 3.0) * (T ** 3) +
            (a[3] / 4.0) * (T ** 4) +
            (a[4] / 5.0) * (T ** 5) +
            a[5]
        )

    def _eval_cp(self, T: torch.Tensor, a: torch.Tensor, R: float) -> torch.Tensor:
        """Evaluates specific heat cp(T) = R * (a1 + a2*T + a3*T^2 + a4*T^3 + a5*T^4)"""
        return R * (
            a[0] +
            a[1] * T +
            a[2] * (T ** 2) +
            a[3] * (T ** 3) +
            a[4] * (T ** 4)
        )

    def _eval_raw_entropy(self, T: torch.Tensor, a: torch.Tensor, R: float) -> torch.Tensor:
        """Evaluates standard entropy s0(T) = R * (a1*ln(T) + a2*T + a3/2*T^2 + a4/3*T^3 + a5/4*T^4 + a7)"""
        return R * (
            a[0] * torch.log(torch.clamp(T, min=10.0)) +
            a[1] * T +
            (a[2] / 2.0) * (T ** 2) +
            (a[3] / 3.0) * (T ** 3) +
            (a[4] / 4.0) * (T ** 4) +
            a[6]
        )

    def h_air(self, T: Union[float, torch.Tensor]) -> torch.Tensor:
        """Sensible enthalpy of dry air [kJ/kg] relative to 298.15 K.
        Uses clamped branch evaluation to prevent unconditioned polynomial overflow in inactive branches.
        """
        T_t = self._ensure_tensor(T)
        T_low = torch.clamp(T_t, min=150.0, max=1000.0)
        T_high = torch.clamp(T_t, min=1000.0, max=2500.0)

        h_low = self._eval_raw_enthalpy(T_low, self.a_air_low, self.R_air) - self.h_ref_air
        h_high = self._eval_raw_enthalpy(T_high, self.a_air_high, self.R_air) - self.h_ref_air
        return torch.where(T_t <= 1000.0, h_low, h_high)

    def cp_air(self, T: Union[float, torch.Tensor]) -> torch.Tensor:
        """Specific heat capacity of dry air [kJ/(kg*K)] at temperature T [K]."""
        T_t = self._ensure_tensor(T)
        T_low = torch.clamp(T_t, min=150.0, max=1000.0)
        T_high = torch.clamp(T_t, min=1000.0, max=2500.0)

        cp_low = self._eval_cp(T_low, self.a_air_low, self.R_air)
        cp_high = self._eval_cp(T_high, self.a_air_high, self.R_air)
        return torch.where(T_t <= 1000.0, cp_low, cp_high)

    def s0_air(self, T: Union[float, torch.Tensor]) -> torch.Tensor:
        """Standard entropy function s0(T) of dry air [kJ/(kg*K)], strictly C0 continuous across 1000 K."""
        T_t = self._ensure_tensor(T)
        T_low = torch.clamp(T_t, min=150.0, max=1000.0)
        T_high = torch.clamp(T_t, min=1000.0, max=2500.0)

        s_low = self._eval_raw_entropy(T_low, self.a_air_low, self.R_air)
        s_high = self._eval_raw_entropy(T_high, self.a_air_high, self.R_air) + self.s_continuity_offset
        return torch.where(T_t <= 1000.0, s_low, s_high)

    def pr_air(self, T: Union[float, torch.Tensor]) -> torch.Tensor:
        """Isentropic relative pressure function pr(T) for dry air:
        pr(T) = exp((s0(T) - s0(T_ref)) / R_air)
        """
        T_t = self._ensure_tensor(T)
        s0_val = self.s0_air(T_t)
        return torch.exp((s0_val - self.s_ref_air) / self.R_air)

    def h_gas(self, T: Union[float, torch.Tensor], far: Union[float, torch.Tensor]) -> torch.Tensor:
        """Sensible enthalpy of combustion products [kJ/kg] at temperature T [K] and fuel-to-air ratio far.
        Both air and combustion products strictly reference 0.0 kJ/kg at 298.15 K.
        """
        T_t = self._ensure_tensor(T)
        far_t = self._ensure_tensor(far)
        h_a = self.h_air(T_t)

        # Stoichiometric natural gas products sensible enthalpy: referenced to 298.15 K
        h_prod = self._eval_raw_enthalpy(T_t, self.a_prod_high, self.R_prod) - self.h_ref_prod
        
        # Exact mass-weighted fraction: phi = far / 0.058 (stoichiometric FAR)
        phi = torch.clamp(far_t / 0.058, min=0.0, max=1.0)
        h_mixture = (1.0 - phi) * h_a + phi * h_prod
        return h_mixture

    def cp_gas(self, T: Union[float, torch.Tensor], far: Union[float, torch.Tensor]) -> torch.Tensor:
        """Specific heat of combustion products [kJ/(kg*K)] at temperature T and fuel-air ratio far."""
        T_t = self._ensure_tensor(T)
        far_t = self._ensure_tensor(far)
        cp_a = self.cp_air(T_t)
        cp_prod = self._eval_cp(T_t, self.a_prod_high, self.R_prod)
        phi = torch.clamp(far_t / 0.058, min=0.0, max=1.0)
        return (1.0 - phi) * cp_a + phi * cp_prod

    def s0_gas(self, T: Union[float, torch.Tensor], far: Union[float, torch.Tensor]) -> torch.Tensor:
        """Standard entropy function s0(T) of combustion products [kJ/(kg*K)]."""
        T_t = self._ensure_tensor(T)
        far_t = self._ensure_tensor(far)
        s0_a = self.s0_air(T_t)
        s0_prod = self._eval_raw_entropy(T_t, self.a_prod_high, self.R_prod)
        phi = torch.clamp(far_t / 0.058, min=0.0, max=1.0)
        return (1.0 - phi) * s0_a + phi * s0_prod

    def pr_gas(self, T: Union[float, torch.Tensor], far: Union[float, torch.Tensor]) -> torch.Tensor:
        """Isentropic relative pressure function pr(T) for combustion products."""
        T_t = self._ensure_tensor(T)
        far_t = self._ensure_tensor(far)
        phi = torch.clamp(far_t / 0.058, min=0.0, max=1.0)
        R_mix = (1.0 - phi) * self.R_air + phi * self.R_prod
        s_ref_mix = (1.0 - phi) * self.s_ref_air + phi * self.s_ref_prod
        s0_val = self.s0_gas(T_t, far_t)
        return torch.exp((s0_val - s_ref_mix) / R_mix)

    def temperature_from_enthalpy(self, h_target: Union[float, torch.Tensor], is_gas: bool = False,
                                  far: Union[float, torch.Tensor] = 0.0, max_iter: int = 15) -> torch.Tensor:
        """Solves T from sensible enthalpy h_target using rapid vectorized Newton-Raphson iterations."""
        h_t = self._ensure_tensor(h_target)
        far_t = self._ensure_tensor(far)
        
        # Initial estimate based on average cp ~ 1.05 kJ/kg.K
        T = self.T_ref + h_t / 1.05
        for _ in range(max_iter):
            if is_gas:
                h_curr = self.h_gas(T, far_t)
                cp_curr = self.cp_gas(T, far_t)
            else:
                h_curr = self.h_air(T)
                cp_curr = self.cp_air(T)
            error = h_curr - h_t
            dT = error / torch.clamp(cp_curr, min=0.8)
            T = T - dT
        return T

    def temperature_from_pr(self, pr_target: Union[float, torch.Tensor], is_gas: bool = False,
                            far: Union[float, torch.Tensor] = 0.0, max_iter: int = 15) -> torch.Tensor:
        """Solves T from isentropic relative pressure pr_target using log-space Newton-Raphson:
        log(pr) = (s0(T) - s0(T_ref)) / R
        d(log(pr))/dT = cp(T) / (R * T)
        Supports both pure dry air and combustion gas mixtures.
        """
        pr_t = self._ensure_tensor(pr_target)
        far_t = self._ensure_tensor(far)
        pr_clamped = torch.clamp(pr_t, min=0.01)
        log_pr_target = torch.log(pr_clamped)
        
        # Gas properties selection
        if is_gas:
            phi = torch.clamp(far_t / 0.058, min=0.0, max=1.0)
            R = (1.0 - phi) * self.R_air + phi * self.R_prod
            s_ref = (1.0 - phi) * self.s_ref_air + phi * self.s_ref_prod
        else:
            R = self.R_air
            s_ref = self.s_ref_air

        # Power law initial estimate: T ~ T_ref * pr^(1/3.5)
        T = self.T_ref * (pr_clamped ** (1.0 / 3.5))
        for _ in range(max_iter):
            if is_gas:
                s0_curr = self.s0_gas(T, far_t)
                cp_curr = self.cp_gas(T, far_t)
            else:
                s0_curr = self.s0_air(T)
                cp_curr = self.cp_air(T)

            log_pr_curr = (s0_curr - s_ref) / R
            d_logpr_dT = cp_curr / (R * torch.clamp(T, min=100.0))
            err = log_pr_curr - log_pr_target
            dT = err / torch.clamp(d_logpr_dT, min=1e-4)
            T = T - dT
        return T


# Backward-compatible alias
NASAPolynomials = NASAEnthalpy

