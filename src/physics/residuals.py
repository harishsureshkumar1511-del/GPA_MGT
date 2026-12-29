"""Thermodynamic Differential-Algebraic Equation (DAE) Residual Formulations.

Enforces:
1. R_comp: Compressor isentropic enthalpy rise closure.
2. R_recup: Full dual-stream heat exchanger energy balance & effectiveness closure.
3. R_comb_turb: Combustor-turbine coupled expansion closure (eliminating T4 thermocouple).
4. R_shaft: Single-shaft rotor dynamic power equilibrium.
5. L_bounds: Thermodynamic 2nd Law component inequality constraints.
"""
from typing import Dict, Optional, Tuple, Union, Any
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.thermodynamics.nasa_polynomials import NASAPolynomials
from src.physics.engine_profile import EngineProfile


class AerothermalResidualEngine(nn.Module):
    """Vectorized PyTorch implementation of MGT aerothermal DAE physics residuals.
    
    Parameterized for arbitrary micro gas turbine classes (e.g. MTT EnerTwin 3 kWe,
    Turbec T100 100 kWe) via EngineProfile abstraction.
    """
    
    def __init__(
        self,
        thermo: Optional[NASAPolynomials] = None,
        engine_profile: Optional[Union[EngineProfile, str]] = None
    ):
        super().__init__()
        self.thermo = thermo if thermo is not None else NASAPolynomials()

        # Resolve engine profile (defaults to MTT EnerTwin 3 kWe if None)
        if engine_profile is None:
            profile = EngineProfile.get_profile("mtt_enertwin")
        elif isinstance(engine_profile, str):
            profile = EngineProfile.get_profile(engine_profile)
        else:
            profile = engine_profile
        
        self.profile = profile

        # Base Design Efficiencies
        self.register_buffer("eta_c_base", torch.tensor(profile.eta_c_base, dtype=torch.float32))
        self.register_buffer("eta_t_base", torch.tensor(profile.eta_t_base, dtype=torch.float32))
        self.register_buffer("eps_rec_base", torch.tensor(profile.eps_rec_base, dtype=torch.float32))
        self.register_buffer("eta_comb", torch.tensor(profile.eta_comb, dtype=torch.float32))
        self.register_buffer("eta_mech", torch.tensor(profile.eta_mech, dtype=torch.float32))
        self.register_buffer("eta_gen", torch.tensor(profile.eta_gen, dtype=torch.float32))
        
        # Geometry & Fuel
        self.register_buffer("LHV", torch.tensor(profile.LHV, dtype=torch.float32)) # Natural gas LHV [kJ/kg]
        self.register_buffer("A4_throat", torch.tensor(profile.A4_throat, dtype=torch.float32)) # Turbine NGV throat [m^2]
        self.register_buffer("diffuser_recovery", torch.tensor(profile.diffuser_recovery, dtype=torch.float32))

        # Compressor Flow Map Characteristic Parameters
        self.register_buffer("capacity_m_dot_nom", torch.tensor(profile.capacity_m_dot_nom, dtype=torch.float32))
        self.register_buffer("capacity_speed_nom", torch.tensor(profile.capacity_speed_nom, dtype=torch.float32))
        self.register_buffer("capacity_pr_nom", torch.tensor(profile.capacity_pr_nom, dtype=torch.float32))
        self.register_buffer("capacity_speed_exp", torch.tensor(profile.capacity_speed_exp, dtype=torch.float32))
        self.register_buffer("capacity_pr_exp", torch.tensor(profile.capacity_pr_exp, dtype=torch.float32))

        # Parasitic Mechanical Rotor Bearing Loss Parameters
        self.register_buffer("ploss_nominal_kW", torch.tensor(profile.ploss_nominal_kW, dtype=torch.float32))
        self.register_buffer("ploss_exponent", torch.tensor(profile.ploss_exponent, dtype=torch.float32))
        self.register_buffer("rated_speed_rpm", torch.tensor(profile.rated_speed_rpm, dtype=torch.float32))
        self.register_buffer("rated_power_kWe", torch.tensor(profile.rated_power_kWe, dtype=torch.float32))

        # Operating Boundaries for L_bounds penalty
        self.register_buffer("tit_min_K", torch.tensor(profile.tit_min_K, dtype=torch.float32))
        self.register_buffer("tit_max_K", torch.tensor(profile.tit_max_K, dtype=torch.float32))
        self.register_buffer("pt4_min_bar", torch.tensor(profile.pt4_min_bar, dtype=torch.float32))
        self.register_buffer("pt4_max_bar", torch.tensor(profile.pt4_max_bar, dtype=torch.float32))
        self.register_buffer("m_dot_min_kgs", torch.tensor(profile.m_dot_min_kgs, dtype=torch.float32))
        self.register_buffer("m_dot_max_kgs", torch.tensor(profile.m_dot_max_kgs, dtype=torch.float32))
        
        # Fliegner choking constant for combustion gas (gamma ~ 1.33, R = 287.05 J/(kg*K))
        gamma = 1.33
        r_gas = 287.05
        fliegner = math.sqrt(gamma / r_gas) * math.pow(2.0 / (gamma + 1.0), (gamma + 1.0) / (2.0 * (gamma - 1.0)))
        self.register_buffer("fliegner_const", torch.tensor(fliegner, dtype=torch.float32))

    def apply_engine_profile(self, engine_profile: Union[EngineProfile, str]):
        """Dynamically reconfigures physics engine parameters for an engine class."""
        if isinstance(engine_profile, str):
            profile = EngineProfile.get_profile(engine_profile)
        else:
            profile = engine_profile

        self.profile = profile
        dev = self.A4_throat.device

        self.eta_c_base.copy_(torch.tensor(profile.eta_c_base, dtype=torch.float32, device=dev))
        self.eta_t_base.copy_(torch.tensor(profile.eta_t_base, dtype=torch.float32, device=dev))
        self.eps_rec_base.copy_(torch.tensor(profile.eps_rec_base, dtype=torch.float32, device=dev))
        self.eta_comb.copy_(torch.tensor(profile.eta_comb, dtype=torch.float32, device=dev))
        self.eta_mech.copy_(torch.tensor(profile.eta_mech, dtype=torch.float32, device=dev))
        self.eta_gen.copy_(torch.tensor(profile.eta_gen, dtype=torch.float32, device=dev))

        self.A4_throat.copy_(torch.tensor(profile.A4_throat, dtype=torch.float32, device=dev))
        self.diffuser_recovery.copy_(torch.tensor(profile.diffuser_recovery, dtype=torch.float32, device=dev))

        self.capacity_m_dot_nom.copy_(torch.tensor(profile.capacity_m_dot_nom, dtype=torch.float32, device=dev))
        self.capacity_speed_nom.copy_(torch.tensor(profile.capacity_speed_nom, dtype=torch.float32, device=dev))
        self.capacity_pr_nom.copy_(torch.tensor(profile.capacity_pr_nom, dtype=torch.float32, device=dev))
        self.capacity_speed_exp.copy_(torch.tensor(profile.capacity_speed_exp, dtype=torch.float32, device=dev))
        self.capacity_pr_exp.copy_(torch.tensor(profile.capacity_pr_exp, dtype=torch.float32, device=dev))

        self.ploss_nominal_kW.copy_(torch.tensor(profile.ploss_nominal_kW, dtype=torch.float32, device=dev))
        self.ploss_exponent.copy_(torch.tensor(profile.ploss_exponent, dtype=torch.float32, device=dev))
        self.rated_speed_rpm.copy_(torch.tensor(profile.rated_speed_rpm, dtype=torch.float32, device=dev))
        self.rated_power_kWe.copy_(torch.tensor(profile.rated_power_kWe, dtype=torch.float32, device=dev))

        self.tit_min_K.copy_(torch.tensor(profile.tit_min_K, dtype=torch.float32, device=dev))
        self.tit_max_K.copy_(torch.tensor(profile.tit_max_K, dtype=torch.float32, device=dev))
        self.pt4_min_bar.copy_(torch.tensor(profile.pt4_min_bar, dtype=torch.float32, device=dev))
        self.pt4_max_bar.copy_(torch.tensor(profile.pt4_max_bar, dtype=torch.float32, device=dev))
        self.m_dot_min_kgs.copy_(torch.tensor(profile.m_dot_min_kgs, dtype=torch.float32, device=dev))
        self.m_dot_max_kgs.copy_(torch.tensor(profile.m_dot_max_kgs, dtype=torch.float32, device=dev))

    def compute_compressor_residual(self, z: torch.Tensor, health: torch.Tensor, latent: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Enforces compressor isentropic enthalpy rise closure and mass flow capacity map continuity.
        
        Equations:
          1. Enthalpy rise: h(Tt3) - h(Tt1) = [h(Tt3_s) - h(Tt1)] / eta_c
          2. Capacity map: m_dot_a = m_dot_nom * (N/N_nom)^1.25 * (PR/PR_nom)^0.35 * (1 + d_Gamma_c)
        """
        Pt1 = z[..., 0:1]
        Tt1 = z[..., 1:2]
        N = z[..., 2:3]
        Ps3 = z[..., 3:4]
        Tt3 = z[..., 4:5]
        d_eta_c = health[..., 0:1]
        d_Gamma_c = health[..., 1:2]

        eta_c = self.eta_c_base * (1.0 + d_eta_c)
        Pt3 = Ps3 * self.diffuser_recovery

        # Isentropic exit temperature via relative pressure
        pr1 = self.thermo.pr_air(Tt1)
        pr3_s = pr1 * (Pt3 / (Pt1 + 1e-6))
        Tt3_s = self.thermo.temperature_from_pr(pr3_s)

        h_act = self.thermo.h_air(Tt3) - self.thermo.h_air(Tt1)
        h_isen = self.thermo.h_air(Tt3_s) - self.thermo.h_air(Tt1)

        # Dimensionless enthalpy residual
        r_comp = (h_act - (h_isen / (eta_c + 1e-6))) / (h_isen + 1e-4)

        # Mass flow capacity characteristic map closure when latent state is provided
        # Accounts for ambient density & altitude scaling: theta = Tt1 / 288.15, delta = Pt1 / 1.01325
        if latent is not None:
            m_dot_a = latent[..., 2:3]
            PR_c = Pt3 / (Pt1 + 1e-6)
            theta = Tt1 / 288.15
            delta = Pt1 / 1.01325
            sqrt_theta = torch.sqrt(torch.clamp(theta, min=0.5))
            speed_corr_ratio = (N / (sqrt_theta + 1e-6)) / (self.capacity_speed_nom + 1e-6)
            m_dot_corr_expected = self.capacity_m_dot_nom * torch.pow(torch.clamp(speed_corr_ratio, min=0.5), self.capacity_speed_exp) * torch.pow(torch.clamp(PR_c / (self.capacity_pr_nom + 1e-6), min=0.5), self.capacity_pr_exp) * (1.0 + d_Gamma_c)
            m_dot_expected = m_dot_corr_expected * (delta / (sqrt_theta + 1e-6))
            r_flow = (m_dot_a - m_dot_expected) / (m_dot_expected + 1e-6)
            return r_comp + 0.5 * r_flow

        return r_comp

    def compute_recuperator_residual(self, z: torch.Tensor, latent: torch.Tensor, health: torch.Tensor) -> torch.Tensor:
        """Enforces recuperator effectiveness and dual-stream energy closure.
        
        Substitutes combustor energy balance to infer Tt34 (preheat temperature).
        In recuperated microturbines, cold air is always C_min (m_dot_a * cp_air < (m_dot_a + Wf) * cp_gas).
        """
        Tt3 = z[..., 4:5]
        Tt5 = z[..., 5:6]
        Wf = z[..., 6:7]
        
        Tt4 = latent[..., 0:1]
        m_dot_a = latent[..., 2:3]
        d_eps_rec = health[..., 3:4]

        eps_rec = self.eps_rec_base * (1.0 + d_eps_rec)
        far = Wf / (m_dot_a + 1e-6)

        # Inferred cold air preheat enthalpy from combustor energy balance:
        # (m_dot_a + Wf)*h_gas(Tt4, far) = m_dot_a*h_air(Tt34) + eta_comb*Wf*LHV
        h_gas_4 = self.thermo.h_gas(Tt4, far)
        h_comb_in = (m_dot_a + Wf) * h_gas_4 - self.eta_comb * Wf * self.LHV
        h_air_34_inferred = h_comb_in / (m_dot_a + 1e-6)

        # Expected preheat enthalpy from recuperator effectiveness:
        # Standard Kays & London / Bauwens definition: Tt34 = Tt3 + eps_rec * (Tt5 - Tt3)
        Tt34_expected = Tt3 + eps_rec * (Tt5 - Tt3)
        h_air_34_expected = self.thermo.h_air(Tt34_expected)
        h_air_3 = self.thermo.h_air(Tt3)
        h_span = torch.clamp(h_air_34_expected - h_air_3, min=1.0)
        r_rec_eff = (h_air_34_inferred - h_air_34_expected) / h_span

        # If stack temperature Tt6 is measured in channel 7 (9-channel observable)
        if z.shape[-1] >= 9:
            Tt6 = z[..., 7:8]
            h_gas_5 = self.thermo.h_gas(Tt5, far)
            h_gas_6 = self.thermo.h_gas(Tt6, far)
            q_cold = m_dot_a * (h_air_34_inferred - h_air_3)
            # Shell thermal efficiency eta_shell = 0.985 accounts for casing radiation
            eta_shell = 0.985
            q_hot = (m_dot_a + Wf) * (h_gas_5 - h_gas_6) * eta_shell
            r_rec_energy = (q_cold - q_hot) / (q_cold + 1e-4)
            return r_rec_eff + 0.5 * r_rec_energy

        return r_rec_eff

    def compute_combustor_turbine_residual(self, z: torch.Tensor, latent: torch.Tensor, health: torch.Tensor) -> torch.Tensor:
        """Enforces coupled combustor pressure drop, turbine expansion, and choking continuity.
        
        Directly couples latent states [Tt4, Pt4, m_dot_a] without thermocouple Tt4 requirement.
        """
        Pt1 = z[..., 0:1]
        Ps3 = z[..., 3:4]
        Tt5 = z[..., 5:6]
        Wf = z[..., 6:7]

        Tt4 = latent[..., 0:1]
        Pt4 = latent[..., 1:2]
        m_dot_a = latent[..., 2:3]
        d_eta_t = health[..., 2:3]

        eta_t = self.eta_t_base * (1.0 + d_eta_t)
        far = Wf / (m_dot_a + 1e-6)

        # 1. Combustor total pressure drop closure: Pt4 = Pt3 * (1 - dp_rec_air) * (1 - dp_comb)
        Pt3 = Ps3 * self.diffuser_recovery
        Pt4_expected = Pt3 * (1.0 - 0.020) * (1.0 - 0.035)
        r_p_comb = (Pt4 - Pt4_expected) / (Pt3 + 1e-6)

        # 2. Turbine isentropic expansion closure
        P_amb = Pt1 / (1.0 - 0.005) # Accounting for inlet filter drop
        Pt5 = P_amb * (1.0 + 0.025 + 0.010) # Recuperator gas drop + exhaust stack backpressure
        
        expansion_ratio = Pt4 / (Pt5 + 1e-6)
        pr4 = self.thermo.pr_gas(Tt4, far)
        pr5_s = pr4 / (expansion_ratio + 1e-6)
        Tt5_s = self.thermo.temperature_from_pr(pr5_s, is_gas=True, far=far)

        h_gas_4 = self.thermo.h_gas(Tt4, far)
        h_gas_5 = self.thermo.h_gas(Tt5, far)
        h_gas_5_s = self.thermo.h_gas(Tt5_s, far)

        dh_t_act = h_gas_4 - h_gas_5
        dh_t_isen = h_gas_4 - h_gas_5_s
        r_turb_isen = (dh_t_act - eta_t * dh_t_isen) / (dh_t_isen + 1e-4)

        # 3. Choked mass flow continuity through NGV throat A4
        # m_dot_choke = (Pt4 * 10^5 * A4 / sqrt(Tt4)) * fliegner
        m_dot_choke = (Pt4 * 100000.0 * self.A4_throat / torch.sqrt(torch.clamp(Tt4, min=300.0))) * self.fliegner_const
        m_dot_total = m_dot_a + Wf
        r_choke = (m_dot_total - m_dot_choke) / (m_dot_total + 1e-6)

        return r_turb_isen + 0.5 * r_p_comb + 0.5 * r_choke

    def compute_shaft_power_residual(self, z: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
        """Enforces single-shaft rotor mechanical power equilibrium.
        
        Equation:
          P_turb * eta_mech = P_comp + P_elec / eta_gen + P_loss(N)
        """
        Tt1 = z[..., 1:2]
        N = z[..., 2:3]
        Tt3 = z[..., 4:5]
        Tt5 = z[..., 5:6]
        Wf = z[..., 6:7]

        Tt4 = latent[..., 0:1]
        m_dot_a = latent[..., 2:3]
        far = Wf / (m_dot_a + 1e-6)

        # Turbine generated mechanical shaft power [kW]
        dh_turb = self.thermo.h_gas(Tt4, far) - self.thermo.h_gas(Tt5, far)
        P_turb = (m_dot_a + Wf) * dh_turb

        # Compressor consumed shaft power [kW]
        dh_comp = self.thermo.h_air(Tt3) - self.thermo.h_air(Tt1)
        P_comp = m_dot_a * dh_comp

        # Parasitic mechanical rotor bearing and windage dissipation [kW]
        P_loss = self.ploss_nominal_kW * torch.pow(torch.clamp(N, min=0.2 * self.rated_speed_rpm) / (self.rated_speed_rpm + 1e-6), self.ploss_exponent)

        # Generator electrical output power [kW]
        if z.shape[-1] >= 9:
            P_elec = z[..., 8:9]
        else:
            # Normalized generator dispatch operating line
            P_elec = torch.clamp((N - 0.625 * self.rated_speed_rpm) / (0.375 * self.rated_speed_rpm + 1e-6) * self.rated_power_kWe, min=0.15 * self.rated_power_kWe, max=1.05 * self.rated_power_kWe)

        P_gen = P_elec / self.eta_gen
        P_demand = P_comp + P_gen + P_loss

        r_shaft = (P_turb * self.eta_mech - P_demand) / (P_demand + 1e-4)
        return r_shaft

    def compute_thermodynamic_bounds_penalty(self, health: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
        """Second Law and physical operating boundaries inequality penalty (L_bounds)."""
        d_eta_c = health[..., 0:1]
        d_Gamma_c = health[..., 1:2]
        d_eta_t = health[..., 2:3]
        d_eps_rec = health[..., 3:4]

        Tt4 = latent[..., 0:1]
        Pt4 = latent[..., 1:2]
        m_dot_a = latent[..., 2:3]

        eta_c = self.eta_c_base * (1.0 + d_eta_c)
        eta_t = self.eta_t_base * (1.0 + d_eta_t)
        eps_rec = self.eps_rec_base * (1.0 + d_eps_rec)

        # Inequality bounds
        penalties = [
            F.relu(0.55 - eta_c) ** 2 + F.relu(eta_c - (self.eta_c_base + 0.08)) ** 2,
            F.relu(0.65 - eta_t) ** 2 + F.relu(eta_t - (self.eta_t_base + 0.06)) ** 2,
            F.relu(0.60 - eps_rec) ** 2 + F.relu(eps_rec - 0.95) ** 2,
            F.relu(-0.15 - d_Gamma_c) ** 2 + F.relu(d_Gamma_c - 0.15) ** 2, # Bound compressor flow capacity degradation to [-15%, +15%]
            F.relu(self.tit_min_K - Tt4) ** 2 / 10000.0 + F.relu(Tt4 - self.tit_max_K) ** 2 / 10000.0,
            F.relu(self.pt4_min_bar - Pt4) ** 2 + F.relu(Pt4 - self.pt4_max_bar) ** 2,
            F.relu(self.m_dot_min_kgs - m_dot_a) ** 2 / (self.m_dot_min_kgs + 1e-4) + F.relu(m_dot_a - self.m_dot_max_kgs) ** 2 / (self.m_dot_min_kgs + 1e-4)
        ]
        return torch.sum(torch.cat(penalties, dim=-1), dim=-1, keepdim=True)

    def forward(
        self,
        z: torch.Tensor,
        latent: torch.Tensor,
        health: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """Evaluates all 5 aerothermal DAE physics residuals in parallel."""
        r_comp = self.compute_compressor_residual(z, health, latent)
        r_recup = self.compute_recuperator_residual(z, latent, health)
        r_comb_turb = self.compute_combustor_turbine_residual(z, latent, health)
        r_shaft = self.compute_shaft_power_residual(z, latent)
        l_bounds = self.compute_thermodynamic_bounds_penalty(health, latent)

        return {
            "R_comp": r_comp,
            "R_recup": r_recup,
            "R_comb_turb": r_comb_turb,
            "R_shaft": r_shaft,
            "L_bounds": l_bounds,
        }
