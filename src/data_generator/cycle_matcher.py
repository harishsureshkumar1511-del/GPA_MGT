"""0D Non-Linear Newton-Raphson Steady-State Micro Gas Turbine Cycle Matching Solver.

Couples centrifugal compressor maps, NASA Glenn variable enthalpy polynomials,
dual-stream epsilon-NTU recuperator heat exchanger, radial inflow turbine choking,
and single-shaft rotor mechanical power equilibrium.
"""
from typing import Dict, Tuple, Optional, Any, Union
import math
import numpy as np
import torch
import os
import sys

# Ensure src is on path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "..", ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.thermodynamics.nasa_polynomials import NASAEnthalpy
from src.thermodynamics.station_states import DiffuserDynamicHeadModel
from src.data_generator.physical_sensor_model import PhysicalInstrumentationSuite
from src.physics.engine_profile import EngineProfile

class CycleMatcher:
    """Non-linear 0D thermodynamic solver matching aerothermal mass and shaft power equilibrium.
    Calibrated against MTT EnerTwin (3 kWe) and Turbec T100 experimental data.
    """
    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        engine_profile: Optional[Union[EngineProfile, str]] = None,
        steady_state: bool = False
    ):
        self.thermo = NASAEnthalpy()
        self.steady_state = bool(steady_state)

        # Resolve engine profile (defaults to MTT EnerTwin 3 kWe)
        if engine_profile is not None:
            profile = EngineProfile.get_profile(engine_profile) if isinstance(engine_profile, str) else engine_profile
        elif config is not None and "engine_profile" in config:
            profile = EngineProfile.get_profile(config["engine_profile"])
        else:
            profile = EngineProfile.get_profile("mtt_enertwin")

        self.profile = profile
        self.diffuser = DiffuserDynamicHeadModel(default_recovery_ratio=profile.diffuser_recovery)
        self.sensor_suite = PhysicalInstrumentationSuite(engine_type="MGT")

        # Pure-float NASA polynomial cache for fast scalar Newton cycle matching
        self._R_air = float(self.thermo.R_air)
        self._R_prod = float(self.thermo.R_prod)
        self._T_ref = float(self.thermo.T_ref)
        self._a_air_low = tuple(float(v) for v in self.thermo.a_air_low.tolist())
        self._a_air_high = tuple(float(v) for v in self.thermo.a_air_high.tolist())
        self._a_prod_high = tuple(float(v) for v in self.thermo.a_prod_high.tolist())
        self._h_ref_air = float(self.thermo.h_ref_air.item())
        self._s_ref_air = float(self.thermo.s_ref_air.item())
        self._h_ref_prod = float(self.thermo.h_ref_prod.item())
        self._s_ref_prod = float(self.thermo.s_ref_prod.item())
        self._s_cont = float(self.thermo.s_continuity_offset.item())

        # Engine design parameters
        self.N_nominal = profile.rated_speed_rpm          # Design RPM
        self.P_elec_nominal = profile.rated_power_kWe     # Design electrical power [kW]
        self.m_dot_a_nominal = profile.rated_air_mass_flow_kgs # Design air flow [kg/s]
        self.PR_nominal = profile.rated_pressure_ratio    # Design pressure ratio
        self.tit_nominal = profile.rated_tit_K            # Nominal TIT [K]
        self.eta_c_base = profile.eta_c_base              # Compressor baseline isentropic efficiency
        self.eta_t_base = profile.eta_t_base              # Turbine baseline isentropic efficiency
        self.eps_rec_base = profile.eps_rec_base          # Recuperator baseline effectiveness
        self.eta_comb = profile.eta_comb                  # Combustor efficiency
        self.eta_mech = profile.eta_mech                  # Mechanical bearing efficiency
        self.eta_gen = profile.eta_gen                    # Generator efficiency
        
        # Pressure losses (% of inlet total pressure)
        self.dp_inlet = 0.005             # 0.5% inlet filter drop
        self.dp_rec_air = 0.020           # 2.0% recuperator air-side pressure drop
        self.dp_comb = 0.035              # 3.5% combustor total pressure loss
        self.dp_rec_gas = 0.025           # 2.5% recuperator gas-side backpressure
        self.dp_stack = 0.010             # 1.0% exhaust stack backpressure

        # Fuel constants (Natural Gas)
        self.LHV = profile.LHV                            # Lower Heating Value [kJ/kg]
        self.f_stoich = 0.058                             # Stoichiometric fuel-air ratio

        # Calibrated turbine nozzle guide vane effective choking area A4 [m^2]
        self.A4_effective = profile.A4_throat

        # Parasitic bearing loss parameters
        self.ploss_nominal_kW = profile.ploss_nominal_kW
        self.ploss_exponent = profile.ploss_exponent

    @staticmethod
    def _poly_h(T: float, a: tuple, R: float) -> float:
        return R * (a[0] * T + 0.5 * a[1] * T * T + (a[2] / 3.0) * T ** 3 + 0.25 * a[3] * T ** 4 + 0.2 * a[4] * T ** 5 + a[5])

    @staticmethod
    def _poly_cp(T: float, a: tuple, R: float) -> float:
        return R * (a[0] + a[1] * T + a[2] * T * T + a[3] * T ** 3 + a[4] * T ** 4)

    @staticmethod
    def _poly_s(T: float, a: tuple, R: float) -> float:
        Tc = T if T > 10.0 else 10.0
        return R * (a[0] * math.log(Tc) + a[1] * T + 0.5 * a[2] * T * T + (a[3] / 3.0) * T ** 3 + 0.25 * a[4] * T ** 4 + a[6])

    def _eval_h_air(self, T_val: float) -> float:
        if T_val <= 1000.0:
            Tc = min(max(float(T_val), 150.0), 1000.0)
            return self._poly_h(Tc, self._a_air_low, self._R_air) - self._h_ref_air
        Tc = min(max(float(T_val), 1000.0), 2500.0)
        return self._poly_h(Tc, self._a_air_high, self._R_air) - self._h_ref_air

    def _eval_cp_air(self, T_val: float) -> float:
        if T_val <= 1000.0:
            Tc = min(max(float(T_val), 150.0), 1000.0)
            return self._poly_cp(Tc, self._a_air_low, self._R_air)
        Tc = min(max(float(T_val), 1000.0), 2500.0)
        return self._poly_cp(Tc, self._a_air_high, self._R_air)

    def _eval_s0_air(self, T_val: float) -> float:
        if T_val <= 1000.0:
            Tc = min(max(float(T_val), 150.0), 1000.0)
            return self._poly_s(Tc, self._a_air_low, self._R_air)
        Tc = min(max(float(T_val), 1000.0), 2500.0)
        return self._poly_s(Tc, self._a_air_high, self._R_air) + self._s_cont

    def _eval_pr_air(self, T_val: float) -> float:
        return math.exp((self._eval_s0_air(T_val) - self._s_ref_air) / self._R_air)

    def _eval_h_gas(self, T_val: float, far_val: float) -> float:
        phi = min(max(float(far_val) / 0.058, 0.0), 1.0)
        h_a = self._eval_h_air(T_val)
        h_p = self._poly_h(float(T_val), self._a_prod_high, self._R_prod) - self._h_ref_prod
        return (1.0 - phi) * h_a + phi * h_p

    def _eval_cp_gas(self, T_val: float, far_val: float) -> float:
        phi = min(max(float(far_val) / 0.058, 0.0), 1.0)
        cp_a = self._eval_cp_air(T_val)
        cp_p = self._poly_cp(float(T_val), self._a_prod_high, self._R_prod)
        return (1.0 - phi) * cp_a + phi * cp_p

    def _eval_s0_gas(self, T_val: float, far_val: float) -> float:
        phi = min(max(float(far_val) / 0.058, 0.0), 1.0)
        s_a = self._eval_s0_air(T_val)
        s_p = self._poly_s(float(T_val), self._a_prod_high, self._R_prod)
        return (1.0 - phi) * s_a + phi * s_p

    def _eval_pr_gas(self, T_val: float, far_val: float) -> float:
        phi = min(max(float(far_val) / 0.058, 0.0), 1.0)
        R_mix = (1.0 - phi) * self._R_air + phi * self._R_prod
        s_ref_mix = (1.0 - phi) * self._s_ref_air + phi * self._s_ref_prod
        return math.exp((self._eval_s0_gas(T_val, far_val) - s_ref_mix) / R_mix)

    def _eval_T_from_pr(self, pr_val: float, is_gas: bool = False, far_val: float = 0.0) -> float:
        pr_c = max(float(pr_val), 0.01)
        log_pr_t = math.log(pr_c)
        if is_gas:
            phi = min(max(float(far_val) / 0.058, 0.0), 1.0)
            R = (1.0 - phi) * self._R_air + phi * self._R_prod
            s_ref = (1.0 - phi) * self._s_ref_air + phi * self._s_ref_prod
        else:
            R = self._R_air
            s_ref = self._s_ref_air
        T = self._T_ref * (pr_c ** (1.0 / 3.5))
        for _ in range(15):
            if is_gas:
                s0 = self._eval_s0_gas(T, far_val)
                cp = self._eval_cp_gas(T, far_val)
            else:
                s0 = self._eval_s0_air(T)
                cp = self._eval_cp_air(T)
            log_pr_c = (s0 - s_ref) / R
            d_logpr_dT = max(cp / (R * max(T, 100.0)), 1e-4)
            T -= (log_pr_c - log_pr_t) / d_logpr_dT
        return T

    def _eval_T_from_h(self, h_val: float, is_gas: bool = False, far_val: float = 0.0) -> float:
        T = self._T_ref + float(h_val) / 1.05
        for _ in range(15):
            if is_gas:
                hc = self._eval_h_gas(T, far_val)
                cp = self._eval_cp_gas(T, far_val)
            else:
                hc = self._eval_h_air(T)
                cp = self._eval_cp_air(T)
            T -= (hc - h_val) / max(cp, 0.8)
        return T

    def evaluate_cycle_point(self, PR_c: float, Tt4: float,
                             Tamb: float, Pamb: float, N_rpm: float, Pelec_kW: float,
                             d_eta_c: float, d_Gamma_c: float, d_eta_t: float,
                             d_A4: float, d_eps_rec: float, d_Ploss: float = 0.0) -> Tuple[float, float, Dict[str, float]]:
        """Solves a single forward aerothermal cycle point given state guesses [PR_c, Tt4].
        Returns (R_mass, R_shaft, state_dict).
        """
        # 1. Station 1 & 2: Ambient Air Inlet
        Pt1 = Pamb * (1.0 - self.dp_inlet)
        Tt1 = Tamb
        Pt2 = Pt1
        Tt2 = Tt1
        h_t2 = self._eval_h_air(Tt2)

        # 2. Station 3: Compressor Discharge
        # Turbomachinery corrected parameters accounting for intake density (altitude & ambient temp):
        # theta = Tt1 / 288.15, delta = Pt1 / 1.01325
        theta = Tt1 / 288.15
        delta = Pt1 / 1.01325
        sqrt_theta = np.sqrt(max(0.5, theta))
        speed_ratio = N_rpm / self.N_nominal
        speed_corr_ratio = (N_rpm / sqrt_theta) / self.N_nominal
        m_dot_corr = self.m_dot_a_nominal * (speed_corr_ratio ** 1.25) * ((PR_c / self.PR_nominal) ** 0.35) * (1.0 + d_Gamma_c)
        m_dot_a = m_dot_corr * (delta / sqrt_theta)
        m_dot_a = max(0.010, m_dot_a)

        # Degraded compressor efficiency: eta_c = eta_c_base * (1 + d_eta_c)
        eta_c = self.eta_c_base * (1.0 + d_eta_c)
        eta_c = np.clip(eta_c, 0.50, 0.85)

        # Isentropic compression via NASA polynomial pr(T)
        pr_t2 = self._eval_pr_air(Tt2)
        pr_t3s = pr_t2 * PR_c
        Tt3s = self._eval_T_from_pr(pr_t3s)
        h_t3s = self._eval_h_air(Tt3s)

        # Real compressor enthalpy and temperature rise
        dh_comp_is = h_t3s - h_t2
        dh_comp_real = dh_comp_is / eta_c
        h_t3 = h_t2 + dh_comp_real
        Tt3 = self._eval_T_from_h(h_t3)
        Pt3 = Pt2 * PR_c
        Ps3 = float(Pt3 / self.diffuser.recovery_ratio)

        # Compressor power consumed [kW]
        W_comp_kW = m_dot_a * dh_comp_real

        # 3. Initial Turbine Expansion & Recuperator Coupling
        # Turbine exhaust backpressure at Station 5: Pt5 = Pamb + delta_P_rec_gas + delta_P_stack
        Pt5 = Pamb * (1.0 + self.dp_rec_gas + self.dp_stack)
        
        # Air side recuperator exit Station 34
        Pt34 = Pt3 * (1.0 - self.dp_rec_air)
        eps_rec = self.eps_rec_base * (1.0 + d_eps_rec)
        eps_rec = np.clip(eps_rec, 0.55, 0.95)

        # Degraded turbine efficiency: eta_t = eta_t_base * (1 + d_eta_t)
        eta_t = self.eta_t_base * (1.0 + d_eta_t)
        eta_t = np.clip(eta_t, 0.60, 0.90)

        # Station 4: Combustor Exit / Turbine Inlet
        Pt4 = Pt34 * (1.0 - self.dp_comb)

        # Solve Turbine isentropic expansion from Pt4 to Pt5
        PR_turb = max(1.1, Pt4 / Pt5)
        far_approx = 0.015
        pr_t4 = self._eval_pr_gas(Tt4, far_approx)
        pr_t5s = pr_t4 / PR_turb
        Tt5s = self._eval_T_from_pr(pr_t5s, is_gas=True, far_val=far_approx)
        
        # Initial guess of fuel-to-air ratio for expansion properties
        h_t4 = self._eval_h_gas(Tt4, far_approx)
        h_t5s = self._eval_h_gas(Tt5s, far_approx)
        dh_turb_is = h_t4 - h_t5s
        dh_turb_real = eta_t * dh_turb_is
        h_t5 = h_t4 - dh_turb_real
        Tt5 = self._eval_T_from_h(h_t5, is_gas=True, far_val=far_approx)

        # 4. Recuperator Dual-Stream Energy Balance
        # Cold air exit temperature Tt34
        Tt34 = Tt3 + eps_rec * (Tt5 - Tt3)
        h_t34 = self._eval_h_air(Tt34)

        # 5. Combustor Heat Balance -> Fuel Flow
        # (m_dot_a + Wf) * h_t4 = m_dot_a * h_t34 + eta_comb * Wf * LHV
        denom = (self.eta_comb * self.LHV - h_t4)
        Wf = (m_dot_a * (h_t4 - h_t34)) / max(100.0, denom)
        Wf = max(0.0001, Wf)
        actual_far = Wf / max(1e-5, m_dot_a)

        # Re-evaluate turbine gas properties with exact converged fuel-to-air ratio
        for _ in range(3):
            h_t4 = self._eval_h_gas(Tt4, actual_far)
            Wf = (m_dot_a * (h_t4 - h_t34)) / max(100.0, (self.eta_comb * self.LHV - h_t4))
            actual_far = Wf / max(1e-5, m_dot_a)

        pr_t4 = self._eval_pr_gas(Tt4, actual_far)
        pr_t5s = pr_t4 / PR_turb
        Tt5s = self._eval_T_from_pr(pr_t5s, is_gas=True, far_val=actual_far)
        h_t5s = self._eval_h_gas(Tt5s, actual_far)
        dh_turb_real = eta_t * (h_t4 - h_t5s)
        h_t5 = h_t4 - dh_turb_real
        Tt5 = self._eval_T_from_h(h_t5, is_gas=True, far_val=actual_far)

        # 6. Recuperator Exhaust Stack Temperature Tt6
        # First Law heat balance across shell:
        # (m_dot_a + Wf) * (h_t5 - h_t6) * eta_shell = m_dot_a * (h_t34 - h_t3)
        q_recup = m_dot_a * (h_t34 - h_t3)
        eta_shell = 0.985
        h_t6 = h_t5 - q_recup / ((m_dot_a + Wf) * eta_shell)
        Tt6 = self._eval_T_from_h(h_t6, is_gas=True, far_val=actual_far)
        Pt6 = Pamb * (1.0 + self.dp_stack)

        # 7. Turbine Gross Mechanical Power Output
        W_turb_kW = (m_dot_a + Wf) * dh_turb_real

        # 8. Choking Mass Flow Capacity at Turbine Throat (Fliegner's Formula in SI Units)
        R_gas_J = (0.28705 * (1.0 - actual_far) + 0.2905 * actual_far) * 1000.0
        gamma_t = 1.333
        A4_degraded = self.A4_effective * (1.0 + d_A4)
        crit_exponent = (gamma_t + 1.0) / (2.0 * (gamma_t - 1.0))
        crit_term = (2.0 / (gamma_t + 1.0)) ** crit_exponent
        # Convert Pt4 from bar to Pa: 1 bar = 100,000 Pa
        Pt4_Pa = Pt4 * 100000.0
        m_dot_choke = (A4_degraded * Pt4_Pa / np.sqrt(max(300.0, Tt4))) * np.sqrt(gamma_t / R_gas_J) * crit_term

        # Residual 1: Mass continuity closure
        R_mass = ((m_dot_a + Wf) - m_dot_choke) / max(0.01, m_dot_a)

        # 9. Shaft Power Balance Closure
        # Parasitic mechanical rotor bearing and aerodynamic windage dissipation
        P_parasitic = self.ploss_nominal_kW * (speed_ratio ** self.ploss_exponent) * (1.0 + d_Ploss)
        P_mech_req = W_comp_kW + (Pelec_kW / self.eta_gen) + P_parasitic
        P_turb_avail = W_turb_kW * self.eta_mech

        # Residual 2: Rotor torque balance closure
        R_shaft = (P_turb_avail - P_mech_req) / max(0.1, W_comp_kW)

        state = {
            "Pt1": Pt1, "Tt1": Tt1,
            "Pt2": Pt2, "Tt2": Tt2,
            "Ps3": Ps3, "Pt3": Pt3, "Tt3": Tt3,
            "Pt34": Pt34, "Tt34": Tt34,
            "Pt4": Pt4, "Tt4": Tt4,
            "Pt5": Pt5, "Tt5": Tt5,
            "Pt6": Pt6, "Tt6": Tt6,
            "W_air": m_dot_a, "Wf": Wf, "FAR": actual_far,
            "N": N_rpm, "Pelec": Pelec_kW,
            "W_comp_kW": W_comp_kW, "W_turb_kW": W_turb_kW,
            "PR_c": PR_c, "PR_turb": PR_turb,
            "Eta_c": eta_c, "Eta_t": eta_t, "Eps_rec": eps_rec,
            "R_mass": R_mass, "R_shaft": R_shaft
        }
        return R_mass, R_shaft, state

    def solve_operating_point(self, Tamb: float = 288.15, Pamb: float = 1.01325,
                             N_rpm: Optional[float] = None, Pelec_kW: Optional[float] = None,
                             d_eta_c: float = 0.0, d_Gamma_c: float = 0.0,
                             d_eta_t: float = 0.0, d_A4: float = 0.0,
                             d_eps_rec: float = 0.0, d_Ploss: float = 0.0,
                             max_iter: int = 30, tol: float = 1e-5) -> Dict[str, Any]:
        """Solves simultaneous 0D cycle matching using multivariate Newton-Raphson iterations.
        State vector: x = [PR_c, Tt4].
        """
        if N_rpm is None:
            N_rpm = self.N_nominal
        if Pelec_kW is None:
            Pelec_kW = self.P_elec_nominal

        # Initial estimates dynamically adapted to calibrated engine class
        speed_ratio = N_rpm / self.N_nominal
        pr_guess = 1.0 + (self.PR_nominal - 1.0) * (speed_ratio ** 2.0)
        tit_guess = (self.tit_nominal - 100.0) + 100.0 * (Pelec_kW / max(0.1, self.P_elec_nominal))
        
        x = np.array([pr_guess, tit_guess], dtype=float)

        for iteration in range(max_iter):
            r1, r2, state = self.evaluate_cycle_point(
                PR_c=x[0], Tt4=x[1],
                Tamb=Tamb, Pamb=Pamb, N_rpm=N_rpm, Pelec_kW=Pelec_kW,
                d_eta_c=d_eta_c, d_Gamma_c=d_Gamma_c, d_eta_t=d_eta_t,
                d_A4=d_A4, d_eps_rec=d_eps_rec, d_Ploss=d_Ploss
            )
            res = np.array([r1, r2], dtype=float)
            norm_res = np.linalg.norm(res)

            if norm_res < tol:
                # Add realistic physical instrumentation noise to generate observable sensor channels
                raw_sensor_dict = {
                    "Pt1": state["Pt1"], "Tt1": state["Tt1"],
                    "Ps3": state["Ps3"], "Pt3": state["Pt3"], "Tt3": state["Tt3"],
                    "Tt34": state["Tt34"], "Pt34": state["Pt34"],
                    "Pt4": state["Pt4"], "Tt4": state["Tt4"],
                    "Pt5": state["Pt5"], "Tt5": state["Tt5"],
                    "Pt6": state["Pt6"], "Tt6": state["Tt6"],
                    "AirFlow": state["W_air"], "FuelFlow": state["Wf"],
                    "N": state["N"], "Pelec": state["Pelec"]
                }
                noisy_sensors = self.sensor_suite.instrument_sample(
                    raw_sensor_dict,
                    t_elapsed_s=100.0,
                    dt=1.0,
                    reset_state=self.steady_state
                )
                
                # Merge ground truth and measured channels
                output_record = {
                    # Ground Truth Benchmark State
                    "Truth_Pt1": state["Pt1"], "Truth_Tt1": state["Tt1"],
                    "Truth_Pt2": state["Pt2"], "Truth_Tt2": state["Tt2"],
                    "Truth_N": state["N"], "Truth_Pelec": state["Pelec"],
                    "Truth_Ps3": state["Ps3"], "Truth_Pt3": state["Pt3"], "Truth_Tt3": state["Tt3"],
                    "Truth_Tt34": state["Tt34"], "Truth_Pt34": state["Pt34"],
                    "Truth_Pt4": state["Pt4"], "Truth_Tt4": state["Tt4"],
                    "Truth_Pt5": state["Pt5"], "Truth_Tt5": state["Tt5"],
                    "Truth_Pt6": state["Pt6"], "Truth_Tt6": state["Tt6"],
                    "Truth_W_air": state["W_air"], "Truth_Wf": state["Wf"], "Truth_FAR": state["FAR"],
                    "Truth_Eta_c": state["Eta_c"], "Truth_Eta_t": state["Eta_t"], "Truth_Eps_rec": state["Eps_rec"],
                    "Truth_R_mass": state["R_mass"], "Truth_R_shaft": state["R_shaft"],
                    # Injected Component Degradation
                    "d_eta_c": d_eta_c, "d_Gamma_c": d_Gamma_c,
                    "d_eta_t": d_eta_t, "d_A4": d_A4, "d_eps_rec": d_eps_rec,
                    # Measured Physical Telemetry (Subject to Instrument Noise & Lag)
                    "Meas_Pt1": noisy_sensors["Pt1"],
                    "Meas_Tt1": noisy_sensors["Tt1"],
                    "Meas_N": noisy_sensors["N"],
                    "Meas_Ps3": noisy_sensors["Ps3"],
                    "Meas_Tt3": noisy_sensors["Tt3"],
                    "Meas_Tt5": noisy_sensors["Tt5"],
                    "Meas_Tt6": noisy_sensors["Tt6"],
                    "Meas_Wf": noisy_sensors["FuelFlow"],
                    "Meas_Pelec": noisy_sensors["Pelec"],
                    "Converged": True,
                    "Iterations": iteration + 1
                }
                return output_record

            # Numerical Jacobian calculation: J = [dr/dPR, dr/dT4]
            h_pr = 1e-4 * x[0]
            h_tit = 1e-4 * x[1]

            r1_pr, r2_pr, _ = self.evaluate_cycle_point(
                PR_c=x[0] + h_pr, Tt4=x[1],
                Tamb=Tamb, Pamb=Pamb, N_rpm=N_rpm, Pelec_kW=Pelec_kW,
                d_eta_c=d_eta_c, d_Gamma_c=d_Gamma_c, d_eta_t=d_eta_t,
                d_A4=d_A4, d_eps_rec=d_eps_rec, d_Ploss=d_Ploss
            )
            r1_tit, r2_tit, _ = self.evaluate_cycle_point(
                PR_c=x[0], Tt4=x[1] + h_tit,
                Tamb=Tamb, Pamb=Pamb, N_rpm=N_rpm, Pelec_kW=Pelec_kW,
                d_eta_c=d_eta_c, d_Gamma_c=d_Gamma_c, d_eta_t=d_eta_t,
                d_A4=d_A4, d_eps_rec=d_eps_rec, d_Ploss=d_Ploss
            )

            J = np.array([
                [(r1_pr - r1) / h_pr, (r1_tit - r1) / h_tit],
                [(r2_pr - r2) / h_pr, (r2_tit - r2) / h_tit]
            ], dtype=float)

            # Invert Jacobian step: dx = -inv(J) * r
            try:
                dx = np.linalg.solve(J, -res)
            except np.linalg.LinAlgError:
                dx = -0.01 * res

            # Damped Newton update to prevent unphysical negative pressures or excessive temperatures
            dx[0] = np.clip(dx[0], -0.25, 0.25)
            dx[1] = np.clip(dx[1], -40.0, 40.0)
            x += dx
            x[0] = np.clip(x[0], 1.1, 6.0)
            x[1] = np.clip(x[1], 800.0, 1500.0)

        # Fallback if convergence fails within max_iter
        _, _, state = self.evaluate_cycle_point(
            PR_c=x[0], Tt4=x[1],
            Tamb=Tamb, Pamb=Pamb, N_rpm=N_rpm, Pelec_kW=Pelec_kW,
            d_eta_c=d_eta_c, d_Gamma_c=d_Gamma_c, d_eta_t=d_eta_t,
            d_A4=d_A4, d_eps_rec=d_eps_rec, d_Ploss=d_Ploss
        )
        return {"Converged": False, "Iterations": max_iter, "State": state}
