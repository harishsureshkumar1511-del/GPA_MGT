"""
physical_sensor_model.py - Realistic Physical Engine Instrumentation Error Suite
================================================================================
Emulates physical test-bench instrumentation physics for both MGT and GT engines:
  1. Static Calibration / Installation Bias (b_bias):
     Persistent offsets from manufacturing tolerance, terminal block resistance,
     and cold-junction calibration errors that DO NOT average to zero over time.
  2. Thermal Heat-Soak Zero-Drift (d_drift(t)):
     Transducer zero-shift caused by engine bay / nacelle warming during run-time.
  3. Thermocouple Stem Conduction & Radiation Loss (dT_loss):
     Heat leakage down the sensor metal sheath to the cooler duct casing wall.
  4. Aerodynamic Recovery Deficit (r < 1.0):
     Stagnation recovery factor deficit at high flow velocities.
  5. Sensor Dynamic First-Order Response Lag (tau):
     Probe thermal mass time constant (0.8-2.5 s) and pneumatic pressure line damping (0.1-0.3 s).
  6. Residual High-Frequency Electronic Jitter (epsilon):
     Realistic analog-to-digital converter (ADC) noise.
"""

import numpy as np


class PhysicalSensorChannel:
    """Models a single instrument channel with physical real-world error characteristics."""

    def __init__(
        self,
        name,
        sensor_type="thermocouple",
        tau_s=1.2,
        bias=None,
        conduction_factor=0.012,
        recovery_factor=0.985,
        drift_max=None,
        jitter_std=None,
        rng=None,
    ):
        self.name = name
        self.sensor_type = sensor_type
        self.tau = max(0.01, tau_s)
        self.state = None
        self.conduction_factor = conduction_factor
        self.recovery_factor = recovery_factor
        
        gen = rng if rng is not None else np.random.default_rng()

        # 1. Permanent static calibration bias per physical engine installation
        if bias is not None:
            self.bias = float(bias)
        else:
            if sensor_type == "thermocouple":
                # Typical Type K/N rake calibration tolerance: +/- 1.5 to 2.5 K
                self.bias = float(gen.uniform(-2.2, 2.2))
            elif sensor_type == "pressure":
                # Typical piezoresistive transducer zero offset: +/- 250 to 500 Pa (0.0025 - 0.0050 bar)
                self.bias = float(gen.uniform(-0.0035, 0.0035))
            elif sensor_type == "flow":
                # Coriolis/bellmouth calibration bias: +/- 0.6%
                self.bias_pct = float(gen.uniform(-0.006, 0.006))
                self.bias = 0.0
            elif sensor_type == "speed":
                # Magnetic pulse pickup jitter offset
                self.bias = float(gen.uniform(-10.0, 10.0))
            else:
                self.bias = 0.0

        # 2. Maximum thermal heat-soak drift
        if drift_max is not None:
            self.drift_max = float(drift_max)
        else:
            if sensor_type == "thermocouple":
                self.drift_max = float(gen.uniform(-1.2, 1.2))
            elif sensor_type == "pressure":
                self.drift_max = float(gen.uniform(-0.0020, 0.0020))
            else:
                self.drift_max = 0.0

        # 3. High-frequency random electronic jitter
        if jitter_std is not None:
            self.jitter_std = float(jitter_std)
        else:
            if sensor_type == "thermocouple":
                self.jitter_std = 0.45  # 0.45 K electronic noise
            elif sensor_type == "pressure":
                self.jitter_std = 0.00045  # 45 Pa (0.00045 bar) electronic noise
            elif sensor_type == "flow":
                self.jitter_std = 0.002 # 0.2% relative flow meter noise
            elif sensor_type == "speed":
                self.jitter_std = 3.0   # 3 RPM pulse noise
            else:
                self.jitter_std = 1.0

    def apply_channel_physics(
        self,
        true_value,
        t_elapsed_s,
        dt=1.0,
        casing_temp_k=None,
        rng=None,
        reset_state=False,
    ):
        """
        Transforms ideal thermodynamic fluid state into true physical sensor reading.
        """
        gen = rng if rng is not None else np.random.default_rng()
        val = float(true_value)

        # 1. Stem conduction & radiation loss (thermocouples in hot streams)
        conduction_loss = 0.0
        if self.sensor_type == "thermocouple":
            t_wall = casing_temp_k if casing_temp_k is not None else max(300.0, val * 0.65)
            if val > t_wall:
                # Conduction loss down probe stem to cold duct wall
                conduction_loss = self.conduction_factor * (val - t_wall)
            
            # Aerodynamic recovery deficit at high Mach
            recovery_deficit = (1.0 - self.recovery_factor) * max(0.0, val - 300.0) * 0.15
        else:
            recovery_deficit = 0.0

        # 2. Thermal zero-drift from engine bay / nacelle heat-soak (approx 10-minute time constant)
        soak_fraction = 1.0 - np.exp(-max(0.0, t_elapsed_s) / 600.0)
        thermal_drift = self.drift_max * soak_fraction

        # 3. Static installation bias
        if self.sensor_type == "flow":
            channel_bias = val * getattr(self, "bias_pct", 0.0)
        else:
            channel_bias = self.bias

        # 4. Net steady-state physical reading at probe tip
        probe_tip_input = val + channel_bias + thermal_drift - conduction_loss - recovery_deficit

        # 5. First-order dynamic response lag (thermal mass & pneumatic tubing delay)
        if reset_state or self.state is None:
            self.state = probe_tip_input
        else:
            alpha = dt / (self.tau + dt)
            self.state += alpha * (probe_tip_input - self.state)

        # 6. Residual electronic ADC noise overlay
        if self.sensor_type == "flow":
            jitter = gen.normal(0.0, self.jitter_std * max(1e-6, abs(self.state)))
        else:
            jitter = gen.normal(0.0, self.jitter_std)
        measured_output = self.state + jitter

        return measured_output


class PhysicalInstrumentationSuite:
    """
    Manages complete test-bench instrumentation suite for an engine.
    Supports both MGT (Stations 1, 2, 3, 4, 5) and GT (Stations 1, 2, 3, 5).
    """

    def __init__(self, engine_type="MGT", rng=None):
        self.engine_type = engine_type
        self.rng = rng if rng is not None else np.random.default_rng(42)
        self.channels = {}

        # Pressure channels (tubing tau ~ 0.15s, bias ~ +/- 350 Pa)
        p_list = ("P1", "P2", "P3", "Ps3", "Pt3", "P34", "Pt34", "P4", "Pt4", "P5", "Pt5", "P6", "Pt6", "P_amb", "P0", "Pt1")
        for p_name in p_list:
            self.channels[p_name] = PhysicalSensorChannel(
                p_name,
                sensor_type="pressure",
                tau_s=0.18,
                rng=self.rng,
            )

        # Temperature channels (sheathed thermocouple tau ~ 1.5s, bias ~ +/- 1.8 K)
        t_list = ("T1", "Tt1", "T2", "Tt2", "T3", "Tt3", "T34", "Tt34", "T4", "Tt4", "T5", "Tt5", "T6", "Tt6", "EGT", "T_amb", "T0")
        for t_name in t_list:
            cond_factor = 0.014 if t_name in ("T3", "Tt3", "T34", "Tt34", "T4", "Tt4", "T5", "Tt5", "EGT", "T6", "Tt6") else 0.008
            self.channels[t_name] = PhysicalSensorChannel(
                t_name,
                sensor_type="thermocouple",
                tau_s=1.4,
                conduction_factor=cond_factor,
                recovery_factor=0.985,
                rng=self.rng,
            )

        # Flow and speed channels
        self.channels["AirFlow"] = PhysicalSensorChannel("AirFlow", sensor_type="flow", tau_s=0.5, rng=self.rng)
        self.channels["W_air"] = PhysicalSensorChannel("W_air", sensor_type="flow", tau_s=0.5, rng=self.rng)
        self.channels["FuelFlow"] = PhysicalSensorChannel("FuelFlow", sensor_type="flow", tau_s=0.3, rng=self.rng)
        self.channels["Wf"] = PhysicalSensorChannel("Wf", sensor_type="flow", tau_s=0.3, rng=self.rng)
        self.channels["N"] = PhysicalSensorChannel("N", sensor_type="speed", tau_s=0.1, rng=self.rng)
        self.channels["N1"] = PhysicalSensorChannel("N1", sensor_type="speed", tau_s=0.1, rng=self.rng)
        self.channels["N2"] = PhysicalSensorChannel("N2", sensor_type="speed", tau_s=0.1, rng=self.rng)
        self.channels["Pelec"] = PhysicalSensorChannel("Pelec", sensor_type="flow", tau_s=0.05, rng=self.rng) # 0.5% electrical power sensor error

    def instrument_sample(self, true_state, t_elapsed_s, dt=1.0, casing_temp_k=None, reset_state=False):
        """
        Converts an entire dictionary of ideal thermodynamic state values
        into a realistic measured physical sensor dictionary.
        """
        measured = {}
        for key, val in true_state.items():
            if key in self.channels:
                measured[key] = self.channels[key].apply_channel_physics(
                    val,
                    t_elapsed_s=t_elapsed_s,
                    dt=dt,
                    casing_temp_k=casing_temp_k,
                    rng=self.rng,
                    reset_state=reset_state,
                )
            else:
                measured[key] = val
        return measured
