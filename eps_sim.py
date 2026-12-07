"""Small simulated CubeSat electrical power system (EPS) telemetry generator.

All parameters are STATED ASSUMPTIONS for a generic two cell (2S) lithium ion pack.
Replace them with numbers from a real power budget or datasheet when you have one.
Faults (voltage sags, current spikes) are injected so there is ground truth to evaluate against.
The minimum voltage per operating mode is NOT defined here. That belongs to the Lean safety layer.
"""
import numpy as np
import pandas as pd

MODES = ["safe", "nominal", "payload", "eclipse"]

# ---- assumed parameters ----
N_CELLS = 2
CELL_SOC = np.array([0.0, 0.1, 0.5, 0.9, 1.0])
CELL_OCV_V = np.array([3.0, 3.5, 3.8, 4.05, 4.2])   # open circuit voltage per cell
CAPACITY_MAH = 2600.0
R_PACK_OHM = 0.15
LOAD_MA = {"safe": 150.0, "nominal": 400.0, "payload": 900.0, "eclipse": 400.0}
SOLAR_MA = 1000.0                                    # average charging current in sunlight
ORBIT_MIN, ECLIPSE_MIN = 95, 35


def simulate_eps(n_steps, dt_s=10, seed=0, faults=True, n_faults=6):
    """Returns a DataFrame with t, mode, voltage_mv, current_ma, temp_dc (tenths of a degree C), fault."""
    rng = np.random.default_rng(seed)
    orbit, ecl = int(ORBIT_MIN * 60 / dt_s), int(ECLIPSE_MIN * 60 / dt_s)
    phase = np.arange(n_steps) % orbit
    in_ecl = phase >= orbit - ecl

    mode = np.where(in_ecl, "eclipse", "nominal").astype(object)
    mode[(~in_ecl) & (phase >= 100) & (phase < 250)] = "payload"
    for _ in range(max(1, n_steps // (orbit * 4))):          # occasional safe mode episodes
        s = int(rng.integers(0, n_steps - 60))
        mode[s:s + int(rng.integers(30, 60))] = "safe"

    load = np.array([LOAD_MA[m] for m in mode]) + rng.normal(0, 15, n_steps)
    solar = np.where(in_ecl, 0.0, SOLAR_MA)

    voltage = np.empty(n_steps)
    temp = np.empty(n_steps)
    soc, temp_c = 0.8, 18.0
    for t in range(n_steps):
        i_batt = load[t] - solar[t]                          # mA, positive = discharging
        soc = float(np.clip(soc - i_batt * dt_s / 3600 / CAPACITY_MAH, 0.05, 1.0))
        ocv = N_CELLS * np.interp(soc, CELL_SOC, CELL_OCV_V)
        voltage[t] = (ocv - i_batt / 1000 * R_PACK_OHM) * 1000 + rng.normal(0, 5)   # mV
        target = 12 + (0 if in_ecl[t] else 10) + 0.006 * load[t]
        temp_c += (target - temp_c) * dt_s / 600             # first order thermal lag
        temp[t] = temp_c + rng.normal(0, 0.1)

    current = load.copy()
    fault = np.zeros(n_steps, dtype=int)
    if faults:
        starts = np.sort(rng.choice(np.arange(300, n_steps - 100), n_faults, replace=False))
        for k, s in enumerate(starts):
            dur = int(rng.integers(20, 60))
            e = min(s + dur, n_steps)
            if k % 2 == 0:                                   # voltage sag
                depth = rng.uniform(700, 1200)
                ramp = np.minimum(1.0, np.arange(e - s) / 5)
                voltage[s:e] -= depth * ramp
            else:                                            # current spike with heating
                current[s:e] *= 2.5
                temp[s:e] += 5.0
            fault[s:e] = 1

    return pd.DataFrame({
        "t": np.arange(n_steps),
        "mode": mode,
        "voltage_mv": voltage.round().astype(int),
        "current_ma": current.round().astype(int),
        "temp_dc": (temp * 10).round().astype(int),
        "fault": fault,
    })


def feature_matrix(df):
    """Model input. Column 0 (voltage) is the value the LSTM predicts; the rest are context."""
    onehot = np.column_stack([(df["mode"] == m).astype(float) for m in MODES])
    return np.column_stack([df["voltage_mv"], df["current_ma"], df["temp_dc"], onehot]).astype(float)
