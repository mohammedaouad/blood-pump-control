"""
generate step response data for the three blocks
using the transfer function models i identified

run this first before anything else
"""

import numpy as np
import pandas as pd
from pathlib import Path


# parameters from my identification work
# MDU is PT1, motor+pump is PT2, sensor is PT1
TRUE_PARAMS = {
    "mdu":    {"K": 7.99,  "T": 0.38},
    "pump":   {"K": 0.20,  "T1": 3.82, "T2": 5.70},
    "sensor": {"K": 2.49,  "T": 0.14},
}

rng = np.random.default_rng(42)


def pt1_step(t, K, T):
    return K * (1 - np.exp(-t / T))


def pt2_step(t, K, T1, T2):
    # overdamped case, two real poles
    if np.isclose(T1, T2):
        return K * (1 - (1 + t/T1) * np.exp(-t/T1))
    return K * (1 - (T1*np.exp(-t/T1) - T2*np.exp(-t/T2)) / (T1 - T2))


def add_noise(y, snr_db=28):
    pwr = np.mean(y**2)
    noise_pwr = pwr / (10**(snr_db/10))
    return y + rng.normal(0, np.sqrt(noise_pwr), size=y.shape)


def gen_mdu():
    t = np.linspace(0, 40, 1000)
    p = TRUE_PARAMS["mdu"]
    y = pt1_step(t, p["K"], p["T"])
    y = add_noise(y, snr_db=24)
    return pd.DataFrame({"time_s": t, "voltage_V": y})


def gen_pump():
    t = np.linspace(0, 40, 1000)
    p = TRUE_PARAMS["pump"]
    y = pt2_step(t, p["K"], p["T1"], p["T2"])
    y = add_noise(y, snr_db=30)
    return pd.DataFrame({"time_s": t, "flow_lpm": y})


def gen_sensor():
    # sensor is much faster so shorter time window
    t = np.linspace(0, 1.0, 500)
    p = TRUE_PARAMS["sensor"]
    y = pt1_step(t, p["K"], p["T"])
    y = add_noise(y, snr_db=20)
    return pd.DataFrame({"time_s": t, "voltage_V": y})


def save_datasets(output_dir="data"):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    gen_mdu().to_csv(out / "step_response_mdu.csv", index=False)
    gen_pump().to_csv(out / "step_response_pump.csv", index=False)
    gen_sensor().to_csv(out / "step_response_sensor.csv", index=False)
    print(f"saved datasets to {out}/")


if __name__ == "__main__":
    save_datasets()
