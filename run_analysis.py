"""
run_analysis.py

runs the full pipeline:
1. generate data
2. identify system blocks
3. simulate open loop
4. tune PID and test closed loop
5. bode plot + bandwidth sweep

figures go to figures/
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from data_generator import save_datasets
from blood_pump_control import (
    identify_pt1, identify_pt2,
    pt1_tf, pt2_tf, cascade_tf,
    PIDController, ziegler_nichols_tune, open_loop_bode,
    triangle_wave, jigsaw_wave, noisy_constant, spike_signal, square_sweep,
    simulate, pt1_response, pt2_response,
)

FIGURES = Path("figures")
FIGURES.mkdir(exist_ok=True)
DATA = Path("data")

plt.rcParams.update({
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# generate data
print("Generating synthetic datasets …")
save_datasets(str(DATA))

df_mdu    = pd.read_csv(DATA / "step_response_mdu.csv")
df_pump   = pd.read_csv(DATA / "step_response_pump.csv")
df_sensor = pd.read_csv(DATA / "step_response_sensor.csv")


# identify
print("── Identifying system blocks …")

res_mdu    = identify_pt1(df_mdu,    "time_s", "voltage_V");  res_mdu.block = "MDU"
res_pump   = identify_pt2(df_pump,   "time_s", "flow_lpm");   res_pump.block = "Motor+Pump"
res_sensor = identify_pt1(df_sensor, "time_s", "voltage_V");  res_sensor.block = "Flow Sensor"

for r in (res_mdu, res_pump, res_sensor):
    print(" ", r)

tf_mdu    = pt1_tf(res_mdu.K,    res_mdu.T1)
tf_pump   = pt2_tf(res_pump.K,   res_pump.T1, res_pump.T2)
tf_sensor = pt1_tf(res_sensor.K, res_sensor.T1)
tf_plant  = cascade_tf(tf_mdu, tf_pump, tf_sensor)


# fig 1 - identification
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

panels = [
    (df_mdu,    "time_s", "voltage_V", res_mdu,    "Voltage [V]",  "MDU (PT1)"),
    (df_pump,   "time_s", "flow_lpm",  res_pump,   "Flow [l/min]", "Motor + Pump (PT2)"),
    (df_sensor, "time_s", "voltage_V", res_sensor, "Voltage [V]",  "Flow Sensor (PT1)"),
]
for ax, (df, tc, yc, res, ylabel, title) in zip(axes, panels):
    t, y = df[tc].values, df[yc].values
    ax.plot(t, y, ".", ms=2, alpha=0.5, label="measured")
    y_fit = pt1_response(t, res.K, res.T1) if res.model_type == "PT1" \
            else pt2_response(t, res.K, res.T1, res.T2)
    lbl = f"K={res.K:.2f}, T={res.T1:.3f}s" if res.model_type == "PT1" \
          else f"K={res.K:.2f}, T1={res.T1:.2f}s, T2={res.T2:.2f}s"
    ax.plot(t, y_fit, lw=2, label=lbl)
    ax.set_title(title)
    ax.set_xlabel("time [s]")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8)

plt.tight_layout()
fig.savefig(FIGURES / "01_system_identification.png", dpi=120, bbox_inches="tight")
plt.close()
print("  Saved 01_system_identification.png")


# fig 2 - open loop pump response
print("── Open-loop simulations …")

T50 = np.linspace(0, 50, 5000)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

ax = axes[0]
for freq, ls in zip([0.002, 0.02, 0.2], ["-", "--", "-."]):
    U = triangle_wave(T50, freq)
    Y = simulate(cascade_tf(tf_mdu, tf_pump), U, T50)
    ax.plot(T50, Y, ls=ls, label=f"{freq} Hz")
ax.set_title("triangle wave input")
ax.set_xlabel("time [s]"); ax.set_ylabel("flow [l/min]")
ax.legend(title="frequency")

ax = axes[1]
for freq, ls in zip([0.001, 0.01, 0.1], ["-", "--", "-."]):
    U = jigsaw_wave(T50, freq)
    Y = simulate(cascade_tf(tf_mdu, tf_pump), U, T50)
    ax.plot(T50, Y, ls=ls, label=f"{freq} Hz")
ax.set_title("sawtooth wave input")
ax.set_xlabel("time [s]"); ax.set_ylabel("flow [l/min]")
ax.legend(title="frequency")

plt.tight_layout()
fig.savefig(FIGURES / "02_openloop_pump_response.png", dpi=120, bbox_inches="tight")
plt.close()
print("  Saved 02_openloop_pump_response.png")


# fig 3 - sensor disturbances
T_s = np.linspace(0, 50, 5000)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

ax = axes[0]
U_n = noisy_constant(T_s, mean=3.0, sigma=0.75)
Y_n = simulate(tf_sensor, U_n, T_s)
ax.plot(T_s, U_n, alpha=0.4, lw=0.8, label="noisy input")
ax.plot(T_s, Y_n, lw=1.5, label="sensor output")
ax.axhline(3.0, color="k", ls=":", lw=1)
ax.set_title("gaussian noise test")
ax.set_xlabel("time [s]"); ax.set_ylabel("flow [l/min]")
ax.legend()

ax = axes[1]
U_sp = spike_signal(T_s)
Y_sp = simulate(tf_sensor, U_sp, T_s)
ax.plot(T_s, U_sp, alpha=0.4, lw=0.8, label="spike input")
ax.plot(T_s, Y_sp, lw=1.5, label="sensor output")
ax.set_title("spike disturbance test")
ax.set_xlabel("time [s]"); ax.set_ylabel("flow [l/min]")
ax.legend()

plt.tight_layout()
fig.savefig(FIGURES / "03_sensor_disturbances.png", dpi=120, bbox_inches="tight")
plt.close()
print("  Saved 03_sensor_disturbances.png")


# PID tuning
print("── PID auto-tuning (Ziegler-Nichols) …")

Kp, Ti, Td = ziegler_nichols_tune(tf_plant)
print(f"  Z-N result:  Kp={Kp:.4f}  Ti={Ti:.4f} s  Td={Td:.4f} s")

# de-rate a bit to reduce overshoot
Kp *= 0.65

pid = PIDController(Kp, Ti, Td)


# fig 4 - step response
T_step = np.linspace(0, 60, 6000)
sp = np.where(T_step >= 2.0, 4.0, 0.0)
y_cl, u_cl = pid.simulate(sp, T_step, tf_plant)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
ax1.plot(T_step, sp, "k--", lw=1.2, label="setpoint 4 l/min")
ax1.plot(T_step, y_cl, lw=2, label="output")
ax1.set_ylabel("flow [l/min]"); ax1.legend()
ax1.set_title(f"closed-loop step response  (Kp={Kp:.3f}, Ti={Ti:.2f}s, Td={Td:.3f}s)")
ax2.plot(T_step, u_cl, lw=1.5, color="tab:orange")
ax2.set_xlabel("time [s]"); ax2.set_ylabel("control signal [V]")

plt.tight_layout()
fig.savefig(FIGURES / "04_closedloop_step.png", dpi=120, bbox_inches="tight")
plt.close()
print("  Saved 04_closedloop_step.png")


# fig 5 - physiological inputs
print("── Closed-loop physiological scenarios …")

T_p = np.linspace(0, 50, 5000)
scenarios = {
    "triangle 0.02 Hz":  triangle_wave(T_p, 0.02, v_min=2.0, v_max=5.0),
    "sawtooth 0.01 Hz":  jigsaw_wave(T_p, 0.01, v_min=2.0, v_max=5.0),
    "noise":             noisy_constant(T_p, mean=3.0, sigma=0.4),
    "spikes":            spike_signal(T_p, baseline=3.0, spike_val=8.0, interval=6.0),
}

fig, axes = plt.subplots(2, 2, figsize=(13, 9))
for ax, (label, sp_in) in zip(axes.flat, scenarios.items()):
    y_out, _ = pid.simulate(sp_in, T_p, tf_plant)
    ax.plot(T_p, sp_in, alpha=0.45, lw=1.2, label="setpoint")
    ax.plot(T_p, y_out, lw=2, label="output")
    ax.set_title(label)
    ax.set_xlabel("time [s]"); ax.set_ylabel("flow [l/min]")
    ax.legend(fontsize=8)

plt.tight_layout()
fig.savefig(FIGURES / "05_closedloop_physiological.png", dpi=120, bbox_inches="tight")
plt.close()
print("  Saved 05_closedloop_physiological.png")


# fig 6 - bode plot
print("── Bode plot …")

w, mag_dB, phase_deg = open_loop_bode(tf_plant, Kp, Ti, Td)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
ax1.semilogx(w, mag_dB, lw=2)
ax1.axhline(0, color="k", ls="--", lw=0.8)
ax1.set_ylabel("magnitude [dB]")
ax1.set_title("bode plot - open loop with PID")

ax2.semilogx(w, phase_deg, lw=2)
ax2.axhline(-180, color="k", ls="--", lw=0.8)
ax2.set_xlabel("frequency [rad/s]"); ax2.set_ylabel("phase [deg]")

plt.tight_layout()
fig.savefig(FIGURES / "06_bode_plot.png", dpi=120, bbox_inches="tight")
plt.close()
print("  Saved 06_bode_plot.png")


# fig 7 - bandwidth sweep
print("── Bandwidth sweep …")

T_bw = np.linspace(0, 2000, 40000)
sp_bw = square_sweep(T_bw, f_start=5e-5, f_end=0.02)
y_bw, _ = pid.simulate(sp_bw, T_bw, tf_plant)

fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(T_bw, sp_bw, alpha=0.4, lw=0.8, label="square sweep")
ax.plot(T_bw, y_bw, lw=1.5, label="system output")
ax.set_xlabel("time [s]"); ax.set_ylabel("flow [l/min]")
ax.set_title("bandwidth test - variable frequency square wave")
ax.legend()
plt.tight_layout()
fig.savefig(FIGURES / "07_bandwidth_sweep.png", dpi=120, bbox_inches="tight")
plt.close()
print("  Saved 07_bandwidth_sweep.png")

print("\ndone")
