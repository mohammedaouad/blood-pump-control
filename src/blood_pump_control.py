"""
blood_pump_control.py

core functions for the blood pump project:
- transfer function identification (PT1/PT2)
- simulation using scipy lti
- PID controller with anti-windup
- ziegler-nichols tuning
- bode plot helper
"""

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.signal import lsim, lti, bode as scipy_bode
from scipy.signal import tf2ss, cont2discrete
from dataclasses import dataclass


# -------------------------------------------------------------------
# transfer function step responses (used for curve fitting)
# -------------------------------------------------------------------

def pt1_response(t, K, T):
    return K * (1 - np.exp(-t / T))


def pt2_response(t, K, T1, T2):
    if np.isclose(T1, T2):
        return K * (1 - (1 + t/T1) * np.exp(-t/T1))
    return K * (1 - (T1*np.exp(-t/T1) - T2*np.exp(-t/T2)) / (T1 - T2))


def pt1_tf(K, T):
    return lti([K], [T, 1])


def pt2_tf(K, T1, T2):
    return lti([K], [T1*T2, T1+T2, 1])


# -------------------------------------------------------------------
# identification
# -------------------------------------------------------------------

@dataclass
class IdentResult:
    block: str
    K: float
    T1: float
    T2: float
    model_type: str

    def __repr__(self):
        if self.model_type == "PT1":
            return f"{self.block}: K={self.K:.4f}  T={self.T1:.4f} s  [PT1]"
        return f"{self.block}: K={self.K:.4f}  T1={self.T1:.4f} s  T2={self.T2:.4f} s  [PT2]"


def identify_pt1(df, t_col, y_col):
    t = df[t_col].values
    y = df[y_col].values
    p0 = [y[-1], (t[-1]-t[0])/5]
    popt, _ = curve_fit(pt1_response, t, y, p0=p0, maxfev=8000)
    return IdentResult("block", popt[0], popt[1], None, "PT1")


def identify_pt2(df, t_col, y_col):
    t = df[t_col].values
    y = df[y_col].values
    t_total = t[-1] - t[0]
    p0 = [y[-1], t_total*0.3, t_total*0.45]
    bounds = ([0, 0.01, 0.01], [np.inf, t_total, t_total*2])
    popt, _ = curve_fit(
        lambda t, K, T1, T2: pt2_response(t, K, T1, T2),
        t, y, p0=p0, bounds=bounds, maxfev=20000
    )
    K, T1, T2 = popt
    if T1 > T2:
        T1, T2 = T2, T1
    return IdentResult("block", K, T1, T2, "PT2")


# -------------------------------------------------------------------
# cascade TF (multiply polynomials)
# -------------------------------------------------------------------

def cascade_tf(*systems):
    num = np.array([1.0])
    den = np.array([1.0])
    for sys in systems:
        num = np.polymul(num, sys.num)
        den = np.polymul(den, sys.den)
    return lti(num, den)


# -------------------------------------------------------------------
# simulation wrapper
# -------------------------------------------------------------------

def simulate(sys, U, T):
    _, Y, _ = lsim(sys, U, T)
    return Y


def pump(U, T, mdu, motor_pump):
    sys = cascade_tf(mdu, motor_pump)
    return simulate(sys, U, T)


def sensor(U, T, flow_sensor):
    return simulate(flow_sensor, U, T)


# -------------------------------------------------------------------
# input signal generators
# -------------------------------------------------------------------

def triangle_wave(T, freq, v_min=3.5, v_max=4.5):
    from scipy.signal import sawtooth
    tri = sawtooth(2*np.pi*freq*T, width=0.5)
    return v_min + (v_max - v_min) * (tri + 1) / 2


def jigsaw_wave(T, freq, v_min=0.0, v_max=12.0):
    from scipy.signal import sawtooth
    saw = sawtooth(2*np.pi*freq*T, width=1)
    return v_min + (v_max - v_min) * (saw + 1) / 2


def noisy_constant(T, mean=3.0, sigma=0.75, seed=0):
    rng = np.random.default_rng(seed)
    return np.full_like(T, mean) + rng.normal(0, sigma, T.shape)


def spike_signal(T, baseline=2.0, spike_val=30.0, interval=4.0, duration=0.1):
    U = np.full_like(T, baseline)
    dt = T[1] - T[0]
    w = max(1, int(duration/dt))
    for t0 in np.arange(interval, T[-1], interval):
        idx = np.searchsorted(T, t0)
        U[idx:idx+w] = spike_val
    return U


def square_sweep(T, f_start=1e-4, f_end=0.05, v_low=2.0, v_high=4.0):
    freqs = np.geomspace(f_start, f_end, len(T))
    phase = np.cumsum(2*np.pi*freqs*(T[1]-T[0]))
    return np.where(np.sin(phase) >= 0, v_high, v_low)


# -------------------------------------------------------------------
# PID controller - euler integration, anti-windup
# -------------------------------------------------------------------

class PIDController:
    """
    standard ISA form:  u = Kp*(e + 1/Ti*integral(e) + Td*de/dt)
    anti-windup via integrator clamping
    """

    def __init__(self, Kp, Ti, Td, u_min=0.0, u_max=12.0):
        self.Kp = Kp
        self.Ti = Ti
        self.Td = Td
        self.u_min = u_min
        self.u_max = u_max

    def simulate(self, setpoint, T, plant):
        dt = T[1] - T[0]
        N = len(T)
        y = np.zeros(N)
        u = np.zeros(N)
        integral = 0.0
        e_prev = 0.0

        # discretize plant
        A_c, B_c, C_c, D_c = tf2ss(plant.num, plant.den)
        sys_d = cont2discrete((A_c, B_c, C_c, D_c), dt, method="zoh")
        Ad, Bd = sys_d[0], sys_d[1].flatten()
        Cd, Dd = sys_d[2].flatten(), float(sys_d[3].flat[0])
        state = np.zeros(len(plant.den) - 1)

        for k in range(N):
            e = setpoint[k] - y[k]
            integral += e * dt
            de = (e - e_prev) / dt if k > 0 else 0.0
            e_prev = e

            u_raw = self.Kp * (e + integral/self.Ti + self.Td*de)
            u[k] = np.clip(u_raw, self.u_min, self.u_max)

            # anti-windup
            if u_raw != u[k]:
                integral -= e * dt

            if k < N-1:
                state = Ad @ state + Bd * u[k]
                y[k+1] = Cd @ state + Dd * u[k]

        return y, u


# -------------------------------------------------------------------
# ziegler-nichols tuning from frequency response
# -------------------------------------------------------------------

def ziegler_nichols_tune(plant, freq_range=(1e-3, 1e3), n_points=10000):
    w = np.geomspace(freq_range[0], freq_range[1], n_points)
    w_out, mag_dB, phase_deg = scipy_bode(plant, w=w)
    mag = 10**(mag_dB/20.0)

    # find phase crossover (-180 deg)
    crossings = np.where(np.diff(np.sign(phase_deg + 180)))[0]
    if len(crossings) == 0:
        raise RuntimeError("no phase crossover found")

    idx = crossings[0]
    w_pc = np.interp(-180, [phase_deg[idx+1], phase_deg[idx]], [w_out[idx+1], w_out[idx]])
    Ku = 1.0 / np.interp(w_pc, w_out, mag)
    Tu = 2*np.pi / w_pc

    # classic ZN formulas
    Kp = 0.6 * Ku
    Ti = 0.5 * Tu
    Td = 0.125 * Tu

    return Kp, Ti, Td


# -------------------------------------------------------------------
# bode for the open loop L(s) = C(s)*G(s)
# -------------------------------------------------------------------

def open_loop_bode(plant, Kp, Ti, Td, w=None):
    if w is None:
        w = np.geomspace(1e-3, 1e2, 2000)

    jw = 1j * w
    C = Kp * (1 + 1/(Ti*jw) + Td*jw)
    G = np.polyval(plant.num, jw) / np.polyval(plant.den, jw)

    L = C * G
    mag_dB = 20*np.log10(np.abs(L))
    phase_deg = np.angle(L, deg=True)

    return w, mag_dB, phase_deg
