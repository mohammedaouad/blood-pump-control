# blood-pump-control

Control system for an implantable centrifugal blood pump. The pump is fully sealed once implanted so the controller has to work reliably without any mechanical adjustments. The goal is to keep blood flow stable between 2-6 l/min using a PID loop.

The system has three blocks in series:
- **MDU** (motor driver unit) — converts the PID output into a voltage signal
- **Motor + Pump** — the mechanical part, converts voltage into flow
- **Flow sensor** — measures the output and feeds it back

---

## what this project does

1. Generates step-response data for each block (PT1/PT2 models with noise)
2. Identifies transfer function parameters by fitting the data with `scipy.optimize.curve_fit`
3. Builds the full open-loop model by cascading the three blocks
4. Tunes a PID controller automatically using Ziegler-Nichols
5. Tests the closed-loop system with different inputs (step, triangle, sawtooth, noise, spikes)
6. Checks stability with a Bode plot and finds the bandwidth limit with a frequency sweep

---

## results

### identification — measured vs fitted model
![identification](figures/01_system_identification.png)

### open-loop pump response to triangle and sawtooth inputs
![open loop](figures/02_openloop_pump_response.png)

### sensor response to noise and spike disturbances
![sensor](figures/03_sensor_disturbances.png)

### closed-loop step response with PID
![step response](figures/04_closedloop_step.png)

### closed-loop with physiological input scenarios
![physiological](figures/05_closedloop_physiological.png)

### bode plot
![bode](figures/06_bode_plot.png)

### bandwidth sweep
![bandwidth](figures/07_bandwidth_sweep.png)

---

## identified parameters

| block | model | K | time constants |
|---|---|---|---|
| MDU | PT1 | 7.99 V | T = 0.38 s |
| Motor + Pump | PT2 | 0.20 l/min | T1 = 3.82 s, T2 = 5.70 s |
| Flow Sensor | PT1 | 2.49 V | T = 0.14 s |

The motor+pump block is the slowest part and limits how fast the system can respond. The sensor reacts quickly but is sensitive to noise — in a real implant you would add a low-pass filter before the feedback signal.

The auto-tuned PID (Z-N, with 35% Kp reduction for stability) gives less than 5% overshoot on a step input and tracks slow physiological changes well. Above ~0.01 Hz the pump can't keep up due to its mechanical inertia.

---

## how to run

```bash
pip install -r requirements.txt
python run_analysis.py
```

or open the notebook:

```bash
jupyter notebook notebooks/blood_pump_analysis.ipynb
```

---

## project structure

```
blood-pump-control/
├── data/               # generated CSV datasets
├── figures/            # output plots
├── notebooks/          # jupyter notebook walkthrough
├── src/
│   ├── data_generator.py       # synthetic step response generation
│   └── blood_pump_control.py   # identification, simulation, PID, bode
├── run_analysis.py     # runs everything end to end
└── requirements.txt
```

---

## dependencies

numpy, scipy, pandas, matplotlib, jupyter
