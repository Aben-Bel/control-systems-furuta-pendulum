# Lab 04 — Furuta Pendulum (Quanser QUBE Servo 3)

Control Systems lab: system identification and balance control of the rotary
inverted (Furuta) pendulum, from data collection through swing-up.

All notebooks are [marimo](https://marimo.io) notebooks (plain `.py` files).

## Files

| File | Purpose |
|---|---|
| `01_collect.py` | Collect identification data on the real QUBE (steps, sines, kick-decay, diagnostics) |
| `02_identify.py` | Fit the Furuta pendulum model parameters from the collected data |
| `03_balance_pid.py` | Balance controller — PID (pendulum + arm terms) |
| `03_balance_lqr.py` | Balance controller — LQR |
| `03_balance_mpc.py` | Balance controller — MPC (cvxpy) |
| `04_balance_swing_up.py` | Energy-based swing-up + balance catch |
| `applied_maths_lab.py` | `Servo3` driver for the real QUBE hardware (course-provided) |
| `fake_servo3.py` | `FakeServo3` — drop-in fixed-step simulator of the QUBE |
| `data/20260609_103330/` | Recorded identification batch + `identified_params.json` |

## Setup

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

Please make sure `applied_maths_lab.py` can successfully be imported by making sure you installed the driver. Guide is already present in the `applied_maths_lab.py` file.

`quanser-api` is only required for the real hardware; every notebook can also
run against the included simulator (`FakeServo3`).

## Running

```bash
marimo edit 03_balance_lqr.py    # or any other notebook
```

Run from this directory: the notebooks look up `data/<batch>/identified_params.json`
(most recent batch) for the model parameters and write recordings to `data/control/`.