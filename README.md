# Control Systems Engineering — Furuta Pendulum on the Quanser QUBE-Servo 3

Coursework and special project for **Control Systems Engineering** (Chair of Applied
Mathematics, Bauhaus-Universität Weimar, summer semester 2026).

📝 **Write-up:** [Balancing a Furuta pendulum: from equations to real hardware](https://aben-bel.github.io/blog/furuta-pendulum/)

Goal: model, identify and control a rotary inverted (Furuta) pendulum on real
hardware — swing it up from hanging-down and stabilise it upright.

**On the real hardware** (recorded 1 July 2026): the pendulum swings up from hanging
and is held upright. Click the preview for the full 20-second video.

<a href="media/swingup-and-balance.mp4"><img src="media/swingup-preview.gif" alt="Furuta pendulum swinging up and balancing on the QUBE-Servo 3" width="220"></a>

![LQR vs MPC on hardware](lab04/final/data/report_lqr_vs_mpc.png)

## What's in here

| Folder | What it covers |
|---|---|
| `lab01/` | First steps talking to the QUBE-Servo 3 (motor, encoders) |
| `lab02/` | Simulating the nonlinear pendulum ODE (explicit Euler) |
| `lab03-simulation/` | A digital twin of the QUBE (`qube_sim.py`) and an interactive Furuta simulation |
| `lab03a-system-identification/` | Step/sine excitation experiments on the hardware and nonlinear least-squares parameter fitting |
| `lab04/exploration/` | Early hardware data collection, identification and balance attempts |
| `lab04/final/` | Final pipeline: collect → identify → balance (PID / LQR / MPC) → energy-based swing-up |
| `report/` | Special project report (19 pages) |

## Highlights

- **System identification** of the Furuta pendulum model from real encoder data
  (steps, sines, kick-decay) using `scipy.optimize.least_squares`.
- **Three balance controllers** compared on hardware: PID, LQR and MPC (cvxpy,
  horizon N = 8 at 200 Hz). LQR held the pendulum tighter (α std 0.16° vs 0.32° for MPC).
- **Swing-up** by pumping energy at the pendulum's natural frequency, then catching
  it with the LQR controller.
- **`FakeServo3`**: a drop-in simulator so every notebook also runs without hardware.

![Swing-up runs](lab04/final/data/report_swingup_runs.png)

## Running

The notebooks are [marimo](https://marimo.io) notebooks (plain `.py` files). See
[`lab04/final/README.md`](lab04/final/README.md) for setup.

```bash
cd lab04/final
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
marimo edit 03_balance_lqr.py
```

## Credits

`applied_maths_lab.py` (the `Servo3` hardware driver) was provided by the course.
Hardware: Quanser QUBE-Servo 3, Applied Mathematics Lab, Bauhaus-Universität Weimar.
