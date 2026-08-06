import marimo

__generated_with = "0.23.6"
app = marimo.App(width="medium", app_title="01 — Collect")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import time
    import csv
    from pathlib import Path
    import matplotlib.pyplot as plt
    from applied_maths_lab import Servo3

    return Path, Servo3, np, plt, time


@app.cell
def _(Servo3, np, time):
    V_LIMIT = 1.2   # arm hits hinge above this; hard cap on every command

    def record(u_of_t, duration, sample_period=0.001):
        """Run one experiment. Command u_of_t(t) for `duration` seconds, log
        [t, V, theta, alpha] each tick. Returns Nx4 numpy array.

        V is clipped to ±V_LIMIT and the *clipped* value is logged — so the
        log always matches what the motor actually saw.
        """
        rows = []
        with Servo3() as servo:
            t0 = time.time()
            while True:
                t = time.time() - t0
                if t >= duration:
                    break
                V = float(np.clip(u_of_t(t), -V_LIMIT, V_LIMIT))
                servo.motor(V)
                theta = servo.read_encoder(0, 'radians')
                alpha = servo.read_encoder(1, 'radians')
                rows.append([t, V, theta, alpha])
                time.sleep(sample_period)
            servo.motor(0.0)
        return np.array(rows)

    return


@app.cell
def _(np):
    def step(V):
        """Constant voltage V for the whole duration."""
        def u(t):
            return V
        return u

    def sine(amplitude, frequency):
        """A·sin(2πft) — rich excitation across the frequency band."""
        def u(t):
            return amplitude * np.sin(2 * np.pi * frequency * t)
        return u

    def kick_decay(V, pulse_duration):
        """Pulse to V for [0, pulse_duration), then 0 — for pendulum free-decay."""
        def u(t):
            return V if t < pulse_duration else 0.0
        return u

    return kick_decay, sine, step


@app.cell
def _(kick_decay, sine, step):
    def staircase(levels, dwell):
        """Hold each voltage in `levels` for `dwell` seconds in sequence."""
        def u(t):
            i = int(t // dwell)
            return levels[min(i, len(levels) - 1)]
        return u

    EXPERIMENTS = [
        # Diagnostics — decide whether the paper's 8-param model is sufficient.
        {"name": "diag_spring_return",
         "u": kick_decay(0.5, 1.5),                                   # 0.5 V for 1.5 s, then 0 V
         "duration": 4.5, "settle": 1.0},
        {"name": "diag_staircase",
         "u": staircase([0.05, 0.10, 0.15, 0.20, 0.30, 0.50], dwell=1.0),
         "duration": 6.0, "settle": 1.0},

        # Steps — steady-state info for kg, Dr (and any restoring/static-friction terms)
        {"name": "step_+0.50V_3s", "u": step( 0.50), "duration": 3.0, "settle": 2.0},
        {"name": "step_-0.50V_3s", "u": step(-0.50), "duration": 3.0, "settle": 2.0},
        {"name": "step_+0.85V_3s", "u": step( 0.85), "duration": 3.0, "settle": 2.0},
        {"name": "step_-0.85V_3s", "u": step(-0.85), "duration": 3.0, "settle": 2.0},

        # Sines — A, E, arm↔pendulum coupling across the band
        {"name": "sine_0.4Hz_1.0V", "u": sine(1.0, 0.4), "duration": 5.0, "settle": 2.0},
        {"name": "sine_1.0Hz_1.0V", "u": sine(1.0, 1.0), "duration": 4.0, "settle": 2.0},
        {"name": "sine_2.0Hz_0.8V", "u": sine(0.8, 2.0), "duration": 3.0, "settle": 2.0},

        # Kick-decay — G, D, Dp from the pendulum's natural mode
        {"name": "kick_decay_10s", "u": kick_decay(1.2, 0.1), "duration": 10.0, "settle": 2.0},
    ]
    return


@app.cell
def _(mo):
    run_button = mo.ui.run_button(label="Run experiment batch")
    run_button
    return (run_button,)


@app.cell
def _(EXPERIMENTS, Path, np, record, run_button, time):
    from datetime import datetime

    recordings: dict = {}
    if run_button.value:
        _batch_dir = Path("data") / datetime.now().strftime("%Y%m%d_%H%M%S")
        _batch_dir.mkdir(parents=True, exist_ok=True)
        print(f"Saving to {_batch_dir}/")
        for _exp in EXPERIMENTS:
            _name = str(_exp["name"])
            _dur = float(_exp["duration"])
            _settle = float(_exp["settle"])
            print(f"Running {_name} ({_dur:.1f} s)…")
            _data = record(_exp["u"], _dur)
            recordings[_name] = _data
            np.savetxt(
                _batch_dir / f"{_name}.csv", _data,
                delimiter=",",
                header="time_s,u_v,arm_rad,pendulum_rad",
                comments="",
                fmt=("%.6f", "%.6f", "%.6f", "%.6f"),
            )
            time.sleep(_settle)
        print(f"Done — {len(recordings)} recordings in {_batch_dir}/")
    return (recordings,)


@app.cell
def _(plt, recordings):
    if not recordings:
        _fig, _ax = plt.subplots(figsize=(8, 1))
        _ax.text(0.5, 0.5, "No recordings yet — click 'Run experiment batch'",
                 ha="center", va="center")
        _ax.axis("off")
    else:
        _n = len(recordings)
        _fig, _axes = plt.subplots(_n, 3, figsize=(13, 2.2 * _n), squeeze=False)
        for _i, (_name, _data) in enumerate(recordings.items()):
            _t, _V, _theta, _alpha = _data[:, 0], _data[:, 1], _data[:, 2], _data[:, 3]

            _axes[_i, 0].plot(_t, _V, "r", lw=1.0)
            _axes[_i, 0].set_ylabel("V (V)")
            _axes[_i, 0].set_title(_name, fontsize=9)
            _axes[_i, 0].grid(alpha=0.3)

            _axes[_i, 1].plot(_t, _theta, lw=1.0)
            _axes[_i, 1].set_ylabel("θ arm (rad)")
            _axes[_i, 1].grid(alpha=0.3)

            _axes[_i, 2].plot(_t, _alpha, lw=1.0, color="tab:orange")
            _axes[_i, 2].set_ylabel("α pen (rad)")
            _axes[_i, 2].grid(alpha=0.3)

        for _ax in _axes[-1]:
            _ax.set_xlabel("time (s)")
        _fig.tight_layout()
    _fig
    return


if __name__ == "__main__":
    app.run()
