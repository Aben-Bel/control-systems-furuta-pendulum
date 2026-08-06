# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo>=0.23.3",
#     "matplotlib>=3.11.0",
#     "numpy>=2.4.6",
#     "scipy>=1.17.1",
# ]
# ///

import marimo

__generated_with = "0.23.9"
app = marimo.App(width="medium", app_title="03 — Balance")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import time
    import json
    from pathlib import Path
    import matplotlib.pyplot as plt
    from scipy.linalg import solve_continuous_are, solve_discrete_are
    from applied_maths_lab import Servo3
    from fake_servo3 import FakeServo3

    return Path, Servo3, json, mo, np, solve_discrete_are, time


@app.cell
def _():
    import subprocess, sys
    _r = subprocess.run(
        ["uv", "pip", "install", "--python", sys.executable, "--upgrade",
            "--find-links", "/opt/quanser/python",
            "/opt/quanser/python/quanser_api-2025.10.20-py2.py3-none-any.whl"],
        capture_output=True, text=True,
    )
    print(_r.stdout)
    print(_r.stderr)

    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 03 — Balance (LQR)

    Shared utilities (`derivative`, `clip`)
    """)
    return


@app.cell
def _():
    def derivative(previous_value, value, dt):
        """Backward-difference derivative. Returns 0 on the very first tick."""
        if previous_value is None or dt <= 0:
            return 0.0
        return (value - previous_value) / dt

    def clip(value, limit):
        """Limit value to [-limit, +limit]."""
        if value >  limit: return  limit
        if value < -limit: return -limit
        return value

    return (clip,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1 — Load identified parameters

    Pull the most recent batch in `data/` that has an `identified_params.json`
    (produced by `02_identify`). Unpack the 8 aggregate parameters into named
    variables so downstream cells can reference them directly.
    """)
    return


@app.cell
def _(Path, json):
    _batches = sorted(
        p for p in Path("data").iterdir()
        if p.is_dir() and (p / "identified_params.json").exists()
    )
    if _batches:
        params_dir = _batches[-1]
        with open(params_dir / "identified_params.json") as _f:
            params = json.load(_f)
        # 10-key JSON → collapse to 8-aggregate (paper eqs. 39-40, Lm → 0)
        if "kg" not in params and "Km" in params and "Rm" in params:
            params = {**params,
                      "kg": params["Km"] / params["Rm"],
                      "Dr": params["Dr"] + params["Km"] ** 2 / params["Rm"]}
        A  = params["A"]
        B  = params["B"]
        D  = params["D"]
        E  = params["E"]
        G  = params["G"]
        Dr = params["Dr"]
        Dp = params["Dp"]
        kg = params["kg"]
        print(f"Loaded params from {params_dir}/identified_params.json")
        for _n in ["A", "B", "D", "E", "G", "Dr", "Dp", "kg"]:
            print(f"  {_n:<3} = {params[_n]:+.4e}")
    else:
        params_dir = None
        params = None
        A = B = D = E = G = Dr = Dp = kg = None
        print("No identified_params.json found in any data/ batch.")
    return A, D, Dp, Dr, E, G, kg


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 1.1 — Sanity-check encoders

    Hold the pose you intend to be `α = 0` (**pendulum upright**, arm at home).
    Click the button — motor stays off, we print the current encoder readings.
    Both should be near zero.
    """)
    return


@app.cell
def _(mo):
    check_button = mo.ui.run_button(label="Check encoders (2 s)")
    check_button
    return (check_button,)


@app.cell
def _(Servo3, check_button):
    if check_button.value:
        with Servo3() as servo:
            servo.motor(0.0)
            arm = servo.read_encoder(0, "radians")
            pen = servo.read_encoder(1, "radians")
        print(f"arm θ = {arm:+.4f} rad")
        print(f"pen α = {pen:+.4f} rad")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2 — Linearise around upright

    Paper Section 6.1, eq. (37), at $\theta_{1e}=0$, $\theta_{2e}=\pi$,
    $\dot\theta_{1e}=\dot\theta_{2e}=0$. Motor in quasi-static limit
    (paper eqs. 39–40 with $L_m \to 0$ → $k_g = K_m/R_m$,
    $D_r = b_1 + K_m^2/R_m$).

    State: $x = [\theta_1,\ \theta_2,\ \dot\theta_1,\ \dot\theta_2]^\top$.
    Input: $V$.

    $\det = A D - E^2$.

    $$A_{\rm lin} = \begin{bmatrix}
    0 & 0 & 1 & 0 \\
    0 & 0 & 0 & 1 \\
    0 & GE/\det & -D_r D/\det & -D_p E/\det \\
    0 & GA/\det & -D_r E/\det & -D_p A/\det
    \end{bmatrix}, \quad
    B_{\rm lin} = \begin{bmatrix} 0 \\ 0 \\ k_g D/\det \\ k_g E/\det \end{bmatrix}$$
    """)
    return


@app.cell
def _(np):
    def linearize_upright(A, D, E, G, Dr, Dp, kg):
        """
        Linearise the Furuta dynamics around the upright equilibrium,
        following Cazzolato & Prime eq. (37). Returns (A_lin, B_lin).

        State: δx = [θ, α-π, θ̇, α̇]   (4-D)
        Input: V (motor voltage, via quasi-static motor τ = kg·V)
        """
        det = A * D - E**2
        A_lin = np.array([
            [0.0, 0.0,           1.0,           0.0],
            [0.0, 0.0,           0.0,           1.0],
            [0.0, G * E / det,  -Dr * D / det, -Dp * E / det],
            [0.0, G * A / det,  -Dr * E / det, -Dp * A / det],
        ])
        B_lin = np.array([
            [0.0],
            [0.0],
            [kg * D / det],
            [kg * E / det],
        ])
        return A_lin, B_lin

    return (linearize_upright,)


@app.cell
def _(A, D, Dp, Dr, E, G, kg, linearize_upright, np):
    A_lin = None
    B_lin = None
    if A is not None:
        A_lin, B_lin = linearize_upright(A, D, E, G, Dr, Dp, kg)
        print(f"det = A·D − E² = {A * D - E**2:+.4e}")
        print("\nA_lin =")
        print(A_lin)
        print(f"\nB_lin = {B_lin.flatten()}")
        print(f"\neigenvalues of A_lin: {np.linalg.eigvals(A_lin)}")
    else:
        print("(no params loaded — run 02_identify first)")
    return A_lin, B_lin


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3 — LQR design

    Control law: $u = -K\,\delta x$, with $K$ chosen to minimise
    $\int (\delta x^\top Q\,\delta x + R u^2)\,dt$. Solve the continuous
    algebraic Riccati equation

    $$A_{\rm lin}^\top P + P\,A_{\rm lin} - P\,B_{\rm lin}\,R^{-1}\,B_{\rm lin}^\top\,P + Q = 0$$

    then $K = R^{-1} B_{\rm lin}^\top P$.

    `Q = diag(q_θ, q_α, q_θ̇, q_α̇)` weights how much we punish each state's
    deviation; `R` punishes voltage. We start with the pendulum **heavily**
    prioritised — if it tips, the rest doesn't matter — and a modest penalty on
    arm velocity to suppress runaway.
    """)
    return


@app.cell
def _(np, solve_discrete_are):
    def lqr_gain(Ad, Bd, Q, R):
        """Discrete LQR: solve the discrete Riccati equation; return K so
        u = -K x is optimal for x_{k+1} = Ad x + Bd u."""
        P = solve_discrete_are(Ad, Bd, Q, R)
        return (np.linalg.inv(R + Bd.T @ P @ Bd) @ (Bd.T @ P @ Ad)).flatten()

    return (lqr_gain,)


@app.cell
def _(A_lin, B_lin, lqr_gain, np):
    from scipy.linalg import expm as _expm

    K = None
    if A_lin is not None and B_lin is not None:
        Ts = 0.005        # discretise at the measured loop period

        # exact zero-order-hold discretisation (Van Loan):
        # expm([[A, B], [0, 0]]·Ts) = [[Ad, Bd], [0, I]]
        _n = A_lin.shape[0]
        _M = np.zeros((_n + 1, _n + 1))
        _M[:_n, :_n] = A_lin * Ts
        _M[:_n, _n:] = B_lin * Ts
        _Md = _expm(_M)
        Ad = _Md[:_n, :_n]
        Bd = _Md[:_n, _n:]

        Q = np.diag([120.0, 1.0, 5.0, 5.0])
        R = np.array([[150.0]])
        K = lqr_gain(Ad, Bd, Q, R)
        A_closed = Ad - Bd @ K.reshape(1, -1)
        print(f"Ts = {Ts*1e3:.1f} ms")
        print(f"K = {K}")
        print(f"closed-loop |eig(Ad-Bd·K)| = {np.abs(np.linalg.eigvals(A_closed))}")
    return (K,)


@app.cell
def _(np):
    def make_kalman_filter(A_lin, B_lin, H, Q, R, P0):
        """Textbook discrete Kalman filter — the Wikipedia predict/update.

        Carries the error covariance P between calls. Each tick (live loop
        dt, so F is time-varying):

            F  = I + A_lin·dt        (Euler-discretised transition)
            Bd = B_lin·dt
          predict:  x⁻ = F x + Bd·u
                    P⁻ = F P Fᵀ + Q
          update (z = [theta, alpha]):
                    y  = z − H x⁻                 (innovation)
                    S  = H P⁻ Hᵀ + R
                    Kk = P⁻ Hᵀ S⁻¹                (Kalman gain)
                    x  = x⁻ + Kk y
                    P  = (I − Kk H) P⁻

        step(x_hat, theta, alpha, u, dt) → updated 4-state estimate.
        """
        I = np.eye(A_lin.shape[0])
        P = [P0.copy()]                       # covariance, carried across calls
        def step(x_hat, theta, alpha, u, dt):
            F  = I + A_lin * dt
            Bd = B_lin.flatten() * dt
            # predict
            x_pred = F @ x_hat + Bd * u
            P_pred = F @ P[0] @ F.T + Q
            # update
            z  = np.array([theta, alpha])
            y  = z - H @ x_pred
            S  = H @ P_pred @ H.T + R
            Kk = P_pred @ H.T @ np.linalg.inv(S)
            x_new = x_pred + Kk @ y
            P[0] = (I - Kk @ H) @ P_pred
            return x_new
        return step

    return (make_kalman_filter,)


@app.cell
def _(A_lin, B_lin, make_kalman_filter, np):
    balance_observer = None
    if A_lin is not None:
        H_meas = np.array([[1.0, 0.0, 0.0, 0.0],     # measure theta
                           [0.0, 1.0, 0.0, 0.0]])     # measure alpha
        Q_kf = np.diag([1e-6, 1e-6, 1e-2, 1e-2])     # process noise (model trust)
        R_kf = np.diag([1e-5, 1e-5])                 # encoder measurement noise
        P0   = np.eye(4)                             # initial covariance
        balance_observer = make_kalman_filter(A_lin, B_lin, H_meas,
                                              Q_kf, R_kf, P0)
    return (balance_observer,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4 — Controller loop

    Open Servo3 — user holds pendulum **upright** at this moment, encoders zero
    at that pose so $\delta x = [\theta,\ \alpha,\ \dot\theta,\ \dot\alpha]$ is
    read directly. Each tick: read encoders, estimate velocities by backward
    difference, apply $u = -K\,\delta x$. `u_max` clips the command as a motor
    safety cap.
    """)
    return


@app.cell
def _(clip, np, time):
    def run_lqr(machine, K, observer, duration=10.0, u_max=10.0,
                sample_period=0.001):
        """
        Run the LQR controller: u = -K · x.

        `machine` has the Servo3 interface — pass the real `Servo3()` for
        hardware or a `FakeServo3(...)` to run the same loop in simulation.
        Velocities come from the Kalman observer.

        Returns one row per tick: [time, theta, alpha, theta_dot, alpha_dot, u]
        where the velocity columns are whatever the chosen estimator produced.
        """
        log_rows = []
        previous_time  = None
        previous_theta = None
        previous_alpha = None
        x_hat          = None      # the observer's running estimate
        previous_u     = 0.0       # input applied over the last tick
        # A fixed-step `FakeServo3` exposes `.dt`/`.t`: read its virtual clock so
        # the run is deterministic and any timing jitter flows through to the
        # observer. The real `Servo3()` has neither, so it keeps wall-clock time
        # + real-time `sleep` unchanged.
        fixed_dt = getattr(machine, "dt", None)

        with machine as servo:
            servo.motor(0.0)
            servo.LED(green=1.0)
            start_time = time.time()

            while True:
                t = servo.t if fixed_dt else time.time() - start_time
                if t >= duration:
                    break

                theta = servo.read_encoder(0, "radians")
                alpha = servo.read_encoder(1, "radians")
                dt = (t - previous_time) if previous_time is not None else 0.0

                # filter way: let the observer reconstruct the velocities
                if x_hat is None:
                    x_hat = np.array([theta, alpha, 0.0, 0.0])
                else:
                    x_hat = observer(x_hat, theta, alpha, previous_u, dt)
                state = x_hat

                previous_time  = t
                previous_theta = theta
                previous_alpha = alpha

                u_lqr = float(-K @ state)

                u = clip(u_lqr, u_max)
                servo.motor(u)

                log_rows.append([t, dt, theta, alpha,
                                 float(state[2]), float(state[3]),
                                 u_lqr, u])
                if not fixed_dt:
                    time.sleep(sample_period)

            servo.motor(0.0)

        return np.array(log_rows)

    return (run_lqr,)


@app.cell
def _(mo):
    balance_button = mo.ui.run_button(label="Run balance (10 s)")
    balance_button
    return (balance_button,)


@app.cell
def _(K, Path, Servo3, balance_button, balance_observer, np, run_lqr):
    if balance_button.value and K is not None:
        # SIM: start ~10° off upright; encoders zero at upright (like hardware)
        # machine = FakeServo3(params, x0=(0.0, np.pi - np.radians(20.0), 0.0, 0.0),
                            #  zero=(0.0, np.pi, 0.0, 0.0))
        machine = Servo3()                          
        balance_log = run_lqr(machine, K, observer=balance_observer)   # filter way
        # ground-truth clean readings, if the machine is a FakeServo3
        _truth = getattr(machine, "true_log", None)
        _hdr = "t,dt,theta,alpha,theta_dot,alpha_dot,u_lqr,u"
        if _truth:
            _tr = np.array(_truth)
            _n = min(len(balance_log), len(_tr))
            balance_log = np.column_stack(
                [balance_log[:_n], _tr[:_n, 0], _tr[:_n, 1]])
            _hdr += ",theta_true,alpha_true"
        from datetime import datetime as _dt
        Path("data/control").mkdir(parents=True, exist_ok=True)
        _path = f"data/control/balance_{_dt.now():%Y%m%d_%H%M%S}.csv"
        np.savetxt(_path, balance_log, delimiter=",", comments="", header=_hdr)
        print(f"Recorded {len(balance_log)} samples over {balance_log[-1, 0]:.2f} s")
        print(f"saved → {_path}")
    else:
        balance_log = None
    return (balance_log,)


@app.cell
def _(Path, balance_log, mo, np):
    import matplotlib.pyplot as _plt

    _ = balance_log   # re-plot whenever a new run is recorded
    _csvs = list(Path("data/control").glob("balance_*.csv"))
    mo.stop(not _csvs, mo.md("*No recording in data/control/ yet.*"))

    # newest recording whose header width matches its data width — skip any
    # stale/corrupt CSV (e.g. a header naming a column the data row lacks)
    _latest = _names = _col = _d = None
    for _p in sorted(_csvs, key=lambda p: p.stat().st_mtime, reverse=True):
        _nm = open(_p).readline().strip().split(",")
        _dd = np.loadtxt(_p, delimiter=",", skiprows=1)
        if _dd.ndim == 2 and _dd.shape[1] == len(_nm):
            _latest, _names = _p, _nm
            _col = {n: i for i, n in enumerate(_nm)}
            _d = _dd
            break
    mo.stop(_latest is None, mo.md("*No consistent recording yet — re-run balance.*"))
    _t = _d[:, _col["t"]]
    _theta = _d[:, _col["theta"]]
    _alpha = _d[:, _col["alpha"]]
    _u = _d[:, _col["u"]]
    _has_true = "alpha_true" in _col
    _theta_true = _d[:, _col["theta_true"]] if _has_true else None
    _alpha_true = _d[:, _col["alpha_true"]] if _has_true else None

    _fig, _ax = _plt.subplots(3, 1, figsize=(9, 7), sharex=True)
    if _has_true:
        _ax[0].plot(_t, np.degrees(_alpha), color="0.75", lw=0.8,
                    label="measured (noisy)")
        _ax[0].plot(_t, np.degrees(_alpha_true), color="C0", lw=1.3, label="true")
        _ax[0].legend(fontsize=8)
    else:
        _ax[0].plot(_t, np.degrees(_alpha))
    _ax[0].axhline(0, color="k", lw=0.5)
    _ax[0].set_ylabel("pendulum from upright [deg]")
    _ax[0].set_title(f"LQR balance — {_latest.name}"); _ax[0].grid(alpha=0.3)
    _ax[1].plot(_t, np.degrees(_theta_true if _has_true else _theta), color="teal")
    _ax[1].set_ylabel("arm θ [deg]"); _ax[1].grid(alpha=0.3)
    _ax[2].plot(_t, _u, color="#E91E63")
    _ax[2].axhline(10, color="r", ls="--", lw=0.5)
    _ax[2].axhline(-10, color="r", ls="--", lw=0.5)
    _ax[2].set_ylabel("u [V]"); _ax[2].set_xlabel("t [s]"); _ax[2].grid(alpha=0.3)
    _fig.tight_layout()
    print(f"plotted {_latest.name}  ({len(_t)} samples)")
    _fig
    return


if __name__ == "__main__":
    app.run()
