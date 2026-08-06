# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo>=0.23.3",
# ]
# ///

import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium", app_title="04 — Balance + Swing-up")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import time
    import json
    import cvxpy as cp
    from pathlib import Path
    from scipy.linalg import solve_discrete_are
    from applied_maths_lab import Servo3
    from fake_servo3 import FakeServo3

    return Path, Servo3, json, mo, np, solve_discrete_are, time


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 04 — Balance + Swing-up (hybrid)

    Hybrid controller: energy-based swing-up and LQR balance inside it.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1 — Load identified parameters

    Same loader as `03_balance`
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
    ## 2 — LQR for the upright band

    linearisation; LQR via continuous Riccati.
    """)
    return


@app.cell
def _(np):
    def linearize_upright(A, D, E, G, Dr, Dp, kg):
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
def _(A, D, Dp, Dr, E, G, kg, linearize_upright):
    A_lin = None
    B_lin = None
    if A is not None:
        A_lin, B_lin = linearize_upright(A, D, E, G, Dr, Dp, kg)
    return A_lin, B_lin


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
    Ad = Bd = None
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

        Q = np.diag([30.0, 45.0, 5.0, 5.0])
        R = np.array([[1.2]])
        K = lqr_gain(Ad, Bd, Q, R)
        print(f"K = {K}")
    return (K,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2½ — Balance controllers (pluggable: LQR or MPC)

    Both are just `controller(state) -> voltage`, so either drops into
    `hybrid_step` for the catch. LQR is a dot product (instant); MPC solves a
    small QP each tick but honours the ±15 V limit explicitly.
    """)
    return


@app.cell
def _(K, np):
    def make_lqr_controller(K):
        return lambda x: float(-K @ np.asarray(x, dtype=float).flatten())

    lqr_controller = make_lqr_controller(K) if K is not None else None
    return (lqr_controller,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3 — Energy-pumping swing-up

    Drive the arm sinusoidally at the pendulum's natural frequency
    $\omega_n = \sqrt{G/D}$ — "kid on a swing".

    $$u = \text{amp}\,\sin(\omega_n t) - k_t\,\theta - k_{d\theta}\,\dot\theta$$

    Outside the arm-safety cone ($|\theta| > $ arm_soft), the pump is replaced
    by a hard reverse to bring the arm back.
    """)
    return


@app.cell
def _(np):
    def energy_swing_up(t, theta, alpha, theta_dot, alpha_dot, D, G,
                        u_max=10.0, amp_max=3.2,
                        kt=3.0, kdth=0.05, arm_soft=0.68):
        """Resonant arm-pump: u = amp_max·sin(ω_n·t) − kt·θ − kdth·θ̇.
        Hard-reverses when |θ| > arm_soft to bring the arm back."""
        alpha_from_up = ((alpha - np.pi + np.pi) % (2.0 * np.pi)) - np.pi
        omega_n = np.sqrt(G / D)
        u = amp_max * np.sin(omega_n * t) - kt * theta - kdth * theta_dot
        if abs(theta) > arm_soft:
            u = -np.sign(theta) * amp_max * 0.8 - kt * theta - kdth * theta_dot
        u = max(-u_max, min(u_max, u))
        return float(u), alpha_from_up

    return (energy_swing_up,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4 — Hybrid switch

    $$\text{swing-up}\;\xrightarrow{|\theta_p|<8-10°}\;\text{balance (LQR)}
    \;\xrightarrow{|\theta_p|>8-10°}\;\text{swing-up}$$
    """)
    return


@app.cell
def _(energy_swing_up, np):
    _balancing = [False]   # tiny hysteresis flag (stay caught once engaged)

    def hybrid_step(t, balance_controller, theta, alpha, theta_dot, alpha_dot,
                    D, G, u_max=10.0, switch_deg=10.0, vel_gate=8.0,
                    release_deg=20.0):
        """Hybrid switch: resonant swing-up outside the band, `balance_controller`
        inside it. Catch only when both **near upright** (|α-π| < switch_deg)
        AND **slow enough** (|α̇| < vel_gate); once caught, stay caught until
        |α-π| exceeds release_deg (hysteresis so a brief overshoot doesn't
        bounce back into swing-up)."""
        u_swing, alpha_from_up = energy_swing_up(
            t, theta, alpha, theta_dot, alpha_dot, D, G, u_max=u_max
        )
        in_band = abs(alpha_from_up) < np.radians(switch_deg)
        slow    = abs(alpha_dot)     < vel_gate
        out     = abs(alpha_from_up) > np.radians(release_deg)
        if balance_controller is not None and (
                (in_band and slow) or (_balancing[0] and not out)):
            _balancing[0] = True
            state = np.array([theta, alpha_from_up, theta_dot, alpha_dot])
            u = balance_controller(state)
            mode = "balance"
        else:
            _balancing[0] = False
            u = u_swing
            mode = "swing_up"
        if u >  u_max: u =  u_max
        if u < -u_max: u = -u_max
        return u, mode

    return (hybrid_step,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4½ — velocity observer

    Velocity uses a **constant-velocity (kinematic) Kalman** — deliberately
    NOT the upright-linearised model, because that model is wrong while the
    pendulum is swinging. The kinematic filter is valid at any angle.
    """)
    return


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
def _(make_kalman_filter, np):
    # Same Kalman filter as 03_balance — but the process model A is KINEMATIC
    # (constant velocity: angle integrates velocity, velocity ~ random walk),
    # NOT the upright linearisation. So F = I + A_kin·dt holds at ANY pendulum
    # angle, which is what swing-up needs. B = 0 (no plant input in the model).
    A_kin = np.array([[0.0, 0.0, 1.0, 0.0],
                      [0.0, 0.0, 0.0, 1.0],
                      [0.0, 0.0, 0.0, 0.0],
                      [0.0, 0.0, 0.0, 0.0]])
    B_kin = np.zeros((4, 1))
    H_meas = np.array([[1.0, 0.0, 0.0, 0.0],     # measure theta
                       [0.0, 1.0, 0.0, 0.0]])     # measure alpha
    Q_kf = np.diag([1e-6, 1e-6, 1e-2, 1e-2])     # process noise (model trust)
    R_kf = np.diag([1e-5, 1e-5])                 # encoder measurement noise
    P0   = np.eye(4)                             # initial covariance
    swing_observer = make_kalman_filter(A_kin, B_kin, H_meas,
                                              Q_kf, R_kf, P0)
    return (swing_observer,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5 — Hardware loop

    upright is $\alpha = \pi$. No additional calibration
    needed in code.
    """)
    return


@app.cell
def _(mo):
    swing_button = mo.ui.run_button(label="Run hybrid (20 s)")
    u_swing_slider = mo.ui.slider(
        start=2.0, stop=10.0, step=0.5, value=10.0,
        label="swing-up voltage [V]", show_value=True,
    )
    # Timing-jitter knob: 0 = perfectly regular loop (deterministic); 0.3 means
    # each cycle's period wobbles ±30%, modelling real scheduling jitter. Crank
    # it up to check the catch survives timing it can't control — if it only
    # holds at jitter=0, it's riding a fixed-rate fantasy, not robust.
    jitter_slider = mo.ui.slider(
        start=0.0, stop=0.5, step=0.05, value=0.0,
        label="timing jitter (±frac of dt)", show_value=True,
    )
    mo.vstack([u_swing_slider, jitter_slider, swing_button])
    return swing_button, u_swing_slider


@app.cell
def _(hybrid_step, np, time):
    def run_hybrid(machine, balance_controller, D, G, observer,
                   duration=100.0, u_max=15.0, sample_period=0.001):
        """Hybrid swing-up + balance loop.

        `machine` is anything with the Servo3 interface (context-manager +
        read_encoder / motor / LED). Pass the real `Servo3()` to run on
        hardware, or a `FakeServo3()` to run the exact same loop in sim.
        `observer` reconstructs the velocities from the angle measurements.
        """
        log_rows = []
        previous_time = None
        x_hat = None
        previous_u = 0.0
        # A fixed-step `FakeServo3` exposes `.dt`/`.t`: read its virtual clock so
        # the run is deterministic and any timing jitter flows through to the
        # observer. The real `Servo3()` has neither, so it keeps wall-clock time
        # + `sleep`.
        fixed_dt = getattr(machine, "dt", None)
        with machine as servo:
            servo.motor(0.0)
            servo.LED(green=1.0)
            start_time = time.time()
            while True:
                t = servo.t if fixed_dt else time.time() - start_time
                # if t >= duration:
                #     break
                theta = servo.read_encoder(0, "radians")
                alpha = servo.read_encoder(1, "radians")
                dt = (t - previous_time) if previous_time is not None else 0.0
                if x_hat is None:
                    x_hat = np.array([theta, alpha, 0.0, 0.0])
                else:
                    x_hat = observer(x_hat, theta, alpha, previous_u, dt)
                theta_dot = float(x_hat[2])
                alpha_dot = float(x_hat[3])
                previous_time = t
                u, mode = hybrid_step(
                    t, balance_controller, theta, alpha, theta_dot, alpha_dot,
                    D, G, u_max=u_max,
                )
                servo.motor(u)
                previous_u = u
                log_rows.append(
                    [t, theta, alpha, theta_dot, alpha_dot, u,
                     1.0 if mode == "balance" else 0.0]
                )
                if not fixed_dt:
                    time.sleep(sample_period)
            servo.motor(0.0)
        return np.array(log_rows)

    return (run_hybrid,)


@app.cell
def _(
    D,
    G,
    K,
    Path,
    Servo3,
    lqr_controller,
    np,
    run_hybrid,
    swing_button,
    swing_observer,
    u_swing_slider,
):
    if swing_button.value and K is not None:
        # machine = FakeServo3(params, x0=(0.0, 0.0, 0.0, 0.0), noise=0.0,  # SIM: hanging
        #                     dt=0.00144, jitter=0.0, jitter_seed=11)
        machine = Servo3()

        catch = lqr_controller
        balance_log = run_hybrid(machine, catch, D, G, swing_observer,
                                 u_max=u_swing_slider.value)

        from datetime import datetime as _dt
        Path("data/sim").mkdir(parents=True, exist_ok=True)
        _path = f"data/sim/swingup_{_dt.now():%Y%m%d_%H%M%S}.csv"
        np.savetxt(_path, balance_log, delimiter=",", comments="",
                   header="t,theta,alpha,theta_dot,alpha_dot,u,mode")
        print(f"Recorded {len(balance_log)} samples over {balance_log[-1, 0]:.2f} s")
        print(f"saved → {_path}")
    else:
        balance_log = None
    return (balance_log,)


@app.cell
def _(balance_log, mo, np):
    import matplotlib.pyplot as _plt

    mo.stop(balance_log is None,
            mo.md("*Run the hybrid controller to see the plot.*"))

    # columns: t, theta, alpha, theta_dot, alpha_dot, u, mode(1=balance)
    _t = balance_log[:, 0]
    _theta = balance_log[:, 1]
    _alpha = balance_log[:, 2]
    _u = balance_log[:, 5]
    _bal = balance_log[:, 6].astype(bool)
    _dev = np.degrees(((_alpha - np.pi + np.pi) % (2.0 * np.pi)) - np.pi)

    _fig, _ax = _plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    _ax[0].plot(_t, _dev, lw=1)
    _ax[0].axhline(0, color="k", lw=0.5, label="upright")
    if _bal.any():
        _ax[0].fill_between(_t, _dev.min(), _dev.max(), where=_bal,
                            color="green", alpha=0.12, label="balance mode")
    _ax[0].set_ylabel("pendulum from upright [deg]")
    _ax[0].set_title("Hybrid swing-up + balance")
    _ax[0].legend(fontsize=8); _ax[0].grid(alpha=0.3)

    _ax[1].plot(_t, np.degrees(_theta), lw=1, color="teal")
    _ax[1].set_ylabel("arm θ [deg]"); _ax[1].grid(alpha=0.3)

    _ax[2].plot(_t, _u, lw=1, color="#E91E63")
    _ax[2].axhline(10, color="r", ls="--", lw=0.5)
    _ax[2].axhline(-10, color="r", ls="--", lw=0.5)
    _ax[2].set_ylabel("u [V]"); _ax[2].set_xlabel("t [s]"); _ax[2].grid(alpha=0.3)
    _fig.tight_layout()
    _fig
    return


if __name__ == "__main__":
    app.run()
