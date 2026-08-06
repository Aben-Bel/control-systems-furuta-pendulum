import marimo

__generated_with = "0.23.9"
app = marimo.App(width="medium", app_title="03 — Balance (PID)")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import time
    import json
    from pathlib import Path
    import matplotlib.pyplot as plt
    from applied_maths_lab import Servo3
    from fake_servo3 import FakeServo3

    return Path, Servo3, json, mo, np, plt, time


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 03 — Balance (PID)

    Plant + PID, from the whiteboard:

    $$\dot x = A x + B u,\qquad y = C x,\qquad
      u(t) = k_p\,y(t) + k_i\!\int_0^t\! y(\tau)\,d\tau + k_d\,\dot y(t).$$

    Here `y = α` (pendulum angle). User holds **upright** when the cell opens
    Servo3, so the encoder reads `α = 0` at the equilibrium we're stabilising.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Load params + velocity observer

    The `kd` term needs `α̇`. We reconstruct it exactly like `03_balance_lqr` —
    a small Kalman filter on the upright linearisation — so a raw, noisy finite
    difference doesn't swamp the derivative. Same `observer(x_hat, θ, α, u, dt)`
    interface as the other notebooks, so `run_pid` mirrors `run_lqr`.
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
        A = params["A"]; D = params["D"]; E = params["E"]; G = params["G"]
        Dr = params["Dr"]; Dp = params["Dp"]; kg = params["kg"]
        print(f"Loaded params from {params_dir}/identified_params.json")
    else:
        params = None
        A = D = E = G = Dr = Dp = kg = None
        print("No identified_params.json found in any data/ batch.")
    return A, D, Dp, Dr, E, G, kg


@app.cell
def _(np):
    def linearize_upright(A, D, E, G, Dr, Dp, kg):
        """Linearise the Furuta dynamics around upright (Cazzolato & Prime
        eq. 37). Returns (A_lin, B_lin) for state δx = [θ, α−π, θ̇, α̇]."""
        det = A * D - E**2
        A_lin = np.array([
            [0.0, 0.0,           1.0,           0.0],
            [0.0, 0.0,           0.0,           1.0],
            [0.0, G * E / det,  -Dr * D / det, -Dp * E / det],
            [0.0, G * A / det,  -Dr * E / det, -Dp * A / det],
        ])
        B_lin = np.array([[0.0], [0.0], [kg * D / det], [kg * E / det]])
        return A_lin, B_lin

    return (linearize_upright,)


@app.cell
def _(A, D, Dp, Dr, E, G, kg, linearize_upright):
    A_lin = B_lin = None
    if A is not None:
        A_lin, B_lin = linearize_upright(A, D, E, G, Dr, Dp, kg)
    return A_lin, B_lin


@app.cell
def _(A_lin, B_lin, np):
    def make_kalman_filter(A_lin, B_lin, H, Q, R, P0):
        """Textbook discrete Kalman (predict/update, live P) — same as
        `03_balance_lqr`. step(x_hat, θ, α, u, dt) → 4-state estimate."""
        I = np.eye(A_lin.shape[0])
        P = [P0.copy()]

        def step(x_hat, theta, alpha, u, dt):
            F = I + A_lin * dt
            x_pred = F @ x_hat + B_lin.flatten() * dt * u
            P_pred = F @ P[0] @ F.T + Q
            y = np.array([theta, alpha]) - H @ x_pred
            S = H @ P_pred @ H.T + R
            Kk = P_pred @ H.T @ np.linalg.inv(S)
            x_new = x_pred + Kk @ y
            P[0] = (I - Kk @ H) @ P_pred
            return x_new
        return step

    balance_observer = None
    if A_lin is not None:
        _H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        balance_observer = make_kalman_filter(
            A_lin, B_lin, _H,
            np.diag([1e-6, 1e-6, 1.0, 1.0]), np.diag([4e-4, 4e-4]), np.eye(4))
    return (balance_observer,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Helper

    One function that does all the talking-to-hardware, timing, and logging.
    The three variants below (P, PI, PID) just call it with different gains.
    """)
    return


@app.cell
def _(np, time):
    def clip(value, limit):
        """Limit value to the range [-limit, +limit]."""
        if value >  limit: return  limit
        if value < -limit: return -limit
        return value

    def make_pid_controller(kp, ki=0.0, kd=0.0, ka=0.0, kad=0.0):
        """PID on the pendulum angle + PD arm regulation. `state` is the
        observer estimate [θ, α−π, θ̇, α̇]:

            u = kp·(α−π) + ki·∫(α−π) dt + kd·α̇   +   ka·θ + kad·θ̇

        The α terms hold the pole; the θ, θ̇ terms keep the arm centred so it
        can't slide to the end-stop (the same job the LQR's arm gains do — the
        positive sign falls out of the Furuta coupling E<0). Set ka=kad=0 to get
        the pure pendulum PID.

        Returns the same pluggable `controller(state, dt) → voltage` shape the
        other notebooks use, so it drops straight into `run_pid`."""
        integral = [0.0]

        def controller(state, dt):
            theta = float(state[0])
            alpha_dev = float(state[1])
            theta_dot = float(state[2])
            alpha_dot = float(state[3])
            if dt > 0:
                integral[0] += alpha_dev * dt
            return (kp * alpha_dev + ki * integral[0] + kd * alpha_dot
                    + ka * theta + kad * theta_dot)
        return controller

    def run_pid(machine, controller, observer,
                duration=100.0, u_max=10.0, sample_period=0.001):
        """
        Balance loop — identical shape to `run_lqr`. `machine` has the Servo3
        interface: pass `FakeServo3(...)` to tune in simulation or the real
        `Servo3()` for hardware — the loop is unchanged. `controller(state, dt)
        → voltage` is the upright controller (here a PID); `observer`
        reconstructs the velocities from the angle measurements.

        Returns one row per tick: [time, theta, alpha, theta_dot, alpha_dot, u].
        """
        log_rows = []
        previous_time = None
        x_hat = None
        previous_u = 0.0
        fixed_dt = getattr(machine, "dt", None)

        with machine as servo:
            servo.motor(0.0)         # start with the motor off
            servo.LED(green=1.0)     # green = controller engaged
            start_time = time.time()

            while True:
                t = servo.t if fixed_dt else time.time() - start_time
                if t >= duration:
                    break

                theta = servo.read_encoder(0, "radians")
                alpha = servo.read_encoder(1, "radians")
                dt = (t - previous_time) if previous_time is not None else 0.0

                if x_hat is None:
                    x_hat = np.array([theta, alpha, 0.0, 0.0])
                else:
                    x_hat = observer(x_hat, theta, alpha, previous_u, dt)
                state = x_hat
                previous_time = t

                u = clip(controller(state, dt), u_max)
                previous_u = u

                servo.motor(u)
                log_rows.append([t, theta, alpha,
                                 float(state[2]), float(state[3]), u])
                if not fixed_dt:
                    time.sleep(sample_period)

            servo.motor(0.0)         # always stop the motor at the end

        return np.array(log_rows)

    return make_pid_controller, run_pid


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3 — Full PID, pendulum only

    $$u(t) = k_p\,\alpha + k_i\!\int\!\alpha\,dt + k_d\,\dot\alpha$$

    The textbook PID — feedback on the pendulum angle $\alpha$ **only**
    (`ka = kad = 0`). It can hold the pole vertical, but it has *no* feedback on
    the arm angle $\theta$: nothing pushes the arm back to centre. Tiny
    asymmetries (noise, the cable spring, a slightly-off zero) make the arm
    drift, and the PID happily keeps the pole upright *while the whole arm
    slides off* — until it reaches the end-stop and tips. Run it and watch the
    arm θ trace walk away.
    """)
    return


@app.cell
def _(mo):
    kp_na_slider = mo.ui.slider(
        start=-200.0, stop=200.0, step=1.0, value=71.0,
        label="kp", show_value=True,
    )
    ki_na_slider = mo.ui.slider(
        start=-500.0, stop=500.0, step=1.0, value=0.0,
        label="ki", show_value=True,
    )
    kd_na_slider = mo.ui.slider(
        start=-20.0, stop=20.0, step=0.1, value=6.5,
        label="kd", show_value=True,
    )
    pid_na_button = mo.ui.run_button(label="Run PID — no arm (10 s)")
    mo.vstack([kp_na_slider, ki_na_slider, kd_na_slider, pid_na_button])
    return kd_na_slider, ki_na_slider, kp_na_slider, pid_na_button


@app.cell
def _(
    Servo3,
    balance_observer,
    kd_na_slider,
    ki_na_slider,
    kp_na_slider,
    make_pid_controller,
    pid_na_button,
    run_pid,
):
    if pid_na_button.value and balance_observer is not None:
        _machine = Servo3()
        # ka = kad = 0  ->  pendulum-only PID, no arm regulation
        _controller = make_pid_controller(
            kp=kp_na_slider.value, ki=ki_na_slider.value, kd=kd_na_slider.value,
            ka=0.0, kad=0.0)
        pid_noarm_log = run_pid(_machine, _controller, balance_observer)
        print(f"Recorded {len(pid_noarm_log)} samples "
              f"(kp = {kp_na_slider.value:.1f}, "
              f"ki = {ki_na_slider.value:.1f}, "
              f"kd = {kd_na_slider.value:.2f}, no arm regulation)")
    else:
        pid_noarm_log = None
    return (pid_noarm_log,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4 — Full PID + arm regulation

    $$u(t) = \underbrace{k_p\,\alpha + k_i\!\int\!\alpha\,dt + k_d\,\dot\alpha}_{\text{hold the pole}} + \underbrace{k_a\,\theta + k_{ad}\,\dot\theta}_{\text{centre the arm}}$$

    The derivative term $k_d$ damps the pendulum — counters overshoot and
    oscillation. But a PID on α **alone** has no feedback on the arm: it holds
    the pole while the arm slowly slides off until it hits the end-stop and
    tips. The $k_a,k_{ad}$ terms regulate the arm back to centre (the same job
    the LQR's arm gains do). The sign is **positive** — the Furuta coupling
    $E<0$ flips the naive cart-pole sign. With them the arm settles at ≈10°
    instead of drifting to the wall. Tuned gains hold 6/6 at the realistic
    `noise=0.002`; seed the α gains from the swing-up's K and add the arm pair.
    """)
    return


@app.cell
def _(mo):
    kp3_slider = mo.ui.slider(
        start=-200.0, stop=200.0, step=1.0, value=71.0,
        label="kp", show_value=True,
    )
    ki3_slider = mo.ui.slider(
        start=-500.0, stop=500.0, step=1.0, value=0.0,
        label="ki", show_value=True,
    )
    kd_slider = mo.ui.slider(
        start=-20.0, stop=20.0, step=0.1, value=6.5,
        label="kd", show_value=True,
    )
    ka_slider = mo.ui.slider(
        start=-20.0, stop=20.0, step=0.1, value=5.3,
        label="ka (arm)", show_value=True,
    )
    kad_slider = mo.ui.slider(
        start=-20.0, stop=20.0, step=0.1, value=4.0,
        label="kad (arm rate)", show_value=True,
    )
    pid_button = mo.ui.run_button(label="Run PID controller (10 s)")
    mo.vstack([kp3_slider, ki3_slider, kd_slider, ka_slider, kad_slider, pid_button])
    return ka_slider, kad_slider, kd_slider, ki3_slider, kp3_slider, pid_button


@app.cell
def _(
    Servo3,
    balance_observer,
    ka_slider,
    kad_slider,
    kd_slider,
    ki3_slider,
    kp3_slider,
    make_pid_controller,
    pid_button,
    run_pid,
):
    if pid_button.value and balance_observer is not None:
        _machine = Servo3()
        _controller = make_pid_controller(
            kp=kp3_slider.value, ki=ki3_slider.value, kd=kd_slider.value,
            ka=ka_slider.value, kad=kad_slider.value)
        pid_log = run_pid(_machine, _controller, balance_observer)
        print(f"Recorded {len(pid_log)} samples "
              f"(kp = {kp3_slider.value:.1f}, "
              f"ki = {ki3_slider.value:.1f}, "
              f"kd = {kd_slider.value:.2f}, "
              f"ka = {ka_slider.value:.1f}, "
              f"kad = {kad_slider.value:.1f})")
    else:
        pid_log = None
    return (pid_log,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5 — Compare: with vs without arm regulation

    Overlay of both runs above — pink = pendulum-only PID (§3), teal = PID + arm
    regulation (§4). Watch the **middle panel (arm θ)**: without arm terms it
    walks off toward the end-stop; with them it settles near centre. The
    pendulum (top) and voltage (bottom) tell the rest of the story.
    """)
    return


@app.cell
def _(mo, np, pid_log, pid_noarm_log, plt):
    _runs = []
    if pid_noarm_log is not None:
        _runs.append(("no arm regulation", pid_noarm_log, "#E91E63"))
    if pid_log is not None:
        _runs.append(("with arm regulation", pid_log, "teal"))
    mo.stop(not _runs, mo.md("*Run a controller above to see its trace.*"))

    _fig, _ax = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
    for _label, _log, _c in _runs:
        _t = _log[:, 0]
        _ax[0].plot(_t, np.degrees(_log[:, 2]), color=_c, label=_label)
        _ax[1].plot(_t, np.degrees(_log[:, 1]), color=_c, label=_label)
        _ax[2].plot(_t, _log[:, 5], color=_c, label=_label)
    _ax[0].axhline(0, color="k", lw=0.5)
    _ax[0].set_ylabel("pendulum from upright [deg]")
    _ax[0].set_title("PID balance — effect of arm regulation")
    _ax[0].grid(alpha=0.3)
    _ax[0].legend(loc="upper right")
    _ax[1].axhline(0, color="k", lw=0.5)
    _ax[1].set_ylabel("arm θ [deg]")
    _ax[1].grid(alpha=0.3)
    _ax[2].axhline(10, color="r", ls="--", lw=0.5)
    _ax[2].axhline(-10, color="r", ls="--", lw=0.5)
    _ax[2].set_ylabel("u [V]")
    _ax[2].set_xlabel("t [s]")
    _ax[2].grid(alpha=0.3)
    _fig.tight_layout()
    print(f"plotted {len(_runs)} run(s)")
    _fig
    return


if __name__ == "__main__":
    app.run()
