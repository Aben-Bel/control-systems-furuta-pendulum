import marimo

__generated_with = "0.23.9"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt
    from pathlib import Path
    import json
    from scipy.signal import cont2discrete
    from scipy.linalg import solve_discrete_are
    from scipy.integrate import solve_ivp
    import cvxpy as cp
    import time
    from fake_servo3 import FakeServo3

    return (
        Path,
        cont2discrete,
        cp,
        json,
        mo,
        np,
        plt,
        solve_discrete_are,
        solve_ivp,
        time,
    )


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
    from applied_maths_lab import Servo3

    return (Servo3,)


@app.cell
def _(mo):
    mo.md("""
    # Lab 04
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
    return A, B, D, Dp, Dr, E, G, kg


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


@app.cell
def _(A_lin, B_lin, cont2discrete, cp, np, solve_discrete_are, time):
    # ── auto-tune to THIS machine: time a worst-case cold solve, size Ts + iter cap to it ──
    max_iter = 800                       # accuracy-safe cap (see the iteration sweep below)
    if A_lin is None:
        Ts = 0.005
        print("no model yet — default Ts = 5 ms, max_iter = 800")
    else:
        _Q, _R = np.diag([120.0, 150.0, 5.0, 5.0]), np.array([[1.0]])
        _Ad, _Bd, *_ = cont2discrete((A_lin, B_lin, np.eye(4), np.zeros((4, 1))), 0.005, "zoh")
        _P = solve_discrete_are(_Ad, _Bd, _Q, _R)
        _X, _U, _p = cp.Variable((4, 9)), cp.Variable((1, 8)), cp.Parameter(4)
        _c, _k = cp.quad_form(_X[:, 8], _P), [_X[:, 0] == _p]
        for _i in range(8):
            _c += cp.quad_form(_X[:, _i], _Q) + cp.quad_form(_U[:, _i], _R)
            _k += [_X[:, _i + 1] == _Ad @ _X[:, _i] + _Bd @ _U[:, _i], _U[:, _i] >= -10, _U[:, _i] <= 10]
        _prob = cp.Problem(cp.Minimize(_c), _k)
        _dt = np.inf
        for _ in range(5):
            _p.value = np.array([0.0, 0.17, 0.0, 2.0]); _t0 = time.perf_counter()
            _prob.solve(solver=cp.OSQP, warm_start=False, max_iter=max_iter)
            _dt = min(_dt, time.perf_counter() - _t0)
        Ts = float(np.clip(np.ceil(_dt * 3e3) / 1e3, 0.005, 0.01))   # 3× headroom, clamp 5–10 ms
        print(f"calibrated: worst cold solve ≈ {_dt*1e3:.2f} ms "
              f"→ Ts = {Ts*1e3:.0f} ms ({1/Ts:.0f} Hz), max_iter = {max_iter}")
    return Ts, max_iter


@app.cell
def _(Ts, time):
    # ── feasibility: can THIS machine's clock/sleep sustain a real-time loop at Ts? ──
    # The live loop is wall-clock driven (time.time + time.sleep). On older
    # Windows/Python the timer floor is ~15 ms, so the loop crawls and MPC can't
    # be applied once per Ts → the pendulum falls no matter how fast the QP solves.
    _t0 = time.perf_counter()
    for _ in range(50):
        time.sleep(0.001)
    _tick = (time.perf_counter() - _t0) / 50          # real achieved loop period
    _res = time.get_clock_info("time").resolution     # time.time() granularity
    feasible = _tick <= Ts and _res <= Ts / 2
    print(f"loop period ≈ {_tick*1e3:.2f} ms ({1/_tick:.0f} Hz), "
          f"clock resolution ≈ {_res*1e3:.3f} ms, Ts = {Ts*1e3:.0f} ms")
    if feasible:
        print("✓ timing OK — real-time control is possible on this machine")
    else:
        print(f"✗ NOT POSSIBLE on this machine: clock/sleep granularity is too "
              f"coarse for real-time control at Ts = {Ts*1e3:.0f} ms "
              f"(loop maxes out at ~{1/_tick:.0f} Hz). The pendulum will fall here.")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # discretise the model
    choose a sample time ts = 0.01 (100 Hz)
    using scipy.signal.cont2discrete with method == 'zoh', input A,B,C,D and output Ad, Bd, Cd, Dd

    check eignen value of Ad
    """)
    return


@app.cell
def _(A_lin, B_lin, Ts, cont2discrete, np):
    Ad = Bd = Cd = Dd = None
    if A_lin is not None:
        n_states = A_lin.shape[0]
        C = np.eye(n_states)          # full-state output
        D_feed = np.zeros((n_states, 1))  # no feedthrough
        Ad, Bd, Cd, Dd, dt = cont2discrete(
            (A_lin, B_lin, C, D_feed), Ts, method="zoh"
        )
        print(f"Ts = {Ts} s ({1/Ts:.0f} Hz)\n")
        print("Ad =")
        print(Ad)
        print(f"\nBd = {Bd.flatten()}")

        eig_d = np.linalg.eigvals(Ad)
        mag_d = np.abs(eig_d)
        print(f"\neigenvalues of Ad: {eig_d}")
        print(f"|eig| = {mag_d}")

        inside = mag_d < 1.0
        for value, magnitude, is_inside in zip(eig_d, mag_d, inside):
            where = "inside" if is_inside else "OUTSIDE"
            print(f"  {value:+.4f}  |z|={magnitude:.4f}  -> {where} unit circle")

        if inside.all():
            print("\nAll eigenvalues inside the unit circle -> discrete model stable.")
        else:
            print(f"\n{(~inside).sum()} eigenvalue(s) outside unit circle ")
    else:
        print("(no A_lin — run the linearise cell first)")
    return Ad, Bd


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    - define optimisation variables: state sequence X(nx(N+1)), input sequence U (mxN).
    - cost function: sum(x'Qx + u'Ru) + terminal term x_N'Px_N
    - use discrete-time LQR gain for P: scipy.linalg.solve_discrete_are

    - constraints:
        - dynamics: x[:,i+1] == Ad @ X[:,i] + Bd @ U[:,i]
        - initial condition: X[:;0] == x0 (parameter, updated each step)
        - input limits: -10 <= U[i] <= 10 (volt)
        - wrap in a function mpc_step(x0) that solves and returns u[0]
    """)
    return


@app.cell
def _(Ad, Bd, cp, max_iter, np, solve_discrete_are):
    nx = Ad.shape[0]
    nu = Bd.shape[1]
    N = 8

    Q = np.diag([120.0, 120.0, 5.0, 5.0])
    R = np.array([[1.0]])
    P = solve_discrete_are(Ad, Bd, Q, R)

    # --- build the QP ONCE (real-time MPC) -----------------------------------
    X = cp.Variable((nx, N + 1))
    U = cp.Variable((nu, N))
    x0_param = cp.Parameter(nx)
    u_max_param = cp.Parameter(nonneg=True)

    # cost: sum(x'Qx + u'Ru) + terminal x_N'Px_N
    cost = 0
    for i in range(N):
        cost += cp.quad_form(X[:, i], Q) + cp.quad_form(U[:, i], R)

    cost += cp.quad_form(X[:, N], P) # terminal x_N'Px_N

    # constraints
    cons = [X[:, 0] == x0_param]
    for i in range(N):
        cons += [X[:, i + 1] == Ad @ X[:, i] + Bd @ U[:, i]]
        cons += [U[:, i] >= -u_max_param, U[:, i] <= u_max_param]

    problem = cp.Problem(cp.Minimize(cost), cons)

    def mpc_step(x0, u_max=10.0):
        x0_param.value = np.asarray(x0, dtype=float).flatten()
        u_max_param.value = u_max
        problem.solve(solver=cp.OSQP, warm_start=True, max_iter=max_iter)
        return 0.0 if U.value is None else float(U.value[0, 0])


    return (mpc_step,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # simulate the closed loop on the non-linear furuta model

    - non-linear plant: `qube_rhs` (Cazzolato & Prime eq. 19), integrated with `solve_ivp` (RK45)


    - simulate with the non linear furuta model (not just the linear one)
        - use your existing RK4/scipy.integrate.solve_ivp wrapper

    - inital condition: pendulum ~5=10 degree from upgright
    - Run for 5s. Plot: pendulum angle, arm angle, control input vs. time.
    - Verify the pendulum stays balanced.
    """)
    return


@app.cell
def _(np):
    def qube_rhs(t, x, p, u):
        """Cazzolato & Prime eq. (19), 4-state ODE right-hand side. u is a constant voltage."""
        theta, alpha, dtheta, dalpha = x
        A, B, D, E, G, Dr, Dp, kg = p
        s, c = np.sin(alpha), np.cos(alpha)
        M = np.array([[A + B * s * s, E * c],
                      [E * c,         D    ]])
        f = np.array([
            kg * u - Dr * dtheta - 2.0 * B * s * c * dtheta * dalpha + E * s * dalpha ** 2,
                   - Dp * dalpha + B * s * c * dtheta ** 2           - G * s,
        ])
        ddq = np.linalg.solve(M, f)
        return [dtheta, dalpha, ddq[0], ddq[1]]

    return (qube_rhs,)


@app.cell
def _(A, B, D, Dp, Dr, E, G, Ts, kg, mpc_step, np, qube_rhs, solve_ivp):
    def run_closed_loop(controller, duration=5.0, alpha0_deg=10.0, u_max=10.0):
        """Closed loop on the non-linear model. State in model frame (upright = alpha=pi).
        Returns t (n,) and log (n,5) = [theta, alpha, theta_dot, alpha_dot, u]."""
        p = [A, B, D, E, G, Dr, Dp, kg]
        x = np.array([0.0, np.pi + np.radians(alpha0_deg), 0.0, 0.0])

        n_steps = int(round(duration / Ts))
        ts = [0.0]
        log = [list(x) + [0.0]]
        for k in range(n_steps):
            # controller wants deviation from upright: subtract pi from alpha
            x_ctrl = np.array([x[0], x[1] - np.pi, x[2], x[3]])
            u = controller(x_ctrl, u_max)

            sol = solve_ivp(qube_rhs, (0.0, Ts), x, args=(p, u),
                            method="RK45", rtol=1e-8, atol=1e-10)
            x = sol.y[:, -1]
            ts.append((k + 1) * Ts)
            log.append(list(x) + [u])

        return np.array(ts), np.array(log)

    t_sim, log_sim = run_closed_loop(mpc_step)
    print(f"simulated {t_sim[-1]:.1f} s, {len(t_sim)} steps")
    print(f"final pendulum deviation: {np.degrees(log_sim[-1, 1] - np.pi):+.2f}° from upright")
    return log_sim, t_sim


@app.cell
def _(log_sim, np, plt, t_sim):
    fig, axs = plt.subplots(3, 1, figsize=(8, 7), sharex=True)

    axs[0].plot(t_sim, np.degrees(log_sim[:, 1] - np.pi))
    axs[0].axhline(0, color="k", lw=0.5)
    axs[0].set_ylabel("pendulum α − π  [deg]")
    axs[0].set_title("pendulum angle (deviation from upright)")

    axs[1].plot(t_sim, np.degrees(log_sim[:, 0]))
    axs[1].set_ylabel("arm θ  [deg]")
    axs[1].set_title("arm angle")

    axs[2].plot(t_sim, log_sim[:, 4])
    axs[2].axhline(10, color="r", lw=0.5, ls="--")
    axs[2].axhline(-10, color="r", lw=0.5, ls="--")
    axs[2].set_ylabel("u  [V]")
    axs[2].set_xlabel("time  [s]")
    axs[2].set_title("control input")

    fig.tight_layout()
    fig
    return


@app.cell
def _():
    return


@app.cell
def _(mpc_step, np, time):
    def run_servo(machine, observer, mpc_period=0.005, duration=40.0,
                  u_max=10.0, sample_period=0.001):
        """
        Run the MPC controller: u = mpc_step(state, u_max).

        The QP is solved once per `mpc_period` (the model's Ts) and the voltage
        is HELD between solves — a true zero-order hold at the design rate. The
        Kalman observer updates every tick.

        `machine` has the Servo3 interface — real `Servo3()` or `FakeServo3`.
        Returns one row per tick: [time, theta, alpha, theta_dot, alpha_dot, u].
        """
        log_rows = []
        previous_time = None
        x_hat         = None
        previous_u    = 0.0
        u             = 0.0
        last_mpc_t    = -1.0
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
                # if t >= duration:
                #     break

                theta = servo.read_encoder(0, "radians")
                alpha = servo.read_encoder(1, "radians")
                dt = (t - previous_time) if previous_time is not None else 0.0

                if x_hat is None:
                    x_hat = np.array([theta, alpha, 0.0, 0.0])
                else:
                    x_hat = observer(x_hat, theta, alpha, previous_u, dt)
                state = x_hat
                theta_dot = float(state[2])
                alpha_dot = float(state[3])
                previous_time = t

                # solve once per Ts, hold u
                if t - last_mpc_t >= mpc_period:
                    u = mpc_step(state, u_max)
                    last_mpc_t = t
                previous_u = u

                servo.motor(u)
                log_rows.append([t, theta, alpha, theta_dot, alpha_dot, u])
                if not fixed_dt:
                    time.sleep(sample_period)

            servo.motor(0.0)

        return np.array(log_rows)

    return (run_servo,)


@app.cell
def _(A_lin, B_lin, np):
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

    mpc_observer = None
    if A_lin is not None:
        H_meas = np.array([[1.0, 0.0, 0.0, 0.0],     # measure theta
                           [0.0, 1.0, 0.0, 0.0]])     # measure alpha
        Q_kf = np.diag([1e-6, 1e-6, 1e-2, 1e-2])     # process noise (model trust)
        R_kf = np.diag([1e-5, 1e-5])                 # encoder measurement noise
        P0   = np.eye(4)                             # initial covariance
        mpc_observer = make_kalman_filter(A_lin, B_lin, H_meas,
                                              Q_kf, R_kf, P0)       # process noise (model trust)
    return (mpc_observer,)


@app.cell
def _(mo):
    mpc_run_button = mo.ui.run_button(label="Run MPC balance (10 s)")
    mpc_run_button
    return (mpc_run_button,)


@app.cell
def _(Path, Servo3, Ts, mpc_observer, mpc_run_button, np, run_servo):
    if mpc_run_button.value and mpc_observer is not None:
        # SIM: start ~10° off upright; encoders zero at upright (like hardware)
        # _machine = FakeServo3(params,
        #                       x0=(0.0, np.pi - np.radians(20.0), 0.0, 0.0),
        #                       zero=(0.0, np.pi, 0.0, 0.0))
        _machine = Servo3()                       # <-- swap for REAL hardware
        mpc_log = run_servo(_machine, mpc_observer, duration=100.0, mpc_period=Ts)
        from datetime import datetime as _dt
        Path("data/control").mkdir(parents=True, exist_ok=True)
        _path = f"data/control/mpc_balance_{_dt.now():%Y%m%d_%H%M%S}.csv"
        np.savetxt(_path, mpc_log, delimiter=",", comments="",
                   header="t,theta,alpha,theta_dot,alpha_dot,u")
        print(f"ran {len(mpc_log)} ticks, "
              f"final dev {np.degrees(mpc_log[-1, 2]):+.2f}°")
        print(f"saved → {_path}")
    else:
        mpc_log = None
    return (mpc_log,)


@app.cell
def _(Path, mo, mpc_log, np, plt):
    _ = mpc_log   # re-plot whenever a new run is recorded
    _csvs = list(Path("data/control").glob("mpc_balance_*.csv"))
    mo.stop(not _csvs, mo.md("*No MPC recording in data/control/ yet.*"))

    # newest by modification time = the latest recording
    _latest = max(_csvs, key=lambda p: p.stat().st_mtime)
    _d = np.loadtxt(_latest, delimiter=",", skiprows=1)
    # columns: t, theta, alpha(dev from upright), θ̇, α̇, u
    _t, _theta, _alpha, _u = _d[:, 0], _d[:, 1], _d[:, 2], _d[:, 5]

    _fig, _ax = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
    _ax[0].plot(_t, np.degrees(_alpha)); _ax[0].axhline(0, color="k", lw=0.5)
    _ax[0].set_ylabel("pendulum from upright [deg]")
    _ax[0].set_title(f"MPC balance — {_latest.name}"); _ax[0].grid(alpha=0.3)
    _ax[1].plot(_t, np.degrees(_theta), color="teal")
    _ax[1].set_ylabel("arm θ [deg]"); _ax[1].grid(alpha=0.3)
    _ax[2].plot(_t, _u, color="#E91E63")
    _ax[2].axhline(10, color="r", ls="--", lw=0.5)
    _ax[2].axhline(-10, color="r", ls="--", lw=0.5)
    _ax[2].set_ylabel("u [V]"); _ax[2].set_xlabel("t [s]"); _ax[2].grid(alpha=0.3)
    _fig.tight_layout()
    _fig
    return


if __name__ == "__main__":
    app.run()
