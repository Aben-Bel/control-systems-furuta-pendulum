import marimo

__generated_with = "0.23.6"
app = marimo.App(width="medium", app_title="Qube Balance Controller (working)")


@app.cell
def _():
    import marimo as mo
    import json
    import time
    import numpy as np
    import matplotlib.pyplot as plt
    from pathlib import Path
    from scipy.integrate import solve_ivp
    from scipy.linalg import solve_continuous_are

    return Path, json, mo, np, plt, solve_continuous_are, solve_ivp, time


@app.cell
def _():
    import subprocess, sys
    _r = subprocess.run(
        ["uv", "pip", "install", "--python", sys.executable, "--upgrade",
         "--find-links", "/opt/quanser/python",
         "/opt/quanser/python/quanser_api-2025.10.20-py2.py3-none-any.whl"],
        capture_output=True, text=True,
    )
    print(_r.stdout); print(_r.stderr)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lab 04 — Balancing the Qube Servo 3 (working version)

    See **`diary.md`** in the repo root for the full story of how we got here.
    The short version: the standard textbook LQG (LQR + Kalman) failed on the
    real hardware because

    1. Our identified `kg` was 3.75× the Quanser-published value — the
       optimizer was absorbing unmodeled physics (cable spring on the arm,
       motor deadband) into `kg`. Fix: extend the model with `k_cable` and
       `μ_c` and constrain geometric parameters to Quanser-published values.
    2. The Kalman observer accumulated wrong-sign velocity bias from encoder
       noise during the brief hold-still period before the user releases.
       Fix: drop the observer; use direct measurements with a smoothed
       finite-difference velocity.
    3. The motor has a ~0.30 V physical deadband. Below that voltage the
       motor produces zero torque. Fix: deadband feedforward —
       `u_motor = u_LQR + 0.30·sign(u_LQR)` when the LQR is asking for action.
    4. The user can't hold the pendulum upright for more than ~1.4 s. Fix:
       no countdown; controller engages instantly when Servo3 opens
       (encoders zero at your current pose).

    ## Working configuration verified on hardware

    Balanced for the full 8 s test window, max tilt **0.009 rad (1°)**,
    max voltage **7.04 V**, arm motion **< 0.11 rad**. See diary.md Phase 15.

    ## Protocol

    1. **Hold the pendulum upright** (inverted equilibrium) and keep it there.
    2. **Run all the cells below.** When you click ▶ Run on the balance
       cell, the script gives a 3-second window before opening the hardware.
       Keep holding upright.
    3. After Servo3 opens, the encoders zero at your current pose — that
       becomes the reference for "upright = 0".
    4. Controller is LIVE from t=0. Motor stays at 0 V while you're holding
       (because the PD controller sees `dev ≈ 0 → u = 0`).
    5. **Release the pendulum any time** in the run window. The controller
       responds via the PD on measurements + smoothed finite-difference
       velocity, with deadband feedforward to push commands past the motor's
       ~0.3 V dead zone.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    ## 1 — Load identified parameters

    Reads `data/identified_params.json`. The 10-parameter form (8 standard
    Furuta + `k_cable` + `μ_c`) is required. If you have an older 8-parameter
    file, re-run `lab_identify.py` to produce the new form.
    """)
    return


@app.cell
def _(Path, json):
    _param_path = Path("data/identified_params.json")
    if not _param_path.exists():
        raise FileNotFoundError(
            "data/identified_params.json missing — run lab_identify.py first."
        )
    PARAMS = json.loads(_param_path.read_text())
    # 10-parameter form: standard Furuta + k_cable + μ_c
    p_ident = [PARAMS[k] for k in
               ["A", "B", "D", "E", "G", "Dr", "Dp", "kg", "k_cable", "mu_c"]]
    print("Identified parameters:")
    for _k, _v in PARAMS.items():
        print(f"  {_k:8s} = {_v: .6e}")
    return PARAMS, p_ident


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    ## 2 — Furuta model + linearization

    The nonlinear plant model includes the cable-spring term `−k_cable·θ`
    and the Coulomb-friction term `−μ_c·tanh(dθ/ε)` (the latter modeling the
    motor's brush-friction deadband).

    **The linearization excludes `μ_c`** — the `tanh` derivative at zero
    velocity injects artificial damping (~30× the true linear `Dr`) that
    causes the LQR to over-react. We design the controller for the linear
    plant; Coulomb is a non-linear disturbance the LQR can't directly
    compensate, so it's handled separately by the deadband feedforward.
    """)
    return


@app.cell
def _(np):
    def qube_rhs(t, x, p, u_of_t, include_coulomb=True):
        """4-state Furuta ODE with k_cable spring on arm and optional Coulomb."""
        theta, alpha, dtheta, dalpha = x
        A, B, D, E, G, Dr, Dp, kg, k_cable, mu_c = p
        V = float(u_of_t(t))
        s, c = np.sin(alpha), np.cos(alpha)

        M = np.array([[A + B * s * s, E * c],
                      [E * c,         D   ]])
        coulomb = mu_c * np.tanh(dtheta / 0.05) if include_coulomb else 0.0
        f = np.array([
            kg * V - Dr * dtheta - k_cable * theta - coulomb
                   - 2.0 * B * s * c * dtheta * dalpha + E * s * dalpha ** 2,
                   - Dp * dalpha + B * s * c * dtheta ** 2           - G * s,
        ])
        ddq = np.linalg.solve(M, f)
        return [dtheta, dalpha, ddq[0], ddq[1]]

    UPRIGHT = np.array([0.0, np.pi, 0.0, 0.0])

    def linearize(p, eps=1e-6):
        """Numerical linearization at UPRIGHT, with μ_c EXCLUDED."""
        p_lin = list(p); p_lin[9] = 0.0     # zero out μ_c for design
        def f(x, u):
            return np.array(qube_rhs(0.0, x, p_lin, lambda _t: u, include_coulomb=False))
        n = 4
        A = np.zeros((n, n)); B = np.zeros((n, 1))
        for j in range(n):
            e = np.zeros(n); e[j] = eps
            A[:, j] = (f(UPRIGHT + e, 0.0) - f(UPRIGHT - e, 0.0)) / (2 * eps)
        B[:, 0] = (f(UPRIGHT, eps) - f(UPRIGHT, -eps)) / (2 * eps)
        return A, B

    return UPRIGHT, linearize, qube_rhs


@app.cell
def _(linearize, np, p_ident):
    A_lin, B_lin = linearize(p_ident)
    C_lin = np.array([[1.0, 0.0, 0.0, 0.0],
                      [0.0, 1.0, 0.0, 0.0]])
    poles = np.linalg.eigvals(A_lin)
    print("A_lin (μ_c excluded):")
    print(np.array_str(A_lin, precision=3, suppress_small=True))
    print(f"B_lin = {B_lin.ravel()}")
    print(f"Open-loop poles: {np.round(poles, 3)}")
    print(f"Unstable: max real part = {poles.real.max():.2f} rad/s "
          f"(τ_2× = {np.log(2)/poles.real.max()*1e3:.0f} ms)")
    return A_lin, B_lin, C_lin


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    ## 3 — LQR gain

    `R = 1` is the aggressive setting that produced our working controller.
    Higher R (gentler K) was too soft — commands stayed below the motor's
    0.3 V deadband, so small balance corrections produced zero torque.

    With Q = diag(1, 50, 1, 5) and R = 1, the resulting K has the same
    shape and order of magnitude as Quanser's reference controller
    (K_ref ≈ [-2.24, 53.86, -1.70, 6.53]).
    """)
    return


@app.cell
def _(A_lin, B_lin, np, solve_continuous_are):
    Q_lqr = np.diag([1.0, 50.0, 1.0, 5.0])
    R_lqr = np.array([[1.0]])
    P_lqr = solve_continuous_are(A_lin, B_lin, Q_lqr, R_lqr)
    K = (np.linalg.inv(R_lqr) @ B_lin.T @ P_lqr).ravel()
    cl_poles = np.linalg.eigvals(A_lin - B_lin @ K.reshape(1, -1))
    print(f"K = {K}")
    print(f"Quanser reference K: [-2.24, 53.86, -1.70, 6.53]")
    print(f"Closed-loop poles: {np.round(cl_poles, 3)}")
    print(f"Stable: {np.all(cl_poles.real < 0)}")
    return (K,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    ## 4 — Balance on hardware

    The actual real-time loop. **No Kalman observer.** State is read
    directly from the encoders each iteration; velocities are estimated by
    linear regression on the last 3 samples (window ≈ 3 ms at ~1 kHz loop
    rate). Deadband feedforward adds ±0.30 V in the direction of the LQR
    command whenever `|u_LQR| > 0.2 V`.

    > **Hold the pendulum upright before clicking Run.** The script gives
    > a 3-second window, then opens the hardware. The encoders zero at
    > whatever pose you're in at that moment — that becomes "upright = 0".
    > After that, the controller is live; you can release any time during
    > the run window.
    """)
    return


@app.cell
def _(A_lin, B_lin, K, mo, np):
    def balance_on_hardware(
        K, A_lin, B_lin,
        duration_s=8.0,
        u_max=10.0,
        catch_band=0.45,           # ≈ 26° — disengage if pendulum exceeds this
        deadband_ff=0.30,          # motor deadband — punch through it
        deadband_ff_threshold=0.2, # only apply FF when LQR is asking for action
        vel_smooth_n=3,            # samples for velocity linear regression
        prep_seconds=3.0,          # countdown before opening Servo3
    ):
        """Real-time balance controller for the Qube Servo 3.

        Direct PD on measurements (no Kalman). Velocity from linear
        regression on the last `vel_smooth_n` samples. Deadband feedforward
        to overcome the motor's ~0.30 V physical deadband.

        Returns log array, columns
        [t, theta, alpha, dev_theta, dev_alpha, dtheta_est, dalpha_est, u, balancing].
        """
        import time
        from applied_maths_lab import Servo3

        # 3-second hold-still window before opening Servo3
        for _i in range(int(prep_seconds), 0, -1):
            print(f"  Hold upright … opening hardware in {_i} s", flush=True)
            time.sleep(1.0)

        two_pi = 2.0 * np.pi
        buf = []   # rolling window of (t, dev_theta, dev_alpha)
        log = []
        balancing = True

        with Servo3() as servo:
            # Encoders just zeroed at the user's current (upright) pose.
            alpha_ref = servo.read_encoder(1, "radians")
            theta_ref = servo.read_encoder(0, "radians")
            servo.LED(green=1.0)
            print(f"  Servo3 open. α_ref={alpha_ref:+.4f}, θ_ref={theta_ref:+.4f}",
                  flush=True)
            print(f"  Controller LIVE. Release whenever ready.", flush=True)

            t0 = time.time()
            t_prev = t0
            while time.time() - t0 < duration_s:
                now = time.time()
                t = now - t0
                dt = min(now - t_prev, 0.02)
                t_prev = now
                if dt <= 0.0:
                    continue

                theta = servo.read_encoder(0, "radians")
                alpha = servo.read_encoder(1, "radians")
                dev_theta = theta - theta_ref
                dev_alpha = (alpha - alpha_ref + np.pi) % two_pi - np.pi

                # Velocity estimate: linear-regression slope over last N samples
                buf.append((t, dev_theta, dev_alpha))
                if len(buf) > vel_smooth_n:
                    buf.pop(0)
                if len(buf) >= 3:
                    ts = np.array([b[0] for b in buf])
                    dths = np.array([b[1] for b in buf])
                    dals = np.array([b[2] for b in buf])
                    dtheta_est = float(np.polyfit(ts, dths, 1)[0])
                    dalpha_est = float(np.polyfit(ts, dals, 1)[0])
                else:
                    dtheta_est = dalpha_est = 0.0

                x_meas = np.array([dev_theta, dev_alpha, dtheta_est, dalpha_est])

                # Disengage if pendulum left the band; LED → red
                if balancing and abs(dev_alpha) > catch_band:
                    balancing = False
                    servo.LED(red=1.0)

                if balancing:
                    u_lqr = -float(K @ x_meas)
                    # Deadband feedforward: push past the ~0.30 V motor deadband
                    if abs(u_lqr) > deadband_ff_threshold:
                        u_cmd = u_lqr + deadband_ff * np.sign(u_lqr)
                    else:
                        u_cmd = u_lqr
                    u = float(np.clip(u_cmd, -u_max, u_max))
                else:
                    u = 0.0

                servo.motor(u)
                log.append([t, theta, alpha, dev_theta, dev_alpha,
                            dtheta_est, dalpha_est, u, float(balancing)])
                time.sleep(0.001)

            servo.motor(0.0)
            servo.LED()

        return np.array(log)

    return (balance_on_hardware,)


@app.cell
def _(mo):
    run_button = mo.ui.run_button(label="▶ Run balance controller")
    run_secs = mo.ui.slider(start=4, stop=30, step=1, value=10,
                            label="run duration [s]", show_value=True)
    mo.vstack([run_secs, run_button])
    return run_button, run_secs


@app.cell
def _(
    A_lin,
    B_lin,
    K,
    Path,
    balance_on_hardware,
    mo,
    np,
    plt,
    run_button,
    run_secs,
):
    mo.stop(
        not run_button.value,
        mo.md(
            "*Hold the pendulum upright. When ready, click **▶ Run balance "
            "controller** above. A 3-second countdown gives you time to be "
            "stable — keep holding upright through it. Release whenever you "
            "want once you see the green LED.*"
        ),
    )

    from datetime import datetime as _dt

    _log = balance_on_hardware(K, A_lin, B_lin, duration_s=run_secs.value)

    Path("data/control").mkdir(parents=True, exist_ok=True)
    _path = f"data/control/balance_{_dt.now():%Y%m%d_%H%M%S}.csv"
    _header = "t_s,theta_rad,alpha_rad,dev_theta_rad,dev_alpha_rad,dtheta_est,dalpha_est,u_v,balancing"
    np.savetxt(_path, _log, delimiter=",", comments="", header=_header)

    # Quick summary
    _t = _log[:, 0]; _dev_th = _log[:, 3]; _dev_al = _log[:, 4]
    _u = _log[:, 7]; _bal = _log[:, 8]
    _bal_b = _bal.astype(bool)
    if _bal_b.any():
        # longest balanced span
        _runs = []
        _start = None
        for _i, _b in enumerate(_bal_b):
            if _b and _start is None:
                _start = _t[_i]
            elif not _b and _start is not None:
                _runs.append(_t[_i] - _start)
                _start = None
        if _start is not None:
            _runs.append(_t[-1] - _start)
        _longest = max(_runs) if _runs else 0.0
    else:
        _longest = 0.0

    print(f"Saved → {_path}   ({len(_log)} samples)")
    print(f"Longest balanced span: {_longest*1000:.0f} ms")
    print(f"Held to end:           {bool(_bal_b[-1])}")
    print(f"Max |dev_α|:           {np.abs(_dev_al).max():.3f} rad "
          f"({np.degrees(np.abs(_dev_al).max()):.0f}°)")
    print(f"Max |u|:               {np.abs(_u).max():.2f} V")
    print(f"Arm range:             [{_dev_th.min():+.3f}, {_dev_th.max():+.3f}] rad")

    # Plot
    _fig, (_ax1, _ax2, _ax3) = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    _ax1.axhline(0.0, color="k", lw=0.5)
    _ax1.axhline(0.45, color="r", ls=":", lw=0.7, label="catch band ±26°")
    _ax1.axhline(-0.45, color="r", ls=":", lw=0.7)
    _ax1.plot(_t, _dev_al, color="#2196F3", lw=1.0)
    if _bal_b.any():
        _ax1.fill_between(_t, _dev_al.min(), _dev_al.max(),
                          where=_bal_b, color="green", alpha=0.10,
                          label="controller active")
    _ax1.set_ylabel("dev_α (rad)")
    _ax1.set_title(f"Balance run — longest catch: {_longest*1000:.0f} ms")
    _ax1.legend(fontsize=8); _ax1.grid(alpha=0.3)

    _ax2.axhline(0.0, color="k", lw=0.5)
    _ax2.plot(_t, _dev_th, color="teal", lw=1.0)
    _ax2.set_ylabel("dev_θ arm (rad)")
    _ax2.grid(alpha=0.3)

    _ax3.axhline(0.0, color="k", lw=0.5)
    _ax3.axhline(10, color="gray", ls=":", lw=0.6)
    _ax3.axhline(-10, color="gray", ls=":", lw=0.6)
    _ax3.plot(_t, _u, color="#E91E63", lw=1.0)
    _ax3.set_ylabel("u (V)")
    _ax3.set_xlabel("time (s)")
    _ax3.grid(alpha=0.3)
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    ## What if it doesn't balance?

    | Symptom | Try |
    |---|---|
    | "Arm thrown one direction hard" | Make sure you're holding upright BEFORE clicking Run. The 3-second countdown is for stabilizing, not positioning. |
    | "Catches for 100-500ms then loses it" | The pendulum is falling faster than expected; check that `data/identified_params.json` is the 10-param constrained-fit form (run `lab_identify.py` if not). |
    | "Voltage saturates immediately" | `K[1]` is too large for the current `u_max`. Either lower `R` from 1 to e.g. 0.5 (gentler K), or test mechanical limits — your unit might have a different deadband than 0.3 V. |
    | "Motor doesn't react at all" | The motor deadband on this unit is ~0.30 V. Check `deadband_ff` in the balance function. |
    | "Balances briefly, then arm drifts then falls" | The cable spring (`k_cable`) might be different on your specific Qube unit. Re-run the spring-return test and adjust. |

    See **`diary.md`** for the full investigation history.
    """)
    return


if __name__ == "__main__":
    app.run()
