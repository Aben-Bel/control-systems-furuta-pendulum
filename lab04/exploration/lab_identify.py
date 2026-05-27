import marimo

__generated_with = "0.23.6"
app = marimo.App(width="medium", app_title="Qube System Identification")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from pathlib import Path
    from scipy.integrate import solve_ivp
    from scipy.interpolate import interp1d
    from scipy.optimize import least_squares

    return Path, interp1d, least_squares, mo, np, pd, plt, solve_ivp


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lab 04 — System Identification of the Quanser Qube Servo3

    `lab01.py` **collected** the data; this notebook **identifies** the model
    from it. We follow the instructor's pipeline
    (`example_from_prof/pendulum_sysid.py`) — define a model, fit it to
    recordings by nonlinear least squares, validate on held-out data — but on
    the **real hardware recordings** in `data/`, not a simulation.

    Pipeline: `load data → define model RHS → residuals → least_squares → validate`.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 0 — Collect a free-swing recording (hardware)

    Isolates the pendulum's gravity and damping (`G`, `D`, `Dp`) with the
    motor off — the one experiment missing from the `data/` set.

    **Procedure**

    1. Make sure the Qube Servo3 is connected.
    2. **Hold the pendulum upright** (the inverted equilibrium); keep the arm still.
    3. Set the duration, click **● Record free-swing**, then **let go** cleanly.
    4. The pendulum falls and decays freely; the CSV is written to `data/freeswing/`.

    > Convention note: you zero the encoder while holding it **up**, so in this
    > file `α ≈ 0` is *upright* and `α ≈ ±π` is *hanging down* — opposite to the
    > step/sine files. The fitting step shifts `α` by π to reconcile them.
    """)
    return


@app.cell
def _(mo, np):
    def collect_freeswing(duration=8.0):
        """Record the pendulum's free response with the motor held at 0 V.

        Same 6-column layout as the other data files, so it loads with the
        existing `load_experiment`. Runs on the Qube hardware only.
        """
        import time
        from applied_maths_lab import Servo3

        rows = []
        with Servo3() as servo:
            servo.motor(0.0)
            servo.LED(green=1.0)            # green LED = recording
            t0 = time.time()
            while (time.time() - t0) < duration:
                t = time.time() - t0
                servo.motor(0.0)            # motor stays OFF — free response
                th = servo.read_encoder(0, "radians")
                al = servo.read_encoder(1, "radians")
                rows.append([t, 0.0, th, al])
                time.sleep(0.001)
            servo.motor(0.0)
            servo.LED(green=0.0)

        out = []                            # finite-difference velocities
        for i, r in enumerate(rows):
            if i:
                dt = rows[i][0] - rows[i - 1][0]
                dth = (rows[i][2] - rows[i - 1][2]) / dt
                dal = (rows[i][3] - rows[i - 1][3]) / dt
            else:
                dth = dal = 0.0
            out.append(r + [dth, dal])
        return np.array(out)

    record_button = mo.ui.run_button(label="● Record free-swing")
    duration_slider = mo.ui.slider(
        start=3.0, stop=12.0, step=0.5, value=8.0,
        label="record duration [s]", show_value=True,
    )
    mo.vstack([duration_slider, record_button])
    return collect_freeswing, duration_slider, record_button


@app.cell
def _(Path, collect_freeswing, duration_slider, mo, pd, plt, record_button):
    mo.stop(
        not record_button.value,
        mo.md("*Hold the pendulum upright, then click ● Record free-swing above.*"),
    )

    from datetime import datetime as _dt

    Path("data/freeswing").mkdir(parents=True, exist_ok=True)
    _raw = collect_freeswing(duration_slider.value)
    _cols = ["time_s", "u_v", "arm_rad", "pendulum_rad", "d_arm_rs", "d_pendulum_rs"]
    _path = f"data/freeswing/upright_release_{_dt.now():%Y%m%d_%H%M%S}.csv"
    pd.DataFrame(_raw, columns=_cols).to_csv(_path, index=False)

    _fig, _ax = plt.subplots(figsize=(10, 4))
    _ax.plot(_raw[:, 0], _raw[:, 2], label="arm θ")
    _ax.plot(_raw[:, 0], _raw[:, 3], label="pendulum α")
    _ax.set_xlabel("time (s)")
    _ax.set_ylabel("angle (rad)")
    _ax.set_title(f"saved → {_path}   ({len(_raw)} samples)")
    _ax.legend()
    _ax.grid(alpha=0.3)
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1 — The Furuta model — Cazzolato & Prime, eq. (19)

    Four states: $x = [\theta,\ \alpha,\ \dot\theta,\ \dot\alpha]$, where
    $\theta$ is the **arm** angle ($\theta_1$ in the paper) and $\alpha$ is the
    **pendulum** angle ($\theta_2$). Convention: $\alpha = 0$ is the pendulum
    **hanging straight down** — the paper's stable equilibrium, and what the
    encoders read at rest.

    The paper's full-inertia-tensor equations of motion (eq. 19) are
    Euler–Lagrange, $M(\alpha)\,\ddot q = f(\alpha,\dot q,V)$ with
    $q = [\theta,\alpha]$:

    $$M(\alpha)=\begin{bmatrix} A + B\sin^2\alpha & E\cos\alpha \\ E\cos\alpha & D \end{bmatrix}$$

    $$f_1 = k_g V - D_r\dot\theta - 2B\sin\alpha\cos\alpha\,\dot\theta\dot\alpha + E\sin\alpha\,\dot\alpha^2$$
    $$f_2 = -D_p\dot\alpha + B\sin\alpha\cos\alpha\,\dot\theta^2 - G\sin\alpha$$

    The disturbance torque $\tau_2$ is zero (the pendulum joint is unactuated).
    The motor torque $\tau_1 = k_t(V-k_m\dot\theta)/R_m$ is folded in: $k_gV$ is
    the drive, the back-EMF term is absorbed into the arm damping $D_r$.

    **The 8 aggregate parameters.** The paper's symbols only ever appear in
    these combinations, so we identify the combinations, not the raw
    `m, L, J, k_t…`:

    | Param | Cazzolato & Prime combination | Meaning |
    |---|---|---|
    | `A`  | `J1zz + m1·l1² + m2·L1² + J2xx` | effective arm inertia |
    | `B`  | `m2·l2² + J2yy − J2xx` | sin²α inertia + Coriolis coupling |
    | `D`  | `m2·l2² + J2zz` | pendulum inertia about its pivot |
    | `E`  | `m2·L1·l2` | arm↔pendulum inertial coupling |
    | `G`  | `g·m2·l2` | gravity restoring |
    | `Dr` | `b1 + kt·km/Rm` | arm bearing damping + motor back-EMF |
    | `Dp` | `b2` | pendulum bearing damping (very small) |
    | `kg` | `kt/Rm` | volts → torque gain |

    > **Cross-check vs. the PDF.** This is the paper's full eq. (19), *not* the
    > simplified eq. (31): in (31) the slender-pendulum approximation
    > ($J_{2xx}=0,\ J_{2yy}=J_{2zz}$) forces $B=D$ — we keep them independent.
    > The `cos²α` term of (19) is absorbed into `A` and `B` via
    > $\cos^2=1-\sin^2$. The off-diagonal sign depends on the pendulum
    > encoder's positive direction, so `E` is fitted **signed** — a negative
    > `E` just means the encoder runs opposite to the paper's $\theta_2$.
    """)
    return


@app.cell
def _(np):
    def qube_rhs(t, x, p, u_of_t):
        """Right-hand side of the 4-state Furuta ODE for solve_ivp.

        x = [theta, alpha, dtheta, dalpha];  p = 10 aggregate parameters;
        u_of_t(t) returns the (recorded, interpolated) motor voltage.

        Extended from Cazzolato & Prime eq. 19 with:
          - k_cable * theta:    wire-harness torsion spring on the arm
                                (Test E showed 76% spring-return).
          - mu_c * tanh(dθ/ε):  Coulomb (static) friction on the arm bearing.
                                Without this, Test C's open-loop step data
                                cannot be explained — Δθ_ss is constant per
                                equal ΔV, which is the signature of a constant
                                breakaway torque. Omitting μ_c forces the
                                optimizer to inflate kg by ~3.75× to fit, which
                                makes any model-based controller fail.
        tanh(·/ε) is a smooth (differentiable) approximation of sign(dθ);
        ε is small enough to act like a sharp transition without breaking
        the gradient-based fit.
        """
        theta, alpha, dtheta, dalpha = x
        A, B, D, E, G, Dr, Dp, kg, k_cable, mu_c = p
        V = float(u_of_t(t))
        s, c = np.sin(alpha), np.cos(alpha)

        # Inertia (mass) matrix M(alpha) — Cazzolato & Prime eq. (19)
        M = np.array([[A + B * s * s, E * c],
                      [E * c,         D   ]])

        # smooth sign-of-velocity for Coulomb friction
        eps_v = 0.05   # rad/s — width of the smoothed step
        coulomb = mu_c * np.tanh(dtheta / eps_v)

        f = np.array([
            kg * V - Dr * dtheta - k_cable * theta - coulomb
                   - 2.0 * B * s * c * dtheta * dalpha + E * s * dalpha ** 2,
                   - Dp * dalpha + B * s * c * dtheta ** 2           - G * s,
        ])

        ddq = np.linalg.solve(M, f)
        return [dtheta, dalpha, ddq[0], ddq[1]]

    return (qube_rhs,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2 — Load the recorded data

    Unlike the instructor's analytic `make_sine_input`, our input is whatever
    the hardware actually commanded — the `u_v` column. We turn it into an
    **interpolator** `u_of_t`, which plays the same role his `F_func` did.

    `stride` downsamples each file (recorded ~750 Hz) to keep the fit fast;
    `t_eval` is the recorded — non-uniform — timestamps.
    """)
    return


@app.cell
def _(Path, interp1d, pd):
    def load_experiment(path, stride=5):
        """Load one CSV into the dict the residuals/validation code expects."""
        df = pd.read_csv(path).iloc[::stride].reset_index(drop=True)
        t = df["time_s"].to_numpy()
        arm = df["arm_rad"].to_numpy()
        pen = df["pendulum_rad"].to_numpy()
        return {
            "name": Path(path).stem,
            "t": t,
            "arm": arm,
            "pen": pen,
            # replay the RECORDED voltage, not an ideal formula
            "u_of_t": interp1d(t, df["u_v"].to_numpy(), kind="linear",
                               bounds_error=False, fill_value="extrapolate"),
            "y0": [arm[0], pen[0], 0.0, 0.0],   # starts from rest
        }

    return (load_experiment,)


@app.cell
def _(load_experiment):
    # Files to FIT — v2 batch (lab_collect_2.py, timestamp 20260526_115208).
    # The v1 fit had 36% arm RMS in validation; v2 emphasises arm dynamics
    # with longer 3-s steps in both directions at five amplitudes, plus a
    # slow strong sine, plus the kick-decay for G/Dp.
    FIT_FILES = [
        "data/lab_collect_2/step/step_+0.50V_3.0s_20260526_115208.csv",
        "data/lab_collect_2/step/step_+0.85V_3.0s_20260526_115208.csv",
        "data/lab_collect_2/step/step_+1.20V_3.0s_20260526_115208.csv",
        "data/lab_collect_2/step/step_-0.50V_3.0s_20260526_115208.csv",
        "data/lab_collect_2/step/step_-1.00V_3.0s_20260526_115208.csv",
        "data/lab_collect_2/sine/sine_1.00V_0.4Hz_4.0s_20260526_115208.csv",
        "data/lab_collect_2/freeswing/kick_1.20V_100ms_10.0s_20260526_115208.csv",
    ]
    # Held out for VALIDATION — never seen by the optimiser.
    VAL_FILES = [
        "data/lab_collect_2/sine/sine_1.00V_1.0Hz_4.0s_20260526_115208.csv",
        "data/lab_collect_2/sine/sine_0.80V_2.0Hz_2.0s_20260526_115208.csv",
    ]

    fit_set = [load_experiment(f) for f in FIT_FILES]
    val_set = [load_experiment(f) for f in VAL_FILES]
    print(fit_set)
    print(val_set)
    return fit_set, val_set


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 2.1 — Preview the fitting data
    """)
    return


@app.cell
def _(fit_set, plt):
    prev_fig, prev_ax = plt.subplots(len(fit_set), 2,
                                     figsize=(12, 2.8 * len(fit_set)),
                                     squeeze=False)
    for _i, _ex in enumerate(fit_set):
        prev_ax[_i, 0].plot(_ex["t"], _ex["arm"], label="arm θ")
        prev_ax[_i, 0].plot(_ex["t"], _ex["pen"], label="pendulum α")
        prev_ax[_i, 0].set_title(_ex["name"])
        prev_ax[_i, 0].set_ylabel("angle (rad)")
        prev_ax[_i, 0].legend(fontsize=8)
        prev_ax[_i, 0].grid(alpha=0.3)

        prev_ax[_i, 1].plot([_ex["t"][0], _ex["t"][-1]], [0, 0], "k", lw=0.5)
        prev_ax[_i, 1].plot(_ex["t"], [float(_ex["u_of_t"](tt)) for tt in _ex["t"]],
                            "r")
        prev_ax[_i, 1].set_title("input voltage (V)")
        prev_ax[_i, 1].grid(alpha=0.3)

    for _ax in prev_ax[-1]:
        _ax.set_xlabel("time (s)")
    prev_fig.tight_layout()
    prev_fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3 — Residuals and optimisation

    For a candidate parameter vector `p`, simulate every fitting trajectory
    and stack the errors `θ_sim − θ_meas` (arm **and** pendulum). Each signal
    is normalised by its own spread so the large arm swing doesn't drown out
    the pendulum. We compare **angles only** — the recorded velocity columns
    are encoder-quantisation noise.
    """)
    return


@app.cell
def _(np, qube_rhs, solve_ivp):
    def simulate(p, ex, rtol=1e-6, atol=1e-9):
        """Integrate the model for one experiment at its recorded timestamps."""
        return solve_ivp(
            lambda t, x: qube_rhs(t, x, p, ex["u_of_t"]),
            (ex["t"][0], ex["t"][-1]), ex["y0"],
            t_eval=ex["t"], method="RK45", rtol=rtol, atol=atol,
        )

    def make_residuals(experiments):
        """Build the residual function least_squares drives toward zero."""
        def residuals(p):
            chunks = []
            for ex in experiments:
                try:
                    sol = simulate(p, ex)
                    ok = sol.success and sol.y.shape[1] == len(ex["t"])
                except Exception:
                    ok = False
                if not ok:                       # penalise unphysical params
                    chunks.append(np.full(2 * len(ex["t"]), 1e2))
                    continue
                w_arm = 1.0 / (ex["arm"].std() + 1e-6)
                w_pen = 1.0 / (ex["pen"].std() + 1e-6)
                chunks.append(w_arm * (sol.y[0] - ex["arm"]))
                chunks.append(w_pen * (sol.y[1] - ex["pen"]))
            return np.concatenate(chunks)
        return residuals

    return make_residuals, simulate


@app.cell
def _(fit_set, least_squares, make_residuals, np):
    # Order-of-magnitude initial guess + bounds.
    # E is allowed negative: its sign follows the pendulum-encoder convention.
    # k_cable: wire-harness torsion spring (Test E, 76% spring-return).
    # mu_c:    Coulomb friction torque (Test C, constant Δθ_ss per equal ΔV).
    # Initial values are the analytical estimates from steady-state analysis
    # with kg ≈ Quanser-published 0.00563.
    #                  A       B       D       E       G       Dr      Dp      kg     k_cable mu_c
    p0    = np.array([2.3e-4, 1.0e-4, 1.3e-4, 1.3e-4, 1.5e-2, 3.0e-3, 5.0e-5, 5.63e-3, 3.5e-3, 1.5e-3])
    lower = np.array([1e-5,   1e-6,   1e-6,  -1e-2,    1e-4,   1e-5,   1e-7,   1e-4,   1e-5,   1e-5])
    upper = np.array([1e-2,   1e-2,   1e-2,   1e-2,    1e-1,   1e-1,   1e-2,   1e-1,   1e-1,   5e-2])

    result = least_squares(
        make_residuals(fit_set), x0=p0, bounds=(lower, upper),
        method="trf",
        x_scale="jac",      # params span 1e-5..1e-2 — scaling is essential
        diff_step=1e-3,     # coarser FD step than the rtol=1e-6 ODE noise
        ftol=1e-10, xtol=1e-10, gtol=1e-10,
        max_nfev=2000, verbose=2,
    )
    p_hat = result.x
    return p_hat, result


@app.cell
def _(p_hat):
    # Persist the fitted parameters so lab_control.py can load them.
    import json as _json

    _names = ["A", "B", "D", "E", "G", "Dr", "Dp", "kg", "k_cable", "mu_c"]
    _identified = {k: float(v) for k, v in zip(_names, p_hat)}
    with open("data/identified_params.json", "w") as _f:
        _json.dump(_identified, _f, indent=2)
    _identified
    return


@app.cell(hide_code=True)
def _(mo, p_hat, result):
    _names = [
        "A       — arm inertia",
        "B       — pendulum coupling",
        "D       — pendulum inertia",
        "E       — arm↔pendulum coupling",
        "G       — gravity",
        "Dr      — arm viscous damping",
        "Dp      — pendulum damping",
        "kg      — motor gain",
        "k_cable — arm wire-harness torsion spring",
        "mu_c    — arm Coulomb (breakaway) friction",
    ]
    _rows = "\n".join(f"| `{n}` | {v:.4e} |" for n, v in zip(_names, p_hat))
    mo.md(
        f"""
        ### Identified parameters

        | Parameter | Value |
        |---|---|
        {_rows}

        Optimiser: **{result.message}**
        Cost ½‖r‖²: `{result.cost:.4e}` · function evals: `{result.nfev}`

        **Sanity checks:** inertias (`A,B,D`), dampings (`Dr,Dp`) and `kg`
        positive; `E` either sign (encoder convention); none pinned to a bound;
        `sqrt(G/D)` near the pendulum's free-swing frequency. If a parameter
        sits on a bound, widen it or try a different initial guess (multi-start).
        """
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4 — Validation on held-out data

    The real test: simulate with the identified parameters on files the
    optimiser **never saw**. Good identification → dashed model curve sits on
    top of the measured curve.
    """)
    return


@app.cell
def _(np, p_hat, plt, simulate, val_set):
    val_fig, val_ax = plt.subplots(len(val_set), 2,
                                   figsize=(12, 3.2 * len(val_set)),
                                   squeeze=False)
    for _i, _ex in enumerate(val_set):
        _sol = simulate(p_hat, _ex, rtol=1e-8, atol=1e-10)
        for _j, (_key, _lbl) in enumerate([("arm", "arm θ"),
                                           ("pen", "pendulum α")]):
            _ax = val_ax[_i, _j]
            _ax.plot(_ex["t"], _ex[_key], lw=1.0, alpha=0.6, label="measured")
            _ax.plot(_ex["t"], _sol.y[_j], "k--", lw=1.6,
                     label="identified model")
            _rms = np.sqrt(np.mean((_sol.y[_j] - _ex[_key]) ** 2))
            _ax.set_title(f'{_ex["name"]} — {_lbl}   (RMS {_rms:.4f} rad)')
            _ax.set_xlabel("time (s)")
            _ax.set_ylabel("angle (rad)")
            _ax.grid(alpha=0.3)
            _ax.legend(fontsize=8)
    val_fig.tight_layout()
    val_fig
    return


if __name__ == "__main__":
    app.run()
