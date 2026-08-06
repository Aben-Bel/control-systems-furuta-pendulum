import marimo

__generated_with = "0.23.9"
app = marimo.App(width="medium", app_title="02 — Identify")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd
    from pathlib import Path
    import matplotlib.pyplot as plt
    from scipy.integrate import solve_ivp
    from scipy.interpolate import interp1d
    from scipy.optimize import least_squares

    return Path, interp1d, least_squares, mo, np, pd, plt, solve_ivp


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 02 — Identify

    Each section below carries its own functions, right next to the
    explanation. No central helpers cell.
    """)
    return


@app.cell
def _(Path, mo):
    _batches = sorted(p.name for p in Path("data").iterdir() if p.is_dir())
    batch_picker = mo.ui.dropdown(
        options=_batches,
        value=_batches[-1] if _batches else None,
        label="Batch to fit",
    )
    batch_picker
    return (batch_picker,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1 — Load the recordings

    Read every CSV in the selected batch. Each becomes a record with the time
    grid, the two measured angles, the **interpolated** voltage `u_of_t(t)`
    (so the ODE solver can query the commanded input at any time, not just at
    sample instants), and the initial state $y_0 = [\theta_0,\ \alpha_0,\ 0,\ 0]$
    — always from rest at the start of each experiment.
    """)
    return


@app.cell
def _(interp1d, pd):
    def load_one(path):
        """Read one CSV into a record dict the rest of the notebook expects."""
        df = pd.read_csv(path)
        t   = df["time_s"].to_numpy()
        arm = df["arm_rad"].to_numpy()
        pen = df["pendulum_rad"].to_numpy()
        u_v = df["u_v"].to_numpy()
        return {
            "name": path.stem,
            "t": t,
            "arm": arm,
            "pen": pen,
            "u_of_t": interp1d(t, u_v, kind="linear",
                               bounds_error=False, fill_value="extrapolate"),
            "y0": [float(arm[0]), float(pen[0]), 0.0, 0.0],
        }

    return (load_one,)


@app.cell
def _(Path, batch_picker, load_one):
    batch_dir = Path("data") / batch_picker.value if batch_picker.value else None
    recordings: dict = {}
    if batch_dir and batch_dir.exists():
        for csv_path in sorted(batch_dir.glob("*.csv")):
            recordings[csv_path.stem] = load_one(csv_path)
    print(f"Loaded {len(recordings)} recordings from {batch_dir}")
    return batch_dir, recordings


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 1.1 What the interpolation does

    The plot below picks one recording and shows both the **recorded samples**
    (dots) and the **interpolated `u_of_t(t)`** (line) it becomes. Zoomed in,
    you can see the linear segments between samples — that's the continuous
    input the ODE solver will receive.
    """)
    return


@app.cell
def _(np, plt, recordings: dict):
    _fig = None
    if recordings:
        n_rows = len(recordings)
        _fig, axes = plt.subplots(n_rows, 1, figsize=(11, 1.6 * n_rows), squeeze=False)
        for row_idx, (rec_name, rec) in enumerate(recordings.items()):
            t_raw = rec["t"]
            u_raw = np.array([float(rec["u_of_t"](tt)) for tt in t_raw])
            t_dense = np.linspace(t_raw[0], t_raw[-1], len(t_raw) * 10)
            u_dense = np.array([float(rec["u_of_t"](tt)) for tt in t_dense])

            ax = axes[row_idx, 0]
            ax.plot(t_dense, u_dense, "-", lw=1.0, alpha=0.9,
                    label="u_of_t(t) — interpolated")
            ax.plot(t_raw, u_raw, ".", ms=2, alpha=0.5,
                    label="recorded samples")
            ax.set_title(rec_name, fontsize=9)
            ax.set_ylabel("V")
            ax.grid(alpha=0.3)
            if row_idx == 0:
                ax.legend(fontsize=8, loc="upper right")
        axes[-1, 0].set_xlabel("t (s)")
        _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2 — Furuta model — Cazzolato & Prime eq. (19), motor in quasi-static limit (eqs. 39–40, $L_m \to 0$)

    **State (4):** $x = [\,\theta_1,\ \theta_2,\ \dot\theta_1,\ \dot\theta_2\,]$. Input: $V$.

    **Mechanical EOM ($M(\theta_2)\,\ddot q = f$, paper eq. 19):**

    $$M = \begin{bmatrix} A + B\sin^2\theta_2 & E\cos\theta_2 \\ E\cos\theta_2 & D \end{bmatrix}$$

    $$f_1 = k_g V - D_r\dot\theta_1 - 2 B \sin\theta_2 \cos\theta_2\,\dot\theta_1 \dot\theta_2 + E\sin\theta_2\,\dot\theta_2^2$$

    $$f_2 = -D_p\dot\theta_2 - G\sin\theta_2 + B\sin\theta_2\cos\theta_2\,\dot\theta_1^2$$

    **Substitutions:**

    | | role (in the upright linear form) | source |
    |---|---|---|
    | $A = J_{1zz} + m_1 l_1^2 + m_2 L_1^2 + J_{2xx}$ | arm-axis inertia (sets arm timescale) | eqs. (19), (30) |
    | $B = J_{2yy} + m_2 l_2^2 - J_{2xx}$ | angle-dependent inertia — **drops out** at the equilibrium ($\sin^2\!\alpha=0$) | eq. (19) |
    | $D = J_{2zz} + m_2 l_2^2$ | pendulum pivot inertia | eq. (19) |
    | $E = m_2 L_1 l_2$ | arm↔pendulum coupling — **enables control** | eq. (19) |
    | $G = g\, m_2 l_2$ | gravity torque — **the instability** (toppling) | eq. (19) |
    | $D_r = b_1 + K_m^2 / R_m$ | arm damping (friction + motor back-EMF) | eq. (19) + eqs. (39)–(40), $L_m \to 0$ |
    | $D_p = b_2$ | pendulum damping | eq. (19) |
    | $k_g = K_m / R_m$ | torque per volt — **the input** ($B_{\rm lin}$) | eqs. (39)–(40), $L_m \to 0$ |

    **How they enter the linear form $\dot{\delta x}=A_{\rm lin}\,\delta x+B_{\rm lin}V$.**
    Linearise at $\alpha=\pi$ ($\cos\alpha=-1$, $\sin^2\alpha\approx0$ so $B$ vanishes),
    with $\delta x=[\theta,\ \alpha\!-\!\pi,\ \dot\theta,\ \dot\alpha]$ and $\det=AD-E^2$:

    $$A_{\rm lin}=\begin{bmatrix}0&0&1&0\\[2pt]0&0&0&1\\[2pt]
    0&\tfrac{GE}{\det}&-\tfrac{D_rD}{\det}&-\tfrac{D_pE}{\det}\\[4pt]
    0&\tfrac{GA}{\det}&-\tfrac{D_rE}{\det}&-\tfrac{D_pA}{\det}\end{bmatrix},\qquad
    B_{\rm lin}=\begin{bmatrix}0\\0\\\tfrac{k_gD}{\det}\\[2pt]\tfrac{k_gE}{\det}\end{bmatrix}$$

    Multiplying out $A_{\rm lin}\,\delta x+B_{\rm lin}V$: the top two rows are just
    $\dot\theta$ and $\dot\alpha$ (kinematics). The bottom two are the dynamics:

    $$\ddot\theta=\underbrace{\tfrac{GE}{\det}}_{\text{grav.\ coupling}}(\alpha\!-\!\pi)
    \;-\;\underbrace{\tfrac{D_rD}{\det}}_{\text{arm damp}}\dot\theta
    \;-\;\underbrace{\tfrac{D_pE}{\det}}_{\text{pend.\ damp}}\dot\alpha
    \;+\;\underbrace{\tfrac{k_gD}{\det}}_{\text{drive}}V$$

    $$\ddot\alpha=\underbrace{\tfrac{GA}{\det}}_{\textbf{topple (unstable)}}(\alpha\!-\!\pi)
    \;-\;\tfrac{D_rE}{\det}\dot\theta\;-\;\tfrac{D_pA}{\det}\dot\alpha
    \;+\;\underbrace{\tfrac{k_gE}{\det}}_{\text{drive via }E}V$$

    Reading $\ddot\alpha$: since $\tfrac{GA}{\det}>0$, a small tip $(\alpha\!-\!\pi)>0$
    gives $\ddot\alpha>0$ — it accelerates **away** from upright (that's the
    instability $G$ creates). And the voltage only reaches the pendulum through
    the coupling $E$ (the $k_gE/\det$ term): **no $E$, no balancing**. $B$ never
    appears — it sits behind $\sin^2\alpha$, which is $0$ at the equilibrium.
    """)
    return


@app.cell
def _(np):
    def qube_rhs(t, x, p, u_of_t):
        """Cazzolato & Prime eq. (19), 4-state ODE right-hand side.

        State:  x = [θ1, θ2, θ̇1, θ̇2]
        Params: p = [A, B, D, E, G, Dr, Dp, kg]   (numpy array)
        """
        theta, alpha, dtheta, dalpha = x
        A, B, D, E, G, Dr, Dp, kg = p
        V = float(u_of_t(t))
        s, c = np.sin(alpha), np.cos(alpha)
        M = np.array([[A + B * s * s, E * c],
                      [E * c,         D    ]])
        f = np.array([
            kg * V - Dr * dtheta - 2.0 * B * s * c * dtheta * dalpha + E * s * dalpha ** 2,
                   - Dp * dalpha + B * s * c * dtheta ** 2           - G * s,
        ])
        ddq = np.linalg.solve(M, f)
        return [dtheta, dalpha, ddq[0], ddq[1]]

    return (qube_rhs,)


@app.cell
def _(qube_rhs, solve_ivp):
    def simulate(p, rec, rtol=1e-4, atol=1e-6):
        """Integrate `qube_rhs` over one recording's time grid with its recorded input."""
        return solve_ivp(
            lambda t, x: qube_rhs(t, x, p, rec["u_of_t"]),
            (rec["t"][0], rec["t"][-1]),
            rec["y0"],
            t_eval=rec["t"],
            method="RK45",
            rtol=rtol, atol=atol,
        )

    return (simulate,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3 — Residuals

    At every sample $k$ of one recording:

    $$r_\theta[k] = \frac{\theta_{\rm sim}[k] - \theta_{\rm meas}[k]}{\mathrm{std}(\theta_{\rm meas})}, \qquad
      r_\alpha[k] = \frac{\alpha_{\rm sim}[k] - \alpha_{\rm meas}[k]}{\mathrm{std}(\alpha_{\rm meas})}.$$

    Concatenate $r_\theta$ and $r_\alpha$ across every fitting recording into one
    long vector $r$. The optimiser minimises $\tfrac{1}{2}\|r\|^2$.

    **Why divide by std?** For our data $\mathrm{std}(\theta) \approx 1.0$ rad but
    $\mathrm{std}(\alpha) \approx 0.1$ rad — a ~10× gap. Without scaling, the squared
    arm error would be ~100× the pendulum error and the fit would chase the arm
    only.

    **Why angles only?** The `d_arm_rs` / `d_pendulum_rs` columns are finite
    differences of the encoder positions and amplify quantisation noise. We
    use the raw position columns instead.
    """)
    return


@app.cell
def _(np, simulate):
    def normalize(signal):
        """Return 1/std weight used to scale a signal's residual contribution."""
        return 1.0 / (signal.std() + 1e-6)

    def make_residuals(fit_set):
        """Closure: returns `residuals(p)` over `fit_set`, scaled per signal."""
        def residuals(p):
            chunks = []
            for rec in fit_set:
                try:
                    sol = simulate(p, rec)
                    ok = sol.success and sol.y.shape[1] == len(rec["t"])
                except Exception:
                    ok = False
                if not ok:
                    chunks.append(np.full(2 * len(rec["t"]), 1e2))
                    continue
                w_arm = normalize(rec["arm"])
                w_pen = normalize(rec["pen"])
                chunks.append(w_arm * (sol.y[0] - rec["arm"]))
                chunks.append(w_pen * (sol.y[1] - rec["pen"]))
            return np.concatenate(chunks)
        return residuals

    return (make_residuals,)


@app.cell
def _(recordings: dict):
    # Diagnostics are excluded from the fit — they're for model validation, not parameter estimation.
    fit_set = [rec for name, rec in recordings.items() if not name.startswith("diag_")]
    print(f"Fitting on {len(fit_set)} recordings: {[r['name'] for r in fit_set]}")
    return (fit_set,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4 — Constrained fit (lock geometry, fit only friction)

    A free 8-parameter fit is **ill-posed**: the step/sine data don't uniquely
    determine the inertia/coupling terms — re-fitting from a different start
    moves `B, D, E, G` by ~100% (E even collapses to 0) at *the same* cost.
    The cost surface is a flat valley, so the "identified" values are one
    arbitrary point in a wide trough — which is exactly why a controller tuned
    to them is fragile.

    Fix: **lock the six geometric/motor aggregates to the Quanser QUBE-Servo
    published physical constants**, and fit only the two dissipation terms
    **Dr, Dp**. (A sanity check — re-fitting from different starts — shows even
    then only `Dr` is robust; `Dp` is weakly excited, and `B` is a geometric
    term that only enters via $\sin^2\!\alpha$, so the hanging-region data can't
    resolve it — hence it's locked, not fit.)

    **Locked**, from the QUBE-Servo 2 specs ($m_p=0.024$ kg, $L_p=0.129$ m,
    $l_2=L_p/2$, $L_1=0.085$ m, $K_m=0.042$ N·m/A, $R_m\approx 7.5$ Ω), via the
    eq.-(19) substitutions:

    | aggregate | formula | value |
    |---|---|---|
    | $G$  | $g\,m_p l_2$            | 1.52e-2 |
    | $E$  | $m_p L_1 l_2$ (signed)  | −1.30e-4 |
    | $D$  | $\tfrac13 m_p L_p^2$    | 1.30e-4 |
    | $B$  | $J_{2yy}+m_p l_2^2-J_{2xx}\approx D$ | 1.30e-4 |
    | $A$  | arm+hub+disk+rotor $+\,m_p L_1^2$ | 2.30e-4 |
    | $k_g$| $K_m/R_m$               | 5.63e-3 |

    Source: [Quanser QUBE-Servo 2 specifications (NI)](https://www.ni.com/pdf/manuals/qube_servo_2_for_ni_myrio.pdf)
    · [Quanser QUBE-Servo 2 product page](https://www.quanser.com/products/qube-servo-2/).
    """)
    return


@app.cell
def _(mo):
    fit_button = mo.ui.run_button(label="Run fit")
    fit_button
    return (fit_button,)


@app.cell
def _(least_squares):
    def run_fit(residuals_fn, p0, lower, upper, max_nfev=1000):
        """Trust-region reflective least squares with our standard flags."""
        return least_squares(
            residuals_fn, x0=p0, bounds=(lower, upper),
            method="trf",
            x_scale="jac",
            diff_step=1e-3,
            ftol=1e-10, xtol=1e-10, gtol=1e-10,
            max_nfev=max_nfev, verbose=2,
        )

    return (run_fit,)


@app.cell
def _(fit_button, fit_set, make_residuals, mo, np, run_fit):
    # --- Per-param defaults: value + fit bounds ---
    # (value is used as the locked value when not fit, and as p0 when fit)
    DEFAULTS = {
        # name :  value,   lo,    hi
        "A":   ( 2.30e-4,  1e-5,  1e-2),
        "B":   ( 1.30e-4,  1e-6,  1e-2),
        "D":   ( 1.30e-4,  1e-6,  1e-2),
        "E":   (-1.30e-4, -1e-2,  1e-2),
        "G":   ( 1.52e-2,  1e-4,  1e-1),
        "Dr":  ( 3.0e-3,   1e-5,  1e-1),
        "Dp":  ( 5.0e-5,   1e-7,  1e-2),
        "kg":  ( 5.63e-3,  1e-4,  1e-1),
    }
    NAMES = list(DEFAULTS.keys())

    # *** Edit this single line to choose which params to fit ***
    # FREE = ["Dr", "Dp"]
    FREE = NAMES

    def assemble(p_free):
        """Full 8-vector: locked value from DEFAULTS for non-free names,
        p_free for free names (positions match the order of FREE)."""
        p = np.array([DEFAULTS[n][0] for n in NAMES], dtype=float)
        for i, name in enumerate(FREE):
            p[NAMES.index(name)] = p_free[i]
        return p


    p0_free = np.array([DEFAULTS[n][0] for n in FREE])
    lo_free = np.array([DEFAULTS[n][1] for n in FREE])
    hi_free = np.array([DEFAULTS[n][2] for n in FREE])

    _residuals_full = make_residuals(fit_set)
    def residuals_free(p_free):
        return _residuals_full(assemble(p_free))


    result = None
    p_hat = None
    if fit_button.value:
        with mo.status.spinner(title=f"Fit ({', '.join(FREE)})…"):
            result = run_fit(residuals_free, p0_free, lo_free, hi_free,
                             max_nfev=400)
        p_hat = assemble(result.x)
        print(f"\nDone. nfev={result.nfev}  cost={result.cost:.4e}")
        for n, v in zip(NAMES, p_hat):
            tag = "(fit)" if n in FREE else "(locked)"
            print(f"  {n:<3} = {v:+.4e}  {tag}")
    return DEFAULTS, FREE, NAMES, p_hat, result


@app.cell(hide_code=True)
def _(FREE, NAMES, mo):
    _fit_n  = len(FREE)
    _lock_n = len(NAMES) - _fit_n
    _fit_s  = ", ".join(f"**{n}**" for n in FREE) or "(none)"
    _lock_s = ", ".join(f"**{n}**" for n in NAMES if n not in FREE) or "(none)"
    mo.md(f"""
    ## 5 — Identified parameters

    {_fit_n} data-fit term{"s" if _fit_n != 1 else ""} ({_fit_s}) alongside the
    {_lock_n} **locked** Quanser aggregate{"s" if _lock_n != 1 else ""} ({_lock_s}).
    Written to `identified_params.json`.
    """)
    return


@app.cell
def _(DEFAULTS, FREE, NAMES, p_hat, result):
    if result is None or p_hat is None:
        print("(no fit yet — click 'Run fit')")
    else:
        print(f"{'param':<5} {'default':>14} {'result':>14}  source")
        print("-" * 56)
        for _idx, _name in enumerate(NAMES):
            _default = DEFAULTS[_name][0]
            _value   = p_hat[_idx]
            if _name in FREE:
                _delta = (_value - _default) / _default * 100.0
                _src = f"FIT  (Δ {_delta:+6.1f}%)"
            else:
                _src = "locked (Quanser)"
            print(f"{_name:<5} {_default:>14.4e} {_value:>14.4e}  {_src}")
        print()
        print(f"cost = ½‖r‖² = {result.cost:.4e}    nfev = {result.nfev}")
    return


@app.cell
def _(NAMES, batch_dir, p_hat):
    import json
    if p_hat is not None and batch_dir is not None:
        params_path = batch_dir / "identified_params.json"
        identified = dict(zip(NAMES, (float(v) for v in p_hat)))
        with open(params_path, "w") as fh:
            json.dump(identified, fh, indent=2)
        print(f"Saved → {params_path}")
    return


if __name__ == "__main__":
    app.run()
