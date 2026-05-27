import marimo

__generated_with = "0.23.6"
app = marimo.App(width="medium", app_title="Qube Data Collection & Inspection")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lab 04 — Automatic Data Collection & Inspection (pre-identification)

    `lab_identify.py` is only as good as the data you feed it. This notebook
    is the **batch collector** that runs *before* the fit:

    ```
    one click  →  record all experiments in sequence  →  plot  →
        diagnose every recording  →  auto-save the good ones
    ```

    Following the prof's `pendulum_sysid.py` pattern: the identifier needs
    the pendulum excited in **several different ways** so every parameter
    is uniquely identifiable. The `EXPERIMENTS` list below is the plan —
    edit it if you want different cases, but the defaults cover the four
    regimes the Furuta identifier needs (step / near-resonance sine /
    off-resonance sine fast and slow).

    **Free-swing is intentionally excluded** from this auto-batch — it
    requires a human to release the pendulum from upright, so it can't be
    automated. Collect it via `lab_identify.py`'s section 0 instead.
    """)
    return


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import time
    from pathlib import Path
    from datetime import datetime
    # NOTE: applied_maths_lab.Servo3 is imported lazily inside the record
    # function so the notebook still opens on a no-hardware machine.
    return Path, datetime, mo, np, pd, plt, time


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1 — The experiment plan

    | # | Waveform | Amp [V] | Freq [Hz] | T [s] | Why |
    |---|---|---:|---:|---:|---|
    | 1 | step | 0.75 | – | 2.0 | identify `kg`, `Dr` |
    | 2 | step | 1.00 | – | 2.0 | confirm motor-gain linearity |
    | 3 | sine | 0.50 | 1.5 | 3.0 | near pendulum resonance — identifies `G`, `D` |
    | 4 | sine | 0.50 | 0.5 | 4.0 | below resonance — gravity-dominated |
    | 5 | sine | 0.50 | 3.0 | 2.0 | above resonance — inertia-dominated |
    | 6 | kick_decay | 1.2 | – | 8.0 | 100 ms motor pulse, then free decay — `G`, `Dp` |

    Every amplitude stays inside the **±1.2 V hinge limit**. Total wall-clock
    time for the batch ≈ 21 s of recording + ~18 s of inter-experiment
    settling (motor off, pendulum decays to rest between trials).
    """)
    return


@app.cell
def _():
    # ── The plan. Edit here if you want different cases. Keep |amp| ≤ 1.2.
    EXPERIMENTS = [
        {"waveform": "step", "amplitude": 0.75, "frequency": 0.0, "duration": 2.0,
         "note": "DC step (low) — kg, Dr"},
        {"waveform": "step", "amplitude": 1.00, "frequency": 0.0, "duration": 2.0,
         "note": "DC step (high) — gain linearity"},
        {"waveform": "sine", "amplitude": 0.50, "frequency": 1.5, "duration": 3.0,
         "note": "near resonance — G, D"},
        {"waveform": "sine", "amplitude": 0.50, "frequency": 0.5, "duration": 4.0,
         "note": "below resonance — gravity-dominated"},
        {"waveform": "sine", "amplitude": 0.50, "frequency": 3.0, "duration": 2.0,
         "note": "above resonance — inertia-dominated"},
        # Automated free-decay: motor pulses for `kick_s` to excite the
        # pendulum through the arm coupling, then 0 V for the rest of the
        # recording. The decay tail isolates G and Dp like a manual release.
        {"waveform": "kick_decay", "amplitude": 1.2, "frequency": 0.0,
         "duration": 8.0, "kick_s": 0.1,
         "note": "automated free-decay — G, Dp"},
    ]
    SAMPLE_SLEEP_S = 1e-3      # ≈ 750–900 Hz sampling on this hardware
    SETTLE_BETWEEN_S = 3.0     # motor off between trials so each starts at rest
    V_CAP = 1.2                # absolute voltage ceiling — never exceed
    return EXPERIMENTS, SAMPLE_SLEEP_S, SETTLE_BETWEEN_S, V_CAP


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2 — Batch recorder

    One Servo3 connection, opened once. For each experiment:

    1. **Settle** for `SETTLE_BETWEEN_S` seconds with motor at 0 V — gives
       each trial a clean at-rest initial condition without human help.
    2. **Drive** the chosen input for the experiment's duration.
    3. **Cut** the motor and move to the next experiment.
    """)
    return


@app.cell
def _(SETTLE_BETWEEN_S, V_CAP, np, time):
    def record_all_experiments(experiments, sample_sleep_s):
        """Open Servo3 once, run every experiment in sequence, return list of
        dicts {config, data}. data is (N, 6): [t, u, theta, alpha, dtheta, dalpha].
        """
        from applied_maths_lab import Servo3   # lazy

        results = []
        with Servo3() as servo:
            servo.LED(green=1.0)

            for ex in experiments:
                # ── settle: motor off, let the pendulum decay to rest ────
                t_settle = time.time()
                while (time.time() - t_settle) < SETTLE_BETWEEN_S:
                    servo.motor(0.0)
                    time.sleep(max(sample_sleep_s, 1e-3))

                # ── drive + log ─────────────────────────────────────────
                rows = []
                t0 = time.time()
                while (time.time() - t0) < ex["duration"]:
                    t = time.time() - t0
                    if ex["waveform"] == "step":
                        u = ex["amplitude"]
                    elif ex["waveform"] == "sine":
                        u = ex["amplitude"] * float(
                            np.sin(2.0 * np.pi * ex["frequency"] * t)
                        )
                    elif ex["waveform"] == "kick_decay":
                        # Pulse for kick_s seconds (default 0.1), then 0 V.
                        # The decay tail is the "free-swing" data.
                        u = ex["amplitude"] if t < ex.get("kick_s", 0.1) else 0.0
                    else:                          # safety: unknown → 0 V
                        u = 0.0

                    # Belt-and-braces clamp; the plan already obeys this.
                    u = float(np.clip(u, -V_CAP, V_CAP))

                    servo.motor(u)
                    th = servo.read_encoder(0, "radians")
                    al = servo.read_encoder(1, "radians")
                    rows.append([t, u, th, al])
                    if sample_sleep_s > 0:
                        time.sleep(sample_sleep_s)

                servo.motor(0.0)

                # ── post-compute velocities ─────────────────────────────
                out = []
                for j, r in enumerate(rows):
                    if j == 0:
                        dth = dal = 0.0
                    else:
                        dt = rows[j][0] - rows[j - 1][0]
                        dth = (rows[j][2] - rows[j - 1][2]) / dt if dt > 0 else 0.0
                        dal = (rows[j][3] - rows[j - 1][3]) / dt if dt > 0 else 0.0
                    out.append(r + [dth, dal])

                results.append({"config": ex, "data": np.array(out)})

            servo.LED(green=0.0)

        return results

    return (record_all_experiments,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3 — Run the batch

    Single click. Recording takes ~30 s including settles. **Make sure the
    arm is free to swing and nothing is in its path.**
    """)
    return


@app.cell
def _(mo):
    run_button = mo.ui.run_button(label="● Run all experiments")
    run_button
    return (run_button,)


@app.cell
def _(EXPERIMENTS, SAMPLE_SLEEP_S, mo, record_all_experiments, run_button):
    # Gated by the button so picker changes / re-evaluation do not refire
    # the hardware. Downstream cells halt too until this one completes.
    mo.stop(
        not run_button.value,
        mo.md("*Clear the arm's path, then click **● Run all experiments**.*"),
    )

    with mo.status.spinner(title="Recording all experiments — do not touch the rig"):
        recordings = record_all_experiments(EXPERIMENTS, SAMPLE_SLEEP_S)

    mo.md(
        f"**Done.** Recorded {len(recordings)} experiments, "
        f"total {sum(len(r['data']) for r in recordings)} samples."
    )
    return (recordings,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4 — Inspect: time-domain plots

    One row per experiment. Left = angles (arm θ, pendulum α). Right = the
    motor voltage that was actually commanded.
    """)
    return


@app.cell
def _(plt, recordings):
    # All locals here are _-prefixed: marimo treats them as cell-private and
    # they won't clash with the diagnostics / save cells below, which iterate
    # over the same `recordings` list with the same natural variable names.
    _n = len(recordings)
    _fig, _axs = plt.subplots(_n, 2, figsize=(12, 2.6 * _n), squeeze=False)
    for _i, _rec in enumerate(recordings):
        _d = _rec["data"]
        _cfg = _rec["config"]
        _title = (f"{_cfg['waveform']}  A={_cfg['amplitude']:.2f} V  "
                  f"f={_cfg['frequency']:.2f} Hz  T={_cfg['duration']:.1f} s")

        _axs[_i, 0].plot(_d[:, 0], _d[:, 2], label="arm θ")
        _axs[_i, 0].plot(_d[:, 0], _d[:, 3], label="pendulum α")
        _axs[_i, 0].set_ylabel("angle [rad]")
        _axs[_i, 0].set_title(_title, fontsize=10)
        _axs[_i, 0].legend(loc="upper right", fontsize=8)
        _axs[_i, 0].grid(alpha=0.3)

        _axs[_i, 1].plot(_d[:, 0], _d[:, 1], "r")
        _axs[_i, 1].set_ylabel("u [V]")
        _axs[_i, 1].set_title("commanded motor voltage", fontsize=10)
        _axs[_i, 1].grid(alpha=0.3)

    for _a in _axs[-1]:
        _a.set_xlabel("time [s]")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5 — Diagnostics

    A per-experiment health check. 🟢 = looks fit for the optimiser;
    🔴 = something is off, consider re-running the batch. Diagnostics
    check:

    - **rate**: mean sample period and jitter
    - **α**: pendulum actually moved many encoder counts
    - **θ**: arm moved (skipped for freeswing)
    - **|u|**: never exceeded the 1.2 V hinge limit
    - **N**: enough samples for a fit
    - **extra** (waveform-specific):
        - sine → pendulum responds near the driven frequency (FFT peak)
        - kick_decay → decay tail has ≥ 4 zero-crossings (true free oscillation)
    """)
    return


@app.cell
def _(V_CAP, mo, np, recordings):
    # `diagnostics` is the only public export — everything else is _-prefixed
    # so it stays cell-private (avoids collisions with the save cell below).
    _enc_lsb = 2.0 * np.pi / (512.0 * 4.0)   # encoder resolution [rad/count]

    def _diagnose(rec):
        # Function-local names (d, cfg, t, ...) are scoped to the function
        # call, not the cell — no need to prefix them.
        d = rec["data"]
        cfg = rec["config"]
        t, u, th, al = d[:, 0], d[:, 1], d[:, 2], d[:, 3]
        dt = np.diff(t)

        # Use median + p99 instead of mean + max/std. Real recordings get
        # occasional 20–30 ms OS-scheduler spikes in otherwise-clean traces;
        # both mean and std are dominated by such outliers, so the diagnostic
        # would condemn perfectly usable data. Median and p99 are robust:
        # they ignore the rare hiccup but still catch systematic jitter.
        dt_p50 = float(np.median(dt)) if len(dt) else 0.0
        dt_p99 = float(np.percentile(dt, 99)) if len(dt) else 0.0
        rate_hz = 1.0 / dt_p50 if dt_p50 > 0 else 0.0

        al_range = float(al.max() - al.min())
        th_range = float(th.max() - th.min())
        u_max    = float(np.max(np.abs(u))) if len(u) else 0.0

        # 99% of inter-sample intervals must be within 5× the median.
        # That allows up to 1% of samples to be hiccups but rejects sustained
        # jitter (which would push p99 far above p50).
        ok_rate = (dt_p50 > 0) and (dt_p99 < 5 * dt_p50)
        ok_al   = (al_range / _enc_lsb) > 20
        ok_th   = (th_range / _enc_lsb) > 20
        ok_u    = u_max <= V_CAP + 1e-9
        ok_n    = len(d) >= 200

        checks = [ok_rate, ok_al, ok_th, ok_u, ok_n]

        # Waveform-specific extra check.
        extra_note = "—"
        if cfg["waveform"] == "sine" and len(t) > 32 and dt_p50 > 0:
            # Response peak near the driven frequency. FFT assumes uniform
            # sampling — use the median dt (robust to outliers) for spacing.
            N = len(t)
            freqs = np.fft.rfftfreq(N, d=dt_p50)
            spec  = np.abs(np.fft.rfft(al - al.mean()))
            peak  = float(freqs[int(np.argmax(spec))])
            tol   = max(0.2, 0.15 * cfg["frequency"])
            ok_extra = abs(peak - cfg["frequency"]) < tol
            checks.append(ok_extra)
            extra_note = f"fft peak {peak:.2f} Hz / drive {cfg['frequency']:.2f}"

        elif cfg["waveform"] == "kick_decay":
            # The decay tail is the part we actually want for G/Dp
            # identification. Verify it actually oscillates: count zero
            # crossings of α (de-meaned) starting half a second after the
            # kick ends, so the pulse transient doesn't contaminate the count.
            _kick_s = cfg.get("kick_s", 0.1)
            mask = t > (_kick_s + 0.5)
            if int(mask.sum()) > 32:
                al_tail = al[mask] - al[mask].mean()
                # sign-change count = number of zero crossings
                crossings = int(np.sum(np.diff(np.sign(al_tail)) != 0))
                ok_extra = crossings >= 4    # ≥ 2 full oscillation cycles
                checks.append(ok_extra)
                extra_note = f"{crossings} zero-crossings in decay tail"
            else:
                checks.append(False)
                extra_note = "decay tail too short to analyse"

        return {
            "ok":     all(checks),
            "rate":   f"{rate_hz:.0f} Hz  (p99 {dt_p99*1e3:.1f} ms)",
            "alpha":  f"{al_range:.2f} rad  ({al_range/_enc_lsb:.0f} counts)",
            "theta":  f"{th_range:.2f} rad  ({th_range/_enc_lsb:.0f} counts)",
            "u_max":  f"{u_max:.2f} V",
            "N":      f"{len(d)}",
            "extra":  extra_note,
        }

    diagnostics = [_diagnose(_r) for _r in recordings]

    _rows_md = []
    for _i, (_rec, _diag) in enumerate(zip(recordings, diagnostics)):
        _cfg = _rec["config"]
        _badge = "🟢" if _diag["ok"] else "🔴"
        _rows_md.append(
            f"| {_badge} | {_i+1} | {_cfg['waveform']} A={_cfg['amplitude']:.2f}V "
            f"f={_cfg['frequency']:.2f}Hz T={_cfg['duration']:.1f}s | "
            f"{_diag['rate']} | {_diag['alpha']} | {_diag['theta']} | "
            f"{_diag['u_max']} | {_diag['N']} | {_diag['extra']} |"
        )

    _n_pass = sum(_d["ok"] for _d in diagnostics)
    _summary = (f"**{_n_pass} / {len(diagnostics)} experiments passed all checks.**"
                + ("" if _n_pass == len(diagnostics)
                   else " Re-run the batch — physical conditions (loose hinge,"
                        " obstruction, hot motor) may need attention."))

    mo.md(f"""
    | ok | # | config | rate (jitter) | α range | θ range | \\|u\\|max | N | extra |
    |---|---|---|---|---|---|---|---|---|
    {chr(10).join(_rows_md)}

    {_summary}
    """)
    return (diagnostics,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6 — Auto-save

    Each recording is written to `data/lab_collect/<type>/` with a timestamp
    suffix. Outputs of this notebook are kept **separate** from the legacy
    `data/{step,sine,freeswing}/` files (and from manually-recorded freeswing
    trials) so re-runs never clobber existing data.

    **All** recordings are saved, even ones flagged red — review the
    diagnostics table above and delete the bad ones manually.

    The CSV schema matches what `lab_identify.py` loads (`time_s, u_v,
    arm_rad, pendulum_rad, d_arm_rs, d_pendulum_rs`).
    """)
    return


@app.cell
def _(Path, datetime, diagnostics, mo, pd, recordings):
    # Same iteration over (recordings, diagnostics) as the cell above —
    # _-prefix every local so the names don't fight with the diagnostics cell.
    _stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    _cols  = ["time_s", "u_v", "arm_rad", "pendulum_rad", "d_arm_rs", "d_pendulum_rs"]
    _saved = []

    for _rec, _diag in zip(recordings, diagnostics):
        _cfg = _rec["config"]
        _wf  = _cfg["waveform"]

        if _wf == "step":
            _name = (f"step_{_cfg['amplitude']:+.2f}V_"
                     f"{_cfg['duration']:.1f}s_{_stamp}.csv")
            _subdir = "step"
        elif _wf == "sine":
            _name = (f"sine_{_cfg['amplitude']:.2f}V_"
                     f"{_cfg['frequency']:.1f}Hz_"
                     f"{_cfg['duration']:.1f}s_{_stamp}.csv")
            _subdir = "sine"
        elif _wf == "kick_decay":
            # Save into data/freeswing/ so lab_identify.py section 0 can use
            # it. Distinct prefix (kick_) keeps it separable from manual
            # upright-release files (upright_release_...).
            _name = (f"kick_{_cfg['amplitude']:.2f}V_"
                     f"{_cfg.get('kick_s', 0.1)*1e3:.0f}ms_"
                     f"{_cfg['duration']:.1f}s_{_stamp}.csv")
            _subdir = "freeswing"
        else:
            _name = f"{_wf}_{_cfg['duration']:.1f}s_{_stamp}.csv"
            _subdir = _wf

        # Keep lab_collect outputs in their own tree so they never collide
        # with the legacy data/{step,sine,freeswing}/ files.
        _out_dir = Path("data") / "lab_collect" / _subdir
        _out_dir.mkdir(parents=True, exist_ok=True)
        _out_path = _out_dir / _name
        pd.DataFrame(_rec["data"], columns=_cols).to_csv(_out_path, index=False)
        _saved.append((str(_out_path), _diag["ok"]))

    _rows_md = "\n".join(
        f"| {'🟢' if _ok else '🔴'} | `{_p}` |" for _p, _ok in _saved
    )
    mo.md(f"""
    Saved **{len(_saved)}** files (batch timestamp `{_stamp}`):

    | ok | path |
    |---|---|
    {_rows_md}

    Next step → open `lab_identify.py` and set `FIT_FILES` / `VAL_FILES` to
    point at the green-badge files above.
    """)
    return


if __name__ == "__main__":
    app.run()
