import marimo

__generated_with = "0.23.6"
app = marimo.App(width="medium", app_title="Qube Data Collection v2 — arm focus")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lab 04 — Data Collection v2 (arm-dynamics focused)

    ## Why this exists

    The first `lab_collect.py` batch produced a usable model — the pendulum
    side fit cleanly, the controller balances briefly, and the natural
    frequency is within 6% of the kick-decay measurement. **But** the
    validation arm RMS was 36%, and the resulting controller cannot hold
    against the constant arm drift seen on hardware. Symptoms:

    - Real steady-state velocity at -5 V is ~0.7 rad/s, but the identified
      model predicts -2.9 rad/s. Implication: real `kg` is ~4× weaker than
      identified, or `Dr` is much larger, or both.
    - Validation `arm RMS = 0.288 rad` on a 0.8-rad sine swing.

    `kg` and `Dr` are determined almost entirely by the **steady-state**
    relationship between motor voltage and arm velocity. The earlier 2-s
    step recordings were too short for the arm to actually reach steady
    state at higher voltages, and we never recorded reverse-direction steps,
    so any asymmetric friction was invisible to the fit.

    ## What this run changes

    | Change | Why |
    |---|---|
    | Steps **3 s long** (was 2 s) | arm reaches a clear steady-state velocity |
    | **Five** step amplitudes ±0.50, ±0.85, +1.20 V | spans the operating range, exposes asymmetry |
    | Sines at **1.0 V** amplitude (was 0.5 V) | arm-dominated regime — bigger arm signal |
    | Slow sine **0.4 Hz** (was 0.5 Hz) | period > 2 s, arm sees a near-DC drive |
    | Kick decay **10 s** (was 8 s) | more cycles → better `Dp` estimate |
    | Save path `data/lab_collect_2/<type>/` | keeps v2 data separate from v1 |

    Same diagnostics infrastructure as `lab_collect.py`. Same ±1.2 V hinge
    limit. Same one-click batch flow.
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
    return Path, datetime, mo, np, pd, plt, time


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1 — Experiment plan v2

    | # | Waveform | Amp [V] | Freq [Hz] | T [s] | Why |
    |---|---|---:|---:|---:|---|
    | 1 | step | +0.50 | – | 3.0 | low-V steady-state → `kg`/`Dr` slope |
    | 2 | step | +0.85 | – | 3.0 | mid-V steady-state |
    | 3 | step | +1.20 | – | 3.0 | high-V steady-state (max safe) |
    | 4 | step | -0.50 | – | 3.0 | reverse low — symmetry check |
    | 5 | step | -1.00 | – | 3.0 | reverse high — exposes asymmetric friction |
    | 6 | sine | 1.00 | 0.4 | 4.0 | slow & strong — arm-dominated |
    | 7 | sine | 1.00 | 1.0 | 4.0 | near resonance with strong drive |
    | 8 | sine | 0.80 | 2.0 | 2.0 | above resonance — still arm-rich |
    | 9 | kick_decay | 1.2 | – | 10.0 | long decay → `G`, `Dp` |

    Recording time ≈ 35 s. With 9 settles of 3 s, total wall-clock ≈ 60 s.
    Every amplitude inside the **±1.2 V hinge limit**.
    """)
    return


@app.cell
def _():
    EXPERIMENTS = [
        {"waveform": "step", "amplitude":  0.50, "frequency": 0.0, "duration": 3.0,
         "note": "kg/Dr low-V"},
        {"waveform": "step", "amplitude":  0.85, "frequency": 0.0, "duration": 3.0,
         "note": "kg/Dr mid-V"},
        {"waveform": "step", "amplitude":  1.20, "frequency": 0.0, "duration": 3.0,
         "note": "kg/Dr high-V (max safe)"},
        {"waveform": "step", "amplitude": -0.50, "frequency": 0.0, "duration": 3.0,
         "note": "reverse low — symmetry check"},
        {"waveform": "step", "amplitude": -1.00, "frequency": 0.0, "duration": 3.0,
         "note": "reverse high — friction asymmetry"},
        {"waveform": "sine", "amplitude": 1.00, "frequency": 0.4, "duration": 4.0,
         "note": "slow strong sine — arm-dominated"},
        {"waveform": "sine", "amplitude": 1.00, "frequency": 1.0, "duration": 4.0,
         "note": "near-resonance strong drive"},
        {"waveform": "sine", "amplitude": 0.80, "frequency": 2.0, "duration": 2.0,
         "note": "above resonance"},
        {"waveform": "kick_decay", "amplitude": 1.20, "frequency": 0.0,
         "duration": 10.0, "kick_s": 0.1, "note": "long free decay — G, Dp"},
    ]
    SAMPLE_SLEEP_S = 1e-3
    SETTLE_BETWEEN_S = 3.0
    V_CAP = 1.2
    return EXPERIMENTS, SAMPLE_SLEEP_S, SETTLE_BETWEEN_S, V_CAP


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2 — Batch recorder

    Same loop structure as `lab_collect.py`: one Servo3 connection, settle →
    drive → cut between experiments. The `kick_decay` waveform pulses for
    `kick_s` seconds then drops to 0 V for the rest.
    """)
    return


@app.cell
def _(SETTLE_BETWEEN_S, V_CAP, np, time):
    def record_all_experiments(experiments, sample_sleep_s):
        """Open Servo3 once, run every experiment, return list of {config, data}."""
        from applied_maths_lab import Servo3

        results = []
        with Servo3() as servo:
            servo.LED(green=1.0)

            for ex in experiments:
                # ── settle ────────────────────────────────────────────────
                t_settle = time.time()
                while (time.time() - t_settle) < SETTLE_BETWEEN_S:
                    servo.motor(0.0)
                    time.sleep(max(sample_sleep_s, 1e-3))

                # ── drive ─────────────────────────────────────────────────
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
                        u = ex["amplitude"] if t < ex.get("kick_s", 0.1) else 0.0
                    else:
                        u = 0.0
                    u = float(np.clip(u, -V_CAP, V_CAP))

                    servo.motor(u)
                    th = servo.read_encoder(0, "radians")
                    al = servo.read_encoder(1, "radians")
                    rows.append([t, u, th, al])
                    if sample_sleep_s > 0:
                        time.sleep(sample_sleep_s)

                servo.motor(0.0)

                # finite-difference velocities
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

    Single click. **Clear the arm's path** — this batch goes up to ±1.0 V in
    both directions, so the arm will swing further than the v1 run.
    """)
    return


@app.cell
def _(mo):
    run_button = mo.ui.run_button(label="● Run all v2 experiments")
    run_button
    return (run_button,)


@app.cell
def _(EXPERIMENTS, SAMPLE_SLEEP_S, mo, record_all_experiments, run_button):
    mo.stop(
        not run_button.value,
        mo.md("*Clear the arm's path, then click **● Run all v2 experiments**.*"),
    )

    with mo.status.spinner(title="Recording v2 — do not touch the rig"):
        recordings = record_all_experiments(EXPERIMENTS, SAMPLE_SLEEP_S)

    mo.md(
        f"**Done.** Recorded {len(recordings)} experiments, "
        f"total {sum(len(r['data']) for r in recordings)} samples."
    )
    return (recordings,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4 — Time-domain plots
    """)
    return


@app.cell
def _(plt, recordings):
    _n = len(recordings)
    _fig, _axs = plt.subplots(_n, 2, figsize=(12, 2.6 * _n), squeeze=False)
    for _i, _rec in enumerate(recordings):
        _d = _rec["data"]
        _cfg = _rec["config"]
        _title = (f"{_cfg['waveform']}  A={_cfg['amplitude']:+.2f} V  "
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

    Same checks as `lab_collect.py`:

    - **rate**: median + p99 sample period (robust to OS scheduler hiccups)
    - **α**: pendulum moved > 20 encoder counts
    - **θ**: arm moved > 20 encoder counts
    - **|u|**: never exceeded the 1.2 V hinge limit
    - **N**: enough samples for a fit
    - **extra**:
        - sine → pendulum responds near the driven frequency (FFT peak)
        - kick_decay → decay tail has ≥ 4 zero-crossings
    """)
    return


@app.cell
def _(V_CAP, mo, np, recordings):
    _enc_lsb = 2.0 * np.pi / (512.0 * 4.0)

    def _diagnose(rec):
        d = rec["data"]
        cfg = rec["config"]
        t, u, th, al = d[:, 0], d[:, 1], d[:, 2], d[:, 3]
        dt = np.diff(t)
        dt_p50 = float(np.median(dt)) if len(dt) else 0.0
        dt_p99 = float(np.percentile(dt, 99)) if len(dt) else 0.0
        rate_hz = 1.0 / dt_p50 if dt_p50 > 0 else 0.0

        al_range = float(al.max() - al.min())
        th_range = float(th.max() - th.min())
        u_max    = float(np.max(np.abs(u))) if len(u) else 0.0

        ok_rate = (dt_p50 > 0) and (dt_p99 < 5 * dt_p50)
        ok_al   = (al_range / _enc_lsb) > 20
        ok_th   = (th_range / _enc_lsb) > 20
        ok_u    = u_max <= V_CAP + 1e-9
        ok_n    = len(d) >= 200
        checks = [ok_rate, ok_al, ok_th, ok_u, ok_n]

        extra_note = "—"
        if cfg["waveform"] == "sine" and len(t) > 32 and dt_p50 > 0:
            N = len(t)
            freqs = np.fft.rfftfreq(N, d=dt_p50)
            spec  = np.abs(np.fft.rfft(al - al.mean()))
            peak  = float(freqs[int(np.argmax(spec))])
            tol   = max(0.2, 0.15 * cfg["frequency"])
            ok_extra = abs(peak - cfg["frequency"]) < tol
            checks.append(ok_extra)
            extra_note = f"fft peak {peak:.2f} Hz / drive {cfg['frequency']:.2f}"
        elif cfg["waveform"] == "kick_decay":
            _kick_s = cfg.get("kick_s", 0.1)
            mask = t > (_kick_s + 0.5)
            if int(mask.sum()) > 32:
                al_tail = al[mask] - al[mask].mean()
                crossings = int(np.sum(np.diff(np.sign(al_tail)) != 0))
                ok_extra = crossings >= 4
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
            f"| {_badge} | {_i+1} | {_cfg['waveform']} A={_cfg['amplitude']:+.2f}V "
            f"f={_cfg['frequency']:.2f}Hz T={_cfg['duration']:.1f}s | "
            f"{_diag['rate']} | {_diag['alpha']} | {_diag['theta']} | "
            f"{_diag['u_max']} | {_diag['N']} | {_diag['extra']} |"
        )

    _n_pass = sum(_d["ok"] for _d in diagnostics)
    _summary = (
        f"**{_n_pass} / {len(diagnostics)} experiments passed all checks.**"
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

    Saves to `data/lab_collect_2/<type>/` so v2 data stays separate from
    the v1 batch and the legacy `data/{step,sine,freeswing}/` files.
    """)
    return


@app.cell
def _(Path, datetime, diagnostics, mo, pd, recordings):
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
            _name = (f"kick_{_cfg['amplitude']:.2f}V_"
                     f"{_cfg.get('kick_s', 0.1)*1e3:.0f}ms_"
                     f"{_cfg['duration']:.1f}s_{_stamp}.csv")
            _subdir = "freeswing"
        else:
            _name = f"{_wf}_{_cfg['duration']:.1f}s_{_stamp}.csv"
            _subdir = _wf

        # Separate tree from v1 and legacy data
        _out_dir = Path("data") / "lab_collect_2" / _subdir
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

Next step → open `lab_identify.py`, point `FIT_FILES` / `VAL_FILES` at the
green-badge files above, and re-run the fit.
""")
    return


if __name__ == "__main__":
    app.run()
