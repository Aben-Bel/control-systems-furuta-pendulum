# Lab 04 — The Big Diary

A complete chronological account of getting the Qube Servo 3 to balance:
every approach tried, every failure, every dead-end, every breakthrough,
and what each one taught us. Written so a future student (or my future
self) can follow the path without repeating the wrong turns.

---

## Phase 0 — Understanding the prof's example

The starting point was `example_from_prof/pendulum_sysid.py` — a marimo notebook that demonstrates the full system-identification pipeline for a simple nonlinear pendulum:

1. **Model**: nonlinear pendulum ODE `α̈ + α·α̇ + ω₀²·sin α = κ·F(t)`, reparametrised into 3 aggregate parameters `(ω₀², α, κ)` instead of `(m, l, b)` because mass and length only ever appear in those combinations — fitting them separately would be ill-conditioned.
2. **Simulate** with chosen "true" parameters under 3 different inputs (step, sine at 0.4 Hz, sine at 0.8 Hz).
3. **Add Gaussian noise** to simulate encoder measurement noise.
4. **Define residuals**: for candidate parameters `p`, run the ODE and return the vector `θ_sim(t_k; p) − θ_meas(t_k)` concatenated over all experiments.
5. **`scipy.optimize.least_squares`** drives this vector to zero (Levenberg–Marquardt / trust-region reflective).
6. **Validate** by overlaying the identified-parameter simulation on the measurements.

It was a clean simulation. The challenge for this lab: do the same on real hardware where the model isn't perfect, the data is noisy, and there's no ground truth.

The instructor's note: **always start balancing from upright**, never from hanging-down. Balance and swing-up are fundamentally different control problems; conflating them produces a controller that does neither well. (Saved as project memory.)

---

## Phase 1 — Building lab_collect.py

### Why this exists

The original lab_identify.py had a "load data" cell that pointed at recordings already on disk. I realized this was the wrong order: you should COLLECT data first, INSPECT it for problems, and iterate on the collection before trusting any fit. So we built lab_collect.py as the "before identification" notebook.

### The marimo lesson

First instinct: I dumped an entire multi-cell marimo notebook in one go. User rejected this immediately:

> "we need to do one cell at a time. literally one cell at a time. once i understand do we move to the next natural block"

Reset and built cell-by-cell. Saved as feedback memory.

Then hit the next surprise: marimo refuses to load notebooks where the **same top-level variable is defined in multiple cells**. My plot, diagnostics, and save cells all had `for i, rec in enumerate(recordings): cfg = rec['config']` — `i`, `rec`, `cfg` collided across cells. Marimo error: *"This cell redefines variables from other cells."*

The fix: **underscore-prefix loop iterators and temporaries** (`for _i, _rec in enumerate(...)`) to make them cell-private. The pre-existing `lab_identify.py` already used this pattern.

### The hardware quirk

User dropped a critical hardware fact mid-build:

> "if you apply more than 1.2, it usually hit the hinge so the data you collect will be really bad"

This means the arm rotation has a mechanical end-stop. Above ±1.2 V the motor swings the arm fast enough to slam into it, producing impact data rather than dynamics. Cap all amplitudes at ±1.2 V. Saved as project memory.

### Trial structure

Initial plan was a single recording at a time with manual selection. User pushed back:

> "i am not planning to do only first recording. we are collecting enough data to identify and then actually control. so you need an array of test like the example_from_prof/pendulum_sysid.py"

Restructured to a pre-declared `EXPERIMENTS` list with a one-click batch runner. Then user asked for full automation:

> "please rewrite the whole thing and set it up properly to automatically collect enough data to work with!"

Wrote the final lab_collect.py: 5 experiments declared in code (2 steps, 3 sines), one button runs them all, diagnostics evaluate each (rate jitter, motion range, encoder counts, voltage cap, sample count, FFT for sines), auto-save with timestamp suffixes.

### Adding kick_decay

The free-swing experiment (motor off, pendulum hanging-down, observe natural decay) needs a human to release the pendulum from upright. Can't be automated. User asked:

> "so no free swing?"

Solution: motor pulses briefly (100 ms at 1.2 V) then drops to 0 V for the rest of the recording. Same free-decay information as a hand release, no human needed. Added as a 6th experiment.

### Test before claiming it works

User: *"test this before you cliam it works. iterate by running it yourself and collecting and inspecting and give me very concise summaries of your finding and decisions."*

Wrote a mock-hardware test that injects a fake `Servo3` returning synthetic data and exercises the entire batch → plot → diagnostics → save pipeline. Two bugs surfaced:

1. **`dt_max < 5·dt_mean` was condemning usable recordings.** Real-hardware data had occasional 28 ms OS-scheduler spikes in otherwise-clean 720-sample traces (max/mean ratio = 20×). The diagnostic flagged these as bad even though `lab_identify.py` already used them successfully. Switched to `dt_p99 < 5·dt_p50` (robust percentile-based check).
2. **`dt_std` was also outlier-sensitive** for the same reason — a single 28 ms spike inflated std past threshold. Replaced with median + p99.

After these fixes, all 4 existing real-hardware recordings passed the new rate check.

### v1 batch collection

Ran lab_collect.py on hardware. Got 5 recordings:
- step +0.75 V, +1.00 V (each 2 s)
- sine 0.5 V @ 1.5/0.5/3.0 Hz (3 s, 4 s, 2 s)
- kick_decay 1.2 V for 100 ms then 0 V for 8 s

All 5 passed diagnostics (🟢). Wrote to `data/lab_collect/`.

---

## Phase 2 — First identification attempt (v1, 8 parameters)

### The fit

Pointed `lab_identify.py` at the new v1 files (warm-started where possible from the existing fit). After ~85 function evaluations:

```
A    = 1.523e-3   (arm inertia)
B    = 1.883e-3   (sin²α coupling)
D    = 8.91e-5    (pendulum inertia)
E    = -2.62e-4   (arm-pendulum coupling)
G    = 1.194e-2   (gravity restoring)
Dr   = 2.156e-2   (arm damping)
Dp   = 8.97e-5    (pendulum damping)
kg   = 1.261e-2   (motor gain)
```

**Sanity checks:**
- All positive (E negative is correct — it reflects encoder convention) ✓
- Pendulum natural frequency `√(G/D)/(2π) = 1.84 Hz` — kick-decay measurement showed ~1.7 Hz, so 8% off. Acceptable.
- No parameters pinned to bounds ✓
- Validation: pendulum RMS = 0.03 rad (great), **arm RMS = 0.29 rad** on a 0.8 rad swing → **36% error**. First warning sign.

### Headline numbers from the closed-loop simulation
- K = [-1.0, -33.8, -4.0, -3.3] (LQR with Q=diag(1,50,1,5), R=1)
- Closed-loop poles all stable: [-118, -5.3±3.2j, -0.5]
- Simulated balance from 0.2 rad off upright: pendulum tilt → 0.0001 rad, peak voltage 3.49 V — clean.

Confident: take it to hardware.

### Hardware reality

User ran `lab_control.py`. Result: complete failure. Multiple back-to-back runs, every one ended with:
- Controller engages briefly
- Voltage saturates at ±10 V
- Arm runs away in one direction
- Pendulum exits the 20° catch band
- Sometimes the arm makes 32 full rotations in 5 seconds

Saved every balance log to `data/control/`. Plotting them was illuminating:

**The "longest catch" (1.75 s in one run)**: during this catch, the pendulum tilt stayed within ±0.2 rad (well inside the band), and the voltage actually stayed under ±5 V. So the controller WAS catching the pendulum effectively — for the pendulum side. **But the arm θ drifted from 0 to −1.0 rad monotonically over the same 1.5 s.** The LQR sacrificed arm position to keep the pendulum upright (Q[1,1]=50, Q[0,0]=1 → α weighted 50× more than θ). Eventually arm motion got so violent that the pendulum tipped past the band and the controller gave up.

This wasn't the "K signs are wrong" failure pattern — it was the **arm-runaway-under-disturbance** pattern. The controller couldn't reject a constant arm-side disturbance.

### Mismatch in the open loop

Back-calculated `kg/Dr` from a known steady-state observation: at −5 V steady command, the arm moved at −0.7 rad/s. The model predicts `kg·V/Dr = 0.0126·(−5)/0.0216 = −2.9 rad/s` — **4× off**. Either kg too high or Dr too low.

Compared identified `kg = 0.0126` to Quanser-published `kg = kt/Rm = 0.0422/7.5 = 0.00563` — identified is 2.2× too high. **The fit was absorbing unmodeled physics into kg.** What was missing?

---

## Phase 3 — Test E: discovering the cable spring

User suggested actually testing, not theorizing. Wrote a focused hardware diagnostic:

1. Open Servo3.
2. Drive arm to +0.85 rad with +0.5 V for 1 s.
3. Cut motor to 0 V for 3 s.
4. Observe what happens to arm position.

Result: **arm sprang back 76%** of its displacement. From +0.85 rad it returned to +0.05 rad.

This is not in the Cazzolato & Prime model. The standard Furuta pendulum's arm rotates freely under viscous damping only — no restoring force. But this unit has SOMETHING pulling the arm back home.

Verified it wasn't electronic by repeating with the motor enable line OFF (`states[0]=0`): still 91% return. So it's **physical** — the encoder cable wrapping around the arm acting as a torsion spring.

**Added `−k_cable·θ` term to qube_rhs in both lab_identify.py and lab_control.py.** Initial estimate from steady-state data: `k_cable ≈ 0.0075 N·m/rad`.

---

## Phase 4 — lab_collect_2.py and the 9-parameter fit

### The collection plan

The v1 data had been pendulum-rich but arm-poor. The new plan focused on the arm:
- **5 steps**: −1.0, −0.5, +0.5, +0.85, +1.20 V, each 3 s (was 2 s). Both directions, multiple amplitudes. Longer duration so the arm reaches steady state.
- **3 sines**: 1.0 V at 0.4 Hz / 1.0 Hz / 0.8 V at 2.0 Hz. Higher amplitude for arm-dominated motion, slow frequencies for near-DC drive.
- **kick_decay 10 s** (was 8 s) for cleaner G/Dp separation.

User ran two batches. The second batch's kick_decay accidentally over-rotated (showed 201 rad in 10 s) — clearly user nudged something. Used the first batch (`20260526_115208`).

### The fit (9 parameters)

Warm-started from v1 + initial `k_cable = 0.0075`. After 11 iterations:

```
A    = 3.46e-3   (was 1.52e-3 in v1 — 2.3× larger)
D    = 9.17e-5
E    = -2.93e-4
G    = 1.42e-2
Dr   = 2.86e-2   (similar)
kg   = 2.11e-2   (was 1.26e-2 — even higher!)
k_cable = 1.09e-2  (new, well within bounds)
```

**The fit STILL inflated kg.** Going from 0.0126 → 0.0211 — moving AWAY from Quanser-published 0.00563. The spring term helped a bit (cost dropped from 2650 to 1250) but the optimizer was still absorbing physics into the wrong parameter.

Cross-check: at +0.5 V steady, model predicts arm position `kg/k_cable · V = 0.97 rad`. Real Test C data: **0.38 rad**. Still **2.5× off**.

Closed-loop sim looked clean again (peak voltage 0.84 V) but I knew not to trust it.

User confirmed: hardware test still failed identically.

---

## Phase 5 — The Coulomb friction insight

Stared at the open-loop step data. Looking at `Δθ_ss` per equal `ΔV` (instead of just `θ_ss/V` ratio):

| V    | θ_ss obs | Δθ for ΔV=0.35 |
|------|----------|----------------|
| 0.50 | 0.38     |                |
| 0.85 | 0.94     | **0.56**       |
| 1.20 | 1.48     | **0.54**       |

**The increment per equal voltage step is CONSTANT, not proportional to V.** This is the signature of a constant offset force, not a linear spring. A pure spring would give increments scaling with V.

The constant-offset signature is exactly what **Coulomb (static) friction** produces: at steady state, `kg·V = k_cable·θ + μ_c` (when arm is essentially stopped). The `μ_c` term gives constant Δθ for constant ΔV.

Working backwards with Quanser-published kg = 0.00563:
- `kg/k_cable = 0.55/0.35 = 1.60` → `k_cable ≈ 0.00352`
- `μ_c ≈ 0.00148 N·m`

These analytical values disagreed wildly with the unconstrained 9-param fit (`k_cable=0.0109`, no μ_c). The fit had been inflating both kg AND k_cable to compensate for missing μ_c.

---

## Phase 6 — 10-parameter fit (first try, unconstrained — found a bad local minimum)

Added `−μ_c · tanh(dθ/ε)` to qube_rhs (smooth approximation of `sign(dθ)` for Coulomb friction). Refit, all 10 parameters free.

Result: low fit cost (650, even better than 9-param) but the linearization came out **non-physical**:

```
A_lin[2,2] = -306   (should be small, this is the "arm damping" in the linear matrix)
B_lin[3]   = -61.5  (was -40 in v1)
LQR K[1]   = -134   (was -23, Quanser-ref is -54)
```

The optimizer had landed in a local minimum where `A` was 10× smaller, `B` and `G` larger, producing a "stiffer" linear model that the LQR responded to with much higher gains.

**Why**: the smooth `tanh(dθ/ε)` Coulomb term has a **huge derivative at dθ=0** (`μ_c/ε ≈ 30`), which the numerical linearization (central finite differences) interprets as enormous artificial damping. The LQR sees this damping and computes aggressive gains to override it.

**Fix**: linearize WITHOUT μ_c. Coulomb is a non-linear disturbance the LQR can't compensate directly anyway; keep it in the plant for simulation, but drop it from the design linearization.

Added a `p_lin = list(p); p_lin[9] = 0.0` in lab_control.py's linearize function. Comment explaining why.

---

## Phase 7 — Constrained 10-parameter fit

The previous fit had identifiability problems — many parameter combinations could explain the data. Time to constrain.

Locked the **geometric** parameters to Quanser-published values:
- `A = 2.3e-4` (arm inertia, from datasheet geometry)
- `D = 1.3e-4` (pendulum inertia, slender-rod formula)
- `E = -1.3e-4` (arm-pendulum coupling, sign from encoder convention)
- `G = 0.0152` (gravity moment, `m_p · g · l_p`)
- `kg = 0.00563` (motor gain `k_t/R_m`)

Free parameters: **B, Dr, Dp, k_cable, μ_c** (5 of them).

Fit converged in 12 evaluations:
```
B       = 3.5e-5
Dr      = 1.08e-3    ← matches Quanser-typical Br ≈ 0.0015 ✓
Dp      = 6.2e-5     ← small, as expected ✓
k_cable = 4.17e-3    ← matches my analytical 0.0035 ✓
μ_c     = 1.48e-3    ← matches my analytical 0.0015 ✓
```

**Open-loop step predictions:**
| V    | observed θ_ss | model predicts | error |
|------|---------------|----------------|-------|
| 0.50 | 0.38          | 0.33           | 13%   |
| 0.85 | 0.94          | 0.85           | 9%    |
| 1.20 | 1.48          | 1.37           | 7%    |

Down to ~10%. **The model finally describes the physics.**

K from this fit (still with `μ_c` excluded from linearization): `[-1.98, -40.3, -1.51, -4.01]` — same shape as Quanser-reference `[-2.24, 53.86, -1.70, 6.53]`.

---

## Phase 8 — Hardware test still failed, then a research dive

Despite the now-physical model, the hardware was still saturating and throwing the arm. User asked for deeper research:

> "we need to take a step back and research once more again. clearly read the science behind each step and understand. everything we have done so far has not worked at all. complete failure."

Researched. Found a working Python-based balance reference (`QuanserInterface.jl` via PythonCall) with K = [-2.85, -24.4, -0.99, -2.00] — essentially the same shape as mine. So K wasn't the problem.

Key insights from research:
1. **Quanser deadband compensation** is enabled by default at 0.3 V (hypothesised: the firmware adds 0.3 V to commands, amplifying noise).
2. Working Python implementations use **task-based hardware-timed I/O at 200 Hz**, not `time.sleep(1ms)`. Bounded jitter matters more than raw sample rate.
3. **Linearization sign issue**: Cazzolato α=0 down vs Quanser α=0 up. Easy to flip the gravity-term sign in `A_lin` and design a controller that stabilises the wrong equilibrium.

User pushed back hard:

> "did you test it? did you test each fact and impact? you are connected to the machine"

So I tested.

---

## Phase 9 — Direct hardware tests destroyed several hypotheses

### Test A — voltage staircase

Apply +0.05, +0.10, +0.15, +0.20, +0.30, +0.50 V for 1 s each:

```
+0.05 V → 0 motion
+0.10 V → 0 motion
+0.15 V → 0 motion
+0.20 V → 0 motion       (so far nothing moving)
+0.30 V → 0.24 rad       (motor wakes up)
+0.50 V → 0.76 rad
```

**The deadband-compensation hypothesis was WRONG.** There is NO firmware deadband compensation on this setup. The motor itself has a real ~0.30 V physical deadband — below that voltage, brush friction holds the rotor still.

This also means my "Coulomb friction μ_c ≈ 0.0015 N·m → breakaway voltage 0.27 V" was correct in spirit, just mis-named. It's the **motor's physical deadband**, not bearing Coulomb. Saved both as hardware-quirks memory.

### Test B (motor-nudge variant) — encoder sign check

Apply +0.3 V briefly to the arm. With pendulum hanging, the pendulum gets perturbed via the coupling. Observe sign of α response.

Result: **positive α response** to +V command. The pendulum encoder direction MATCHES the model assumption.

### Test (Spring return with motor disabled)

Drive arm to +0.85 rad, then **disable** the motor enable line entirely (states[0]=0). Compare with motor=0V.

```
motor=0 V    : arm returns 95% to home
motor disabled: arm returns 91% to home
```

**Confirmed: the cable spring is PHYSICAL.** Not a firmware artifact, not electronic. The k_cable term in the model is real.

---

## Phase 10 — Hardware testing of the controller, still failing

With the physical model and the right K, ran the balance controller. Failures continued:
- "Arm thrown one direction hard, then pendulum drops"
- "No motor activity on green LED at all"

Made multiple defensive modifications to `lab_control.py`:
- Loosened Kalman: `Rn` from 1e-5 → 1e-3 (less noise amplification at the cost of slower estimates).
- Increased LQR R: 1 → 5 (gentler K, less prone to saturation).
- Reduced `u_max`: 10 V → 5 V (safety limit).
- Switched engagement protocol: from "wait for release detection" to "engage on entering angle band".
- Excluded μ_c from the design linearization (the tanh derivative issue).

Hardware kept failing.

---

## Phase 11 — The unstable mode rate (testing upright dynamics, not just hanging-down)

User's critical observation:

> "remember you are also testing hanging down state"

Right — ALL my Test A/B/C/E experiments were with the pendulum hanging-down. The balance problem is at UPRIGHT — different physics regime.

Wrote `test_upright_3trials.py`: 3 separate upright-release trials with proper stability detection. User holds upright, script waits for clean release, records 4 s of fall.

Results:

| Trial | Empirical unstable pole | τ₂× |
|-------|------------------------|-----|
| 1     | +14.7 rad/s            | 47 ms |
| 2     | +16.1 rad/s            | 43 ms |
| 3     | +14.3 rad/s            | 49 ms |
| **mean** | **+15.0 rad/s**     | **46 ms** |

Model predicts +13.5 rad/s, 51 ms — **11% off**. The model IS in the right neighborhood.

Also noticed: during each 5 s free-fall, the arm sweeps ±0.5 rad just from pendulum coupling. **The Furuta coupling is real and large.**

---

## Phase 12 — Why does the controller still fail?

With model fine and K right, why are we still getting the "arm thrown" failure? Studied the saved log of one balance run in detail.

Key timeline (in a trial that "caught" for 200 ms):
```
t=0 (released):     dev_α =  +0.04, u = +0.68V
t=50ms:             dev_α = +0.04, u = +1.25V
t=100ms:            dev_α = +0.043, θ = +0.18 (arm moved 10° in 100ms)
t=300ms:            θ = +0.90 (arm at 50°!)
t=500ms:            dev_α exited catch band; controller disengaged
```

The controller was applying voltage in the right direction. The arm was moving aggressively. The pendulum tilt stayed small. But the **arm was being thrown by the controller's own response to noise**.

At t=0, with `xhat=[0,0,0,0]`, the LQR commands `u = -K[1]·α_meas = +1V` for a 0.04 rad tilt. But because of the Kalman observer, by t=50ms `xhat[3]` (pendulum velocity estimate) was already large (the Kalman extrapolated from the position change). The K[3]·xhat[3] term saturated u toward ±10V.

This is **noise amplification by the observer**, exactly the failure mode described in the research.

---

## Phase 13 — The breakthrough: the timing problem

Decided to record the ENCODER continuously through a full trial timeline to see exactly when the pendulum moves. Used `log_through_timeline.py`:

User instruction: *"hold the pendulum upright through the whole 15 seconds; ignore the LED transitions."*

Result was startling:

```
t=0.00 to 1.4 s:  α = 0       (you held upright)
t=1.4 s:           α = +0.01    (motion starts)
t=1.6 s:           α = -0.11    (falling)
t=2.0 s:           α = -2.27    (almost at hanging-down)
t=2.5 s onwards:   α = -3.11    (settled at hanging-down)

LED was STILL BLUE until t=8.0 s.
```

**The user couldn't actually hold the pendulum upright for more than ~1.4 seconds.** The pendulum slipped, fell, and was at hanging-down 5 seconds before the controller even went live.

User confirmed: yes, holding the unstable upright equilibrium is genuinely hard. The 8-second blue countdown was physically impossible.

---

## Phase 14 — The other breakthrough: drop the Kalman

Wrote `trial_v6_instant.py` — no countdown, controller engages immediately when Servo3 opens (encoders zero at user's upright pose).

Hardware test: caught for 170 ms, then lost. Looking at the catch:
- Release at dev_α = +0.03
- 50 ms later: u = +0.4 V (just at deadband threshold; motor barely producing torque)
- 100 ms later: dev_α flipped to −0.1 (overshoot)
- 150 ms later: dev_α = −0.5 (out of band)

The Kalman observer's `xhat[1]` was about **1/3 of the actual `dev_α`**. The observer was lagging because during the 1.7 seconds of user-hold before release, the Kalman had accumulated bias from encoder noise.

**Decision: drop the Kalman entirely.** Use direct measurements (`dev_θ`, `dev_α`) with a smoothed finite-difference velocity (3-sample linear regression). Apply the LQR K to this measured state vector.

Also bumped R from 5 to 1 (K[1] grows from −23 to −40), making the controller respond more strongly at small tilts, and raised `u_max` back to 10 V.

---

## Phase 15 — IT WORKED

User ran `trial_v7_pd_direct.py`:

```
longest balanced span: 7999 ms (the entire run window)
held to end: TRUE
max |dev_α|: 0.009 rad (1°)
max |u|: 7.04 V
arm range: [-0.107, 0.000] rad
```

**The pendulum balanced for the full 8 seconds, within ±1° of upright. The arm barely moved. The motor never saturated.**

---

## What worked, in summary

| Component | Setting | Why |
|---|---|---|
| Model | 10-parameter Furuta + `k_cable` + `μ_c`, constrained fit | Pure Cazzolato & Prime misses real physics on this unit |
| Geometric params | Locked to Quanser-published values | Unconstrained fits land in bad local minima |
| Linearization | EXCLUDE `μ_c` term | Smooth Coulomb has huge derivative at v=0, breaks LQR |
| K from LQR | R=1, Q=diag(1,50,1,5) | R=5 produces K too soft to escape motor deadband |
| Observer | NONE (direct PD on measurements) | Kalman accumulated noise bias during the hold period |
| Velocity estimate | 3-sample linear regression | Faster than 5+; less noisy than 1-sample diff |
| Deadband FF | u += 0.30·sign(u) when |u|>0.2 | Motor produces zero torque below 0.3 V |
| u_max | 10 V | 5 V wasn't enough torque to catch fast releases |
| Engagement protocol | **NO countdown**; engage instantly | User can't hold upright for >1.4 seconds |

## What failed, and why

- **Long countdowns**: user can't hold the unstable equilibrium that long. Pendulum slips, controller engages with pendulum already at hanging-down.
- **Kalman with tight Rn (1e-5)**: amplified encoder noise into phantom velocity → controller saturates.
- **Kalman with loose Rn (1e-3)**: too laggy; can't follow real fall in 150 ms catch window.
- **Soft K (R=5)**: commands stay below 0.3 V motor deadband → no torque → no catch.
- **u_max = 5 V**: not enough torque budget.
- **Pure Furuta model (no `k_cable`, no `μ_c`)**: fits the data with inflated `kg` (3.75× Quanser-published) — model wrong, controller wrong.
- **Unconstrained 10-parameter fit**: identifiability problem; lands in non-physical local minima with terrible linearization.
- **Releasing on red LED** (in the multi-phase protocols): by the time red came on, the controller had already disengaged because the pendulum had slipped during blue/green.

## Engineering lessons

1. **Test on hardware, don't theorize.** Several hours were lost to a "deadband_compensation = 0.3 V firmware default" hypothesis from a research dive. A 10-line voltage staircase test on hardware demolished it in 30 seconds.
2. **Identification residual is not validation.** Any reasonably flexible model can fit time-series data with low residual. Cross-check the fit's predictions against simple direct measurements (steady-state arm position vs voltage, breakaway voltage, spring-return amount).
3. **Constrain what you know.** Quanser publishes the geometric parameters of the Qube. Locking them and only fitting lab-specific terms eliminates whole categories of bad local minima.
4. **Test in the right regime.** All my early hardware diagnostics were with the pendulum hanging-down. The balance problem is at upright. Different state, different dominant physics. Do the same tests at both.
5. **Don't use a Kalman if direct measurements work.** Observer noise amplification is a real failure mode on quantized encoder data, especially during long hold periods before the actual dynamics start.
6. **Engineering > theory** for hardware UX. The 8-second countdown was a "harmless" design choice that made the test physically impossible. Profile your protocol against the human in the loop.
7. **Save what works as memory immediately.** The configuration that balances the pendulum has at least 8 specific choices interacting; the diary and the memory file ensure we can recreate it later.

---

## Files of interest

- `lab_collect.py`, `lab_collect_2.py` — batch collection
- `data/lab_collect_2/` — the v2 recordings (constrained-fit input)
- `lab_identify.py` — 10-parameter constrained fit
- `data/identified_params.json` — current parameter set (10 keys)
- `data/identified_params_v1.json`, `_v2.json` — older snapshots with metadata
- `/tmp/trial_v7_pd_direct.py` — the winning balance controller
- `lab_control.py` — needs to be updated with the v7 design

---

*Written 2026-05-27, after a multi-day iteration loop. Total compute: many headless fit runs, a dozen hardware diagnostic scripts, and a small library of failed balance attempts. The breakthrough was empirical, not theoretical.*
