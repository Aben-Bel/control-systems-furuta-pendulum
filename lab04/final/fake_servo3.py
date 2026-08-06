"""fake_servo3.py — a drop-in simulator for the Quanser QUBE Servo 3.

Mirrors the ``applied_maths_lab.Servo3`` interface (context-manager plus
``read_encoder`` / ``motor`` / ``LED``), but instead of touching hardware it
integrates the nonlinear Furuta-pendulum model in real time in response to
``motor()``. Any controller loop written as::

    with machine as servo:
        servo.motor(0.0)
        theta = servo.read_encoder(0, "radians")
        alpha = servo.read_encoder(1, "radians")
        servo.motor(u)

runs **unchanged** whether ``machine`` is a real ``Servo3()`` or a
``FakeServo3(params)`` — so you can develop a controller entirely in
simulation and then swap one line for the hardware.

Example
-------
    import json
    from fake_servo3 import FakeServo3

    params = json.load(open("data/<batch>/identified_params.json"))
    # small initial nudge — energy swing-up does nothing from *exact* rest
    with FakeServo3(params, x0=(0.0, 0.05, 0.0, 0.0)) as servo:
        servo.motor(0.0)
        alpha = servo.read_encoder(1, "radians")

State / conventions
-------------------
    x = [theta, alpha, theta_dot, alpha_dot]
    encoder 0 -> theta (arm),   encoder 1 -> alpha (pendulum)
    alpha = 0 hanging,          alpha = pi upright
"""

import time

import numpy as np
from scipy.integrate import solve_ivp


class FakeServo3:
    """Simulated Servo 3. Pass the identified Furuta aggregates as ``params``.

    Parameters
    ----------
    params : mapping
        Must contain the 8 aggregates ``A, B, D, E, G, Dr, Dp, kg``
        (Cazzolato & Prime eq. 19). A 10-key identified-params dict works too —
        only these keys are read.
    x0 : tuple
        Initial state ``(theta, alpha, theta_dot, alpha_dot)``; default is
        hanging at rest.
    """

    _KEYS = ("A", "B", "D", "E", "G", "Dr", "Dp", "kg")

    def __init__(self, params, x0=(0.0, 0.0, 0.0, 0.0),
                 zero=(0.0, 0.0, 0.0, 0.0), noise=0.0003, noise_seed=7,
                 k_cable=None, mu_c=None, deadband=0.30, arm_limit=2.0,
                 encoder_step=2.0 * np.pi / 2048.0,
                 Dr_scale=0.05,
                 dt=0.00144, jitter=0.10, jitter_seed=11):
        # `zero` mimics the real Servo3 zeroing its encoders at the pose it was
        # opened in: read_encoder returns (state - zero). Hanging-zero swing-up
        # uses zero=(0,0,0,0); upright-zero balance uses zero=(0, pi, 0, 0).
        self._zero = np.array(zero, dtype=float)
        # additive Gaussian measurement noise on the ANGLE reads (std in rad),
        # exactly the form in the prof's sysid notebook. Seeded for reproducibility.
        self._noise = float(noise)
        self._rng = np.random.default_rng(noise_seed)
        (self._A, self._B, self._D, self._E,
         self._G, self._Dr, self._Dp, self._kg) = (
            float(params[k]) for k in self._KEYS
        )
        # Empirical scaling on arm damping. The identified Dr (≈3.7e-3) was
        # fit to small-signal step/sine data; under large-amplitude swing-up
        # the real arm behaves with much less effective damping. With the
        # identified value, sim arm pump caps at ±24° and never reaches
        # upright — vs hardware ±91° catching in ~1.7 s. Empirically
        # Dr_scale=0.05 reproduces hardware arm peaks (~80–90°), pendulum
        # velocity (~30 rad/s), and the "catches briefly, doesn't hold"
        # character of real LQR catches. Set Dr_scale=1.0 to use the
        # identified value as-is.
        self._Dr *= float(Dr_scale)
        # Real-hardware effects the 8-aggregate model leaves out. Use the value
        # from `params` if it was identified there, else the archive 10-key
        # defaults; `deadband` is the ~0.3 V motor dead-zone.
        self._k_cable = (float(params.get("k_cable", 1.0e-5))
                         if k_cable is None else float(k_cable))
        self._mu_c = (float(params.get("mu_c", 1.05e-5))
                      if mu_c is None else float(mu_c))
        self._deadband = float(deadband)
        # hard arm end-stops at ±arm_limit — matches the real Qube which tops
        # out around ±2.0 rad (~115°), NOT the full ±π. Constant-V experiments
        # showed the arm pegs at +2.02 rad after ~0.5 s of 1 V applied.
        self._arm_limit = float(arm_limit)
        # encoder quantisation step (real Qube ≈ 2π/2048 ≈ 0.00307 rad/count).
        # This dominates Gaussian noise as the source of velocity-estimate
        # jitter, which is what forces real loops onto a Kalman observer / a
        # smoothed finite difference; set to 0 to disable.
        self._encoder_step = float(encoder_step)
        # Fixed simulation step. dt=<number> → DETERMINISTIC: the plant advances
        # by exactly this much once per control cycle (one motor() call),
        # independent of how fast the loop actually ran — so every run is bit-for-
        # bit identical regardless of machine load. dt=None → legacy real-time
        # mode (advance by the wall-clock time elapsed on each read), which is
        # only reproducible on an unloaded machine; use it solely to mimic
        # hardware latency. The run loops read this `dt` (real Servo3 has none and
        # falls back to wall-clock).
        self.dt = float(dt) if dt is not None else None
        self.t = 0.0            # virtual time, advanced once per control cycle
        # Timing jitter: each control cycle actually lasts dt·(1 ± jitter·U),
        # modelling a real loop whose period wobbles with scheduling. jitter=0 →
        # perfectly regular (fully deterministic). The plant AND the observer see
        # this same wobbled step (real hardware measures its own elapsed time, so
        # they always agree) — so this stress-tests timing robustness, not a
        # plant/estimator mismatch. Seeded, so a given jitter is still reproducible.
        self._jitter = float(jitter)
        self._jitter_seed = int(jitter_seed)
        self._jit_rng = np.random.default_rng(jitter_seed)
        self.x = np.array(x0, dtype=float)
        self.u = 0.0
        self._last = None
        self.true_log = []   # ground-truth clean readings (FakeServo3-only)

    # --- context manager: same shape as Servo3() ---------------------------
    def __enter__(self):
        self._last = time.time()
        self.t = 0.0
        self._jit_rng = np.random.default_rng(self._jitter_seed)  # reproducible per run
        self.true_log = []   # reset ground truth per run
        return self

    def __exit__(self, *exc):
        self.u = 0.0
        return False

    # --- nonlinear plant (Cazzolato & Prime eq. 19, + real-rig effects) ----
    def _rhs(self, t, x):
        A, B, D, E = self._A, self._B, self._D, self._E
        G, Dr, Dp, kg = self._G, self._Dr, self._Dp, self._kg
        theta, alpha, dtheta, dalpha = x
        s, c = np.sin(alpha), np.cos(alpha)
        M = np.array([[A + B * s * s, E * c],
                      [E * c,         D]])
        # motor dead-zone: no torque until |V| exceeds the deadband
        v = np.sign(self.u) * max(0.0, abs(self.u) - self._deadband)
        # Coulomb friction on the arm (smoothed sign)
        coulomb = self._mu_c * np.tanh(dtheta / 0.05)
        f = np.array([
            kg * v - Dr * dtheta - self._k_cable * theta - coulomb
            - 2.0 * B * s * c * dtheta * dalpha + E * s * dalpha ** 2,
            -Dp * dalpha + B * s * c * dtheta ** 2 - G * s,
        ])
        ddq = np.linalg.solve(M, f)
        return [dtheta, dalpha, ddq[0], ddq[1]]

    def _step(self, dt):
        """Integrate the plant forward by `dt`, holding the last commanded
        voltage (zero-order hold), then apply the arm end-stops."""
        if dt <= 0:
            return
        self.x = solve_ivp(self._rhs, (0.0, dt), self.x,
                           method="RK45").y[:, -1]
        # arm hits a wall -> clamp position, kill into-the-wall velocity
        if self.x[0] > self._arm_limit:
            self.x[0] = self._arm_limit
            self.x[2] = min(self.x[2], 0.0)
        elif self.x[0] < -self._arm_limit:
            self.x[0] = -self._arm_limit
            self.x[2] = max(self.x[2], 0.0)

    def _advance_wallclock(self):
        """Legacy real-time advance: step by the wall-clock time elapsed since
        the last read. Used only when `self.dt is None`."""
        now = time.time()
        self._step(now - self._last)
        self._last = now

    # --- Servo3 surface ----------------------------------------------------
    def read_encoder(self, channel, units="radians"):
        """0 -> arm theta, 1 -> pendulum alpha. Always radians.
        Reported relative to the `zero` pose (like the real Servo3), with
        additive Gaussian noise N(0, noise**2) if `noise` > 0.

        In fixed-step mode the plant is advanced by `motor()`, so reads just
        report the current state; in real-time mode each read advances the
        plant by the elapsed wall-clock time."""
        if self.dt is None:
            self._advance_wallclock()
        reading = self.x[channel] - self._zero[channel]
        if self._noise > 0.0:
            reading += self._rng.normal(0.0, self._noise)
        if self._encoder_step > 0.0:
            reading = round(reading / self._encoder_step) * self._encoder_step
        return float(reading)

    def motor(self, voltage):
        self.u = float(voltage)
        # record the clean (noise-free, zero-referenced) reading — one per tick,
        # since the loop calls motor() once after reading the encoders.
        self.true_log.append((self.x - self._zero).copy())
        # fixed-step mode: take exactly one plant step per control cycle, so the
        # run is independent of how fast the loop ran. The step is dt, optionally
        # wobbled by ±jitter to stress-test timing robustness.
        if self.dt is not None:
            step_dt = self.dt
            if self._jitter > 0.0:
                step_dt *= 1.0 + self._jitter * self._jit_rng.uniform(-1.0, 1.0)
            self._step(step_dt)
            self.t += step_dt

    def LED(self, **kwargs):
        pass
