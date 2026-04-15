# qube_sim.py
#
# Digital twin of the Quanser Qube Servo 3 with inverted pendulum.
#
# Drop-in replacement for Servo3 in applied_maths_lab.py.
# Swap one import line. Everything else in your code stays the same.
#
#   from applied_maths_lab import Servo3        # real hardware
#   from qube_sim import Servo3Sim as Servo3    # headless simulation
#   from qube_sim import Servo3SimGUI as Servo3 # simulation + live window
#
# -------------------------------------------------------------------
# Physics: Furuta Pendulum
# -------------------------------------------------------------------
# The Qube Servo 3 IS a Furuta pendulum. It is NOT a simple pendulum.
# The difference:
#
#   Simple pendulum: one rod, one pivot, fixed base.
#   Furuta pendulum: DC motor drives a horizontal arm (Arm 1, encoder 0).
#                    A pendulum (Arm 2, encoder 1) hangs from the TIP
#                    of Arm 1 and rotates freely in the vertical plane.
#
# The arm and pendulum are COUPLED. Arm rotation creates Coriolis and
# centripetal forces on the pendulum. Pendulum motion loads the arm.
# This coupling cannot be ignored.
#
# Source: Cazzolato & Prime (2011), "On the Dynamics of the Furuta
#         Pendulum", Journal of Control Science and Engineering,
#         Article ID 528341. Equation 31 (simplified form).
#
# Equations of motion (simplified, slender arms, J2yy = J2zz = J2):
#
#   [J0' + J2'sin²(phi),  -m2*L1*l2*cos(phi)] [theta1_ddot]   [RHS1]
#   [-m2*L1*l2*cos(phi),   J2'               ] [phi_ddot   ] = [RHS2]
#
#   RHS1 = tau1 - m2*L1*l2*sin(phi)*phi_dot²
#                - theta1_dot*phi_dot*J2'*sin(2phi) - b1*theta1_dot
#
#   RHS2 = tau2 + (1/2)*theta1_dot²*J2'*sin(2phi)
#                - b2*phi_dot + g*m2*l2*sin(phi)
#
#   tau1 = Km*(V - Km*theta1_dot)/Rm  (motor torque, inductance neglected)
#   tau2 = 0                           (no disturbance torque)
#
# Coordinate convention:
#   theta1 (encoder 0) = arm angle in horizontal plane
#   phi    (encoder 1) = pendulum angle,  0 = UPRIGHT,  pi = HANGING
#
# Note on sign convention: the paper uses theta2 = 0 as hanging (stable).
# We use phi = theta2_paper - pi so phi = 0 is upright. This substitution
# changes sin(theta2_paper) -> -sin(phi) and cos(theta2_paper) -> -cos(phi),
# which flips the gravity term in RHS2 to +g*m2*l2*sin(phi), correctly
# giving instability at phi = 0.
#
# Composite inertia terms (from paper, parallel axis theorem):
#   J1' = J1 + m1*l1²   (arm about pivot)
#   J2' = J2 + m2*l2²   (pendulum about pivot)
#   J0' = J1' + m2*L1²  (total inertia seen by motor)
#
# Linearised eigenvalues at upright equilibrium (from paper eq.37):
#   lambda = +/- sqrt( g*m2*l2*J0' / (J0'*J2' - m2²*L1²*l2²) )
#   With Qube Servo 3 parameters: lambda_1 ≈ +12.98 rad/s (unstable)
# -------------------------------------------------------------------

import numpy as np
import threading
import time
import contextlib
import math


# -------------------------------------------------------------------
# Physical parameters — Quanser Qube Servo 3
# -------------------------------------------------------------------
_PARAMS = {
    "g":    9.81,       # gravitational acceleration (m/s^2)
    # Arm (Arm 1, driven by motor)
    "L1":   0.085,      # arm length (m)
    "l1":   0.0425,     # arm centre of mass from pivot (m)  = L1/2
    "m1":   0.095,      # arm mass (kg)
    "J1":   5.72e-5,    # arm MOI about centre of mass (kg.m^2) = m1*L1^2/12
    "b1":   1.0e-3,     # arm viscous damping (N.m.s/rad)
    # Pendulum (Arm 2, free)
    "L2":   0.129,      # pendulum length (m)
    "l2":   0.0645,     # pendulum centre of mass from pivot (m) = L2/2
    "m2":   0.024,      # pendulum mass (kg)
    "J2":   3.33e-5,    # pendulum MOI about centre of mass (kg.m^2) = m2*L2^2/12
    "b2":   5.0e-5,     # pendulum viscous damping (N.m.s/rad)
    # DC motor (Quanser specs)
    "Rm":   8.4,        # motor resistance (Ohm)
    "Km":   0.042,      # torque constant = back-EMF constant (N.m/A = V.s/rad)
    # Simulation
    "h":    0.001,      # integration step size (s)
    "V_max": 10.0,      # motor voltage saturation (V)
    # Sensor noise standard deviation (rad) — set to 0 for noiseless
    "noise_p": 5e-4,
    "noise_m": 5e-4,
}


class Servo3Sim(contextlib.AbstractContextManager):
    """
    Digital twin of the Quanser Qube Servo 3 with inverted pendulum.

    Uses the correct Furuta pendulum dynamics from:
    Cazzolato & Prime (2011), 'On the Dynamics of the Furuta Pendulum'.

    API is identical to applied_maths_lab.Servo3:
        .motor(voltage)
        .read_encoder(encoder_id=0, return_type='radians')
        .LED(red, green, blue)

    Additional (simulation only):
        .read_state()  full state vector [theta1, phi, theta1_dot, phi_dot]

    Encoder conventions:
        encoder 0 = arm angle theta1 (horizontal plane)
        encoder 1 = pendulum angle phi (0 = upright, pi = hanging)

    Parameters
    ----------
    initial_theta_p : float
        Initial pendulum angle from upright (rad). Default 0.02.
        Must be nonzero to observe instability.
    initial_theta1 : float
        Initial arm angle (rad). Default 0.
    params : dict, optional
        Override any entry in _PARAMS.

    Example
    -------
    from qube_sim import Servo3Sim as Servo3
    import time

    history = []
    with Servo3(initial_theta_p=0.02) as servo:
        for _ in range(500):
            servo.motor(0.0)
            theta = servo.read_encoder(encoder_id=1)
            history.append(theta)
            time.sleep(0.001)
    """

    def __init__(self, params=None, initial_theta_p=0.02, initial_theta1=0.0):
        p = dict(_PARAMS)
        if params is not None:
            p.update(params)
        self._p = p

        # State: [theta1, phi, theta1_dot, phi_dot]
        self._state = np.array([
            float(initial_theta1),
            float(initial_theta_p),
            0.0,
            0.0,
        ])

        self._voltage = 0.0
        self._lock    = threading.Lock()
        self._running = False
        self._thread  = None

        # Pre-compute composite inertia terms (constant throughout simulation)
        J1p       = p["J1"] + p["m1"] * p["l1"]**2
        J2p       = p["J2"] + p["m2"] * p["l2"]**2
        J0p       = J1p + p["m2"] * p["L1"]**2
        self._J2p = J2p
        self._J0p = J0p

    # -------------------------------------------------------------------
    # Public API  (matches applied_maths_lab.Servo3)
    # -------------------------------------------------------------------

    def motor(self, voltage=0.0):
        """Apply motor voltage (V). Clamped to +/- V_max."""
        v = float(voltage)
        v = max(-self._p["V_max"], min(self._p["V_max"], v))
        with self._lock:
            self._voltage = v

    def read_encoder(self, encoder_id=0, return_type: str = "radians"):
        """
        Read encoder value.

        encoder_id = 0  arm angle theta1
        encoder_id = 1  pendulum angle phi  (0 = upright, pi = hanging)

        return_type: 'radians' (default), 'degrees', other = fraction.
        """
        with self._lock:
            theta1 = self._state[0]
            phi    = self._state[1]

        if encoder_id == 0:
            value = theta1 + np.random.normal(0, self._p["noise_m"])
        else:
            value = phi    + np.random.normal(0, self._p["noise_p"])

        if return_type.lower() == "radians":
            return value
        elif return_type.lower() == "degrees":
            return math.degrees(value)
        else:
            return value / (2 * math.pi)

    def LED(self, red=0.0, green=0.0, blue=0.0):
        """No-op. Matches real hardware signature."""
        pass

    def read_state(self):
        """
        Return full state [theta1, phi, theta1_dot, phi_dot].
        NOT available on real hardware. Use only for plots/debugging.
        """
        with self._lock:
            return self._state.copy()

    # -------------------------------------------------------------------
    # Context manager
    # -------------------------------------------------------------------

    def __enter__(self):
        self._running = True
        self._thread  = threading.Thread(
            target=self._simulation_loop,
            daemon=True,
            name="Servo3Sim"
        )
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._running = False
        with self._lock:
            self._voltage = 0.0
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        return None

    # -------------------------------------------------------------------
    # Physics: Furuta pendulum equations of motion
    # -------------------------------------------------------------------

    def _f(self, state, voltage):
        """
        f(x, u): Furuta pendulum dynamics from Cazzolato & Prime eq.31.

        State x = [theta1, phi, theta1_dot, phi_dot]
        where phi = 0 is upright (unstable) and phi = pi is hanging (stable).

        The equations of motion are solved as a 2x2 linear system in the
        two angular accelerations [theta1_ddot, phi_ddot] at each step.
        The mass matrix and RHS depend on the current state and input.
        """
        p  = self._p
        theta1, phi, theta1_dot, phi_dot = state

        # Motor torque: tau1 = Km*(V - Km*theta1_dot)/Rm
        # Derived from Kirchhoff's law with inductance neglected (eq.39-40)
        tau1 = p["Km"] * (voltage - p["Km"] * theta1_dot) / p["Rm"]
        tau2 = 0.0   # no external disturbance on pendulum

        sp  = math.sin(phi)
        cp  = math.cos(phi)
        s2p = math.sin(2.0 * phi)

        J2p    = self._J2p
        J0p    = self._J0p
        m2L1l2 = p["m2"] * p["L1"] * p["l2"]

        # --- Mass matrix (2x2) ---
        # M11 = J0' + J2'*sin²(phi)
        # M12 = M21 = -m2*L1*l2*cos(phi)   [negative after phi substitution]
        # M22 = J2'
        M11   = J0p + J2p * sp**2
        M12   = -m2L1l2 * cp
        M22   = J2p
        det_M = M11 * M22 - M12 * M12

        # --- RHS vectors ---
        # Row 1 (arm equation):
        # All non-acceleration terms moved from LHS to RHS.
        # centripetal term from pendulum: -m2*L1*l2*sin(theta2_paper)*phi_dot^2
        #   after substitution sin(theta2_paper)=-sin(phi): +m2*L1*l2*sin(phi)*phi_dot^2
        #   this is then subtracted from RHS (came from LHS with negative sign):
        #   => -m2*L1*l2*sin(phi)*phi_dot^2
        RHS1 = (tau1
                - m2L1l2 * sp * phi_dot**2
                - theta1_dot * phi_dot * J2p * s2p
                - p["b1"] * theta1_dot)

        # Row 2 (pendulum equation):
        # gravity term after phi substitution: -g*m2*l2*sin(phi) on LHS
        # moved to RHS: +g*m2*l2*sin(phi)
        # Near phi=0 (upright): +g*m2*l2*phi > 0 for phi > 0  =>  UNSTABLE
        RHS2 = (tau2
                + 0.5 * theta1_dot**2 * J2p * s2p
                - p["b2"] * phi_dot
                + p["g"] * p["m2"] * p["l2"] * sp)

        # --- Solve 2x2 system via Cramer's rule ---
        if abs(det_M) < 1e-15:
            theta1_ddot = 0.0
            phi_ddot    = 0.0
        else:
            theta1_ddot = (M22 * RHS1 - M12 * RHS2) / det_M
            phi_ddot    = (M11 * RHS2 - M12 * RHS1) / det_M

        return np.array([theta1_dot, phi_dot, theta1_ddot, phi_ddot])

    def _step(self, voltage):
        """
        Advance state by one step h using 4th-order Runge-Kutta.

        RK4 uses four evaluations of f per step, giving fourth-order
        accuracy. This is necessary here because the fast pendulum
        dynamics (eigenvalue ~13 rad/s) accumulate visible energy drift
        with Euler's method over hundreds of steps.
        """
        h  = self._p["h"]
        x  = self._state
        k1 = self._f(x,            voltage)
        k2 = self._f(x + h/2 * k1, voltage)
        k3 = self._f(x + h/2 * k2, voltage)
        k4 = self._f(x + h    * k3, voltage)
        self._state = x + (h / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

    def _simulation_loop(self):
        """Background thread: runs physics forward at real-time speed."""
        h = self._p["h"]
        while self._running:
            t0 = time.perf_counter()
            with self._lock:
                v = self._voltage
            self._step(v)
            wait = h - (time.perf_counter() - t0)
            if wait > 0:
                time.sleep(wait)


# -------------------------------------------------------------------
# GUI visualizer
# -------------------------------------------------------------------

class Servo3SimGUI(Servo3Sim):
    """
    Servo3Sim with a live tkinter window showing the Furuta pendulum.

    Inherits all physics and API from Servo3Sim unchanged.
    Adds one background thread driving a tkinter canvas at ~50 fps.

    The window shows:
      - A top-down view of the horizontal arm (blue, encoder 0)
      - A side view of the pendulum rod (red, encoder 1)
      - Numeric readouts of both angles and motor voltage
      - A scrolling angle history plot

    Usage:
        from qube_sim import Servo3SimGUI as Servo3

        with Servo3(initial_theta_p=0.02) as servo:
            for _ in range(500):
                servo.motor(0.0)
                theta = servo.read_encoder(encoder_id=1)
                time.sleep(0.001)
    """

    _GUI_FPS = 50

    def __enter__(self):
        super().__enter__()
        self._gui_running = True
        self._gui_thread  = threading.Thread(
            target=self._run_gui,
            daemon=True,
            name="Servo3SimGUI"
        )
        self._gui_thread.start()
        time.sleep(0.15)
        return self

    def __exit__(self, *exc):
        self._gui_running = False
        super().__exit__(*exc)
        return None

    def _run_gui(self):
        try:
            import tkinter as tk
        except ImportError:
            print("[Servo3SimGUI] tkinter not available — GUI disabled.")
            return

        root = tk.Tk()
        root.title("Qube Servo 3 — Furuta Pendulum")
        root.resizable(False, False)
        root.configure(bg="#1e1e2e")

        W, H   = 560, 600
        CX, CY = 280, 220   # motor pivot on canvas
        ARM_PX = 90          # arm length in pixels (encoder 0 view: top-down)
        PEN_PX = 140         # pendulum length in pixels (encoder 1 view: side)

        canvas = tk.Canvas(root, width=W, height=H,
                           bg="#1e1e2e", highlightthickness=0)
        canvas.pack()

        HIST          = 300
        angle_history = [0.0] * HIST

        def redraw():
            if not self._gui_running:
                root.destroy()
                return

            st     = self.read_state()
            theta1 = st[0]   # arm angle
            phi    = st[1]   # pendulum angle (0=upright)
            with self._lock:
                voltage = self._voltage

            canvas.delete("all")

            # --- grid ---
            for gx in range(0, W, 40):
                canvas.create_line(gx, 0, gx, H, fill="#2a2a3e", width=1)
            for gy in range(0, H, 40):
                canvas.create_line(0, gy, W, gy, fill="#2a2a3e", width=1)

            # --- title ---
            canvas.create_text(W//2, 14,
                text="QUBE SERVO 3  —  FURUTA PENDULUM",
                fill="#8888ff", font=("Courier", 12, "bold"))

            # ============================================================
            # LEFT PANEL: top-down view of horizontal arm (encoder 0)
            # ============================================================
            lx, ly = 140, CY   # left panel centre
            canvas.create_text(lx, ly - 110,
                text="TOP VIEW\nArm (encoder 0)",
                fill="#5566aa", font=("Courier", 9), justify="center")

            # motor body
            canvas.create_oval(lx-14, ly-14, lx+14, ly+14,
                fill="#3a3a5a", outline="#7a7aaa", width=2)

            # arm
            ax = lx + ARM_PX * math.cos(theta1)
            ay = ly - ARM_PX * math.sin(theta1)
            canvas.create_line(lx, ly, ax, ay,
                fill="#5588ff", width=5, capstyle="round")
            canvas.create_oval(ax-5, ay-5, ax+5, ay+5,
                fill="#aaccff", outline="#ffffff", width=1)

            # arm angle arc
            canvas.create_arc(lx-30, ly-30, lx+30, ly+30,
                start=0, extent=math.degrees(theta1),
                outline="#334466", style="arc", width=1)

            # ============================================================
            # RIGHT PANEL: side view of pendulum hanging from arm tip
            # ============================================================
            rx, ry = 400, CY   # right panel pivot (arm tip projection)
            canvas.create_text(rx, ry - 110,
                text="SIDE VIEW\nPendulum (encoder 1)",
                fill="#5566aa", font=("Courier", 9), justify="center")

            # pivot dot
            canvas.create_oval(rx-6, ry-6, rx+6, ry+6,
                fill="#aaaaff", outline="#ffffff", width=2)

            # upright guide line
            canvas.create_line(rx, ry - PEN_PX - 15, rx, ry + PEN_PX + 10,
                fill="#2a2a4a", width=1, dash=(4, 4))

            # pendulum rod: phi=0 is upright (negative y in screen)
            px = rx + PEN_PX * math.sin(phi)
            py = ry - PEN_PX * math.cos(phi)
            canvas.create_line(rx, ry, px, py,
                fill="#ff5566", width=5, capstyle="round")
            canvas.create_oval(px-9, py-9, px+9, py+9,
                fill="#ff2244", outline="#ffaaaa", width=2)

            # ============================================================
            # Numeric readouts
            # ============================================================
            def label(text, x, y, color="#ccccdd", size=10):
                canvas.create_text(x, y, text=text, fill=color,
                    font=("Courier", size), anchor="w")

            ry_txt = CY + 80
            label(f"theta1 (arm)      : {math.degrees(theta1):+7.2f} deg"
                  f"  ({theta1:+.4f} rad)", 10, ry_txt)
            label(f"phi    (pendulum)  : {math.degrees(phi):+7.2f} deg"
                  f"  ({phi:+.4f} rad)", 10, ry_txt + 18)
            label(f"voltage (motor)    : {voltage:+7.3f} V", 10, ry_txt + 36)

            # stability indicator
            if abs(phi) < 0.15:
                sc, st_txt = "#44ff88", "NEAR UPRIGHT"
            elif abs(phi) < 1.2:
                sc, st_txt = "#ffaa44", "FALLING"
            else:
                sc, st_txt = "#ff4455", "FALLEN"
            canvas.create_rectangle(370, ry_txt + 24, 550, ry_txt + 44,
                fill=sc + "33", outline=sc, width=1)
            canvas.create_text(460, ry_txt + 34, text=st_txt,
                fill=sc, font=("Courier", 11, "bold"))

            # Furuta eigenvalue readout
            p   = self._p
            J2p = self._J2p
            J0p = self._J0p
            den = J0p * J2p - (p["m2"] * p["L1"] * p["l2"])**2
            if den > 0:
                A42  = p["g"] * p["m2"] * p["l2"] * J0p / den
                lam1 = math.sqrt(A42)
                label(f"lambda_1 = +{lam1:.4f} rad/s  (Furuta, paper eq.37)",
                      10, ry_txt + 58, color="#ffaa44")

            # ============================================================
            # Scrolling angle history plot
            # ============================================================
            angle_history.append(phi)
            if len(angle_history) > HIST:
                angle_history.pop(0)

            px0, py0 = 10,  420
            pw,  ph  = 540, 150
            canvas.create_rectangle(px0, py0, px0+pw, py0+ph,
                fill="#12121e", outline="#3a3a5a", width=1)
            label("phi history (rad) — 0 = upright",
                  px0+4, py0+8, color="#666688", size=9)

            mid_y = py0 + ph // 2
            canvas.create_line(px0, mid_y, px0+pw, mid_y,
                fill="#2a2a4a", width=1)

            scale = (ph / 2) / 1.5
            pts   = []
            for i, th in enumerate(angle_history):
                x = px0 + int(i * pw / HIST)
                y = mid_y - int(th * scale)
                y = max(py0+2, min(py0+ph-2, y))
                pts.extend([x, y])
            if len(pts) >= 4:
                canvas.create_line(*pts, fill="#ff5566", width=1)

            root.after(int(1000 / Servo3SimGUI._GUI_FPS), redraw)

        root.after(0, redraw)

        def on_close():
            self._gui_running = False
            root.destroy()
        root.protocol("WM_DELETE_WINDOW", on_close)
        root.mainloop()


# -------------------------------------------------------------------
# Self-test
# -------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    p   = _PARAMS
    J1p = p["J1"] + p["m1"] * p["l1"]**2
    J2p = p["J2"] + p["m2"] * p["l2"]**2
    J0p = J1p + p["m2"] * p["L1"]**2
    den = J0p * J2p - (p["m2"] * p["L1"] * p["l2"])**2
    A42 = p["g"] * p["m2"] * p["l2"] * J0p / den
    lam = math.sqrt(A42)

    print("Qube Servo 3 — Furuta Pendulum Simulation")
    print(f"  Linearised unstable eigenvalue (paper eq.37):")
    print(f"  lambda_1 = +sqrt(A42) = +{lam:.4f} rad/s")
    print()

    use_gui  = "--gui" in sys.argv
    SimClass = Servo3SimGUI if use_gui else Servo3Sim

    theta_0  = 0.02
    n_steps  = 500
    hist_t   = []
    hist_phi = []

    with SimClass(initial_theta_p=theta_0,
                  params={"noise_p": 0, "noise_m": 0}) as servo:
        servo.motor(0.0)
        t0 = time.perf_counter()
        for _ in range(n_steps):
            phi = servo.read_encoder(encoder_id=1)
            t   = time.perf_counter() - t0
            hist_t.append(t)
            hist_phi.append(phi)
            time.sleep(0.001)

    print(f"{'t (s)':>8}  {'phi (rad)':>10}  {'exp pred':>10}")
    print("-" * 35)
    for i in range(0, n_steps, 100):
        t    = hist_t[i]
        phi  = hist_phi[i]
        pred = theta_0 * math.exp(lam * t)
        print(f"{t:>8.3f}  {phi:>10.5f}  {pred:>10.5f}")

    grew = abs(hist_phi[-1]) > abs(theta_0) * 3
    print()
    print("RESULT:", "Instability CONFIRMED." if grew else "Did not grow.")
    print()
    print("Usage:")
    print("  from qube_sim import Servo3Sim    as Servo3  # headless")
    print("  from qube_sim import Servo3SimGUI as Servo3  # with GUI")
    print("  python qube_sim.py --gui                     # GUI self-test")
