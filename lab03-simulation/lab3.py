# /// script
# dependencies = [
#     "marimo",
#     "matplotlib==3.10.8",
#     "numpy==2.4.4",
# ]
# requires-python = ">=3.11"
# ///

import marimo

__generated_with = "0.23.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    from qube_sim import Servo3Sim as Servo3
    import numpy as np
    import matplotlib.pyplot as plt
    import time

    g = 9.81
    l = 0.129
    h = 0.001

    A = np.array([[0, 1],
                  [(+1)*g/l, 0]])

    B = np.array([[0],
                  [1]])

    # A = np.array([[-3, 1],
    #           [0, -2]])

    # B = np.array([[0],
    #               [1]])

    eigen = np.linalg.eigvals(A)
    print(f"Eigen values: ", eigen)

    u = 0

    def f_lin(state, u, A, B):
        return A @ state + B.flatten() * u

    state = np.array([0.02, 0.0])
    y_simple = []
    for _ in range(500):
        y_simple.append(state[0])
        current_state = state + f_lin(state, u, A, B) * h
        state = current_state

    # Furuta linearized (paper eq.37, full expressions)
    Rm  = 8.4;    Km  = 0.042
    L1  = 0.085;  l1  = 0.0425;  m1 = 0.095;  J1 = 5.72e-5;  b1 = 1e-3
    L2  = 0.129;  l2  = 0.0645;  m2 = 0.024;  J2 = 3.33e-5;  b2 = 5e-5

    J1p = J1 + m1*l1**2
    J2p = J2 + m2*l2**2
    J0p = J1p + m2*L1**2
    den = J0p*J2p - (m2*L1*l2)**2

    A32 = g * m2**2 * l2**2 * L1 / den
    A33 = -b1 * J2p           / den
    A34 = -b2 * m2 * l2 * L1  / den
    A42 = g * m2 * l2 * J0p   / den
    A43 = -b1 * m2 * l2 * L1  / den
    A44 = -b2 * J0p            / den
    B31 = J2p      / den
    B41 = m2*L1*l2 / den

    A_furuta = np.array([
        [0, 0,   1,   0  ],
        [0, 0,   0,   1  ],
        [0, A32, A33 - B31*Km**2/Rm, A34],
        [0, A42, A43 - B41*Km**2/Rm, A44],
    ])

    B_furuta = np.array([[0],
                         [0],
                         [B31 * Km/Rm],
                         [B41 * Km/Rm]])

    eigen_furuta = np.linalg.eigvals(A_furuta)
    print(f"Eigen values Furuta: ", eigen_furuta)

    eigen_furuta = np.linalg.eigvals(A_furuta)
    print(f"Eigen values Furuta: ", eigen_furuta)

    state = np.array([0.0, 0.02, 0.0, 0.0])
    y_furuta_lin = []
    for _ in range(500):
        y_furuta_lin.append(state[1])
        state =  state + f_lin(state, u, A_furuta, B_furuta) * h

    # Servo3Sim
    y_servo = []
    with Servo3(initial_theta_p=0.02, params={"noise_p": 0}) as servo:
        for _ in range(500):
            servo.motor(0.0)
            theta = servo.read_encoder(encoder_id=1)
            y_servo.append(theta)
            time.sleep(0.001)


    fig, ax = plt.subplots()
    ax.plot(y_simple,     label=f"simple inverted  λ={eigen[0].real:.2f}")
    ax.plot(y_furuta_lin, label=f"Furuta linearized λ={eigen_furuta[0].real:.2f}", linestyle="--")
    ax.plot(y_servo,      label="Furuta nonlinear (Servo3Sim)", linestyle=":")
    ax.set_xlabel("step")
    ax.set_ylabel("phi (rad)")
    ax.legend()
    fig
    return A_furuta, B_furuta, Servo3, np, plt, time


@app.cell(hide_code=True)
def _(A_furuta, B_furuta, Servo3, np, plt, time):
    def _():
        import math

        # --- Full 4-state gain via Ackermann pole placement ---
        # Desired poles: pendulum at -8±8j, arm at -4±4j
        def ackermann(A, B, poles):
            n = A.shape[0]
            Cm = np.hstack([np.linalg.matrix_power(A, i) @ B.reshape(-1,1)
                            for i in range(n)])
            p  = np.real(np.poly(poles))
            phi_A = sum(p[i] * np.linalg.matrix_power(A, n-i)
                        for i in range(n+1))
            en = np.zeros(n); en[-1] = 1
            return en @ np.linalg.inv(Cm) @ phi_A

        desired_poles = [-8+8j, -8-8j, -4+4j, -4-4j]
        K_vec = ackermann(A_furuta, B_furuta.flatten(), desired_poles)
        print(f"K = {K_vec}")

        # --- Run Servo3Sim with 4-state closed-loop controller ---
        y_cl_phi      = []
        y_cl_theta1   = []
        y_cl_phidot   = []
        y_cl_theta1dot= []
        y_cl_u        = []

        with Servo3(initial_theta_p=0.02, params={"noise_p": 0}) as servo:
            for _ in range(2000):
                full      = servo.read_state()
                state_vec = np.array(full)              # [theta1, phi, theta1_dot, phi_dot]
                u_cl      = float(-K_vec @ state_vec)
                u_cl      = max(-10., min(10., u_cl))
                servo.motor(u_cl)
                y_cl_phi.append(full[1])
                y_cl_theta1.append(full[0])
                y_cl_phidot.append(full[3])
                y_cl_theta1dot.append(full[2])
                y_cl_u.append(u_cl)
                time.sleep(0.001)

        steps = range(len(y_cl_phi))
        fig2, axs = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
        fig2.suptitle("Closed-loop Furuta pendulum — state and input over time", fontsize=11)
        axs[0].plot(steps, [math.degrees(p) for p in y_cl_phi], color='#ff5566')
        axs[0].axhline(0, color='gray', lw=0.8, ls='--')
        axs[0].set_ylabel("φ (deg)"); axs[0].set_title("Pendulum angle — enc 1")
        axs[1].plot(steps, y_cl_phidot, color='#ffaa44')
        axs[1].axhline(0, color='gray', lw=0.8, ls='--')
        axs[1].set_ylabel("φ̇ (rad/s)"); axs[1].set_title("Pendulum angular velocity")
        axs[2].plot(steps, [math.degrees(t) for t in y_cl_theta1], color='#4488ff')
        axs[2].set_ylabel("θ₁ (deg)"); axs[2].set_title("Arm angle — enc 0")
        axs[3].plot(steps, y_cl_u, color='#cc66ff')
        axs[3].axhline(0, color='gray', lw=0.8, ls='--')
        axs[3].set_ylabel("u (V)"); axs[3].set_title("Motor voltage (control input)")
        axs[3].set_xlabel("step  (1 step = 1 ms)")
        plt.tight_layout()
        return fig2

    _()
    return


if __name__ == "__main__":
    app.run()
