import marimo

__generated_with = "0.23.6"
app = marimo.App(width="medium")


@app.cell
def imports():
    import marimo as mo
    import time
    from time import sleep
    import csv
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.linalg import expm
    from scipy.integrate import solve_ivp
    from scipy.optimize import minimize
    from applied_maths_lab import Servo3

    return Servo3, csv, np, plt, sleep, time


@app.cell
def _(Servo3, sleep):
    # Test LED colors
    with Servo3() as _servo:
        _servo.motor(-1.7)
        sleep(0.5)
        _servo.LED(green=1.0)
        _servo.motor(0.0)
    return


@app.cell
def experiment_logic(Servo3, np, time):
    def run_experiment(voltage=0.0, amplitude=0.0, frequency=0.0, step_time=1.0):
        """
        Flexible recording for Constant or Sinusoidal inputs.
        - if frequency is 0: Constant DC step (using 'voltage')
        - if frequency > 0: Sine wave (using 'amplitude' and 'frequency')
        """
        results = []
        t0 = time.time()

        with Servo3() as servo:
            servo.LED(green=1.0)

            while (time.time() - t0) < step_time:
                t_now = time.time() - t0

                # Calculate time-varying voltage command
                if frequency > 0:
                    u_command = amplitude * np.sin(2 * np.pi * frequency * t_now)
                else:
                    u_command = voltage

                # Actuate
                servo.motor(u_command)

                # Capture (Radians)
                th = servo.read_encoder(0, 'radians') 
                al = servo.read_encoder(1, 'radians')

                # We log the CALCULATED u_command so SysID knows the input at this exact 't'
                results.append([t_now, u_command, th, al])
                time.sleep(0.001)

            servo.motor(0.0)
            servo.LED(green=0.0)

        # Post-calculate slopes (velocities)
        final_data = []
        for i in range(len(results)):
            row = results[i]
            if i > 0:
                dt = results[i][0] - results[i-1][0]
                d_th = (results[i][2] - results[i-1][2]) / dt
                d_al = (results[i][3] - results[i-1][3]) / dt
            else:
                d_th, d_al = 0.0, 0.0
            final_data.append(row + [d_th, d_al])

        return np.array(final_data)


    return (run_experiment,)


@app.cell
def data_io(csv):
    def save_log(data, filename):
        cols = ['time_s', 'u_v', 'arm_rad', 'pendulum_rad', 'd_arm_rs', 'd_pendulum_rs']
        with open(filename, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(cols)
            writer.writerows(data)
        return f"Saved to {filename}"

    return (save_log,)


@app.cell
def execution_linear(run_experiment, save_log):
    # Parameters for this specific run
    V_STEP = -0.85
    AMPL = 1.0
    FREQ = 6.0
    DURATION = 2 # Seconds

    # Example 1: Constant Step Run
    raw = run_experiment(voltage=V_STEP, step_time=DURATION)
    save_log(raw, f"data/step/step_{V_STEP:+.2f}V_{DURATION:.1f}s.csv")

    # Example 2: Sine Wave Run
    # raw = run_experiment(amplitude=AMPL, frequency=FREQ, step_time=DURATION)
    # save_log(raw, f"data/sine/sine_{AMPL:.2f}V_{FREQ:.1f}Hz_{DURATION:.1f}s.csv")
    return


@app.cell
def _():
    import pandas as pd

    # Load the linear data
    # .values.tolist() converts the DataFrame back to a list of lists 
    # so it matches your original 'data' structure
    data_linear = pd.read_csv("data/archive/sysid_linear.csv").values.tolist()
    data_nonlinear = pd.read_csv("data/archive/sysid_nonlinear.csv").values.tolist()
    return data_linear, data_nonlinear


@app.cell
def _(plt):
    def plot(data, name):
        import numpy as np
        d = np.array(data)
        fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(10, 8))

        ax1.plot(d[:, 0], d[:, 2], label='Theta (Arm)')
        ax1.plot(d[:, 0], d[:, 3], label='Alpha (Pendulum)')
        ax1.set_ylabel('Angle (rad)')
        ax1.legend()

        ax2.plot(d[:, 0], d[:, 1], 'r--', label='Input Voltage (V)')
        ax2.set_ylabel('Control (U)')
        ax2.set_xlabel('Time (s)')
        ax2.legend()

        fig.savefig(f"figures/{name}.png", dpi=300, bbox_inches='tight')

        return fig

    return (plot,)


@app.cell
def _(data_linear, plot):
    plot(data_linear, "linear_fig")
    return


@app.cell
def _(data_nonlinear, plot):
    plot(data_nonlinear, "nonlinear_fig")
    return


if __name__ == "__main__":
    app.run()
