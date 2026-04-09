# /// script
# dependencies = [
#     "marimo",
#     "matplotlib==3.10.8",
#     "numpy==2.4.4",
# ]
# requires-python = ">=3.11"
# ///

import marimo

__generated_with = "0.23.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import matplotlib as plt

    return np, plt


@app.cell
def _(np, plt):
    state = [1, 1]
    g = 9.81
    l = 1
    h = 0.001

    def f(state):
        # [x2, -(g/l)*sin(x)]
        x1 = state[0]
        x2 = state[1]
        new_velocity = (-1)*(g/l)*np.sin(x1)

        return [x2, new_velocity]

    y = []

    current_state = state
    for _ in range(10000):
        y.append(current_state)
        next_state = f(current_state)
        next_state = [current_state[0] + next_state[0]*h, current_state[1] + next_state[1]*h]
        current_state = next_state

    plt.pyplot.plot(y)

    return


if __name__ == "__main__":
    app.run()
