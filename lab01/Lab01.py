import marimo

__generated_with = "0.22.0"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Test servo movement

    To get started you need to connect the Qube Servo3 via USB to your computer. You also need proprietary libraries from Quanser installed, which provide python bindings at a location such as `/opt/quanser/python/`. You also need the `applied_maths_lab.py` package installed from the course's moodle page.


    Start in a folder that only contains `applied_maths_lab.py`. In this folder run `uv init` followed by
    ```
    $ uv add /opt/quanser/python/quanser_*
    Using CPython 3.13.3
    Creating virtual environment at: .venv
    Resolved 10 packages in 128ms
    Installed 9 packages in 12ms
     + cffi==2.0.0
     + pycparser==3.0
     + quanser-api==2024.4.12 (from file:///opt/quanser/python/quanser_api-2024.4.12-py2.py3-none-any.whl)
     + quanser-common==2024.4.12 (from file:///opt/quanser/python/quanser_common-2024.4.12-py2.py3-none-any.whl)
     + quanser-communications==2024.4.12 (from file:///opt/quanser/python/quanser_communications-2024.4.12-py2.py3-none-any.whl)
     + quanser-devices==2024.4.12 (from file:///opt/quanser/python/quanser_devices-2024.4.12-py2.py3-none-any.whl)
     + quanser-hardware==2024.4.12 (from file:///opt/quanser/python/quanser_hardware-2024.4.12-py2.py3-none-any.whl)
     + quanser-image-processing==2024.4.12 (from file:///opt/quanser/python/quanser_image_processing-2024.4.12-py2.py3-none-any.whl)
     + quanser-multimedia==2024.4.12 (from file:///opt/quanser/python/quanser_multimedia-2024.4.12-py2.py3-none-any.whl)
    ```
    (Your actual output may very well differ.)

    Now add marimo to your uv environment with
    ```
    $ uv add marimo
    Resolved 34 packages in 279ms
    Prepared 14 packages in 2.99s
    Installed 23 packages in 166ms
     + anyio==4.13.0
     + click==8.3.1
     + docutils==0.22.4
     + h11==0.16.0
     + idna==3.11
     + itsdangerous==2.2.0
     + jedi==0.19.2
     + loro==1.10.3
     + marimo==0.22.0
     + markdown==3.10.2
     + msgspec==0.20.0
     + narwhals==2.18.1
     + packaging==26.0
     + parso==0.8.6
     + psutil==7.2.2
     + pygments==2.20.0
     + pymdown-extensions==10.21.2
     + pyyaml==6.0.3
     + pyzmq==27.1.0
     + starlette==1.0.0
     + tomlkit==0.14.0
     + uvicorn==0.42.0
     + websockets==16.0
    ```
    (Again, your output may look a bit different.)

    Once you have these, the following code should run without error (well, you will be asked by marimo to add dependencies such as `numpy`, which you need to confirm).

    This notebook is run by the command
    ```
    uv run marimo edit Lab\ 01.py
    ```
    """)
    return


@app.cell
def _():
    # Import Servo3 context manager and sleep function for timing the LED changes
    from applied_maths_lab import Servo3
    from time import sleep

    return Servo3, sleep


@app.cell
def _(Servo3, sleep):
    # Test LED colors
    with Servo3() as _servo:
        _servo.LED(red=1.0)
        sleep(0.5)
        _servo.LED(green=1.0)
        sleep(0.5)
        _servo.LED(blue=1.0)
        sleep(0.5)
        _servo.LED()

    return


@app.cell
def _(Servo3, sleep):
    # Test motor
    with Servo3() as _servo:
        _servo.motor(5.0)
        sleep(0.5)
        _servo.motor(-5.0)
        sleep(0.5)
        _servo.motor(0.0)

    return


@app.cell
def _():
    import marimo as mo

    return (mo,)


if __name__ == "__main__":
    app.run()
