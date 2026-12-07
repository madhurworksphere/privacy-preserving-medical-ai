@echo off
REM ---------------------------------------------------------------------------
REM  Run this ONCE on a new machine (or if something looks broken).
REM
REM    1. creates the project's own Python environment in .venv
REM    2. installs the libraries listed in requirements.txt
REM    3. trains the two models the demonstrations need
REM
REM  Takes a few minutes the first time, seconds afterwards.
REM ---------------------------------------------------------------------------
setlocal
cd /d "%~dp0"
set PY=%CD%\.venv\Scripts\python.exe

if not exist "%PY%" (
    echo Creating the project environment...
    python -m venv .venv
    if errorlevel 1 (
        echo.
        echo   Could not create the environment. Is Python installed and on PATH?
        echo   Check with:  python --version
        echo.
        pause
        exit /b 1
    )
)

echo Installing libraries...
"%PY%" -m pip install --upgrade pip --quiet
"%PY%" -m pip install -r requirements.txt --quiet
if errorlevel 1 (
    echo.
    echo   Installing the libraries failed. See the messages above.
    echo.
    pause
    exit /b 1
)

if not exist "model_weights.npy" (
    echo Training the logistic regression model...
    "%PY%" train_model.py
)
if not exist "nn_W1.npy" (
    echo Training the neural network...
    "%PY%" train_nn.py
)

echo.
echo   Setup complete.
echo.
echo   Next:  double-click demo.bat        (the live demonstration)
echo          run.bat wiretap.py           (proof the traffic is encrypted)
echo          run.bat -m pytest tests -q   (the test suite)
echo.
pause
