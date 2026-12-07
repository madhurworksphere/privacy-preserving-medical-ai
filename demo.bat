@echo off
REM ---------------------------------------------------------------------------
REM  One double-click: starts everything needed for the live demonstration.
REM
REM    1. the inference server        (its own window, showing what it does)
REM    2. the browser demonstration   (its own window)
REM    3. opens http://127.0.0.1:5006
REM
REM  Close the two windows when finished, or run stop.bat.
REM ---------------------------------------------------------------------------
REM  ping is used instead of timeout for the waits: timeout fails with
REM  "input redirection is not supported" when this runs from a script.
setlocal
cd /d "%~dp0"
set PY=%CD%\.venv\Scripts\python.exe

if not exist "%PY%" (
    echo.
    echo   The project environment is missing. Run setup.bat once, then try again.
    echo.
    pause
    exit /b 1
)

if not exist "model_weights.npy" (
    echo.
    echo   The models have not been trained yet. Running setup.bat first...
    echo.
    call setup.bat
)

echo Starting the inference server...
start "Inference server - leave this open" cmd /k ""%PY%" server.py"

echo Waiting for it to accept requests...
for /l %%i in (1,1,60) do (
    "%PY%" -c "import urllib.request,sys; urllib.request.urlopen('http://127.0.0.1:5001/v2/ping',timeout=2)" 2>nul && goto :ready
    ping -n 2 127.0.0.1 >nul
)
echo   The server did not start. Look at its window to see why.
pause
exit /b 1

:ready
echo Starting the browser demonstration...
start "Demo UI - leave this open" cmd /k ""%PY%" demo_ui.py"

for /l %%i in (1,1,40) do (
    "%PY%" -c "import urllib.request,sys; urllib.request.urlopen('http://127.0.0.1:5006/',timeout=2)" 2>nul && goto :open
    ping -n 2 127.0.0.1 >nul
)

:open
start "" "http://127.0.0.1:5006"
echo.
echo   Ready: http://127.0.0.1:5006
echo   Two server windows are now running. Leave them open during the demo.
echo   Run stop.bat when you are finished.
echo.
ping -n 9 127.0.0.1 >nul
