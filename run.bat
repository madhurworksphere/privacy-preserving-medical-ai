@echo off
REM ---------------------------------------------------------------------------
REM  Runs any script in this project with the CORRECT Python.
REM
REM  The libraries (TenSEAL, Flask, scikit-learn) are installed in the project's
REM  own .venv folder, not in the system Python. Typing "python server.py" uses
REM  the system one and fails with "No module named 'tenseal'". This wrapper
REM  always uses the right interpreter.
REM
REM      run.bat server.py
REM      run.bat wiretap.py
REM      run.bat adaptive_client.py --n 5 --profile mobile
REM ---------------------------------------------------------------------------
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo.
    echo   The project environment is missing.
    echo   Run setup.bat once, then try again.
    echo.
    pause
    exit /b 1
)

if "%~1"=="" (
    echo.
    echo   Usage:  run.bat ^<script.py^> [arguments]
    echo.
    echo   Examples:
    echo       run.bat server.py
    echo       run.bat wiretap.py
    echo       run.bat fl_benchmark.py
    echo.
    pause
    exit /b 1
)

".venv\Scripts\python.exe" %*
set EXITCODE=%ERRORLEVEL%
if not "%EXITCODE%"=="0" (
    echo.
    echo   [script exited with code %EXITCODE%]
    pause
)
exit /b %EXITCODE%
