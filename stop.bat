@echo off
REM ---------------------------------------------------------------------------
REM  Stops the demonstration servers.
REM
REM  Useful when a previous run left something listening and a new one reports
REM  "port already in use". It only touches this project's own ports.
REM ---------------------------------------------------------------------------
setlocal enabledelayedexpansion
cd /d "%~dp0"

set FOUND=0
for %%P in (5001 5005 5006) do (
    for /f "tokens=5" %%A in ('netstat -ano ^| findstr /r /c:":%%P .*LISTENING"') do (
        REM the parentheses must be escaped: inside a for block an unescaped
        REM ")" closes the block early and cmd reports a syntax error
        echo Stopping the process on port %%P ^(pid %%A^)...
        taskkill /f /pid %%A >nul 2>&1
        set FOUND=1
    )
)

if "!FOUND!"=="0" (
    echo Nothing was running on ports 5001, 5005 or 5006.
) else (
    echo Done.
)
ping -n 4 127.0.0.1 >nul
