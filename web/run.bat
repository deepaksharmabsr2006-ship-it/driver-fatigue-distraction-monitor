@echo off
setlocal
cd /d "%~dp0"

set "PYTHON="
where py >nul 2>nul
if not errorlevel 1 (
    py -3.12 --version >nul 2>nul
    if not errorlevel 1 set "PYTHON=py -3.12"
    if not defined PYTHON (
        py -3.11 --version >nul 2>nul
        if not errorlevel 1 set "PYTHON=py -3.11"
    )
)
if not defined PYTHON (
    python --version >nul 2>nul
    if not errorlevel 1 set "PYTHON=python"
)
if not defined PYTHON (
    echo Python 3.11 or 3.12 is required. Install it from https://www.python.org/downloads/ and try again.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Creating the app's private Python environment...
    %PYTHON% -m venv .venv
    if errorlevel 1 goto failed
)

if not exist ".venv\requirements-installed" (
    echo Installing required packages. This can take a few minutes the first time...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    if errorlevel 1 goto failed
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto failed
    type nul > ".venv\requirements-installed"
)

".venv\Scripts\python.exe" main.py
if errorlevel 1 goto failed
exit /b 0

:failed
echo.
echo Setup or startup failed. Check the message above, then try again.
pause
exit /b 1
