@echo off
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    echo Starting Driver Fatigue & Distraction Safety Monitor using virtual environment...
    ".venv\Scripts\python.exe" main.py
) else (
    echo Virtual environment not found, trying system Python...
    python main.py
)

if errorlevel 1 (
    echo.
    echo Application exited with an error. Press any key to close.
    pause >nul
)
endlocal
