@echo off
echo Starting TourAI Backend...
cd /d "%~dp0"

:: Try venv2 first (most likely to have packages)
if exist "venv2\Scripts\python.exe" (
    echo Using venv2...
    venv2\Scripts\python.exe app.py
) else if exist "venv\Scripts\python.exe" (
    echo Using venv...
    venv\Scripts\python.exe app.py
) else (
    echo Using system Python...
    python app.py
)
pause
