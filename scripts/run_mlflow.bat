@echo off
REM Double-clickable launcher for the MLflow tracking server + UI.
REM Opens http://localhost:5000 - leave this window open while training.

setlocal
set "ROOT=%~dp0.."
cd /d "%ROOT%"

REM Force UTF-8 so MLflow's emoji log output doesn't crash on a cp1252 console.
set "PYTHONUTF8=1"

if not exist "%ROOT%\.venv\Scripts\mlflow.exe" (
    echo ERROR: mlflow.exe not found in .venv. Create the venv and install requirements first.
    pause
    exit /b 1
)

echo Starting MLflow server on http://127.0.0.1:5000  (backend store: %ROOT%\mlflow.db)
echo Press Ctrl+C to stop.
REM --backend-store-uri points the server at the SQLite DB that holds the runs
REM (relative path resolves from %ROOT% because of the 'cd /d' above).
"%ROOT%\.venv\Scripts\mlflow.exe" server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db

pause
