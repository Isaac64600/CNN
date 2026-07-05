@echo off
REM One-click launcher: starts the MLflow server AND the Streamlit app.
REM   - MLflow opens in its own window  -> http://localhost:5000
REM   - Streamlit runs in THIS window   -> http://localhost:8501
REM Close a window (or Ctrl+C) to stop that service.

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
if not exist "%ROOT%\.venv\Scripts\streamlit.exe" (
    echo ERROR: streamlit.exe not found in .venv. Create the venv and install requirements first.
    pause
    exit /b 1
)

echo Starting MLflow server in a new window (http://127.0.0.1:5000)...
REM Serve the SQLite backend where the runs actually live (mlflow.db), not the
REM default empty .\mlruns file store. Relative path resolves from %ROOT% (cd above).
start "MLflow" "%ROOT%\.venv\Scripts\mlflow.exe" server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db

echo Waiting a few seconds for MLflow to come up...
REM 'ping' delay instead of 'timeout' so it also works under cmd /c (no console stdin).
ping -n 5 127.0.0.1 >nul 2>&1

echo Starting Streamlit app (http://localhost:8501)...
"%ROOT%\.venv\Scripts\streamlit.exe" run "%ROOT%\app-streamlit\Home.py"

pause
