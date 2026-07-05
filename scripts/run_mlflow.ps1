<#
    Starts the MLflow tracking server + UI for this project.

    Usage (from anywhere):
        powershell -ExecutionPolicy Bypass -File scripts\run_mlflow.ps1
        powershell -ExecutionPolicy Bypass -File scripts\run_mlflow.ps1 -Port 5001

    Then open http://localhost:<port> in your browser.
    Leave this window open while you train; press Ctrl+C to stop the server.
#>
param(
    [int]$Port = 5000,
    [string]$Host_ = "127.0.0.1"
)

$ErrorActionPreference = "Stop"

# Force UTF-8 so MLflow's emoji log output doesn't crash on a cp1252 console.
$env:PYTHONUTF8 = "1"

# Project root = the parent of this script's folder (scripts\ -> project root)
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

# Use the venv's mlflow so we don't depend on activation / global installs.
$Mlflow = Join-Path $Root ".venv\Scripts\mlflow.exe"
if (-not (Test-Path $Mlflow)) {
    Write-Error "mlflow.exe not found at $Mlflow. Is the .venv created and are deps installed?"
    exit 1
}

Write-Host "Starting MLflow server on http://$($Host_):$Port  (backend store: $Root\mlflow.db)"
Write-Host "Press Ctrl+C to stop." -ForegroundColor Yellow

# Serve the SQLite backend where the runs actually live (mlflow.db), not the
# default empty .\mlruns file store. Relative path resolves from $Root (Set-Location above).
& $Mlflow server --host $Host_ --port $Port --backend-store-uri sqlite:///mlflow.db
