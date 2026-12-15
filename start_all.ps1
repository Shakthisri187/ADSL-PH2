# Unified PowerShell Dev Launcher for ADSL Platform (localhost only)
Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "Starting ADSL Multi-Bank Platform (Localhost Only)" -ForegroundColor Green
Write-Host "======================================================================" -ForegroundColor Cyan

$Root = $PSScriptRoot
$VenvPython = Join-Path $Root "backend\venv\Scripts\python.exe"
$PyCmd = if (Test-Path $VenvPython) { "& '$VenvPython'" } else { "python" }

$MemEnv = "`$env:PYTHONUTF8='1'; `$env:OMP_NUM_THREADS='1'; `$env:MKL_NUM_THREADS='1'; `$env:OPENBLAS_NUM_THREADS='1'"

Write-Host "[1/6] Launching ADSL Simulator API (127.0.0.1:8000)..." -ForegroundColor Yellow
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$Root\backend'; $MemEnv; $PyCmd -m uvicorn main:app --host 127.0.0.1 --port 8000"

Write-Host "[2/6] Launching ADSL Bank Risk API (127.0.0.1:8001)..." -ForegroundColor Yellow
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$Root\backend'; $MemEnv; $PyCmd -m uvicorn risk_api:app --host 127.0.0.1 --port 8001"

Write-Host "[3/6] Launching ADSL Coordinator API (127.0.0.1:8002)..." -ForegroundColor Yellow
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$Root\backend'; $MemEnv; $PyCmd -m uvicorn coordinator_api:app --host 127.0.0.1 --port 8002"

Write-Host "[4/6] Launching Simulator Console (127.0.0.1:5173)..." -ForegroundColor Yellow
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$Root\frontend'; npm run dev -- --host 127.0.0.1 --port 5173"

Write-Host "[5/6] Launching ADSL Ops Dashboard (127.0.0.1:5174)..." -ForegroundColor Yellow
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$Root\risk-dashboard'; npm run dev -- --host 127.0.0.1 --port 5174"

Write-Host "[6/6] Launching Evidence Portal & Coordinator UI (127.0.0.1:5175)..." -ForegroundColor Yellow
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$Root\coordinator-dashboard'; npm run dev -- --host 127.0.0.1 --port 5175"

Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "All 6 services started on localhost!" -ForegroundColor Green
Write-Host " - Simulator Console:      http://127.0.0.1:5173" -ForegroundColor White
Write-Host " - ADSL Ops Dashboard:     http://127.0.0.1:5174" -ForegroundColor White
Write-Host " - Evidence Portal / ADSL: http://127.0.0.1:5175" -ForegroundColor White
Write-Host " - API Health Checks:      http://127.0.0.1:8000/health | :8001/health | :8002/health" -ForegroundColor White
Write-Host "======================================================================" -ForegroundColor Cyan
