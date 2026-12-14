# ======================================================================
# One-Click Setup Script for Banking Behavioural Risk Analysis Platform
# Automatically configures .env, Python venv, exact PostgreSQL DBs,
# and all 3 React frontend dashboards.
# ======================================================================

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$BackendDir = Join-Path $Root "backend"
$EnvFile = Join-Path $BackendDir ".env"
$VenvDir = Join-Path $BackendDir "venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"

Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "  Phase 2 Fraud / ADSL Platform - Automatic Setup" -ForegroundColor Green
Write-Host "======================================================================" -ForegroundColor Cyan

# 1. Check prerequisites
Write-Host "`n[1/5] Checking prerequisites (Python, Node.js, PostgreSQL)..." -ForegroundColor Yellow

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Host "[ERROR] Python is not installed or not in PATH. Install Python 3.11+ first." -ForegroundColor Red
    exit 1
}
if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
    Write-Host "[ERROR] Node.js / npm is not installed or not in PATH. Install Node.js 18+ first." -ForegroundColor Red
    exit 1
}

$pgRestore = Get-Command pg_restore -ErrorAction SilentlyContinue
if (-not $pgRestore) {
    $pgCandidate = Get-ChildItem "C:\Program Files\PostgreSQL\*\bin\pg_restore.exe" -ErrorAction SilentlyContinue | Sort-Object FullName -Descending | Select-Object -First 1
    if (-not $pgCandidate) {
        Write-Host "[ERROR] PostgreSQL (pg_restore.exe) not found. Please install PostgreSQL 15+ first." -ForegroundColor Red
        exit 1
    }
    Write-Host "  Found PostgreSQL at: $($pgCandidate.DirectoryName)" -ForegroundColor Gray
} else {
    Write-Host "  Found pg_restore in PATH." -ForegroundColor Gray
}

Write-Host "  Python: $(python --version)" -ForegroundColor Gray
Write-Host "  Node:   $(node --version)" -ForegroundColor Gray

# 2. Configure backend/.env
Write-Host "`n[2/5] Configuring PostgreSQL connection (backend\.env)..." -ForegroundColor Yellow

$pgHost = Read-Host "  PostgreSQL Host [localhost]"
if ([string]::IsNullOrWhiteSpace($pgHost)) { $pgHost = "localhost" }

$pgPort = Read-Host "  PostgreSQL Port [5432]"
if ([string]::IsNullOrWhiteSpace($pgPort)) { $pgPort = "5432" }

$pgUser = Read-Host "  PostgreSQL Username [postgres]"
if ([string]::IsNullOrWhiteSpace($pgUser)) { $pgUser = "postgres" }

$pgPassSecure = Read-Host "  PostgreSQL Password (input hidden)" -AsSecureString
$bstr = [System.Runtime.InteropServices.Marshal]::SecureStringToBSTR($pgPassSecure)
$pgPass = [System.Runtime.InteropServices.Marshal]::PtrToStringAuto($bstr)
[System.Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)

if ([string]::IsNullOrWhiteSpace($pgPass)) {
    $pgPass = "postgres"
}

$encodedPass = [System.Uri]::EscapeDataString($pgPass)

$envContent = @"
POSTGRES_HOST=$pgHost
POSTGRES_PORT=$pgPort
POSTGRES_USER=$pgUser
POSTGRES_PASSWORD=$pgPass
POSTGRES_DB=postgres

SBI_DATABASE_URL=postgresql://${pgUser}:${encodedPass}@${pgHost}:${pgPort}/sbi_db
AXIS_DATABASE_URL=postgresql://${pgUser}:${encodedPass}@${pgHost}:${pgPort}/axis_db
IOB_DATABASE_URL=postgresql://${pgUser}:${encodedPass}@${pgHost}:${pgPort}/iob_db
"@

Set-Content -Path $EnvFile -Value $envContent -Encoding UTF8
Write-Host "  Saved connection config to backend\.env" -ForegroundColor Green

# 3. Create Python venv & install dependencies
Write-Host "`n[3/5] Setting up Python virtual environment & installing dependencies..." -ForegroundColor Yellow

if (-not (Test-Path $VenvPython)) {
    Write-Host "  Creating virtual environment at backend\venv..." -ForegroundColor Gray
    python -m venv $VenvDir
} else {
    Write-Host "  Using existing virtual environment at backend\venv." -ForegroundColor Gray
}

& $VenvPython -m pip install --upgrade pip
& $VenvPython -m pip install -r (Join-Path $BackendDir "requirements.txt")
if ($LASTEXITCODE -ne 0) {
    Write-Host "[ERROR] Failed to install Python dependencies." -ForegroundColor Red
    exit 1
}
Write-Host "  Python dependencies installed!" -ForegroundColor Green

# 4. Build & restore exact PostgreSQL databases (sbi_db, axis_db, iob_db)
Write-Host "`n[4/5] Building & populating exact PostgreSQL databases (sbi_db, axis_db, iob_db)..." -ForegroundColor Yellow

$restoreScript = Join-Path $BackendDir "database\restore_databases.py"
& $VenvPython $restoreScript
if ($LASTEXITCODE -ne 0) {
    Write-Host "[ERROR] Database creation/restore failed. Check your PostgreSQL service and password." -ForegroundColor Red
    exit 1
}

# 5. Install Frontend npm dependencies
Write-Host "`n[5/5] Installing Node.js dependencies for all 3 dashboards..." -ForegroundColor Yellow

foreach ($appDir in @("frontend", "risk-dashboard", "coordinator-dashboard")) {
    $fullPath = Join-Path $Root $appDir
    if (Test-Path (Join-Path $fullPath "package.json")) {
        Write-Host "  Installing packages in $appDir..." -ForegroundColor Gray
        Push-Location $fullPath
        npm install
        if ($LASTEXITCODE -ne 0) {
            Pop-Location
            Write-Host "[ERROR] npm install failed in $appDir." -ForegroundColor Red
            exit 1
        }
        Pop-Location
    }
}

Write-Host "`n======================================================================" -ForegroundColor Cyan
Write-Host "  SETUP COMPLETE!" -ForegroundColor Green
Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "All 3 bank databases (sbi_db, axis_db, iob_db) are created, populated," -ForegroundColor White
Write-Host "and connected. SQLite coordinator DB and trained models are ready." -ForegroundColor White
Write-Host ""
Write-Host "To launch the entire platform, run:" -ForegroundColor Yellow
Write-Host "  .\start_all.ps1" -ForegroundColor Cyan
Write-Host "  (or double-click start_all.bat)" -ForegroundColor Gray
Write-Host "======================================================================" -ForegroundColor Cyan
