# Quick Setup Guide (Run on Another Laptop)

## Prerequisites
Install these 3 tools on Windows before running setup:
1. **Python 3.11+** (check *"Add Python to PATH"* during install)
2. **Node.js 18+** (includes `npm`)
3. **PostgreSQL 15+** (remember the `postgres` password you set during installation)

## Step 1: Clone the Repository
```powershell
git clone https://github.com/VPrasannaVenkatesh/phase2fraud.git
cd phase2fraud
```

## Step 2: Run the One-Click Automatic Setup
Double-click **`setup_friend.bat`** (or run in PowerShell):
```powershell
powershell -ExecutionPolicy Bypass -File .\setup_friend.ps1
```
When prompted, enter your local PostgreSQL password. The script will automatically:
- Create `backend\.env` with all database connections (`sbi_db`, `axis_db`, `iob_db`)
- Create a Python virtual environment (`backend\venv`) and install all packages
- Create and populate **all 3 PostgreSQL databases** with the exact tables, accounts, transactions, behaviour history, and risk assessments (`~140,000+` transactions across SBI, AXIS, and IOB)
- Verify the bundled SQLite coordinator databases (`coordinator.db`, `adsl.db`) and trained PyTorch GNN/novelty models
- Install `npm` dependencies for all 3 React dashboards

## Step 3: Launch All 6 Services
Run:
```powershell
.\start_all.ps1
```
Then open the dashboards in your browser:
- **Transaction Simulator:** http://localhost:5173
- **Bank Risk Monitor:** http://localhost:5174
- **Coordinator & GNN Dashboard:** http://localhost:5175
- **Simulator API Docs:** http://localhost:8000/docs
