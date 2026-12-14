# Phase 0: Baseline Restoration, Code Audit, `adsl_core` Migration, Standardization & Pytest Baseline

## 1. Baseline Restoration & Service Map
- Restored project workspace from `C:\Users\shakt\Downloads\phase2fraud-main\legacy` back to `c:\Users\shakt\Downloads\phase2fraud-main\phase2fraud-main`.
- Initialized Git and preserved pre-refactor rule-based baseline on branch `baseline-rules` (`3caa5e4`).
- Verified all 6 existing localhost services start cleanly and serve `HTTP 200`:
  - `adsl-simulator-api` (`backend/main.py` on `127.0.0.1:8000`, `/health` OK)
  - `adsl-bank-risk-api` (`backend/risk_api.py` on `127.0.0.1:8001`, `/health` OK)
  - `adsl-coordinator-api` (`backend/coordinator_api.py` on `127.0.0.1:8002`, `/health` OK)
  - `adsl-simulator-console` (`frontend/` on `127.0.0.1:5173`, React `18.3.1`, Vite `6.1.0`)
  - `adsl-ops-dashboard` (`risk-dashboard/` on `127.0.0.1:5174`, React `18.3.1`, Vite `6.1.0`)
  - `adsl-evidence-portal` (`coordinator-dashboard/` on `127.0.0.1:5175`, React `18.3.1`, Vite `6.1.0`)

---

## 2. Audit & Deprecation Markers
- Produced complete module, duplicate, dead-code, and rule/threshold inventory in [docs/code_inventory.md](file:///c:/Users/shakt/Downloads/phase2fraud-main/phase2fraud-main/docs/code_inventory.md).
- Marked legacy `REWRITE`/`DELETE` modules with `# TODO(...)` deprecation headers without deleting until replacements pass tests:
  - Rule engines & thresholds: `backend/risk_engine/calculators.py`, `backend/risk_engine/aggregator.py`, `backend/coordinator/config.py`, `backend/coordinator/decision_engine.py`, `backend/coordinator/adsl_service.py`, `backend/coordinator/monitoring_manager.py`, `backend/network_monitoring/config.py`, `backend/network_monitoring/ppo_decision_engine.py`, `backend/network_monitoring/rl_investigation_engine.py`
  - Duplicate / dead code: `backend/simulator/db_connection.py`, `backend/simulator/transaction_engine.py`, `backend/simulator/behaviour_updater.py`, and broken v0 SQLAlchemy tests (`test_api.py`, `test_scenarios.py`, `test_simulation_clock.py`, `test_topology_generator.py`).

---

## 3. Shared `adsl_core` Service Migration & Standardization
- Extended `backend/adsl_core/` with `errors.py` (`ADSLError` hierarchy + FastAPI handlers) and `http.py` (`X-Request-ID` middleware, structured JSON access logs, and `/health` endpoint with per-DB checks).
- Migrated `backend/main.py`, `backend/risk_api.py`, and `backend/coordinator_api.py` (plus `backend/simulator/db.py`), replacing `@app.on_event("startup")` with `lifespan` and enforcing `127.0.0.1` localhost binding.
- Standardized:
  - Single [backend/.env.example](file:///c:/Users/shakt/Downloads/phase2fraud-main/phase2fraud-main/backend/.env.example) (PostgreSQL, bank URLs, `ADSL_TEST_DB`, `ADSL_TOKEN_SECRET`, Ollama default + optional Gemini).
  - Exact pinned dependencies (`==`) in [backend/requirements.txt](file:///c:/Users/shakt/Downloads/phase2fraud-main/phase2fraud-main/backend/requirements.txt).
  - Single PowerShell launcher [start_all.ps1](file:///c:/Users/shakt/Downloads/phase2fraud-main/phase2fraud-main/start_all.ps1) + [start_all.bat](file:///c:/Users/shakt/Downloads/phase2fraud-main/phase2fraud-main/start_all.bat) wrapper.
  - Pinned React `18.3.1` and Vite `6.1.0` across all three frontend apps and verified `npm run build` on each.

---

## 4. Pytest Baseline & Test Database
- Added [backend/database/create_test_db.py](file:///c:/Users/shakt/Downloads/phase2fraud-main/phase2fraud-main/backend/database/create_test_db.py) provisioning isolated PostgreSQL test DB `adsl_test_db`.
- Added [backend/pytest.ini](file:///c:/Users/shakt/Downloads/phase2fraud-main/phase2fraud-main/backend/pytest.ini) and [backend/tests/conftest.py](file:///c:/Users/shakt/Downloads/phase2fraud-main/phase2fraud-main/backend/tests/conftest.py) (excluding 4 dead v0 SQLAlchemy test files marked `# TODO(delete)` and providing transactional `test_pg_conn`).
- Added [backend/tests/test_phase0_baseline.py](file:///c:/Users/shakt/Downloads/phase2fraud-main/phase2fraud-main/backend/tests/test_phase0_baseline.py) and fixed Starlette route-inspection compatibility in `tests/test_novelty_integration.py` and `tests/test_unified_model.py`.
