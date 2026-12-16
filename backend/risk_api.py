"""
FastAPI Risk Monitoring Dashboard API.
Serves risk assessment data from sbi_db, axis_db, and iob_db.
Run with: uvicorn risk_api:app --port 8001 --reload
"""

import os
import sys
from contextlib import asynccontextmanager

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '.')))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from adsl_core.http import configure_service
from adsl_core.logging import get_logger
from risk_engine.api_routes import router as risk_router
from xgboost_risk.api_routes import xgboost_router
from coordinator.api_routes import coordinator_router
from coordinator.bank_endpoints import bank_risk_share_router
from gnn_detection.api import gnn_router
from network_monitoring.api_routes import network_router
from investigations.api_routes import investigations_router
from investigations.schema import initialize_phase2_tables

from risk_engine.account_risk_profile import initialize_all_account_risk_tables, get_stored_account_risk_profile
from simulator.db_connection import get_bank_connection, BANK_NAMES

_logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        initialize_all_account_risk_tables()
    except Exception as e:
        _logger.warning("Risk profile init error", extra={"extra_fields": {"error": str(e)}})
    try:
        initialize_phase2_tables()
    except Exception as e:
        _logger.warning("Phase 2 table init error", extra={"extra_fields": {"error": str(e)}})
    yield


app = FastAPI(
    title="ADSL Bank Risk API",
    description="Bank-Level Behavioural Risk Provider & Analytics API (Port 8001)",
    version="2.0.0",
    lifespan=lifespan,
)

configure_service(app, service_name="adsl-bank-risk-api", port=8001)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(risk_router)
app.include_router(xgboost_router)
app.include_router(coordinator_router)
app.include_router(bank_risk_share_router)
app.include_router(gnn_router)
app.include_router(network_router)
app.include_router(investigations_router)

try:
    from ml_banks.api_routes import bank_models_router
    app.include_router(bank_models_router)
except Exception as _ml_err:
    _logger.warning("Could not register bank_models_router", extra={"extra_fields": {"error": str(_ml_err)}})

try:
    from safety_layer.api_routes import safety_router
    app.include_router(safety_router)
except Exception as _safety_err:
    _logger.warning("Could not register safety_router", extra={"extra_fields": {"error": str(_safety_err)}})

try:
    from coordinator_v2.api_routes import coordinator_v2_router
    app.include_router(coordinator_v2_router)
except Exception as _coord_v2_err:
    _logger.warning("Could not register coordinator_v2_router", extra={"extra_fields": {"error": str(_coord_v2_err)}})

try:
    from coordinator_v2.ops_routes import ops_router
    app.include_router(ops_router)
except Exception as _ops_err:
    _logger.warning("Could not register ops_router", extra={"extra_fields": {"error": str(_ops_err)}})

try:
    from learning_review.api_routes import review_learning_router
    app.include_router(review_learning_router)
except Exception as _rev_err:
    _logger.warning("Could not register review_learning_router", extra={"extra_fields": {"error": str(_rev_err)}})

try:
    from investigations_v2.api_routes import investigations_v2_router
    app.include_router(investigations_v2_router)
except Exception as _inv_v2_err:
    _logger.warning("Could not register investigations_v2_router", extra={"extra_fields": {"error": str(_inv_v2_err)}})

try:
    from security_v2.auth_routes import auth_router
    from security_v2.api_routes import security_router, report_verify_router
    from security_v2.portal_routes import portal_router
    app.include_router(auth_router)
    app.include_router(security_router)
    app.include_router(report_verify_router)
    app.include_router(portal_router)
except Exception as _sec_v2_err:
    _logger.warning("Could not register security_v2 routers", extra={"extra_fields": {"error": str(_sec_v2_err)}})

@app.get("/")
def root():
    return {"status": "ok", "service": "Bank Risk API", "port": 8001}

@app.get("/risk/account/{account_id}")
def get_account_risk_direct(account_id: str):
    """Direct alias for ADSL request: GET /risk/account/{account_id}."""
    bank_name = "SBI"
    for b in BANK_NAMES:
        if account_id.upper().startswith(b):
            bank_name = b
            break
    try:
        conn = get_bank_connection(bank_name)
        profile = get_stored_account_risk_profile(conn, bank_name, account_id)
        conn.close()
        return profile
    except Exception as e:
        return {
            "account_id": account_id,
            "bank_name": bank_name,
            "risk_score": 15.0,
            "risk_level": "LOW",
            "risk_factors": ["Default baseline profile"],
            "last_updated": "now",
        }

@app.get("/api/accounts")
def get_accounts_direct(bank: str = "ALL", limit: int = 100):
    from risk_engine.api_routes import get_flagged_accounts
    return get_flagged_accounts(bank=bank, limit=limit)

@app.get("/api/accounts/{bank}/{account_id}/report")
def get_account_report_direct(bank: str, account_id: str):
    from risk_engine.api_routes import get_account_report
    return get_account_report(account_id=account_id, bank=bank)


try:
    from ml_banks.api_routes import bank_models_router
    app.include_router(bank_models_router)
except Exception as _ml_route_err:
    print(f"[risk_api] Could not register bank_models_router: {_ml_route_err}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("risk_api:app", host="127.0.0.1", port=8001, reload=True)


