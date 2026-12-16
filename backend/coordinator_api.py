"""
FastAPI Server for Decentralized Bank Risk Coordinator.
Exposes Coordinator APIs and Bank-Level Risk Sharing endpoints on port 8002.
Run with: uvicorn coordinator_api:app --port 8002 --reload
"""

import os
import sys
from contextlib import asynccontextmanager

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '.')))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from adsl_core.http import configure_service
from adsl_core.logging import get_logger
from coordinator.api_routes import coordinator_router
from coordinator.bank_endpoints import bank_risk_share_router
from coordinator.adsl_api_routes import adsl_router
from network_monitoring.api_routes import network_router
from gnn_detection.api import gnn_router
from investigations.api_routes import investigations_router
from investigations.schema import initialize_phase2_tables
from api_v1.routes import v1_router, wire_red_team_to_blue_team
from phase2.schema import initialize_master_phase2_tables

_logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        initialize_phase2_tables()
        initialize_master_phase2_tables()
        wire_red_team_to_blue_team()
    except Exception as exc:
        _logger.warning("Phase 2 startup init error", extra={"extra_fields": {"error": str(exc)}})
    yield


app = FastAPI(
    title="ADSL Coordinator API",
    description="Autonomous Decentralized Security Layer (ADSL) — Central Transaction Processing & Mule Forensics (Port 8002)",
    version="2.0.0",
    lifespan=lifespan,
)

configure_service(app, service_name="adsl-coordinator-api", port=8002)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(adsl_router)
app.include_router(coordinator_router)
app.include_router(bank_risk_share_router)
app.include_router(network_router)
app.include_router(gnn_router)
app.include_router(investigations_router)
app.include_router(v1_router)

try:
    from safety_layer.api_routes import safety_router
    app.include_router(safety_router)
except Exception as _safety_route_err:
    _logger.warning("Could not register safety_router", extra={"extra_fields": {"error": str(_safety_route_err)}})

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
except Exception as _rev_learn_err:
    _logger.warning("Could not register review_learning_router", extra={"extra_fields": {"error": str(_rev_learn_err)}})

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

# Direct aliases for /adsl/... matching specification
@app.post("/adsl/transaction")
def adsl_tx_direct(req: dict):
    from coordinator.adsl_service import process_adsl_transaction
    return process_adsl_transaction(req)

@app.get("/adsl/mule-networks")
def adsl_nets_direct():
    from coordinator.mule_network_manager import GLOBAL_MULE_NETWORKS
    return GLOBAL_MULE_NETWORKS.get_summary()

@app.get("/adsl/mule-networks/{network_id}")
def adsl_net_detail_direct(network_id: str):
    from coordinator.mule_network_manager import GLOBAL_MULE_NETWORKS
    from fastapi import HTTPException
    net = GLOBAL_MULE_NETWORKS.get_network_detail(network_id)
    if not net:
        raise HTTPException(status_code=404, detail="Network not found")
    return net

@app.get("/adsl/under-review")
def adsl_review_direct():
    from network_monitoring.lien_layer import GLOBAL_LIEN_LAYER
    return {"count": len(GLOBAL_LIEN_LAYER.get_all_active_liens()), "under_review_items": GLOBAL_LIEN_LAYER.get_all_active_liens()}

@app.post("/adsl/review/{transaction_id}/action")
def adsl_action_direct(transaction_id: str, req: dict):
    from coordinator.adsl_service import execute_adsl_admin_action
    from fastapi import HTTPException
    action = req.get("action", "RELEASE")
    investigator = req.get("investigator_id", "ADMIN_OFFICER")
    notes = req.get("notes", "Action approved")
    res = execute_adsl_admin_action(transaction_id, action, investigator, notes)
    if not res.get("success"):
        raise HTTPException(status_code=400, detail=res.get("error"))
    return res

@app.post("/adsl/account/{account_id}/action")
def adsl_account_action_direct(account_id: str, req: dict):
    from coordinator.adsl_service import execute_adsl_account_action
    from fastapi import HTTPException
    action = req.get("action", "FREEZE")
    bank = req.get("bank", "SBI")
    investigator = req.get("investigator_id", "ADMIN_OFFICER")
    notes = req.get("notes", "Direct account enforcement")
    res = execute_adsl_account_action(account_id, action, bank, investigator, notes)
    if not res.get("success"):
        raise HTTPException(status_code=400, detail=res.get("error"))
    return res

@app.get("/adsl/monitoring-cases")
def adsl_monitoring_cases_direct(status: str = None):
    from coordinator.monitoring_manager import GLOBAL_MONITORING_MANAGER
    cases = GLOBAL_MONITORING_MANAGER.get_all_cases(status=status)
    return {"count": len(cases), "cases": cases}

@app.get("/adsl/rl-decisions")
def adsl_rl_decisions_direct(limit: int = 50):
    from network_monitoring.rl_investigation_engine import GLOBAL_RL_AGENT
    decisions = GLOBAL_RL_AGENT.get_recent_decisions(limit=limit)
    return {"count": len(decisions), "decisions": decisions}

@app.get("/adsl/transactions")
def adsl_transactions_direct(limit: int = 60):
    from coordinator.adsl_service import get_recent_adsl_transactions
    txns = get_recent_adsl_transactions(limit=limit)
    return {"count": len(txns), "transactions": txns}

@app.get("/adsl/transaction-graph/{transaction_id}")
def adsl_tx_graph_direct(transaction_id: str):
    from coordinator.mule_network_manager import GLOBAL_MULE_NETWORKS
    from fastapi import HTTPException
    graph_data = GLOBAL_MULE_NETWORKS.get_subgraph_for_transaction(transaction_id)
    if not graph_data:
        raise HTTPException(status_code=404, detail="Transaction not found in graph")
    return graph_data

@app.get("/")
def root():
    return {
        "status": "ok",
        "service": "ADSL API",
        "port": 8002,
        "endpoints": [
            "/api/adsl/transaction",
            "/api/adsl/mule-networks",
            "/api/adsl/under-review",
            "/api/coordinator/decisions"
        ]
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("coordinator_api:app", host="127.0.0.1", port=8002, reload=True)


