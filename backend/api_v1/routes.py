"""
FastAPI /api/v1 Router integrating:
- Red Team Simulation Lab
- Bank-Specific Adapter Ingestion
- Blue Team 7-Agent Investigation Center
- Human Review Center & Controlled Retraining / Promotion
- RL Policy Evaluation
- Authorized Action Management & Bank-Scoped Visual PDF Reports
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from fastapi import APIRouter, BackgroundTasks, Header, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field

from adapters.registry import get_adapter
from blue_team.actions_and_reports import (
    apply_authorized_action,
    generate_bank_forensic_report,
    get_bank_report,
    list_bank_reports,
    render_bank_forensic_pdf,
    rollback_authorized_action,
)
from blue_team.investigation_engine import (
    get_blue_investigation,
    ingest_and_investigate,
    list_blue_investigations,
)
from blue_team.ml_models import promote_or_rollback_model, retrain_candidate_model
from blue_team.review_learning import get_learning_status, list_reviews, submit_human_review
from blue_team.rl_agent import GLOBAL_BLUE_RL_AGENT
from phase2.schema import get_central_pg_connection, initialize_master_phase2_tables
from red_team.engine import GLOBAL_RED_TEAM_ENGINE
from red_team.policy import get_policy_snapshot
from red_team.scenarios import SCENARIO_CATALOG

v1_router = APIRouter(prefix="/api/v1", tags=["ADSL Phase II v1"])


def wire_red_team_to_blue_team() -> None:
    """Connects Red Team pure payload dispatch to Blue Team ingestion."""
    GLOBAL_RED_TEAM_ENGINE.set_ingest_callback(
        lambda payload: ingest_and_investigate(payload, run_investigation=True)
    )


# ── Request Models ────────────────────────────────────────────────────────────
class RedTeamStartRequest(BaseModel):
    mode: str = "AUTONOMOUS"
    banks: List[str] = Field(default_factory=lambda: ["SBI", "AXIS", "IOB"])
    num_accounts: int = Field(default=16, ge=4, le=500)
    num_transactions: int = Field(default=12, ge=1, le=500)
    duration_seconds: int = Field(default=120, ge=5, le=3600)
    speed_ms: int = Field(default=150, ge=0, le=10000)
    scenario_types: Optional[List[str]] = None
    suspicious_ratio: float = Field(default=0.45, ge=0.05, le=0.95)
    cross_bank_enabled: bool = True
    connected_banks: int = Field(default=3, ge=1, le=3)
    seed: int = 42
    run_sync: bool = False


class StartBlueInvestigationRequest(BaseModel):
    transaction_id: Optional[str] = None
    raw_payload: Optional[Dict[str, Any]] = None


class HumanReviewSubmitRequest(BaseModel):
    investigation_id: str
    analyst_id: str = "SOC_ANALYST_01"
    human_decision: str
    explanation: str = ""
    corrected_interpretation: str = ""
    additional_evidence: List[str] = Field(default_factory=list)
    supporting_tx_ids: List[str] = Field(default_factory=list)
    analyst_confidence: float = Field(default=0.90, ge=0.0, le=1.0)


class RetrainRequest(BaseModel):
    auto_promote_if_better: bool = False
    actor_id: str = "LEARNING_PIPELINE"
    run_sync: bool = False


class PromoteModelRequest(BaseModel):
    model_version: str
    action: str = "PROMOTE"
    actor_id: str = "COMPLIANCE_LEAD"


class ActionRequest(BaseModel):
    investigation_id: str
    action_type: str
    reason: str
    authorized_by: str = "COMPLIANCE_OFFICER_01"


class RollbackRequest(BaseModel):
    authorized_by: str = "COMPLIANCE_OFFICER_01"
    reason: str


class GenerateBankReportRequest(BaseModel):
    investigation_id: str
    bank_scope: Optional[str] = None
    created_by: str = "BLUE_TEAM_ENGINE"


# ── RED TEAM ENDPOINTS ────────────────────────────────────────────────────────
@v1_router.post("/red-team/start")
def red_team_start(req: RedTeamStartRequest):
    wire_red_team_to_blue_team()
    return GLOBAL_RED_TEAM_ENGINE.start_session(
        mode=req.mode,
        banks=req.banks,
        num_accounts=req.num_accounts,
        num_transactions=req.num_transactions,
        duration_seconds=req.duration_seconds,
        speed_ms=req.speed_ms,
        scenario_types=req.scenario_types,
        suspicious_ratio=req.suspicious_ratio,
        cross_bank_enabled=req.cross_bank_enabled,
        connected_banks=req.connected_banks,
        seed=req.seed,
        run_sync=req.run_sync,
    )


@v1_router.post("/red-team/pause")
def red_team_pause():
    return GLOBAL_RED_TEAM_ENGINE.pause()


@v1_router.post("/red-team/resume")
def red_team_resume():
    return GLOBAL_RED_TEAM_ENGINE.resume()


@v1_router.post("/red-team/stop")
def red_team_stop():
    return GLOBAL_RED_TEAM_ENGINE.stop()


@v1_router.get("/red-team/status")
def red_team_status():
    return GLOBAL_RED_TEAM_ENGINE.get_status()


@v1_router.get("/red-team/history")
def red_team_history(limit: int = Query(50, ge=1, le=200)):
    return GLOBAL_RED_TEAM_ENGINE.get_history(limit=limit)


@v1_router.get("/red-team/scenarios")
def red_team_scenarios():
    return {"scenarios": SCENARIO_CATALOG, "policies": get_policy_snapshot()}


@v1_router.get("/red-team/outcomes")
def red_team_outcomes():
    hist = GLOBAL_RED_TEAM_ENGINE.get_history(limit=50)
    return {"policies": hist["policies"], "recent_feedback": hist["feedback_history"]}


# ── TRANSACTION INGESTION ENDPOINTS ───────────────────────────────────────────
@v1_router.post("/transactions/ingest")
def ingest_transaction(payload: Dict[str, Any], investigate: bool = Query(True)):
    res = ingest_and_investigate(payload, run_investigation=investigate)
    if not res.get("success"):
        raise HTTPException(status_code=400, detail=res.get("errors"))
    return res


@v1_router.get("/transactions")
def list_canonical_transactions(
    limit: int = Query(50, ge=1, le=200),
    x_bank_scope: str = Header(default="CONSORTIUM"),
):
    initialize_master_phase2_tables()
    scope = (x_bank_scope or "CONSORTIUM").upper()
    conn = get_central_pg_connection()
    try:
        with conn.cursor() as cur:
            if scope in ("CONSORTIUM", "ALL"):
                cur.execute(
                    """
                    SELECT transaction_id, sender_token, receiver_token, source_bank,
                           destination_bank, amount, currency, tx_timestamp, channel,
                           tx_status, original_score_metadata, data_quality_status, investigation_id
                    FROM canonical_transactions ORDER BY id DESC LIMIT %s
                    """,
                    (limit,),
                )
            else:
                cur.execute(
                    """
                    SELECT transaction_id, sender_token, receiver_token, source_bank,
                           destination_bank, amount, currency, tx_timestamp, channel,
                           tx_status, original_score_metadata, data_quality_status, investigation_id
                    FROM canonical_transactions
                    WHERE source_bank = %s OR destination_bank = %s
                    ORDER BY id DESC LIMIT %s
                    """,
                    (scope, scope, limit),
                )
            rows = [
                {
                    "transaction_id": r[0],
                    "sender_token": r[1],
                    "receiver_token": r[2],
                    "source_bank": r[3],
                    "destination_bank": r[4],
                    "amount": int(r[5]),
                    "currency": r[6],
                    "tx_timestamp": r[7].isoformat() if r[7] else None,
                    "channel": r[8],
                    "tx_status": r[9],
                    "original_score_metadata": dict(r[10] or {}),
                    "data_quality_status": r[11],
                    "investigation_id": r[12],
                }
                for r in cur.fetchall()
            ]
        return {"count": len(rows), "bank_scope": scope, "transactions": rows}
    finally:
        conn.close()


@v1_router.get("/transactions/{transaction_id}")
def get_canonical_transaction(transaction_id: str, x_bank_scope: str = Header(default="CONSORTIUM")):
    initialize_master_phase2_tables()
    conn = get_central_pg_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT transaction_id, sender_token, receiver_token, source_bank,
                       destination_bank, amount, currency, tx_timestamp, channel,
                       tx_status, metadata, original_score_metadata, adapter_provenance,
                       data_quality_status, investigation_id
                FROM canonical_transactions WHERE transaction_id = %s
                """,
                (transaction_id,),
            )
            r = cur.fetchone()
            if not r:
                raise HTTPException(status_code=404, detail=f"Transaction {transaction_id} not found")
            return {
                "transaction_id": r[0],
                "sender_token": r[1],
                "receiver_token": r[2],
                "source_bank": r[3],
                "destination_bank": r[4],
                "amount": int(r[5]),
                "currency": r[6],
                "tx_timestamp": r[7].isoformat() if r[7] else None,
                "channel": r[8],
                "tx_status": r[9],
                "metadata": dict(r[10] or {}),
                "original_score_metadata": dict(r[11] or {}),
                "adapter_provenance": dict(r[12] or {}),
                "data_quality_status": r[13],
                "investigation_id": r[14],
                "viewer_scope": x_bank_scope.upper(),
            }
    finally:
        conn.close()


# ── BLUE TEAM INVESTIGATION ENDPOINTS ─────────────────────────────────────────
@v1_router.post("/investigations")
def create_blue_investigation(req: StartBlueInvestigationRequest):
    if req.raw_payload:
        return ingest_and_investigate(req.raw_payload, run_investigation=True)
    if req.transaction_id:
        for bank in ("SBI", "AXIS", "IOB"):
            adapter = get_adapter(bank)
            res = adapter.fetch_transaction(req.transaction_id)
            if res and res.success and res.canonical_transaction:
                return ingest_and_investigate(res.canonical_transaction.model_dump() | {
                    "sender_account_id": res.canonical_transaction.sender_account_ref,
                    "receiver_account_id": res.canonical_transaction.receiver_account_ref,
                    "sender_bank": res.canonical_transaction.source_bank,
                    "receiver_bank": res.canonical_transaction.destination_bank,
                }, run_investigation=True)
        raise HTTPException(status_code=404, detail=f"Transaction {req.transaction_id} not found in bank adapters")
    raise HTTPException(status_code=400, detail="Provide raw_payload or transaction_id")


@v1_router.get("/investigations")
def list_v1_investigations(
    status: str = Query("ALL"),
    limit: int = Query(50, ge=1, le=200),
    x_bank_scope: str = Header(default="CONSORTIUM"),
):
    items = list_blue_investigations(bank_scope=x_bank_scope, status=status, limit=limit)
    return {"count": len(items), "bank_scope": x_bank_scope.upper(), "investigations": items}


@v1_router.get("/investigations/{investigation_id}")
def get_v1_investigation(investigation_id: str, x_bank_scope: str = Header(default="CONSORTIUM")):
    inv = get_blue_investigation(investigation_id, bank_scope=x_bank_scope)
    if not inv:
        raise HTTPException(status_code=404, detail="Investigation not found or outside bank authorization scope")
    return {"investigation": inv}


@v1_router.get("/investigations/{investigation_id}/evidence")
def get_v1_investigation_evidence(investigation_id: str, x_bank_scope: str = Header(default="CONSORTIUM")):
    inv = get_blue_investigation(investigation_id, bank_scope=x_bank_scope)
    if not inv:
        raise HTTPException(status_code=404, detail="Investigation not found or unauthorized")
    return {"investigation_id": investigation_id, "evidence_items": inv["evidence_items"], "audit_report": inv["audit_report"]}


@v1_router.get("/investigations/{investigation_id}/graph")
def get_v1_investigation_graph(investigation_id: str, x_bank_scope: str = Header(default="CONSORTIUM")):
    inv = get_blue_investigation(investigation_id, bank_scope=x_bank_scope)
    if not inv:
        raise HTTPException(status_code=404, detail="Investigation not found or unauthorized")
    return {"investigation_id": investigation_id, "graph_snapshot": inv["graph_snapshot"]}


# ── HUMAN REVIEW & LEARNING ENDPOINTS ─────────────────────────────────────────
@v1_router.post("/reviews")
def create_human_review(req: HumanReviewSubmitRequest):
    try:
        return submit_human_review(
            investigation_id=req.investigation_id,
            analyst_id=req.analyst_id,
            human_decision=req.human_decision,
            explanation=req.explanation,
            corrected_interpretation=req.corrected_interpretation,
            additional_evidence=req.additional_evidence,
            supporting_tx_ids=req.supporting_tx_ids,
            analyst_confidence=req.analyst_confidence,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@v1_router.get("/reviews/pending")
def get_pending_reviews(limit: int = Query(40, ge=1, le=200)):
    items = list_reviews(pending_only=True, limit=limit)
    return {"count": len(items), "pending_reviews": items}


@v1_router.get("/reviews/history")
def get_review_history(limit: int = Query(50, ge=1, le=200)):
    items = list_reviews(pending_only=False, limit=limit)
    return {"count": len(items), "reviews": items}


@v1_router.post("/learning/feedback")
def post_learning_feedback(req: HumanReviewSubmitRequest):
    return create_human_review(req)


@v1_router.get("/learning/status")
def learning_status():
    return get_learning_status()


@v1_router.get("/learning/model-versions")
def learning_model_versions():
    return {"model_versions": get_learning_status()["model_versions"]}


@v1_router.post("/learning/retrain")
def trigger_retrain(req: RetrainRequest, background_tasks: BackgroundTasks):
    if req.run_sync:
        return retrain_candidate_model(auto_promote_if_better=req.auto_promote_if_better, actor_id=req.actor_id)
    background_tasks.add_task(retrain_candidate_model, req.auto_promote_if_better, req.actor_id)
    return {"status": "SCHEDULED_IN_BACKGROUND", "auto_promote_if_better": req.auto_promote_if_better}


@v1_router.post("/learning/promote-model")
def promote_model(req: PromoteModelRequest):
    try:
        return promote_or_rollback_model(req.model_version, action=req.action, actor_id=req.actor_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@v1_router.post("/rl/evaluate")
def evaluate_rl(episodes: int = Query(30, ge=5, le=200)):
    return GLOBAL_BLUE_RL_AGENT.train_and_evaluate_vs_baseline(num_episodes=episodes)


# ── AUTHORIZED ACTIONS & BANK REPORTS ─────────────────────────────────────────
@v1_router.post("/actions")
def execute_action(req: ActionRequest, x_bank_scope: str = Header(default="CONSORTIUM")):
    try:
        return apply_authorized_action(
            investigation_id=req.investigation_id,
            action_type=req.action_type,
            reason=req.reason,
            authorized_by=req.authorized_by,
            actor_bank_scope=x_bank_scope,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@v1_router.post("/actions/{action_id}/rollback")
def rollback_action(action_id: str, req: RollbackRequest, x_bank_scope: str = Header(default="CONSORTIUM")):
    try:
        return rollback_authorized_action(
            action_id=action_id,
            authorized_by=req.authorized_by,
            reason=req.reason,
            actor_bank_scope=x_bank_scope,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@v1_router.post("/reports/generate")
def generate_report(req: GenerateBankReportRequest, x_bank_scope: str = Header(default="CONSORTIUM")):
    scope = req.bank_scope or x_bank_scope
    try:
        return {"report": generate_bank_forensic_report(req.investigation_id, bank_scope=scope, created_by=req.created_by)}
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))


@v1_router.get("/reports")
def get_reports(x_bank_scope: str = Header(default="CONSORTIUM"), limit: int = Query(30, ge=1, le=100)):
    items = list_bank_reports(bank_scope=x_bank_scope, limit=limit)
    return {"count": len(items), "bank_scope": x_bank_scope.upper(), "reports": items}


@v1_router.get("/reports/{report_id}")
def get_report_detail(report_id: str, x_bank_scope: str = Header(default="CONSORTIUM")):
    rpt = get_bank_report(report_id)
    if not rpt:
        raise HTTPException(status_code=404, detail="Report not found")
    scope = x_bank_scope.upper()
    if scope not in ("CONSORTIUM", "ALL") and rpt["bank_scope"] != scope:
        raise HTTPException(status_code=403, detail="Report outside bank authorization scope")
    return {"report": rpt}


@v1_router.get("/reports/{report_id}/pdf")
def download_bank_report_pdf(report_id: str, x_bank_scope: str = Header(default="CONSORTIUM")):
    rpt = get_bank_report(report_id)
    if not rpt:
        raise HTTPException(status_code=404, detail="Report not found")
    scope = x_bank_scope.upper()
    if scope not in ("CONSORTIUM", "ALL") and rpt["bank_scope"] != scope:
        raise HTTPException(status_code=403, detail="Report outside bank authorization scope")
    pdf_bytes = render_bank_forensic_pdf(rpt)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="ADSL_Report_{report_id}.pdf"'},
    )
