"""
FastAPI Router for Phase 6 Review Queue, Reviewer Labels, Case Memory,
Evidently Drift Detection & Shadow-Gated Online Learning.
"""

from __future__ import annotations

from typing import Literal, Optional
from fastapi import APIRouter, Query
from pydantic import BaseModel, Field

from adsl_core.db import get_conn
from .drift_detector import check_drift_and_trigger_retrain
from .online_learner import GLOBAL_ONLINE_LEARNER
from .review_service import (
    enqueue_review_case,
    generate_extended_case_report,
    get_prioritized_review_queue,
    record_honeypot_outcome,
    retrieve_similar_review_cases,
    submit_reviewer_label,
)

review_learning_router = APIRouter(prefix="/api/review-learning", tags=["Review Queue & Online Learning (Phase 6)"])

BankLiteral = Literal["SBI", "AXIS", "IOB"]
LabelLiteral = Literal["FRAUD", "GENUINE", "UNSURE"]


class EnqueueCaseRequest(BaseModel):
    transaction_id: str
    sender_account_id: str
    receiver_account_id: str
    source_bank: BankLiteral
    destination_bank: BankLiteral
    amount: int = Field(gt=0)
    meta_prob: float = Field(ge=0.0, le=1.0)
    conformal_label: str = "UNCERTAIN"
    policy_action: str = "WATCH"
    predicted_role: str = "normal"
    cumulative_chain_score: float = 0.0
    channel: str = "UPI"


class SubmitReviewRequest(BaseModel):
    case_id: str
    label: LabelLiteral
    comment: str = ""
    reviewer_id: str = "SOC_REVIEWER_01"
    run_online_update: bool = True


class HoneypotOutcomeRequest(BaseModel):
    transaction_id: str
    source_bank: BankLiteral
    sender_account_id: str
    destination_bank: BankLiteral
    receiver_account_id: str
    amount: int = Field(gt=0)
    confirmed_fraud: bool = True
    extra_ring_accounts: int = Field(default=1, ge=0)
    run_online_update: bool = True


@review_learning_router.get("/queue")
def list_review_queue(
    status: str = Query("OPEN"),
    bank: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=200),
):
    items = get_prioritized_review_queue(status=status, bank=bank, limit=limit)
    return {"count": len(items), "queue": items}


@review_learning_router.post("/enqueue")
def enqueue_case_endpoint(req: EnqueueCaseRequest):
    return enqueue_review_case(**req.model_dump())


@review_learning_router.post("/submit")
def submit_review_endpoint(req: SubmitReviewRequest):
    return submit_reviewer_label(
        case_id=req.case_id,
        label=req.label,
        comment=req.comment,
        reviewer_id=req.reviewer_id,
        run_online_update=req.run_online_update,
    )


@review_learning_router.get("/cases/{case_id}/report")
def get_extended_report_endpoint(case_id: str):
    return generate_extended_case_report(case_id)


@review_learning_router.get("/memory/similar")
def get_similar_memory_endpoint(case_id: Optional[str] = Query(None), top_k: int = Query(5, ge=1, le=20)):
    return {"similar_cases": retrieve_similar_review_cases(case_id=case_id, top_k=top_k)}


@review_learning_router.post("/honeypot-outcome")
def record_honeypot_outcome_endpoint(req: HoneypotOutcomeRequest):
    return record_honeypot_outcome(**req.model_dump())


@review_learning_router.post("/drift/check")
def check_drift_endpoint(auto_retrain: bool = Query(True)):
    return check_drift_and_trigger_retrain(auto_retrain=auto_retrain)


@review_learning_router.post("/online-update")
def trigger_online_update_endpoint(target_bank: BankLiteral = "SBI"):
    return GLOBAL_ONLINE_LEARNER.run_online_update_cycle(target_bank=target_bank, trigger_source="MANUAL_TRIGGER")


@review_learning_router.get("/evaluations")
def list_shadow_evaluations_and_drift():
    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            cur.execute(
                """
                SELECT eval_id, component_name, candidate_version, live_version,
                       passed_gate, decision, reason, candidate_metrics, live_metrics, created_at
                FROM shadow_model_evaluations
                ORDER BY created_at DESC LIMIT 30
                """
            )
            evals = [
                {
                    "eval_id": r[0],
                    "component_name": r[1],
                    "candidate_version": r[2],
                    "live_version": r[3],
                    "passed_gate": bool(r[4]),
                    "decision": r[5],
                    "reason": r[6],
                    "candidate_metrics": r[7],
                    "live_metrics": r[8],
                    "created_at": r[9].isoformat() if r[9] else None,
                }
                for r in cur.fetchall()
            ]
            cur.execute(
                """
                SELECT drift_id, drifted_columns_count, drift_share, dataset_drift_detected,
                       triggered_retrain, created_at
                FROM drift_detection_runs
                ORDER BY created_at DESC LIMIT 20
                """
            )
            drifts = [
                {
                    "drift_id": r[0],
                    "drifted_columns_count": int(r[1]),
                    "drift_share": float(r[2]),
                    "dataset_drift_detected": bool(r[3]),
                    "triggered_retrain": bool(r[4]),
                    "created_at": r[5].isoformat() if r[5] else None,
                }
                for r in cur.fetchall()
            ]
    return {"shadow_evaluations": evals, "drift_runs": drifts}
