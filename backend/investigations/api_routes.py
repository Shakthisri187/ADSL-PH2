"""
FastAPI Router for ADSL Phase II:
- Collaborative Multi-Agent Investigations (/api/investigations/...)
- PostgreSQL-Based Fraud Intelligence Memory (/similar, /save-memory, /outcome)
- Agentic Forensic Reports & PDF Download (/report, /report/approve, /report/pdf)
- Grounded Case Investigation Assistant (/assistant)
"""

from __future__ import annotations

from typing import Optional
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response

from .evidence_tools import collect_full_case_evidence, resolve_bank
from .graph_workflow import (
    get_investigation_case,
    list_investigation_cases,
    start_or_get_investigation,
)
from .llm_client import is_llm_configured
from .memory_service import (
    retrieve_similar_cases,
    save_case_to_memory,
    update_memory_human_outcome,
)
from .pdf_generator import render_forensic_pdf_bytes
from .report_service import (
    answer_analyst_question,
    approve_forensic_report,
    generate_forensic_report,
    get_latest_forensic_report,
)
from .schemas import (
    ApproveReportRequest,
    AssistantQuestionRequest,
    OutcomeReviewRequest,
    StartInvestigationRequest,
)

investigations_router = APIRouter(prefix="/api/investigations", tags=["Phase II Agentic Investigations"])


@investigations_router.get("/status")
def get_phase2_status():
    """Returns Phase II agentic subsystem readiness without exposing secrets."""
    return {
        "status": "ok",
        "gemini_configured": is_llm_configured(),
        "mode": "gemini_llm" if is_llm_configured() else "deterministic_evidence_fallback",
    }


@investigations_router.post("/start")
def start_investigation(req: StartInvestigationRequest):
    """Triggers or retrieves a multi-agent investigation case for a suspicious account."""
    acc_id = (req.account_id or "").strip()
    if not acc_id:
        raise HTTPException(status_code=400, detail="account_id is required")
    try:
        case = start_or_get_investigation(
            account_id=acc_id,
            bank=req.bank,
            transaction_id=req.transaction_id,
            trigger_source=req.trigger_source,
            force_new=req.force_new,
        )
        return {"status": "ok", "case": case}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to run investigation: {exc}")


@investigations_router.get("")
def list_investigations(
    bank: str = Query("ALL"),
    status: str = Query("ALL"),
    limit: int = Query(40, ge=1, le=200),
):
    """Lists persisted Phase II investigation cases."""
    cases = list_investigation_cases(bank=bank, status=status, limit=limit)
    return {"count": len(cases), "cases": cases}


@investigations_router.get("/{case_id}")
def get_investigation_detail(case_id: str):
    """Returns full investigation case state, agent findings, audit checks, and similar memory cases."""
    case = get_investigation_case(case_id)
    if not case:
        raise HTTPException(status_code=404, detail=f"Case {case_id} not found")
    return {"status": "ok", "case": case}


@investigations_router.post("/{case_id}/outcome")
def record_investigation_outcome(case_id: str, req: OutcomeReviewRequest):
    """Records human analyst adjudication and updates Fraud Intelligence Memory."""
    case = get_investigation_case(case_id)
    if not case:
        raise HTTPException(status_code=404, detail=f"Case {case_id} not found")
    update_memory_human_outcome(
        case_id=case_id,
        human_status=req.human_status,
        reviewer_id=req.reviewer_id,
        notes=req.notes,
    )
    return {"status": "ok", "case": get_investigation_case(case_id)}


@investigations_router.get("/{case_id}/similar")
def get_similar_historical_cases(case_id: str, top_k: int = Query(5, ge=1, le=20)):
    """Retrieves similar historical cases from PostgreSQL fraud intelligence memory."""
    case = get_investigation_case(case_id)
    if not case:
        raise HTTPException(status_code=404, detail=f"Case {case_id} not found")
    evidence = collect_full_case_evidence(
        account_id=case["target_account_id"],
        bank=case["bank"],
        trigger_tx_id=case.get("trigger_transaction_id"),
    )
    matches = retrieve_similar_cases(case_id=case_id, evidence=evidence, top_k=top_k, persist_links=True)
    return {"case_id": case_id, "count": len(matches), "similar_cases": matches}


@investigations_router.post("/{case_id}/save-memory")
def save_investigation_to_memory(case_id: str):
    """Saves or refreshes a completed case in PostgreSQL fraud intelligence memory."""
    case = get_investigation_case(case_id)
    if not case:
        raise HTTPException(status_code=404, detail=f"Case {case_id} not found")
    evidence = collect_full_case_evidence(
        account_id=case["target_account_id"],
        bank=case["bank"],
        trigger_tx_id=case.get("trigger_transaction_id"),
    )
    mem_id = save_case_to_memory(
        case_id=case_id,
        evidence=evidence,
        lead_summary=case.get("lead_summary"),
        investigation_outcome=f"SUSPICIOUS_{case.get('lead_summary', {}).get('suspicion_tier', 'MEDIUM')}",
        human_review_status=case.get("human_review_status", "PENDING_REVIEW"),
    )
    return {"status": "ok", "memory_id": mem_id}


@investigations_router.post("/{case_id}/report")
def create_or_regenerate_report(case_id: str):
    """Generates or regenerates a reproducible 14-section DRAFT forensic dossier."""
    try:
        report = generate_forensic_report(case_id)
        return {"status": "ok", "report": report}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@investigations_router.get("/{case_id}/report")
def fetch_latest_report(case_id: str):
    """Returns the latest persisted forensic report for a case."""
    report = get_latest_forensic_report(case_id)
    if not report:
        raise HTTPException(status_code=404, detail=f"No report generated yet for {case_id}")
    return {"status": "ok", "report": report}


@investigations_router.post("/{case_id}/report/approve")
def approve_case_report(case_id: str, req: ApproveReportRequest):
    """Marks the latest forensic report as APPROVED after human review."""
    try:
        report = approve_forensic_report(case_id, approved_by=req.approved_by, notes=req.notes)
        return {"status": "ok", "report": report}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@investigations_router.get("/{case_id}/report/pdf")
def download_case_report_pdf(case_id: str):
    """Streams the forensic dossier as a downloadable PDF file."""
    report = get_latest_forensic_report(case_id)
    if not report:
        case = get_investigation_case(case_id)
        if not case:
            raise HTTPException(status_code=404, detail=f"Case {case_id} not found")
        report = generate_forensic_report(case_id)

    pdf_bytes = render_forensic_pdf_bytes(report)
    filename = f"ADSL_Forensic_Dossier_{case_id}_v{report['version']}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@investigations_router.post("/{case_id}/assistant")
def ask_investigation_assistant(case_id: str, req: AssistantQuestionRequest):
    """Answers analyst questions strictly grounded in stored case evidence and fraud memory."""
    try:
        resp = answer_analyst_question(case_id, req.question)
        return resp.model_dump()
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
