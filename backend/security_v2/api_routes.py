"""
FastAPI Routers for Phase 8:
- Tamper-evident hash-chained audit logs (top-authority only)
- Ed25519 signing & verification (/report/verify, /api/security/report/verify, assessments, evidence bundles)
- Model-version SHA-256 hashes
- RBAC-enforced Evidence-Request workflow (investigator asks -> bank-admin answers)
"""

from __future__ import annotations

import base64
from typing import Any, Dict, Literal, Optional

from fastapi import APIRouter, Header, Query
from pydantic import BaseModel, Field

from adsl_core.audit import append_audit_log, fetch_audit_log_entries, verify_audit_log_status
from adsl_core.errors import AuthorizationError
from adsl_core.rbac import assert_role_allowed

from .ed25519_signer import (
    GLOBAL_ED25519_SIGNER,
    collect_model_version_hashes,
    sign_model_assessment,
    sign_report,
    verify_artifact_signature,
    verify_report,
)
from .evidence_workflow import (
    answer_evidence_request,
    create_evidence_request,
    get_evidence_request,
    list_evidence_requests,
)

security_router = APIRouter(prefix="/api/security", tags=["Security, Audit, Ed25519 & Evidence Workflow (Phase 8)"])
report_verify_router = APIRouter(tags=["Report Verification (Phase 8)"])

BankLiteral = Literal["SBI", "AXIS", "IOB"]
ALL_VALID_ROLES = ("operator", "bank-admin", "investigator", "top-authority")


class ReportSignRequest(BaseModel):
    report_id: str
    case_id: str
    report_payload: Dict[str, Any]
    pdf_b64: Optional[str] = None


class ReportVerifyRequest(BaseModel):
    report_id: str
    case_id: Optional[str] = None
    report_payload: Optional[Dict[str, Any]] = None
    pdf_b64: Optional[str] = None
    signature_b64: Optional[str] = None
    key_id: Optional[str] = None
    model_version_hashes: Optional[Dict[str, Any]] = None


class AssessmentSignRequest(BaseModel):
    decision_id: str
    assessment_payload: Dict[str, Any]


class ArtifactVerifyRequest(BaseModel):
    artifact_id: str
    payload: Optional[Dict[str, Any]] = None
    signature_b64: Optional[str] = None
    key_id: Optional[str] = None
    model_version_hashes: Optional[Dict[str, Any]] = None


class CreateEvidenceRequestBody(BaseModel):
    case_id: str
    target_bank: BankLiteral
    target_account_id: Optional[str] = None
    target_token: Optional[str] = None
    evidence_type: str = "ACCOUNT_HISTORY_AND_HOLDS"
    question_notes: str = ""
    requested_by: Optional[str] = None


class AnswerEvidenceRequestBody(BaseModel):
    answer_notes: str
    status: Literal["FULFILLED", "REJECTED"] = "FULFILLED"
    supplemental_facts: Optional[Dict[str, Any]] = None
    answered_by: Optional[str] = None


@security_router.get("/public-key")
def get_signing_public_key(x_adsl_role: Optional[str] = Header(None)):
    if x_adsl_role is not None:
        assert_role_allowed(ALL_VALID_ROLES, role=x_adsl_role, action="VIEW_PUBLIC_KEY", resource_type="SIGNING_KEY", resource_id="active")
    return GLOBAL_ED25519_SIGNER.get_public_key_info()


@security_router.get("/model-hashes")
def get_model_version_hashes(x_adsl_role: Optional[str] = Header(None)):
    if x_adsl_role is not None:
        assert_role_allowed(ALL_VALID_ROLES, role=x_adsl_role, action="VIEW_MODEL_HASHES", resource_type="MODEL_HASHES", resource_id="active")
    return collect_model_version_hashes()


@security_router.get("/audit-logs")
def view_full_audit_logs(
    action: Optional[str] = Query(None),
    resource_type: Optional[str] = Query(None),
    actor_role: Optional[str] = Query(None),
    limit: int = Query(100, ge=1, le=500),
    x_adsl_role: Optional[str] = Header(None),
    x_adsl_actor: Optional[str] = Header(None),
):
    """Full audit-log view — strictly restricted to top-authority role."""
    role = assert_role_allowed(
        ("top-authority",),
        role=x_adsl_role,
        actor=x_adsl_actor or "TOP_AUTHORITY",
        action="VIEW_FULL_AUDIT_LOG",
        resource_type="AUDIT_LOG",
        resource_id="CENTRAL",
        require_explicit_role=True,
    )
    status = verify_audit_log_status()
    entries = fetch_audit_log_entries(
        action=action, resource_type=resource_type, actor_role=actor_role, limit=limit
    )
    append_audit_log(
        actor=x_adsl_actor or "TOP_AUTHORITY",
        actor_role=role,
        action="AUDIT_LOG_VIEWED",
        resource_type="AUDIT_LOG",
        resource_id="CENTRAL",
        bank_scope="CONSORTIUM",
        payload={"returned_count": len(entries), "chain_valid": status["valid"]},
    )
    return {**status, "count": len(entries), "entries": entries}


@security_router.get("/audit-logs/verify")
def verify_audit_log_endpoint(
    x_adsl_role: Optional[str] = Header(None),
    x_adsl_actor: Optional[str] = Header(None),
):
    """Verifies SHA-256 hash chain over entire CENTRAL.audit_log — top-authority only."""
    assert_role_allowed(
        ("top-authority",),
        role=x_adsl_role,
        actor=x_adsl_actor or "TOP_AUTHORITY",
        action="VERIFY_AUDIT_LOG",
        resource_type="AUDIT_LOG",
        resource_id="CENTRAL",
        require_explicit_role=True,
    )
    return verify_audit_log_status()


@security_router.post("/report/sign")
def sign_report_endpoint(
    req: ReportSignRequest,
    x_adsl_role: Optional[str] = Header(None),
    x_adsl_actor: Optional[str] = Header(None),
):
    if x_adsl_role is not None:
        assert_role_allowed(("operator", "bank-admin", "top-authority"), role=x_adsl_role, actor=x_adsl_actor, action="SIGN_REPORT", resource_type="REPORT", resource_id=req.report_id)
    pdf_bytes = base64.b64decode(req.pdf_b64.encode("ascii")) if req.pdf_b64 else None
    return sign_report(
        report_id=req.report_id,
        case_id=req.case_id,
        report_payload=req.report_payload,
        pdf_bytes=pdf_bytes,
        signer_actor=x_adsl_actor,
        signer_role=x_adsl_role,
    )


@report_verify_router.post("/report/verify")
@security_router.post("/report/verify")
def verify_report_endpoint(
    req: ReportVerifyRequest,
    x_adsl_role: Optional[str] = Header(None),
    x_adsl_actor: Optional[str] = Header(None),
):
    """Verifies Ed25519 signature, report payload SHA-256, optional PDF bytes, and model-version hashes."""
    if x_adsl_role is not None:
        assert_role_allowed(ALL_VALID_ROLES, role=x_adsl_role, actor=x_adsl_actor, action="VERIFY_REPORT", resource_type="REPORT", resource_id=req.report_id)
    pdf_bytes = None
    if req.pdf_b64 is not None:
        pdf_bytes = base64.b64decode(req.pdf_b64.encode("ascii"))
    return verify_report(
        report_id=req.report_id,
        case_id=req.case_id,
        report_payload=req.report_payload,
        pdf_bytes=pdf_bytes,
        signature_b64=req.signature_b64,
        key_id=req.key_id,
        model_version_hashes=req.model_version_hashes,
    )


@security_router.post("/assessments/sign")
def sign_assessment_endpoint(
    req: AssessmentSignRequest,
    x_adsl_role: Optional[str] = Header(None),
    x_adsl_actor: Optional[str] = Header(None),
):
    if x_adsl_role is not None:
        assert_role_allowed(("operator", "bank-admin", "top-authority"), role=x_adsl_role, actor=x_adsl_actor, action="SIGN_ASSESSMENT", resource_type="MODEL_ASSESSMENT", resource_id=req.decision_id)
    return sign_model_assessment(
        decision_id=req.decision_id,
        assessment_payload=req.assessment_payload,
        signer_actor=x_adsl_actor,
        signer_role=x_adsl_role,
    )


@security_router.post("/assessments/verify")
def verify_assessment_endpoint(
    req: ArtifactVerifyRequest,
    x_adsl_role: Optional[str] = Header(None),
    x_adsl_actor: Optional[str] = Header(None),
):
    if x_adsl_role is not None:
        assert_role_allowed(ALL_VALID_ROLES, role=x_adsl_role, actor=x_adsl_actor, action="VERIFY_ASSESSMENT", resource_type="MODEL_ASSESSMENT", resource_id=req.artifact_id)
    return verify_artifact_signature(
        artifact_type="MODEL_ASSESSMENT",
        artifact_id=req.artifact_id,
        payload=req.payload,
        signature_b64=req.signature_b64,
        key_id=req.key_id,
        model_version_hashes=req.model_version_hashes,
    )


@security_router.post("/bundles/verify")
def verify_bundle_endpoint(
    req: ArtifactVerifyRequest,
    x_adsl_role: Optional[str] = Header(None),
    x_adsl_actor: Optional[str] = Header(None),
):
    if x_adsl_role is not None:
        assert_role_allowed(ALL_VALID_ROLES, role=x_adsl_role, actor=x_adsl_actor, action="VERIFY_BUNDLE", resource_type="EVIDENCE_BUNDLE", resource_id=req.artifact_id)
    return verify_artifact_signature(
        artifact_type="EVIDENCE_BUNDLE",
        artifact_id=req.artifact_id,
        payload=req.payload,
        signature_b64=req.signature_b64,
        key_id=req.key_id,
        model_version_hashes=req.model_version_hashes,
    )


@security_router.post("/evidence-requests")
def ask_evidence_request_endpoint(
    req: CreateEvidenceRequestBody,
    x_adsl_role: Optional[str] = Header(None),
    x_adsl_actor: Optional[str] = Header(None),
):
    return create_evidence_request(
        case_id=req.case_id,
        target_bank=req.target_bank,
        target_account_id=req.target_account_id,
        target_token=req.target_token,
        evidence_type=req.evidence_type,
        question_notes=req.question_notes,
        requested_by=req.requested_by or x_adsl_actor,
        actor_role=x_adsl_role,
    )


@security_router.get("/evidence-requests")
def list_evidence_requests_endpoint(
    case_id: Optional[str] = Query(None),
    target_bank: Optional[str] = Query(None),
    status: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=200),
    x_adsl_role: Optional[str] = Header(None),
    x_adsl_bank: Optional[str] = Header(None),
):
    if x_adsl_role is not None:
        role = assert_role_allowed(ALL_VALID_ROLES, role=x_adsl_role, action="LIST_EVIDENCE_REQUESTS", resource_type="EVIDENCE_REQUEST", resource_id=case_id or "LIST")
        if role == "bank-admin" and x_adsl_bank:
            eff_bank = x_adsl_bank.strip().upper()
            if target_bank and target_bank.strip().upper() != eff_bank:
                raise AuthorizationError(f"Bank-admin scoped to {eff_bank} cannot query {target_bank}")
            target_bank = eff_bank
    items = list_evidence_requests(case_id=case_id, target_bank=target_bank, status=status, limit=limit)
    return {"count": len(items), "evidence_requests": items}


@security_router.get("/evidence-requests/{request_id}")
def get_evidence_request_endpoint(
    request_id: str,
    x_adsl_role: Optional[str] = Header(None),
    x_adsl_bank: Optional[str] = Header(None),
):
    if x_adsl_role is not None:
        assert_role_allowed(ALL_VALID_ROLES, role=x_adsl_role, action="VIEW_EVIDENCE_REQUEST", resource_type="EVIDENCE_REQUEST", resource_id=request_id)
    item = get_evidence_request(request_id)
    if x_adsl_role and x_adsl_role.strip().lower() == "bank-admin" and x_adsl_bank:
        if x_adsl_bank.strip().upper() != item["target_bank"].upper():
            raise AuthorizationError(f"Bank-admin scoped to {x_adsl_bank.upper()} cannot view request for {item['target_bank']}")
    return item


@security_router.post("/evidence-requests/{request_id}/answer")
def answer_evidence_request_endpoint(
    request_id: str,
    req: AnswerEvidenceRequestBody,
    x_adsl_role: Optional[str] = Header(None),
    x_adsl_actor: Optional[str] = Header(None),
    x_adsl_bank: Optional[str] = Header(None),
):
    return answer_evidence_request(
        request_id=request_id,
        answer_notes=req.answer_notes,
        status=req.status,
        supplemental_facts=req.supplemental_facts,
        answered_by=req.answered_by or x_adsl_actor,
        actor_role=x_adsl_role,
        admin_bank=x_adsl_bank,
    )
