"""
Phase 8 Cryptographic Verification, Tamper-Evident Audit Logging, RBAC & Evidence-Request Workflow.
"""

from .ed25519_signer import (
    GLOBAL_ED25519_SIGNER,
    collect_model_version_hashes,
    sign_evidence_bundle,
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

__all__ = [
    "GLOBAL_ED25519_SIGNER",
    "collect_model_version_hashes",
    "sign_report",
    "sign_model_assessment",
    "sign_evidence_bundle",
    "verify_report",
    "verify_artifact_signature",
    "create_evidence_request",
    "answer_evidence_request",
    "get_evidence_request",
    "list_evidence_requests",
]
