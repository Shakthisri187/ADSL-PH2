"""
Phase 8 Role-Based Access Control (RBAC) & Security Context:
Supported roles:
  - operator       : runs simulations, ingestion, scoring, operational workflows (no full audit log, no bank-admin answers)
  - bank-admin     : bank-scoped administrator answering evidence requests, holds/reviews/report approvals (no full audit log)
  - investigator   : strictly read-only forensic analyst (+ asking evidence requests; blocked from all state-changing actions & full audit log)
  - top-authority  : consortium oversight with full tamper-evident audit-log view & audit chain verification
"""

from __future__ import annotations

from contextvars import ContextVar
from typing import Iterable, Optional, Set

from .audit import append_audit_log
from .errors import AuthorizationError

VALID_ROLES: tuple[str, ...] = ("operator", "bank-admin", "investigator", "top-authority")
VALID_ROLE_SET: Set[str] = set(VALID_ROLES)

_ROLE_CTX: ContextVar[Optional[str]] = ContextVar("adsl_role", default=None)
_ACTOR_CTX: ContextVar[Optional[str]] = ContextVar("adsl_actor", default=None)
_BANK_CTX: ContextVar[Optional[str]] = ContextVar("adsl_bank", default=None)


def normalize_role(role: Optional[str]) -> Optional[str]:
    if role is None:
        return None
    r = str(role).strip().lower()
    return r or None


def set_security_context(
    role: Optional[str],
    actor: Optional[str] = None,
    bank: Optional[str] = None,
) -> tuple[object, object, object]:
    norm_r = normalize_role(role)
    norm_a = str(actor).strip() if actor and str(actor).strip() else None
    norm_b = str(bank).strip().upper() if bank and str(bank).strip() else None
    t_r = _ROLE_CTX.set(norm_r)
    t_a = _ACTOR_CTX.set(norm_a)
    t_b = _BANK_CTX.set(norm_b)
    return (t_r, t_a, t_b)


def reset_security_context(tokens: tuple[object, object, object]) -> None:
    t_r, t_a, t_b = tokens
    _ROLE_CTX.reset(t_r)  # type: ignore[arg-type]
    _ACTOR_CTX.reset(t_a)  # type: ignore[arg-type]
    _BANK_CTX.reset(t_b)  # type: ignore[arg-type]


def get_current_role(default: str = "system") -> str:
    return _ROLE_CTX.get() or default


def get_current_actor(default: str = "SYSTEM") -> str:
    act = _ACTOR_CTX.get()
    if act:
        return act
    r = _ROLE_CTX.get()
    return f"ROLE_{r.upper()}" if r else default


def get_current_bank() -> Optional[str]:
    return _BANK_CTX.get()


def _log_rbac_denial(
    *,
    role: Optional[str],
    actor: str,
    action: str,
    resource_type: str,
    resource_id: str,
    reason: str,
    bank_scope: str = "CONSORTIUM",
) -> None:
    try:
        append_audit_log(
            actor=actor,
            actor_role=role or "anonymous",
            action="RBAC_ACCESS_DENIED",
            resource_type=resource_type,
            resource_id=resource_id,
            bank_scope=bank_scope,
            payload={"attempted_action": action, "role": role or "anonymous", "reason": reason},
        )
    except Exception:
        # Never mask an AuthorizationError behind an auxiliary logging error
        pass


def assert_role_allowed(
    allowed_roles: Iterable[str],
    *,
    role: Optional[str] = None,
    actor: Optional[str] = None,
    action: str = "ACCESS",
    resource_type: str = "ENDPOINT",
    resource_id: str = "unknown",
    bank_scope: str = "CONSORTIUM",
    require_explicit_role: bool = False,
) -> str:
    """
    Validates caller role against allowed_roles.
    Raises AuthorizationError (HTTP 403) and appends RBAC_ACCESS_DENIED to CENTRAL.audit_log when denied.
    """
    eff_role = normalize_role(role) if role is not None else _ROLE_CTX.get()
    eff_actor = (actor or get_current_actor()).strip() or "ANONYMOUS"
    allowed = {normalize_role(x) for x in allowed_roles}

    if eff_role is None:
        if require_explicit_role:
            reason = f"Explicit X-ADSL-Role required ({sorted(x for x in allowed if x)})"
            _log_rbac_denial(
                role=None,
                actor=eff_actor,
                action=action,
                resource_type=resource_type,
                resource_id=resource_id,
                reason=reason,
                bank_scope=bank_scope,
            )
            raise AuthorizationError(reason)
        return "system"

    if eff_role not in VALID_ROLE_SET:
        reason = f"Unknown role {eff_role!r}; valid roles: {VALID_ROLES}"
        _log_rbac_denial(
            role=eff_role,
            actor=eff_actor,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            reason=reason,
            bank_scope=bank_scope,
        )
        raise AuthorizationError(reason)

    if eff_role not in allowed:
        reason = f"Role {eff_role!r} is not permitted for {action} (allowed={sorted(x for x in allowed if x)})"
        _log_rbac_denial(
            role=eff_role,
            actor=eff_actor,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            reason=reason,
            bank_scope=bank_scope,
        )
        raise AuthorizationError(reason)

    return eff_role


# Read-only or explicitly permitted POST paths for the read-only investigator role
_INVESTIGATOR_ALLOWED_POST_PREFIXES = (
    "/api/agent/v2/investigate",
    "/api/agent/v2/ask",
    "/api/agent/v2/dossier/pdf",
    "/api/agent/v2/topology/similar",
    "/api/security/evidence-requests",  # only exact create path; /answer is blocked separately
    "/api/security/report/verify",
    "/api/security/assessments/verify",
    "/api/security/bundles/verify",
    "/report/verify",
)


def _is_investigator_allowed_post(path: str) -> bool:
    if path.endswith("/answer"):
        return False
    if path.startswith("/api/investigations/") and path.endswith("/assistant"):
        return True
    if path.startswith("/api/investigations/") and path.endswith("/report/verify"):
        return True
    if path in _INVESTIGATOR_ALLOWED_POST_PREFIXES:
        return True
    return False


def enforce_http_rbac(method: str, path: str, role: Optional[str], actor: Optional[str], bank: Optional[str]) -> Optional[str]:
    """
    Applies uniform RBAC guard across protected HTTP endpoints.
    Strictly enforces role boundaries on /api/ops (bank-admin only) and /api/portal (investigator only),
    and guards all authenticated routes when X-ADSL-Role / Bearer session is supplied.
    """
    norm_r = normalize_role(role)
    m = method.upper()
    eff_actor = actor or (f"ROLE_{norm_r.upper()}" if norm_r else "ANONYMOUS")
    bank_scope = bank.upper() if bank else "CONSORTIUM"

    # Strict dashboard boundaries: Ops Console -> bank-admin ONLY; Evidence Portal -> investigator ONLY
    if path.startswith("/api/ops"):
        return assert_role_allowed(
            ("bank-admin",),
            role=norm_r,
            actor=eff_actor,
            action=f"OPS_{m}",
            resource_type="OPS_CONSOLE",
            resource_id=path,
            bank_scope=bank_scope,
            require_explicit_role=True,
        )
    if path.startswith("/api/portal"):
        return assert_role_allowed(
            ("investigator",),
            role=norm_r,
            actor=eff_actor,
            action=f"PORTAL_{m}",
            resource_type="EVIDENCE_PORTAL",
            resource_id=path,
            bank_scope=bank_scope,
            require_explicit_role=True,
        )

    if norm_r is None:
        return None

    if norm_r not in VALID_ROLE_SET:
        assert_role_allowed(VALID_ROLES, role=norm_r, actor=eff_actor, action=f"HTTP_{m}", resource_type="HTTP_ROUTE", resource_id=path, bank_scope=bank_scope, require_explicit_role=True)

    # 1. Audit-log view & verification endpoints: strictly top-authority ONLY
    if path.startswith("/api/security/audit-logs"):
        return assert_role_allowed(("top-authority",), role=norm_r, actor=eff_actor, action=f"HTTP_{m}", resource_type="AUDIT_LOG", resource_id=path, bank_scope="CONSORTIUM", require_explicit_role=True)

    # 2. Evidence request creation ("investigator asks") & fulfillment ("bank-admin answers")
    if path == "/api/security/evidence-requests" and m == "POST":
        return assert_role_allowed(("investigator",), role=norm_r, actor=eff_actor, action="CREATE_EVIDENCE_REQUEST", resource_type="EVIDENCE_REQUEST", resource_id=path, bank_scope=bank_scope, require_explicit_role=True)
    if path.startswith("/api/security/evidence-requests/") and path.endswith("/answer") and m == "POST":
        return assert_role_allowed(("bank-admin",), role=norm_r, actor=eff_actor, action="ANSWER_EVIDENCE_REQUEST", resource_type="EVIDENCE_REQUEST", resource_id=path, bank_scope=bank_scope, require_explicit_role=True)

    # 3. Investigator is strictly read-only for all state-mutating operations
    if norm_r == "investigator" and m in ("POST", "PUT", "PATCH", "DELETE"):
        if not _is_investigator_allowed_post(path):
            reason = f"Investigator role is strictly read-only; write endpoint {m} {path} denied"
            _log_rbac_denial(
                role=norm_r,
                actor=eff_actor,
                action=f"HTTP_{m}",
                resource_type="HTTP_ROUTE",
                resource_id=path,
                reason=reason,
                bank_scope=bank_scope,
            )
            raise AuthorizationError(reason)

    # 4. Report official approval & model promotion are restricted from operator/investigator
    if path.endswith("/report/approve") and m == "POST":
        return assert_role_allowed(("bank-admin", "top-authority"), role=norm_r, actor=eff_actor, action="APPROVE_REPORT", resource_type="REPORT", resource_id=path, bank_scope=bank_scope, require_explicit_role=True)

    return norm_r
