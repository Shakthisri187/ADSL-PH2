"""
Role-Based Session Authentication (/api/auth/login, /api/auth/session) for ADSL Dashboards:
- Simulator Console ('simulator'): allows 'operator' or 'bank-admin'
- ADSL Ops Console ('ops'): strictly 'bank-admin' ONLY
- Evidence Portal ('portal'): strictly 'investigator' ONLY
Tokens are stateless HMAC-SHA256 signed using ADSL_TOKEN_SECRET (fallback random process secret).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from typing import Any, Dict, Literal, Optional
from fastapi import APIRouter, Header
from pydantic import BaseModel

from adsl_core.audit import append_audit_log
from adsl_core.config import get_settings
from adsl_core.errors import AuthenticationError, AuthorizationError

auth_router = APIRouter(prefix="/api/auth", tags=["Role Authentication"])

DashboardLiteral = Literal["simulator", "ops", "portal"]

_SESSION_FALLBACK_SECRET: Optional[str] = None
_SESSION_TTL_SEC = 12 * 3600

# Dashboard access policy: strict role separation per UI application
DASHBOARD_ALLOWED_ROLES: Dict[str, tuple[str, ...]] = {
    "simulator": ("operator", "bank-admin"),
    "ops": ("bank-admin",),
    "portal": ("investigator",),
}

# Built-in research/demo credential directory (override passcodes via ADSL_AUTH_<USER>_PASS env vars)
_ACCOUNT_DIRECTORY: Dict[str, Dict[str, Any]] = {
    "operator": {
        "role": "operator",
        "actor": "SIM_OPERATOR_01",
        "bank_scope": "CONSORTIUM",
        "default_pass": "adsl-op-2026",
        "env_var": "ADSL_AUTH_OPERATOR_PASS",
    },
    "bank-admin": {
        "role": "bank-admin",
        "actor": "BANK_ADMIN_01",
        "bank_scope": "SBI",
        "default_pass": "adsl-bank-2026",
        "env_var": "ADSL_AUTH_BANK_ADMIN_PASS",
    },
    "sbi-admin": {
        "role": "bank-admin",
        "actor": "SBI_ADMIN_01",
        "bank_scope": "SBI",
        "default_pass": "adsl-sbi-2026",
        "env_var": "ADSL_AUTH_SBI_ADMIN_PASS",
    },
    "axis-admin": {
        "role": "bank-admin",
        "actor": "AXIS_ADMIN_01",
        "bank_scope": "AXIS",
        "default_pass": "adsl-axis-2026",
        "env_var": "ADSL_AUTH_AXIS_ADMIN_PASS",
    },
    "iob-admin": {
        "role": "bank-admin",
        "actor": "IOB_ADMIN_01",
        "bank_scope": "IOB",
        "default_pass": "adsl-iob-2026",
        "env_var": "ADSL_AUTH_IOB_ADMIN_PASS",
    },
    "investigator": {
        "role": "investigator",
        "actor": "INVESTIGATOR_01",
        "bank_scope": "CONSORTIUM",
        "default_pass": "adsl-inv-2026",
        "env_var": "ADSL_AUTH_INVESTIGATOR_PASS",
    },
}


def _auth_secret() -> bytes:
    global _SESSION_FALLBACK_SECRET
    s = (get_settings().token_secret or "").strip()
    if not s:
        if _SESSION_FALLBACK_SECRET is None:
            _SESSION_FALLBACK_SECRET = secrets.token_hex(32)
        s = _SESSION_FALLBACK_SECRET
    return f"ADSL_AUTH_V1:{s}".encode("utf-8")


def _sign_session(payload: Dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    b64 = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    sig = hmac.new(_auth_secret(), b64.encode("ascii"), hashlib.sha256).hexdigest()
    return f"ADSL.{b64}.{sig}"


def verify_bearer_token(auth_header: Optional[str]) -> Optional[Dict[str, Any]]:
    if not auth_header:
        return None
    parts = auth_header.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    tok = parts[1].strip()
    segs = tok.split(".")
    if len(segs) != 3 or segs[0] != "ADSL":
        return None
    _, b64, sig = segs
    expected_sig = hmac.new(_auth_secret(), b64.encode("ascii"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected_sig):
        return None
    padded = b64 + "=" * (-len(b64) % 4)
    try:
        payload = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
    except Exception:
        return None
    if int(payload.get("exp", 0)) < int(time.time()):
        return None
    return payload


class LoginRequest(BaseModel):
    username: str
    password: str
    dashboard: DashboardLiteral
    bank_scope: Optional[str] = None


@auth_router.post("/login")
def login(req: LoginRequest):
    uname = (req.username or "").strip().lower()
    acct = _ACCOUNT_DIRECTORY.get(uname)
    if not acct:
        append_audit_log(
            actor=uname or "UNKNOWN",
            actor_role="anonymous",
            action="AUTH_LOGIN_FAILED",
            resource_type="DASHBOARD_AUTH",
            resource_id=req.dashboard,
            payload={"reason": "unknown_username"},
        )
        raise AuthenticationError("Invalid username or passcode")

    expected_pass = (os.environ.get(acct["env_var"]) or acct["default_pass"]).strip()
    if not hmac.compare_digest((req.password or "").strip(), expected_pass):
        append_audit_log(
            actor=acct["actor"],
            actor_role=acct["role"],
            action="AUTH_LOGIN_FAILED",
            resource_type="DASHBOARD_AUTH",
            resource_id=req.dashboard,
            payload={"reason": "invalid_passcode"},
        )
        raise AuthenticationError("Invalid username or passcode")

    allowed = DASHBOARD_ALLOWED_ROLES[req.dashboard]
    if acct["role"] not in allowed:
        append_audit_log(
            actor=acct["actor"],
            actor_role=acct["role"],
            action="RBAC_ACCESS_DENIED",
            resource_type="DASHBOARD_AUTH",
            resource_id=req.dashboard,
            payload={"reason": f"Dashboard '{req.dashboard}' allows only {allowed}"},
        )
        raise AuthorizationError(
            f"Access denied: '{req.dashboard}' can only be accessed by {', '.join(allowed)} (your role is '{acct['role']}')."
        )

    bank_scope = acct["bank_scope"]
    if acct["role"] == "bank-admin" and req.bank_scope and req.bank_scope.strip().upper() in ("SBI", "AXIS", "IOB"):
        bank_scope = req.bank_scope.strip().upper()

    now = int(time.time())
    session_payload = {
        "sub": uname,
        "actor": acct["actor"],
        "role": acct["role"],
        "bank_scope": bank_scope,
        "dashboard": req.dashboard,
        "iat": now,
        "exp": now + _SESSION_TTL_SEC,
    }
    token = _sign_session(session_payload)
    append_audit_log(
        actor=acct["actor"],
        actor_role=acct["role"],
        action="AUTH_LOGIN_SUCCESS",
        resource_type="DASHBOARD_AUTH",
        resource_id=req.dashboard,
        bank_scope=bank_scope,
        payload={"username": uname},
    )
    return {
        "token": token,
        "username": uname,
        "actor": acct["actor"],
        "role": acct["role"],
        "bank_scope": bank_scope,
        "dashboard": req.dashboard,
        "expires_at": now + _SESSION_TTL_SEC,
    }


@auth_router.get("/session")
def get_session(authorization: Optional[str] = Header(None)):
    sess = verify_bearer_token(authorization)
    if not sess:
        raise AuthenticationError("Missing or expired session token")
    return sess


def verify_admin_password(password: str, *, username: Optional[str] = None) -> bool:
    """Re-verifies bank-admin password against the configured credential directory (no secrets logged)."""
    cand = (password or "").strip()
    if not cand:
        return False
    if username:
        acct = _ACCOUNT_DIRECTORY.get(username.strip().lower())
        if not acct or acct.get("role") != "bank-admin":
            return False
        expected = (os.environ.get(acct["env_var"]) or acct["default_pass"]).strip()
        return hmac.compare_digest(cand, expected)
    for acct in _ACCOUNT_DIRECTORY.values():
        if acct.get("role") == "bank-admin":
            expected = (os.environ.get(acct["env_var"]) or acct["default_pass"]).strip()
            if hmac.compare_digest(cand, expected):
                return True
    return False
