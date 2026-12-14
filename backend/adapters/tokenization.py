"""
HMAC-SHA256 Cross-Bank Account Tokenization & Authorization Boundaries.
- Uses ADSL_TOKEN_SECRET from backend environment (never hardcoded in frontend or source control).
- Ensures consistent cross-bank entity linkage without sharing raw PII or bank account numbers.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from typing import Dict, Any, Optional

from dotenv import load_dotenv

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
load_dotenv(os.path.join(BACKEND_DIR, ".env"))

_RUNTIME_EPHEMERAL_SECRET: Optional[str] = None


def _get_hmac_secret() -> bytes:
    global _RUNTIME_EPHEMERAL_SECRET
    secret = (os.environ.get("ADSL_TOKEN_SECRET") or "").strip()
    if not secret:
        if _RUNTIME_EPHEMERAL_SECRET is None:
            _RUNTIME_EPHEMERAL_SECRET = secrets.token_hex(32)
        secret = _RUNTIME_EPHEMERAL_SECRET
    return secret.encode("utf-8")


def tokenize_account_id(bank: str, account_id: str) -> str:
    """
    Produces a deterministic, collision-resistant HMAC-SHA256 cross-bank token:
    e.g. 'SBI-A0076' -> 'TOK_SBI_4F91A2B3C4D5'
    """
    norm_bank = (bank or "UNK").strip().upper()
    norm_acc = (account_id or "").strip().upper()
    digest = hmac.new(
        _get_hmac_secret(),
        f"{norm_bank}:{norm_acc}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()[:12].upper()
    return f"TOK_{norm_bank}_{digest}"


def authorize_bank_access(actor_bank_scope: str, target_bank: str) -> bool:
    """
    Authorization boundary:
    - 'CONSORTIUM' / 'ADSL_ADMIN' scope may read tokenized cross-bank coordination data.
    - A specific bank ('SBI', 'AXIS', 'IOB') may read raw customer details ONLY for its own bank.
    """
    scope = (actor_bank_scope or "CONSORTIUM").strip().upper()
    target = (target_bank or "").strip().upper()
    if scope in ("CONSORTIUM", "ADSL_ADMIN", "ALL"):
        return True
    return scope == target


def sanitize_account_for_viewer(
    account_record: Dict[str, Any],
    owner_bank: str,
    viewer_bank_scope: str,
) -> Dict[str, Any]:
    """
    Strips raw PII (customer_name, raw account_id, account_number, balance)
    when viewer_bank_scope is a different bank.
    """
    owner = (owner_bank or "").strip().upper()
    scope = (viewer_bank_scope or "CONSORTIUM").strip().upper()
    acc_id = str(account_record.get("account_id") or "")
    token = tokenize_account_id(owner, acc_id)

    if scope == owner:
        return {**account_record, "account_token": token, "pii_redacted": False}

    # Cross-bank / consortium view: redact raw customer PII
    return {
        "account_token": token,
        "bank": owner,
        "account_type": account_record.get("account_type", "UNKNOWN"),
        "account_classification": account_record.get("account_classification", "UNKNOWN"),
        "account_status": account_record.get("account_status", "UNKNOWN"),
        "home_region": account_record.get("home_location") or "REDACTED_CROSS_BANK",
        "pii_redacted": True,
    }
