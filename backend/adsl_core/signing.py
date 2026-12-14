"""
HMAC-SHA256 cross-bank tokenization and deterministic SHA-256 hashing for audit chains.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from typing import Any, Optional

from .config import get_settings

_EPHEMERAL_FALLBACK_SECRET: Optional[str] = None


def _get_secret_bytes(secret_override: Optional[str] = None) -> bytes:
    global _EPHEMERAL_FALLBACK_SECRET
    secret = (secret_override or get_settings().token_secret or "").strip()
    if not secret:
        if _EPHEMERAL_FALLBACK_SECRET is None:
            _EPHEMERAL_FALLBACK_SECRET = secrets.token_hex(32)
        secret = _EPHEMERAL_FALLBACK_SECRET
    return secret.encode("utf-8")


def tokenize_account(bank: str, account_id: str, secret_override: Optional[str] = None) -> str:
    """
    Deterministic collision-resistant HMAC-SHA256 token preserving bank namespace:
    e.g. ('SBI', 'SBI-A0001') -> 'TOK_SBI_4F91A2B3C4D5'
    """
    norm_bank = (bank or "UNK").strip().upper()
    norm_acc = (account_id or "").strip().upper()
    digest = hmac.new(
        _get_secret_bytes(secret_override),
        f"{norm_bank}:{norm_acc}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()[:12].upper()
    return f"TOK_{norm_bank}_{digest}"


def compute_sha256_hash(payload: Any) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_audit_entry_hash(
    prev_hash: str,
    event_id: str,
    request_id: str,
    actor: str,
    action: str,
    resource_type: str,
    resource_id: str,
    bank_scope: str,
    payload: Any,
    created_at_iso: str,
) -> str:
    body = {
        "prev_hash": prev_hash,
        "event_id": event_id,
        "request_id": request_id,
        "actor": actor,
        "action": action,
        "resource_type": resource_type,
        "resource_id": resource_id,
        "bank_scope": bank_scope,
        "payload": payload,
        "created_at": created_at_iso,
    }
    return compute_sha256_hash(body)
