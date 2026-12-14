"""
Tamper-evident SHA-256 hash-chained central audit log.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple

import psycopg2

from .db import get_conn
from .logging import get_request_id
from .signing import compute_audit_entry_hash

_AUDIT_LOCK_KEY = 4815162342


def _utc_now_naive_iso() -> tuple[datetime, str]:
    dt = datetime.now(timezone.utc).replace(tzinfo=None)
    return dt, dt.strftime("%Y-%m-%dT%H:%M:%S.%f")


def append_audit_log_with_conn(
    conn: psycopg2.extensions.connection,
    *,
    actor: str,
    action: str,
    resource_type: str,
    resource_id: str,
    bank_scope: str = "CONSORTIUM",
    payload: Optional[Dict[str, Any]] = None,
    request_id: Optional[str] = None,
) -> Dict[str, Any]:
    req_id = request_id or get_request_id()
    event_id = f"AUD_{uuid.uuid4().hex[:14].upper()}"
    safe_payload = payload or {}
    created_dt, created_iso = _utc_now_naive_iso()

    with conn.cursor() as cur:
        cur.execute("SELECT pg_advisory_xact_lock(%s)", (_AUDIT_LOCK_KEY,))
        cur.execute("SELECT entry_hash FROM audit_log ORDER BY audit_id DESC LIMIT 1")
        row = cur.fetchone()
        prev_hash = row[0] if row else "GENESIS"

        entry_hash = compute_audit_entry_hash(
            prev_hash=prev_hash,
            event_id=event_id,
            request_id=req_id,
            actor=actor,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            bank_scope=bank_scope,
            payload=safe_payload,
            created_at_iso=created_iso,
        )

        cur.execute(
            """
            INSERT INTO audit_log (
                event_id, request_id, actor, action, resource_type, resource_id,
                bank_scope, payload, prev_hash, entry_hash, created_at
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s)
            RETURNING audit_id
            """,
            (
                event_id,
                req_id,
                actor,
                action,
                resource_type,
                resource_id,
                bank_scope,
                json.dumps(safe_payload, default=str),
                prev_hash,
                entry_hash,
                created_dt,
            ),
        )
        audit_id = cur.fetchone()[0]

    return {
        "audit_id": audit_id,
        "event_id": event_id,
        "request_id": req_id,
        "prev_hash": prev_hash,
        "entry_hash": entry_hash,
        "created_at": created_iso,
    }


def append_audit_log(
    *,
    actor: str,
    action: str,
    resource_type: str,
    resource_id: str,
    bank_scope: str = "CONSORTIUM",
    payload: Optional[Dict[str, Any]] = None,
    request_id: Optional[str] = None,
) -> Dict[str, Any]:
    with get_conn("CENTRAL") as conn:
        return append_audit_log_with_conn(
            conn,
            actor=actor,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            bank_scope=bank_scope,
            payload=payload,
            request_id=request_id,
        )


def verify_audit_chain(conn: psycopg2.extensions.connection) -> Tuple[bool, Optional[str]]:
    """
    Recomputes the entire SHA-256 hash chain over audit_log and detects any tampering.
    Returns (True, None) if valid, or (False, error_message) on mismatch.
    """
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT audit_id, event_id, request_id, actor, action, resource_type,
                   resource_id, bank_scope, payload, prev_hash, entry_hash, created_at
            FROM audit_log
            ORDER BY audit_id ASC
            """
        )
        rows = cur.fetchall()

    expected_prev = "GENESIS"
    for row in rows:
        (
            audit_id,
            event_id,
            request_id,
            actor,
            action,
            resource_type,
            resource_id,
            bank_scope,
            payload,
            prev_hash,
            entry_hash,
            created_at,
        ) = row

        if prev_hash != expected_prev:
            return False, f"audit_id={audit_id}: prev_hash mismatch (expected {expected_prev}, got {prev_hash})"

        created_iso = created_at.strftime("%Y-%m-%dT%H:%M:%S.%f") if hasattr(created_at, "strftime") else str(created_at)
        recomputed = compute_audit_entry_hash(
            prev_hash=prev_hash,
            event_id=event_id,
            request_id=request_id or "-",
            actor=actor,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            bank_scope=bank_scope,
            payload=payload if payload is not None else {},
            created_at_iso=created_iso,
        )
        if recomputed != entry_hash:
            return False, f"audit_id={audit_id}: entry_hash mismatch (data tampered)"
        expected_prev = entry_hash

    return True, None
