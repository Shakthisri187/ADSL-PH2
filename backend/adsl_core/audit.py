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
    actor_role: Optional[str] = None,
) -> Dict[str, Any]:
    req_id = request_id or get_request_id()
    if actor_role is None:
        try:
            from .rbac import get_current_role
            eff_role = get_current_role("system")
        except Exception:
            eff_role = "system"
    else:
        eff_role = str(actor_role).strip().lower() or "system"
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
                event_id, request_id, actor, actor_role, action, resource_type, resource_id,
                bank_scope, payload, prev_hash, entry_hash, created_at
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s)
            RETURNING audit_id
            """,
            (
                event_id,
                req_id,
                actor,
                eff_role,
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
        "actor": actor,
        "actor_role": eff_role,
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
    actor_role: Optional[str] = None,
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
            actor_role=actor_role,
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


def verify_audit_log_status() -> Dict[str, Any]:
    """Runs full cryptographic hash-chain check AND verifies the PostgreSQL append-only trigger is enabled."""
    with get_conn("CENTRAL") as conn:
        valid, err = verify_audit_chain(conn)
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM audit_log")
            total = int(cur.fetchone()[0] or 0)
            cur.execute(
                """
                SELECT COUNT(*)
                FROM pg_trigger
                WHERE tgname = 'trg_prevent_audit_log_mutation'
                  AND tgenabled IN ('O', 'A', 'R')
                """
            )
            trigger_active = int(cur.fetchone()[0] or 0) > 0
    return {
        "valid": bool(valid),
        "error": err,
        "total_entries": total,
        "append_only_trigger_active": trigger_active,
    }


def fetch_audit_log_entries(
    *,
    action: Optional[str] = None,
    resource_type: Optional[str] = None,
    actor_role: Optional[str] = None,
    limit: int = 100,
) -> list[Dict[str, Any]]:
    where = ["1=1"]
    params: list[Any] = []
    if action:
        where.append("action = %s")
        params.append(action.strip())
    if resource_type:
        where.append("resource_type = %s")
        params.append(resource_type.strip())
    if actor_role:
        where.append("actor_role = %s")
        params.append(actor_role.strip().lower())
    params.append(limit)
    with get_conn("CENTRAL") as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT audit_id, event_id, request_id, actor, actor_role, action,
                       resource_type, resource_id, bank_scope, payload,
                       prev_hash, entry_hash, created_at
                FROM audit_log
                WHERE {' AND '.join(where)}
                ORDER BY audit_id DESC
                LIMIT %s
                """,
                tuple(params),
            )
            rows = cur.fetchall()
    return [
        {
            "audit_id": int(r[0]),
            "event_id": r[1],
            "request_id": r[2],
            "actor": r[3],
            "actor_role": r[4],
            "action": r[5],
            "resource_type": r[6],
            "resource_id": r[7],
            "bank_scope": r[8],
            "payload": dict(r[9] or {}),
            "prev_hash": r[10],
            "entry_hash": r[11],
            "created_at": r[12].isoformat() if hasattr(r[12], "strftime") else str(r[12]),
        }
        for r in rows
    ]
