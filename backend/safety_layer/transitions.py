"""
Immutable State-Transition Log and Canonical Money-Safety State Machine Constants.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import psycopg2

from adsl_core.db import get_conn

LIEN_STATES = ("HELD", "RELEASED_TO_RECEIVER", "REFUNDED_TO_SENDER", "EXPIRED_REFUND")
WATCH_STATES = ("HELD_WATCH", "RELEASED_TO_RECEIVER", "REFUNDED_TO_SENDER", "EXPIRED_REFUND")
HONEYPOT_STATES = ("HELD_SHADOW", "SHADOW_ROUTED", "RELEASED_TO_RECEIVER", "REFUNDED_TO_SENDER", "EXPIRED_REFUND")
ACTIVE_HOLD_STATES = ("HELD", "HELD_WATCH", "HELD_SHADOW")

AUTHORIZED_CONTROL_ACTORS = frozenset({
    "CONTROL_SERVICE",
    "COMPLIANCE_OFFICER",
    "ADSL_CONTROL_SERVICE",
    "SYSTEM_TIMEOUT",
    "OPERATOR",
})


def record_safety_transition(
    bank_cur: psycopg2.extensions.cursor,
    *,
    transaction_id: str,
    bank_name: str,
    safety_mode: str,
    from_state: str,
    to_state: str,
    actor: str,
    reason: str = "",
    amount: int = 0,
    hold_id: Optional[str] = None,
    honeypot_session_id: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    ts: Optional[datetime] = None,
    central_cur: Optional[psycopg2.extensions.cursor] = None,
) -> str:
    """Appends an immutable transition record into bank (and optional central) safety_state_transitions."""
    event_uid = f"TRN_{uuid.uuid4().hex[:14].upper()}"
    ref_ts = ts or datetime.now(timezone.utc).replace(tzinfo=None).replace(microsecond=0)
    payload_json = json.dumps(metadata or {}, default=str)
    mode = safety_mode.upper()

    sql = """
        INSERT INTO safety_state_transitions (
            event_uid, hold_id, honeypot_session_id, transaction_id, bank_name,
            safety_mode, from_state, to_state, actor, reason, amount, metadata, created_at
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s)
    """
    params = (
        event_uid,
        hold_id,
        honeypot_session_id,
        transaction_id,
        bank_name.upper(),
        mode,
        from_state,
        to_state,
        actor,
        reason,
        max(0, int(amount)),
        payload_json,
        ref_ts,
    )
    bank_cur.execute(sql, params)
    if central_cur is not None:
        central_cur.execute(sql, params)
    return event_uid


def _rows_to_transition_dicts(rows: List[tuple]) -> List[Dict[str, Any]]:
    return [
        {
            "transition_id": r[0],
            "event_uid": r[1],
            "hold_id": r[2],
            "honeypot_session_id": r[3],
            "transaction_id": r[4],
            "bank_name": r[5],
            "safety_mode": r[6],
            "from_state": r[7],
            "to_state": r[8],
            "actor": r[9],
            "reason": r[10],
            "amount": int(r[11]),
            "metadata": r[12] or {},
            "created_at": r[13].isoformat() if r[13] else None,
        }
        for r in rows
    ]


def get_transitions_for_transaction(bank: str, transaction_id: str) -> List[Dict[str, Any]]:
    with get_conn(bank.upper()) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT transition_id, event_uid, hold_id, honeypot_session_id, transaction_id, bank_name,
                       safety_mode, from_state, to_state, actor, reason, amount, metadata, created_at
                FROM safety_state_transitions
                WHERE transaction_id = %s
                ORDER BY transition_id ASC
                """,
                (transaction_id,),
            )
            return _rows_to_transition_dicts(cur.fetchall())


def get_transitions_for_hold(bank: str, hold_id: str) -> List[Dict[str, Any]]:
    with get_conn(bank.upper()) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT transition_id, event_uid, hold_id, honeypot_session_id, transaction_id, bank_name,
                       safety_mode, from_state, to_state, actor, reason, amount, metadata, created_at
                FROM safety_state_transitions
                WHERE hold_id = %s
                ORDER BY transition_id ASC
                """,
                (hold_id,),
            )
            return _rows_to_transition_dicts(cur.fetchall())
