"""
Phase 8 Evidence-Request Workflow:
- Investigator asks (creates an evidence request targeting a specific bank & account/token/case)
- Bank-Admin answers (scoped to their bank, gathers verified bank evidence & signs an Ed25519 EVIDENCE_BUNDLE)
- Every step (create, view, answer, sign, rejection) is recorded in CENTRAL.audit_log
"""

from __future__ import annotations

import json
import uuid
from typing import Any, Dict, List, Optional

from adsl_core.audit import append_audit_log, append_audit_log_with_conn
from adsl_core.db import get_conn
from adsl_core.errors import AuthorizationError, NotFoundError, ValidationError
from adsl_core.rbac import assert_role_allowed, get_current_actor, get_current_bank, get_current_role
from adsl_core.signing import tokenize_account

from .ed25519_signer import sign_evidence_bundle


def create_evidence_request(
    *,
    case_id: str,
    target_bank: str,
    target_account_id: Optional[str] = None,
    target_token: Optional[str] = None,
    evidence_type: str = "ACCOUNT_HISTORY_AND_HOLDS",
    question_notes: str = "",
    requested_by: Optional[str] = None,
    actor_role: Optional[str] = None,
) -> Dict[str, Any]:
    """Investigator asks a target bank's bank-admin for verified case evidence."""
    role = assert_role_allowed(
        ("investigator",),
        role=actor_role,
        actor=requested_by,
        action="CREATE_EVIDENCE_REQUEST",
        resource_type="EVIDENCE_REQUEST",
        resource_id=case_id,
        bank_scope=target_bank.upper(),
        require_explicit_role=True,
    )
    bank = target_bank.strip().upper()
    if bank not in ("SBI", "AXIS", "IOB"):
        raise ValidationError(f"target_bank must be SBI, AXIS, or IOB (got {target_bank!r})")

    eff_actor = (requested_by or get_current_actor("INVESTIGATOR")).strip()
    eff_tok = (
        target_token
        or (tokenize_account(bank, target_account_id) if target_account_id else None)
    )
    if not eff_tok:
        raise ValidationError("Either target_account_id or target_token is required")

    req_id = f"EVREQ_{uuid.uuid4().hex[:12].upper()}"
    notes_with_acc = question_notes.strip()
    initial_payload = {
        "target_account_id": target_account_id,
        "target_token": eff_tok,
        "question_notes": notes_with_acc,
    }

    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            # Ensure parent case exists cleanly without altering existing case dispositions
            cur.execute(
                """
                INSERT INTO cases (case_id, subject_token, primary_bank, status, disposition)
                VALUES (%s, %s, %s, 'OPEN', 'PENDING_REVIEW')
                ON CONFLICT (case_id) DO NOTHING
                """,
                (case_id, eff_tok, bank),
            )
            cur.execute(
                """
                INSERT INTO evidence_requests (
                    request_id, case_id, requested_by, requested_by_role,
                    target_bank, target_token, evidence_type, status,
                    question_notes, response_payload
                ) VALUES (
                    %s, %s, %s, %s,
                    %s, %s, %s, 'PENDING',
                    %s, %s::jsonb
                )
                RETURNING created_at
                """,
                (
                    req_id,
                    case_id,
                    eff_actor,
                    role,
                    bank,
                    eff_tok,
                    evidence_type.strip().upper(),
                    notes_with_acc,
                    json.dumps(initial_payload),
                ),
            )
            created_at = cur.fetchone()[0]
            append_audit_log_with_conn(
                c_conn,
                actor=eff_actor,
                actor_role=role,
                action="EVIDENCE_REQUEST_CREATED",
                resource_type="EVIDENCE_REQUEST",
                resource_id=req_id,
                bank_scope=bank,
                payload={
                    "case_id": case_id,
                    "target_bank": bank,
                    "target_token": eff_tok,
                    "evidence_type": evidence_type,
                },
            )
        c_conn.commit()

    return {
        "request_id": req_id,
        "case_id": case_id,
        "target_bank": bank,
        "target_token": eff_tok,
        "evidence_type": evidence_type.strip().upper(),
        "status": "PENDING",
        "requested_by": eff_actor,
        "requested_by_role": role,
        "question_notes": notes_with_acc,
        "created_at": created_at.isoformat() if hasattr(created_at, "isoformat") else str(created_at),
    }


def _collect_bank_local_evidence(bank: str, account_id: Optional[str], target_token: str) -> Dict[str, Any]:
    """Pulls anonymized, verified bank-local facts (no PII, no ground_truth access)."""
    eff_acc = account_id
    txns: List[Dict[str, Any]] = []
    holds: List[Dict[str, Any]] = []
    profile: Dict[str, Any] = {}

    with get_conn(bank) as b_conn:
        with b_conn.cursor() as cur:
            if not eff_acc:
                cur.execute(
                    "SELECT account_id FROM accounts WHERE account_id IS NOT NULL ORDER BY updated_at DESC LIMIT 500"
                )
                for (aid,) in cur.fetchall():
                    if tokenize_account(bank, str(aid)) == target_token:
                        eff_acc = str(aid)
                        break

            if eff_acc:
                cur.execute(
                    """
                    SELECT account_type, account_status, persona, kyc_tier,
                           current_balance, held_balance, COALESCE(is_dormant, FALSE)
                    FROM accounts WHERE account_id = %s
                    """,
                    (eff_acc,),
                )
                arow = cur.fetchone()
                if arow:
                    profile["account"] = {
                        "account_token": target_token,
                        "account_type": arow[0],
                        "account_status": arow[1],
                        "persona": arow[2],
                        "kyc_tier": arow[3],
                        "current_balance": int(arow[4] or 0),
                        "held_balance": int(arow[5] or 0),
                        "is_dormant": bool(arow[6]),
                    }

                cur.execute(
                    """
                    SELECT tx_count_total, tx_count_24h, sent_count, received_count,
                           total_sent, total_received, fan_in_unique, fan_out_unique,
                           cross_bank_count, night_tx_count
                    FROM account_behavior_profile WHERE account_id = %s
                    """,
                    (eff_acc,),
                )
                brow = cur.fetchone()
                if brow:
                    profile["behavior_profile"] = {
                        "tx_count_total": int(brow[0] or 0),
                        "tx_count_24h": int(brow[1] or 0),
                        "sent_count": int(brow[2] or 0),
                        "received_count": int(brow[3] or 0),
                        "total_sent": int(brow[4] or 0),
                        "total_received": int(brow[5] or 0),
                        "fan_in_unique": int(brow[6] or 0),
                        "fan_out_unique": int(brow[7] or 0),
                        "cross_bank_count": int(brow[8] or 0),
                        "night_tx_count": int(brow[9] or 0),
                    }

                cur.execute(
                    """
                    SELECT transaction_id, sender_bank, receiver_bank, amount,
                           COALESCE(channel, transaction_type),
                           COALESCE(ts, transaction_timestamp),
                           lifecycle_state
                    FROM transactions
                    WHERE sender_account_id = %s OR receiver_account_id = %s
                    ORDER BY COALESCE(ts, transaction_timestamp) DESC
                    LIMIT 15
                    """,
                    (eff_acc, eff_acc),
                )
                for tid, sb, rb, amt, ch, ts, ls in cur.fetchall():
                    txns.append(
                        {
                            "transaction_id": tid,
                            "sender_bank": sb,
                            "receiver_bank": rb,
                            "amount": int(amt or 0),
                            "channel": ch,
                            "timestamp": ts.isoformat() if hasattr(ts, "isoformat") else str(ts),
                            "lifecycle_state": ls,
                        }
                    )

                cur.execute(
                    """
                    SELECT hold_id, transaction_id, hold_type, amount, status, COALESCE(resolution_reason, ''), created_at
                    FROM lien_holds
                    WHERE account_id = %s
                    ORDER BY created_at DESC
                    LIMIT 10
                    """,
                    (eff_acc,),
                )
                for hid, tid, htype, amt, hst, rsn, cat in cur.fetchall():
                    holds.append(
                        {
                            "hold_id": hid,
                            "transaction_id": tid,
                            "hold_type": htype,
                            "amount": int(amt or 0),
                            "status": hst,
                            "reason": rsn,
                            "created_at": cat.isoformat() if hasattr(cat, "isoformat") else str(cat),
                        }
                    )

    return {
        "bank": bank,
        "target_token": target_token,
        "resolved_in_bank": bool(eff_acc),
        "profile": profile,
        "recent_transactions": txns,
        "lien_and_watch_holds": holds,
    }


def answer_evidence_request(
    *,
    request_id: str,
    answer_notes: str,
    status: str = "FULFILLED",
    supplemental_facts: Optional[Dict[str, Any]] = None,
    answered_by: Optional[str] = None,
    actor_role: Optional[str] = None,
    admin_bank: Optional[str] = None,
) -> Dict[str, Any]:
    """Bank-Admin answers a pending evidence request and signs the resulting EVIDENCE_BUNDLE."""
    eff_actor = (answered_by or get_current_actor("BANK_ADMIN")).strip()
    role = assert_role_allowed(
        ("bank-admin",),
        role=actor_role,
        actor=eff_actor,
        action="ANSWER_EVIDENCE_REQUEST",
        resource_type="EVIDENCE_REQUEST",
        resource_id=request_id,
        require_explicit_role=True,
    )

    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            cur.execute(
                """
                SELECT case_id, requested_by, target_bank, target_token,
                       evidence_type, status, response_payload
                FROM evidence_requests
                WHERE request_id = %s
                """,
                (request_id,),
            )
            row = cur.fetchone()
            if not row:
                raise NotFoundError(f"Evidence request {request_id} not found")
            case_id, req_by, target_bank, target_token, ev_type, cur_status, init_payload = row

    scope_bank = (admin_bank or get_current_bank() or "").strip().upper()
    if scope_bank and scope_bank != target_bank.upper():
        append_audit_log(
            actor=eff_actor,
            actor_role=role,
            action="RBAC_ACCESS_DENIED",
            resource_type="EVIDENCE_REQUEST",
            resource_id=request_id,
            bank_scope=scope_bank,
            payload={"reason": f"Bank-admin for {scope_bank} cannot answer request for {target_bank}"},
        )
        raise AuthorizationError(f"Bank-admin scoped to {scope_bank} cannot answer request for {target_bank}")

    norm_status = status.strip().upper()
    if norm_status not in ("FULFILLED", "REJECTED"):
        raise ValidationError("Answer status must be FULFILLED or REJECTED")

    acc_hint = dict(init_payload or {}).get("target_account_id")
    bank_evidence = _collect_bank_local_evidence(target_bank, acc_hint, target_token)
    bundle_id = f"BND_{request_id}"
    bundle_payload: Dict[str, Any] = {
        "bundle_id": bundle_id,
        "request_id": request_id,
        "case_id": case_id,
        "target_bank": target_bank,
        "target_token": target_token,
        "evidence_type": ev_type,
        "answer_status": norm_status,
        "answered_by": eff_actor,
        "answered_by_role": role,
        "answer_notes": answer_notes.strip(),
        "bank_evidence": bank_evidence,
        "supplemental_facts": supplemental_facts or {},
    }

    sig = sign_evidence_bundle(
        bundle_id=bundle_id,
        bundle_payload=bundle_payload,
        signer_actor=eff_actor,
        signer_role=role,
    )

    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            cur.execute(
                """
                UPDATE evidence_requests
                SET status = %s,
                    answered_by = %s,
                    answered_by_role = %s,
                    answer_notes = %s,
                    response_payload = %s::jsonb,
                    bundle_signature_id = %s,
                    bundle_payload_sha256 = %s,
                    bundle_signature_b64 = %s,
                    fulfilled_at = CURRENT_TIMESTAMP,
                    updated_at = CURRENT_TIMESTAMP
                WHERE request_id = %s
                """,
                (
                    norm_status,
                    eff_actor,
                    role,
                    answer_notes.strip(),
                    json.dumps(bundle_payload, default=str),
                    sig["signature_id"],
                    sig["payload_sha256"],
                    sig["signature_b64"],
                    request_id,
                ),
            )
            append_audit_log_with_conn(
                c_conn,
                actor=eff_actor,
                actor_role=role,
                action="EVIDENCE_REQUEST_ANSWERED",
                resource_type="EVIDENCE_REQUEST",
                resource_id=request_id,
                bank_scope=target_bank,
                payload={
                    "case_id": case_id,
                    "status": norm_status,
                    "bundle_id": bundle_id,
                    "bundle_signature_id": sig["signature_id"],
                    "payload_sha256": sig["payload_sha256"],
                },
            )
        c_conn.commit()

    return {
        "request_id": request_id,
        "case_id": case_id,
        "target_bank": target_bank,
        "target_token": target_token,
        "status": norm_status,
        "answered_by": eff_actor,
        "answered_by_role": role,
        "answer_notes": answer_notes.strip(),
        "bundle_payload": bundle_payload,
        "signature": sig,
    }


def _serialize_ev_req(r: tuple) -> Dict[str, Any]:
    return {
        "request_id": r[0],
        "case_id": r[1],
        "requested_by": r[2],
        "requested_by_role": r[3],
        "target_bank": r[4],
        "target_token": r[5],
        "evidence_type": r[6],
        "status": r[7],
        "question_notes": r[8],
        "answered_by": r[9],
        "answered_by_role": r[10],
        "answer_notes": r[11],
        "response_payload": dict(r[12] or {}),
        "bundle_signature_id": r[13],
        "bundle_payload_sha256": r[14],
        "bundle_signature_b64": r[15],
        "created_at": r[16].isoformat() if hasattr(r[16], "isoformat") else str(r[16]),
        "fulfilled_at": r[17].isoformat() if r[17] and hasattr(r[17], "isoformat") else r[17],
    }


def list_evidence_requests(
    *,
    case_id: Optional[str] = None,
    target_bank: Optional[str] = None,
    status: Optional[str] = None,
    limit: int = 50,
) -> List[Dict[str, Any]]:
    where = ["1=1"]
    params: list[Any] = []
    if case_id:
        where.append("case_id = %s")
        params.append(case_id)
    if target_bank and target_bank.upper() in ("SBI", "AXIS", "IOB"):
        where.append("target_bank = %s")
        params.append(target_bank.upper())
    if status:
        where.append("status = %s")
        params.append(status.upper())
    params.append(limit)
    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT request_id, case_id, requested_by, requested_by_role,
                       target_bank, target_token, evidence_type, status,
                       question_notes, answered_by, answered_by_role, answer_notes,
                       response_payload, bundle_signature_id, bundle_payload_sha256,
                       bundle_signature_b64, created_at, fulfilled_at
                FROM evidence_requests
                WHERE {' AND '.join(where)}
                ORDER BY created_at DESC
                LIMIT %s
                """,
                tuple(params),
            )
            rows = cur.fetchall()
    try:
        append_audit_log(
            actor=get_current_actor("READER"),
            actor_role=get_current_role("system"),
            action="EVIDENCE_REQUEST_VIEWED",
            resource_type="EVIDENCE_REQUEST",
            resource_id=case_id or "LIST",
            bank_scope=(target_bank.upper() if target_bank else "CONSORTIUM"),
            payload={"count": len(rows)},
        )
    except Exception:
        pass
    return [_serialize_ev_req(r) for r in rows]


def get_evidence_request(request_id: str) -> Dict[str, Any]:
    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            cur.execute(
                """
                SELECT request_id, case_id, requested_by, requested_by_role,
                       target_bank, target_token, evidence_type, status,
                       question_notes, answered_by, answered_by_role, answer_notes,
                       response_payload, bundle_signature_id, bundle_payload_sha256,
                       bundle_signature_b64, created_at, fulfilled_at
                FROM evidence_requests
                WHERE request_id = %s
                """,
                (request_id,),
            )
            r = cur.fetchone()
    if not r:
        raise NotFoundError(f"Evidence request {request_id} not found")
    try:
        append_audit_log(
            actor=get_current_actor("READER"),
            actor_role=get_current_role("system"),
            action="EVIDENCE_REQUEST_VIEWED",
            resource_type="EVIDENCE_REQUEST",
            resource_id=request_id,
            bank_scope=str(r[4]),
            payload={"status": r[7]},
        )
    except Exception:
        pass
    return _serialize_ev_req(r)
