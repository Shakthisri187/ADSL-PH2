"""
Phase 11 Evidence Portal API (/api/portal/...):
Read-only role-based portal for investigators, bank-admins, and top-authority oversight:
- Lists shared forensic dossiers & investigation cases
- Aggregates full tokenized dossier (summary, fund-movement timeline, account histories, live Ed25519 signature verification)
- Streams portal & evidence-request workflow notifications
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Header, Query
from fastapi.responses import Response
from pydantic import BaseModel

from adsl_core.audit import append_audit_log
from adsl_core.db import get_conn
from adsl_core.errors import AuthorizationError, NotFoundError
from adsl_core.rbac import assert_role_allowed, get_current_actor, get_current_role
from adsl_core.signing import tokenize_account

from .access_key_crypto import normalize_access_key, verify_access_key
from .dossier_builder import render_dossier_html, seal_report_payload, unseal_report_payload
from .ed25519_signer import verify_artifact_signature, verify_report
from .evidence_workflow import list_evidence_requests

portal_router = APIRouter(prefix="/api/portal", tags=["Evidence Portal (Phase 11)"])


class UnlockReportRequest(BaseModel):
    access_key: Optional[str] = None
    hashcode: Optional[str] = None


class SubmitPortalDecisionRequest(BaseModel):
    access_key: Optional[str] = None
    hashcode: Optional[str] = None
    choice: str  # 'CONFIRMED_MULE' | 'GENUINE_RELEASE' | 'NEEDS_MORE_EVIDENCE'
    reason: str
    reviewed_by: str = ""
    reviewed_at: str = ""
    signature_ref: str = ""


def _safe_reverse_account_lookup(bank: str, target_token: str) -> Optional[str]:
    if bank not in ("SBI", "AXIS", "IOB"):
        return None
    try:
        with get_conn(bank) as b_conn:
            with b_conn.cursor() as cur:
                cur.execute("SELECT account_id FROM accounts ORDER BY updated_at DESC LIMIT 600")
                for (aid,) in cur.fetchall():
                    if tokenize_account(bank, str(aid)) == target_token:
                        return str(aid)
    except Exception:
        pass
    return None


@portal_router.get("/notifications")
def get_portal_notifications(
    limit: int = Query(25, ge=1, le=100),
    x_adsl_role: Optional[str] = Header(None),
    x_adsl_actor: Optional[str] = Header(None),
):
    eff_role = get_current_role("") or x_adsl_role
    eff_actor = x_adsl_actor or get_current_actor("INVESTIGATOR")
    assert_role_allowed(
        ("investigator",),
        role=eff_role,
        actor=eff_actor,
        action="VIEW_PORTAL_NOTIFICATIONS",
        resource_type="PORTAL",
        resource_id="notifications",
        require_explicit_role=True,
    )
    portal_actions = (
        "REPORT_SHARED_TO_PORTAL",
        "EVIDENCE_REQUEST_ANSWERED",
        "EVIDENCE_BUNDLE_SIGNED",
        "INVESTIGATOR_DECISION_SUBMITTED",
    )
    items: List[Dict[str, Any]] = []
    latest_event_id = ""
    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            cur.execute(
                """
                SELECT event_id, actor, actor_role, action, resource_type, resource_id, bank_scope, payload, created_at
                FROM audit_log
                WHERE action = ANY(%s)
                ORDER BY audit_id DESC
                LIMIT %s
                """,
                (list(portal_actions), limit),
            )
            for eid, actor, arole, act, rtype, rid, bscope, payload, cat in cur.fetchall():
                if not latest_event_id:
                    latest_event_id = str(eid)
                items.append(
                    {
                        "event_id": eid,
                        "actor": actor,
                        "actor_role": arole,
                        "action": act,
                        "resource_type": rtype,
                        "resource_id": rid,
                        "bank_scope": bscope,
                        "payload": dict(payload or {}),
                        "created_at": cat.isoformat() if hasattr(cat, "isoformat") else str(cat),
                    }
                )
    return {"count": len(items), "latest_event_id": latest_event_id, "notifications": items}


@portal_router.get("/cases")
def list_portal_cases(
    shared_only: bool = Query(True),
    bank: Optional[str] = Query(None),
    limit: int = Query(60, ge=1, le=200),
    x_adsl_role: Optional[str] = Header(None),
    x_adsl_actor: Optional[str] = Header(None),
):
    eff_role = get_current_role("") or x_adsl_role
    eff_actor = x_adsl_actor or get_current_actor("INVESTIGATOR")
    role = assert_role_allowed(
        ("investigator",),
        role=eff_role,
        actor=eff_actor,
        action="LIST_PORTAL_CASES",
        resource_type="PORTAL",
        resource_id="cases",
        bank_scope=(bank.upper() if bank else "CONSORTIUM"),
        require_explicit_role=True,
    )

    where = ["1=1"]
    params: list[Any] = []
    if bank and bank.upper() in ("SBI", "AXIS", "IOB"):
        where.append("c.primary_bank = %s")
        params.append(bank.upper())
    if shared_only:
        where.append("EXISTS (SELECT 1 FROM reports r WHERE r.case_id = c.case_id AND r.shared_to_portal = TRUE AND r.report_id NOT LIKE 'DRFT_%%')")
    params.append(limit)

    cases: List[Dict[str, Any]] = []
    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT c.case_id, c.subject_token, c.primary_bank, c.trigger_transaction_id,
                       c.status, c.disposition, c.conformal_label, c.policy_action,
                       c.predicted_role, c.impact_amount, c.updated_at,
                       COALESCE(b.belief_mean, 0.05), COALESCE(b.belief_confidence, 0.0),
                       r.report_id, r.status, r.signature_id, COALESCE(r.shared_to_portal, FALSE), r.shared_at
                FROM cases c
                LEFT JOIN account_bayesian_beliefs b ON b.account_token = c.subject_token
                LEFT JOIN LATERAL (
                    SELECT report_id, status, signature_id, shared_to_portal, shared_at
                    FROM reports
                    WHERE case_id = c.case_id
                    ORDER BY shared_to_portal DESC, created_at DESC
                    LIMIT 1
                ) r ON TRUE
                WHERE {' AND '.join(where)}
                ORDER BY COALESCE(r.shared_to_portal, FALSE) DESC, c.updated_at DESC
                LIMIT %s
                """,
                tuple(params),
            )
            for row in cur.fetchall():
                cases.append(
                    {
                        "case_id": row[0],
                        "subject_token": row[1],
                        "primary_bank": row[2],
                        "trigger_transaction_id": row[3],
                        "status": row[4],
                        "disposition": row[5],
                        "conformal_label": row[6],
                        "policy_action": row[7],
                        "predicted_role": row[8],
                        "impact_amount": int(row[9] or 0),
                        "updated_at": row[10].isoformat() if hasattr(row[10], "isoformat") else str(row[10]),
                        "belief": round(float(row[11] or 0.05), 4),
                        "confidence": round(float(row[12] or 0.0), 4),
                        "latest_report_id": row[13],
                        "latest_report_status": row[14],
                        "signature_id": row[15],
                        "shared_to_portal": bool(row[16]),
                        "shared_at": row[17].isoformat() if row[17] and hasattr(row[17], "isoformat") else row[17],
                    }
                )

            cur.execute(
                """
                SELECT COUNT(DISTINCT r.case_id)
                FROM reports r
                JOIN cases c ON c.case_id = r.case_id
                WHERE r.shared_to_portal = TRUE AND r.report_id NOT LIKE 'DRFT_%%'
                """
            )
            shared_count = int(cur.fetchone()[0] or 0)
            cur.execute(
                """
                SELECT COUNT(*)
                FROM reports r
                JOIN cases c ON c.case_id = r.case_id
                WHERE r.shared_to_portal = TRUE AND r.signature_id IS NOT NULL AND r.report_id NOT LIKE 'DRFT_%%'
                """
            )
            signed_count = int(cur.fetchone()[0] or 0)
            cur.execute(
                """
                SELECT COUNT(*)
                FROM evidence_requests e
                JOIN cases c ON c.case_id = e.case_id
                WHERE e.status = 'PENDING'
                """
            )
            open_req_count = int(cur.fetchone()[0] or 0)
            cur.execute(
                """
                SELECT COUNT(DISTINCT c.case_id)
                FROM cases c
                JOIN reports r ON r.case_id = c.case_id
                WHERE r.shared_to_portal = TRUE
                  AND r.report_id NOT LIKE 'DRFT_%%'
                  AND r.status <> 'INVESTIGATOR_SUBMITTED'
                """
            )
            pending_reviews = int(cur.fetchone()[0] or 0)
            cur.execute(
                """
                SELECT COUNT(*) FROM audit_log
                WHERE action IN ('REPORT_SHARED_TO_PORTAL', 'EVIDENCE_REQUEST_ANSWERED', 'EVIDENCE_BUNDLE_SIGNED', 'INVESTIGATOR_DECISION_SUBMITTED')
                """
            )
            notif_count = int(cur.fetchone()[0] or 0)

    if role:
        try:
            append_audit_log(
                actor=eff_actor,
                actor_role=role,
                action="PORTAL_CASES_VIEWED",
                resource_type="PORTAL",
                resource_id="cases",
                bank_scope=(bank.upper() if bank else "CONSORTIUM"),
                payload={"count": len(cases), "shared_only": shared_only},
            )
        except Exception:
            pass

    return {
        "kpis": {
            "shared_dossiers": shared_count,
            "verified_signatures": signed_count,
            "open_evidence_requests": open_req_count,
            "pending_reviews": pending_reviews,
            "notifications_count": notif_count,
        },
        "cases": cases,
    }


@portal_router.get("/cases/{case_id}/dossier")
def get_portal_dossier(
    case_id: str,
    x_adsl_role: Optional[str] = Header(None),
    x_adsl_actor: Optional[str] = Header(None),
):
    eff_role = get_current_role("") or x_adsl_role
    eff_actor = x_adsl_actor or get_current_actor("INVESTIGATOR")
    role = assert_role_allowed(
        ("investigator",),
        role=eff_role,
        actor=eff_actor,
        action="VIEW_PORTAL_DOSSIER",
        resource_type="PORTAL_DOSSIER",
        resource_id=case_id,
        require_explicit_role=True,
    )

    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            cur.execute(
                """
                SELECT case_id, subject_token, primary_bank, trigger_transaction_id,
                       status, disposition, model_confidence, uncertainty_score,
                       impact_amount, priority_score, conformal_label, policy_action,
                       predicted_role, evidence_summary, created_at
                FROM cases WHERE case_id = %s
                """,
                (case_id,),
            )
            crow = cur.fetchone()
            if not crow:
                raise NotFoundError(f"Case {case_id} not found")

            subj_tok, p_bank, trig_tx = str(crow[1]), str(crow[2]), crow[3]
            ev_sum = dict(crow[13] or {})

            cur.execute(
                """
                SELECT belief_mean, belief_confidence, predicted_role, evidence_count
                FROM account_bayesian_beliefs WHERE account_token = %s
                """,
                (subj_tok,),
            )
            brow = cur.fetchone()

            cur.execute(
                """
                SELECT report_id, status, payload, signature_id, signing_key_id,
                       payload_sha256, model_version_hashes, shared_to_portal, shared_at, shared_by, created_at,
                       access_key_masked
                FROM reports
                WHERE case_id = %s AND report_id NOT LIKE 'DRFT_%%'
                ORDER BY shared_to_portal DESC, shared_at DESC NULLS LAST, created_at DESC
                LIMIT 10
                """,
                (case_id,),
            )
            rep_rows = cur.fetchall()
            if not rep_rows:
                cur.execute(
                    """
                    SELECT report_id, status, payload, signature_id, signing_key_id,
                           payload_sha256, model_version_hashes, shared_to_portal, shared_at, shared_by, created_at,
                           access_key_masked
                    FROM reports
                    WHERE case_id = %s
                    ORDER BY shared_to_portal DESC, shared_at DESC NULLS LAST, created_at DESC
                    LIMIT 10
                    """,
                    (case_id,),
                )
                rep_rows = cur.fetchall()

            # Chronological fund-movement timeline for subject_token & trigger_tx (tokenized)
            cur.execute(
                """
                SELECT transaction_id, sender_token, receiver_token, source_bank, destination_bank,
                       amount, channel, lifecycle_state, tx_timestamp, FALSE AS is_shadow
                FROM cross_bank_edges
                WHERE sender_token = %s OR receiver_token = %s OR transaction_id = %s
                UNION ALL
                SELECT transaction_id, sender_token, receiver_token, source_bank, destination_bank,
                       amount, channel, 'HELD_SHADOW' AS lifecycle_state, tx_timestamp, TRUE AS is_shadow
                FROM shadow_edges
                WHERE sender_token = %s OR receiver_token = %s OR transaction_id = %s
                ORDER BY tx_timestamp DESC
                LIMIT 30
                """,
                (subj_tok, subj_tok, trig_tx or "", subj_tok, subj_tok, trig_tx or ""),
            )
            timeline = [
                {
                    "transaction_id": t[0],
                    "sender_token": t[1],
                    "receiver_token": t[2],
                    "source_bank": t[3],
                    "destination_bank": t[4],
                    "amount": int(t[5] or 0),
                    "channel": t[6],
                    "lifecycle_state": t[7],
                    "timestamp": t[8].isoformat() if hasattr(t[8], "isoformat") else str(t[8]),
                    "is_shadow": bool(t[9]),
                }
                for t in cur.fetchall()
            ]

            cur.execute(
                """
                SELECT review_id, analyst_id, decision, notes, is_mistake, policy_reward, reviewed_at
                FROM reviews
                WHERE case_id = %s
                ORDER BY reviewed_at DESC
                """,
                (case_id,),
            )
            reviews = [
                {
                    "review_id": r[0],
                    "analyst_id": r[1],
                    "decision": r[2],
                    "notes": r[3],
                    "is_mistake": bool(r[4]),
                    "policy_reward": float(r[5] or 0.0),
                    "reviewed_at": r[6].isoformat() if r[6] else None,
                }
                for r in cur.fetchall()
            ]

    # Anonymized bank account history & safety holds (no raw PII)
    acc_id = ev_sum.get("sender_account_id") or _safe_reverse_account_lookup(p_bank, subj_tok)
    account_history: Dict[str, Any] = {"account_token": subj_tok, "bank": p_bank, "profile": {}, "holds": [], "recent_txns": []}
    if acc_id and p_bank in ("SBI", "AXIS", "IOB"):
        try:
            with get_conn(p_bank) as b_conn:
                with b_conn.cursor() as bcur:
                    bcur.execute(
                        """
                        SELECT a.account_type, a.account_status, a.persona, a.kyc_tier,
                               a.current_balance, a.held_balance, COALESCE(p.tx_count_total, 0),
                               COALESCE(p.tx_count_24h, 0), COALESCE(p.rolling_avg_amount, 0.0),
                               COALESCE(p.fan_in_unique, 0), COALESCE(p.fan_out_unique, 0), COALESCE(p.cross_bank_ratio, 0.0)
                        FROM accounts a
                        LEFT JOIN account_behavior_profile p ON p.account_id = a.account_id
                        WHERE a.account_id = %s
                        """,
                        (acc_id,),
                    )
                    ar = bcur.fetchone()
                    if ar:
                        account_history["profile"] = {
                            "account_type": ar[0],
                            "account_status": ar[1],
                            "persona": ar[2],
                            "kyc_tier": ar[3],
                            "current_balance": int(ar[4] or 0),
                            "held_balance": int(ar[5] or 0),
                            "tx_count_total": int(ar[6] or 0),
                            "tx_count_24h": int(ar[7] or 0),
                            "rolling_avg_amount": round(float(ar[8] or 0.0), 2),
                            "fan_in_unique": int(ar[9] or 0),
                            "fan_out_unique": int(ar[10] or 0),
                            "cross_bank_ratio": round(float(ar[11] or 0.0), 3),
                        }
                    bcur.execute(
                        """
                        SELECT hold_id, transaction_id, hold_type, amount, status, expires_at, created_at
                        FROM lien_holds
                        WHERE account_id = %s OR transaction_id = %s
                        ORDER BY created_at DESC
                        LIMIT 10
                        """,
                        (acc_id, trig_tx or ""),
                    )
                    account_history["holds"] = [
                        {
                            "hold_id": h[0],
                            "transaction_id": h[1],
                            "hold_type": h[2],
                            "amount": int(h[3] or 0),
                            "status": h[4],
                            "expires_at": h[5].isoformat() if h[5] else None,
                            "created_at": h[6].isoformat() if h[6] else None,
                        }
                        for h in bcur.fetchall()
                    ]
                    bcur.execute(
                        """
                        SELECT transaction_id, sender_bank, receiver_bank, amount,
                               COALESCE(channel, transaction_type), COALESCE(ts, transaction_timestamp), lifecycle_state
                        FROM transactions
                        WHERE sender_account_id = %s OR receiver_account_id = %s
                        ORDER BY COALESCE(ts, transaction_timestamp) DESC
                        LIMIT 15
                        """,
                        (acc_id, acc_id),
                    )
                    account_history["recent_txns"] = [
                        {
                            "transaction_id": t[0],
                            "route": f"{t[1]}->{t[2]}",
                            "amount": int(t[3] or 0),
                            "channel": t[4],
                            "timestamp": t[5].isoformat() if hasattr(t[5], "isoformat") else str(t[5]),
                            "lifecycle_state": t[6],
                        }
                        for t in bcur.fetchall()
                    ]
        except Exception:
            pass

    if not timeline and account_history["recent_txns"]:
        for rt in account_history["recent_txns"]:
            parts = str(rt.get("route") or "->").split("->")
            timeline.append(
                {
                    "transaction_id": rt["transaction_id"],
                    "sender_token": subj_tok,
                    "receiver_token": subj_tok,
                    "source_bank": parts[0] if len(parts) > 0 else p_bank,
                    "destination_bank": parts[1] if len(parts) > 1 else p_bank,
                    "amount": int(rt.get("amount") or 0),
                    "channel": rt.get("channel") or "UPI",
                    "lifecycle_state": rt.get("lifecycle_state") or "HELD",
                    "timestamp": rt.get("timestamp") or "",
                    "is_shadow": False,
                }
            )

    # Reports stay LOCKED and unverified until investigator supplies the report access key
    reports_out: List[Dict[str, Any]] = []
    for rr in rep_rows:
        rid, rst, _rpayload, sid, skid, _psha, _mvh, shared, sh_at, sh_by, cat, ak_masked = rr
        reports_out.append(
            {
                "report_id": rid,
                "status": rst,
                "locked": True,
                "unlocked": False,
                "requires_hashcode": True,
                "access_key_masked": ak_masked,
                "signature_id": sid,
                "signing_key_id": skid,
                "shared_to_portal": bool(shared),
                "shared_at": sh_at.isoformat() if sh_at else None,
                "shared_by": sh_by,
                "created_at": cat.isoformat() if cat else None,
                "signature_verification": None,
            }
        )

    ev_requests = list_evidence_requests(case_id=case_id, limit=30)
    for req_item in ev_requests:
        if req_item.get("bundle_signature_id"):
            try:
                req_item["bundle_verification"] = verify_artifact_signature(
                    artifact_type="EVIDENCE_BUNDLE",
                    artifact_id=f"BND_{req_item['request_id']}",
                    payload=req_item.get("response_payload"),
                )
            except Exception:
                req_item["bundle_verification"] = {"valid": False}

    if role:
        try:
            append_audit_log(
                actor=eff_actor,
                actor_role=role,
                action="REPORT_VIEWED",
                resource_type="PORTAL_DOSSIER",
                resource_id=case_id,
                bank_scope=p_bank,
                payload={"report_count": len(reports_out), "evidence_requests": len(ev_requests)},
            )
        except Exception:
            pass

    return {
        "case": {
            "case_id": crow[0],
            "subject_token": subj_tok,
            "primary_bank": p_bank,
            "trigger_transaction_id": trig_tx,
            "status": crow[4],
            "disposition": crow[5],
            "model_confidence": float(crow[6] or 0.0),
            "uncertainty_score": float(crow[7] or 0.0),
            "impact_amount": int(crow[8] or 0),
            "priority_score": float(crow[9] or 0.0),
            "conformal_label": crow[10],
            "policy_action": crow[11],
            "predicted_role": crow[12],
            "belief": round(float(brow[0] or 0.05), 4) if brow else 0.05,
            "belief_confidence": round(float(brow[1] or 0.0), 4) if brow else 0.0,
            "evidence_count": int(brow[3] or 0) if brow else 0,
            "created_at": crow[14].isoformat() if crow[14] else None,
        },
        "reports": reports_out,
        "timeline": timeline,
        "account_history": account_history,
        "reviews": reviews,
        "evidence_requests": ev_requests,
    }


def _decrypt_and_verify_report_for_portal(
    *,
    report_id: str,
    access_key: str,
    actor: str,
    role: str,
) -> Dict[str, Any]:
    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            cur.execute(
                """
                SELECT report_id, case_id, bank_scope, status, payload, signature_id,
                       signing_key_id, payload_sha256, shared_to_portal, shared_at, shared_by,
                       access_key_hash, access_key_masked
                FROM reports
                WHERE report_id = %s
                """,
                (report_id,),
            )
            row = cur.fetchone()
    if not row:
        raise NotFoundError(f"Report {report_id} not found")

    rid, case_id, bank_scope, rst, stored_payload, sid, skid, psha, shared, sh_at, sh_by, ak_hash, ak_masked = row
    if ak_hash and not verify_access_key(ak_hash, access_key):
        try:
            append_audit_log(
                actor=actor,
                actor_role=role,
                action="REPORT_UNLOCK_FAILED",
                resource_type="REPORT",
                resource_id=rid,
                bank_scope=bank_scope or "CONSORTIUM",
                payload={"case_id": case_id, "reason": "invalid_access_key"},
            )
        except Exception:
            pass
        raise AuthorizationError("Invalid report access key — access denied. Confirm the key conveyed by Bank Admin.")
    try:
        envelope = unseal_report_payload(stored_payload, normalize_access_key(access_key) if ak_hash else access_key)
    except ValueError as exc:
        try:
            append_audit_log(
                actor=actor,
                actor_role=role,
                action="REPORT_UNLOCK_FAILED",
                resource_type="REPORT",
                resource_id=rid,
                bank_scope=bank_scope or "CONSORTIUM",
                payload={"case_id": case_id, "reason": str(exc)},
            )
        except Exception:
            pass
        raise AuthorizationError("Invalid report access key — access denied. Confirm the key conveyed by Bank Admin.") from exc

    inner_payload = envelope.get("report_payload") if isinstance(envelope, dict) and "report_payload" in envelope else envelope
    sig_ver = verify_report(report_id=rid, case_id=case_id, report_payload=inner_payload)
    if not sig_ver.get("valid"):
        raise AuthorizationError("Ed25519 cryptographic signature verification failed for this report")

    dossier_data = (inner_payload or {}).get("dossier_data") if isinstance(inner_payload, dict) else None
    inv_dec = envelope.get("investigator_decision") if isinstance(envelope, dict) else None
    short_hash = f"{psha[:4]}…{psha[-4:]}" if psha else ""
    html_dossier = envelope.get("html_dossier") if isinstance(envelope, dict) else None
    if dossier_data and (not html_dossier or inv_dec):
        html_dossier = render_dossier_html(dossier_data, short_hash=short_hash, sig_verified=True, investigator_decision=inv_dec)

    try:
        append_audit_log(
            actor=actor,
            actor_role=role,
            action="REPORT_UNLOCKED_AND_VERIFIED",
            resource_type="REPORT",
            resource_id=rid,
            bank_scope=bank_scope or "CONSORTIUM",
            payload={"case_id": case_id, "signature_id": sid},
        )
    except Exception:
        pass

    return {
        "report_id": rid,
        "case_id": case_id,
        "bank_scope": bank_scope,
        "status": rst,
        "unlocked": True,
        "locked": False,
        "signature_id": sid,
        "signing_key_id": skid,
        "short_hash": short_hash,
        "access_key_masked": ak_masked,
        "shared_to_portal": bool(shared),
        "shared_at": sh_at.isoformat() if sh_at else None,
        "shared_by": sh_by,
        "signature_verification": sig_ver,
        "investigator_decision": inv_dec,
        "dossier_data": dossier_data,
        "html_dossier": html_dossier,
        "report_payload": inner_payload,
    }


@portal_router.post("/reports/{report_id}/verify-unlock")
def verify_and_unlock_portal_report(
    report_id: str,
    req: UnlockReportRequest,
    x_adsl_role: Optional[str] = Header(None),
    x_adsl_actor: Optional[str] = Header(None),
):
    """Manually verifies the report access key conveyed by Bank Admin, checks Ed25519 signature, and decrypts the dossier."""
    eff_role = get_current_role("") or x_adsl_role
    eff_actor = x_adsl_actor or get_current_actor("INVESTIGATOR")
    role = assert_role_allowed(
        ("investigator",),
        role=eff_role,
        actor=eff_actor,
        action="VERIFY_UNLOCK_REPORT",
        resource_type="REPORT",
        resource_id=report_id,
        require_explicit_role=True,
    )
    cand_key = req.access_key or req.hashcode or ""
    return _decrypt_and_verify_report_for_portal(
        report_id=report_id,
        access_key=cand_key,
        actor=eff_actor,
        role=role,
    )


@portal_router.post("/reports/{report_id}/submit-decision")
def submit_portal_decision(
    report_id: str,
    req: SubmitPortalDecisionRequest,
    x_adsl_role: Optional[str] = Header(None),
    x_adsl_actor: Optional[str] = Header(None),
):
    """Saves or updates Investigator Decision box into the sealed report using the SAME access key and resends to Ops Admin."""
    import json
    from datetime import datetime, timezone
    from adsl_core.errors import ValidationError

    eff_role = get_current_role("") or x_adsl_role
    eff_actor = x_adsl_actor or get_current_actor("INVESTIGATOR")
    role = assert_role_allowed(
        ("investigator",),
        role=eff_role,
        actor=eff_actor,
        action="SUBMIT_PORTAL_DECISION",
        resource_type="REPORT",
        resource_id=report_id,
        require_explicit_role=True,
    )
    choice = (req.choice or "").strip().upper()
    if choice not in ("CONFIRMED_MULE", "GENUINE_RELEASE", "NEEDS_MORE_EVIDENCE"):
        raise ValidationError("choice must be CONFIRMED_MULE, GENUINE_RELEASE, or NEEDS_MORE_EVIDENCE")
    reason = (req.reason or "").strip()
    if not reason:
        raise ValidationError("Decision reason / comments are required")

    cand_key = req.access_key or req.hashcode or ""
    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            cur.execute(
                """
                SELECT report_id, case_id, bank_scope, version, payload, payload_sha256,
                       signature_id, signing_key_id, shared_to_portal, shared_at, shared_by,
                       access_key_hash, access_key_masked
                FROM reports WHERE report_id = %s
                """,
                (report_id,),
            )
            row = cur.fetchone()
    if not row:
        raise NotFoundError(f"Report {report_id} not found")
    rid, cid, bank_scope, ver, stored_payload, psha, sid, skid, shared, sh_at, sh_by, ak_hash, ak_masked = row

    if ak_hash and not verify_access_key(ak_hash, cand_key):
        raise AuthorizationError("Invalid report access key — cannot edit or submit decision.")
    seal_key = normalize_access_key(cand_key) if ak_hash else cand_key
    try:
        envelope = unseal_report_payload(stored_payload, seal_key)
    except ValueError as exc:
        raise AuthorizationError("Invalid report access key — cannot edit or submit decision.") from exc

    inner_payload = envelope.get("report_payload") if isinstance(envelope, dict) and "report_payload" in envelope else envelope
    sig_ver = verify_report(report_id=rid, case_id=cid, report_payload=inner_payload)
    if not sig_ver.get("valid"):
        raise AuthorizationError("Ed25519 signature verification failed")

    prev_dec = envelope.get("investigator_decision") if isinstance(envelope, dict) else None
    prev_edits = int((prev_dec or {}).get("edit_count", 0))
    dossier_data = (inner_payload or {}).get("dossier_data") if isinstance(inner_payload, dict) else None
    short_hash = f"{psha[:4]}…{psha[-4:]}" if psha else ""
    now_iso = datetime.now(timezone.utc).strftime("%d %b %Y, %H:%M UTC")
    decision_obj = {
        "choice": choice,
        "reason": reason,
        "reviewed_by": (req.reviewed_by or eff_actor).strip(),
        "reviewed_at": (req.reviewed_at or now_iso).strip(),
        "signature_ref": (req.signature_ref or f"{eff_actor} ({short_hash})").strip(),
        "submitted_at": datetime.now(timezone.utc).replace(tzinfo=None).isoformat(),
        "edit_count": prev_edits + 1,
    }
    html_dossier = render_dossier_html(
        dossier_data or {"case_id": cid, "generated_at": now_iso, "status_chip_label": "Decision Submitted"},
        short_hash=short_hash,
        sig_verified=True,
        investigator_decision=decision_obj,
    )
    updated_envelope = seal_report_payload(
        {"report_payload": inner_payload, "html_dossier": html_dossier, "investigator_decision": decision_obj},
        seal_key,
        case_id=cid,
        bank_scope=str(bank_scope or "SBI"),
        version=int(ver or 1),
    )

    disp_map = {
        "CONFIRMED_MULE": ("REVIEWED", "INVESTIGATOR_CONFIRMED_MULE"),
        "GENUINE_RELEASE": ("REVIEWED", "INVESTIGATOR_GENUINE_RELEASE"),
        "NEEDS_MORE_EVIDENCE": ("NEEDS_MORE_EVIDENCE", "INVESTIGATOR_NEEDS_EVIDENCE"),
    }
    new_case_st, new_disp = disp_map[choice]

    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            cur.execute(
                "UPDATE reports SET payload = %s::jsonb, status = 'INVESTIGATOR_SUBMITTED' WHERE report_id = %s",
                (json.dumps(updated_envelope), rid),
            )
            cur.execute(
                "UPDATE cases SET status = %s, disposition = %s, updated_at = CURRENT_TIMESTAMP WHERE case_id = %s",
                (new_case_st, new_disp, cid),
            )
        c_conn.commit()

    try:
        append_audit_log(
            actor=eff_actor,
            actor_role=role,
            action="INVESTIGATOR_DECISION_SUBMITTED",
            resource_type="REPORT",
            resource_id=rid,
            bank_scope=bank_scope or "CONSORTIUM",
            payload={"case_id": cid, "choice": choice, "reviewed_by": decision_obj["reviewed_by"], "edit_count": decision_obj["edit_count"]},
        )
    except Exception:
        pass

    return {
        "report_id": rid,
        "case_id": cid,
        "status": "INVESTIGATOR_SUBMITTED",
        "decision_submitted": True,
        "unlocked": True,
        "short_hash": short_hash,
        "access_key_masked": ak_masked,
        "signing_key_id": skid,
        "signature_verification": sig_ver,
        "investigator_decision": decision_obj,
        "html_dossier": html_dossier,
    }


@portal_router.get("/reports/{report_id}/pdf")
def download_unlocked_portal_pdf(
    report_id: str,
    x_report_access_key: Optional[str] = Header(None),
    x_report_hashcode: Optional[str] = Header(None),
    x_adsl_role: Optional[str] = Header(None),
    x_adsl_actor: Optional[str] = Header(None),
):
    """Downloads signed forensic PDF strictly after access-key verification (403 otherwise)."""
    eff_role = get_current_role("") or x_adsl_role
    eff_actor = x_adsl_actor or get_current_actor("INVESTIGATOR")
    role = assert_role_allowed(
        ("investigator",),
        role=eff_role,
        actor=eff_actor,
        action="DOWNLOAD_PORTAL_PDF",
        resource_type="REPORT",
        resource_id=report_id,
        require_explicit_role=True,
    )
    cand_key = x_report_access_key or x_report_hashcode or ""
    if not cand_key:
        raise AuthorizationError("X-Report-Access-Key header required to open/download report")

    unlocked = _decrypt_and_verify_report_for_portal(
        report_id=report_id,
        access_key=cand_key,
        actor=eff_actor,
        role=role,
    )
    from investigations.pdf_generator import render_forensic_pdf_bytes

    pdf_bytes = render_forensic_pdf_bytes(
        {
            "report_id": unlocked["report_id"],
            "case_id": unlocked["case_id"],
            "status": unlocked["status"],
            "report_payload": unlocked["report_payload"] or {},
        }
    )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{unlocked["case_id"]}_{report_id}.pdf"'},
    )
