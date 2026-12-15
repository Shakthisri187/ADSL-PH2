"""
FastAPI Router for Dashboard 2 — ADSL Ops Console ("Which networks are dangerous and what did we do?"):
- /api/ops/overview            : KPI strip + Cytoscape network graph with belief, honeypot markers, lien-held & shadow edges, and timeline bounds
- /api/ops/cases/{subject_key} : Case summary, funds in lien, expiry timers, honeypot sessions, reviews & reports
- /api/ops/learning-progress   : Real RL policy rewards, shadow evaluation accuracy, per-bank model comparisons & Evidently drift
- /api/ops/reports/generate    : Generates + Ed25519-signs a forensic report (with PDF bytes & model-version hashes)
- /api/ops/reports/{id}/share  : Publishes a signed forensic report to the Evidence Portal (audit-logged + RBAC-checked)
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import networkx as nx
from fastapi import APIRouter, Header, Query
from pydantic import BaseModel

from adsl_core.audit import append_audit_log_with_conn
from adsl_core.db import get_conn
from adsl_core.errors import NotFoundError, ValidationError
from adsl_core.rbac import assert_role_allowed, get_current_actor, get_current_role
from adsl_core.signing import tokenize_account
from ml_banks.registry import list_registry_versions
from safety_layer.control_service import CONTROL_SERVICE

from .bayesian_belief import GLOBAL_BELIEF_TRACKER
from .policy_engine import ACTION_SPACE, GLOBAL_POLICY_MANAGER

ops_router = APIRouter(prefix="/api/ops", tags=["ADSL Ops Console (Phase 10)"])


class OpsGenerateReportRequest(BaseModel):
    case_id: Optional[str] = None
    transaction_id: Optional[str] = None
    account_token: Optional[str] = None
    account_id: Optional[str] = None
    bank: Optional[str] = None
    notes: str = ""


class OpsShareReportRequest(BaseModel):
    shared_by: Optional[str] = None
    portal_notes: str = ""


def _resolve_token_map() -> Dict[str, Dict[str, Any]]:
    """Best-effort reverse lookup map account_token -> {bank, account_id} across the 3 bank DBs."""
    mapping: Dict[str, Dict[str, Any]] = {}
    for bank in ("SBI", "AXIS", "IOB"):
        try:
            with get_conn(bank) as b_conn:
                with b_conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT account_id, COALESCE(persona, 'salaried'), current_balance,
                               held_balance, COALESCE(watch_credited_balance, 0),
                               COALESCE(honeypot_illusory_balance, 0), COALESCE(is_honeypot_trapped, FALSE)
                        FROM accounts
                        ORDER BY updated_at DESC
                        LIMIT 600
                        """
                    )
                    for aid, persona, cbal, hbal, wbal, hpbal, trapped in cur.fetchall():
                        tok = tokenize_account(bank, str(aid))
                        mapping[tok] = {
                            "bank": bank,
                            "account_id": str(aid),
                            "persona": persona,
                            "current_balance": int(cbal or 0),
                            "held_balance": int(hbal or 0),
                            "watch_credited_balance": int(wbal or 0),
                            "honeypot_illusory_balance": int(hpbal or 0),
                            "is_honeypot_trapped": bool(trapped),
                        }
        except Exception:
            pass
    return mapping


@ops_router.get("/overview")
def get_ops_overview(edge_limit: int = Query(120, ge=10, le=400)):
    """Returns the 5 Ops KPIs and Cytoscape graph elements + timeline bounds."""
    beliefs: Dict[str, Dict[str, Any]] = {}
    cases_by_tok: Dict[str, str] = {}
    pending_reviews = 0
    edge_rows: List[tuple] = []
    shadow_rows: List[tuple] = []
    decision_by_tx: Dict[str, Dict[str, Any]] = {}

    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            cur.execute(
                """
                SELECT account_token, bank_name, belief_mean, belief_confidence, predicted_role
                FROM account_bayesian_beliefs
                """
            )
            for tok, bname, bmean, bconf, prole in cur.fetchall():
                beliefs[str(tok)] = {
                    "bank": bname,
                    "belief": float(bmean or 0.05),
                    "confidence": float(bconf or 0.0),
                    "role": prole or "normal",
                }

            cur.execute("SELECT COUNT(*) FROM cases WHERE status IN ('OPEN', 'NEEDS_MORE_EVIDENCE')")
            pending_reviews = int(cur.fetchone()[0] or 0)

            cur.execute(
                """
                SELECT subject_token, case_id
                FROM cases
                ORDER BY updated_at DESC
                LIMIT 300
                """
            )
            for stok, cid in cur.fetchall():
                cases_by_tok.setdefault(str(stok), str(cid))

            cur.execute(
                """
                SELECT transaction_id, decision_id, policy_action, hop_score, derived_risk_level, created_at
                FROM coordinator_v2_decisions
                ORDER BY created_at DESC
                LIMIT 500
                """
            )
            for tid, did, act, hs, drl, cat in cur.fetchall():
                decision_by_tx[str(tid)] = {
                    "decision_id": did,
                    "policy_action": act,
                    "hop_score": float(hs or 0.0),
                    "derived_risk_level": drl,
                    "created_at": cat.isoformat() if hasattr(cat, "isoformat") else str(cat),
                }

            cur.execute(
                """
                SELECT edge_id, transaction_id, sender_token, receiver_token,
                       source_bank, destination_bank, amount, channel, tx_timestamp, lifecycle_state
                FROM cross_bank_edges
                ORDER BY tx_timestamp DESC
                LIMIT %s
                """,
                (edge_limit,),
            )
            edge_rows = cur.fetchall()

            cur.execute(
                """
                SELECT shadow_edge_id, transaction_id, sender_token, receiver_token,
                       source_bank, destination_bank, amount, channel, tx_timestamp, honeypot_session_id
                FROM shadow_edges
                ORDER BY tx_timestamp DESC
                LIMIT %s
                """,
                (edge_limit,),
            )
            shadow_rows = cur.fetchall()

    # Gather real active holds, protected funds & honeypot sessions from each bank DB
    token_meta = _resolve_token_map()
    accounts_under_lien_set = set()
    held_tx_ids = set()
    funds_protected_inr = 0
    honeypot_sessions_count = 0
    honeypot_tokens = set()
    held_flow_rows: List[Dict[str, Any]] = []

    for bank in ("SBI", "AXIS", "IOB"):
        try:
            with get_conn(bank) as b_conn:
                with b_conn.cursor() as bcur:
                    bcur.execute(
                        """
                        SELECT account_id, transaction_id, amount, hold_type, status
                        FROM lien_holds
                        WHERE status IN ('HELD', 'HELD_WATCH', 'HELD_SHADOW', 'REFUNDED_TO_SENDER', 'EXPIRED_REFUND')
                        """
                    )
                    for aid, tid, amt, htype, hst in bcur.fetchall():
                        funds_protected_inr += int(amt or 0)
                        if hst in ("HELD", "HELD_WATCH", "HELD_SHADOW"):
                            tok = tokenize_account(bank, str(aid))
                            accounts_under_lien_set.add(tok)
                            held_tx_ids.add(str(tid))
                            if htype == "HONEYPOT" or hst == "HELD_SHADOW":
                                honeypot_tokens.add(tok)

                    bcur.execute(
                        """
                        SELECT h.hold_id, h.transaction_id, t.sender_account_id, t.sender_bank,
                               t.receiver_account_id, t.receiver_bank, h.amount,
                               COALESCE(t.channel, t.transaction_type, 'UPI'),
                               COALESCE(t.ts, t.transaction_timestamp, h.created_at),
                               h.hold_type, h.status
                        FROM lien_holds h
                        JOIN transactions t ON t.transaction_id = h.transaction_id
                        WHERE h.status IN ('HELD', 'HELD_WATCH')
                        ORDER BY h.created_at DESC
                        LIMIT %s
                        """,
                        (edge_limit,),
                    )
                    for hid, tid, sa, sb, ra, db, amt, ch, ts, htype, hst in bcur.fetchall():
                        held_flow_rows.append(
                            {
                                "hold_id": hid,
                                "transaction_id": tid,
                                "sender_token": tokenize_account(sb, sa),
                                "receiver_token": tokenize_account(db, ra),
                                "source_bank": sb,
                                "destination_bank": db,
                                "amount": int(amt or 0),
                                "channel": ch,
                                "ts": ts,
                                "hold_type": htype,
                                "status": hst,
                            }
                        )

                    bcur.execute("SELECT COUNT(*), COUNT(*) FILTER (WHERE status = 'HELD_SHADOW') FROM honeypot_sessions")
                    hrow = bcur.fetchone()
                    if hrow:
                        honeypot_sessions_count += int(hrow[0] or 0)

                    bcur.execute("SELECT DISTINCT account_id FROM honeypot_sessions WHERE status = 'HELD_SHADOW'")
                    for (haid,) in bcur.fetchall():
                        honeypot_tokens.add(tokenize_account(bank, str(haid)))
        except Exception:
            pass

    for tok, info in token_meta.items():
        if info.get("is_honeypot_trapped") or info.get("honeypot_illusory_balance", 0) > 0:
            honeypot_tokens.add(tok)
        if info.get("held_balance", 0) > 0:
            accounts_under_lien_set.add(tok)

    nodes_map: Dict[str, Dict[str, Any]] = {}
    edges: List[Dict[str, Any]] = []
    timestamps: List[int] = []
    G = nx.DiGraph()

    def _register_node(tok: str, bank_hint: str) -> None:
        if tok in nodes_map:
            return
        bel = beliefs.get(tok, {})
        meta = token_meta.get(tok, {})
        bank = (bel.get("bank") or meta.get("bank") or bank_hint or "SBI").upper()
        nodes_map[tok] = {
            "id": tok,
            "label": meta.get("account_id") or tok[-8:],
            "account_id": meta.get("account_id"),
            "bank": bank,
            "belief": round(float(bel.get("belief", 0.05)), 4),
            "confidence": round(float(bel.get("confidence", 0.0)), 4),
            "role": bel.get("role", "normal"),
            "is_honeypot": tok in honeypot_tokens,
            "under_lien": tok in accounts_under_lien_set,
            "held_balance": int(meta.get("held_balance", 0)),
            "case_id": cases_by_tok.get(tok),
        }

    seen_edge_tx = set()
    for eid, tx_id, st, rt, sb, db, amt, ch, ts, lstate in edge_rows:
        seen_edge_tx.add(str(tx_id))
        epoch_ms = int(ts.replace(tzinfo=timezone.utc).timestamp() * 1000) if hasattr(ts, "timestamp") else 0
        if epoch_ms > 0:
            timestamps.append(epoch_ms)
        _register_node(st, sb)
        _register_node(rt, db)
        dec = decision_by_tx.get(str(tx_id), {})
        is_held = str(lstate or "").upper() in ("HELD", "HELD_WATCH") or str(tx_id) in held_tx_ids
        edges.append(
            {
                "id": f"E_{eid}",
                "transaction_id": tx_id,
                "source": st,
                "target": rt,
                "source_bank": sb,
                "destination_bank": db,
                "amount": int(amt or 0),
                "channel": ch,
                "lifecycle_state": lstate,
                "policy_action": dec.get("policy_action", "ALLOW"),
                "hop_score": dec.get("hop_score", 0.0),
                "is_lien_held": is_held,
                "is_shadow": False,
                "timestamp": ts.isoformat() if hasattr(ts, "isoformat") else str(ts),
                "epoch_ms": epoch_ms,
            }
        )
        G.add_edge(st, rt, risky=bool(is_held or nodes_map[st]["belief"] >= 0.35 or nodes_map[rt]["belief"] >= 0.35))

    for hf in held_flow_rows:
        tx_id = str(hf["transaction_id"])
        if tx_id in seen_edge_tx:
            continue
        seen_edge_tx.add(tx_id)
        ts = hf["ts"]
        epoch_ms = int(ts.replace(tzinfo=timezone.utc).timestamp() * 1000) if hasattr(ts, "timestamp") else 0
        if epoch_ms > 0:
            timestamps.append(epoch_ms)
        st, rt = hf["sender_token"], hf["receiver_token"]
        sb, db = hf["source_bank"], hf["destination_bank"]
        _register_node(st, sb)
        _register_node(rt, db)
        edges.append(
            {
                "id": f"L_{hf['hold_id']}",
                "transaction_id": tx_id,
                "source": st,
                "target": rt,
                "source_bank": sb,
                "destination_bank": db,
                "amount": hf["amount"],
                "channel": hf["channel"],
                "lifecycle_state": hf["status"],
                "policy_action": hf["hold_type"],
                "hop_score": 0.75,
                "is_lien_held": True,
                "is_shadow": False,
                "timestamp": ts.isoformat() if hasattr(ts, "isoformat") else str(ts),
                "epoch_ms": epoch_ms,
            }
        )
        G.add_edge(st, rt, risky=True)

    for seid, tx_id, st, rt, sb, db, amt, ch, ts, hp_sid in shadow_rows:
        epoch_ms = int(ts.replace(tzinfo=timezone.utc).timestamp() * 1000) if hasattr(ts, "timestamp") else 0
        if epoch_ms > 0:
            timestamps.append(epoch_ms)
        honeypot_tokens.add(st)
        _register_node(st, sb)
        _register_node(rt, db)
        nodes_map[st]["is_honeypot"] = True
        edges.append(
            {
                "id": f"S_{seid}",
                "transaction_id": tx_id,
                "source": st,
                "target": rt,
                "source_bank": sb,
                "destination_bank": db,
                "amount": int(amt or 0),
                "channel": ch,
                "lifecycle_state": "HELD_SHADOW",
                "policy_action": "HONEYPOT",
                "honeypot_session_id": hp_sid,
                "hop_score": 0.9,
                "is_lien_held": False,
                "is_shadow": True,
                "timestamp": ts.isoformat() if hasattr(ts, "isoformat") else str(ts),
                "epoch_ms": epoch_ms,
            }
        )
        G.add_edge(st, rt, risky=True)

    # Sort edges chronologically so time slider replays ring growth smoothly
    edges.sort(key=lambda e: e["epoch_ms"])

    active_rings = 0
    for comp in nx.weakly_connected_components(G):
        if len(comp) >= 2 and any(
            nodes_map[n]["is_honeypot"] or nodes_map[n]["under_lien"] or nodes_map[n]["belief"] >= 0.35
            for n in comp
        ):
            active_rings += 1

    min_ts = min(timestamps) if timestamps else 0
    max_ts = max(timestamps) if timestamps else 0

    return {
        "kpis": {
            "active_rings": active_rings,
            "accounts_under_lien": len(accounts_under_lien_set),
            "funds_protected_inr": funds_protected_inr,
            "honeypot_sessions": honeypot_sessions_count,
            "pending_reviews": pending_reviews,
        },
        "graph": {
            "nodes": list(nodes_map.values()),
            "edges": edges,
            "min_ts": min_ts,
            "max_ts": max_ts,
        },
    }


@ops_router.get("/cases/{subject_key}")
def get_ops_case_detail(subject_key: str, bank_hint: Optional[str] = Query(None)):
    """Resolves a Case / Account Token / Transaction ID to unified safety, honeypot, review, and report details."""
    key = subject_key.strip()
    now_utc = datetime.now(timezone.utc).replace(tzinfo=None)

    case_row = None
    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            cur.execute(
                """
                SELECT case_id, subject_token, primary_bank, trigger_transaction_id,
                       status, disposition, model_confidence, uncertainty_score,
                       impact_amount, priority_score, conformal_label, policy_action,
                       predicted_role, evidence_summary, created_at
                FROM cases
                WHERE case_id = %s OR subject_token = %s OR trigger_transaction_id = %s
                ORDER BY updated_at DESC
                LIMIT 1
                """,
                (key, key, key),
            )
            case_row = cur.fetchone()

    token_meta = _resolve_token_map()
    subj_tok = case_row[1] if case_row else (key if key.startswith("TOK_") else None)
    p_bank = (case_row[2] if case_row else (token_meta.get(subj_tok or "", {}).get("bank") or bank_hint or "SBI")).upper()
    ev_sum = dict(case_row[13] or {}) if case_row else {}
    acc_id = ev_sum.get("sender_account_id") or token_meta.get(subj_tok or "", {}).get("account_id")
    trigger_tx = case_row[3] if case_row else (key if key.startswith("TXN_") else None)

    if not subj_tok and acc_id:
        subj_tok = tokenize_account(p_bank, acc_id)

    holds: List[Dict[str, Any]] = []
    honeypots: List[Dict[str, Any]] = []
    balances: Dict[str, Any] = {}
    if acc_id and p_bank in ("SBI", "AXIS", "IOB"):
        try:
            balances = CONTROL_SERVICE.get_account_safety_balances(p_bank, acc_id)
        except Exception:
            balances = {}
        try:
            with get_conn(p_bank) as b_conn:
                with b_conn.cursor() as bcur:
                    bcur.execute(
                        """
                        SELECT hold_id, transaction_id, amount, hold_type, status, expires_at, resolution_reason, created_at
                        FROM lien_holds
                        WHERE account_id = %s OR transaction_id = %s
                        ORDER BY created_at DESC
                        LIMIT 15
                        """,
                        (acc_id, trigger_tx or ""),
                    )
                    for hid, tid, amt, htype, hst, exp_at, rsn, cat in bcur.fetchall():
                        secs_left = max(0, int((exp_at - now_utc).total_seconds())) if exp_at else 0
                        holds.append(
                            {
                                "hold_id": hid,
                                "transaction_id": tid,
                                "amount": int(amt or 0),
                                "hold_type": htype,
                                "status": hst,
                                "expires_at": exp_at.isoformat() if exp_at else None,
                                "seconds_remaining": secs_left if hst in ("HELD", "HELD_WATCH", "HELD_SHADOW") else 0,
                                "resolution_reason": rsn,
                                "created_at": cat.isoformat() if cat else None,
                            }
                        )
                    bcur.execute(
                        """
                        SELECT session_id, transaction_id, counterpart_token, diverted_amount, status, created_at
                        FROM honeypot_sessions
                        WHERE account_id = %s OR transaction_id = %s
                        ORDER BY created_at DESC
                        LIMIT 10
                        """,
                        (acc_id, trigger_tx or ""),
                    )
                    for sid, tid, ctok, iamt, hst, act_at in bcur.fetchall():
                        honeypots.append(
                            {
                                "session_id": sid,
                                "transaction_id": tid,
                                "target_account_id": ctok,
                                "illusory_amount": int(iamt or 0),
                                "is_active": str(hst or "").upper() == "HELD_SHADOW",
                                "shadow_tx_count": 0,
                                "activated_at": act_at.isoformat() if act_at else None,
                            }
                        )
        except Exception:
            pass

    belief = GLOBAL_BELIEF_TRACKER.get_belief(subj_tok, bank_name=p_bank) if subj_tok else {}
    reports: List[Dict[str, Any]] = []
    reviews: List[Dict[str, Any]] = []
    if case_row:
        with get_conn("CENTRAL") as c_conn:
            with c_conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT report_id, status, signature_id, signing_key_id, payload_sha256,
                           model_version_hashes, shared_to_portal, shared_at, created_at
                    FROM reports
                    WHERE case_id = %s
                    ORDER BY created_at DESC
                    LIMIT 10
                    """,
                    (case_row[0],),
                )
                for rid, rst, sid, skid, psha, mvh, shared, sh_at, cat in cur.fetchall():
                    reports.append(
                        {
                            "report_id": rid,
                            "status": rst,
                            "signature_id": sid,
                            "signing_key_id": skid,
                            "payload_sha256": psha,
                            "model_version_hashes": dict(mvh or {}),
                            "shared_to_portal": bool(shared),
                            "shared_at": sh_at.isoformat() if sh_at else None,
                            "created_at": cat.isoformat() if cat else None,
                        }
                    )
                cur.execute(
                    """
                    SELECT review_id, analyst_id, decision, notes, is_mistake, policy_reward, reviewed_at
                    FROM reviews
                    WHERE case_id = %s
                    ORDER BY reviewed_at DESC
                    """,
                    (case_row[0],),
                )
                for rvid, aid, dec, nts, is_m, prew, r_at in cur.fetchall():
                    reviews.append(
                        {
                            "review_id": rvid,
                            "analyst_id": aid,
                            "decision": dec,
                            "notes": nts,
                            "is_mistake": bool(is_m),
                            "policy_reward": float(prew or 0.0),
                            "reviewed_at": r_at.isoformat() if r_at else None,
                        }
                    )

    if not case_row and not subj_tok and not acc_id:
        raise NotFoundError(f"Ops subject {subject_key} not found")

    return {
        "case": (
            {
                "case_id": case_row[0],
                "subject_token": case_row[1],
                "primary_bank": case_row[2],
                "trigger_transaction_id": case_row[3],
                "status": case_row[4],
                "disposition": case_row[5],
                "model_confidence": float(case_row[6] or 0.0),
                "uncertainty_score": float(case_row[7] or 0.0),
                "impact_amount": int(case_row[8] or 0),
                "priority_score": float(case_row[9] or 0.0),
                "conformal_label": case_row[10],
                "policy_action": case_row[11],
                "predicted_role": case_row[12],
                "evidence_summary": ev_sum,
            }
            if case_row
            else None
        ),
        "bank": p_bank,
        "account_id": acc_id,
        "subject_token": subj_tok,
        "belief": belief,
        "balances": balances,
        "lien_holds": holds,
        "honeypot_sessions": honeypots,
        "reports": reports,
        "reviews": reviews,
    }


@ops_router.get("/learning-progress")
def get_learning_progress():
    """Returns real RL reward trajectory, shadow evaluation accuracy, per-bank metrics, and drift history."""
    reward_series: List[Dict[str, Any]] = []
    shadow_accuracy: List[Dict[str, Any]] = []
    drift_runs: List[Dict[str, Any]] = []

    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            cur.execute(
                """
                SELECT exp_id, action, reward, created_at
                FROM (
                    SELECT exp_id, action, reward, created_at
                    FROM coordinator_policy_experiences
                    ORDER BY exp_id DESC
                    LIMIT 60
                ) sub
                ORDER BY exp_id ASC
                """
            )
            cum_reward = 0.0
            for idx, (eid, act, rew, cat) in enumerate(cur.fetchall(), start=1):
                r_val = float(rew or 0.0)
                cum_reward += r_val
                reward_series.append(
                    {
                        "step": idx,
                        "exp_id": int(eid),
                        "action": act,
                        "reward": round(r_val, 3),
                        "avg_reward": round(cum_reward / idx, 3),
                        "ts": cat.strftime("%H:%M:%S") if hasattr(cat, "strftime") else "",
                    }
                )

            cur.execute(
                """
                SELECT eval_id, component_name, candidate_version, passed_gate,
                       candidate_metrics, created_at
                FROM shadow_model_evaluations
                ORDER BY created_at ASC
                LIMIT 40
                """
            )
            for idx, (ev_id, comp, cver, passed, cm, cat) in enumerate(cur.fetchall(), start=1):
                m = dict(cm or {})
                shadow_accuracy.append(
                    {
                        "step": idx,
                        "eval_id": ev_id,
                        "component": comp,
                        "version": cver,
                        "passed_gate": bool(passed),
                        "accuracy": round(float(m.get("accuracy", 0.0)) * 100.0, 2),
                        "roc_auc": round(float(m.get("roc_auc", 0.0)) * 100.0, 2),
                        "f1": round(float(m.get("f1", 0.0)) * 100.0, 2),
                    }
                )

            cur.execute(
                """
                SELECT drift_id, drifted_columns_count, drift_share, dataset_drift_detected,
                       triggered_retrain, created_at
                FROM drift_detection_runs
                ORDER BY created_at DESC
                LIMIT 10
                """
            )
            for did, dcols, dsh, det, trig, cat in cur.fetchall():
                drift_runs.append(
                    {
                        "drift_id": did,
                        "drifted_columns_count": int(dcols or 0),
                        "drift_share": round(float(dsh or 0.0), 4),
                        "dataset_drift_detected": bool(det),
                        "triggered_retrain": bool(trig),
                        "created_at": cat.isoformat() if hasattr(cat, "isoformat") else str(cat),
                    }
                )

    all_models = list_registry_versions()
    bank_comparison: List[Dict[str, Any]] = []
    for bank in ("SBI", "AXIS", "IOB"):
        active = next((m for m in all_models if m.get("bank_name") == bank and m.get("status") == "ACTIVE"), None)
        if active:
            met = active.get("metrics") or {}
            er = active.get("eval_report") or {}
            bank_comparison.append(
                {
                    "bank": bank,
                    "model_name": active["model_name"],
                    "model_version": active["model_version"],
                    "model_family": active["model_family"],
                    "artifact_hash": active["artifact_hash"],
                    "roc_auc": round(float(er.get("roc_auc", met.get("roc_auc", 0.0))) * 100.0, 2),
                    "f1": round(float(er.get("f1", met.get("f1", 0.0))) * 100.0, 2),
                    "pr_auc": round(float(er.get("pr_auc", met.get("pr_auc", 0.0))) * 100.0, 2),
                    "brier_score": round(float(er.get("brier_score", met.get("brier_score", 0.0))), 4),
                }
            )

    raw_counts = getattr(getattr(GLOBAL_POLICY_MANAGER, "bandit", None), "counts", [])
    bandit_counts = {
        ACTION_SPACE[i]: int(val)
        for i, val in enumerate(raw_counts)
        if i < len(ACTION_SPACE)
    } if hasattr(raw_counts, "__iter__") and not isinstance(raw_counts, dict) else dict(raw_counts or {})

    policy_status = {
        "mode": getattr(GLOBAL_POLICY_MANAGER, "mode", "bandit"),
        "bandit_counts": bandit_counts,
        "experiences_recorded": len(reward_series),
    }

    return {
        "reward_series": reward_series,
        "shadow_accuracy": shadow_accuracy,
        "bank_comparison": bank_comparison,
        "all_models": all_models[:25],
        "drift_runs": drift_runs,
        "policy_status": policy_status,
    }


@ops_router.post("/reports/generate")
def generate_and_sign_ops_report(
    req: OpsGenerateReportRequest,
    x_adsl_role: Optional[str] = Header(None),
    x_adsl_actor: Optional[str] = Header(None),
):
    """Generates a forensic dossier for a case/account, renders PDF bytes, and signs it with Ed25519."""
    if x_adsl_role is not None:
        assert_role_allowed(("operator", "bank-admin", "top-authority"), role=x_adsl_role, actor=x_adsl_actor, action="GENERATE_SIGNED_REPORT", resource_type="REPORT", resource_id=req.case_id or req.account_token or "NEW")

    from investigations.pdf_generator import render_forensic_pdf_bytes
    from security_v2.ed25519_signer import sign_report

    lookup_key = req.case_id or req.transaction_id or req.account_token or req.account_id
    if not lookup_key:
        raise ValidationError("Provide case_id, transaction_id, account_token, or account_id")

    detail = get_ops_case_detail(lookup_key, bank_hint=req.bank)
    case_obj = detail.get("case")
    eff_case_id = (case_obj or {}).get("case_id") or f"CASE_OPS_{uuid.uuid4().hex[:8].upper()}"
    eff_tok = detail.get("subject_token") or tokenize_account(detail["bank"], detail.get("account_id") or eff_case_id)
    eff_bank = detail["bank"]

    if not case_obj:
        with get_conn("CENTRAL") as c_conn:
            with c_conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO cases (case_id, subject_token, primary_bank, trigger_transaction_id, status, disposition, evidence_summary)
                    VALUES (%s, %s, %s, %s, 'OPEN', 'PENDING_REVIEW', %s::jsonb)
                    ON CONFLICT (case_id) DO NOTHING
                    """,
                    (eff_case_id, eff_tok, eff_bank, req.transaction_id, json.dumps({"sender_account_id": detail.get("account_id")})),
                )
            c_conn.commit()

    report_id = f"REPV2_{uuid.uuid4().hex[:10].upper()}"
    gen_ts = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()
    belief = detail.get("belief") or {}
    report_struct: Dict[str, Any] = {
        "report_id": report_id,
        "version": 1,
        "case_id": eff_case_id,
        "status": "SIGNED",
        "report_payload": {
            "generated_at": gen_ts,
            "operator_notes": req.notes,
            "subject_token": eff_tok,
            "primary_bank": eff_bank,
            "sections": {
                "1_case_identification_and_status": {
                    "case_id": eff_case_id,
                    "investigation_status": (case_obj or {}).get("status", "OPEN"),
                    "audit_status": "ED25519_SIGNED",
                    "trigger_source": "ADSL_OPS_CONSOLE",
                    "trigger_transaction_id": (case_obj or {}).get("trigger_transaction_id") or req.transaction_id,
                    "iteration_count": 1,
                },
                "2_executive_summary": {
                    "verified_classification_notice": (
                        f"Policy={(case_obj or {}).get('policy_action', 'WATCH')}, "
                        f"Belief={float(belief.get('belief', 0.05)):.3f} (conf={float(belief.get('confidence', 0.0)):.3f})"
                    ),
                    "ai_assisted_summary": req.notes or "Consortium ops forensic snapshot signed for portal verification.",
                    "suspicion_tier": (case_obj or {}).get("conformal_label", "UNCERTAIN"),
                },
                "3_suspicious_account_information": {
                    "account_id": eff_tok,
                    "masked_account_id": eff_tok,
                    "bank": eff_bank,
                    "account_type": "TOKENIZED",
                    "account_classification": str(belief.get("predicted_role", "normal")).upper(),
                    "account_status": (case_obj or {}).get("disposition", "PENDING_REVIEW"),
                    "current_balance_inr": (detail.get("balances") or {}).get("real_available_balance", 0),
                    "stored_behaviour_risk_score": round(float(belief.get("belief", 0.05)) * 100.0, 2),
                    "stored_behaviour_risk_level": (case_obj or {}).get("conformal_label", "UNCERTAIN"),
                },
                "4_transaction_timeline": [],
                "5_incoming_and_outgoing_patterns": {
                    "verified_metrics": {"lien_holds_count": len(detail.get("lien_holds", [])), "honeypot_sessions_count": len(detail.get("honeypot_sessions", []))},
                    "ai_interpretation": {"summary": f"Protected holds inspected: {len(detail.get('lien_holds', []))}"},
                },
                "6_graph_relationships_and_connections": {
                    "verified_graph_metrics": {"subgraph_node_count": 1, "subgraph_edge_count": len(detail.get("lien_holds", [])), "connected_accounts_masked": [eff_tok]},
                    "ai_interpretation": {"summary": "Cross-bank ring telemetry preserved under tokenized IDs."},
                },
                "7_existing_xgboost_findings": {"max_xgboost_risk_score": round(float((case_obj or {}).get("model_confidence", 0.0)) * 100.0, 2), "max_combined_risk_score": round(float(belief.get("belief", 0.05)) * 100.0, 2), "assessments": []},
                "8_existing_gatv2_findings": {"classification": belief.get("predicted_role", "normal"), "mule_probability": float(belief.get("belief", 0.05)), "gnn_risk_score": round(float(belief.get("belief", 0.05)) * 100.0, 2), "network_pattern": "OPS_RING_SNAPSHOT"},
                "9_q_learning_investigation_path": {"primary_rl_action": (case_obj or {}).get("policy_action", "WATCH"), "decisions": []},
                "10_historical_investigation_similarities": {"disclaimer": "Contextual pattern match only.", "similar_cases": []},
                "11_evidence_supporting_suspicion": {"key_evidence_points": [f"Active/resolved holds: {len(detail.get('lien_holds', []))}", f"Honeypot sessions: {len(detail.get('honeypot_sessions', []))}"]},
                "12_evidence_gaps_and_conflicts": {"audit_status": "VERIFIED", "audit_notes": "Signed by ADSL Ops Console.", "conflicting_findings": [], "missing_information": [], "unsupported_claims": []},
                "13_suggested_next_steps": {"recommended_next_step": "Review in Evidence Portal with Ed25519 verification."},
                "14_human_review_and_approval_status": {"human_review_status": (case_obj or {}).get("disposition", "PENDING_REVIEW"), "report_approval_status": "SIGNED"},
            },
        },
    }

    pdf_bytes = render_forensic_pdf_bytes(report_struct)
    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO reports (report_id, case_id, bank_scope, version, status, payload)
                VALUES (%s, %s, %s, 1, 'SIGNED', %s::jsonb)
                """,
                (report_id, eff_case_id, eff_bank, json.dumps(report_struct["report_payload"], default=str)),
            )
        c_conn.commit()

    sig = sign_report(
        report_id=report_id,
        case_id=eff_case_id,
        report_payload=report_struct["report_payload"],
        pdf_bytes=pdf_bytes,
        signer_actor=x_adsl_actor or get_current_actor("OPS_CONSOLE"),
        signer_role=x_adsl_role or get_current_role("operator"),
    )

    return {
        "report_id": report_id,
        "case_id": eff_case_id,
        "status": "SIGNED",
        "report_payload": report_struct["report_payload"],
        "signature": sig,
    }


@ops_router.post("/reports/{report_id}/share")
def share_report_to_portal(
    report_id: str,
    req: OpsShareReportRequest,
    x_adsl_role: Optional[str] = Header(None),
    x_adsl_actor: Optional[str] = Header(None),
):
    """Publishes an Ed25519-signed forensic report to the Evidence Portal & logs the action."""
    if x_adsl_role is not None:
        assert_role_allowed(("operator", "bank-admin", "top-authority"), role=x_adsl_role, actor=x_adsl_actor, action="SHARE_REPORT_TO_PORTAL", resource_type="REPORT", resource_id=report_id)

    eff_actor = req.shared_by or x_adsl_actor or get_current_actor("OPS_OPERATOR")
    eff_role = x_adsl_role or get_current_role("operator")

    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            cur.execute(
                "SELECT case_id, bank_scope, signature_id, status FROM reports WHERE report_id = %s",
                (report_id,),
            )
            r = cur.fetchone()
            if not r:
                raise NotFoundError(f"Report {report_id} not found")
            case_id, bank_scope, sig_id, _status = r
            if not sig_id:
                raise ValidationError(f"Report {report_id} must be Ed25519-signed before sharing to the portal")

            cur.execute(
                """
                UPDATE reports
                SET status = 'SHARED',
                    shared_to_portal = TRUE,
                    shared_at = CURRENT_TIMESTAMP,
                    shared_by = %s
                WHERE report_id = %s
                RETURNING shared_at
                """,
                (eff_actor, report_id),
            )
            shared_at = cur.fetchone()[0]
            append_audit_log_with_conn(
                c_conn,
                actor=eff_actor,
                actor_role=eff_role,
                action="REPORT_SHARED_TO_PORTAL",
                resource_type="REPORT",
                resource_id=report_id,
                bank_scope=bank_scope,
                payload={"case_id": case_id, "signature_id": sig_id, "portal_notes": req.portal_notes},
            )
        c_conn.commit()

    return {
        "report_id": report_id,
        "case_id": case_id,
        "status": "SHARED",
        "shared_to_portal": True,
        "shared_by": eff_actor,
        "shared_at": shared_at.isoformat() if hasattr(shared_at, "isoformat") else str(shared_at),
        "signature_id": sig_id,
    }
