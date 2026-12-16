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


class OpsVerifyViewRequest(BaseModel):
    access_key: Optional[str] = None
    hashcode: Optional[str] = None


class OpsRevealKeyRequest(BaseModel):
    password: str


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


def _next_sequential_case_id(c_conn) -> str:
    """Generates clean sequential case IDs: CASE 1, CASE 2, ..."""
    import re
    with c_conn.cursor() as cur:
        cur.execute("SELECT case_id FROM cases WHERE case_id ~ '^CASE [0-9]+$'")
        nums = []
        for (cid,) in cur.fetchall():
            m = re.match(r"^CASE (\d+)$", str(cid))
            if m:
                nums.append(int(m.group(1)))
    return f"CASE {(max(nums) + 1) if nums else 1}"


def _next_report_id_for_case(c_conn, case_id: str) -> str:
    """Generates clean report IDs matching the case: CASE1_REP (or CASE1_REP_2, ...)."""
    import re
    base = re.sub(r"\s+", "", str(case_id or "CASE")).upper() + "_REP"
    with c_conn.cursor() as cur:
        cur.execute("SELECT report_id FROM reports WHERE report_id = %s OR report_id LIKE %s", (base, f"{base}_%"))
        existing = {str(r[0]) for r in cur.fetchall()}
    if base not in existing:
        return base
    idx = 2
    while f"{base}_{idx}" in existing:
        idx += 1
    return f"{base}_{idx}"


def _sync_cases_from_held_decisions(c_conn, token_meta: Dict[str, Dict[str, Any]]) -> None:
    """Ensures held/suspicious live simulator decisions whose accounts exist have corresponding CENTRAL.cases rows."""
    from learning_review.review_service import compute_priority_metrics

    with c_conn.cursor() as cur:
        cur.execute(
            """
            SELECT d.transaction_id, d.sender_token, d.receiver_token, d.source_bank, d.destination_bank,
                   d.amount, d.meta_prob, d.meta_conformal_label, d.cumulative_chain_score,
                   d.policy_action, COALESCE(NULLIF(d.predicted_sender_role, 'normal'), d.predicted_receiver_role, 'normal')
            FROM coordinator_v2_decisions d
            WHERE d.policy_action IN ('WATCH', 'LIEN', 'HONEYPOT', 'CHALLENGE')
              AND NOT EXISTS (
                  SELECT 1 FROM cases c WHERE c.trigger_transaction_id = d.transaction_id OR c.case_id = ('CASE_' || d.transaction_id)
              )
            ORDER BY d.created_at DESC
            LIMIT 80
            """
        )
        rows = cur.fetchall()
        inserted = False
        for tid, st, rt, sb, db, amt, mprob, clab, cscore, pact, prole in rows:
            s_meta = token_meta.get(str(st))
            if not s_meta:
                continue
            r_meta = token_meta.get(str(rt), {})
            cid = _next_sequential_case_id(c_conn)
            metrics = compute_priority_metrics(
                meta_prob=float(mprob or 0.5),
                conformal_label=str(clab or "UNCERTAIN"),
                amount=int(amt or 0),
                cumulative_chain_score=float(cscore or 0.0),
            )
            ev = {
                "sender_account_id": s_meta.get("account_id"),
                "receiver_account_id": r_meta.get("account_id"),
                "source_bank": str(sb).upper(),
                "destination_bank": str(db).upper(),
                "meta_prob": round(float(mprob or 0.5), 6),
                "cumulative_chain_score": round(float(cscore or 0.0), 6),
            }
            cur.execute(
                """
                INSERT INTO cases (
                    case_id, subject_token, primary_bank, trigger_transaction_id,
                    status, disposition, model_confidence, evidence_summary,
                    uncertainty_score, impact_amount, priority_score,
                    conformal_label, policy_action, predicted_role
                ) VALUES (
                    %s, %s, %s, %s,
                    'OPEN', 'PENDING_REVIEW', %s, %s::jsonb,
                    %s, %s, %s,
                    %s, %s, %s
                )
                ON CONFLICT (case_id) DO NOTHING
                """,
                (
                    cid, str(st), str(sb).upper(), str(tid),
                    round(float(mprob or 0.5), 6), json.dumps(ev),
                    metrics["uncertainty_score"], int(amt or 0), metrics["priority_score"],
                    str(clab or "UNCERTAIN"), str(pact or "WATCH"), str(prole or "normal"),
                ),
            )
            inserted = True
        if inserted:
            c_conn.commit()


@ops_router.get("/overview")
def get_ops_overview(
    edge_limit: int = Query(120, ge=10, le=400),
    bank: Optional[str] = Query(None),
    x_adsl_bank: Optional[str] = Header(None),
):
    """Returns bank-scoped KPIs, cases list, and Cytoscape network graph elements + timeline bounds."""
    raw_bank = (bank or x_adsl_bank or "").strip().upper()
    bank_scope = raw_bank if raw_bank in ("SBI", "AXIS", "IOB") else ""
    target_banks = (bank_scope,) if bank_scope else ("SBI", "AXIS", "IOB")

    token_meta = _resolve_token_map()
    beliefs: Dict[str, Dict[str, Any]] = {}
    cases_by_tok: Dict[str, str] = {}
    cases_rows: List[tuple] = []
    pending_reviews = 0
    edge_rows: List[tuple] = []
    shadow_rows: List[tuple] = []
    decision_by_tx: Dict[str, Dict[str, Any]] = {}

    with get_conn("CENTRAL") as c_conn:
        try:
            _sync_cases_from_held_decisions(c_conn, token_meta)
        except Exception:
            pass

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

            if bank_scope:
                cur.execute(
                    "SELECT COUNT(*) FROM cases WHERE primary_bank = %s AND status IN ('OPEN', 'NEEDS_MORE_EVIDENCE')",
                    (bank_scope,),
                )
            else:
                cur.execute("SELECT COUNT(*) FROM cases WHERE status IN ('OPEN', 'NEEDS_MORE_EVIDENCE')")
            pending_reviews = int(cur.fetchone()[0] or 0)

            if bank_scope:
                cur.execute(
                    """
                    SELECT case_id, subject_token, primary_bank, trigger_transaction_id,
                           status, disposition, policy_action, conformal_label,
                           predicted_role, impact_amount, uncertainty_score, priority_score,
                           evidence_summary, updated_at
                    FROM cases
                    WHERE primary_bank = %s
                    ORDER BY updated_at DESC
                    LIMIT 150
                    """,
                    (bank_scope,),
                )
            else:
                cur.execute(
                    """
                    SELECT case_id, subject_token, primary_bank, trigger_transaction_id,
                           status, disposition, policy_action, conformal_label,
                           predicted_role, impact_amount, uncertainty_score, priority_score,
                           evidence_summary, updated_at
                    FROM cases
                    ORDER BY updated_at DESC
                    LIMIT 150
                    """
                )
            cases_rows = cur.fetchall()
            for r in cases_rows:
                cases_by_tok.setdefault(str(r[1]), str(r[0]))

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

    # Gather real active holds, protected funds & honeypot sessions from the target bank(s)
    accounts_under_lien_set = set()
    held_tx_ids = set()
    funds_protected_inr = 0
    honeypot_sessions_count = 0
    honeypot_tokens = set()
    held_flow_rows: List[Dict[str, Any]] = []

    for bname in target_banks:
        try:
            with get_conn(bname) as b_conn:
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
                            tok = tokenize_account(bname, str(aid))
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
                        honeypot_tokens.add(tokenize_account(bname, str(haid)))
        except Exception:
            pass

    for tok, info in token_meta.items():
        if bank_scope and info.get("bank") != bank_scope:
            continue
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

    # Scope graph to connected components touching bank_scope (preserves downstream 2nd-hop shadow continuations)
    if bank_scope:
        scoped_tokens = set()
        for comp in nx.weakly_connected_components(G):
            if any(nodes_map[n]["bank"] == bank_scope for n in comp):
                scoped_tokens.update(comp)
        nodes_map = {k: v for k, v in nodes_map.items() if k in scoped_tokens}
        edges = [e for e in edges if e["source"] in scoped_tokens and e["target"] in scoped_tokens]
        timestamps = [e["epoch_ms"] for e in edges if e.get("epoch_ms", 0) > 0]

    # Sort edges chronologically so time slider replays ring growth smoothly
    edges.sort(key=lambda e: e["epoch_ms"])

    active_rings = 0
    for comp in nx.weakly_connected_components(G):
        if bank_scope and not any(n in nodes_map and nodes_map[n]["bank"] == bank_scope for n in comp):
            continue
        if len(comp) >= 2 and any(
            n in nodes_map and (nodes_map[n]["is_honeypot"] or nodes_map[n]["under_lien"] or nodes_map[n]["belief"] >= 0.35)
            for n in comp
        ):
            active_rings += 1

    min_ts = min(timestamps) if timestamps else 0
    max_ts = max(timestamps) if timestamps else 0

    undirected = G.to_undirected()
    decision_returned_cases: set[str] = set()
    try:
        with get_conn("CENTRAL") as c_conn2:
            with c_conn2.cursor() as dcur:
                dcur.execute("SELECT DISTINCT case_id FROM reports WHERE status = 'INVESTIGATOR_SUBMITTED'")
                decision_returned_cases = {str(x[0]) for x in dcur.fetchall()}
    except Exception:
        pass

    cases_list: List[Dict[str, Any]] = []
    for r in cases_rows:
        cid, stok, p_bank, trig_tx, cst, disp, pact, clab, prole, imp_amt, unc, prio, ev_raw, u_at = r
        ev = dict(ev_raw or {})
        acc_id = ev.get("sender_account_id") or token_meta.get(str(stok), {}).get("account_id")
        if stok in undirected:
            # Isolated subgraph up to 2 hops around the subject account for single/multi-case views
            comp_nodes = set(nx.single_source_shortest_path_length(undirected, stok, cutoff=2).keys())
        else:
            comp_nodes = {str(stok)}
        for e in edges:
            if e["transaction_id"] == trig_tx:
                comp_nodes.add(e["source"])
                comp_nodes.add(e["target"])
        cases_list.append(
            {
                "case_id": cid,
                "subject_token": str(stok),
                "account_id": acc_id,
                "primary_bank": str(p_bank or "SBI").upper(),
                "trigger_transaction_id": trig_tx,
                "status": cst,
                "disposition": disp,
                "policy_action": pact or "WATCH",
                "conformal_label": clab or "UNCERTAIN",
                "predicted_role": prole or "normal",
                "impact_amount": int(imp_amt or 0),
                "uncertainty_score": round(float(unc or 0.0), 4),
                "priority_score": round(float(prio or 0.0), 4),
                "updated_at": u_at.isoformat() if hasattr(u_at, "isoformat") else str(u_at),
                "subgraph_tokens": sorted(comp_nodes),
                "has_investigator_decision": str(cid) in decision_returned_cases,
            }
        )

    return {
        "bank_scope": bank_scope or "ALL",
        "kpis": {
            "active_rings": active_rings,
            "accounts_under_lien": len(accounts_under_lien_set),
            "funds_protected_inr": funds_protected_inr,
            "honeypot_sessions": honeypot_sessions_count,
            "pending_reviews": pending_reviews,
        },
        "cases": cases_list,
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

    # Resolve arbitrary transaction_id clicked in graph edges when it isn't cases.trigger_transaction_id
    if not subj_tok and trigger_tx:
        with get_conn("CENTRAL") as c_conn:
            with c_conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT sender_token, source_bank FROM cross_bank_edges WHERE transaction_id = %s
                    UNION ALL
                    SELECT sender_token, source_bank FROM shadow_edges WHERE transaction_id = %s
                    LIMIT 1
                    """,
                    (trigger_tx, trigger_tx),
                )
                erow = cur.fetchone()
                if erow:
                    subj_tok, p_bank = str(erow[0]), str(erow[1] or p_bank).upper()
                    acc_id = acc_id or token_meta.get(subj_tok, {}).get("account_id")
                    cur.execute(
                        """
                        SELECT case_id, subject_token, primary_bank, trigger_transaction_id,
                               status, disposition, model_confidence, uncertainty_score,
                               impact_amount, priority_score, conformal_label, policy_action,
                               predicted_role, evidence_summary, created_at
                        FROM cases WHERE subject_token = %s ORDER BY updated_at DESC LIMIT 1
                        """,
                        (subj_tok,),
                    )
                    case_row = cur.fetchone() or case_row
        if not acc_id:
            for btry in ((bank_hint.upper(),) if bank_hint else ("SBI", "AXIS", "IOB")):
                try:
                    with get_conn(btry) as b_conn:
                        with b_conn.cursor() as bcur:
                            bcur.execute(
                                "SELECT sender_account_id, sender_bank FROM transactions WHERE transaction_id = %s LIMIT 1",
                                (trigger_tx,),
                            )
                            tr = bcur.fetchone()
                            if tr:
                                acc_id, p_bank = str(tr[0]), str(tr[1] or btry).upper()
                                subj_tok = tokenize_account(p_bank, acc_id)
                                break
                except Exception:
                    pass

    if not acc_id and key in token_meta:
        acc_id = token_meta[key].get("account_id")
        p_bank = token_meta[key].get("bank", p_bank)
        subj_tok = key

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
                           model_version_hashes, shared_to_portal, shared_at, created_at,
                           (payload ? 'investigator_decision') AS has_inv_dec,
                           access_key_masked
                    FROM reports
                    WHERE case_id = %s AND report_id NOT LIKE 'DRFT_%%'
                    ORDER BY created_at DESC
                    LIMIT 10
                    """,
                    (case_row[0],),
                )
                for rid, rst, sid, skid, psha, mvh, shared, sh_at, cat, has_inv_dec, ak_masked in cur.fetchall():
                    reports.append(
                        {
                            "report_id": rid,
                            "status": rst,
                            "signature_id": sid,
                            "signing_key_id": skid,
                            "short_hash": (f"{psha[:4]}…{psha[-4:]}" if psha else None),
                            "access_key_masked": ak_masked,
                            "model_version_hashes": dict(mvh or {}),
                            "shared_to_portal": bool(shared),
                            "shared_at": sh_at.isoformat() if sh_at else None,
                            "created_at": cat.isoformat() if cat else None,
                            "decision_returned": bool(has_inv_dec or rst == "INVESTIGATOR_SUBMITTED"),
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
    from investigations.pdf_generator import render_forensic_pdf_bytes
    from security_v2.dossier_builder import (
        build_case_dossier_data,
        render_dossier_html,
        seal_report_payload,
    )
    from security_v2.ed25519_signer import sign_report

    if x_adsl_role is not None:
        assert_role_allowed(("bank-admin",), role=x_adsl_role, actor=x_adsl_actor, action="GENERATE_SIGNED_REPORT", resource_type="REPORT", resource_id=req.case_id or req.account_token or "NEW")

    lookup_key = req.case_id or req.transaction_id or req.account_token or req.account_id
    if not lookup_key:
        raise ValidationError("Provide case_id, transaction_id, account_token, or account_id")

    detail = get_ops_case_detail(lookup_key, bank_hint=req.bank)
    case_obj = detail.get("case")
    eff_tok = detail.get("subject_token") or tokenize_account(detail["bank"], detail.get("account_id") or lookup_key)
    eff_bank = detail["bank"]

    with get_conn("CENTRAL") as c_conn:
        eff_case_id = (case_obj or {}).get("case_id") or _next_sequential_case_id(c_conn)
        if not case_obj:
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
        report_id = _next_report_id_for_case(c_conn, eff_case_id)
    gen_ts = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()
    dossier_data = build_case_dossier_data(
        case_id=eff_case_id,
        subject_token=eff_tok,
        primary_bank=eff_bank,
        account_id=detail.get("account_id"),
        operator_notes=req.notes,
        version=1,
    )
    report_payload: Dict[str, Any] = {
        "generated_at": gen_ts,
        "operator_notes": req.notes,
        "subject_token": eff_tok,
        "primary_bank": eff_bank,
        "dossier_data": dossier_data,
    }
    report_struct: Dict[str, Any] = {
        "report_id": report_id,
        "version": 1,
        "case_id": eff_case_id,
        "status": "SIGNED",
        "report_payload": report_payload,
    }

    pdf_bytes = render_forensic_pdf_bytes(report_struct)
    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO reports (report_id, case_id, bank_scope, version, status, payload)
                VALUES (%s, %s, %s, 1, 'SIGNED', %s::jsonb)
                """,
                (report_id, eff_case_id, eff_bank, json.dumps(report_payload, default=str)),
            )
        c_conn.commit()

    sig = sign_report(
        report_id=report_id,
        case_id=eff_case_id,
        report_payload=report_payload,
        pdf_bytes=pdf_bytes,
        signer_actor=x_adsl_actor or get_current_actor("BANK_ADMIN"),
        signer_role=x_adsl_role or get_current_role("bank-admin"),
    )
    from security_v2.access_key_crypto import (
        encrypt_access_key_for_admin,
        generate_report_access_key,
        hash_access_key,
        mask_access_key,
    )

    access_key = generate_report_access_key()
    access_key_hash = hash_access_key(access_key)
    access_key_enc = encrypt_access_key_for_admin(access_key, report_id=report_id)
    access_key_masked = mask_access_key(access_key)

    integrity_sha = str(sig["payload_sha256"])
    short_hash = f"{integrity_sha[:4]}…{integrity_sha[-4:]}"
    html_dossier = render_dossier_html(dossier_data, short_hash=short_hash, sig_verified=True)
    sealed_envelope = seal_report_payload(
        {"report_payload": report_payload, "html_dossier": html_dossier},
        access_key,
        case_id=eff_case_id,
        bank_scope=eff_bank,
        version=1,
    )
    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            cur.execute(
                """
                UPDATE reports
                SET payload = %s::jsonb,
                    access_key_hash = %s,
                    access_key_encrypted = %s,
                    access_key_masked = %s
                WHERE report_id = %s
                """,
                (json.dumps(sealed_envelope), access_key_hash, access_key_enc, access_key_masked, report_id),
            )
            append_audit_log_with_conn(
                c_conn,
                actor=x_adsl_actor or get_current_actor("BANK_ADMIN"),
                actor_role=x_adsl_role or get_current_role("bank-admin"),
                action="REPORT_ACCESS_KEY_CREATED",
                resource_type="REPORT",
                resource_id=report_id,
                bank_scope=eff_bank,
                payload={"case_id": eff_case_id, "access_key_masked": access_key_masked},
            )
        c_conn.commit()

    return {
        "report_id": report_id,
        "case_id": eff_case_id,
        "status": "SIGNED",
        "report_payload": report_payload,
        "signature": sig,
        "access_key_masked": access_key_masked,
        "short_hash": short_hash,
    }


@ops_router.get("/reports")
def list_ops_generated_reports(
    bank: Optional[str] = Query(None),
    x_adsl_bank: Optional[str] = Header(None),
    limit: int = Query(80, ge=1, le=200),
):
    """Lists generated reports with masked access keys (never exposes plaintext or salted hashes)."""
    raw_bank = (bank or x_adsl_bank or "").strip().upper()
    bank_scope = raw_bank if raw_bank in ("SBI", "AXIS", "IOB") else ""
    where = ["r.report_id NOT LIKE 'DRFT_%%'"]
    params: list[Any] = []
    if bank_scope:
        where.append("r.bank_scope = %s")
        params.append(bank_scope)
    params.append(limit)

    items: List[Dict[str, Any]] = []
    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT r.report_id, r.case_id, r.bank_scope, r.status, r.signature_id,
                       r.signing_key_id, r.payload_sha256, r.shared_to_portal,
                       r.shared_at, r.created_at, r.access_key_masked,
                       (r.payload ? 'investigator_decision') AS has_inv_dec
                FROM reports r
                WHERE {' AND '.join(where)}
                ORDER BY r.created_at DESC
                LIMIT %s
                """,
                tuple(params),
            )
            for rid, cid, bscope, rst, sid, skid, psha, shared, sh_at, cat, ak_masked, has_inv_dec in cur.fetchall():
                items.append(
                    {
                        "report_id": rid,
                        "case_id": cid,
                        "bank_scope": bscope,
                        "status": rst,
                        "signature_id": sid,
                        "signing_key_id": skid,
                        "short_hash": (f"{psha[:4]}…{psha[-4:]}" if psha else None),
                        "access_key_masked": ak_masked,
                        "shared_to_portal": bool(shared),
                        "shared_at": sh_at.isoformat() if sh_at else None,
                        "created_at": cat.isoformat() if cat else None,
                        "decision_returned": bool(has_inv_dec or rst == "INVESTIGATOR_SUBMITTED"),
                    }
                )
    return {"count": len(items), "bank_scope": bank_scope or "ALL", "reports": items}


@ops_router.post("/reports/{report_id}/reveal-key")
def reveal_ops_report_key(
    report_id: str,
    req: OpsRevealKeyRequest,
    authorization: Optional[str] = Header(None),
    x_adsl_role: Optional[str] = Header(None),
    x_adsl_actor: Optional[str] = Header(None),
):
    """Requires Bank Admin password re-entry; decrypts AES-256-GCM key copy for 15s display."""
    from adsl_core.errors import AuthorizationError
    from security_v2.access_key_crypto import decrypt_access_key_for_admin
    from security_v2.auth_routes import verify_admin_password, verify_bearer_token

    if x_adsl_role is not None:
        assert_role_allowed(("bank-admin",), role=x_adsl_role, actor=x_adsl_actor, action="REVEAL_REPORT_KEY", resource_type="REPORT", resource_id=report_id)

    sess = verify_bearer_token(authorization)
    sess_user = sess.get("sub") if sess else None
    eff_actor = x_adsl_actor or (sess.get("actor") if sess else get_current_actor("BANK_ADMIN"))
    eff_role = x_adsl_role or (sess.get("role") if sess else get_current_role("bank-admin"))

    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            cur.execute(
                "SELECT case_id, bank_scope, access_key_encrypted, access_key_masked FROM reports WHERE report_id = %s",
                (report_id,),
            )
            row = cur.fetchone()
    if not row:
        raise NotFoundError(f"Report {report_id} not found")
    cid, bank_scope, ak_enc, ak_masked = row

    if not verify_admin_password(req.password, username=sess_user):
        with get_conn("CENTRAL") as c_conn:
            append_audit_log_with_conn(
                c_conn,
                actor=eff_actor,
                actor_role=eff_role,
                action="REPORT_KEY_REVEAL_DENIED",
                resource_type="REPORT",
                resource_id=report_id,
                bank_scope=bank_scope or "CONSORTIUM",
                payload={"case_id": cid, "reason": "invalid_password"},
            )
            c_conn.commit()
        raise AuthorizationError("Incorrect Bank Admin password — key reveal denied.")

    if not ak_enc:
        raise NotFoundError(f"No encrypted access key stored for report {report_id}")

    plain_key = decrypt_access_key_for_admin(ak_enc, report_id=report_id)
    with get_conn("CENTRAL") as c_conn:
        append_audit_log_with_conn(
            c_conn,
            actor=eff_actor,
            actor_role=eff_role,
            action="REPORT_KEY_REVEALED",
            resource_type="REPORT",
            resource_id=report_id,
            bank_scope=bank_scope or "CONSORTIUM",
            payload={"case_id": cid, "access_key_masked": ak_masked, "ttl_seconds": 15},
        )
        c_conn.commit()

    return {
        "report_id": report_id,
        "case_id": cid,
        "access_key": plain_key,
        "access_key_masked": ak_masked,
        "ttl_seconds": 15,
    }


@ops_router.post("/reports/{report_id}/verify-view")
def verify_and_view_ops_report(
    report_id: str,
    req: OpsVerifyViewRequest,
    x_adsl_role: Optional[str] = Header(None),
    x_adsl_actor: Optional[str] = Header(None),
):
    """Allows Bank Admin to unlock & preview a generated signed dossier using its random access key."""
    from adsl_core.errors import AuthorizationError
    from security_v2.access_key_crypto import normalize_access_key, verify_access_key
    from security_v2.dossier_builder import render_dossier_html, unseal_report_payload
    from security_v2.ed25519_signer import verify_report

    if x_adsl_role is not None:
        assert_role_allowed(("bank-admin",), role=x_adsl_role, actor=x_adsl_actor, action="VIEW_OPS_REPORT", resource_type="REPORT", resource_id=report_id)

    cand_key = req.access_key or req.hashcode or ""
    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            cur.execute(
                """
                SELECT report_id, case_id, bank_scope, status, payload, signature_id,
                       signing_key_id, payload_sha256, shared_to_portal, shared_at,
                       access_key_hash, access_key_masked
                FROM reports WHERE report_id = %s
                """,
                (report_id,),
            )
            row = cur.fetchone()
    if not row:
        raise NotFoundError(f"Report {report_id} not found")
    rid, cid, bank_scope, rst, stored_payload, sid, skid, psha, shared, sh_at, ak_hash, ak_masked = row
    if ak_hash and not verify_access_key(ak_hash, cand_key):
        raise AuthorizationError("Invalid report access key — cannot open signed dossier.")
    try:
        envelope = unseal_report_payload(stored_payload, normalize_access_key(cand_key) if ak_hash else cand_key)
    except ValueError as exc:
        raise AuthorizationError("Invalid report access key — cannot open signed dossier.") from exc

    inner_payload = envelope.get("report_payload") if isinstance(envelope, dict) and "report_payload" in envelope else envelope
    sig_ver = verify_report(report_id=rid, case_id=cid, report_payload=inner_payload)
    dossier_data = (inner_payload or {}).get("dossier_data") if isinstance(inner_payload, dict) else None
    inv_dec = envelope.get("investigator_decision") if isinstance(envelope, dict) else None
    short_hash = f"{psha[:4]}…{psha[-4:]}" if psha else ""
    html_dossier = envelope.get("html_dossier") if isinstance(envelope, dict) else None
    if dossier_data and (not html_dossier or inv_dec):
        html_dossier = render_dossier_html(dossier_data, short_hash=short_hash, sig_verified=bool(sig_ver.get("valid")), investigator_decision=inv_dec)

    return {
        "report_id": rid,
        "case_id": cid,
        "bank_scope": bank_scope,
        "status": rst,
        "signature_id": sid,
        "signing_key_id": skid,
        "short_hash": short_hash,
        "access_key_masked": ak_masked,
        "shared_to_portal": bool(shared),
        "shared_at": sh_at.isoformat() if sh_at else None,
        "signature_verification": sig_ver,
        "investigator_decision": inv_dec,
        "dossier_data": dossier_data,
        "html_dossier": html_dossier,
    }


@ops_router.get("/evidence-requests")
def list_ops_evidence_requests(bank: Optional[str] = Query(None), limit: int = Query(30, ge=1, le=100)):
    """Lists investigator evidence requests for Bank Admin response inside Ops Console."""
    from security_v2.evidence_workflow import list_evidence_requests
    reqs = list_evidence_requests(limit=limit)
    if bank and bank.strip().upper() in ("SBI", "AXIS", "IOB"):
        b = bank.strip().upper()
        reqs = [r for r in reqs if str(r.get("target_bank") or "").upper() == b]
    return {"count": len(reqs), "requests": reqs}


@ops_router.post("/reports/{report_id}/share")
def share_report_to_portal(
    report_id: str,
    req: OpsShareReportRequest,
    x_adsl_role: Optional[str] = Header(None),
    x_adsl_actor: Optional[str] = Header(None),
):
    """Publishes an Ed25519-signed sealed forensic report to the Evidence Portal (requires hashcode in portal)."""
    if x_adsl_role is not None:
        assert_role_allowed(("bank-admin",), role=x_adsl_role, actor=x_adsl_actor, action="SHARE_REPORT_TO_PORTAL", resource_type="REPORT", resource_id=report_id)

    eff_actor = req.shared_by or x_adsl_actor or get_current_actor("BANK_ADMIN")
    eff_role = x_adsl_role or get_current_role("bank-admin")

    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            cur.execute(
                "SELECT case_id, bank_scope, signature_id, payload_sha256, status, access_key_masked FROM reports WHERE report_id = %s",
                (report_id,),
            )
            r = cur.fetchone()
            if not r:
                raise NotFoundError(f"Report {report_id} not found")
            case_id, bank_scope, sig_id, psha, _status, ak_masked = r
            if not sig_id:
                raise ValidationError(f"Report {report_id} must be Ed25519-signed before sharing to the portal")

            cur.execute(
                """
                UPDATE reports
                SET status = CASE WHEN status = 'INVESTIGATOR_SUBMITTED' THEN 'INVESTIGATOR_SUBMITTED' ELSE 'SHARED' END,
                    shared_to_portal = TRUE,
                    shared_at = CURRENT_TIMESTAMP,
                    shared_by = %s
                WHERE report_id = %s
                RETURNING shared_at, status
                """,
                (eff_actor, report_id),
            )
            shared_at, out_status = cur.fetchone()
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
        "status": out_status,
        "shared_to_portal": True,
        "shared_by": eff_actor,
        "shared_at": shared_at.isoformat() if hasattr(shared_at, "isoformat") else str(shared_at),
        "signature_id": sig_id,
        "access_key_masked": ak_masked,
        "short_hash": f"{psha[:4]}…{psha[-4:]}" if psha else "",
    }
