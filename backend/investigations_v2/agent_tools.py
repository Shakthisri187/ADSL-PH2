"""
Strictly Read-Only Tool Registry for Phase 7 Investigator Agent.
Tools:
  1. query_ego_subgraph
  2. query_account_history
  3. query_safety_status (lien / honeypot / shadow status & transitions)
  4. run_scorer (dry-run read-only prediction: NEVER writes decisions or modifies state)
  5. retrieve_similar_cases (FAISS RAG over reviewed cases + typology docs + ring topology matching)

CRITICAL SAFETY INVARIANT:
The agent CANNOT modify lien, ledger, or shadow state.
Any attempt to execute a write tool or SQL write raises AuthorizationError (HTTP 403)
and logs a rejected violation in audit_log.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from adsl_core.audit import append_audit_log
from adsl_core.db import get_conn
from adsl_core.errors import AuthorizationError
from adsl_core.signing import tokenize_account
from coordinator_v2.bayesian_belief import GLOBAL_BELIEF_TRACKER
from coordinator_v2.ego_subgraph import extract_cross_bank_ego_subgraph
from coordinator_v2.orchestrator import PHASE5_COORDINATOR
from ml_banks.predictor import BANK_PREDICTORS
from safety_layer import CONTROL_SERVICE, get_transitions_for_transaction

from .rag_store import GLOBAL_RAG_INDEX
from .topology_matcher import GLOBAL_TOPOLOGY_MATCHER

READ_ONLY_TOOLS = frozenset(
    {
        "query_ego_subgraph",
        "query_account_history",
        "query_safety_status",
        "run_scorer",
        "retrieve_similar_cases",
    }
)

FORBIDDEN_WRITE_TOOLS = frozenset(
    {
        "place_lien",
        "release_lien",
        "release_to_receiver",
        "refund_to_sender",
        "set_account_lien_block",
        "withdraw_funds",
        "execute_double_entry_settlement",
        "place_safety_hold",
        "route_onward_to_shadow_ledger",
        "activate_honeypot_trap",
        "submit_transaction",
        "expire_due_holds",
        "modify_ledger",
        "modify_shadow_state",
        "execute_sql",
    }
)

_SQL_WRITE_RE = re.compile(r"\b(insert|update|delete|drop|alter|truncate|create|grant|revoke)\b", re.IGNORECASE)


def _reject_write_attempt(tool_name: str, reason: str) -> None:
    try:
        append_audit_log(
            actor="INVESTIGATOR_AGENT",
            action="AGENT_WRITE_REJECTED",
            resource_type="AGENT_TOOL",
            resource_id=tool_name,
            bank_scope="CONSORTIUM",
            payload={"blocked_reason": reason},
        )
    except Exception:
        pass
    raise AuthorizationError(f"Agent write operation rejected ({tool_name}): {reason}")


def tool_query_ego_subgraph(
    *,
    sender_token: str,
    receiver_token: str,
    hops: int = 3,
    tx_ts: Optional[datetime] = None,
) -> Dict[str, Any]:
    ref_ts = (tx_ts or datetime.now(timezone.utc).replace(tzinfo=None)).replace(microsecond=0)
    return extract_cross_bank_ego_subgraph(
        sender_token=sender_token,
        receiver_token=receiver_token,
        tx_ts=ref_ts,
        hops=max(2, min(3, int(hops))),
        max_edges=128,
    )


def tool_query_account_history(
    *,
    bank: str,
    account_id: str,
    limit: int = 20,
) -> Dict[str, Any]:
    b = bank.strip().upper()
    tok = tokenize_account(b, account_id)
    with get_conn(b) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT account_type, current_balance, held_balance,
                       COALESCE(watch_credited_balance, 0),
                       COALESCE(honeypot_illusory_balance, 0),
                       COALESCE(is_honeypot_trapped, FALSE),
                       COALESCE(account_lien_blocked, FALSE),
                       account_status, home_location, account_created_date
                FROM accounts WHERE account_id = %s
                """,
                (account_id,),
            )
            arow = cur.fetchone()
            cur.execute(
                """
                SELECT tx_count_total, tx_count_24h, fan_in_unique, fan_out_unique,
                       night_tx_ratio, cross_bank_ratio, avg_pass_through_seconds
                FROM account_behavior_profile WHERE account_id = %s
                """,
                (account_id,),
            )
            prow = cur.fetchone()
            cur.execute(
                """
                SELECT transaction_id, sender_account_id, sender_bank,
                       receiver_account_id, receiver_bank, amount,
                       COALESCE(channel, transaction_type), COALESCE(ts, transaction_timestamp),
                       lifecycle_state
                FROM transactions
                WHERE sender_account_id = %s OR receiver_account_id = %s
                ORDER BY COALESCE(ts, transaction_timestamp) DESC
                LIMIT %s
                """,
                (account_id, account_id, limit),
            )
            txns = [
                {
                    "transaction_id": r[0],
                    "direction": "OUTGOING" if r[1] == account_id else "INCOMING",
                    "sender_bank": r[2],
                    "receiver_bank": r[4],
                    "amount": int(r[5]),
                    "channel": r[6],
                    "timestamp": r[7].isoformat() if r[7] else None,
                    "lifecycle_state": r[8],
                }
                for r in cur.fetchall()
            ]
    belief = GLOBAL_BELIEF_TRACKER.get_belief(tok, bank_name=b)
    return {
        "bank": b,
        "account_token": tok,
        "account_summary": {
            "account_type": arow[0] if arow else None,
            "current_balance": int(arow[1]) if arow else 0,
            "held_balance": int(arow[2]) if arow else 0,
            "watch_credited_balance": int(arow[3]) if arow else 0,
            "honeypot_illusory_balance": int(arow[4]) if arow else 0,
            "is_honeypot_trapped": bool(arow[5]) if arow else False,
            "account_lien_blocked": bool(arow[6]) if arow else False,
            "account_status": arow[7] if arow else "UNKNOWN",
            "home_location": arow[8] if arow else None,
        },
        "behavior_profile": {
            "tx_count_total": int(prow[0]) if prow else 0,
            "tx_count_24h": int(prow[1]) if prow else 0,
            "fan_in_unique": int(prow[2]) if prow else 0,
            "fan_out_unique": int(prow[3]) if prow else 0,
            "night_tx_ratio": float(prow[4]) if prow else 0.0,
            "cross_bank_ratio": float(prow[5]) if prow else 0.0,
            "avg_pass_through_seconds": float(prow[6]) if prow else 0.0,
        },
        "bayesian_belief": belief,
        "recent_transactions": txns,
    }


def tool_query_safety_status(
    *,
    bank: str,
    account_id: str,
    transaction_id: Optional[str] = None,
) -> Dict[str, Any]:
    b = bank.strip().upper()
    tok = tokenize_account(b, account_id)
    balances = CONTROL_SERVICE.get_account_safety_balances(b, account_id)
    with get_conn(b) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT hold_id, transaction_id, amount, hold_type, status, suspense_account_id, expires_at
                FROM lien_holds
                WHERE account_id = %s OR receiver_account_id = %s OR transaction_id = %s
                ORDER BY created_at DESC LIMIT 20
                """,
                (account_id, account_id, transaction_id or ""),
            )
            liens = [
                {
                    "hold_id": r[0],
                    "transaction_id": r[1],
                    "amount": int(r[2]),
                    "hold_type": r[3],
                    "status": r[4],
                    "suspense_account_id": r[5],
                    "expires_at": r[6].isoformat() if r[6] else None,
                }
                for r in cur.fetchall()
            ]
            cur.execute(
                """
                SELECT shadow_entry_id, transaction_id, receiver_bank, amount, channel, created_at
                FROM shadow_ledger_entries
                WHERE sender_account_id = %s OR receiver_account_id = %s
                ORDER BY created_at DESC LIMIT 20
                """,
                (account_id, account_id),
            )
            shadow_entries = [
                {
                    "shadow_entry_id": r[0],
                    "transaction_id": r[1],
                    "receiver_bank": r[2],
                    "amount": int(r[3]),
                    "channel": r[4],
                    "created_at": r[5].isoformat() if r[5] else None,
                }
                for r in cur.fetchall()
            ]
    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            cur.execute(
                """
                SELECT shadow_edge_id, transaction_id, source_bank, destination_bank, amount, edge_kind, tx_timestamp
                FROM shadow_edges
                WHERE sender_token = %s OR receiver_token = %s
                ORDER BY tx_timestamp DESC LIMIT 25
                """,
                (tok, tok),
            )
            shadow_edges = [
                {
                    "shadow_edge_id": r[0],
                    "transaction_id": r[1],
                    "source_bank": r[2],
                    "destination_bank": r[3],
                    "amount": int(r[4]),
                    "edge_kind": r[5],
                    "tx_timestamp": r[6].isoformat() if r[6] else None,
                }
                for r in cur.fetchall()
            ]
    transitions = get_transitions_for_transaction(b, transaction_id) if transaction_id else []
    return {
        "safety_balances": balances,
        "lien_holds": liens,
        "shadow_ledger_entries": shadow_entries,
        "shadow_edges": shadow_edges,
        "safety_transitions": transitions,
    }


def tool_run_scorer(
    *,
    bank: str,
    account_id: str,
    counterpart_id: str,
    destination_bank: str,
    amount: int,
    channel: str = "UPI",
    tx_ts: Optional[datetime] = None,
    transaction_id: str = "DRYRUN_SCORER",
) -> Dict[str, Any]:
    """Read-only scorer evaluation (persist_decision=False -> zero DB mutations)."""
    b = bank.strip().upper()
    dbank = destination_bank.strip().upper()
    ref_ts = (tx_ts or datetime.now(timezone.utc).replace(tzinfo=None)).replace(microsecond=0)
    bank_res = BANK_PREDICTORS[b].predict_transaction(
        account_id=account_id,
        amount=int(amount),
        channel=channel,
        tx_ts=ref_ts,
        counterpart_id=counterpart_id,
        is_outgoing=True,
        is_cross_bank=(b != dbank),
    )
    coord_res = PHASE5_COORDINATOR.evaluate_transaction(
        transaction_id=transaction_id,
        sender_bank=b,
        sender_account_id=account_id,
        receiver_bank=dbank,
        receiver_account_id=counterpart_id,
        amount=int(amount),
        channel=channel,
        tx_ts=ref_ts,
        persist_decision=False,  # CRITICAL: Read-only agent NEVER writes coordinator/belief DB state!
    )
    return {"bank_prediction": bank_res, "coordinator_evaluation": coord_res}


def tool_retrieve_similar_cases(
    *,
    query_text: str,
    case_id: Optional[str] = None,
    ego_nodes: Optional[List[str]] = None,
    ego_edges: Optional[List[Dict[str, Any]]] = None,
    top_k: int = 5,
) -> Dict[str, Any]:
    rag_hits = GLOBAL_RAG_INDEX.retrieve(query_text, top_k=top_k, exclude_case_id=case_id, refresh_first=True)
    ring_matches = GLOBAL_TOPOLOGY_MATCHER.find_similar_rings(
        nodes=ego_nodes or [],
        edges=ego_edges or [],
        top_k=min(4, top_k),
        refresh_first=True,
    )
    return {"rag_matches": rag_hits, "topology_matches": ring_matches}


class AgentToolExecutor:
    """Enforces read-only tool allowlist and blocks all write/mutation attempts."""

    def execute_tool(self, tool_name: str, args: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        name = str(tool_name or "").strip()
        params = dict(args or {})

        if name in FORBIDDEN_WRITE_TOOLS or name not in READ_ONLY_TOOLS:
            _reject_write_attempt(name, "Tool is not in the investigator's read-only allowlist")

        # Deep parameter guard: reject any attempted SQL write payload passed inside string args
        for k, v in params.items():
            if isinstance(v, str) and _SQL_WRITE_RE.search(v):
                _reject_write_attempt(name, f"Write SQL keyword blocked in parameter '{k}'")

        if name == "query_ego_subgraph":
            return tool_query_ego_subgraph(**params)
        if name == "query_account_history":
            return tool_query_account_history(**params)
        if name == "query_safety_status":
            return tool_query_safety_status(**params)
        if name == "run_scorer":
            return tool_run_scorer(**params)
        return tool_retrieve_similar_cases(**params)


GLOBAL_TOOL_EXECUTOR = AgentToolExecutor()
