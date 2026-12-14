"""
Honeypot Trap Activation, Shadow Ledger Routing, Cross-Bank shadow_edges Logging,
and Multi-Bank Ring Graph Extension.

Safety guarantees:
- Real funds NEVER reach a suspicious trapped receiver (SUSPENSE holds the real amount).
- Receiver sees an illusory credited/pending balance (honeypot_illusory_balance).
- Every onward transfer the attacker attempts from a trapped account executes ONLY in
  shadow_ledger_entries + CENTRAL.shadow_edges (NEVER modifying real accounts.current_balance
  or accounts.held_balance in any bank database).
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import networkx as nx
import psycopg2

from adsl_core.db import get_conn
from adsl_core.signing import tokenize_account
from .transitions import record_safety_transition


def _push_shadow_edge_to_network_graph(
    *,
    transaction_id: str,
    sender_account_id: str,
    sender_bank: str,
    receiver_account_id: str,
    receiver_bank: str,
    amount: int,
    channel: str,
    tx_ts: datetime,
    edge_kind: str,
) -> None:
    """Extends in-memory GLOBAL_NETWORK_GRAPH with shadow hop telemetry safely."""
    try:
        from network_monitoring.graph_engine import GLOBAL_NETWORK_GRAPH

        GLOBAL_NETWORK_GRAPH.add_transaction_edge(
            {
                "transaction_id": transaction_id,
                "sender_account_id": sender_account_id,
                "sender_bank": sender_bank,
                "receiver_account_id": receiver_account_id,
                "receiver_bank": receiver_bank,
                "amount": int(amount),
                "transaction_type": channel,
                "transaction_timestamp": tx_ts,
                "device_ip": "SHADOW_TELEMETRY",
                "location": f"HONEYPOT_{edge_kind}",
                "recipient_is_new": True,
                "transaction_status": "HONEYPOT",
            }
        )
    except Exception:
        # Graph engine enrichment must never block atomic safety DB persistence
        pass


def activate_honeypot_trap(
    *,
    scur: psycopg2.extensions.cursor,
    rcur: psycopg2.extensions.cursor,
    ccur: psycopg2.extensions.cursor,
    transaction_id: str,
    hold_id: str,
    sender_bank: str,
    sender_account_id: str,
    receiver_bank: str,
    receiver_account_id: str,
    amount: int,
    channel: str,
    tx_ts: datetime,
    expires_at: datetime,
    actor: str = "CONTROL_SERVICE",
) -> str:
    """
    Activates a honeypot trap on receiver_account_id while keeping real sender funds in SUSPENSE:
    - Real receiver current_balance is UNTOUCHED.
    - Receiver receives honeypot_illusory_balance += amount and is_honeypot_trapped = TRUE.
    - Records honeypot_sessions row + initial CENTRAL.shadow_edges row + ring graph edge.
    """
    session_id = f"HP_{uuid.uuid4().hex[:12].upper()}"
    sender_tok = tokenize_account(sender_bank, sender_account_id)
    receiver_tok = tokenize_account(receiver_bank, receiver_account_id)

    scur.execute(
        """
        INSERT INTO honeypot_sessions (
            session_id, transaction_id, account_id, bank_name,
            target_account_id, target_bank, counterpart_token,
            diverted_amount, illusory_balance, status, expires_at, telemetry, created_at
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, 'HELD_SHADOW', %s, %s::jsonb, %s)
        """,
        (
            session_id,
            transaction_id,
            sender_account_id,
            sender_bank.upper(),
            receiver_account_id,
            receiver_bank.upper(),
            receiver_tok,
            int(amount),
            int(amount),
            expires_at,
            json.dumps({"destination_bank": receiver_bank.upper(), "channel": channel, "hold_id": hold_id}),
            tx_ts,
        ),
    )

    rcur.execute(
        """
        UPDATE accounts
        SET honeypot_illusory_balance = honeypot_illusory_balance + %s,
            is_honeypot_trapped = TRUE,
            updated_at = CURRENT_TIMESTAMP
        WHERE account_id = %s
        """,
        (int(amount), receiver_account_id),
    )

    ccur.execute(
        """
        INSERT INTO shadow_edges (
            shadow_edge_id, transaction_id, honeypot_session_id,
            sender_token, receiver_token, source_bank, destination_bank,
            amount, channel, tx_timestamp, edge_kind, parent_transaction_id, is_cross_bank, metadata
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'DIVERTED_HOP', %s, %s, %s::jsonb)
        """,
        (
            f"SHAD_{uuid.uuid4().hex[:12].upper()}",
            transaction_id,
            session_id,
            sender_tok,
            receiver_tok,
            sender_bank.upper(),
            receiver_bank.upper(),
            int(amount),
            channel.upper(),
            tx_ts,
            transaction_id,
            sender_bank.upper() != receiver_bank.upper(),
            json.dumps({"lifecycle_state": "HELD_SHADOW", "hold_id": hold_id}),
        ),
    )

    _push_shadow_edge_to_network_graph(
        transaction_id=transaction_id,
        sender_account_id=sender_account_id,
        sender_bank=sender_bank.upper(),
        receiver_account_id=receiver_account_id,
        receiver_bank=receiver_bank.upper(),
        amount=int(amount),
        channel=channel.upper(),
        tx_ts=tx_ts,
        edge_kind="DIVERTED_HOP",
    )

    record_safety_transition(
        scur,
        transaction_id=transaction_id,
        bank_name=sender_bank.upper(),
        safety_mode="HONEYPOT",
        from_state="SCORING",
        to_state="HELD_SHADOW",
        actor=actor,
        reason="Suspicious flow diverted to suspense & receiver trapped in illusory shadow view",
        amount=int(amount),
        hold_id=hold_id,
        honeypot_session_id=session_id,
        metadata={"target_bank": receiver_bank.upper(), "target_token": receiver_tok},
        ts=tx_ts,
        central_cur=ccur,
    )
    return session_id


def route_onward_to_shadow_ledger(
    *,
    sender_bank: str,
    sender_account_id: str,
    receiver_bank: str,
    receiver_account_id: str,
    amount: int,
    channel: str,
    transaction_id: Optional[str] = None,
    tx_ts: Optional[datetime] = None,
    propagate_trap_to_receiver: bool = True,
    actor: str = "HONEYPOT_TRAP_ROUTER",
) -> Dict[str, Any]:
    """
    Routes any onward transfer attempt from a trapped honeypot account strictly into the SHADOW LEDGER:
    - Real accounts.current_balance and accounts.held_balance in ALL banks remain 100% UNCHANGED.
    - Updates honeypot_illusory_balance purely for attacker observation.
    - Propagates is_honeypot_trapped to downstream shadow receiver (if propagate_trap_to_receiver=True)
      so full multi-bank mule rings are captured in CENTRAL.shadow_edges + GLOBAL_NETWORK_GRAPH.
    """
    s_bank = sender_bank.strip().upper()
    r_bank = receiver_bank.strip().upper()
    tx_id = transaction_id or f"SHADTX_{uuid.uuid4().hex[:12].upper()}"
    ref_ts = (tx_ts or datetime.now(timezone.utc).replace(tzinfo=None)).replace(microsecond=0)
    sender_tok = tokenize_account(s_bank, sender_account_id)
    receiver_tok = tokenize_account(r_bank, receiver_account_id)

    with get_conn(s_bank) as s_conn, get_conn("CENTRAL") as c_conn:
        with s_conn.cursor() as scur:
            scur.execute(
                """
                SELECT current_balance, held_balance, honeypot_illusory_balance, is_honeypot_trapped
                FROM accounts
                WHERE account_id = %s
                FOR UPDATE
                """,
                (sender_account_id,),
            )
            row = scur.fetchone()
            if not row:
                raise ValueError(f"Sender {sender_account_id} not found in {s_bank}")
            real_bal, held_bal, ill_before, is_trapped = int(row[0]), int(row[1]), int(row[2]), bool(row[3])
            if not is_trapped:
                raise ValueError(f"Account {sender_account_id} is not trapped in honeypot")

            sim_after = max(0, ill_before - int(amount))
            scur.execute(
                """
                UPDATE accounts
                SET honeypot_illusory_balance = %s, updated_at = CURRENT_TIMESTAMP
                WHERE account_id = %s
                """,
                (sim_after, sender_account_id),
            )

            # Attach to most recent active honeypot session targeting this trapped account if present
            scur.execute(
                """
                SELECT session_id, transaction_id
                FROM honeypot_sessions
                WHERE status = 'HELD_SHADOW' AND (target_account_id = %s OR account_id = %s)
                ORDER BY created_at DESC LIMIT 1
                """,
                (sender_account_id, sender_account_id),
            )
            sess_row = scur.fetchone()
            hp_session_id = sess_row[0] if sess_row else f"HP_TRAP_{sender_account_id}"
            parent_tx_id = sess_row[1] if sess_row else None

            shadow_entry_id = f"SHADL_{uuid.uuid4().hex[:12].upper()}"
            scur.execute(
                """
                INSERT INTO shadow_ledger_entries (
                    shadow_entry_id, honeypot_session_id, transaction_id,
                    sender_account_id, sender_bank, receiver_account_id, receiver_bank,
                    amount, channel, simulated_sender_balance_after, metadata, created_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s)
                """,
                (
                    shadow_entry_id,
                    hp_session_id,
                    tx_id,
                    sender_account_id,
                    s_bank,
                    receiver_account_id,
                    r_bank,
                    int(amount),
                    channel.upper(),
                    sim_after,
                    json.dumps({"real_balance_untouched": real_bal, "parent_transaction_id": parent_tx_id}),
                    ref_ts,
                ),
            )

        with c_conn.cursor() as ccur:
            if not parent_tx_id:
                ccur.execute(
                    """
                    SELECT honeypot_session_id, transaction_id
                    FROM shadow_edges
                    WHERE receiver_token = %s
                    ORDER BY tx_timestamp DESC LIMIT 1
                    """,
                    (sender_tok,),
                )
                par = ccur.fetchone()
                if par:
                    hp_session_id, parent_tx_id = par[0], par[1]

            shadow_edge_id = f"SHAD_{uuid.uuid4().hex[:12].upper()}"
            ccur.execute(
                """
                INSERT INTO shadow_edges (
                    shadow_edge_id, transaction_id, honeypot_session_id,
                    sender_token, receiver_token, source_bank, destination_bank,
                    amount, channel, tx_timestamp, edge_kind, parent_transaction_id, is_cross_bank, metadata
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'SHADOW_ONWARD', %s, %s, %s::jsonb)
                """,
                (
                    shadow_edge_id,
                    tx_id,
                    hp_session_id,
                    sender_tok,
                    receiver_tok,
                    s_bank,
                    r_bank,
                    int(amount),
                    channel.upper(),
                    ref_ts,
                    parent_tx_id,
                    s_bank != r_bank,
                    json.dumps({"shadow_entry_id": shadow_entry_id, "routed_to": "SHADOW_LEDGER"}),
                ),
            )
            with s_conn.cursor() as tcur:
                record_safety_transition(
                    tcur,
                    transaction_id=tx_id,
                    bank_name=s_bank,
                    safety_mode="HONEYPOT",
                    from_state="HELD_SHADOW",
                    to_state="SHADOW_ROUTED",
                    actor=actor,
                    reason="Attacker onward attempt routed exclusively to shadow ledger",
                    amount=int(amount),
                    honeypot_session_id=hp_session_id,
                    metadata={"shadow_edge_id": shadow_edge_id, "destination_bank": r_bank},
                    ts=ref_ts,
                    central_cur=ccur,
                )

        if propagate_trap_to_receiver and receiver_account_id != sender_account_id:
            with get_conn(r_bank) as r_conn:
                with r_conn.cursor() as rcur:
                    rcur.execute(
                        """
                        UPDATE accounts
                        SET honeypot_illusory_balance = honeypot_illusory_balance + %s,
                            is_honeypot_trapped = TRUE,
                            updated_at = CURRENT_TIMESTAMP
                        WHERE account_id = %s
                        """,
                        (int(amount), receiver_account_id),
                    )
                r_conn.commit()

        s_conn.commit()
        c_conn.commit()

    _push_shadow_edge_to_network_graph(
        transaction_id=tx_id,
        sender_account_id=sender_account_id,
        sender_bank=s_bank,
        receiver_account_id=receiver_account_id,
        receiver_bank=r_bank,
        amount=int(amount),
        channel=channel.upper(),
        tx_ts=ref_ts,
        edge_kind="SHADOW_ONWARD",
    )

    return {
        "transaction_id": tx_id,
        "shadow_entry_id": shadow_entry_id,
        "shadow_edge_id": shadow_edge_id,
        "honeypot_session_id": hp_session_id,
        "lifecycle_state": "SHADOW_ROUTED",
        "real_sender_balance": real_bal,
        "real_sender_held": held_bal,
        "illusory_balance_after": sim_after,
        "receiver_credited": False,
        "tx_timestamp": ref_ts.isoformat(),
    }


def get_extended_ring_graph(
    *,
    account_token: Optional[str] = None,
    limit: int = 250,
) -> Dict[str, Any]:
    """
    Constructs a combined cross-bank graph uniting real cross_bank_edges and honeypot shadow_edges
    to expose onward laundering trails and circular ring structures across SBI, AXIS, and IOB.
    """
    g = nx.DiGraph()
    edges: List[Dict[str, Any]] = []

    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            cur.execute(
                """
                SELECT transaction_id, honeypot_session_id, sender_token, receiver_token,
                       source_bank, destination_bank, amount, channel, tx_timestamp,
                       edge_kind, parent_transaction_id, is_cross_bank
                FROM shadow_edges
                ORDER BY tx_timestamp DESC
                LIMIT %s
                """,
                (limit,),
            )
            shadow_rows = cur.fetchall()

            cur.execute(
                """
                SELECT transaction_id, sender_token, receiver_token,
                       source_bank, destination_bank, amount, channel, tx_timestamp, lifecycle_state
                FROM cross_bank_edges
                ORDER BY tx_timestamp DESC
                LIMIT %s
                """,
                (limit,),
            )
            real_rows = cur.fetchall()

    for r in shadow_rows:
        u, v = r[2], r[3]
        g.add_node(u, bank=r[4])
        g.add_node(v, bank=r[5])
        g.add_edge(u, v, transaction_id=r[0], is_shadow=True, edge_kind=r[9], amount=int(r[6]), banks=f"{r[4]}->{r[5]}")
        edges.append(
            {
                "transaction_id": r[0],
                "honeypot_session_id": r[1],
                "sender_token": u,
                "receiver_token": v,
                "source_bank": r[4],
                "destination_bank": r[5],
                "amount": int(r[6]),
                "channel": r[7],
                "tx_timestamp": r[8].isoformat() if r[8] else None,
                "edge_kind": r[9],
                "parent_transaction_id": r[10],
                "is_cross_bank": bool(r[11]),
                "is_shadow": True,
            }
        )

    for r in real_rows:
        u, v = r[1], r[2]
        g.add_node(u, bank=r[3])
        g.add_node(v, bank=r[4])
        if not g.has_edge(u, v):
            g.add_edge(u, v, transaction_id=r[0], is_shadow=False, edge_kind=r[8], amount=int(r[5]), banks=f"{r[3]}->{r[4]}")

    if account_token and g.has_node(account_token):
        # Extract ego neighborhood + connected ring
        und = g.to_undirected()
        comp = nx.node_connected_component(und, account_token)
        sub = g.subgraph(comp)
    else:
        sub = g

    rings: List[List[str]] = []
    for cyc in nx.simple_cycles(sub):
        if len(cyc) >= 2:
            rings.append(cyc)
            if len(rings) >= 20:
                break

    shadow_only_edges = [e for e in edges if (not account_token or e["sender_token"] == account_token or e["receiver_token"] == account_token)]
    return {
        "nodes": [{"token": n, "bank": sub.nodes[n].get("bank")} for n in sub.nodes()],
        "shadow_edges": shadow_only_edges,
        "rings": rings,
        "has_ring": len(rings) > 0,
        "total_nodes": sub.number_of_nodes(),
        "total_edges": sub.number_of_edges(),
    }
