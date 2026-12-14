"""
Controlled Read-Only Evidence Retrieval Tools for ADSL Phase II.
- Queries PostgreSQL (sbi_db, axis_db, iob_db) via direct psycopg2.
- Queries SQLite coordinator.db (rl_graph_decisions, monitoring_cases, coordinator_decisions).
- Reuses existing XGBoost, GATv2, Novelty/EdgeGAE, NetworkX graph, Fund Provenance, and Lien Layer outputs.
- Strictly masks PII before passing evidence to any external LLM.
"""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from simulator.db_connection import BANK_NAMES, get_bank_connection

COORD_DB_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "coordinator", "coordinator.db")
)


def resolve_bank(account_id: str, bank: Optional[str] = None) -> str:
    if bank and bank.upper() in BANK_NAMES:
        return bank.upper()
    upper_id = (account_id or "").upper()
    for b in BANK_NAMES:
        if upper_id.startswith(f"{b}-") or upper_id.startswith(b):
            return b
    for b in BANK_NAMES:
        try:
            conn = get_bank_connection(b)
            with conn.cursor() as cur:
                cur.execute("SELECT 1 FROM accounts WHERE account_id = %s LIMIT 1", (account_id,))
                found = cur.fetchone() is not None
            conn.close()
            if found:
                return b
        except Exception:
            continue
    return "SBI"


def mask_account_id(account_id: str) -> str:
    """Masks account ID to privacy-preserving format e.g. SBI-***076."""
    if not account_id:
        return "UNKNOWN-***"
    parts = account_id.split("-", 1)
    if len(parts) == 2 and len(parts[1]) >= 3:
        return f"{parts[0]}-***{parts[1][-3:]}"
    if len(account_id) >= 4:
        return f"***{account_id[-3:]}"
    return f"{account_id}-***"


def _device_channel(device_ip: Optional[str]) -> str:
    if not device_ip:
        return "Unknown"
    return device_ip.split(":", 1)[0].strip() or "Unknown"


def fetch_account_and_profile(account_id: str, bank: str) -> Dict[str, Any]:
    """Fetches account metadata, KYC profile, and stored behavioural risk profile."""
    conn = get_bank_connection(bank)
    account: Dict[str, Any] = {
        "account_id": account_id,
        "masked_account_id": mask_account_id(account_id),
        "bank": bank,
        "exists": False,
    }
    profile: Dict[str, Any] = {}
    risk_profile: Dict[str, Any] = {
        "risk_score": 0.0,
        "risk_level": "LOW",
        "risk_factors": [],
        "baseline_metrics": {},
        "recalculation_count": 0,
        "last_trigger_reason": "UNKNOWN",
    }
    novelty_record: Optional[Dict[str, Any]] = None
    gnn_stored: Optional[Dict[str, Any]] = None

    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT account_id, account_number, customer_name, account_type,
                       current_balance, account_created_date, home_location,
                       account_status, account_classification, business_category,
                       expected_tx_range, tx_frequency_pattern
                FROM accounts
                WHERE account_id = %s
                """,
                (account_id,),
            )
            row = cur.fetchone()
            if row:
                account.update(
                    {
                        "exists": True,
                        "account_number_masked": f"****{str(row[1])[-4:]}" if row[1] else "****",
                        "customer_name": row[2],
                        "account_type": row[3],
                        "current_balance": int(row[4] or 0),
                        "account_created_date": str(row[5]) if row[5] else None,
                        "home_location": row[6],
                        "account_status": row[7],
                        "account_classification": row[8],
                        "business_category": row[9],
                        "expected_tx_range": row[10],
                        "tx_frequency_pattern": row[11],
                    }
                )

            cur.execute(
                """
                SELECT occupation, expected_monthly_volume, typical_transaction_amount,
                       expected_daily_tx_count, typical_hours_start, typical_hours_end, income_bracket
                FROM personal_profiles WHERE account_id = %s
                """,
                (account_id,),
            )
            prow = cur.fetchone()
            if prow:
                profile = {
                    "profile_kind": "PERSONAL",
                    "occupation": prow[0],
                    "expected_monthly_volume": int(prow[1] or 0),
                    "typical_transaction_amount": int(prow[2] or 0),
                    "expected_daily_tx_count": int(prow[3] or 0),
                    "typical_hours_start": int(prow[4] or 8),
                    "typical_hours_end": int(prow[5] or 22),
                    "income_bracket": prow[6],
                }
            else:
                cur.execute(
                    """
                    SELECT business_name, business_category, registration_date,
                           expected_monthly_turnover, avg_transaction_amount, expected_tx_count,
                           operating_hours_start, operating_hours_end, avg_monthly_credit, avg_monthly_debit
                    FROM business_profiles WHERE account_id = %s
                    """,
                    (account_id,),
                )
                brow = cur.fetchone()
                if brow:
                    profile = {
                        "profile_kind": "BUSINESS",
                        "business_category": brow[1],
                        "registration_date": str(brow[2]) if brow[2] else None,
                        "expected_monthly_turnover": int(brow[3] or 0),
                        "avg_transaction_amount": int(brow[4] or 0),
                        "expected_tx_count": int(brow[5] or 0),
                        "operating_hours_start": int(brow[6] or 9),
                        "operating_hours_end": int(brow[7] or 20),
                        "avg_monthly_credit": int(brow[8] or 0),
                        "avg_monthly_debit": int(brow[9] or 0),
                    }

            cur.execute(
                """
                SELECT risk_score, risk_level, risk_factors, baseline_metrics,
                       recalculation_count, last_trigger_reason, last_updated
                FROM account_risk_profiles WHERE account_id = %s
                """,
                (account_id,),
            )
            rrow = cur.fetchone()
            if rrow:
                risk_profile = {
                    "risk_score": float(rrow[0] or 0.0),
                    "risk_level": rrow[1] or "LOW",
                    "risk_factors": list(rrow[2] or []),
                    "baseline_metrics": dict(rrow[3] or {}),
                    "recalculation_count": int(rrow[4] or 0),
                    "last_trigger_reason": rrow[5] or "STORED_PROFILE",
                    "last_updated": rrow[6].isoformat() if rrow[6] else None,
                }

            cur.execute(
                """
                SELECT assessment_id, novelty_score, raw_anomaly_score, risk_level,
                       is_anomalous, model_version, top_contributing_features, reasons, trigger_transaction_id
                FROM novelty_account_assessments
                WHERE account_id = %s
                ORDER BY updated_at DESC, id DESC LIMIT 1
                """,
                (account_id,),
            )
            nrow = cur.fetchone()
            if nrow:
                novelty_record = {
                    "assessment_id": nrow[0],
                    "novelty_score": float(nrow[1] or 0.0),
                    "raw_anomaly_score": float(nrow[2] or 0.0),
                    "risk_level": nrow[3],
                    "is_anomalous": bool(nrow[4]),
                    "model_version": nrow[5],
                    "top_contributing_features": list(nrow[6] or []),
                    "reasons": list(nrow[7] or []),
                    "trigger_transaction_id": nrow[8],
                }

            cur.execute(
                """
                SELECT assessment_id, classification, mule_probability, suspicious_probability,
                       normal_probability, gnn_risk_score, risk_level, network_pattern,
                       connected_account_count, confidence, explanation, model_version
                FROM gnn_account_assessments
                WHERE account_id = %s
                ORDER BY created_at DESC, id DESC LIMIT 1
                """,
                (account_id,),
            )
            grow = cur.fetchone()
            if grow:
                gnn_stored = {
                    "assessment_id": grow[0],
                    "classification": grow[1],
                    "mule_probability": float(grow[2] or 0.0),
                    "suspicious_probability": float(grow[3] or 0.0),
                    "normal_probability": float(grow[4] or 0.0),
                    "gnn_risk_score": float(grow[5] or 0.0),
                    "risk_level": grow[6],
                    "network_pattern": grow[7],
                    "connected_account_count": int(grow[8] or 0),
                    "confidence": float(grow[9] or 0.0),
                    "explanation": list(grow[10] or []),
                    "model_version": grow[11],
                }
    finally:
        conn.close()

    return {
        "account": account,
        "profile": profile,
        "stored_risk_profile": risk_profile,
        "novelty_assessment": novelty_record,
        "gnn_stored_assessment": gnn_stored,
    }


def fetch_transaction_evidence(
    account_id: str,
    bank: str,
    trigger_tx_id: Optional[str] = None,
    limit: int = 40,
) -> Dict[str, Any]:
    """Retrieves recent ledger transactions, XGBoost assessments, and 8-component risk assessments."""
    conn = get_bank_connection(bank)
    txns: List[Dict[str, Any]] = []
    xgb_assessments: List[Dict[str, Any]] = []
    behav_risk_rows: List[Dict[str, Any]] = []

    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT transaction_id, sender_account_id, sender_bank,
                       receiver_account_id, receiver_bank, amount,
                       transaction_timestamp, transaction_type, device_ip,
                       location, recipient_is_new, transaction_status,
                       COALESCE(honeypot_status, 'NOT_TRANSFERRED'),
                       COALESCE(lien_status, 'NO_LIEN'), simulation_source
                FROM transactions
                WHERE sender_account_id = %s OR receiver_account_id = %s
                ORDER BY transaction_timestamp DESC
                LIMIT %s
                """,
                (account_id, account_id, limit),
            )
            for r in cur.fetchall():
                txns.append(
                    {
                        "transaction_id": r[0],
                        "direction": "OUTGOING" if r[1] == account_id else "INCOMING",
                        "sender_account_id": r[1],
                        "sender_masked": mask_account_id(r[1]),
                        "sender_bank": r[2],
                        "receiver_account_id": r[3],
                        "receiver_masked": mask_account_id(r[3]),
                        "receiver_bank": r[4],
                        "amount": int(r[5] or 0),
                        "timestamp": r[6].isoformat() if r[6] else None,
                        "transaction_type": r[7],
                        "device_channel": _device_channel(r[8]),
                        "location": r[9],
                        "recipient_is_new": bool(r[10]),
                        "transaction_status": r[11],
                        "honeypot_status": r[12],
                        "lien_status": r[13],
                        "simulation_source": r[14],
                    }
                )

            cur.execute(
                """
                SELECT assessment_id, transaction_id, sender_account_id, receiver_account_id,
                       sender_bank, receiver_bank, amount, sender_risk_score, receiver_risk_score,
                       xgboost_risk_score, combined_risk_score, network_risk, risk_level,
                       prediction_probability, top_risk_factors, risk_reasons, decision_status,
                       final_decision, transaction_status, flagged, model_version, created_at
                FROM transaction_risk_assessments
                WHERE sender_account_id = %s OR receiver_account_id = %s
                   OR (%s IS NOT NULL AND transaction_id = %s)
                ORDER BY created_at DESC, id DESC
                LIMIT 20
                """,
                (account_id, account_id, trigger_tx_id, trigger_tx_id),
            )
            for r in cur.fetchall():
                xgb_assessments.append(
                    {
                        "assessment_id": r[0],
                        "transaction_id": r[1],
                        "sender_masked": mask_account_id(r[2]),
                        "receiver_masked": mask_account_id(r[3]),
                        "sender_bank": r[4],
                        "receiver_bank": r[5],
                        "amount": int(r[6] or 0),
                        "sender_risk_score": float(r[7] or 0.0),
                        "receiver_risk_score": float(r[8] or 0.0),
                        "xgboost_risk_score": float(r[9] or 0.0),
                        "combined_risk_score": float(r[10] or 0.0),
                        "network_risk": float(r[11] or 0.0),
                        "risk_level": r[12],
                        "prediction_probability": float(r[13] or 0.0),
                        "top_risk_factors": list(r[14] or []),
                        "risk_reasons": list(r[15] or []),
                        "decision_status": r[16],
                        "final_decision": r[17],
                        "transaction_status": r[18],
                        "flagged": bool(r[19]),
                        "model_version": r[20],
                        "created_at": r[21].isoformat() if r[21] else None,
                    }
                )

            cur.execute(
                """
                SELECT assessment_id, transaction_id, role, amount, transaction_type,
                       assessment_timestamp, amount_risk, velocity_risk, behaviour_deviation_risk,
                       device_risk, location_risk, counterparty_risk, timing_risk,
                       network_pattern_risk, final_risk_score, risk_level, risk_reasons
                FROM risk_assessments
                WHERE account_id = %s
                ORDER BY assessment_timestamp DESC, id DESC
                LIMIT 15
                """,
                (account_id,),
            )
            for r in cur.fetchall():
                behav_risk_rows.append(
                    {
                        "assessment_id": r[0],
                        "transaction_id": r[1],
                        "role": r[2],
                        "amount": int(r[3] or 0),
                        "transaction_type": r[4],
                        "timestamp": r[5].isoformat() if r[5] else None,
                        "components": {
                            "amount_risk": float(r[6] or 0.0),
                            "velocity_risk": float(r[7] or 0.0),
                            "behaviour_deviation_risk": float(r[8] or 0.0),
                            "device_risk": float(r[9] or 0.0),
                            "location_risk": float(r[10] or 0.0),
                            "counterparty_risk": float(r[11] or 0.0),
                            "timing_risk": float(r[12] or 0.0),
                            "network_pattern_risk": float(r[13] or 0.0),
                        },
                        "final_risk_score": float(r[14] or 0.0),
                        "risk_level": r[15],
                        "risk_reasons": list(r[16] or []),
                    }
                )
    finally:
        conn.close()

    incoming = [t for t in txns if t["direction"] == "INCOMING"]
    outgoing = [t for t in txns if t["direction"] == "OUTGOING"]
    total_in = sum(t["amount"] for t in incoming)
    total_out = sum(t["amount"] for t in outgoing)
    cross_bank_cnt = sum(1 for t in txns if t["sender_bank"] != t["receiver_bank"])
    new_recip_cnt = sum(1 for t in outgoing if t["recipient_is_new"])
    flagged_cnt = sum(1 for t in txns if t["transaction_status"] in ("HONEYPOT", "RESTRICTED", "FROZEN", "LIEN_APPLIED", "MONITORING"))

    stats = {
        "total_recent_transactions": len(txns),
        "incoming_count": len(incoming),
        "outgoing_count": len(outgoing),
        "total_incoming_amount": total_in,
        "total_outgoing_amount": total_out,
        "pass_through_ratio": round(min(total_out / total_in, 2.0), 3) if total_in > 0 else 0.0,
        "cross_bank_count": cross_bank_cnt,
        "new_recipient_outgoing_count": new_recip_cnt,
        "flagged_or_monitored_tx_count": flagged_cnt,
        "unique_channels": sorted({t["device_channel"] for t in txns}),
        "unique_locations": sorted({t["location"] for t in txns if t.get("location")}),
        "max_xgboost_score": max((x["xgboost_risk_score"] for x in xgb_assessments), default=0.0),
        "max_combined_score": max((x["combined_risk_score"] for x in xgb_assessments), default=0.0),
    }

    return {
        "transactions": txns,
        "stats": stats,
        "xgboost_assessments": xgb_assessments,
        "risk_assessments": behav_risk_rows,
    }


def fetch_behaviour_history(account_id: str, bank: str, limit: int = 30) -> Dict[str, Any]:
    """Retrieves daily behavioural aggregates from behaviour_history."""
    conn = get_bank_connection(bank)
    rows: List[Dict[str, Any]] = []
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT behaviour_date, transaction_count, sent_transaction_count, received_transaction_count,
                       total_amount_sent, total_amount_received, avg_transaction_amount,
                       unique_recipients, unique_senders, new_recipients_count,
                       transactions_1h, transactions_6h, transactions_24h,
                       avg_transaction_interval_seconds, min_transaction_interval_seconds,
                       night_transaction_count, unique_device_count, device_change_count,
                       primary_device, unique_location_count, location_change_count,
                       fan_in, fan_out, forwarded_amount, same_day_forward_count,
                       short_dwell_count, amount_split_count, cross_bank_transaction_count,
                       opening_balance, closing_balance
                FROM behaviour_history
                WHERE account_id = %s
                ORDER BY behaviour_date DESC
                LIMIT %s
                """,
                (account_id, limit),
            )
            for r in cur.fetchall():
                rows.append(
                    {
                        "date": str(r[0]),
                        "transaction_count": int(r[1] or 0),
                        "sent_count": int(r[2] or 0),
                        "received_count": int(r[3] or 0),
                        "total_amount_sent": int(r[4] or 0),
                        "total_amount_received": int(r[5] or 0),
                        "avg_transaction_amount": int(r[6] or 0),
                        "unique_recipients": int(r[7] or 0),
                        "unique_senders": int(r[8] or 0),
                        "new_recipients_count": int(r[9] or 0),
                        "transactions_1h": int(r[10] or 0),
                        "transactions_6h": int(r[11] or 0),
                        "transactions_24h": int(r[12] or 0),
                        "avg_interval_sec": int(r[13] or 0),
                        "min_interval_sec": int(r[14] or 0),
                        "night_tx_count": int(r[15] or 0),
                        "unique_device_count": int(r[16] or 0),
                        "device_change_count": int(r[17] or 0),
                        "primary_device": r[18],
                        "unique_location_count": int(r[19] or 0),
                        "location_change_count": int(r[20] or 0),
                        "fan_in": int(r[21] or 0),
                        "fan_out": int(r[22] or 0),
                        "forwarded_amount": int(r[23] or 0),
                        "same_day_forward_count": int(r[24] or 0),
                        "short_dwell_count": int(r[25] or 0),
                        "amount_split_count": int(r[26] or 0),
                        "cross_bank_tx_count": int(r[27] or 0),
                        "opening_balance": int(r[28] or 0),
                        "closing_balance": int(r[29] or 0),
                    }
                )
    finally:
        conn.close()

    agg = {
        "days_recorded": len(rows),
        "max_tx_1h": max((r["transactions_1h"] for r in rows), default=0),
        "max_tx_24h": max((r["transactions_24h"] for r in rows), default=0),
        "total_night_tx": sum(r["night_tx_count"] for r in rows),
        "total_device_changes": sum(r["device_change_count"] for r in rows),
        "total_location_changes": sum(r["location_change_count"] for r in rows),
        "max_fan_in": max((r["fan_in"] for r in rows), default=0),
        "max_fan_out": max((r["fan_out"] for r in rows), default=0),
        "total_short_dwell": sum(r["short_dwell_count"] for r in rows),
        "total_amount_splits": sum(r["amount_split_count"] for r in rows),
        "total_same_day_forwards": sum(r["same_day_forward_count"] for r in rows),
        "avg_daily_amount": round(sum(r["avg_transaction_amount"] for r in rows) / len(rows), 2) if rows else 0.0,
    }
    return {"history_days": rows, "aggregates": agg}


def _hydrate_ego_graph_from_pg(account_id: str, limit_per_bank: int = 80):
    """
    Hydrates a fresh TransactionNetworkGraph around account_id from PostgreSQL
    across sbi_db, axis_db, and iob_db so GATv2 and NetworkX work even on cold start.
    """
    from network_monitoring.graph_engine import TransactionNetworkGraph

    local_graph = TransactionNetworkGraph()
    seed_accounts = {account_id}
    raw_txs: Dict[str, Dict[str, Any]] = {}

    # 1-hop query across all 3 banks
    for b in BANK_NAMES:
        try:
            conn = get_bank_connection(b)
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT transaction_id, sender_account_id, sender_bank,
                           receiver_account_id, receiver_bank, amount,
                           transaction_timestamp, recipient_is_new,
                           transaction_type, transaction_status
                    FROM transactions
                    WHERE sender_account_id = %s OR receiver_account_id = %s
                    ORDER BY transaction_timestamp DESC
                    LIMIT %s
                    """,
                    (account_id, account_id, limit_per_bank),
                )
                for r in cur.fetchall():
                    raw_txs[r[0]] = {
                        "transaction_id": r[0],
                        "sender_account_id": r[1],
                        "sender_bank": r[2],
                        "receiver_account_id": r[3],
                        "receiver_bank": r[4],
                        "amount": int(r[5]),
                        "transaction_timestamp": r[6],
                        "recipient_is_new": bool(r[7]),
                        "transaction_type": r[8] or "UPI",
                        "transaction_status": r[9] or "COMPLETED",
                    }
                    seed_accounts.add(r[1])
                    seed_accounts.add(r[3])
            conn.close()
        except Exception:
            continue

    # 2-hop expansion for up to 12 direct neighbors
    hop_neighbors = [a for a in list(seed_accounts) if a != account_id][:12]
    if hop_neighbors:
        for b in BANK_NAMES:
            try:
                conn = get_bank_connection(b)
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT transaction_id, sender_account_id, sender_bank,
                               receiver_account_id, receiver_bank, amount,
                               transaction_timestamp, recipient_is_new,
                               transaction_type, transaction_status
                        FROM transactions
                        WHERE sender_account_id = ANY(%s) OR receiver_account_id = ANY(%s)
                        ORDER BY transaction_timestamp DESC
                        LIMIT 120
                        """,
                        (hop_neighbors, hop_neighbors),
                    )
                    for r in cur.fetchall():
                        if r[0] not in raw_txs:
                            raw_txs[r[0]] = {
                                "transaction_id": r[0],
                                "sender_account_id": r[1],
                                "sender_bank": r[2],
                                "receiver_account_id": r[3],
                                "receiver_bank": r[4],
                                "amount": int(r[5]),
                                "transaction_timestamp": r[6],
                                "recipient_is_new": bool(r[7]),
                                "transaction_type": r[8] or "UPI",
                                "transaction_status": r[9] or "COMPLETED",
                            }
                conn.close()
            except Exception:
                continue

    ordered = sorted(raw_txs.values(), key=lambda x: x["transaction_timestamp"])
    for tx in ordered:
        try:
            local_graph.add_transaction_edge(tx, strict_dedup=True)
        except Exception:
            continue

    return local_graph


def fetch_graph_and_model_evidence(
    account_id: str,
    bank: str,
    trigger_tx_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Gathers real graph topology, Fund Provenance, GATv2 classification,
    Q-learning RL decisions, Coordinator decisions, Monitoring cases, and Lien status.
    """
    from network_monitoring.graph_engine import GLOBAL_NETWORK_GRAPH
    from network_monitoring.fund_provenance import trace_fund_provenance
    from network_monitoring.lien_layer import GLOBAL_LIEN_LAYER
    from coordinator.mule_network_manager import GLOBAL_MULE_NETWORKS

    graph_to_use = GLOBAL_NETWORK_GRAPH
    with GLOBAL_NETWORK_GRAPH._lock:
        has_live = GLOBAL_NETWORK_GRAPH.graph.has_node(account_id)

    if not has_live:
        graph_to_use = _hydrate_ego_graph_from_pg(account_id)

    # Extract subgraph topology metrics
    sub = graph_to_use.get_connected_subgraph(account_id, depth=2)
    with graph_to_use._lock:
        g = graph_to_use.graph
        in_deg = int(g.in_degree(account_id)) if g.has_node(account_id) else 0
        out_deg = int(g.out_degree(account_id)) if g.has_node(account_id) else 0
        preds = list(g.predecessors(account_id)) if g.has_node(account_id) else []
        succs = list(g.successors(account_id)) if g.has_node(account_id) else []

        sample_paths: List[str] = []
        for p in preds[:5]:
            pdata = g.get_edge_data(p, account_id) or {}
            sample_paths.append(
                f"{mask_account_id(p)} -> {mask_account_id(account_id)} "
                f"(tx_count={pdata.get('tx_count', 1)}, amt=INR {int(pdata.get('total_amount', 0)):,})"
            )
        for s in succs[:5]:
            sdata = g.get_edge_data(account_id, s) or {}
            sample_paths.append(
                f"{mask_account_id(account_id)} -> {mask_account_id(s)} "
                f"(tx_count={sdata.get('tx_count', 1)}, amt=INR {int(sdata.get('total_amount', 0)):,})"
            )

    provenance = trace_fund_provenance(account_id, max_hops=3, graph_instance=graph_to_use)

    # GATv2 live inference on the real graph
    gnn_live: Dict[str, Any] = {
        "classification": "UNKNOWN",
        "mule_probability": 0.0,
        "suspicious_probability": 0.0,
        "normal_probability": 0.0,
        "gnn_risk_score": 0.0,
        "risk_level": "LOW",
        "network_pattern": "UNKNOWN",
        "connected_accounts": [],
        "confidence": 0.0,
        "explanation": [],
        "model_loaded": False,
    }
    try:
        from gnn_detection.predictor import GLOBAL_GNN_PREDICTOR
        if GLOBAL_GNN_PREDICTOR.is_loaded:
            gnn_live = GLOBAL_GNN_PREDICTOR.predict_account(
                account_id=account_id,
                graph_instance=graph_to_use,
                depth=2,
            )
    except Exception as e:
        gnn_live["explanation"] = [f"GNN inference unavailable: {e}"]

    # Q-Learning RL investigation decisions + Coordinator decisions + Monitoring cases
    rl_decisions: List[Dict[str, Any]] = []
    coord_decisions: List[Dict[str, Any]] = []
    monitoring_cases: List[Dict[str, Any]] = []

    if os.path.exists(COORD_DB_PATH):
        sconn = sqlite3.connect(COORD_DB_PATH)
        sconn.row_factory = sqlite3.Row
        try:
            if trigger_tx_id:
                cur = sconn.execute(
                    """
                    SELECT decision_id, network_id, transaction_id, action, reward, confidence,
                           reason, hops_analyzed, investigation_cost, state_vector, timestamp
                    FROM rl_graph_decisions
                    WHERE transaction_id = ?
                    ORDER BY id DESC LIMIT 10
                    """,
                    (trigger_tx_id,),
                )
                rl_decisions = [dict(r) for r in cur.fetchall()]

            if not rl_decisions:
                # Match RL decisions via transaction IDs from subgraph edges
                sub_tx_ids: List[str] = []
                for _, _, ed in sub.edges(data=True):
                    for t in ed.get("transactions", []):
                        tid = t.get("transaction_id")
                        if tid:
                            sub_tx_ids.append(tid)
                if sub_tx_ids:
                    placeholders = ",".join("?" for _ in sub_tx_ids[:40])
                    cur = sconn.execute(
                        f"""
                        SELECT decision_id, network_id, transaction_id, action, reward, confidence,
                               reason, hops_analyzed, investigation_cost, state_vector, timestamp
                        FROM rl_graph_decisions
                        WHERE transaction_id IN ({placeholders})
                        ORDER BY id DESC LIMIT 10
                        """,
                        sub_tx_ids[:40],
                    )
                    rl_decisions = [dict(r) for r in cur.fetchall()]

            cur = sconn.execute(
                """
                SELECT case_id, transaction_id, account_id, counterparty_account_id,
                       bank, amount, initial_risk_score, status, final_outcome,
                       follow_up_transaction_count, rapid_forward_detected, created_at
                FROM monitoring_cases
                WHERE account_id = ? OR counterparty_account_id = ?
                ORDER BY id DESC LIMIT 10
                """,
                (account_id, account_id),
            )
            monitoring_cases = [dict(r) for r in cur.fetchall()]

            if trigger_tx_id:
                cur = sconn.execute(
                    """
                    SELECT coordination_id, transaction_id, participating_banks,
                           sender_bank, sender_masked_account, sender_risk_score,
                           receiver_bank, receiver_masked_account, receiver_risk_score,
                           final_risk_score, final_risk_level, final_decision,
                           decision_reasons, coordination_timestamp
                    FROM coordinator_decisions
                    WHERE transaction_id = ?
                    ORDER BY id DESC LIMIT 5
                    """,
                    (trigger_tx_id,),
                )
                coord_decisions = [dict(r) for r in cur.fetchall()]
        finally:
            sconn.close()

    active_liens = [
        l for l in GLOBAL_LIEN_LAYER.get_all_active_liens()
        if l.get("account_id") == account_id or l.get("sender_account_id") == account_id
    ]
    mule_net_id = GLOBAL_MULE_NETWORKS.account_to_network.get(account_id)

    connected_masked = sorted({mask_account_id(a) for a in (preds + succs)})
    connected_raw = sorted(set(preds + succs))

    return {
        "subgraph_node_count": sub.number_of_nodes(),
        "subgraph_edge_count": sub.number_of_edges(),
        "in_degree": in_deg,
        "out_degree": out_deg,
        "connected_accounts_masked": connected_masked[:25],
        "connected_accounts_count": len(connected_raw),
        "sample_graph_paths": sample_paths,
        "provenance": {
            "total_inflow": int(provenance.get("total_inflow", 0) or 0),
            "total_outflow": int(provenance.get("total_outflow", 0) or 0),
            "pass_through_ratio": float(provenance.get("pass_through_ratio", 0.0) or 0.0),
            "upstream_count": len(provenance.get("upstream_sources", [])),
            "downstream_count": len(provenance.get("downstream_targets", [])),
        },
        "gatv2": gnn_live,
        "mule_network_id": mule_net_id,
        "rl_decisions": rl_decisions,
        "coordinator_decisions": coord_decisions,
        "monitoring_cases": monitoring_cases,
        "active_liens": active_liens,
    }


def collect_full_case_evidence(
    account_id: str,
    bank: Optional[str] = None,
    trigger_tx_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Collects complete structured evidence package for an account investigation."""
    resolved_bank = resolve_bank(account_id, bank)
    acc_bundle = fetch_account_and_profile(account_id, resolved_bank)
    tx_bundle = fetch_transaction_evidence(account_id, resolved_bank, trigger_tx_id=trigger_tx_id)
    bh_bundle = fetch_behaviour_history(account_id, resolved_bank)
    graph_bundle = fetch_graph_and_model_evidence(account_id, resolved_bank, trigger_tx_id=trigger_tx_id)

    return {
        "target_account_id": account_id,
        "masked_account_id": mask_account_id(account_id),
        "bank": resolved_bank,
        "trigger_transaction_id": trigger_tx_id,
        "collected_at": datetime.now().isoformat(),
        "account_bundle": acc_bundle,
        "transaction_bundle": tx_bundle,
        "behaviour_bundle": bh_bundle,
        "graph_bundle": graph_bundle,
    }
