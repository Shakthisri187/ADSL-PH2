"""
Real-time KPI, live transaction feed, and right-drawer detail queries
for Dashboard 1 ("What is happening?") over WebSocket / SSE / REST.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from adsl_core.db import get_conn
from adsl_core.errors import NotFoundError
from adsl_core.signing import tokenize_account

from .unified_orchestrator import GLOBAL_ORCHESTRATOR


def compute_live_kpis(window_minutes: int = 60) -> Dict[str, Any]:
    """Computes txns/sec, % allowed vs held, avg latency, and funds currently in lien across banks."""
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    cutoff_recent = now - timedelta(minutes=window_minutes)
    cutoff_10s = now - timedelta(seconds=10)

    total_recent = 0
    allowed_count = 0
    held_count = 0
    avg_latency_ms = 0.0
    tx_last_10s = 0

    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    COUNT(*),
                    COUNT(*) FILTER (WHERE policy_action = 'ALLOW'),
                    COUNT(*) FILTER (WHERE policy_action IN ('WATCH', 'CHALLENGE', 'LIEN', 'HONEYPOT')),
                    COALESCE(AVG(total_latency_ms), 0.0),
                    COUNT(*) FILTER (WHERE created_at >= %s)
                FROM coordinator_v2_decisions
                WHERE created_at >= %s
                """,
                (cutoff_10s, cutoff_recent),
            )
            row = cur.fetchone()
            if row and int(row[0] or 0) > 0:
                total_recent = int(row[0] or 0)
                allowed_count = int(row[1] or 0)
                held_count = int(row[2] or 0)
                avg_latency_ms = float(row[3] or 0.0)
                tx_last_10s = int(row[4] or 0)
            else:
                # Fallback to all persisted decisions if recent window has zero rows yet
                cur.execute(
                    """
                    SELECT
                        COUNT(*),
                        COUNT(*) FILTER (WHERE policy_action = 'ALLOW'),
                        COUNT(*) FILTER (WHERE policy_action IN ('WATCH', 'CHALLENGE', 'LIEN', 'HONEYPOT')),
                        COALESCE(AVG(total_latency_ms), 0.0)
                    FROM (
                        SELECT policy_action, total_latency_ms
                        FROM coordinator_v2_decisions
                        ORDER BY created_at DESC
                        LIMIT 200
                    ) sub
                    """
                )
                r2 = cur.fetchone()
                if r2:
                    total_recent = int(r2[0] or 0)
                    allowed_count = int(r2[1] or 0)
                    held_count = int(r2[2] or 0)
                    avg_latency_ms = float(r2[3] or 0.0)

    funds_in_lien = 0
    active_holds = 0
    for bank in ("SBI", "AXIS", "IOB"):
        try:
            with get_conn(bank) as b_conn:
                with b_conn.cursor() as bcur:
                    bcur.execute(
                        """
                        SELECT COUNT(*), COALESCE(SUM(amount), 0)
                        FROM lien_holds
                        WHERE status IN ('HELD', 'HELD_WATCH', 'HELD_SHADOW')
                        """
                    )
                    hr = bcur.fetchone()
                    if hr:
                        active_holds += int(hr[0] or 0)
                        funds_in_lien += int(hr[1] or 0)
        except Exception:
            pass

    auto_status = GLOBAL_ORCHESTRATOR.get_automated_status()
    txns_per_sec = round(tx_last_10s / 10.0, 2)
    if txns_per_sec == 0.0 and auto_status.get("running") and not auto_status.get("paused"):
        cfg = auto_status.get("config") or {}
        txns_per_sec = round(float(cfg.get("rate_per_sec", 0.0)) * float(cfg.get("speed", 1.0)), 2)

    pct_allowed = round((allowed_count / total_recent) * 100.0, 1) if total_recent > 0 else 0.0
    pct_held = round((held_count / total_recent) * 100.0, 1) if total_recent > 0 else 0.0

    return {
        "txns_per_sec": txns_per_sec,
        "total_recent": total_recent,
        "pct_allowed": pct_allowed,
        "pct_held": pct_held,
        "avg_latency_ms": round(avg_latency_ms, 2),
        "funds_in_lien_inr": funds_in_lien,
        "active_holds_count": active_holds,
    }


def _compute_top_3_signals(
    *,
    bank_prob: float,
    bank_conformal: str,
    graph_risk: float,
    anomaly_sig: float,
    sender_belief: float,
    chain_hop_index: int,
    source_bank: str,
    destination_bank: str,
    amount: int,
) -> List[Dict[str, Any]]:
    candidates = [
        {
            "signal": "Bank Sequence / Anomaly Model",
            "score": round(float(bank_prob), 4),
            "detail": f"p={bank_prob:.3f} ({bank_conformal})",
        },
        {
            "signal": "Temporal Graph (TGN + GATv2)",
            "score": round(float(graph_risk), 4),
            "detail": f"graph_risk={graph_risk:.3f}, anomaly={anomaly_sig:.3f}",
        },
        {
            "signal": "Sequential Bayesian Belief",
            "score": round(float(sender_belief), 4),
            "detail": f"sender P(mule)={sender_belief:.3f}",
        },
        {
            "signal": "Cross-Bank / Multi-Hop Route",
            "score": round(
                min(1.0, (0.35 if source_bank != destination_bank else 0.05) + min(0.5, chain_hop_index * 0.15)),
                4,
            ),
            "detail": f"{source_bank}->{destination_bank} (hop #{chain_hop_index}, INR {int(amount):,})",
        },
    ]
    candidates.sort(key=lambda x: x["score"], reverse=True)
    return candidates[:3]


def fetch_live_feed(limit: int = 40) -> List[Dict[str, Any]]:
    """Returns newest evaluated transactions from CENTRAL.coordinator_v2_decisions."""
    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            cur.execute(
                """
                SELECT decision_id, transaction_id, chain_id, chain_hop_index,
                       sender_token, receiver_token, source_bank, destination_bank,
                       amount, bank_prob, bank_conformal_label, graph_risk, anomaly_signal,
                       predicted_sender_role, predicted_receiver_role,
                       meta_prob, meta_conformal_label,
                       sender_belief, receiver_belief, sender_confidence, receiver_confidence,
                       hop_score, cumulative_chain_score,
                       policy_action, derived_risk_level, total_latency_ms, created_at
                FROM coordinator_v2_decisions
                ORDER BY created_at DESC
                LIMIT %s
                """,
                (limit,),
            )
            rows = cur.fetchall()

    feed: List[Dict[str, Any]] = []
    for r in rows:
        risk_val = float(r[21] if r[21] is not None else (r[15] or 0.0))
        feed.append(
            {
                "decision_id": r[0],
                "transaction_id": r[1],
                "chain_id": r[2],
                "chain_hop_index": int(r[3] or 0),
                "sender_token": r[4],
                "receiver_token": r[5],
                "source_bank": r[6],
                "destination_bank": r[7],
                "amount": int(r[8] or 0),
                "bank_prob": round(float(r[9] or 0.0), 4),
                "bank_conformal_label": r[10],
                "graph_risk": round(float(r[11] or 0.0), 4),
                "anomaly_signal": round(float(r[12] or 0.0), 4),
                "predicted_sender_role": r[13],
                "predicted_receiver_role": r[14],
                "meta_prob": round(float(r[15] or 0.0), 4),
                "meta_conformal_label": r[16],
                "sender_belief": round(float(r[17] or 0.05), 4),
                "receiver_belief": round(float(r[18] or 0.05), 4),
                "sender_confidence": round(float(r[19] or 0.0), 4),
                "receiver_confidence": round(float(r[20] or 0.0), 4),
                "risk_score": round(risk_val, 4),
                "cumulative_chain_score": round(float(r[22] or risk_val), 4),
                "policy_action": r[23],
                "derived_risk_level": r[24],
                "total_latency_ms": round(float(r[25] or 0.0), 2),
                "created_at": r[26].isoformat() if hasattr(r[26], "isoformat") else str(r[26]),
            }
        )
    return feed


def _lookup_account_baseline(bank: str, account_id: Optional[str], account_token: str) -> Dict[str, Any]:
    b = bank.strip().upper()
    if b not in ("SBI", "AXIS", "IOB"):
        return {"bank": b, "account_token": account_token, "found": False}
    with get_conn(b) as b_conn:
        with b_conn.cursor() as cur:
            eff_acc = account_id
            if not eff_acc:
                cur.execute("SELECT account_id FROM accounts ORDER BY updated_at DESC LIMIT 800")
                for (aid,) in cur.fetchall():
                    if tokenize_account(b, str(aid)) == account_token:
                        eff_acc = str(aid)
                        break
            if not eff_acc:
                return {"bank": b, "account_token": account_token, "found": False}

            cur.execute(
                """
                SELECT a.account_id, a.account_type, a.persona, a.kyc_tier,
                       a.current_balance, a.held_balance, a.account_status, a.home_location,
                       COALESCE(p.tx_count_total, 0), COALESCE(p.tx_count_24h, 0),
                       COALESCE(p.rolling_avg_amount, 0.0), COALESCE(p.fan_in_unique, 0),
                       COALESCE(p.fan_out_unique, 0), COALESCE(p.cross_bank_ratio, 0.0),
                       COALESCE(p.night_tx_ratio, 0.0)
                FROM accounts a
                LEFT JOIN account_behavior_profile p ON p.account_id = a.account_id
                WHERE a.account_id = %s
                """,
                (eff_acc,),
            )
            r = cur.fetchone()
            if not r:
                return {"bank": b, "account_token": account_token, "found": False}
            return {
                "bank": b,
                "account_id": r[0],
                "account_token": account_token,
                "found": True,
                "account_type": r[1],
                "persona": r[2] or "salaried",
                "kyc_tier": r[3] or "FULL_KYC",
                "current_balance": int(r[4] or 0),
                "held_balance": int(r[5] or 0),
                "account_status": r[6],
                "home_location": r[7],
                "tx_count_total": int(r[8] or 0),
                "tx_count_24h": int(r[9] or 0),
                "rolling_avg_amount": round(float(r[10] or 0.0), 2),
                "fan_in_unique": int(r[11] or 0),
                "fan_out_unique": int(r[12] or 0),
                "cross_bank_ratio": round(float(r[13] or 0.0), 3),
                "night_tx_ratio": round(float(r[14] or 0.0), 3),
            }


def get_transaction_drawer_detail(transaction_id: str) -> Dict[str, Any]:
    """Fetches right-drawer forensic context: top 3 signals, belief/confidence badge & baselines."""
    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            cur.execute(
                """
                SELECT decision_id, transaction_id, chain_id, chain_hop_index,
                       sender_token, receiver_token, source_bank, destination_bank,
                       amount, bank_prob, bank_conformal_label, graph_risk, anomaly_signal,
                       predicted_sender_role, predicted_receiver_role,
                       meta_prob, meta_conformal_label,
                       sender_belief, receiver_belief, sender_confidence, receiver_confidence,
                       hop_score, cumulative_chain_score,
                       policy_action, derived_risk_level, policy_source,
                       latency_breakdown_ms, total_latency_ms, created_at
                FROM coordinator_v2_decisions
                WHERE transaction_id = %s
                """,
                (transaction_id,),
            )
            r = cur.fetchone()
    if not r:
        raise NotFoundError(f"Transaction decision {transaction_id} not found")

    s_bank, d_bank = str(r[6]), str(r[7])
    s_acc_id: Optional[str] = None
    r_acc_id: Optional[str] = None
    lifecycle_state = "UNKNOWN"
    channel = "UPI"
    with get_conn(s_bank) as sb_conn:
        with sb_conn.cursor() as cur:
            cur.execute(
                """
                SELECT sender_account_id, receiver_account_id, lifecycle_state, COALESCE(channel, transaction_type)
                FROM transactions WHERE transaction_id = %s LIMIT 1
                """,
                (transaction_id,),
            )
            trow = cur.fetchone()
            if trow:
                s_acc_id, r_acc_id, lifecycle_state, channel = trow[0], trow[1], str(trow[2]), str(trow[3])

    top_3 = _compute_top_3_signals(
        bank_prob=float(r[9] or 0.0),
        bank_conformal=str(r[10] or "UNCERTAIN"),
        graph_risk=float(r[11] or 0.0),
        anomaly_sig=float(r[12] or 0.0),
        sender_belief=float(r[17] or 0.05),
        chain_hop_index=int(r[3] or 0),
        source_bank=s_bank,
        destination_bank=d_bank,
        amount=int(r[8] or 0),
    )

    sender_base = _lookup_account_baseline(s_bank, s_acc_id, str(r[4]))
    receiver_base = _lookup_account_baseline(d_bank, r_acc_id, str(r[5]))

    return {
        "decision_id": r[0],
        "transaction_id": r[1],
        "chain_id": r[2],
        "chain_hop_index": int(r[3] or 0),
        "source_bank": s_bank,
        "destination_bank": d_bank,
        "amount": int(r[8] or 0),
        "channel": channel,
        "lifecycle_state": lifecycle_state,
        "policy_action": r[23],
        "derived_risk_level": r[24],
        "policy_source": r[25],
        "risk_score": round(float(r[21] or 0.0), 4),
        "cumulative_chain_score": round(float(r[22] or 0.0), 4),
        "meta_conformal_label": r[16],
        "total_latency_ms": round(float(r[27] or 0.0), 2),
        "latency_breakdown_ms": dict(r[26] or {}),
        "created_at": r[28].isoformat() if hasattr(r[28], "isoformat") else str(r[28]),
        "top_3_signals": top_3,
        "belief_badge": {
            "sender_belief": round(float(r[17] or 0.05), 4),
            "sender_confidence": round(float(r[19] or 0.0), 4),
            "sender_role": r[13],
            "receiver_belief": round(float(r[18] or 0.05), 4),
            "receiver_confidence": round(float(r[20] or 0.0), 4),
            "receiver_role": r[14],
        },
        "sender_baseline": sender_base,
        "receiver_baseline": receiver_base,
    }


def sample_accounts_by_bank(limit_per_bank: int = 8) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = {}
    for bank in ("SBI", "AXIS", "IOB"):
        with get_conn(bank) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT account_id, COALESCE(persona, 'salaried'), current_balance, COALESCE(home_location, 'Chennai')
                    FROM accounts
                    WHERE account_status = 'ACTIVE' AND current_balance >= 5000
                    ORDER BY current_balance DESC
                    LIMIT %s
                    """,
                    (limit_per_bank,),
                )
                out[bank] = [
                    {
                        "bank": bank,
                        "account_id": r[0],
                        "persona": r[1],
                        "current_balance": int(r[2] or 0),
                        "location": r[3],
                    }
                    for r in cur.fetchall()
                ]
    return out


def build_dashboard_snapshot(limit: int = 40) -> Dict[str, Any]:
    return {
        "kpis": compute_live_kpis(),
        "feed": fetch_live_feed(limit=limit),
        "automated_status": GLOBAL_ORCHESTRATOR.get_automated_status(),
        "server_ts": datetime.now(timezone.utc).isoformat(),
    }
