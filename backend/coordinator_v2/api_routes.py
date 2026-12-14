"""
FastAPI Router for Phase 5 Coordinator Evaluation, Beliefs, Chains, Latencies & Analyst Feedback.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional
from fastapi import APIRouter
from pydantic import BaseModel, Field

from adsl_core.db import get_conn
from adsl_core.signing import tokenize_account
from .bayesian_belief import GLOBAL_BELIEF_TRACKER
from .orchestrator import PHASE5_COORDINATOR
from .policy_engine import GLOBAL_POLICY_MANAGER
from .temporal_graph_model import GLOBAL_TEMPORAL_GRAPH_MODEL

coordinator_v2_router = APIRouter(prefix="/api/coordinator/v2", tags=["Coordinator V2 (Phase 5)"])
BankLiteral = Literal["SBI", "AXIS", "IOB"]


class EvaluateTxRequest(BaseModel):
    transaction_id: Optional[str] = None
    sender_bank: BankLiteral
    sender_account_id: str
    receiver_bank: BankLiteral
    receiver_account_id: str
    amount: int = Field(gt=0)
    channel: str = "UPI"
    device_ip: str = ""
    tx_ts: Optional[datetime] = None
    chain_id: Optional[str] = None
    policy_mode: Optional[Literal["ppo", "bandit"]] = None


class AnalystFeedbackRequest(BaseModel):
    transaction_id: str
    account_bank: BankLiteral
    account_id: str
    verdict: Literal["CONFIRMED_MULE", "CONFIRMED_SUSPICIOUS", "CONFIRMED_GENUINE", "VICTIM", "INCONCLUSIVE"]
    extra_ring_accounts_discovered: int = Field(default=0, ge=0)


@coordinator_v2_router.post("/evaluate")
def evaluate_transaction_endpoint(req: EvaluateTxRequest):
    import uuid
    return PHASE5_COORDINATOR.evaluate_transaction(
        transaction_id=req.transaction_id or f"EV2_{uuid.uuid4().hex[:10].upper()}",
        sender_bank=req.sender_bank,
        sender_account_id=req.sender_account_id,
        receiver_bank=req.receiver_bank,
        receiver_account_id=req.receiver_account_id,
        amount=req.amount,
        channel=req.channel,
        device_ip=req.device_ip,
        tx_ts=req.tx_ts,
        chain_id_override=req.chain_id,
        policy_mode_override=req.policy_mode,
    )


@coordinator_v2_router.get("/beliefs/{bank}/{account_id}")
def get_account_belief(bank: BankLiteral, account_id: str):
    tok = tokenize_account(bank, account_id)
    return GLOBAL_BELIEF_TRACKER.get_belief(tok, bank_name=bank)


@coordinator_v2_router.post("/feedback")
def post_analyst_feedback(req: AnalystFeedbackRequest):
    return PHASE5_COORDINATOR.apply_analyst_feedback(
        transaction_id=req.transaction_id,
        account_bank=req.account_bank,
        account_id=req.account_id,
        verdict=req.verdict,
        extra_ring_accounts_discovered=req.extra_ring_accounts_discovered,
    )


@coordinator_v2_router.get("/chain/{chain_id}")
def get_chain_scores(chain_id: str):
    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            cur.execute(
                """
                SELECT transaction_id, chain_hop_index, source_bank, destination_bank,
                       amount, hop_score, cumulative_chain_score, policy_action, derived_risk_level, total_latency_ms
                FROM coordinator_v2_decisions
                WHERE chain_id = %s
                ORDER BY chain_hop_index ASC
                """,
                (chain_id,),
            )
            hops = [
                {
                    "transaction_id": r[0],
                    "hop_index": int(r[1]),
                    "source_bank": r[2],
                    "destination_bank": r[3],
                    "amount": int(r[4]),
                    "hop_score": float(r[5]),
                    "cumulative_chain_score": float(r[6]),
                    "policy_action": r[7],
                    "derived_risk_level": r[8],
                    "total_latency_ms": float(r[9]),
                }
                for r in cur.fetchall()
            ]
    return {"chain_id": chain_id, "hop_count": len(hops), "hops": hops}


@coordinator_v2_router.get("/latency-stats")
def get_latency_stats():
    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            cur.execute(
                """
                SELECT COUNT(*), AVG(total_latency_ms), MAX(total_latency_ms),
                       PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY total_latency_ms)
                FROM coordinator_v2_decisions
                """
            )
            r = cur.fetchone()
    return {
        "count": int(r[0] or 0),
        "avg_latency_ms": round(float(r[1] or 0.0), 3),
        "max_latency_ms": round(float(r[2] or 0.0), 3),
        "p95_latency_ms": round(float(r[3] or 0.0), 3),
        "target_under_ms": 200.0,
    }


@coordinator_v2_router.get("/policy/status")
def get_policy_status():
    return {
        "prefer_mode": GLOBAL_POLICY_MANAGER.prefer_mode,
        "ppo_loaded": GLOBAL_POLICY_MANAGER.ppo_loaded,
        "bandit_loaded": GLOBAL_POLICY_MANAGER.bandit_loaded,
        "graph_backend": "GRU_GATV2_FALLBACK" if GLOBAL_TEMPORAL_GRAPH_MODEL.use_fallback else "TGN_MEMORY_GATV2",
    }
