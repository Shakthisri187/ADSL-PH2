"""
Phase 2 Unified Transaction Submission Pipeline (shared by Manual, Automated, and Attacker modes).

Implements the exact safety-invariant transaction lifecycle:
  RECEIVED -> SCORING -> (ALLOW -> SETTLED | WATCH -> HELD_WATCH | LIEN -> HELD | HONEYPOT -> HELD_SHADOW)
  -> final SETTLED / RELEASED / REFUNDED

Accounting & Blinding Guarantees:
1. The receiver is credited for real ONLY in the settle step after the decision (or upon RELEASE).
2. Under WATCH/LIEN/HONEYPOT holds, sender funds move atomically to HOLD_ESCROW via double-entry
   ledger_entries while receiver balance remains untouched.
3. Scoring payloads NEVER receive ground-truth labels, scenario IDs, or attacker roles.
4. Senders/attackers ONLY receive SenderObservableOutcome ('completed' | 'pending' | 'processing' | 'refunded'),
   never internal scores, risk levels, hold types, or reasons.
"""

from __future__ import annotations

import json
import os
import sys
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, Literal, Optional
from pydantic import BaseModel, Field

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from adsl_core.audit import append_audit_log_with_conn
from adsl_core.db import get_conn
from adsl_core.errors import AccountingInvariantError, ValidationError
from adsl_core.ledger import (
    execute_double_entry_settlement,
    update_account_behavior_profile_in_cur,
)
from adsl_core.logging import get_logger, set_request_id
from adsl_core.signing import tokenize_account

logger = get_logger(__name__)

BankLiteral = Literal["SBI", "AXIS", "IOB"]
DecisionType = Literal["ALLOW", "CHALLENGE", "WATCH", "LIEN", "HONEYPOT"]
ObservableStatus = Literal["processing", "completed", "pending", "refunded"]

FORBIDDEN_LEAK_KEYS = frozenset(
    {"label", "ground_truth", "ground_truth_label", "scenario_id", "pattern_type", "role", "is_hard_negative", "attacker_role"}
)


class SubmitTransactionRequest(BaseModel):
    sender_bank: BankLiteral
    sender_account_id: str
    receiver_bank: BankLiteral
    receiver_account_id: str
    amount: int = Field(gt=0)
    channel: str = Field(default="UPI")
    device_id: Optional[str] = None
    device_ip: str = Field(default="Mobile:103.21.45.10")
    location: str = Field(default="Chennai")
    tx_timestamp: Optional[datetime] = None
    correlation_id: Optional[str] = None
    transaction_id: Optional[str] = None
    simulation_source: str = Field(default="UNIFIED_PIPELINE")
    seed_tag: Optional[str] = None
    recipient_is_new: bool = False
    hold_ttl_seconds: int = Field(default=3600, gt=0)
    watch_duration_seconds: Optional[int] = Field(default=None, gt=0)
    max_watch_exposure_cap: int = Field(default=500_000, gt=0)
    block_sender_outflow: bool = False


class DecisionOutcome(BaseModel):
    decision: DecisionType = "ALLOW"
    model_version: str = "neutral-phase2-default"
    confidence: Optional[float] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class SenderObservableOutcome(BaseModel):
    """Strict external sender view — never exposes scores, hold types, or model metadata."""
    transaction_id: str
    observable_status: ObservableStatus
    amount: int
    channel: str
    timestamp: datetime


class OperatorSubmissionReceipt(BaseModel):
    """Full operator view returned to UI/tests (strictly separates sender view from operator lifecycle state)."""
    transaction_id: str
    lifecycle_state: str
    decision: DecisionType
    receiver_credited: bool
    sender_balance_after: int
    sender_held_after: int
    receiver_balance_after: int
    hold_id: Optional[str] = None
    honeypot_session_id: Optional[str] = None
    sender_view: SenderObservableOutcome


def _default_phase5_coordinator_scorer(payload: Dict[str, Any]) -> DecisionOutcome:
    """Sole live Phase 5 6-stage coordinator & RL decision policy scorer."""
    from coordinator_v2.orchestrator import score_submission_with_phase5_coordinator
    return score_submission_with_phase5_coordinator(payload)


def build_sanitized_scoring_payload(
    req: SubmitTransactionRequest,
    *,
    sender_profile: Dict[str, Any],
    receiver_profile: Dict[str, Any],
) -> Dict[str, Any]:
    """Constructs a strictly label-free scoring input payload."""
    payload = {
        "transaction_id": req.transaction_id or "",
        "sender_account_id": req.sender_account_id,
        "receiver_account_id": req.receiver_account_id,
        "sender_token": tokenize_account(req.sender_bank, req.sender_account_id),
        "receiver_token": tokenize_account(req.receiver_bank, req.receiver_account_id),
        "source_bank": req.sender_bank,
        "destination_bank": req.receiver_bank,
        "amount": int(req.amount),
        "channel": req.channel.upper(),
        "device_ip": req.device_ip,
        "location": req.location,
        "tx_timestamp": (req.tx_timestamp or datetime.now(timezone.utc).replace(tzinfo=None)).isoformat(),
        "is_cross_bank": req.sender_bank != req.receiver_bank,
        "sender_behavior": {k: v for k, v in sender_profile.items() if k not in FORBIDDEN_LEAK_KEYS},
        "receiver_behavior": {k: v for k, v in receiver_profile.items() if k not in FORBIDDEN_LEAK_KEYS},
    }
    # Assert zero leakage recursively at top level
    leaked = FORBIDDEN_LEAK_KEYS.intersection(payload.keys())
    if leaked:
        raise AccountingInvariantError(f"Label leakage blocked in scoring payload: {leaked}")
    return payload


def to_sender_observable_status(lifecycle_state: str) -> ObservableStatus:
    st = (lifecycle_state or "").upper()
    if st in ("SETTLED", "RELEASED", "RELEASED_TO_RECEIVER", "COMPLETED", "SHADOW_ROUTED"):
        return "completed"
    if st in ("REFUNDED", "REFUNDED_TO_SENDER", "EXPIRED_REFUND", "EXPIRED_REFUNDED"):
        return "refunded"
    if st in ("RECEIVED", "SCORING"):
        return "processing"
    # HELD, HELD_WATCH, HELD_SHADOW are indistinguishable 'pending' to the external sender/attacker
    return "pending"


class UnifiedSubmissionPipeline:
    def __init__(
        self,
        scoring_callback: Optional[Callable[[Dict[str, Any]], DecisionOutcome]] = None,
    ):
        self._scoring_callback = scoring_callback or _default_phase5_coordinator_scorer

    def set_scoring_callback(self, fn: Callable[[Dict[str, Any]], DecisionOutcome]) -> None:
        self._scoring_callback = fn

    def _fetch_behavior_snapshot(self, bank: str, account_id: str) -> Dict[str, Any]:
        with get_conn(bank) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT tx_count_total, tx_count_24h, tx_count_7d, rolling_avg_amount,
                           rolling_std_amount, fan_in_unique, fan_out_unique,
                           night_tx_ratio, upi_ratio, cash_like_ratio, cross_bank_ratio
                    FROM account_behavior_profile
                    WHERE account_id = %s
                    """,
                    (account_id,),
                )
                r = cur.fetchone()
                if not r:
                    return {"tx_count_total": 0}
                return {
                    "tx_count_total": int(r[0] or 0),
                    "tx_count_24h": int(r[1] or 0),
                    "tx_count_7d": int(r[2] or 0),
                    "rolling_avg_amount": float(r[3] or 0.0),
                    "rolling_std_amount": float(r[4] or 0.0),
                    "fan_in_unique": int(r[5] or 0),
                    "fan_out_unique": int(r[6] or 0),
                    "night_tx_ratio": float(r[7] or 0.0),
                    "upi_ratio": float(r[8] or 0.0),
                    "cash_like_ratio": float(r[9] or 0.0),
                    "cross_bank_ratio": float(r[10] or 0.0),
                }

    def submit_transaction(
        self,
        req: SubmitTransactionRequest,
        *,
        scoring_override: Optional[Callable[[Dict[str, Any]], DecisionOutcome]] = None,
    ) -> OperatorSubmissionReceipt:
        set_request_id(req.correlation_id)
        if req.sender_bank == req.receiver_bank and req.sender_account_id == req.receiver_account_id:
            raise ValidationError("Sender and receiver accounts must differ")

        tx_ts = (req.tx_timestamp or datetime.now(timezone.utc).replace(tzinfo=None)).replace(microsecond=0)
        tx_id = req.transaction_id or f"TXN_SIM_{uuid.uuid4().hex[:12].upper()}"
        req_with_id = req.model_copy(update={"transaction_id": tx_id, "tx_timestamp": tx_ts})

        # Step 1: RECEIVED — enforce LIEN/WATCH blocking or HONEYPOT shadow routing
        from safety_layer.control_service import CONTROL_SERVICE
        from safety_layer.honeypot_shadow import route_onward_to_shadow_ledger

        outflow_mode = CONTROL_SERVICE.check_outflow_or_trap(
            req.sender_bank, req.sender_account_id, req.amount, channel=req.channel
        )

        with get_conn(req.receiver_bank) as r_conn:
            with r_conn.cursor() as rcur:
                rcur.execute(
                    "SELECT current_balance, account_status FROM accounts WHERE account_id = %s",
                    (req.receiver_account_id,),
                )
                r_row = rcur.fetchone()
                if not r_row:
                    raise ValidationError(f"Receiver account {req.receiver_account_id} not found in {req.receiver_bank}")
                r_bal_before, r_status = int(r_row[0]), str(r_row[1])
                if r_status != "ACTIVE":
                    raise ValidationError(f"Receiver account {req.receiver_account_id} is not ACTIVE ({r_status})")

        if outflow_mode == "SHADOW_ROUTE":
            shadow_res = route_onward_to_shadow_ledger(
                sender_bank=req.sender_bank,
                sender_account_id=req.sender_account_id,
                receiver_bank=req.receiver_bank,
                receiver_account_id=req.receiver_account_id,
                amount=req.amount,
                channel=req.channel.upper(),
                transaction_id=tx_id,
                tx_ts=tx_ts,
                propagate_trap_to_receiver=True,
            )
            return OperatorSubmissionReceipt(
                transaction_id=tx_id,
                lifecycle_state="SHADOW_ROUTED",
                decision="HONEYPOT",
                receiver_credited=False,
                sender_balance_after=int(shadow_res["real_sender_balance"]),
                sender_held_after=int(shadow_res["real_sender_held"]),
                receiver_balance_after=r_bal_before,
                honeypot_session_id=shadow_res["honeypot_session_id"],
                sender_view=SenderObservableOutcome(
                    transaction_id=tx_id,
                    observable_status="completed",
                    amount=req.amount,
                    channel=req.channel.upper(),
                    timestamp=tx_ts,
                ),
            )

        with get_conn(req.sender_bank) as s_conn:
            with s_conn.cursor() as scur:
                scur.execute(
                    "SELECT held_balance FROM accounts WHERE account_id = %s",
                    (req.sender_account_id,),
                )
                s_held = int(scur.fetchone()[0])

        # Step 2: SCORING — strictly sanitized payload (zero labels)
        s_prof = self._fetch_behavior_snapshot(req.sender_bank, req.sender_account_id)
        r_prof = self._fetch_behavior_snapshot(req.receiver_bank, req.receiver_account_id)
        scoring_payload = build_sanitized_scoring_payload(req_with_id, sender_profile=s_prof, receiver_profile=r_prof)

        scorer = scoring_override or self._scoring_callback
        outcome = scorer(scoring_payload)
        decision = outcome.decision

        sender_tok = tokenize_account(req.sender_bank, req.sender_account_id)
        receiver_tok = tokenize_account(req.receiver_bank, req.receiver_account_id)

        # Step 3A: ALLOW -> SETTLED (credit receiver for real!)
        if decision == "ALLOW":
            with get_conn(req.sender_bank) as s_conn, get_conn(req.receiver_bank) as r_conn, get_conn("CENTRAL") as c_conn:
                conns = {req.sender_bank: s_conn}
                if req.receiver_bank != req.sender_bank:
                    conns[req.receiver_bank] = r_conn
                settled = execute_double_entry_settlement(
                    conns,
                    transaction_id=tx_id,
                    sender_bank=req.sender_bank,
                    sender_account_id=req.sender_account_id,
                    receiver_bank=req.receiver_bank,
                    receiver_account_id=req.receiver_account_id,
                    amount=req.amount,
                    channel=req.channel.upper(),
                    tx_ts=tx_ts,
                    device_id=req.device_id,
                    device_ip=req.device_ip,
                    location=req.location,
                    recipient_is_new=req.recipient_is_new,
                    simulation_source=req.simulation_source,
                    seed_tag=req.seed_tag,
                    central_conn=c_conn,
                )
                append_audit_log_with_conn(
                    c_conn,
                    actor="unified_submission_pipeline",
                    action="TX_SETTLED",
                    resource_type="TRANSACTION",
                    resource_id=tx_id,
                    bank_scope="CONSORTIUM",
                    payload={"source_bank": req.sender_bank, "destination_bank": req.receiver_bank, "amount": req.amount},
                )

            return OperatorSubmissionReceipt(
                transaction_id=tx_id,
                lifecycle_state="SETTLED",
                decision="ALLOW",
                receiver_credited=True,
                sender_balance_after=int(settled["sender_balance_after"]),
                sender_held_after=s_held,
                receiver_balance_after=int(settled["receiver_balance_after"]),
                sender_view=SenderObservableOutcome(
                    transaction_id=tx_id,
                    observable_status="completed",
                    amount=req.amount,
                    channel=req.channel.upper(),
                    timestamp=tx_ts,
                ),
            )

        # Step 3B: WATCH -> HELD_WATCH | LIEN -> HELD | HONEYPOT -> HELD_SHADOW
        # Delegated to MoneySafetyControlService: moves funds to internal suspense via double-entry;
        # real receiver balance is NEVER credited here.
        hold_res = CONTROL_SERVICE.place_safety_hold(
            transaction_id=tx_id,
            sender_bank=req.sender_bank,
            sender_account_id=req.sender_account_id,
            receiver_bank=req.receiver_bank,
            receiver_account_id=req.receiver_account_id,
            amount=req.amount,
            channel=req.channel.upper(),
            decision=decision,
            tx_ts=tx_ts,
            device_ip=req.device_ip,
            device_id=req.device_id,
            location=req.location,
            recipient_is_new=req.recipient_is_new,
            simulation_source=req.simulation_source,
            seed_tag=req.seed_tag,
            hold_ttl_seconds=req.hold_ttl_seconds,
            watch_duration_seconds=req.watch_duration_seconds,
            max_watch_exposure_cap=req.max_watch_exposure_cap,
            block_sender_outflow=req.block_sender_outflow,
            actor="CONTROL_SERVICE",
        )

        return OperatorSubmissionReceipt(
            transaction_id=tx_id,
            lifecycle_state=hold_res["lifecycle_state"],
            decision=hold_res["decision"],
            receiver_credited=False,
            sender_balance_after=int(hold_res["sender_balance_after"]),
            sender_held_after=int(hold_res["sender_held_after"]),
            receiver_balance_after=int(hold_res["receiver_balance_after"]),
            hold_id=hold_res["hold_id"],
            honeypot_session_id=hold_res.get("honeypot_session_id"),
            sender_view=SenderObservableOutcome(
                transaction_id=tx_id,
                observable_status="pending",
                amount=req.amount,
                channel=req.channel.upper(),
                timestamp=tx_ts,
            ),
        )

    def release_held_transaction(self, sender_bank: str, transaction_id: str, actor: str = "CONTROL_SERVICE") -> Dict[str, Any]:
        """Settles a previously held transaction (RELEASED_TO_RECEIVER) via MoneySafetyControlService."""
        from safety_layer.control_service import CONTROL_SERVICE
        return CONTROL_SERVICE.release_to_receiver(sender_bank, transaction_id, actor=actor)

    def refund_held_transaction(self, sender_bank: str, transaction_id: str, actor: str = "CONTROL_SERVICE") -> Dict[str, Any]:
        """Refunds escrowed funds from internal suspense back to sender (REFUNDED_TO_SENDER) via MoneySafetyControlService."""
        from safety_layer.control_service import CONTROL_SERVICE
        return CONTROL_SERVICE.refund_to_sender(sender_bank, transaction_id, actor=actor)


GLOBAL_SUBMISSION_PIPELINE = UnifiedSubmissionPipeline()
