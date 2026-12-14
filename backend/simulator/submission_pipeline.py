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
DecisionType = Literal["ALLOW", "WATCH", "LIEN", "HONEYPOT"]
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


def _neutral_default_scorer(_payload: Dict[str, Any]) -> DecisionOutcome:
    """
    Placeholder neutral callback before Phase 3 learned models are attached.
    Contains zero hand-coded risk rules or thresholds.
    """
    return DecisionOutcome(decision="ALLOW", model_version="phase2-neutral-passthrough")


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
    if st in ("SETTLED", "RELEASED", "COMPLETED"):
        return "completed"
    if st in ("REFUNDED", "EXPIRED_REFUNDED"):
        return "refunded"
    if st in ("RECEIVED", "SCORING"):
        return "processing"
    # HELD, HELD_WATCH, HELD_SHADOW are indistinguishable 'pending' to the external sender/attacker
    return "pending"


def _default_flagged_bank_scorer(payload: Dict[str, Any]) -> DecisionOutcome:
    """Feature-flagged Phase 3 switchover between neutral fallback and per-bank learned models."""
    from adsl_core.config import get_settings
    if get_settings().use_learned_bank_models:
        from ml_banks.predictor import score_submission_with_bank_model
        return score_submission_with_bank_model(payload)
    return _neutral_default_scorer(payload)


class UnifiedSubmissionPipeline:
    def __init__(
        self,
        scoring_callback: Optional[Callable[[Dict[str, Any]], DecisionOutcome]] = None,
    ):
        self._scoring_callback = scoring_callback or _default_flagged_bank_scorer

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

        # Step 1: RECEIVED — validate account balances before scoring
        with get_conn(req.sender_bank) as s_conn:
            with s_conn.cursor() as scur:
                scur.execute(
                    "SELECT current_balance, held_balance, account_status FROM accounts WHERE account_id = %s",
                    (req.sender_account_id,),
                )
                s_row = scur.fetchone()
                if not s_row:
                    raise ValidationError(f"Sender account {req.sender_account_id} not found in {req.sender_bank}")
                s_bal, s_held, s_status = int(s_row[0]), int(s_row[1]), str(s_row[2])
                if s_status != "ACTIVE":
                    raise ValidationError(f"Sender account {req.sender_account_id} is not ACTIVE ({s_status})")
                if s_bal < req.amount:
                    raise ValidationError(
                        f"Insufficient available balance in {req.sender_account_id}: {s_bal} < {req.amount}"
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
        # CRITICAL: Receiver is NOT credited for real; funds are escrowed on sender side.
        lifecycle_map = {"WATCH": "HELD_WATCH", "LIEN": "HELD", "HONEYPOT": "HELD_SHADOW"}
        tx_status_map = {"WATCH": "MONITORING", "LIEN": "LIEN_APPLIED", "HONEYPOT": "HONEYPOT"}
        lifecycle_state = lifecycle_map[decision]
        tx_status = tx_status_map[decision]
        hold_id = f"HOLD_{uuid.uuid4().hex[:12].upper()}"
        expires_at = tx_ts + timedelta(seconds=req.hold_ttl_seconds)
        hp_session_id: Optional[str] = None
        tx_group_id = f"GRP_HOLD_{tx_id}"

        with get_conn(req.sender_bank) as s_conn, get_conn("CENTRAL") as c_conn:
            with s_conn.cursor() as scur:
                scur.execute(
                    "SELECT current_balance, held_balance FROM accounts WHERE account_id = %s FOR UPDATE",
                    (req.sender_account_id,),
                )
                row = scur.fetchone()
                if not row or int(row[0]) < req.amount:
                    raise ValidationError("Insufficient sender balance during escrow placement")
                avail_before, held_before = int(row[0]), int(row[1])
                avail_after = avail_before - req.amount
                held_after = held_before + req.amount

                scur.execute(
                    """
                    UPDATE accounts
                    SET current_balance = %s, held_balance = %s, last_activity_at = %s, updated_at = CURRENT_TIMESTAMP
                    WHERE account_id = %s
                    """,
                    (avail_after, held_after, tx_ts, req.sender_account_id),
                )
                scur.execute(
                    """
                    INSERT INTO transactions (
                        transaction_id, sender_account_id, sender_bank, receiver_account_id, receiver_bank,
                        amount, transaction_timestamp, ts, transaction_type, channel,
                        sender_balance_before, sender_balance_after,
                        receiver_balance_before, receiver_balance_after,
                        device_ip, device_id, location, recipient_is_new,
                        transaction_status, lifecycle_state, counterpart_token,
                        honeypot_status, lien_status, simulation_source, seed_tag
                    ) VALUES (
                        %s, %s, %s, %s, %s,
                        %s, %s, %s, %s, %s,
                        %s, %s, %s, %s,
                        %s, %s, %s, %s,
                        %s, %s, %s,
                        %s, %s, %s, %s
                    )
                    """,
                    (
                        tx_id, req.sender_account_id, req.sender_bank, req.receiver_account_id, req.receiver_bank,
                        req.amount, tx_ts, tx_ts, req.channel.upper(), req.channel.upper(),
                        avail_before, avail_after, r_bal_before, r_bal_before,  # receiver_balance UNCHANGED
                        req.device_ip, req.device_id, req.location, req.recipient_is_new,
                        tx_status, lifecycle_state, receiver_tok,
                        "ACTIVE" if decision == "HONEYPOT" else "NOT_TRANSFERRED",
                        "LIEN_APPLIED" if decision == "LIEN" else "NO_LIEN",
                        req.simulation_source, req.seed_tag,
                    ),
                )
                scur.execute(
                    """
                    INSERT INTO lien_holds (
                        hold_id, transaction_id, account_id, bank_name, amount,
                        hold_type, status, expires_at, created_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (hold_id, tx_id, req.sender_account_id, req.sender_bank, req.amount, decision, lifecycle_state, expires_at, tx_ts),
                )
                scur.execute(
                    """
                    INSERT INTO ledger_entries (
                        entry_id, transaction_id, tx_group_id, account_id, bank_name,
                        entry_side, ledger_bucket, amount, balance_after, description, created_at
                    ) VALUES
                        (%s, %s, %s, %s, %s, 'DEBIT', 'AVAILABLE', %s, %s, %s, %s),
                        (%s, %s, %s, %s, %s, 'CREDIT', 'HOLD_ESCROW', %s, %s, %s, %s)
                    """,
                    (
                        f"LED_{uuid.uuid4().hex[:14].upper()}", tx_id, tx_group_id, req.sender_account_id, req.sender_bank,
                        req.amount, avail_after, f"Escrow {decision} debit", tx_ts,
                        f"LED_{uuid.uuid4().hex[:14].upper()}", tx_id, tx_group_id, req.sender_account_id, req.sender_bank,
                        req.amount, held_after, f"Escrow {hold_id} lock", tx_ts,
                    ),
                )
                update_account_behavior_profile_in_cur(
                    scur,
                    account_id=req.sender_account_id,
                    bank_name=req.sender_bank,
                    amount=req.amount,
                    tx_ts=tx_ts,
                    channel=req.channel.upper(),
                    role="SENDER",
                    counterpart_token=receiver_tok,
                    device_id=req.device_id,
                    is_cross_bank=(req.sender_bank != req.receiver_bank),
                )

                if decision == "HONEYPOT":
                    hp_session_id = f"HP_{uuid.uuid4().hex[:12].upper()}"
                    scur.execute(
                        """
                        INSERT INTO honeypot_sessions (
                            session_id, transaction_id, account_id, bank_name, counterpart_token,
                            diverted_amount, status, expires_at, telemetry, created_at
                        ) VALUES (%s, %s, %s, %s, %s, %s, 'HELD_SHADOW', %s, %s::jsonb, %s)
                        """,
                        (
                            hp_session_id, tx_id, req.sender_account_id, req.sender_bank,
                            receiver_tok, req.amount, expires_at,
                            json.dumps({"destination_bank": req.receiver_bank, "channel": req.channel}),
                            tx_ts,
                        ),
                    )
                    with c_conn.cursor() as ccur:
                        ccur.execute(
                            """
                            INSERT INTO shadow_edges (
                                shadow_edge_id, transaction_id, honeypot_session_id,
                                sender_token, receiver_token, source_bank, destination_bank,
                                amount, channel, tx_timestamp, metadata
                            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                            """,
                            (
                                f"SHAD_{uuid.uuid4().hex[:12].upper()}", tx_id, hp_session_id,
                                sender_tok, receiver_tok, req.sender_bank, req.receiver_bank,
                                req.amount, req.channel.upper(), tx_ts,
                                json.dumps({"lifecycle_state": "HELD_SHADOW"}),
                            ),
                        )

            append_audit_log_with_conn(
                c_conn,
                actor="unified_submission_pipeline",
                action=f"TX_{lifecycle_state}",
                resource_type="TRANSACTION",
                resource_id=tx_id,
                bank_scope=req.sender_bank,
                payload={"hold_id": hold_id, "decision": decision, "amount": req.amount, "honeypot_session_id": hp_session_id},
            )

        return OperatorSubmissionReceipt(
            transaction_id=tx_id,
            lifecycle_state=lifecycle_state,
            decision=decision,
            receiver_credited=False,
            sender_balance_after=avail_after,
            sender_held_after=held_after,
            receiver_balance_after=r_bal_before,
            hold_id=hold_id,
            honeypot_session_id=hp_session_id,
            sender_view=SenderObservableOutcome(
                transaction_id=tx_id,
                observable_status="pending",
                amount=req.amount,
                channel=req.channel.upper(),
                timestamp=tx_ts,
            ),
        )

    def release_held_transaction(self, sender_bank: str, transaction_id: str, actor: str = "OPERATOR") -> Dict[str, Any]:
        """Settles a previously held transaction (RELEASED) and credits receiver for real."""
        now_ts = datetime.now(timezone.utc).replace(tzinfo=None).replace(microsecond=0)
        with get_conn(sender_bank) as s_conn:
            with s_conn.cursor() as scur:
                scur.execute(
                    """
                    SELECT h.hold_id, h.account_id, h.amount, t.receiver_bank, t.receiver_account_id,
                           t.channel, t.tx_timestamp, t.device_ip
                    FROM lien_holds h
                    JOIN (
                        SELECT transaction_id, receiver_bank, receiver_account_id,
                               COALESCE(channel, transaction_type) AS channel,
                               COALESCE(ts, transaction_timestamp) AS tx_timestamp,
                               device_ip
                        FROM transactions
                    ) t ON t.transaction_id = h.transaction_id
                    WHERE h.transaction_id = %s AND h.status IN ('HELD', 'HELD_WATCH', 'HELD_SHADOW')
                    FOR UPDATE
                    """,
                    (transaction_id,),
                )
                row = scur.fetchone()
                if not row:
                    raise ValidationError(f"No active hold found for transaction {transaction_id} in {sender_bank}")
                hold_id, s_acc, amt, r_bank, r_acc, channel, _tx_ts, dev_ip = row
                amt = int(amt)

                scur.execute("SELECT current_balance, held_balance FROM accounts WHERE account_id = %s FOR UPDATE", (s_acc,))
                s_avail, s_held = map(int, scur.fetchone())
                if s_held < amt:
                    raise AccountingInvariantError(f"Held balance {s_held} < hold amount {amt}")
                held_after = s_held - amt
                scur.execute(
                    "UPDATE accounts SET held_balance = %s, updated_at = CURRENT_TIMESTAMP WHERE account_id = %s",
                    (held_after, s_acc),
                )
                scur.execute(
                    "UPDATE lien_holds SET status = 'RELEASED', resolved_at = %s, resolution_reason = 'Operator release -> settled' WHERE hold_id = %s",
                    (now_ts, hold_id),
                )
                scur.execute(
                    "UPDATE honeypot_sessions SET status = 'RELEASED', closed_at = %s WHERE transaction_id = %s AND status = 'HELD_SHADOW'",
                    (now_ts, transaction_id),
                )

                grp = f"GRP_REL_{transaction_id}"
                if r_bank == sender_bank:
                    with s_conn.cursor() as rcur:
                        rcur.execute("SELECT current_balance FROM accounts WHERE account_id = %s FOR UPDATE", (r_acc,))
                        r_before = int(rcur.fetchone()[0])
                        r_after = r_before + amt
                        rcur.execute(
                            "UPDATE accounts SET current_balance = %s, last_activity_at = %s, updated_at = CURRENT_TIMESTAMP WHERE account_id = %s",
                            (r_after, now_ts, r_acc),
                        )
                        rcur.execute(
                            """
                            INSERT INTO ledger_entries (
                                entry_id, transaction_id, tx_group_id, account_id, bank_name,
                                entry_side, ledger_bucket, amount, balance_after, description, created_at
                            ) VALUES
                                (%s, %s, %s, %s, %s, 'DEBIT', 'HOLD_ESCROW', %s, %s, 'Release escrow debit', %s),
                                (%s, %s, %s, %s, %s, 'CREDIT', 'AVAILABLE', %s, %s, 'Release credit receiver', %s)
                            """,
                            (
                                f"LED_{uuid.uuid4().hex[:14].upper()}", transaction_id, grp, s_acc, sender_bank, amt, held_after, now_ts,
                                f"LED_{uuid.uuid4().hex[:14].upper()}", transaction_id, grp, r_acc, r_bank, amt, r_after, now_ts,
                            ),
                        )
                        rcur.execute(
                            """
                            UPDATE transactions
                            SET lifecycle_state = 'RELEASED', transaction_status = 'RELEASED',
                                receiver_balance_after = %s, lien_status = 'LIEN_RELEASED'
                            WHERE transaction_id = %s
                            """,
                            (r_after, transaction_id),
                        )
                        update_account_behavior_profile_in_cur(
                            rcur, account_id=r_acc, bank_name=r_bank, amount=amt, tx_ts=now_ts,
                            channel=channel, role="RECEIVER", counterpart_token=tokenize_account(sender_bank, s_acc),
                            device_id=None, is_cross_bank=False,
                        )
                else:
                    scur.execute(
                        """
                        INSERT INTO ledger_entries (
                            entry_id, transaction_id, tx_group_id, account_id, bank_name,
                            entry_side, ledger_bucket, amount, balance_after, description, created_at
                        ) VALUES
                            (%s, %s, %s, %s, %s, 'DEBIT', 'HOLD_ESCROW', %s, %s, 'Release escrow debit', %s),
                            (%s, %s, %s, %s, %s, 'CREDIT', 'SETTLEMENT_CLEARING', %s, %s, 'Release clearing payable', %s)
                        """,
                        (
                            f"LED_{uuid.uuid4().hex[:14].upper()}", transaction_id, grp, s_acc, sender_bank, amt, held_after, now_ts,
                            f"LED_{uuid.uuid4().hex[:14].upper()}", transaction_id, grp, f"CLEARING_{sender_bank}", sender_bank, amt, amt, now_ts,
                        ),
                    )
                    with get_conn(r_bank) as r_conn:
                        with r_conn.cursor() as rcur:
                            rcur.execute("SELECT current_balance FROM accounts WHERE account_id = %s FOR UPDATE", (r_acc,))
                            r_before = int(rcur.fetchone()[0])
                            r_after = r_before + amt
                            rcur.execute(
                                "UPDATE accounts SET current_balance = %s, last_activity_at = %s, updated_at = CURRENT_TIMESTAMP WHERE account_id = %s",
                                (r_after, now_ts, r_acc),
                            )
                            rcur.execute(
                                """
                                INSERT INTO transactions (
                                    transaction_id, sender_account_id, sender_bank, receiver_account_id, receiver_bank,
                                    amount, transaction_timestamp, ts, transaction_type, channel,
                                    sender_balance_before, sender_balance_after, receiver_balance_before, receiver_balance_after,
                                    device_ip, location, recipient_is_new, transaction_status, lifecycle_state,
                                    counterpart_token, simulation_source
                                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'RELEASE', FALSE, 'RELEASED', 'RELEASED', %s, 'UNIFIED_PIPELINE')
                                ON CONFLICT (transaction_id) DO UPDATE SET lifecycle_state = 'RELEASED', receiver_balance_after = EXCLUDED.receiver_balance_after
                                """,
                                (
                                    transaction_id, s_acc, sender_bank, r_acc, r_bank, amt, now_ts, now_ts, channel, channel,
                                    s_avail + amt, s_avail, r_before, r_after, dev_ip or "Mobile:127.0.0.1",
                                    tokenize_account(sender_bank, s_acc),
                                ),
                            )
                            rcur.execute(
                                """
                                INSERT INTO ledger_entries (
                                    entry_id, transaction_id, tx_group_id, account_id, bank_name,
                                    entry_side, ledger_bucket, amount, balance_after, description, created_at
                                ) VALUES
                                    (%s, %s, %s, %s, %s, 'DEBIT', 'SETTLEMENT_CLEARING', %s, %s, 'Release clearing receivable', %s),
                                    (%s, %s, %s, %s, %s, 'CREDIT', 'AVAILABLE', %s, %s, 'Release credit receiver', %s)
                                """,
                                (
                                    f"LED_{uuid.uuid4().hex[:14].upper()}", transaction_id, grp, f"CLEARING_{r_bank}", r_bank, amt, amt, now_ts,
                                    f"LED_{uuid.uuid4().hex[:14].upper()}", transaction_id, grp, r_acc, r_bank, amt, r_after, now_ts,
                                ),
                            )
                            update_account_behavior_profile_in_cur(
                                rcur, account_id=r_acc, bank_name=r_bank, amount=amt, tx_ts=now_ts,
                                channel=channel, role="RECEIVER", counterpart_token=tokenize_account(sender_bank, s_acc),
                                device_id=None, is_cross_bank=True,
                            )
                    scur.execute(
                        "UPDATE transactions SET lifecycle_state = 'RELEASED', transaction_status = 'RELEASED', receiver_balance_after = %s, lien_status = 'LIEN_RELEASED' WHERE transaction_id = %s",
                        (r_after, transaction_id),
                    )

        with get_conn("CENTRAL") as c_conn:
            append_audit_log_with_conn(
                c_conn,
                actor=actor,
                action="TX_RELEASED_SETTLED",
                resource_type="TRANSACTION",
                resource_id=transaction_id,
                bank_scope="CONSORTIUM",
                payload={"hold_id": hold_id, "receiver_balance_after": r_after},
            )
        return {"transaction_id": transaction_id, "lifecycle_state": "RELEASED", "receiver_balance_after": r_after}

    def refund_held_transaction(self, sender_bank: str, transaction_id: str, actor: str = "OPERATOR") -> Dict[str, Any]:
        """Refunds escrowed funds from HOLD_ESCROW back to sender AVAILABLE balance (REFUNDED)."""
        now_ts = datetime.now(timezone.utc).replace(tzinfo=None).replace(microsecond=0)
        with get_conn(sender_bank) as s_conn:
            with s_conn.cursor() as scur:
                scur.execute(
                    """
                    SELECT hold_id, account_id, amount
                    FROM lien_holds
                    WHERE transaction_id = %s AND status IN ('HELD', 'HELD_WATCH', 'HELD_SHADOW')
                    FOR UPDATE
                    """,
                    (transaction_id,),
                )
                row = scur.fetchone()
                if not row:
                    raise ValidationError(f"No active hold found for {transaction_id} in {sender_bank}")
                hold_id, s_acc, amt = row[0], row[1], int(row[2])

                scur.execute("SELECT current_balance, held_balance FROM accounts WHERE account_id = %s FOR UPDATE", (s_acc,))
                avail_before, held_before = map(int, scur.fetchone())
                if held_before < amt:
                    raise AccountingInvariantError(f"Held balance {held_before} < {amt}")
                avail_after = avail_before + amt
                held_after = held_before - amt
                grp = f"GRP_REF_{transaction_id}"

                scur.execute(
                    "UPDATE accounts SET current_balance = %s, held_balance = %s, updated_at = CURRENT_TIMESTAMP WHERE account_id = %s",
                    (avail_after, held_after, s_acc),
                )
                scur.execute(
                    "UPDATE lien_holds SET status = 'REFUNDED', resolved_at = %s, resolution_reason = 'Refunded to sender' WHERE hold_id = %s",
                    (now_ts, hold_id),
                )
                scur.execute(
                    "UPDATE honeypot_sessions SET status = 'REFUNDED', closed_at = %s WHERE transaction_id = %s AND status = 'HELD_SHADOW'",
                    (now_ts, transaction_id),
                )
                scur.execute(
                    "UPDATE transactions SET lifecycle_state = 'REFUNDED', transaction_status = 'REFUNDED' WHERE transaction_id = %s",
                    (transaction_id,),
                )
                scur.execute(
                    """
                    INSERT INTO ledger_entries (
                        entry_id, transaction_id, tx_group_id, account_id, bank_name,
                        entry_side, ledger_bucket, amount, balance_after, description, created_at
                    ) VALUES
                        (%s, %s, %s, %s, %s, 'DEBIT', 'HOLD_ESCROW', %s, %s, 'Refund escrow debit', %s),
                        (%s, %s, %s, %s, %s, 'CREDIT', 'AVAILABLE', %s, %s, 'Refund credit sender', %s)
                    """,
                    (
                        f"LED_{uuid.uuid4().hex[:14].upper()}", transaction_id, grp, s_acc, sender_bank, amt, held_after, now_ts,
                        f"LED_{uuid.uuid4().hex[:14].upper()}", transaction_id, grp, s_acc, sender_bank, amt, avail_after, now_ts,
                    ),
                )

        with get_conn("CENTRAL") as c_conn:
            append_audit_log_with_conn(
                c_conn,
                actor=actor,
                action="TX_REFUNDED",
                resource_type="TRANSACTION",
                resource_id=transaction_id,
                bank_scope=sender_bank,
                payload={"hold_id": hold_id, "sender_balance_after": avail_after},
            )
        return {"transaction_id": transaction_id, "lifecycle_state": "REFUNDED", "sender_balance_after": avail_after}


GLOBAL_SUBMISSION_PIPELINE = UnifiedSubmissionPipeline()
