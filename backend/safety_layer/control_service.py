"""
Money-Safety Control Service:
Sole authorized controller for placing, releasing, reversing/refunding, and expiring
LIEN, WATCH (credit-with-lien), and HONEYPOT (shadow-routed) protections.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import psycopg2

from adsl_core.audit import append_audit_log_with_conn
from adsl_core.db import get_conn
from adsl_core.errors import AccountingInvariantError, AuthorizationError, NotFoundError, ValidationError
from adsl_core.ledger import update_account_behavior_profile_in_cur
from adsl_core.signing import tokenize_account

from .honeypot_shadow import activate_honeypot_trap, route_onward_to_shadow_ledger
from .suspense import ensure_bank_suspense_account, suspense_account_id
from .transitions import ACTIVE_HOLD_STATES, AUTHORIZED_CONTROL_ACTORS, record_safety_transition

DEFAULT_MAX_WATCH_EXPOSURE_CAP = 500_000
MAX_WATCH_DURATION_SECONDS = 86_400


def _assert_control_authorized(actor: str) -> str:
    norm = str(actor or "").strip().upper()
    if norm not in AUTHORIZED_CONTROL_ACTORS:
        raise AuthorizationError(
            f"Only the money-safety control service may release, refund, or expire holds (actor={actor!r})"
        )
    return norm


def _recompute_trapped_and_lien_flags(cur: psycopg2.extensions.cursor, bank_name: str, account_id: str) -> None:
    """Re-syncs receiver honeypot flag & sender account-lien flag after hold resolution."""
    cur.execute(
        """
        UPDATE accounts
        SET is_honeypot_trapped = (honeypot_illusory_balance > 0),
            updated_at = CURRENT_TIMESTAMP
        WHERE account_id = %s
        """,
        (account_id,),
    )


class MoneySafetyControlService:
    """Centralized control authority backing LIEN, WATCH, and HONEYPOT invariants."""

    def get_account_safety_balances(self, bank: str, account_id: str) -> Dict[str, Any]:
        b = bank.strip().upper()
        with get_conn(b) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT current_balance, held_balance,
                           COALESCE(watch_credited_balance, 0),
                           COALESCE(honeypot_illusory_balance, 0),
                           COALESCE(is_honeypot_trapped, FALSE),
                           COALESCE(account_lien_blocked, FALSE)
                    FROM accounts
                    WHERE account_id = %s
                    """,
                    (account_id,),
                )
                row = cur.fetchone()
                if not row:
                    raise NotFoundError(f"Account {account_id} not found in {b}")
                real_avail, held_bal, watch_bal, hp_bal, is_trapped, lien_blocked = (
                    int(row[0]),
                    int(row[1]),
                    int(row[2]),
                    int(row[3]),
                    bool(row[4]),
                    bool(row[5]),
                )
        return {
            "bank": b,
            "account_id": account_id,
            "real_available_balance": real_avail,
            "held_balance": held_bal,
            "watch_credited_balance": watch_bal,
            "honeypot_illusory_balance": hp_bal,
            "displayed_balance": real_avail + watch_bal + hp_bal,
            "withdrawable_balance": 0 if lien_blocked else real_avail,
            "is_honeypot_trapped": is_trapped,
            "account_lien_blocked": lien_blocked,
        }

    def check_outflow_or_trap(self, bank: str, account_id: str, amount: int, channel: str = "TRANSFER") -> str:
        """
        Verifies whether an outflow (withdrawal or transfer) from account_id is:
        - 'SHADOW_ROUTE' if account is trapped in an active honeypot
        - Raises ValidationError if blocked by LIEN or WATCH credit-with-lien
        - 'PERMITTED' otherwise
        """
        b = bank.strip().upper()
        with get_conn(b) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT current_balance,
                           COALESCE(watch_credited_balance, 0),
                           COALESCE(is_honeypot_trapped, FALSE),
                           COALESCE(account_lien_blocked, FALSE),
                           account_status
                    FROM accounts
                    WHERE account_id = %s
                    """,
                    (account_id,),
                )
                row = cur.fetchone()
                if not row:
                    raise ValidationError(f"Sender account {account_id} not found in {b}")
                real_avail, watch_bal, is_trapped, lien_blocked, acc_status = (
                    int(row[0]),
                    int(row[1]),
                    bool(row[2]),
                    bool(row[3]),
                    str(row[4]),
                )

                if is_trapped:
                    return "SHADOW_ROUTE"
                if acc_status != "ACTIVE":
                    raise ValidationError(f"Account {account_id} is not ACTIVE ({acc_status})")
                if lien_blocked:
                    raise ValidationError(
                        f"{channel.upper()} blocked by active LIEN on account {account_id}; only CONTROL_SERVICE can release or reverse"
                    )
                if real_avail < amount:
                    if real_avail + watch_bal >= amount and watch_bal > 0:
                        raise ValidationError(
                            f"{channel.upper()} blocked: {amount} requested uses {watch_bal} locked under WATCH credit-with-lien in {account_id}"
                        )
                    raise ValidationError(
                        f"Insufficient available balance in {account_id}: {real_avail} < {amount}"
                    )
        return "PERMITTED"

    def withdraw_funds(
        self,
        *,
        bank: str,
        account_id: str,
        amount: int,
        channel: str = "ATM",
        tx_ts: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Executes a real cash/ATM withdrawal only if neither LIEN/WATCH-blocked nor HONEYPOT-trapped."""
        if amount <= 0:
            raise ValidationError("Withdrawal amount must be > 0")
        b = bank.strip().upper()
        ref_ts = (tx_ts or datetime.now(timezone.utc).replace(tzinfo=None)).replace(microsecond=0)
        mode = self.check_outflow_or_trap(b, account_id, amount, channel=f"WITHDRAWAL_{channel}")
        if mode == "SHADOW_ROUTE":
            return route_onward_to_shadow_ledger(
                sender_bank=b,
                sender_account_id=account_id,
                receiver_bank=b,
                receiver_account_id=f"CASH_{channel.upper()}",
                amount=amount,
                channel=channel.upper(),
                tx_ts=ref_ts,
                propagate_trap_to_receiver=False,
            )

        tx_id = f"WDR_{uuid.uuid4().hex[:12].upper()}"
        grp = f"GRP_WDR_{tx_id}"
        with get_conn(b) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT current_balance FROM accounts WHERE account_id = %s FOR UPDATE",
                    (account_id,),
                )
                bal_before = int(cur.fetchone()[0])
                if bal_before < amount:
                    raise ValidationError(f"Insufficient withdrawable balance in {account_id}: {bal_before} < {amount}")
                bal_after = bal_before - amount
                cur.execute(
                    "UPDATE accounts SET current_balance = %s, last_activity_at = %s, updated_at = CURRENT_TIMESTAMP WHERE account_id = %s",
                    (bal_after, ref_ts, account_id),
                )
                cur.execute(
                    """
                    INSERT INTO ledger_entries (
                        entry_id, transaction_id, tx_group_id, account_id, bank_name,
                        entry_side, ledger_bucket, amount, balance_after, description, created_at
                    ) VALUES
                        (%s, %s, %s, %s, %s, 'DEBIT', 'AVAILABLE', %s, %s, 'Cash withdrawal debit', %s),
                        (%s, %s, %s, %s, %s, 'CREDIT', 'SETTLEMENT_CLEARING', %s, %s, 'Cash dispensed clearing', %s)
                    """,
                    (
                        f"LED_{uuid.uuid4().hex[:14].upper()}", tx_id, grp, account_id, b, amount, bal_after, ref_ts,
                        f"LED_{uuid.uuid4().hex[:14].upper()}", tx_id, grp, f"CASH_DISPENSE_{b}", b, amount, amount, ref_ts,
                    ),
                )
            conn.commit()
        return {
            "transaction_id": tx_id,
            "bank": b,
            "account_id": account_id,
            "amount": amount,
            "lifecycle_state": "WITHDRAWN",
            "balance_after": bal_after,
        }

    def set_account_lien_block(self, bank: str, account_id: str, blocked: bool, *, actor: str = "CONTROL_SERVICE", reason: str = "") -> Dict[str, Any]:
        norm_actor = _assert_control_authorized(actor)
        b = bank.strip().upper()
        with get_conn(b) as conn, get_conn("CENTRAL") as c_conn:
            with conn.cursor() as cur, c_conn.cursor() as ccur:
                cur.execute(
                    "UPDATE accounts SET account_lien_blocked = %s, updated_at = CURRENT_TIMESTAMP WHERE account_id = %s RETURNING account_lien_blocked",
                    (bool(blocked), account_id),
                )
                row = cur.fetchone()
                if not row:
                    raise NotFoundError(f"Account {account_id} not found in {b}")
                record_safety_transition(
                    cur,
                    transaction_id=f"ACC_{account_id}",
                    bank_name=b,
                    safety_mode="LIEN",
                    from_state="UNBLOCKED" if blocked else "BLOCKED",
                    to_state="BLOCKED" if blocked else "UNBLOCKED",
                    actor=norm_actor,
                    reason=reason or ("Control service placed account-level lien block" if blocked else "Control service lifted account lien block"),
                    amount=0,
                    central_cur=ccur,
                )
            conn.commit()
            c_conn.commit()
        return {"bank": b, "account_id": account_id, "account_lien_blocked": bool(blocked)}

    def place_safety_hold(
        self,
        *,
        transaction_id: str,
        sender_bank: str,
        sender_account_id: str,
        receiver_bank: str,
        receiver_account_id: str,
        amount: int,
        channel: str,
        decision: str,
        tx_ts: datetime,
        device_ip: str = "Mobile:103.21.45.10",
        device_id: Optional[str] = None,
        location: str = "Chennai",
        recipient_is_new: bool = False,
        simulation_source: str = "UNIFIED_PIPELINE",
        seed_tag: Optional[str] = None,
        hold_ttl_seconds: int = 3600,
        watch_duration_seconds: Optional[int] = None,
        max_watch_exposure_cap: int = DEFAULT_MAX_WATCH_EXPOSURE_CAP,
        block_sender_outflow: bool = False,
        actor: str = "CONTROL_SERVICE",
    ) -> Dict[str, Any]:
        """
        Moves sender funds to internal suspense via double-entry (`DEBIT AVAILABLE`, `CREDIT INTERNAL_SUSPENSE`):
        - LIEN -> HELD (optional account-level block; zero receiver credit)
        - WATCH -> HELD_WATCH (credit-with-lien on receiver up to hard max_watch_exposure_cap; escalates to LIEN if cap exceeded)
        - HONEYPOT -> HELD_SHADOW (receiver sees illusory credit & onward transfers route to SHADOW LEDGER)
        """
        norm_actor = _assert_control_authorized(actor)
        s_bank = sender_bank.strip().upper()
        r_bank = receiver_bank.strip().upper()
        dec = decision.strip().upper()
        if dec not in ("LIEN", "CHALLENGE", "WATCH", "HONEYPOT"):
            raise ValidationError(f"Invalid safety hold decision: {decision}")

        stepup_challenge = dec == "CHALLENGE"
        if stepup_challenge:
            dec = "LIEN"

        suspense_acc = suspense_account_id(s_bank)
        hold_id = f"HOLD_{uuid.uuid4().hex[:12].upper()}"
        sender_tok = tokenize_account(s_bank, sender_account_id)
        receiver_tok = tokenize_account(r_bank, receiver_account_id)
        effective_duration = int(watch_duration_seconds or hold_ttl_seconds)
        effective_duration = max(1, min(MAX_WATCH_DURATION_SECONDS, effective_duration))
        expires_at = tx_ts + timedelta(seconds=effective_duration)
        cap_escalated = False

        # Hard exposure cap enforcement for WATCH (fail-safe escalate to LIEN if breached)
        if dec == "WATCH":
            with get_conn(r_bank) as rchk:
                with rchk.cursor() as rcur:
                    rcur.execute(
                        "SELECT COALESCE(watch_credited_balance, 0), current_balance FROM accounts WHERE account_id = %s",
                        (receiver_account_id,),
                    )
                    rr = rcur.fetchone()
                    if not rr:
                        raise ValidationError(f"Receiver {receiver_account_id} not found in {r_bank}")
                    cur_watch = int(rr[0])
                    if cur_watch + int(amount) > int(max_watch_exposure_cap):
                        dec = "LIEN"
                        cap_escalated = True

        lifecycle_map = {"WATCH": "HELD_WATCH", "LIEN": "HELD", "HONEYPOT": "HELD_SHADOW"}
        tx_status_map = {"WATCH": "MONITORING", "LIEN": "LIEN_APPLIED", "HONEYPOT": "HONEYPOT"}
        lifecycle_state = lifecycle_map[dec]
        tx_status = tx_status_map[dec]
        tx_group_id = f"GRP_HOLD_{transaction_id}"
        hp_session_id: Optional[str] = None

        with get_conn(r_bank) as r_conn:
            with r_conn.cursor() as rcur:
                rcur.execute("SELECT current_balance FROM accounts WHERE account_id = %s", (receiver_account_id,))
                r_row = rcur.fetchone()
                if not r_row:
                    raise ValidationError(f"Receiver {receiver_account_id} not found in {r_bank}")
                r_bal_before = int(r_row[0])

        with get_conn(s_bank) as s_conn, get_conn("CENTRAL") as c_conn:
            with s_conn.cursor() as scur, c_conn.cursor() as ccur:
                ensure_bank_suspense_account(scur, s_bank)
                # Lock sender and suspense rows in deterministic sorted order
                lock_ids = sorted([sender_account_id, suspense_acc])
                scur.execute(
                    "SELECT account_id, current_balance, held_balance FROM accounts WHERE account_id = ANY(%s) ORDER BY account_id FOR UPDATE",
                    (lock_ids,),
                )
                locked = {r[0]: (int(r[1]), int(r[2])) for r in scur.fetchall()}
                if sender_account_id not in locked or suspense_acc not in locked:
                    raise ValidationError("Sender or suspense account missing during hold lock")
                avail_before, held_before = locked[sender_account_id]
                susp_before, _ = locked[suspense_acc]
                if avail_before < amount:
                    raise ValidationError(f"Insufficient available balance in {sender_account_id}: {avail_before} < {amount}")

                avail_after = avail_before - int(amount)
                held_after = held_before + int(amount)
                susp_after = susp_before + int(amount)

                scur.execute(
                    """
                    UPDATE accounts
                    SET current_balance = %s,
                        held_balance = %s,
                        account_lien_blocked = account_lien_blocked OR %s,
                        last_activity_at = %s,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE account_id = %s
                    """,
                    (avail_after, held_after, bool(block_sender_outflow and dec == "LIEN"), tx_ts, sender_account_id),
                )
                scur.execute(
                    """
                    UPDATE accounts
                    SET current_balance = %s, updated_at = CURRENT_TIMESTAMP
                    WHERE account_id = %s
                    """,
                    (susp_after, suspense_acc),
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
                        transaction_id, sender_account_id, s_bank, receiver_account_id, r_bank,
                        int(amount), tx_ts, tx_ts, channel.upper(), channel.upper(),
                        avail_before, avail_after, r_bal_before, r_bal_before,  # Receiver real balance NEVER changes here
                        device_ip, device_id, location, recipient_is_new,
                        tx_status, lifecycle_state, receiver_tok,
                        "ACTIVE" if dec == "HONEYPOT" else "NOT_TRANSFERRED",
                        "LIEN_APPLIED" if dec in ("LIEN", "WATCH") else "NO_LIEN",
                        simulation_source, seed_tag,
                    ),
                )
                hold_scope = (
                    "STEPUP_CHALLENGE"
                    if stepup_challenge
                    else ("WATCH_CREDIT_LIEN" if dec == "WATCH" else ("HONEYPOT_TRAP" if dec == "HONEYPOT" else ("ACCOUNT_LIEN" if block_sender_outflow else "TRANSACTION")))
                )
                scur.execute(
                    """
                    INSERT INTO lien_holds (
                        hold_id, transaction_id, account_id, bank_name, amount,
                        hold_type, status, suspense_account_id, receiver_bank, receiver_account_id,
                        hold_scope, max_exposure_cap, watch_duration_seconds,
                        blocks_withdrawal, blocks_transfer, control_owner,
                        expires_at, created_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, TRUE, TRUE, 'CONTROL_SERVICE', %s, %s)
                    """,
                    (
                        hold_id, transaction_id, sender_account_id, s_bank, int(amount),
                        dec, lifecycle_state, suspense_acc, r_bank, receiver_account_id,
                        hold_scope, int(max_watch_exposure_cap) if dec == "WATCH" else None,
                        effective_duration if dec == "WATCH" else None,
                        expires_at, tx_ts,
                    ),
                )
                scur.execute(
                    """
                    INSERT INTO ledger_entries (
                        entry_id, transaction_id, tx_group_id, account_id, bank_name,
                        entry_side, ledger_bucket, amount, balance_after, description, created_at
                    ) VALUES
                        (%s, %s, %s, %s, %s, 'DEBIT', 'AVAILABLE', %s, %s, %s, %s),
                        (%s, %s, %s, %s, %s, 'CREDIT', 'INTERNAL_SUSPENSE', %s, %s, %s, %s)
                    """,
                    (
                        f"LED_{uuid.uuid4().hex[:14].upper()}", transaction_id, tx_group_id, sender_account_id, s_bank,
                        int(amount), avail_after, f"{dec} hold to internal suspense", tx_ts,
                        f"LED_{uuid.uuid4().hex[:14].upper()}", transaction_id, tx_group_id, suspense_acc, s_bank,
                        int(amount), susp_after, f"Suspense lock {hold_id} for {dec}", tx_ts,
                    ),
                )
                update_account_behavior_profile_in_cur(
                    scur,
                    account_id=sender_account_id,
                    bank_name=s_bank,
                    amount=int(amount),
                    tx_ts=tx_ts,
                    channel=channel.upper(),
                    role="SENDER",
                    counterpart_token=receiver_tok,
                    device_id=device_id,
                    is_cross_bank=(s_bank != r_bank),
                )

                if dec == "WATCH":
                    if r_bank == s_bank:
                        scur.execute(
                            "UPDATE accounts SET watch_credited_balance = watch_credited_balance + %s, updated_at = CURRENT_TIMESTAMP WHERE account_id = %s",
                            (int(amount), receiver_account_id),
                        )
                    else:
                        with get_conn(r_bank) as r_conn:
                            with r_conn.cursor() as rcur:
                                rcur.execute(
                                    "UPDATE accounts SET watch_credited_balance = watch_credited_balance + %s, updated_at = CURRENT_TIMESTAMP WHERE account_id = %s",
                                    (int(amount), receiver_account_id),
                                )
                            r_conn.commit()
                    record_safety_transition(
                        scur,
                        transaction_id=transaction_id,
                        bank_name=s_bank,
                        safety_mode="WATCH",
                        from_state="SCORING",
                        to_state="HELD_WATCH",
                        actor=norm_actor,
                        reason=f"WATCH credit-with-lien placed in {suspense_acc} (cap={max_watch_exposure_cap}, ttl={effective_duration}s)",
                        amount=int(amount),
                        hold_id=hold_id,
                        metadata={"max_exposure_cap": max_watch_exposure_cap, "watch_duration_seconds": effective_duration},
                        ts=tx_ts,
                        central_cur=ccur,
                    )
                elif dec == "LIEN":
                    record_safety_transition(
                        scur,
                        transaction_id=transaction_id,
                        bank_name=s_bank,
                        safety_mode="LIEN",
                        from_state="SCORING",
                        to_state="HELD",
                        actor=norm_actor,
                        reason="WATCH exposure cap exceeded -> fail-safe escalated to LIEN" if cap_escalated else "LIEN placed via internal suspense",
                        amount=int(amount),
                        hold_id=hold_id,
                        metadata={"suspense_account_id": suspense_acc, "cap_escalated": cap_escalated},
                        ts=tx_ts,
                        central_cur=ccur,
                    )
                elif dec == "HONEYPOT":
                    if r_bank == s_bank:
                        hp_session_id = activate_honeypot_trap(
                            scur=scur, rcur=scur, ccur=ccur,
                            transaction_id=transaction_id, hold_id=hold_id,
                            sender_bank=s_bank, sender_account_id=sender_account_id,
                            receiver_bank=r_bank, receiver_account_id=receiver_account_id,
                            amount=int(amount), channel=channel, tx_ts=tx_ts, expires_at=expires_at,
                            actor=norm_actor,
                        )
                    else:
                        with get_conn(r_bank) as r_conn:
                            with r_conn.cursor() as rcur:
                                hp_session_id = activate_honeypot_trap(
                                    scur=scur, rcur=rcur, ccur=ccur,
                                    transaction_id=transaction_id, hold_id=hold_id,
                                    sender_bank=s_bank, sender_account_id=sender_account_id,
                                    receiver_bank=r_bank, receiver_account_id=receiver_account_id,
                                    amount=int(amount), channel=channel, tx_ts=tx_ts, expires_at=expires_at,
                                    actor=norm_actor,
                                )
                            r_conn.commit()

                append_audit_log_with_conn(
                    c_conn,
                    actor=norm_actor,
                    action=f"TX_{lifecycle_state}",
                    resource_type="TRANSACTION",
                    resource_id=transaction_id,
                    bank_scope=s_bank,
                    payload={
                        "hold_id": hold_id,
                        "decision": dec,
                        "suspense_account_id": suspense_acc,
                        "amount": int(amount),
                        "honeypot_session_id": hp_session_id,
                        "cap_escalated": cap_escalated,
                    },
                )
            s_conn.commit()
            c_conn.commit()

        return {
            "transaction_id": transaction_id,
            "hold_id": hold_id,
            "honeypot_session_id": hp_session_id,
            "decision": dec,
            "lifecycle_state": lifecycle_state,
            "suspense_account_id": suspense_acc,
            "suspense_balance_after": susp_after,
            "sender_balance_after": avail_after,
            "sender_held_after": held_after,
            "receiver_balance_after": r_bal_before,
            "expires_at": expires_at,
            "cap_escalated": cap_escalated,
        }

    def release_to_receiver(
        self,
        sender_bank: str,
        transaction_id: str,
        *,
        actor: str = "CONTROL_SERVICE",
        reason: str = "Control service clearance -> released to receiver",
    ) -> Dict[str, Any]:
        """Settles an active HELD/HELD_WATCH/HELD_SHADOW hold from suspense to the receiver (RELEASED_TO_RECEIVER)."""
        norm_actor = _assert_control_authorized(actor)
        s_bank = sender_bank.strip().upper()
        suspense_acc = suspense_account_id(s_bank)
        now_ts = datetime.now(timezone.utc).replace(tzinfo=None).replace(microsecond=0)

        with get_conn(s_bank) as s_conn, get_conn("CENTRAL") as c_conn:
            with s_conn.cursor() as scur, c_conn.cursor() as ccur:
                scur.execute(
                    """
                    SELECT h.hold_id, h.account_id, h.amount, h.hold_type, h.status, h.hold_scope,
                           COALESCE(h.receiver_bank, t.receiver_bank),
                           COALESCE(h.receiver_account_id, t.receiver_account_id),
                           COALESCE(t.channel, t.transaction_type, 'IMPS'),
                           t.device_ip
                    FROM lien_holds h
                    JOIN transactions t ON t.transaction_id = h.transaction_id
                    WHERE h.transaction_id = %s AND h.status = ANY(%s)
                    FOR UPDATE OF h
                    """,
                    (transaction_id, list(ACTIVE_HOLD_STATES)),
                )
                row = scur.fetchone()
                if not row:
                    raise NotFoundError(f"No active hold found for transaction {transaction_id} in {s_bank}")
                hold_id, s_acc, amt, hold_type, from_state, hold_scope, r_bank, r_acc, channel, dev_ip = row
                amt = int(amt)
                r_bank = str(r_bank).upper()

                ensure_bank_suspense_account(scur, s_bank)
                lock_ids = sorted([s_acc, suspense_acc] + ([r_acc] if r_bank == s_bank else []))
                scur.execute(
                    "SELECT account_id, current_balance, held_balance FROM accounts WHERE account_id = ANY(%s) ORDER BY account_id FOR UPDATE",
                    (lock_ids,),
                )
                locked = {r[0]: (int(r[1]), int(r[2])) for r in scur.fetchall()}
                s_avail, s_held = locked[s_acc]
                susp_bal, _ = locked[suspense_acc]
                if s_held < amt or susp_bal < amt:
                    raise AccountingInvariantError(f"Suspense/held mismatch: held={s_held}, suspense={susp_bal}, amt={amt}")

                held_after = s_held - amt
                susp_after = susp_bal - amt
                scur.execute(
                    """
                    UPDATE accounts
                    SET held_balance = %s,
                        account_lien_blocked = CASE WHEN %s = 'ACCOUNT_LIEN' THEN FALSE ELSE account_lien_blocked END,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE account_id = %s
                    """,
                    (held_after, hold_scope, s_acc),
                )
                scur.execute(
                    "UPDATE accounts SET current_balance = %s, updated_at = CURRENT_TIMESTAMP WHERE account_id = %s",
                    (susp_after, suspense_acc),
                )
                scur.execute(
                    "UPDATE lien_holds SET status = 'RELEASED_TO_RECEIVER', resolved_at = %s, resolution_reason = %s WHERE hold_id = %s",
                    (now_ts, reason, hold_id),
                )
                scur.execute(
                    "UPDATE honeypot_sessions SET status = 'RELEASED_TO_RECEIVER', closed_at = %s WHERE transaction_id = %s AND status = 'HELD_SHADOW'",
                    (now_ts, transaction_id),
                )

                grp = f"GRP_REL_{transaction_id}"
                if r_bank == s_bank:
                    r_before = locked[r_acc][0]
                    r_after = r_before + amt
                    scur.execute(
                        """
                        UPDATE accounts
                        SET current_balance = %s,
                            watch_credited_balance = CASE WHEN %s = 'WATCH' THEN GREATEST(0, watch_credited_balance - %s) ELSE watch_credited_balance END,
                            honeypot_illusory_balance = CASE WHEN %s = 'HONEYPOT' THEN GREATEST(0, honeypot_illusory_balance - %s) ELSE honeypot_illusory_balance END,
                            last_activity_at = %s,
                            updated_at = CURRENT_TIMESTAMP
                        WHERE account_id = %s
                        """,
                        (r_after, hold_type, amt, hold_type, amt, now_ts, r_acc),
                    )
                    _recompute_trapped_and_lien_flags(scur, r_bank, r_acc)
                    scur.execute(
                        """
                        INSERT INTO ledger_entries (
                            entry_id, transaction_id, tx_group_id, account_id, bank_name,
                            entry_side, ledger_bucket, amount, balance_after, description, created_at
                        ) VALUES
                            (%s, %s, %s, %s, %s, 'DEBIT', 'INTERNAL_SUSPENSE', %s, %s, 'Release suspense debit', %s),
                            (%s, %s, %s, %s, %s, 'CREDIT', 'AVAILABLE', %s, %s, 'Release credit receiver', %s)
                        """,
                        (
                            f"LED_{uuid.uuid4().hex[:14].upper()}", transaction_id, grp, suspense_acc, s_bank, amt, susp_after, now_ts,
                            f"LED_{uuid.uuid4().hex[:14].upper()}", transaction_id, grp, r_acc, r_bank, amt, r_after, now_ts,
                        ),
                    )
                    scur.execute(
                        """
                        UPDATE transactions
                        SET lifecycle_state = 'RELEASED_TO_RECEIVER', transaction_status = 'RELEASED',
                            receiver_balance_after = %s, lien_status = 'LIEN_RELEASED'
                        WHERE transaction_id = %s
                        """,
                        (r_after, transaction_id),
                    )
                    update_account_behavior_profile_in_cur(
                        scur, account_id=r_acc, bank_name=r_bank, amount=amt, tx_ts=now_ts,
                        channel=channel, role="RECEIVER", counterpart_token=tokenize_account(s_bank, s_acc),
                        device_id=None, is_cross_bank=False,
                    )
                else:
                    scur.execute(
                        """
                        INSERT INTO ledger_entries (
                            entry_id, transaction_id, tx_group_id, account_id, bank_name,
                            entry_side, ledger_bucket, amount, balance_after, description, created_at
                        ) VALUES
                            (%s, %s, %s, %s, %s, 'DEBIT', 'INTERNAL_SUSPENSE', %s, %s, 'Release suspense debit', %s),
                            (%s, %s, %s, %s, %s, 'CREDIT', 'SETTLEMENT_CLEARING', %s, %s, 'Release clearing payable', %s)
                        """,
                        (
                            f"LED_{uuid.uuid4().hex[:14].upper()}", transaction_id, grp, suspense_acc, s_bank, amt, susp_after, now_ts,
                            f"LED_{uuid.uuid4().hex[:14].upper()}", transaction_id, grp, f"CLEARING_{s_bank}", s_bank, amt, amt, now_ts,
                        ),
                    )
                    with get_conn(r_bank) as r_conn:
                        with r_conn.cursor() as rcur:
                            rcur.execute("SELECT current_balance FROM accounts WHERE account_id = %s FOR UPDATE", (r_acc,))
                            r_before = int(rcur.fetchone()[0])
                            r_after = r_before + amt
                            rcur.execute(
                                """
                                UPDATE accounts
                                SET current_balance = %s,
                                    watch_credited_balance = CASE WHEN %s = 'WATCH' THEN GREATEST(0, watch_credited_balance - %s) ELSE watch_credited_balance END,
                                    honeypot_illusory_balance = CASE WHEN %s = 'HONEYPOT' THEN GREATEST(0, honeypot_illusory_balance - %s) ELSE honeypot_illusory_balance END,
                                    last_activity_at = %s,
                                    updated_at = CURRENT_TIMESTAMP
                                WHERE account_id = %s
                                """,
                                (r_after, hold_type, amt, hold_type, amt, now_ts, r_acc),
                            )
                            _recompute_trapped_and_lien_flags(rcur, r_bank, r_acc)
                            rcur.execute(
                                """
                                INSERT INTO transactions (
                                    transaction_id, sender_account_id, sender_bank, receiver_account_id, receiver_bank,
                                    amount, transaction_timestamp, ts, transaction_type, channel,
                                    sender_balance_before, sender_balance_after, receiver_balance_before, receiver_balance_after,
                                    device_ip, location, recipient_is_new, transaction_status, lifecycle_state,
                                    counterpart_token, simulation_source
                                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'RELEASE', FALSE, 'RELEASED', 'RELEASED_TO_RECEIVER', %s, 'UNIFIED_PIPELINE')
                                ON CONFLICT (transaction_id) DO UPDATE SET lifecycle_state = 'RELEASED_TO_RECEIVER', receiver_balance_after = EXCLUDED.receiver_balance_after
                                """,
                                (
                                    transaction_id, s_acc, s_bank, r_acc, r_bank, amt, now_ts, now_ts, channel, channel,
                                    s_avail + amt, s_avail, r_before, r_after, dev_ip or "Mobile:127.0.0.1",
                                    tokenize_account(s_bank, s_acc),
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
                                channel=channel, role="RECEIVER", counterpart_token=tokenize_account(s_bank, s_acc),
                                device_id=None, is_cross_bank=True,
                            )
                        r_conn.commit()
                    scur.execute(
                        "UPDATE transactions SET lifecycle_state = 'RELEASED_TO_RECEIVER', transaction_status = 'RELEASED', receiver_balance_after = %s, lien_status = 'LIEN_RELEASED' WHERE transaction_id = %s",
                        (r_after, transaction_id),
                    )

                record_safety_transition(
                    scur,
                    transaction_id=transaction_id,
                    bank_name=s_bank,
                    safety_mode=hold_type,
                    from_state=from_state,
                    to_state="RELEASED_TO_RECEIVER",
                    actor=norm_actor,
                    reason=reason,
                    amount=amt,
                    hold_id=hold_id,
                    central_cur=ccur,
                )
                append_audit_log_with_conn(
                    c_conn,
                    actor=norm_actor,
                    action="TX_RELEASED_TO_RECEIVER",
                    resource_type="TRANSACTION",
                    resource_id=transaction_id,
                    bank_scope="CONSORTIUM",
                    payload={"hold_id": hold_id, "receiver_balance_after": r_after},
                )
            s_conn.commit()
            c_conn.commit()

        return {"transaction_id": transaction_id, "hold_id": hold_id, "lifecycle_state": "RELEASED_TO_RECEIVER", "receiver_balance_after": r_after}

    def refund_to_sender(
        self,
        sender_bank: str,
        transaction_id: str,
        *,
        actor: str = "CONTROL_SERVICE",
        reason: str = "Control service reversed hold -> refunded to sender",
    ) -> Dict[str, Any]:
        """Reverses an active hold from suspense back to the sender (REFUNDED_TO_SENDER)."""
        norm_actor = _assert_control_authorized(actor)
        s_bank = sender_bank.strip().upper()
        suspense_acc = suspense_account_id(s_bank)
        now_ts = datetime.now(timezone.utc).replace(tzinfo=None).replace(microsecond=0)

        with get_conn(s_bank) as s_conn, get_conn("CENTRAL") as c_conn:
            with s_conn.cursor() as scur, c_conn.cursor() as ccur:
                scur.execute(
                    """
                    SELECT h.hold_id, h.account_id, h.amount, h.hold_type, h.status, h.hold_scope,
                           COALESCE(h.receiver_bank, t.receiver_bank),
                           COALESCE(h.receiver_account_id, t.receiver_account_id)
                    FROM lien_holds h
                    LEFT JOIN transactions t ON t.transaction_id = h.transaction_id
                    WHERE h.transaction_id = %s AND h.status = ANY(%s)
                    FOR UPDATE OF h
                    """,
                    (transaction_id, list(ACTIVE_HOLD_STATES)),
                )
                row = scur.fetchone()
                if not row:
                    raise NotFoundError(f"No active hold found for {transaction_id} in {s_bank}")
                hold_id, s_acc, amt, hold_type, from_state, hold_scope, r_bank, r_acc = row
                amt = int(amt)
                r_bank = str(r_bank or s_bank).upper()

                ensure_bank_suspense_account(scur, s_bank)
                lock_ids = sorted([s_acc, suspense_acc] + ([r_acc] if r_acc and r_bank == s_bank and r_acc not in (s_acc, suspense_acc) else []))
                scur.execute(
                    "SELECT account_id, current_balance, held_balance FROM accounts WHERE account_id = ANY(%s) ORDER BY account_id FOR UPDATE",
                    (lock_ids,),
                )
                locked = {r[0]: (int(r[1]), int(r[2])) for r in scur.fetchall()}
                avail_before, held_before = locked[s_acc]
                susp_before, _ = locked[suspense_acc]
                if held_before < amt or susp_before < amt:
                    raise AccountingInvariantError(f"Suspense/held mismatch on refund: held={held_before}, suspense={susp_before}, amt={amt}")

                avail_after = avail_before + amt
                held_after = held_before - amt
                susp_after = susp_before - amt
                grp = f"GRP_REF_{transaction_id}"

                scur.execute(
                    """
                    UPDATE accounts
                    SET current_balance = %s, held_balance = %s,
                        account_lien_blocked = CASE WHEN %s = 'ACCOUNT_LIEN' THEN FALSE ELSE account_lien_blocked END,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE account_id = %s
                    """,
                    (avail_after, held_after, hold_scope, s_acc),
                )
                scur.execute("UPDATE accounts SET current_balance = %s, updated_at = CURRENT_TIMESTAMP WHERE account_id = %s", (susp_after, suspense_acc))
                scur.execute(
                    "UPDATE lien_holds SET status = 'REFUNDED_TO_SENDER', resolved_at = %s, resolution_reason = %s WHERE hold_id = %s",
                    (now_ts, reason, hold_id),
                )
                scur.execute(
                    "UPDATE honeypot_sessions SET status = 'REFUNDED_TO_SENDER', closed_at = %s WHERE transaction_id = %s AND status = 'HELD_SHADOW'",
                    (now_ts, transaction_id),
                )
                scur.execute(
                    "UPDATE transactions SET lifecycle_state = 'REFUNDED_TO_SENDER', transaction_status = 'REFUNDED' WHERE transaction_id = %s",
                    (transaction_id,),
                )
                scur.execute(
                    """
                    INSERT INTO ledger_entries (
                        entry_id, transaction_id, tx_group_id, account_id, bank_name,
                        entry_side, ledger_bucket, amount, balance_after, description, created_at
                    ) VALUES
                        (%s, %s, %s, %s, %s, 'DEBIT', 'INTERNAL_SUSPENSE', %s, %s, 'Refund suspense debit', %s),
                        (%s, %s, %s, %s, %s, 'CREDIT', 'AVAILABLE', %s, %s, 'Refund credit sender', %s)
                    """,
                    (
                        f"LED_{uuid.uuid4().hex[:14].upper()}", transaction_id, grp, suspense_acc, s_bank, amt, susp_after, now_ts,
                        f"LED_{uuid.uuid4().hex[:14].upper()}", transaction_id, grp, s_acc, s_bank, amt, avail_after, now_ts,
                    ),
                )

                # Clear receiver watch credit-with-lien or illusory honeypot balance
                if r_acc:
                    if r_bank == s_bank:
                        scur.execute(
                            """
                            UPDATE accounts
                            SET watch_credited_balance = CASE WHEN %s = 'WATCH' THEN GREATEST(0, watch_credited_balance - %s) ELSE watch_credited_balance END,
                                honeypot_illusory_balance = CASE WHEN %s = 'HONEYPOT' THEN GREATEST(0, honeypot_illusory_balance - %s) ELSE honeypot_illusory_balance END,
                                updated_at = CURRENT_TIMESTAMP
                            WHERE account_id = %s
                            """,
                            (hold_type, amt, hold_type, amt, r_acc),
                        )
                        _recompute_trapped_and_lien_flags(scur, r_bank, r_acc)
                    else:
                        with get_conn(r_bank) as r_conn:
                            with r_conn.cursor() as rcur:
                                rcur.execute(
                                    """
                                    UPDATE accounts
                                    SET watch_credited_balance = CASE WHEN %s = 'WATCH' THEN GREATEST(0, watch_credited_balance - %s) ELSE watch_credited_balance END,
                                        honeypot_illusory_balance = CASE WHEN %s = 'HONEYPOT' THEN GREATEST(0, honeypot_illusory_balance - %s) ELSE honeypot_illusory_balance END,
                                        updated_at = CURRENT_TIMESTAMP
                                    WHERE account_id = %s
                                    """,
                                    (hold_type, amt, hold_type, amt, r_acc),
                                )
                                _recompute_trapped_and_lien_flags(rcur, r_bank, r_acc)
                            r_conn.commit()

                record_safety_transition(
                    scur,
                    transaction_id=transaction_id,
                    bank_name=s_bank,
                    safety_mode=hold_type,
                    from_state=from_state,
                    to_state="REFUNDED_TO_SENDER",
                    actor=norm_actor,
                    reason=reason,
                    amount=amt,
                    hold_id=hold_id,
                    central_cur=ccur,
                )
                append_audit_log_with_conn(
                    c_conn,
                    actor=norm_actor,
                    action="TX_REFUNDED_TO_SENDER",
                    resource_type="TRANSACTION",
                    resource_id=transaction_id,
                    bank_scope=s_bank,
                    payload={"hold_id": hold_id, "sender_balance_after": avail_after},
                )
            s_conn.commit()
            c_conn.commit()

        return {"transaction_id": transaction_id, "hold_id": hold_id, "lifecycle_state": "REFUNDED_TO_SENDER", "sender_balance_after": avail_after}

    def expire_due_holds_in_conn(
        self,
        conn: psycopg2.extensions.connection,
        *,
        bank_name: Optional[str] = None,
        as_of_ts: Optional[datetime] = None,
        actor: str = "SYSTEM_TIMEOUT",
        central_conn: Optional[psycopg2.extensions.connection] = None,
    ) -> List[str]:
        """Timeout invariant inside caller-provided bank connection: defaults to EXPIRED_REFUND via double-entry."""
        norm_actor = _assert_control_authorized(actor)
        ref_ts = as_of_ts or datetime.now(timezone.utc).replace(tzinfo=None).replace(microsecond=0)
        refunded_ids: List[str] = []

        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT hold_id, transaction_id, account_id, bank_name, amount, hold_type, status, hold_scope,
                       suspense_account_id, receiver_bank, receiver_account_id
                FROM lien_holds
                WHERE status = ANY(%s) AND expires_at <= %s
                FOR UPDATE
                """,
                (list(ACTIVE_HOLD_STATES), ref_ts),
            )
            due_rows = cur.fetchall()
            ccur = central_conn.cursor() if central_conn is not None else None
            try:
                for hold_id, tx_id, s_acc, h_bank, amount, hold_type, from_state, hold_scope, susp_col, r_bank, r_acc in due_rows:
                    b = str(bank_name or h_bank).upper()
                    susp_acc = susp_col or suspense_account_id(b)
                    ensure_bank_suspense_account(cur, b)
                    lock_ids = sorted([s_acc, susp_acc])
                    cur.execute(
                        "SELECT account_id, current_balance, held_balance FROM accounts WHERE account_id = ANY(%s) ORDER BY account_id FOR UPDATE",
                        (lock_ids,),
                    )
                    locked = {r[0]: (int(r[1]), int(r[2])) for r in cur.fetchall()}
                    if s_acc not in locked or susp_acc not in locked:
                        continue
                    avail_before, held_before = locked[s_acc]
                    susp_before, _ = locked[susp_acc]
                    refund_amt = min(int(amount), held_before)
                    if refund_amt <= 0:
                        continue

                    # Back-compat if legacy row held without suspense deposit
                    use_suspense = susp_before >= refund_amt
                    avail_after = avail_before + refund_amt
                    held_after = held_before - refund_amt
                    susp_after = (susp_before - refund_amt) if use_suspense else susp_before
                    grp = f"GRP_EXPIRE_{hold_id}"

                    cur.execute(
                        """
                        UPDATE accounts
                        SET current_balance = %s, held_balance = %s,
                            account_lien_blocked = CASE WHEN %s = 'ACCOUNT_LIEN' THEN FALSE ELSE account_lien_blocked END,
                            updated_at = CURRENT_TIMESTAMP
                        WHERE account_id = %s
                        """,
                        (avail_after, held_after, hold_scope, s_acc),
                    )
                    if use_suspense:
                        cur.execute("UPDATE accounts SET current_balance = %s, updated_at = CURRENT_TIMESTAMP WHERE account_id = %s", (susp_after, susp_acc))
                    cur.execute(
                        "UPDATE lien_holds SET status = 'EXPIRED_REFUND', resolved_at = %s, resolution_reason = 'TTL timeout expired: defaulted to EXPIRED_REFUND' WHERE hold_id = %s",
                        (ref_ts, hold_id),
                    )
                    cur.execute(
                        "UPDATE honeypot_sessions SET status = 'EXPIRED_REFUND', closed_at = %s WHERE transaction_id = %s AND status = 'HELD_SHADOW'",
                        (ref_ts, tx_id),
                    )
                    cur.execute(
                        "UPDATE transactions SET lifecycle_state = 'EXPIRED_REFUND', transaction_status = 'REFUNDED' WHERE transaction_id = %s",
                        (tx_id,),
                    )

                    src_acc = susp_acc if use_suspense else s_acc
                    src_bucket = "INTERNAL_SUSPENSE" if use_suspense else "HOLD_ESCROW"
                    src_after = susp_after if use_suspense else held_after
                    cur.execute(
                        """
                        INSERT INTO ledger_entries (
                            entry_id, transaction_id, tx_group_id, account_id, bank_name,
                            entry_side, ledger_bucket, amount, balance_after, description, created_at
                        ) VALUES
                            (%s, %s, %s, %s, %s, 'DEBIT', %s, %s, %s, %s, %s),
                            (%s, %s, %s, %s, %s, 'CREDIT', 'AVAILABLE', %s, %s, %s, %s)
                        """,
                        (
                            f"LED_{uuid.uuid4().hex[:14].upper()}", tx_id, grp, src_acc, b, src_bucket, refund_amt, src_after, f"Timeout release {hold_id}", ref_ts,
                            f"LED_{uuid.uuid4().hex[:14].upper()}", tx_id, grp, s_acc, b, refund_amt, avail_after, f"Timeout default EXPIRED_REFUND {hold_id}", ref_ts,
                        ),
                    )

                    if r_acc:
                        rb = str(r_bank or b).upper()
                        if rb == b:
                            cur.execute(
                                """
                                UPDATE accounts
                                SET watch_credited_balance = CASE WHEN %s = 'WATCH' THEN GREATEST(0, watch_credited_balance - %s) ELSE watch_credited_balance END,
                                    honeypot_illusory_balance = CASE WHEN %s = 'HONEYPOT' THEN GREATEST(0, honeypot_illusory_balance - %s) ELSE honeypot_illusory_balance END,
                                    updated_at = CURRENT_TIMESTAMP
                                WHERE account_id = %s
                                """,
                                (hold_type, refund_amt, hold_type, refund_amt, r_acc),
                            )
                            _recompute_trapped_and_lien_flags(cur, rb, r_acc)
                        else:
                            with get_conn(rb) as r_conn:
                                with r_conn.cursor() as rcur:
                                    rcur.execute(
                                        """
                                        UPDATE accounts
                                        SET watch_credited_balance = CASE WHEN %s = 'WATCH' THEN GREATEST(0, watch_credited_balance - %s) ELSE watch_credited_balance END,
                                            honeypot_illusory_balance = CASE WHEN %s = 'HONEYPOT' THEN GREATEST(0, honeypot_illusory_balance - %s) ELSE honeypot_illusory_balance END,
                                            updated_at = CURRENT_TIMESTAMP
                                        WHERE account_id = %s
                                        """,
                                        (hold_type, refund_amt, hold_type, refund_amt, r_acc),
                                    )
                                    _recompute_trapped_and_lien_flags(rcur, rb, r_acc)
                                r_conn.commit()

                    record_safety_transition(
                        cur,
                        transaction_id=tx_id,
                        bank_name=b,
                        safety_mode=hold_type,
                        from_state=from_state,
                        to_state="EXPIRED_REFUND",
                        actor=norm_actor,
                        reason="Hold TTL expired: automatically defaulted to EXPIRED_REFUND",
                        amount=refund_amt,
                        hold_id=hold_id,
                        ts=ref_ts,
                        central_cur=ccur,
                    )
                    refunded_ids.append(hold_id)
            finally:
                if ccur is not None:
                    ccur.close()

        conn.commit()
        if central_conn is not None:
            central_conn.commit()
        return refunded_ids

    def expire_due_holds(
        self,
        *,
        bank: Optional[str] = None,
        as_of_ts: Optional[datetime] = None,
        actor: str = "SYSTEM_TIMEOUT",
    ) -> Dict[str, List[str]]:
        banks = [bank.strip().upper()] if bank else ["SBI", "AXIS", "IOB"]
        results: Dict[str, List[str]] = {}
        with get_conn("CENTRAL") as c_conn:
            for b in banks:
                with get_conn(b) as b_conn:
                    results[b] = self.expire_due_holds_in_conn(
                        b_conn, bank_name=b, as_of_ts=as_of_ts, actor=actor, central_conn=c_conn
                    )
        return results


CONTROL_SERVICE = MoneySafetyControlService()
