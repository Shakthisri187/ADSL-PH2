"""
Double-entry ledger accounting, hold/timeout invariants (defaulting to refund),
and incremental per-account rolling behavior profile updates.
"""

from __future__ import annotations

import json
import math
import uuid
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import psycopg2

from .signing import tokenize_account


def _gen_entry_id() -> str:
    return f"LED_{uuid.uuid4().hex[:14].upper()}"


def update_account_behavior_profile_in_cur(
    cur: psycopg2.extensions.cursor,
    *,
    account_id: str,
    bank_name: str,
    amount: int,
    tx_ts: datetime,
    channel: str,
    role: str,
    counterpart_token: str,
    device_id: Optional[str],
    is_cross_bank: bool,
) -> None:
    """
    Incrementally updates rolling account_behavior_profile after a settled/recorded transaction.
    Uses Welford's online algorithm for mean/variance and maintains bounded unique sets
    plus rolling window counts. Never reads ground-truth labels.
    """
    cur.execute(
        """
        SELECT tx_count_total, sent_count, received_count, total_sent, total_received,
               rolling_avg_amount, rolling_m2_amount, rolling_max_amount,
               avg_pass_through_seconds, night_tx_count, upi_count, cash_like_count,
               cross_bank_count, seen_counterparts, seen_senders, seen_receivers,
               seen_devices, last_inflow_ts, last_tx_ts
        FROM account_behavior_profile
        WHERE account_id = %s
        FOR UPDATE
        """,
        (account_id,),
    )
    row = cur.fetchone()
    if row is None:
        cur.execute(
            """
            INSERT INTO account_behavior_profile (account_id, bank_name)
            VALUES (%s, %s)
            ON CONFLICT (account_id) DO NOTHING
            """,
            (account_id, bank_name),
        )
        tx_total = 0
        sent_cnt = 0
        recv_cnt = 0
        total_sent = 0
        total_recv = 0
        avg_amt = 0.0
        m2_amt = 0.0
        max_amt = 0
        avg_pt = 0.0
        night_cnt = 0
        upi_cnt = 0
        cash_cnt = 0
        xbank_cnt = 0
        seen_cp: List[str] = []
        seen_send: List[str] = []
        seen_recv: List[str] = []
        seen_dev: List[str] = []
        last_inflow_ts: Optional[datetime] = None
        last_tx_ts: Optional[datetime] = None
    else:
        (
            tx_total,
            sent_cnt,
            recv_cnt,
            total_sent,
            total_recv,
            avg_amt,
            m2_amt,
            max_amt,
            avg_pt,
            night_cnt,
            upi_cnt,
            cash_cnt,
            xbank_cnt,
            seen_cp,
            seen_send,
            seen_recv,
            seen_dev,
            last_inflow_ts,
            last_tx_ts,
        ) = row
        seen_cp = list(seen_cp or [])
        seen_send = list(seen_send or [])
        seen_recv = list(seen_recv or [])
        seen_dev = list(seen_dev or [])

    tx_total += 1
    amt_f = float(amount)
    delta = amt_f - avg_amt
    avg_amt += delta / tx_total
    delta2 = amt_f - avg_amt
    m2_amt += delta * delta2
    std_amt = math.sqrt(m2_amt / tx_total) if tx_total > 1 else 0.0
    max_amt = max(int(max_amt or 0), int(amount))

    if role == "SENDER":
        sent_cnt += 1
        total_sent += int(amount)
        if counterpart_token and counterpart_token not in seen_recv:
            seen_recv.append(counterpart_token)
            if len(seen_recv) > 1000:
                seen_recv = seen_recv[-1000:]
        if last_inflow_ts is not None and tx_ts >= last_inflow_ts:
            pt_secs = (tx_ts - last_inflow_ts).total_seconds()
            if pt_secs <= 7 * 86400:
                avg_pt = ((avg_pt * max(0, sent_cnt - 1)) + pt_secs) / sent_cnt
    else:
        recv_cnt += 1
        total_recv += int(amount)
        last_inflow_ts = tx_ts if last_inflow_ts is None or tx_ts > last_inflow_ts else last_inflow_ts
        if counterpart_token and counterpart_token not in seen_send:
            seen_send.append(counterpart_token)
            if len(seen_send) > 1000:
                seen_send = seen_send[-1000:]

    if counterpart_token and counterpart_token not in seen_cp:
        seen_cp.append(counterpart_token)
        if len(seen_cp) > 1000:
            seen_cp = seen_cp[-1000:]

    if device_id and device_id not in seen_dev:
        seen_dev.append(device_id)
        if len(seen_dev) > 200:
            seen_dev = seen_dev[-200:]

    ch_upper = (channel or "").upper()
    if ch_upper == "UPI":
        upi_cnt += 1
    if ch_upper in ("CASH_AGENT", "CASH_DEPOSIT", "CASH_WITHDRAWAL", "ATM"):
        cash_cnt += 1
    if is_cross_bank:
        xbank_cnt += 1
    if tx_ts.hour >= 22 or tx_ts.hour < 6:
        night_cnt += 1

    # Rolling window counts based on transactions relative to tx_ts
    cur.execute(
        """
        SELECT
            COUNT(*) FILTER (WHERE COALESCE(ts, transaction_timestamp) >= %s - INTERVAL '24 hours'
                              AND COALESCE(ts, transaction_timestamp) <= %s),
            COUNT(*) FILTER (WHERE COALESCE(ts, transaction_timestamp) >= %s - INTERVAL '7 days'
                              AND COALESCE(ts, transaction_timestamp) <= %s),
            COUNT(*) FILTER (WHERE COALESCE(ts, transaction_timestamp) >= %s - INTERVAL '30 days'
                              AND COALESCE(ts, transaction_timestamp) <= %s)
        FROM transactions
        WHERE sender_account_id = %s OR receiver_account_id = %s
        """,
        (tx_ts, tx_ts, tx_ts, tx_ts, tx_ts, tx_ts, account_id, account_id),
    )
    w24, w7d, w30d = cur.fetchone()
    # Ensure current tx is reflected at least as 1 even if transaction row visibility is same tx
    w24 = max(1, int(w24 or 0))
    w7d = max(1, int(w7d or 0))
    w30d = max(1, int(w30d or 0))

    effective_last_ts = tx_ts if last_tx_ts is None or tx_ts >= last_tx_ts else last_tx_ts

    cur.execute(
        """
        UPDATE account_behavior_profile
        SET bank_name = %s,
            tx_count_total = %s,
            tx_count_24h = %s,
            tx_count_7d = %s,
            tx_count_30d = %s,
            sent_count = %s,
            received_count = %s,
            total_sent = %s,
            total_received = %s,
            rolling_avg_amount = %s,
            rolling_m2_amount = %s,
            rolling_std_amount = %s,
            rolling_max_amount = %s,
            avg_pass_through_seconds = %s,
            fan_in_unique = %s,
            fan_out_unique = %s,
            distinct_counterpart_count = %s,
            distinct_device_count = %s,
            night_tx_count = %s,
            night_tx_ratio = %s,
            upi_count = %s,
            upi_ratio = %s,
            cash_like_count = %s,
            cash_like_ratio = %s,
            cross_bank_count = %s,
            cross_bank_ratio = %s,
            seen_counterparts = %s::jsonb,
            seen_senders = %s::jsonb,
            seen_receivers = %s::jsonb,
            seen_devices = %s::jsonb,
            last_inflow_ts = %s,
            last_tx_ts = %s,
            last_channel = %s,
            last_counterpart_token = %s,
            last_device_id = %s,
            updated_at = CURRENT_TIMESTAMP
        WHERE account_id = %s
        """,
        (
            bank_name,
            tx_total,
            w24,
            w7d,
            w30d,
            sent_cnt,
            recv_cnt,
            total_sent,
            total_recv,
            round(avg_amt, 4),
            round(m2_amt, 4),
            round(std_amt, 4),
            max_amt,
            round(avg_pt, 2),
            len(seen_send),
            len(seen_recv),
            len(seen_cp),
            len(seen_dev),
            night_cnt,
            round(night_cnt / tx_total, 4),
            upi_cnt,
            round(upi_cnt / tx_total, 4),
            cash_cnt,
            round(cash_cnt / tx_total, 4),
            xbank_cnt,
            round(xbank_cnt / tx_total, 4),
            json.dumps(seen_cp),
            json.dumps(seen_send),
            json.dumps(seen_recv),
            json.dumps(seen_dev),
            last_inflow_ts,
            effective_last_ts,
            ch_upper,
            counterpart_token,
            device_id,
            account_id,
        ),
    )


def execute_double_entry_settlement(
    conns: Dict[str, psycopg2.extensions.connection],
    *,
    transaction_id: str,
    sender_bank: str,
    sender_account_id: str,
    receiver_bank: str,
    receiver_account_id: str,
    amount: int,
    channel: str,
    tx_ts: datetime,
    device_id: Optional[str],
    device_ip: str,
    location: str,
    recipient_is_new: bool = False,
    simulation_source: str = "PERSONA_GENERATOR",
    persona_scenario: Optional[str] = None,
    seed_tag: Optional[str] = None,
    central_conn: Optional[psycopg2.extensions.connection] = None,
) -> Dict[str, Any]:
    """
    Executes an atomic double-entry transfer across same-bank or cross-bank PostgreSQL DBs:
    - Enforces current_balance >= amount >= 1
    - Debits sender AVAILABLE and credits clearing/receiver AVAILABLE so SUM(DEBIT)==SUM(CREDIT)
    - Inserts transactions row with counterpart_token, channel, ts, device_id, lifecycle_state='SETTLED'
    - Updates account_behavior_profile for sender & receiver
    - Writes HMAC-tokenized edge to central cross_bank_edges when cross-bank (if central_conn provided)
    """
    if amount <= 0:
        raise ValueError("Transaction amount must be > 0")
    if sender_bank == receiver_bank and sender_account_id == receiver_account_id:
        raise ValueError("Sender and receiver accounts must differ")

    is_cross_bank = sender_bank != receiver_bank
    tx_group_id = f"GRP_{transaction_id}"
    sender_tok = tokenize_account(sender_bank, sender_account_id)
    receiver_tok = tokenize_account(receiver_bank, receiver_account_id)

    if not is_cross_bank:
        conn = conns[sender_bank]
        with conn.cursor() as cur:
            # Deterministic lock ordering avoids deadlocks
            lock_ids = sorted([sender_account_id, receiver_account_id])
            cur.execute(
                "SELECT account_id, current_balance FROM accounts WHERE account_id = ANY(%s) ORDER BY account_id FOR UPDATE",
                (lock_ids,),
            )
            bals = {r[0]: int(r[1]) for r in cur.fetchall()}
            if sender_account_id not in bals or receiver_account_id not in bals:
                raise ValueError(f"Missing sender/receiver account in {sender_bank}")
            s_before = bals[sender_account_id]
            r_before = bals[receiver_account_id]
            if s_before < amount:
                raise ValueError(f"Insufficient balance in {sender_account_id}: {s_before} < {amount}")
            s_after = s_before - amount
            r_after = r_before + amount

            cur.execute(
                "UPDATE accounts SET current_balance = %s, last_activity_at = %s, updated_at = CURRENT_TIMESTAMP WHERE account_id = %s",
                (s_after, tx_ts, sender_account_id),
            )
            cur.execute(
                "UPDATE accounts SET current_balance = %s, last_activity_at = %s, updated_at = CURRENT_TIMESTAMP WHERE account_id = %s",
                (r_after, tx_ts, receiver_account_id),
            )

            cur.execute(
                """
                INSERT INTO transactions (
                    transaction_id, sender_account_id, sender_bank, receiver_account_id, receiver_bank,
                    amount, transaction_timestamp, ts, transaction_type, channel,
                    sender_balance_before, sender_balance_after,
                    receiver_balance_before, receiver_balance_after,
                    device_ip, device_id, location, recipient_is_new,
                    transaction_status, lifecycle_state, counterpart_token,
                    simulation_source, persona_scenario, seed_tag
                ) VALUES (
                    %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s,
                    %s, %s, %s, %s,
                    %s, %s, %s, %s,
                    'COMPLETED', 'SETTLED', %s,
                    %s, %s, %s
                )
                """,
                (
                    transaction_id, sender_account_id, sender_bank, receiver_account_id, receiver_bank,
                    amount, tx_ts, tx_ts, channel, channel,
                    s_before, s_after, r_before, r_after,
                    device_ip, device_id, location, recipient_is_new,
                    receiver_tok, simulation_source, persona_scenario, seed_tag,
                ),
            )

            # Balanced double-entry ledger rows
            cur.execute(
                """
                INSERT INTO ledger_entries (
                    entry_id, transaction_id, tx_group_id, account_id, bank_name,
                    entry_side, ledger_bucket, amount, balance_after, description, created_at
                ) VALUES
                    (%s, %s, %s, %s, %s, 'DEBIT', 'AVAILABLE', %s, %s, 'Intra-bank transfer debit', %s),
                    (%s, %s, %s, %s, %s, 'CREDIT', 'AVAILABLE', %s, %s, 'Intra-bank transfer credit', %s)
                """,
                (
                    _gen_entry_id(), transaction_id, tx_group_id, sender_account_id, sender_bank, amount, s_after, tx_ts,
                    _gen_entry_id(), transaction_id, tx_group_id, receiver_account_id, receiver_bank, amount, r_after, tx_ts,
                ),
            )

            update_account_behavior_profile_in_cur(
                cur,
                account_id=sender_account_id,
                bank_name=sender_bank,
                amount=amount,
                tx_ts=tx_ts,
                channel=channel,
                role="SENDER",
                counterpart_token=receiver_tok,
                device_id=device_id,
                is_cross_bank=False,
            )
            update_account_behavior_profile_in_cur(
                cur,
                account_id=receiver_account_id,
                bank_name=receiver_bank,
                amount=amount,
                tx_ts=tx_ts,
                channel=channel,
                role="RECEIVER",
                counterpart_token=sender_tok,
                device_id=None,
                is_cross_bank=False,
            )
        conn.commit()
    else:
        s_conn = conns[sender_bank]
        r_conn = conns[receiver_bank]
        # Debit sender bank first
        with s_conn.cursor() as scur:
            scur.execute(
                "SELECT current_balance FROM accounts WHERE account_id = %s FOR UPDATE",
                (sender_account_id,),
            )
            s_row = scur.fetchone()
            if not s_row:
                raise ValueError(f"Missing sender {sender_account_id} in {sender_bank}")
            s_before = int(s_row[0])
            if s_before < amount:
                raise ValueError(f"Insufficient balance in {sender_account_id}: {s_before} < {amount}")
            s_after = s_before - amount

        with r_conn.cursor() as rcur:
            rcur.execute(
                "SELECT current_balance FROM accounts WHERE account_id = %s FOR UPDATE",
                (receiver_account_id,),
            )
            r_row = rcur.fetchone()
            if not r_row:
                raise ValueError(f"Missing receiver {receiver_account_id} in {receiver_bank}")
            r_before = int(r_row[0])
            r_after = r_before + amount

        # Write both sides cleanly
        try:
            with s_conn.cursor() as scur:
                scur.execute(
                    "UPDATE accounts SET current_balance = %s, last_activity_at = %s, updated_at = CURRENT_TIMESTAMP WHERE account_id = %s",
                    (s_after, tx_ts, sender_account_id),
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
                        simulation_source, persona_scenario, seed_tag
                    ) VALUES (
                        %s, %s, %s, %s, %s,
                        %s, %s, %s, %s, %s,
                        %s, %s, %s, %s,
                        %s, %s, %s, %s,
                        'COMPLETED', 'SETTLED', %s,
                        %s, %s, %s
                    )
                    """,
                    (
                        transaction_id, sender_account_id, sender_bank, receiver_account_id, receiver_bank,
                        amount, tx_ts, tx_ts, channel, channel,
                        s_before, s_after, r_before, r_after,
                        device_ip, device_id, location, recipient_is_new,
                        receiver_tok, simulation_source, persona_scenario, seed_tag,
                    ),
                )
                scur.execute(
                    """
                    INSERT INTO ledger_entries (
                        entry_id, transaction_id, tx_group_id, account_id, bank_name,
                        entry_side, ledger_bucket, amount, balance_after, description, created_at
                    ) VALUES
                        (%s, %s, %s, %s, %s, 'DEBIT', 'AVAILABLE', %s, %s, 'Cross-bank debit', %s),
                        (%s, %s, %s, %s, %s, 'CREDIT', 'SETTLEMENT_CLEARING', %s, %s, 'Clearing payable', %s)
                    """,
                    (
                        _gen_entry_id(), transaction_id, tx_group_id, sender_account_id, sender_bank, amount, s_after, tx_ts,
                        _gen_entry_id(), transaction_id, tx_group_id, f"CLEARING_{sender_bank}", sender_bank, amount, amount, tx_ts,
                    ),
                )
                update_account_behavior_profile_in_cur(
                    scur,
                    account_id=sender_account_id,
                    bank_name=sender_bank,
                    amount=amount,
                    tx_ts=tx_ts,
                    channel=channel,
                    role="SENDER",
                    counterpart_token=receiver_tok,
                    device_id=device_id,
                    is_cross_bank=True,
                )

            with r_conn.cursor() as rcur:
                rcur.execute(
                    "UPDATE accounts SET current_balance = %s, last_activity_at = %s, updated_at = CURRENT_TIMESTAMP WHERE account_id = %s",
                    (r_after, tx_ts, receiver_account_id),
                )
                rcur.execute(
                    """
                    INSERT INTO transactions (
                        transaction_id, sender_account_id, sender_bank, receiver_account_id, receiver_bank,
                        amount, transaction_timestamp, ts, transaction_type, channel,
                        sender_balance_before, sender_balance_after,
                        receiver_balance_before, receiver_balance_after,
                        device_ip, device_id, location, recipient_is_new,
                        transaction_status, lifecycle_state, counterpart_token,
                        simulation_source, persona_scenario, seed_tag
                    ) VALUES (
                        %s, %s, %s, %s, %s,
                        %s, %s, %s, %s, %s,
                        %s, %s, %s, %s,
                        %s, %s, %s, %s,
                        'COMPLETED', 'SETTLED', %s,
                        %s, %s, %s
                    )
                    """,
                    (
                        transaction_id, sender_account_id, sender_bank, receiver_account_id, receiver_bank,
                        amount, tx_ts, tx_ts, channel, channel,
                        s_before, s_after, r_before, r_after,
                        device_ip, None, location, recipient_is_new,
                        sender_tok, simulation_source, persona_scenario, seed_tag,
                    ),
                )
                rcur.execute(
                    """
                    INSERT INTO ledger_entries (
                        entry_id, transaction_id, tx_group_id, account_id, bank_name,
                        entry_side, ledger_bucket, amount, balance_after, description, created_at
                    ) VALUES
                        (%s, %s, %s, %s, %s, 'DEBIT', 'SETTLEMENT_CLEARING', %s, %s, 'Clearing receivable', %s),
                        (%s, %s, %s, %s, %s, 'CREDIT', 'AVAILABLE', %s, %s, 'Cross-bank credit', %s)
                    """,
                    (
                        _gen_entry_id(), transaction_id, tx_group_id, f"CLEARING_{receiver_bank}", receiver_bank, amount, amount, tx_ts,
                        _gen_entry_id(), transaction_id, tx_group_id, receiver_account_id, receiver_bank, amount, r_after, tx_ts,
                    ),
                )
                update_account_behavior_profile_in_cur(
                    rcur,
                    account_id=receiver_account_id,
                    bank_name=receiver_bank,
                    amount=amount,
                    tx_ts=tx_ts,
                    channel=channel,
                    role="RECEIVER",
                    counterpart_token=sender_tok,
                    device_id=None,
                    is_cross_bank=True,
                )

            s_conn.commit()
            r_conn.commit()
        except Exception:
            s_conn.rollback()
            r_conn.rollback()
            raise

        if central_conn is not None:
            with central_conn.cursor() as ccur:
                ccur.execute(
                    """
                    INSERT INTO cross_bank_edges (
                        edge_id, transaction_id, sender_token, receiver_token,
                        source_bank, destination_bank, amount, channel,
                        tx_timestamp, lifecycle_state, seed_tag
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, 'SETTLED', %s)
                    ON CONFLICT (transaction_id) DO NOTHING
                    """,
                    (
                        f"EDGE_{uuid.uuid4().hex[:12].upper()}",
                        transaction_id,
                        sender_tok,
                        receiver_tok,
                        sender_bank,
                        receiver_bank,
                        amount,
                        channel,
                        tx_ts,
                        seed_tag,
                    ),
                )
            central_conn.commit()

    return {
        "transaction_id": transaction_id,
        "sender_token": sender_tok,
        "receiver_token": receiver_tok,
        "sender_balance_after": s_after,
        "receiver_balance_after": r_after,
        "lifecycle_state": "SETTLED",
    }


def place_lien_or_watch_hold(
    conn: psycopg2.extensions.connection,
    *,
    transaction_id: str,
    account_id: str,
    bank_name: str,
    amount: int,
    hold_type: str = "LIEN",
    ttl_seconds: int = 86400,
    now_ts: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    Safety invariant: moves amount from AVAILABLE -> HOLD_ESCROW via double-entry ledger,
    creating a lien_holds record with explicit expiration defaulting to refund.
    """
    if amount <= 0:
        raise ValueError("Hold amount must be > 0")
    ref_ts = now_ts or datetime.utcnow()
    expires_at = ref_ts + timedelta(seconds=ttl_seconds)
    hold_id = f"HOLD_{uuid.uuid4().hex[:12].upper()}"
    status_map = {"LIEN": "HELD", "WATCH": "HELD_WATCH", "HONEYPOT": "HELD_SHADOW"}
    hold_status = status_map.get(hold_type.upper(), "HELD")
    tx_group_id = f"GRP_HOLD_{transaction_id}"

    with conn.cursor() as cur:
        cur.execute(
            "SELECT current_balance, held_balance FROM accounts WHERE account_id = %s FOR UPDATE",
            (account_id,),
        )
        row = cur.fetchone()
        if not row:
            raise ValueError(f"Account {account_id} not found")
        avail_before, held_before = int(row[0]), int(row[1])
        if avail_before < amount:
            raise ValueError(f"Insufficient available balance to hold: {avail_before} < {amount}")
        avail_after = avail_before - amount
        held_after = held_before + amount

        cur.execute(
            """
            UPDATE accounts
            SET current_balance = %s, held_balance = %s, updated_at = CURRENT_TIMESTAMP
            WHERE account_id = %s
            """,
            (avail_after, held_after, account_id),
        )
        cur.execute(
            """
            INSERT INTO lien_holds (
                hold_id, transaction_id, account_id, bank_name, amount,
                hold_type, status, expires_at, created_at
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (hold_id, transaction_id, account_id, bank_name, amount, hold_type.upper(), hold_status, expires_at, ref_ts),
        )
        cur.execute(
            """
            INSERT INTO ledger_entries (
                entry_id, transaction_id, tx_group_id, account_id, bank_name,
                entry_side, ledger_bucket, amount, balance_after, description, created_at
            ) VALUES
                (%s, %s, %s, %s, %s, 'DEBIT', 'AVAILABLE', %s, %s, %s, %s),
                (%s, %s, %s, %s, %s, 'CREDIT', 'HOLD_ESCROW', %s, %s, %s, %s)
            """,
            (
                _gen_entry_id(), transaction_id, tx_group_id, account_id, bank_name, amount, avail_after, f"Place {hold_type} hold", ref_ts,
                _gen_entry_id(), transaction_id, tx_group_id, account_id, bank_name, amount, held_after, f"Escrow lock {hold_id}", ref_ts,
            ),
        )
    conn.commit()
    return {
        "hold_id": hold_id,
        "status": hold_status,
        "expires_at": expires_at,
        "available_after": avail_after,
        "held_after": held_after,
    }


def expire_due_holds_to_refund(
    conn: psycopg2.extensions.connection,
    *,
    as_of_ts: Optional[datetime] = None,
) -> List[str]:
    """
    Safety invariant: any active LIEN / WATCH / HONEYPOT hold past expires_at
    automatically defaults to REFUND back into account AVAILABLE balance via double-entry.
    """
    ref_ts = as_of_ts or datetime.utcnow()
    refunded_ids: List[str] = []

    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT hold_id, transaction_id, account_id, bank_name, amount
            FROM lien_holds
            WHERE status IN ('HELD', 'HELD_WATCH', 'HELD_SHADOW')
              AND expires_at <= %s
            FOR UPDATE
            """,
            (ref_ts,),
        )
        due_rows = cur.fetchall()
        for hold_id, tx_id, account_id, bank_name, amount in due_rows:
            cur.execute(
                "SELECT current_balance, held_balance FROM accounts WHERE account_id = %s FOR UPDATE",
                (account_id,),
            )
            acc_row = cur.fetchone()
            if not acc_row:
                continue
            avail_before, held_before = int(acc_row[0]), int(acc_row[1])
            refund_amt = min(int(amount), held_before)
            if refund_amt <= 0:
                continue
            avail_after = avail_before + refund_amt
            held_after = held_before - refund_amt
            tx_group_id = f"GRP_EXPIRE_{hold_id}"

            cur.execute(
                """
                UPDATE accounts
                SET current_balance = %s, held_balance = %s, updated_at = CURRENT_TIMESTAMP
                WHERE account_id = %s
                """,
                (avail_after, held_after, account_id),
            )
            cur.execute(
                """
                UPDATE lien_holds
                SET status = 'EXPIRED_REFUNDED', resolved_at = %s,
                    resolution_reason = 'TTL timeout expired: defaulted to refund'
                WHERE hold_id = %s
                """,
                (ref_ts, hold_id),
            )
            cur.execute(
                """
                INSERT INTO ledger_entries (
                    entry_id, transaction_id, tx_group_id, account_id, bank_name,
                    entry_side, ledger_bucket, amount, balance_after, description, created_at
                ) VALUES
                    (%s, %s, %s, %s, %s, 'DEBIT', 'HOLD_ESCROW', %s, %s, %s, %s),
                    (%s, %s, %s, %s, %s, 'CREDIT', 'AVAILABLE', %s, %s, %s, %s)
                """,
                (
                    _gen_entry_id(), tx_id, tx_group_id, account_id, bank_name, refund_amt, held_after, f"Timeout release {hold_id}", ref_ts,
                    _gen_entry_id(), tx_id, tx_group_id, account_id, bank_name, refund_amt, avail_after, f"Timeout default refund {hold_id}", ref_ts,
                ),
            )
            refunded_ids.append(hold_id)

    conn.commit()
    return refunded_ids
