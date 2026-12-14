"""
Point-in-Time-Correct Shared Feature Pipeline (ZERO Future Leakage, ZERO Ground-Truth Reads).

Strictly filters all historical queries to transactions with timestamp < tx_ts
(and transaction_id != candidate tx_id) so future transactions never influence past features.
Used identically for offline chronological train/cal/test building and live inference.
"""

from __future__ import annotations

import math
import os
import sys
from collections import deque
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, Deque, Dict, List, Optional, Set, Tuple

import numpy as np

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from adsl_core.db import get_conn

SEQ_LEN = 12
STEP_DIM = 14
SUMMARY_DIM = 12


def _encode_step(
    *,
    amount: int,
    tx_ts: datetime,
    channel: str,
    is_outgoing: bool,
    is_cross_bank: bool,
    device_ip: str,
    counterpart_id: str,
    running_mean_amt: float,
    prev_ts: Optional[datetime],
    prev_device_ip: Optional[str],
    seen_counterparts: Set[str],
) -> np.ndarray:
    amt = max(1, int(amount))
    delta_sec = max(0.0, (tx_ts - prev_ts).total_seconds()) if (prev_ts and tx_ts >= prev_ts) else 0.0
    hr = float(tx_ts.hour) + float(tx_ts.minute) / 60.0
    angle = 2.0 * math.pi * (hr / 24.0)
    ch = (channel or "UPI").strip().upper()

    is_upi = 1.0 if ch == "UPI" else 0.0
    is_imps = 1.0 if ch == "IMPS" else 0.0
    is_neft = 1.0 if ch in ("NEFT", "RTGS", "BANK_TRANSFER") else 0.0
    is_cash = 1.0 if ch in ("CASH_AGENT", "CASH_DEPOSIT", "CASH_WITHDRAWAL", "ATM") else 0.0
    dev_changed = 1.0 if (prev_device_ip and device_ip and device_ip != prev_device_ip) else 0.0
    is_new_cp = 1.0 if (counterpart_id and counterpart_id not in seen_counterparts) else 0.0

    rel_ratio = min(10.0, float(amt) / max(1.0, running_mean_amt)) / 10.0

    return np.array(
        [
            min(1.5, math.log1p(amt) / 15.0),
            rel_ratio,
            min(1.5, math.log1p(delta_sec) / 14.0),
            (math.sin(angle) + 1.0) * 0.5,
            (math.cos(angle) + 1.0) * 0.5,
            1.0 if tx_ts.weekday() >= 5 else 0.0,
            1.0 if is_outgoing else 0.0,
            1.0 if is_cross_bank else 0.0,
            is_upi,
            is_imps,
            is_neft,
            is_cash,
            dev_changed,
            is_new_cp,
        ],
        dtype=np.float32,
    )


@dataclass
class _AccountPitTracker:
    account_created_date: date
    steps: Deque[np.ndarray] = field(default_factory=lambda: deque(maxlen=SEQ_LEN - 1))
    tx_timestamps_24h: Deque[Tuple[datetime, bool, str]] = field(default_factory=deque)  # (ts, is_out, cp)
    seen_counterparts: Set[str] = field(default_factory=set)
    prior_count: int = 0
    prior_mean_amt: float = 0.0
    prior_mean_log: float = 0.0
    prior_m2_log: float = 0.0
    upi_cnt: int = 0
    cash_cnt: int = 0
    xb_cnt: int = 0
    night_cnt: int = 0
    prev_ts: Optional[datetime] = None
    last_inflow_ts: Optional[datetime] = None
    prev_device_ip: Optional[str] = None

    def snapshot_and_encode(
        self,
        *,
        amount: int,
        tx_ts: datetime,
        channel: str,
        is_outgoing: bool,
        is_cross_bank: bool,
        device_ip: str,
        counterpart_id: str,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Builds [SEQ_LEN, STEP_DIM] + [SUMMARY_DIM] STRICTLY BEFORE recording current tx."""
        # Prune >24h relative to tx_ts
        cutoff = tx_ts - timedelta(hours=24)
        while self.tx_timestamps_24h and self.tx_timestamps_24h[0][0] < cutoff:
            self.tx_timestamps_24h.popleft()

        fan_in_24h = len({cp for _, is_out, cp in self.tx_timestamps_24h if not is_out})
        fan_out_24h = len({cp for _, is_out, cp in self.tx_timestamps_24h if is_out})
        cnt_24h = len(self.tx_timestamps_24h)
        age_days = max(0, (tx_ts.date() - self.account_created_date).days)
        std_log = math.sqrt(self.prior_m2_log / self.prior_count) if self.prior_count > 1 else 0.0
        n = max(1, self.prior_count)
        inflow_gap = (
            min(1.0, math.log1p(max(0.0, (tx_ts - self.last_inflow_ts).total_seconds())) / 14.0)
            if (self.last_inflow_ts and tx_ts >= self.last_inflow_ts)
            else 1.0
        )

        summary = np.array(
            [
                min(1.5, math.log1p(self.prior_count) / 8.0),
                min(1.5, math.log1p(cnt_24h) / 5.0),
                min(1.5, math.log1p(fan_in_24h) / 5.0),
                min(1.5, math.log1p(fan_out_24h) / 5.0),
                min(1.5, math.log1p(age_days) / 8.0),
                min(1.5, self.prior_mean_log / 15.0),
                min(1.5, std_log / 5.0),
                float(self.upi_cnt) / n if self.prior_count else 0.0,
                float(self.cash_cnt) / n if self.prior_count else 0.0,
                float(self.xb_cnt) / n if self.prior_count else 0.0,
                float(self.night_cnt) / n if self.prior_count else 0.0,
                inflow_gap,
            ],
            dtype=np.float32,
        )

        cur_step = _encode_step(
            amount=amount,
            tx_ts=tx_ts,
            channel=channel,
            is_outgoing=is_outgoing,
            is_cross_bank=is_cross_bank,
            device_ip=device_ip,
            counterpart_id=counterpart_id,
            running_mean_amt=self.prior_mean_amt if self.prior_count else float(amount),
            prev_ts=self.prev_ts,
            prev_device_ip=self.prev_device_ip,
            seen_counterparts=self.seen_counterparts,
        )

        seq = np.zeros((SEQ_LEN, STEP_DIM), dtype=np.float32)
        hist = list(self.steps)
        # Right-align historical steps followed by current step at index SEQ_LEN - 1
        start_pos = (SEQ_LEN - 1) - len(hist)
        for idx, s in enumerate(hist):
            seq[start_pos + idx] = s
        seq[SEQ_LEN - 1] = cur_step
        return seq, summary, cur_step

    def advance(
        self,
        *,
        amount: int,
        tx_ts: datetime,
        channel: str,
        is_outgoing: bool,
        is_cross_bank: bool,
        device_ip: str,
        counterpart_id: str,
        encoded_step: np.ndarray,
    ) -> None:
        self.prior_count += 1
        self.prior_mean_amt += (float(amount) - self.prior_mean_amt) / self.prior_count
        log_a = math.log1p(max(1, int(amount)))
        d1 = log_a - self.prior_mean_log
        self.prior_mean_log += d1 / self.prior_count
        d2 = log_a - self.prior_mean_log
        self.prior_m2_log += d1 * d2

        ch = (channel or "UPI").strip().upper()
        if ch == "UPI":
            self.upi_cnt += 1
        if ch in ("CASH_AGENT", "CASH_DEPOSIT", "CASH_WITHDRAWAL", "ATM"):
            self.cash_cnt += 1
        if is_cross_bank:
            self.xb_cnt += 1
        if tx_ts.hour >= 22 or tx_ts.hour < 6:
            self.night_cnt += 1

        if counterpart_id:
            self.seen_counterparts.add(counterpart_id)
        self.tx_timestamps_24h.append((tx_ts, is_outgoing, counterpart_id))
        if not is_outgoing:
            self.last_inflow_ts = tx_ts if self.last_inflow_ts is None or tx_ts > self.last_inflow_ts else self.last_inflow_ts
        self.prev_ts = tx_ts
        if device_ip:
            self.prev_device_ip = device_ip
        self.steps.append(encoded_step)


def extract_features_at_timestamp(
    bank_name: str,
    account_id: str,
    *,
    amount: int,
    channel: str,
    tx_ts: datetime,
    counterpart_id: str,
    is_outgoing: bool = True,
    is_cross_bank: bool = False,
    device_ip: str = "",
    exclude_transaction_id: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Live point-in-time feature extraction directly from PostgreSQL for (bank_name, account_id)
    strictly before tx_ts (ts < tx_ts). Guaranteed zero future leakage and zero ground_truth reads.
    """
    bank = bank_name.strip().upper()
    with get_conn(bank) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT account_created_date FROM accounts WHERE account_id = %s",
                (account_id,),
            )
            acc_row = cur.fetchone()
            created_date = acc_row[0] if acc_row and acc_row[0] else tx_ts.date()

            # Query ONLY strictly prior transactions (< tx_ts)
            if exclude_transaction_id:
                cur.execute(
                    """
                    SELECT transaction_id, sender_account_id, sender_bank, receiver_account_id, receiver_bank,
                           amount, COALESCE(channel, transaction_type), COALESCE(ts, transaction_timestamp),
                           COALESCE(device_ip, '')
                    FROM transactions
                    WHERE (sender_account_id = %s OR receiver_account_id = %s)
                      AND COALESCE(ts, transaction_timestamp) < %s
                      AND transaction_id <> %s
                    ORDER BY COALESCE(ts, transaction_timestamp) ASC, id ASC
                    """,
                    (account_id, account_id, tx_ts, exclude_transaction_id),
                )
            else:
                cur.execute(
                    """
                    SELECT transaction_id, sender_account_id, sender_bank, receiver_account_id, receiver_bank,
                           amount, COALESCE(channel, transaction_type), COALESCE(ts, transaction_timestamp),
                           COALESCE(device_ip, '')
                    FROM transactions
                    WHERE (sender_account_id = %s OR receiver_account_id = %s)
                      AND COALESCE(ts, transaction_timestamp) < %s
                    ORDER BY COALESCE(ts, transaction_timestamp) ASC, id ASC
                    """,
                    (account_id, account_id, tx_ts),
                )
            prior_rows = cur.fetchall()

    tracker = _AccountPitTracker(account_created_date=created_date)
    for _tid, s_acc, s_bk, r_acc, r_bk, p_amt, p_ch, p_ts, p_dev in prior_rows:
        p_out = s_acc == account_id and s_bk == bank
        p_cp = r_acc if p_out else s_acc
        p_xb = s_bk != r_bk
        _, _, step_vec = tracker.snapshot_and_encode(
            amount=int(p_amt),
            tx_ts=p_ts,
            channel=p_ch,
            is_outgoing=p_out,
            is_cross_bank=p_xb,
            device_ip=p_dev,
            counterpart_id=p_cp,
        )
        tracker.advance(
            amount=int(p_amt),
            tx_ts=p_ts,
            channel=p_ch,
            is_outgoing=p_out,
            is_cross_bank=p_xb,
            device_ip=p_dev,
            counterpart_id=p_cp,
            encoded_step=step_vec,
        )

    seq, summary, _ = tracker.snapshot_and_encode(
        amount=amount,
        tx_ts=tx_ts,
        channel=channel,
        is_outgoing=is_outgoing,
        is_cross_bank=is_cross_bank,
        device_ip=device_ip,
        counterpart_id=counterpart_id,
    )
    return seq, summary


def build_chronological_bank_sequences(
    bank_name: str,
    *,
    limit_transactions: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Replays all transactions in bank_name chronologically (ts ASC, id ASC)
    yielding exact point-in-time (seq, summary) per transaction for pretraining & supervised splits.
    Zero ground_truth reads inside this function.
    """
    bank = bank_name.strip().upper()
    with get_conn(bank) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT account_id, account_created_date FROM accounts")
            created_dates = {r[0]: r[1] for r in cur.fetchall()}

            sql = """
                SELECT transaction_id, sender_account_id, sender_bank, receiver_account_id, receiver_bank,
                       amount, COALESCE(channel, transaction_type), COALESCE(ts, transaction_timestamp),
                       COALESCE(device_ip, '')
                FROM transactions
                WHERE sender_bank = %s OR receiver_bank = %s
                ORDER BY COALESCE(ts, transaction_timestamp) ASC, id ASC
            """
            if limit_transactions:
                sql += f" LIMIT {int(limit_transactions)}"
            cur.execute(sql, (bank, bank))
            rows = cur.fetchall()

    trackers: Dict[str, _AccountPitTracker] = {}
    tx_ids: List[str] = []
    timestamps: List[datetime] = []
    seqs: List[np.ndarray] = []
    sums: List[np.ndarray] = []

    for tx_id, s_acc, s_bk, r_acc, r_bk, amt, ch, ts, dev in rows:
        is_xb = s_bk != r_bk
        if s_bk == bank:
            if s_acc not in trackers:
                trackers[s_acc] = _AccountPitTracker(account_created_date=created_dates.get(s_acc, ts.date()))
            tr = trackers[s_acc]
            seq, summary, step_vec = tr.snapshot_and_encode(
                amount=int(amt),
                tx_ts=ts,
                channel=ch,
                is_outgoing=True,
                is_cross_bank=is_xb,
                device_ip=dev,
                counterpart_id=r_acc,
            )
            tx_ids.append(tx_id)
            timestamps.append(ts)
            seqs.append(seq)
            sums.append(summary)
            tr.advance(
                amount=int(amt),
                tx_ts=ts,
                channel=ch,
                is_outgoing=True,
                is_cross_bank=is_xb,
                device_ip=dev,
                counterpart_id=r_acc,
                encoded_step=step_vec,
            )

        if r_bk == bank and r_acc in created_dates:
            if r_acc not in trackers:
                trackers[r_acc] = _AccountPitTracker(account_created_date=created_dates.get(r_acc, ts.date()))
            r_tr = trackers[r_acc]
            _, _, r_step = r_tr.snapshot_and_encode(
                amount=int(amt),
                tx_ts=ts,
                channel=ch,
                is_outgoing=False,
                is_cross_bank=is_xb,
                device_ip="",
                counterpart_id=s_acc,
            )
            r_tr.advance(
                amount=int(amt),
                tx_ts=ts,
                channel=ch,
                is_outgoing=False,
                is_cross_bank=is_xb,
                device_ip="",
                counterpart_id=s_acc,
                encoded_step=r_step,
            )

    return {
        "bank": bank,
        "tx_ids": tx_ids,
        "timestamps": timestamps,
        "sequences": np.stack(seqs, axis=0) if seqs else np.zeros((0, SEQ_LEN, STEP_DIM), dtype=np.float32),
        "summaries": np.stack(sums, axis=0) if sums else np.zeros((0, SUMMARY_DIM), dtype=np.float32),
    }
