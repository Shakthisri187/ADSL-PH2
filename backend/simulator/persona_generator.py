"""
Phase 1 Seeded Persona-Based 6-Month Multi-Bank Transaction Generator.

Generates deliberately distinct bank populations (SBI, AXIS, IOB) across 6 personas:
  salaried, student, merchant, pensioner, freelancer, small_business
with:
  - Seasonality (salary days 1-5, weekends, festival shopping surges)
  - Recurring payees per account
  - Genuine emergency spikes
  - Dormant accounts & newly opened accounts
  - Explicit Hard Negatives (recorded in central ground_truth as GENUINE + is_hard_negative=True):
      PAYROLL_FANOUT, RENT_COLLECTION, BUSINESS_FANIN, GENUINE_LARGE_EMERGENCY
  - Synthetic MULE rapid pass-through chains (ground_truth = MULE)
  - Strict double-entry ledger conservation + exact rolling account_behavior_profile
  - Seeded & reproducible (local Random(seed), zero global RNG/UUIDs)
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import sys
from collections import deque
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, Deque, Dict, List, Optional, Set, Tuple

from psycopg2.extras import execute_values

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from adsl_core.audit import append_audit_log_with_conn
from adsl_core.config import get_settings
from adsl_core.db import get_conn
from adsl_core.logging import get_logger, set_request_id
from adsl_core.signing import tokenize_account

logger = get_logger(__name__)


BANK_CHARACTER: Dict[str, Dict[str, Any]] = {
    "SBI": {
        "segment": "MASS_RETAIL",
        "cities": ["Mumbai", "Delhi", "Kolkata", "Chennai", "Lucknow", "Patna", "Jaipur", "Bhopal", "Bengaluru"],
        "persona_weights": {
            "salaried": 0.44,
            "pensioner": 0.24,
            "student": 0.12,
            "freelancer": 0.08,
            "small_business": 0.06,
            "merchant": 0.06,
        },
        "age_weights": {"18_25": 0.12, "26_35": 0.24, "36_50": 0.30, "51_60": 0.15, "60_PLUS": 0.19},
        "channel_weights": {"UPI": 0.56, "IMPS": 0.16, "NEFT": 0.18, "BANK_TRANSFER": 0.05, "CASH_AGENT": 0.05},
        "new_account_prob": 0.08,
        "dormant_prob": 0.10,
        "burst_prob": 0.04,
        "amount_scale": 0.68,
        "tx_rate_multiplier": 1.10,
    },
    "AXIS": {
        "segment": "URBAN_DIGITAL",
        "cities": ["Bengaluru", "Mumbai", "Delhi", "Pune", "Hyderabad", "Gurugram", "Chennai"],
        "persona_weights": {
            "salaried": 0.34,
            "student": 0.25,
            "freelancer": 0.21,
            "merchant": 0.10,
            "small_business": 0.08,
            "pensioner": 0.02,
        },
        "age_weights": {"18_25": 0.44, "26_35": 0.42, "36_50": 0.10, "51_60": 0.03, "60_PLUS": 0.01},
        "channel_weights": {"UPI": 0.84, "IMPS": 0.10, "NEFT": 0.04, "BANK_TRANSFER": 0.01, "CASH_AGENT": 0.01},
        "new_account_prob": 0.36,
        "dormant_prob": 0.06,
        "burst_prob": 0.24,
        "amount_scale": 0.88,
        "tx_rate_multiplier": 0.95,
    },
    "IOB": {
        "segment": "REGIONAL_COMMERCIAL",
        "cities": ["Chennai", "Coimbatore", "Madurai", "Tiruchirappalli", "Salem", "Kochi", "Kozhikode", "Tirupati"],
        "persona_weights": {
            "merchant": 0.36,
            "small_business": 0.30,
            "salaried": 0.18,
            "pensioner": 0.10,
            "freelancer": 0.04,
            "student": 0.02,
        },
        "age_weights": {"18_25": 0.07, "26_35": 0.25, "36_50": 0.37, "51_60": 0.21, "60_PLUS": 0.10},
        "channel_weights": {"UPI": 0.22, "IMPS": 0.15, "NEFT": 0.23, "BANK_TRANSFER": 0.08, "CASH_AGENT": 0.32},
        "new_account_prob": 0.08,
        "dormant_prob": 0.14,
        "burst_prob": 0.05,
        "amount_scale": 1.85,
        "tx_rate_multiplier": 0.58,
    },
}

PERSONA_SPEC: Dict[str, Dict[str, Any]] = {
    "salaried": {
        "account_type": "SAVINGS",
        "occupation": "Salaried Employee",
        "kyc_tiers": ["FULL_KYC", "ENHANCED_KYC"],
        "amt_range": (200, 6500),
        "salary_range": (38000, 125000),
        "active_hours": (7, 23),
        "tx_per_week": (2, 5),
        "init_balance": (85000, 340000),
    },
    "student": {
        "account_type": "SAVINGS",
        "occupation": "University Student",
        "kyc_tiers": ["BASIC_KYC", "FULL_KYC"],
        "amt_range": (60, 2200),
        "salary_range": (8000, 22000),
        "active_hours": (9, 23),
        "tx_per_week": (3, 7),
        "init_balance": (22000, 75000),
    },
    "merchant": {
        "account_type": "BUSINESS",
        "occupation": "Retail Merchant",
        "kyc_tiers": ["FULL_KYC", "ENHANCED_KYC"],
        "amt_range": (1800, 65000),
        "salary_range": (90000, 320000),
        "active_hours": (8, 22),
        "tx_per_week": (3, 7),
        "init_balance": (450000, 1800000),
    },
    "pensioner": {
        "account_type": "SAVINGS",
        "occupation": "Retired Pensioner",
        "kyc_tiers": ["BASIC_KYC", "FULL_KYC"],
        "amt_range": (150, 4200),
        "salary_range": (24000, 62000),
        "active_hours": (7, 19),
        "tx_per_week": (1, 3),
        "init_balance": (110000, 450000),
    },
    "freelancer": {
        "account_type": "CURRENT",
        "occupation": "Independent Consultant",
        "kyc_tiers": ["FULL_KYC"],
        "amt_range": (700, 36000),
        "salary_range": (45000, 190000),
        "active_hours": (10, 23),
        "tx_per_week": (2, 5),
        "init_balance": (95000, 460000),
    },
    "small_business": {
        "account_type": "BUSINESS",
        "occupation": "Small Business Owner",
        "kyc_tiers": ["FULL_KYC", "ENHANCED_KYC"],
        "amt_range": (3200, 110000),
        "salary_range": (150000, 650000),
        "active_hours": (9, 21),
        "tx_per_week": (2, 6),
        "init_balance": (950000, 3500000),
    },
}

FIRST_NAMES = [
    "Ananya", "Karthik", "Divya", "Rohan", "Neha", "Siddharth", "Lakshmi", "Arjun",
    "Priya", "Vikram", "Meera", "Pranav", "Kavitha", "Nikhil", "Swathi", "Aditya",
    "Suresh", "Deepa", "Manish", "Harini", "Gautam", "Pooja", "Rajesh", "Ishita",
]
LAST_NAMES = [
    "Krishnan", "Subramanian", "Deshmukh", "Nair", "Patel", "Reddy", "Iyer", "Sharma",
    "Kulkarni", "Menon", "Bhat", "Gupta", "Chatterjee", "Sundaram", "Verma", "Joshi",
]


@dataclass
class RollingState:
    account_id: str
    bank_name: str
    tx_count_total: int = 0
    sent_count: int = 0
    received_count: int = 0
    total_sent: int = 0
    total_received: int = 0
    rolling_avg_amount: float = 0.0
    rolling_m2_amount: float = 0.0
    rolling_std_amount: float = 0.0
    rolling_max_amount: int = 0
    avg_pass_through_seconds: float = 0.0
    night_tx_count: int = 0
    upi_count: int = 0
    cash_like_count: int = 0
    cross_bank_count: int = 0
    seen_counterparts: List[str] = field(default_factory=list)
    seen_counterparts_set: Set[str] = field(default_factory=set)
    seen_senders: List[str] = field(default_factory=list)
    seen_senders_set: Set[str] = field(default_factory=set)
    seen_receivers: List[str] = field(default_factory=list)
    seen_receivers_set: Set[str] = field(default_factory=set)
    seen_devices: List[str] = field(default_factory=list)
    seen_devices_set: Set[str] = field(default_factory=set)
    ts_window_30d: Deque[datetime] = field(default_factory=deque)
    last_inflow_ts: Optional[datetime] = None
    last_tx_ts: Optional[datetime] = None
    last_channel: Optional[str] = None
    last_counterpart_token: Optional[str] = None
    last_device_id: Optional[str] = None

    def record(
        self,
        *,
        amount: int,
        tx_ts: datetime,
        channel: str,
        role: str,
        counterpart_token: str,
        device_id: Optional[str],
        is_cross_bank: bool,
    ) -> None:
        self.tx_count_total += 1
        amt_f = float(amount)
        d1 = amt_f - self.rolling_avg_amount
        self.rolling_avg_amount += d1 / self.tx_count_total
        d2 = amt_f - self.rolling_avg_amount
        self.rolling_m2_amount += d1 * d2
        self.rolling_std_amount = math.sqrt(self.rolling_m2_amount / self.tx_count_total) if self.tx_count_total > 1 else 0.0
        self.rolling_max_amount = max(self.rolling_max_amount, amount)

        if role == "SENDER":
            self.sent_count += 1
            self.total_sent += amount
            if counterpart_token not in self.seen_receivers_set:
                self.seen_receivers_set.add(counterpart_token)
                self.seen_receivers.append(counterpart_token)
            if self.last_inflow_ts is not None and tx_ts >= self.last_inflow_ts:
                pt = (tx_ts - self.last_inflow_ts).total_seconds()
                if pt <= 7 * 86400:
                    self.avg_pass_through_seconds = ((self.avg_pass_through_seconds * max(0, self.sent_count - 1)) + pt) / self.sent_count
        else:
            self.received_count += 1
            self.total_received += amount
            self.last_inflow_ts = tx_ts if self.last_inflow_ts is None or tx_ts > self.last_inflow_ts else self.last_inflow_ts
            if counterpart_token not in self.seen_senders_set:
                self.seen_senders_set.add(counterpart_token)
                self.seen_senders.append(counterpart_token)

        if counterpart_token not in self.seen_counterparts_set:
            self.seen_counterparts_set.add(counterpart_token)
            self.seen_counterparts.append(counterpart_token)
        if device_id and device_id not in self.seen_devices_set:
            self.seen_devices_set.add(device_id)
            self.seen_devices.append(device_id)

        ch = channel.upper()
        if ch == "UPI":
            self.upi_count += 1
        if ch in ("CASH_AGENT", "CASH_DEPOSIT", "CASH_WITHDRAWAL", "ATM"):
            self.cash_like_count += 1
        if is_cross_bank:
            self.cross_bank_count += 1
        if tx_ts.hour >= 22 or tx_ts.hour < 6:
            self.night_tx_count += 1

        self.ts_window_30d.append(tx_ts)
        cutoff_30 = tx_ts - timedelta(days=30)
        while self.ts_window_30d and self.ts_window_30d[0] < cutoff_30:
            self.ts_window_30d.popleft()

        self.last_tx_ts = tx_ts
        self.last_channel = ch
        self.last_counterpart_token = counterpart_token
        if device_id:
            self.last_device_id = device_id

    def window_counts(self) -> Tuple[int, int, int]:
        if not self.last_tx_ts:
            return (0, 0, 0)
        c24 = self.last_tx_ts - timedelta(hours=24)
        c7 = self.last_tx_ts - timedelta(days=7)
        w24 = sum(1 for t in self.ts_window_30d if t >= c24)
        w7 = sum(1 for t in self.ts_window_30d if t >= c7)
        return (w24, w7, len(self.ts_window_30d))


@dataclass
class GeneratedAccount:
    account_id: str
    account_number: str
    phone_number: str
    customer_id: str
    full_name: str
    bank: str
    persona: str
    account_type: str
    occupation: str
    kyc_tier: str
    age_band: str
    city: str
    device_id: str
    device_fp: str
    device_type: str
    os_family: str
    ip_prefix: str
    device_ip: str
    opened_date: date
    is_dormant: bool
    is_new: bool
    balance: int


class SeededPersonaGenerator:
    """
    Reproducible 6-month persona + seasonality + hard-negative generator.
    """

    def __init__(
        self,
        seed: int = 20261214,
        reference_end_dt: Optional[datetime] = None,
        history_days: int = 180,
        seed_tag: Optional[str] = None,
    ):
        self.seed = seed
        self.rng = random.Random(seed)
        self.ref_end = reference_end_dt or datetime(2026, 12, 1, 23, 0, 0)
        self.history_days = history_days
        self.ref_start = self.ref_end - timedelta(days=history_days)
        self.seed_tag = seed_tag or f"P1_SEED_{seed}"
        self._tx_seq = 0
        self._led_seq = 0

    def _det_id(self, prefix: str, label: str) -> str:
        self._tx_seq += 1
        digest = hashlib.sha1(f"{self.seed_tag}:{label}:{self._tx_seq}".encode()).hexdigest()[:12].upper()
        return f"{prefix}_{digest}"

    def _led_id(self) -> str:
        self._led_seq += 1
        digest = hashlib.sha1(f"{self.seed_tag}:LED:{self._led_seq}".encode()).hexdigest()[:14].upper()
        return f"LED_{digest}"

    def _weighted_choice(self, weights_map: Dict[str, float]) -> str:
        return self.rng.choices(list(weights_map.keys()), weights=list(weights_map.values()), k=1)[0]

    def _is_festival_day(self, d: date) -> bool:
        return (d.month, d.day) in {(8, 15), (9, 5), (10, 20), (10, 21), (11, 1), (11, 2), (11, 3)}

    def generate_and_persist(
        self,
        bank_account_counts: Optional[Dict[str, int]] = None,
        skip_if_seeded: bool = True,
        include_sample_hold_timeout: bool = True,
    ) -> Dict[str, Any]:
        req_id = set_request_id(f"gen_{self.seed_tag}")
        counts = bank_account_counts or {"SBI": 140, "AXIS": 95, "IOB": 65}
        settings = get_settings()

        if skip_if_seeded:
            with get_conn("CENTRAL") as c_conn:
                with c_conn.cursor() as cur:
                    cur.execute("SELECT COUNT(*) FROM ground_truth WHERE seed_tag = %s", (self.seed_tag,))
                    existing_gt = cur.fetchone()[0]
                    if existing_gt > 0:
                        return {"status": "already_seeded", "seed_tag": self.seed_tag, "ground_truth_rows": existing_gt}

        accounts_by_bank: Dict[str, List[GeneratedAccount]] = {"SBI": [], "AXIS": [], "IOB": []}
        all_accounts: List[GeneratedAccount] = []
        gt_entries: List[Tuple[Any, ...]] = []
        seed_hash4 = hashlib.sha1(self.seed_tag.encode()).hexdigest()[:4].upper()
        seed_num3 = int(seed_hash4, 16) % 900 + 100

        # 1. Build distinct bank-character account populations deterministically
        for bank_idx, bank in enumerate(settings.bank_names):
            spec = BANK_CHARACTER[bank]
            n_acc = counts[bank]
            for i in range(1, n_acc + 1):
                persona = self._weighted_choice(spec["persona_weights"])
                pspec = PERSONA_SPEC[persona]
                age_band = self._weighted_choice(spec["age_weights"])
                kyc_tier = self.rng.choice(pspec["kyc_tiers"])
                city = self.rng.choice(spec["cities"])
                full_name = f"{self.rng.choice(FIRST_NAMES)} {self.rng.choice(LAST_NAMES)}"

                acc_id = f"{bank}-P1-{seed_hash4}-{i:04d}"
                cust_id = f"CUST_{bank}_{seed_hash4}_{i:04d}"
                acc_num = f"{bank_idx + 3}{seed_num3}{i:06d}"
                phone = f"{['6','7','8','9'][(bank_idx + i) % 4]}{seed_num3}{i:06d}"

                is_new = self.rng.random() < spec["new_account_prob"]
                is_dormant = (not is_new) and (self.rng.random() < spec["dormant_prob"])
                if is_new:
                    age_days = self.rng.randint(5, 45)
                else:
                    age_days = self.rng.randint(self.history_days + 30, 1800)
                opened_date = self.ref_end.date() - timedelta(days=age_days)

                lo_b, hi_b = pspec["init_balance"]
                balance = max(25000, int(self.rng.randint(lo_b, hi_b) * spec["amount_scale"]))

                dev_type = "Mobile" if persona in ("student", "salaried", "freelancer") else self.rng.choice(["Mobile", "Desktop", "POS_Terminal"])
                os_fam = self.rng.choice(["Android", "iOS"] if dev_type == "Mobile" else ["Windows", "Linux"])
                ip = f"103.{self.rng.randint(10, 240)}.{self.rng.randint(1, 250)}.{self.rng.randint(1, 254)}"
                dev_id = f"DEV_{bank}_{seed_hash4}_{i:04d}"
                dev_fp = f"FP_{hashlib.sha256((acc_id + ':device0').encode()).hexdigest()[:16]}"

                ga = GeneratedAccount(
                    account_id=acc_id,
                    account_number=acc_num,
                    phone_number=phone,
                    customer_id=cust_id,
                    full_name=full_name,
                    bank=bank,
                    persona=persona,
                    account_type=pspec["account_type"],
                    occupation=pspec["occupation"],
                    kyc_tier=kyc_tier,
                    age_band=age_band,
                    city=city,
                    device_id=dev_id,
                    device_fp=dev_fp,
                    device_type=dev_type,
                    os_family=os_fam,
                    ip_prefix=".".join(ip.split(".")[:2]) + ".0.0/16",
                    device_ip=f"{dev_type}:{ip}",
                    opened_date=opened_date,
                    is_dormant=is_dormant,
                    is_new=is_new,
                    balance=balance,
                )
                accounts_by_bank[bank].append(ga)
                all_accounts.append(ga)

        # Ensure scenario actors always have adequate balance & clean disjoint roles
        biz_accounts = [a for a in all_accounts if a.persona in ("small_business", "merchant") and not a.is_dormant and not a.is_new]
        retail_accounts = [a for a in all_accounts if a.persona in ("salaried", "student", "pensioner", "freelancer") and not a.is_dormant]

        payroll_employers = biz_accounts[: max(1, min(3, len(biz_accounts)))]
        for pe in payroll_employers:
            pe.balance = max(pe.balance, 6000000)

        rent_collectors = [a for a in retail_accounts if a.persona == "salaried"][: max(1, min(3, len(retail_accounts)))]
        merchant_fanin_hubs = [a for a in biz_accounts if a not in payroll_employers][: max(1, min(3, len(biz_accounts)))]
        for mh in merchant_fanin_hubs:
            mh.balance = max(mh.balance, 1500000)

        emergency_senders = [a for a in retail_accounts if a.persona in ("salaried", "pensioner") and a not in rent_collectors][: max(2, min(4, len(retail_accounts)))]
        for es in emergency_senders:
            es.balance = max(es.balance, 250000)

        excluded_from_mule = {a.account_id for a in payroll_employers + rent_collectors + merchant_fanin_hubs + emergency_senders}
        mule_candidates = [a for a in retail_accounts if a.account_id not in excluded_from_mule]
        mule_chains: List[List[GeneratedAccount]] = []
        mule_ids: Set[str] = set()
        for idx in range(0, min(9, len(mule_candidates) - (len(mule_candidates) % 3)), 3):
            chain = mule_candidates[idx : idx + 3]
            chain[0].balance = max(chain[0].balance, 220000)
            mule_chains.append(chain)
            for m in chain:
                mule_ids.add(m.account_id)

        hn_ids = excluded_from_mule
        for a in all_accounts:
            acc_tok = tokenize_account(a.bank, a.account_id)
            if a.account_id in hn_ids:
                gt_entries.append(("ACCOUNT", f"ACC:{a.bank}:{a.account_id}", a.bank, acc_tok, None, "GENUINE", a.persona, "HARD_NEGATIVE_ACCOUNT", True, "Genuine hard-negative profile"))
            elif a.account_id in mule_ids:
                gt_entries.append(("ACCOUNT", f"ACC:{a.bank}:{a.account_id}", a.bank, acc_tok, None, "MULE", a.persona, "MULE_CHAIN_NODE", False, "Synthetic multi-hop mule chain account"))
            else:
                gt_entries.append(("ACCOUNT", f"ACC:{a.bank}:{a.account_id}", a.bank, acc_tok, None, "GENUINE", a.persona, "STANDARD_PERSONA", False, "Genuine customer persona"))

        # 2. Generate 180 days of persona-driven events
        events: List[Dict[str, Any]] = []
        active_accounts = [a for a in all_accounts if not a.is_dormant]
        recurring_map: Dict[str, List[GeneratedAccount]] = {}
        for acc in active_accounts:
            candidates = [x for x in active_accounts if x.account_id != acc.account_id]
            recurring_map[acc.account_id] = self.rng.sample(candidates, k=min(4, len(candidates)))

        start_d = self.ref_start.date()
        end_d = self.ref_end.date()
        cur_d = start_d
        while cur_d <= end_d:
            is_weekend = cur_d.weekday() >= 5
            is_festival = self._is_festival_day(cur_d)
            is_salary_window = 1 <= cur_d.day <= 5

            for acc in active_accounts:
                if cur_d < acc.opened_date:
                    continue
                pspec = PERSONA_SPEC[acc.persona]
                bspec = BANK_CHARACTER[acc.bank]
                avg_weekly = sum(pspec["tx_per_week"]) / 2.0
                daily_prob = (avg_weekly / 7.0) * bspec["tx_rate_multiplier"]

                if is_salary_window and acc.persona in ("salaried", "pensioner"):
                    daily_prob *= 1.75
                if is_weekend and acc.persona in ("student", "merchant"):
                    daily_prob *= 1.35
                if is_festival and acc.persona in ("salaried", "merchant", "student"):
                    daily_prob *= 1.65

                # Monthly payroll credit on 1st
                if cur_d.day == 1 and acc.persona in ("salaried", "pensioner") and payroll_employers:
                    emp = self.rng.choice(payroll_employers)
                    if emp.account_id != acc.account_id:
                        sal_amt = max(5000, int(self.rng.randint(*pspec["salary_range"]) * bspec["amount_scale"]))
                        events.append({
                            "sender": emp,
                            "receiver": acc,
                            "amount": sal_amt,
                            "channel": "NEFT" if emp.bank != acc.bank else "BANK_TRANSFER",
                            "ts": datetime.combine(cur_d, datetime.min.time()) + timedelta(hours=10, minutes=self.rng.randint(0, 45)),
                            "scenario": "PAYROLL_FANOUT",
                            "label": "GENUINE",
                            "pattern_type": "PAYROLL_FANOUT",
                            "is_hard_negative": True,
                            "recipient_is_new": False,
                        })

                n_today = 0
                if self.rng.random() < min(0.92, daily_prob):
                    n_today = 1
                    if self.rng.random() < bspec["burst_prob"]:
                        n_today += self.rng.randint(2, 4)

                h_lo, h_hi = pspec["active_hours"]
                for b_idx in range(n_today):
                    hr = self.rng.randint(h_lo, min(23, h_hi))
                    ts = datetime.combine(cur_d, datetime.min.time()) + timedelta(
                        hours=hr, minutes=self.rng.randint(0, 59), seconds=min(59, b_idx * 12)
                    )
                    if recurring_map.get(acc.account_id) and self.rng.random() < 0.65:
                        recv = self.rng.choice(recurring_map[acc.account_id])
                        rec_new = False
                    else:
                        recv = self.rng.choice(active_accounts)
                        while recv.account_id == acc.account_id:
                            recv = self.rng.choice(active_accounts)
                        rec_new = True

                    channel = self._weighted_choice(bspec["channel_weights"])
                    lo_a, hi_a = pspec["amt_range"]
                    amt = max(50, int(self.rng.randint(lo_a, hi_a) * bspec["amount_scale"]))
                    if is_festival:
                        amt = int(amt * 1.35)
                    events.append({
                        "sender": acc,
                        "receiver": recv,
                        "amount": amt,
                        "channel": channel,
                        "ts": ts,
                        "scenario": f"PERSONA_{acc.persona.upper()}",
                        "label": "GENUINE",
                        "pattern_type": "FESTIVAL_SPEND" if is_festival else "ROUTINE_PERSONA",
                        "is_hard_negative": False,
                        "recipient_is_new": rec_new,
                    })

            cur_d += timedelta(days=1)

        # 3. Hard Negatives (Rent Collection, Business Fan-In + Supplier Settlement, Genuine Large Odd-Hour Emergency)
        rent_base_d = max(start_d + timedelta(days=20), end_d - timedelta(days=20))
        for landlord in rent_collectors:
            tenants = [a for a in active_accounts if a.account_id != landlord.account_id][:8]
            for idx_t, tenant in enumerate(tenants):
                ts = datetime.combine(rent_base_d, datetime.min.time()) + timedelta(days=idx_t % 3, hours=10 + (idx_t % 6), minutes=self.rng.randint(0, 50))
                events.append({
                    "sender": tenant,
                    "receiver": landlord,
                    "amount": self.rng.randint(8500, 18000),
                    "channel": "UPI",
                    "ts": min(self.ref_end, ts),
                    "scenario": "HARD_NEGATIVE_RENT_COLLECTION",
                    "label": "GENUINE",
                    "pattern_type": "RENT_COLLECTION",
                    "is_hard_negative": True,
                    "recipient_is_new": False,
                })

        fanin_d = max(start_d + timedelta(days=25), end_d - timedelta(days=12))
        for mhub in merchant_fanin_hubs:
            buyers = [a for a in active_accounts if a.account_id != mhub.account_id][:12]
            total_coll = 0
            for idx_b, buyer in enumerate(buyers):
                amt = self.rng.randint(900, 4500)
                total_coll += amt
                ts = datetime.combine(fanin_d, datetime.min.time()) + timedelta(hours=11 + (idx_b % 8), minutes=self.rng.randint(0, 50))
                events.append({
                    "sender": buyer,
                    "receiver": mhub,
                    "amount": amt,
                    "channel": "UPI" if mhub.bank != "IOB" else "CASH_AGENT",
                    "ts": min(self.ref_end, ts),
                    "scenario": "HARD_NEGATIVE_BUSINESS_FANIN",
                    "label": "GENUINE",
                    "pattern_type": "BUSINESS_FANIN",
                    "is_hard_negative": True,
                    "recipient_is_new": True,
                })
            supplier = next((b for b in biz_accounts if b.account_id != mhub.account_id), active_accounts[0])
            if supplier.account_id != mhub.account_id:
                events.append({
                    "sender": mhub,
                    "receiver": supplier,
                    "amount": max(5000, int(total_coll * 0.72)),
                    "channel": "NEFT",
                    "ts": min(self.ref_end, datetime.combine(fanin_d + timedelta(days=1), datetime.min.time()) + timedelta(hours=15)),
                    "scenario": "HARD_NEGATIVE_SUPPLIER_SETTLEMENT",
                    "label": "GENUINE",
                    "pattern_type": "BUSINESS_FANIN",
                    "is_hard_negative": True,
                    "recipient_is_new": False,
                })

        emerg_d = max(start_d + timedelta(days=30), end_d - timedelta(days=6))
        for esender in emergency_senders:
            hosp = merchant_fanin_hubs[0] if merchant_fanin_hubs else active_accounts[0]
            if hosp.account_id == esender.account_id:
                continue
            events.append({
                "sender": esender,
                "receiver": hosp,
                "amount": 55000,
                "channel": "IMPS",
                "ts": min(self.ref_end, datetime.combine(emerg_d, datetime.min.time()) + timedelta(hours=2, minutes=self.rng.randint(5, 50))),
                "scenario": "HARD_NEGATIVE_GENUINE_EMERGENCY",
                "label": "GENUINE",
                "pattern_type": "GENUINE_LARGE_EMERGENCY",
                "is_hard_negative": True,
                "recipient_is_new": True,
            })

        # 4. Synthetic MULE rapid pass-through chains
        mule_base_dt = self.ref_end - timedelta(days=3)
        for c_idx, chain in enumerate(mule_chains):
            hop_base = mule_base_dt + timedelta(hours=c_idx * 4)
            amt_start = 48000
            for hop_i in range(len(chain) - 1):
                s_node = chain[hop_i]
                r_node = chain[hop_i + 1]
                events.append({
                    "sender": s_node,
                    "receiver": r_node,
                    "amount": max(5000, int(amt_start * (0.94 ** hop_i))),
                    "channel": "IMPS",
                    "ts": hop_base + timedelta(minutes=hop_i * 6 + 2),
                    "scenario": "MULE_RAPID_CHAIN",
                    "label": "MULE",
                    "pattern_type": "MULE_CHAIN",
                    "is_hard_negative": False,
                    "recipient_is_new": True,
                })

        events.sort(key=lambda e: e["ts"])

        # Replay chronologic balance & rolling profile states deterministically in memory
        bal_track: Dict[str, int] = {a.account_id: a.balance for a in all_accounts}
        last_activity: Dict[str, Optional[datetime]] = {a.account_id: None for a in all_accounts}
        rolling_map: Dict[str, RollingState] = {
            a.account_id: RollingState(account_id=a.account_id, bank_name=a.bank)
            for a in all_accounts
        }

        tx_rows_by_bank: Dict[str, List[Tuple[Any, ...]]] = {"SBI": [], "AXIS": [], "IOB": []}
        ledger_rows_by_bank: Dict[str, List[Tuple[Any, ...]]] = {"SBI": [], "AXIS": [], "IOB": []}
        cross_bank_edges_rows: List[Tuple[Any, ...]] = []
        tx_written = 0

        for ev in events:
            s: GeneratedAccount = ev["sender"]
            r: GeneratedAccount = ev["receiver"]
            amt = int(ev["amount"])
            if amt <= 0 or s.account_id == r.account_id:
                continue
            if bal_track[s.account_id] < amt:
                continue

            tx_id = self._det_id("TXN_P1", ev["scenario"])
            tx_group_id = f"GRP_{tx_id}"
            ts: datetime = ev["ts"]
            ch: str = ev["channel"]
            rec_new = bool(ev.get("recipient_is_new", False))

            s_tok = tokenize_account(s.bank, s.account_id)
            r_tok = tokenize_account(r.bank, r.account_id)
            s_before = bal_track[s.account_id]
            s_after = s_before - amt
            r_before = bal_track[r.account_id]
            r_after = r_before + amt
            bal_track[s.account_id] = s_after
            bal_track[r.account_id] = r_after
            last_activity[s.account_id] = ts
            last_activity[r.account_id] = ts
            is_xb = s.bank != r.bank

            if not is_xb:
                tx_rows_by_bank[s.bank].append((
                    tx_id, s.account_id, s.bank, r.account_id, r.bank,
                    amt, ts, ts, ch, ch,
                    s_before, s_after, r_before, r_after,
                    s.device_ip, s.device_id, s.city, rec_new,
                    "COMPLETED", "SETTLED", r_tok,
                    "PERSONA_GENERATOR", ev["scenario"], self.seed_tag,
                ))
                ledger_rows_by_bank[s.bank].append((
                    self._led_id(), tx_id, tx_group_id, s.account_id, s.bank,
                    "DEBIT", "AVAILABLE", amt, s_after, ev["scenario"], ts,
                ))
                ledger_rows_by_bank[s.bank].append((
                    self._led_id(), tx_id, tx_group_id, r.account_id, r.bank,
                    "CREDIT", "AVAILABLE", amt, r_after, ev["scenario"], ts,
                ))
            else:
                tx_rows_by_bank[s.bank].append((
                    tx_id, s.account_id, s.bank, r.account_id, r.bank,
                    amt, ts, ts, ch, ch,
                    s_before, s_after, r_before, r_after,
                    s.device_ip, s.device_id, s.city, rec_new,
                    "COMPLETED", "SETTLED", r_tok,
                    "PERSONA_GENERATOR", ev["scenario"], self.seed_tag,
                ))
                ledger_rows_by_bank[s.bank].append((
                    self._led_id(), tx_id, tx_group_id, s.account_id, s.bank,
                    "DEBIT", "AVAILABLE", amt, s_after, ev["scenario"], ts,
                ))
                ledger_rows_by_bank[s.bank].append((
                    self._led_id(), tx_id, tx_group_id, f"CLEARING_{s.bank}", s.bank,
                    "CREDIT", "SETTLEMENT_CLEARING", amt, amt, "Cross-bank payable", ts,
                ))

                tx_rows_by_bank[r.bank].append((
                    tx_id, s.account_id, s.bank, r.account_id, r.bank,
                    amt, ts, ts, ch, ch,
                    s_before, s_after, r_before, r_after,
                    s.device_ip, None, s.city, rec_new,
                    "COMPLETED", "SETTLED", s_tok,
                    "PERSONA_GENERATOR", ev["scenario"], self.seed_tag,
                ))
                ledger_rows_by_bank[r.bank].append((
                    self._led_id(), tx_id, tx_group_id, f"CLEARING_{r.bank}", r.bank,
                    "DEBIT", "SETTLEMENT_CLEARING", amt, amt, "Cross-bank receivable", ts,
                ))
                ledger_rows_by_bank[r.bank].append((
                    self._led_id(), tx_id, tx_group_id, r.account_id, r.bank,
                    "CREDIT", "AVAILABLE", amt, r_after, ev["scenario"], ts,
                ))

                cross_bank_edges_rows.append((
                    f"EDGE_{tx_id}", tx_id, s_tok, r_tok, s.bank, r.bank, amt, ch, ts, "SETTLED", self.seed_tag
                ))

            rolling_map[s.account_id].record(
                amount=amt, tx_ts=ts, channel=ch, role="SENDER",
                counterpart_token=r_tok, device_id=s.device_id, is_cross_bank=is_xb,
            )
            rolling_map[r.account_id].record(
                amount=amt, tx_ts=ts, channel=ch, role="RECEIVER",
                counterpart_token=s_tok, device_id=None, is_cross_bank=is_xb,
            )

            gt_entries.append((
                "TRANSACTION", f"TXN:{tx_id}", s.bank, s_tok, tx_id,
                ev["label"], s.persona, ev["pattern_type"], bool(ev["is_hard_negative"]), ev["scenario"],
            ))
            tx_written += 1

        # 5. Persist cleanly to each bank DB and central DB
        for bank in settings.bank_names:
            bank_accs = accounts_by_bank[bank]
            with get_conn(bank) as conn:
                with conn.cursor() as cur:
                    execute_values(
                        cur,
                        """
                        INSERT INTO customers (customer_id, full_name, kyc_tier, age_band, occupation, city, persona, segment)
                        VALUES %s ON CONFLICT (customer_id) DO NOTHING
                        """,
                        [(a.customer_id, a.full_name, a.kyc_tier, a.age_band, a.occupation, a.city, a.persona, BANK_CHARACTER[bank]["segment"]) for a in bank_accs],
                    )
                    execute_values(
                        cur,
                        """
                        INSERT INTO accounts (
                            account_id, account_number, customer_id, customer_name, phone_number,
                            account_type, persona, kyc_tier, current_balance, held_balance, is_dormant,
                            account_created_date, opened_at, last_activity_at, home_location, account_status, account_classification
                        ) VALUES %s ON CONFLICT (account_id) DO NOTHING
                        """,
                        [
                            (
                                a.account_id, a.account_number, a.customer_id, a.full_name, a.phone_number,
                                a.account_type, a.persona, a.kyc_tier, bal_track[a.account_id], 0, a.is_dormant,
                                a.opened_date, datetime.combine(a.opened_date, datetime.min.time()),
                                last_activity[a.account_id], a.city, "ACTIVE", "GENUINE",
                            )
                            for a in bank_accs
                        ],
                    )
                    execute_values(
                        cur,
                        """
                        INSERT INTO devices (
                            device_id, account_id, device_fingerprint, device_type, os_family, ip_prefix,
                            is_trusted, first_seen_at, last_seen_at
                        ) VALUES %s ON CONFLICT (device_id) DO NOTHING
                        """,
                        [
                            (
                                a.device_id, a.account_id, a.device_fp, a.device_type, a.os_family, a.ip_prefix,
                                True, datetime.combine(a.opened_date, datetime.min.time()),
                                last_activity[a.account_id] or datetime.combine(a.opened_date, datetime.min.time()),
                            )
                            for a in bank_accs
                        ],
                    )
                    if tx_rows_by_bank[bank]:
                        execute_values(
                            cur,
                            """
                            INSERT INTO transactions (
                                transaction_id, sender_account_id, sender_bank, receiver_account_id, receiver_bank,
                                amount, transaction_timestamp, ts, transaction_type, channel,
                                sender_balance_before, sender_balance_after, receiver_balance_before, receiver_balance_after,
                                device_ip, device_id, location, recipient_is_new,
                                transaction_status, lifecycle_state, counterpart_token,
                                simulation_source, persona_scenario, seed_tag
                            ) VALUES %s ON CONFLICT (transaction_id) DO NOTHING
                            """,
                            tx_rows_by_bank[bank],
                            page_size=1000,
                        )
                    if ledger_rows_by_bank[bank]:
                        execute_values(
                            cur,
                            """
                            INSERT INTO ledger_entries (
                                entry_id, transaction_id, tx_group_id, account_id, bank_name,
                                entry_side, ledger_bucket, amount, balance_after, description, created_at
                            ) VALUES %s ON CONFLICT (entry_id) DO NOTHING
                            """,
                            ledger_rows_by_bank[bank],
                            page_size=1000,
                        )

                    prof_rows = []
                    for a in bank_accs:
                        st = rolling_map[a.account_id]
                        w24, w7, w30 = st.window_counts()
                        n = max(1, st.tx_count_total)
                        prof_rows.append((
                            st.account_id,
                            bank,
                            st.tx_count_total,
                            w24,
                            w7,
                            w30,
                            st.sent_count,
                            st.received_count,
                            st.total_sent,
                            st.total_received,
                            round(st.rolling_avg_amount, 4),
                            round(st.rolling_m2_amount, 4),
                            round(st.rolling_std_amount, 4),
                            st.rolling_max_amount,
                            round(st.avg_pass_through_seconds, 2),
                            len(st.seen_senders),
                            len(st.seen_receivers),
                            len(st.seen_counterparts),
                            len(st.seen_devices),
                            st.night_tx_count,
                            round(st.night_tx_count / n, 4) if st.tx_count_total else 0.0,
                            st.upi_count,
                            round(st.upi_count / n, 4) if st.tx_count_total else 0.0,
                            st.cash_like_count,
                            round(st.cash_like_count / n, 4) if st.tx_count_total else 0.0,
                            st.cross_bank_count,
                            round(st.cross_bank_count / n, 4) if st.tx_count_total else 0.0,
                            json.dumps(st.seen_counterparts[-500:]),
                            json.dumps(st.seen_senders[-500:]),
                            json.dumps(st.seen_receivers[-500:]),
                            json.dumps(st.seen_devices[-100:]),
                            st.last_inflow_ts,
                            st.last_tx_ts,
                            st.last_channel,
                            st.last_counterpart_token,
                            st.last_device_id,
                        ))
                    execute_values(
                        cur,
                        """
                        INSERT INTO account_behavior_profile (
                            account_id, bank_name, tx_count_total, tx_count_24h, tx_count_7d, tx_count_30d,
                            sent_count, received_count, total_sent, total_received,
                            rolling_avg_amount, rolling_m2_amount, rolling_std_amount, rolling_max_amount,
                            avg_pass_through_seconds, fan_in_unique, fan_out_unique,
                            distinct_counterpart_count, distinct_device_count,
                            night_tx_count, night_tx_ratio, upi_count, upi_ratio,
                            cash_like_count, cash_like_ratio, cross_bank_count, cross_bank_ratio,
                            seen_counterparts, seen_senders, seen_receivers, seen_devices,
                            last_inflow_ts, last_tx_ts, last_channel, last_counterpart_token, last_device_id
                        ) VALUES %s
                        ON CONFLICT (account_id) DO UPDATE SET
                            tx_count_total = EXCLUDED.tx_count_total,
                            tx_count_24h = EXCLUDED.tx_count_24h,
                            tx_count_7d = EXCLUDED.tx_count_7d,
                            tx_count_30d = EXCLUDED.tx_count_30d,
                            sent_count = EXCLUDED.sent_count,
                            received_count = EXCLUDED.received_count,
                            total_sent = EXCLUDED.total_sent,
                            total_received = EXCLUDED.total_received,
                            rolling_avg_amount = EXCLUDED.rolling_avg_amount,
                            rolling_m2_amount = EXCLUDED.rolling_m2_amount,
                            rolling_std_amount = EXCLUDED.rolling_std_amount,
                            rolling_max_amount = EXCLUDED.rolling_max_amount,
                            avg_pass_through_seconds = EXCLUDED.avg_pass_through_seconds,
                            fan_in_unique = EXCLUDED.fan_in_unique,
                            fan_out_unique = EXCLUDED.fan_out_unique,
                            distinct_counterpart_count = EXCLUDED.distinct_counterpart_count,
                            distinct_device_count = EXCLUDED.distinct_device_count,
                            night_tx_count = EXCLUDED.night_tx_count,
                            night_tx_ratio = EXCLUDED.night_tx_ratio,
                            upi_count = EXCLUDED.upi_count,
                            upi_ratio = EXCLUDED.upi_ratio,
                            cash_like_count = EXCLUDED.cash_like_count,
                            cash_like_ratio = EXCLUDED.cash_like_ratio,
                            cross_bank_count = EXCLUDED.cross_bank_count,
                            cross_bank_ratio = EXCLUDED.cross_bank_ratio,
                            seen_counterparts = EXCLUDED.seen_counterparts,
                            seen_senders = EXCLUDED.seen_senders,
                            seen_receivers = EXCLUDED.seen_receivers,
                            seen_devices = EXCLUDED.seen_devices,
                            last_inflow_ts = EXCLUDED.last_inflow_ts,
                            last_tx_ts = EXCLUDED.last_tx_ts,
                            last_channel = EXCLUDED.last_channel,
                            last_counterpart_token = EXCLUDED.last_counterpart_token,
                            last_device_id = EXCLUDED.last_device_id,
                            updated_at = CURRENT_TIMESTAMP
                        """,
                        prof_rows,
                    )

        with get_conn("CENTRAL") as c_conn:
            with c_conn.cursor() as ccur:
                if cross_bank_edges_rows:
                    execute_values(
                        ccur,
                        """
                        INSERT INTO cross_bank_edges (
                            edge_id, transaction_id, sender_token, receiver_token,
                            source_bank, destination_bank, amount, channel,
                            tx_timestamp, lifecycle_state, seed_tag
                        ) VALUES %s ON CONFLICT (transaction_id) DO NOTHING
                        """,
                        cross_bank_edges_rows,
                        page_size=1000,
                    )
                if gt_entries:
                    execute_values(
                        ccur,
                        """
                        INSERT INTO ground_truth (
                            entity_type, entity_key, bank_name, account_token, transaction_id,
                            label, persona, pattern_type, is_hard_negative, seed_tag, notes
                        ) VALUES %s ON CONFLICT (entity_key) DO NOTHING
                        """,
                        [
                            (g[0], g[1], g[2], g[3], g[4], g[5], g[6], g[7], g[8], self.seed_tag, g[9])
                            for g in gt_entries
                        ],
                        page_size=1000,
                    )

            if include_sample_hold_timeout and mule_chains:
                m_acc = mule_chains[0][0]
                hp_tx = self._det_id("TXN_HP", "SHADOW_SAMPLE")
                hp_sess = f"HP_{self.seed_tag}_{m_acc.account_id}"
                with get_conn(m_acc.bank) as hconn:
                    with hconn.cursor() as hcur:
                        hcur.execute(
                            """
                            INSERT INTO honeypot_sessions (
                                session_id, transaction_id, account_id, bank_name, counterpart_token,
                                diverted_amount, status, expires_at, telemetry
                            ) VALUES (%s, %s, %s, %s, %s, 0, 'HELD_SHADOW', %s, %s::jsonb)
                            ON CONFLICT (session_id) DO NOTHING
                            """,
                            (
                                hp_sess, hp_tx, m_acc.account_id, m_acc.bank,
                                tokenize_account("AXIS", "EXT_COUNTERPART"),
                                self.ref_end + timedelta(hours=24),
                                json.dumps({"seed_tag": self.seed_tag}),
                            ),
                        )
                with c_conn.cursor() as ccur:
                    ccur.execute(
                        """
                        INSERT INTO shadow_edges (
                            shadow_edge_id, transaction_id, honeypot_session_id,
                            sender_token, receiver_token, source_bank, destination_bank,
                            amount, channel, tx_timestamp, metadata
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, 0, 'IMPS', %s, %s::jsonb)
                        ON CONFLICT (shadow_edge_id) DO NOTHING
                        """,
                        (
                            f"SHAD_{hp_sess}", hp_tx, hp_sess,
                            tokenize_account(m_acc.bank, m_acc.account_id),
                            tokenize_account("AXIS", "EXT_COUNTERPART"),
                            m_acc.bank, "AXIS", self.ref_end, json.dumps({"seed_tag": self.seed_tag}),
                        ),
                    )

            append_audit_log_with_conn(
                c_conn,
                actor="persona_generator",
                action="SEED_6MONTH_PERSONA_DATA",
                resource_type="DATASET",
                resource_id=self.seed_tag,
                bank_scope="CONSORTIUM",
                payload={
                    "seed": self.seed,
                    "counts": counts,
                    "transactions_written": tx_written,
                    "cross_bank_edges_written": len(cross_bank_edges_rows),
                    "request_id": req_id,
                },
                request_id=req_id,
            )

        summary = {
            "status": "seeded",
            "seed": self.seed,
            "seed_tag": self.seed_tag,
            "accounts_created": {b: len(accounts_by_bank[b]) for b in accounts_by_bank},
            "transactions_written": tx_written,
            "cross_bank_edges_written": len(cross_bank_edges_rows),
            "hard_negative_txns": sum(1 for g in gt_entries if g[0] == "TRANSACTION" and g[8]),
            "mule_txns": sum(1 for g in gt_entries if g[0] == "TRANSACTION" and g[5] == "MULE"),
        }
        logger.info("Persona generation complete", extra={"extra_fields": summary})
        return summary


if __name__ == "__main__":
    gen = SeededPersonaGenerator(seed=20261214)
    res = gen.generate_and_persist()
    print(json.dumps(res, indent=2))
