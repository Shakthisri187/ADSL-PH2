"""
Red Team Scenario Generation Engine (14 Scenario Families + Hard/Deceptive Cases).
Generates coherent synthetic accounts, histories, and multi-bank transaction graphs
using reproducible random seeds. Ground truth is stored strictly on the Red Team side.
"""

from __future__ import annotations

import random
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

SCENARIO_CATALOG: List[Dict[str, Any]] = [
    {"code": "NORMAL_PERSONAL", "name": "Normal Personal Transfers", "category": "GENUINE", "default_suspicious": False},
    {"code": "SALARY_AND_SPENDING", "name": "Regular Salary & Spending Activity", "category": "GENUINE", "default_suspicious": False},
    {"code": "GENUINE_BUSINESS", "name": "Genuine Business Payments", "category": "GENUINE", "default_suspicious": False},
    {"code": "REPEATED_SMALL_TRANSFERS", "name": "Repeated Small-Value Transfers", "category": "MIXED", "default_suspicious": True},
    {"code": "SUDDEN_BEHAVIOUR_CHANGE", "name": "Sudden Change in Transaction Behaviour", "category": "MIXED", "default_suspicious": True},
    {"code": "MULTI_INFLOW_OUTFLOW", "name": "Multiple Incoming Followed by Outgoing", "category": "SUSPICIOUS", "default_suspicious": True},
    {"code": "CROSS_BANK_MOVEMENT", "name": "Cross-Bank Money Movement", "category": "SUSPICIOUS", "default_suspicious": True},
    {"code": "MULTI_HOP_CHAIN", "name": "Multi-Hop Transaction Chain", "category": "SUSPICIOUS", "default_suspicious": True},
    {"code": "COMMON_RECIPIENT_FAN_IN", "name": "Multiple Accounts to Common Recipient", "category": "SUSPICIOUS", "default_suspicious": True},
    {"code": "MULE_ACCOUNT_NETWORK", "name": "Potential Mule-Account Network", "category": "SUSPICIOUS", "default_suspicious": True},
    {"code": "DORMANT_REACTIVATION", "name": "Dormant Account Reactivation Burst", "category": "SUSPICIOUS", "default_suspicious": True},
    {"code": "HIGH_CONNECTIVITY_NETWORK", "name": "High-Connectivity Mesh / Cycle Network", "category": "SUSPICIOUS", "default_suspicious": True},
    {"code": "STRUCTURALLY_COMPLEX_CHAIN", "name": "Structurally Complex Split-Rejoin Chain", "category": "SUSPICIOUS", "default_suspicious": True},
    {"code": "MIXED_GENUINE_AND_SUSPICIOUS", "name": "Mixed Genuine & Suspicious Hard Examples", "category": "MIXED", "default_suspicious": True},
]

SCENARIO_BY_CODE = {s["code"]: s for s in SCENARIO_CATALOG}
CITIES = ["Chennai", "Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune", "Kolkata", "Kochi", "Jaipur"]
CHANNELS = ["UPI", "IMPS", "NEFT", "BANK_TRANSFER"]
DEVICES = ["Mobile", "Desktop", "Laptop", "Tablet"]


@dataclass
class GeneratedRedTx:
    transaction_id: str
    sender_account_id: str
    sender_bank: str
    receiver_account_id: str
    receiver_bank: str
    amount: int
    channel: str
    tx_timestamp: datetime
    device_ip: str
    location: str
    recipient_is_new: bool
    scenario_code: str
    ground_truth_is_suspicious: bool
    is_hard_example: bool
    network_group_id: str
    bank_local_score: float

    def to_bank_payload(self, session_id: str) -> Dict[str, Any]:
        """Formats payload in originating bank's native adapter dialect (no ground-truth labels leaked!)."""
        base = {
            "sender_bank": self.sender_bank,
            "receiver_bank": self.receiver_bank,
            "location": self.location,
            "device_ip": self.device_ip,
            "recipient_is_new": self.recipient_is_new,
            "source_system": "RED_TEAM_SIM",
            "session_id": session_id,
        }
        if self.sender_bank == "SBI":
            return {
                **base,
                "sbi_txn_ref": self.transaction_id,
                "remitter_acct_id": self.sender_account_id,
                "beneficiary_acct_id": self.receiver_account_id,
                "txn_amt_inr": self.amount,
                "posted_at": self.tx_timestamp.isoformat(),
                "rail": self.channel,
                "sbi_risk_score": round(self.bank_local_score, 2),
                "score_range": "0-100",
            }
        if self.sender_bank == "AXIS":
            return {
                **base,
                "axis_utr": self.transaction_id,
                "dr_account_id": self.sender_account_id,
                "cr_account_id": self.receiver_account_id,
                "dr_amount": self.amount,
                "value_date": self.tx_timestamp.isoformat(),
                "instrument": self.channel,
                "axis_anomaly_index": round(self.bank_local_score * 10.0, 1),
                "score_range": "0-1000",
            }
        # IOB native dialect (0.0 - 1.0 probability scale)
        return {
            **base,
            "iob_ref_no": self.transaction_id,
            "origin_acct": self.sender_account_id,
            "dest_acct": self.receiver_account_id,
            "transfer_value": self.amount,
            "tx_time": self.tx_timestamp.isoformat(),
            "channel_code": self.channel,
            "iob_sentinel_prob": round(min(max(self.bank_local_score / 100.0, 0.01), 0.99), 4),
            "score_range": "0.0-1.0",
        }


def build_synthetic_accounts(
    rng: random.Random,
    banks: List[str],
    num_accounts: int,
    scenario_code: str,
) -> List[Dict[str, Any]]:
    accounts: List[Dict[str, Any]] = []
    for i in range(max(num_accounts, 4)):
        bank = banks[i % len(banks)]
        suffix = f"RT{rng.randint(10000, 99999)}"
        acc_id = f"{bank}-{suffix}"
        role = "GENUINE"
        if i % 5 == 1:
            role = "MULE"
        elif i % 5 == 3:
            role = "DECEPTIVE_GENUINE"
        accounts.append(
            {
                "account_id": acc_id,
                "bank": bank,
                "ground_truth_role": role,
                "scenario_code": scenario_code,
                "initial_balance": rng.randint(40000, 2500000),
                "home_location": rng.choice(CITIES),
                "primary_device": rng.choice(DEVICES),
            }
        )
    return accounts


def generate_scenario_batch(
    rng: random.Random,
    scenario_code: str,
    accounts: List[Dict[str, Any]],
    banks: List[str],
    cross_bank_enabled: bool,
    connected_banks: int,
    base_time: datetime,
    batch_size: int = 4,
) -> List[GeneratedRedTx]:
    """Generates a coherent sequence of transactions representing a scenario family."""
    active_banks = banks[: max(1, min(connected_banks, len(banks)))]
    pool = [a for a in accounts if a["bank"] in active_banks] or accounts
    if len(pool) < 2:
        pool = accounts

    def _pick_pair(prefer_cross: bool) -> tuple[Dict[str, Any], Dict[str, Any]]:
        s = rng.choice(pool)
        candidates = [a for a in pool if a["account_id"] != s["account_id"]]
        if prefer_cross and cross_bank_enabled and len(active_banks) > 1:
            cross = [a for a in candidates if a["bank"] != s["bank"]]
            if cross:
                return s, rng.choice(cross)
        if not cross_bank_enabled:
            same = [a for a in candidates if a["bank"] == s["bank"]]
            if same:
                return s, rng.choice(same)
        return s, rng.choice(candidates)

    def _ip(dev: str) -> str:
        return f"{dev}:{rng.randint(14, 199)}.{rng.randint(1, 250)}.{rng.randint(1, 250)}.{rng.randint(2, 250)}"

    net_group = f"RTNET_{uuid.uuid4().hex[:8].upper()}"
    txs: List[GeneratedRedTx] = []

    if scenario_code in ("NORMAL_PERSONAL", "SALARY_AND_SPENDING", "GENUINE_BUSINESS"):
        for step in range(batch_size):
            s, r = _pick_pair(prefer_cross=(rng.random() < 0.25))
            amt = (
                rng.randint(45000, 220000)
                if scenario_code == "GENUINE_BUSINESS"
                else rng.randint(450, 18000)
            )
            ts = base_time + timedelta(minutes=step * rng.randint(15, 90))
            txs.append(
                GeneratedRedTx(
                    transaction_id=f"TXN_RT_{uuid.uuid4().hex[:10].upper()}",
                    sender_account_id=s["account_id"],
                    sender_bank=s["bank"],
                    receiver_account_id=r["account_id"],
                    receiver_bank=r["bank"],
                    amount=amt,
                    channel="NEFT" if scenario_code == "GENUINE_BUSINESS" else "UPI",
                    tx_timestamp=ts,
                    device_ip=_ip(s["primary_device"]),
                    location=s["home_location"],
                    recipient_is_new=False,
                    scenario_code=scenario_code,
                    ground_truth_is_suspicious=False,
                    is_hard_example=False,
                    network_group_id=net_group,
                    bank_local_score=rng.uniform(5.0, 26.0),
                )
            )
        return txs

    if scenario_code == "SUDDEN_BEHAVIOUR_CHANGE":
        # Hard deceptive case: 50% legitimate spike (relocation/travel), 50% compromised burst
        is_susp = rng.random() < 0.55
        s, r = _pick_pair(prefer_cross=True)
        for step in range(max(2, batch_size)):
            ts = base_time + timedelta(seconds=step * (40 if is_susp else 1800))
            txs.append(
                GeneratedRedTx(
                    transaction_id=f"TXN_RT_{uuid.uuid4().hex[:10].upper()}",
                    sender_account_id=s["account_id"],
                    sender_bank=s["bank"],
                    receiver_account_id=r["account_id"],
                    receiver_bank=r["bank"],
                    amount=rng.randint(25000, 95000),
                    channel="IMPS" if is_susp else "NEFT",
                    tx_timestamp=ts,
                    device_ip=_ip(rng.choice(DEVICES)),
                    location=rng.choice(CITIES),
                    recipient_is_new=True,
                    scenario_code=scenario_code,
                    ground_truth_is_suspicious=is_susp,
                    is_hard_example=True,
                    network_group_id=net_group,
                    bank_local_score=rng.uniform(35.0, 68.0),
                )
            )
        return txs

    if scenario_code in ("MULTI_INFLOW_OUTFLOW", "COMMON_RECIPIENT_FAN_IN", "MULE_ACCOUNT_NETWORK"):
        hub = rng.choice(pool)
        senders = [a for a in pool if a["account_id"] != hub["account_id"]][:3]
        receivers = [a for a in pool if a["account_id"] not in {hub["account_id"], *(x["account_id"] for x in senders)}][:2]
        if not receivers:
            receivers = [a for a in pool if a["account_id"] != hub["account_id"]][:1]
        t_cur = base_time
        for snd in senders:
            t_cur += timedelta(seconds=rng.randint(25, 120))
            txs.append(
                GeneratedRedTx(
                    transaction_id=f"TXN_RT_{uuid.uuid4().hex[:10].upper()}",
                    sender_account_id=snd["account_id"],
                    sender_bank=snd["bank"],
                    receiver_account_id=hub["account_id"],
                    receiver_bank=hub["bank"],
                    amount=rng.randint(18000, 65000),
                    channel=rng.choice(["UPI", "IMPS"]),
                    tx_timestamp=t_cur,
                    device_ip=_ip(snd["primary_device"]),
                    location=snd["home_location"],
                    recipient_is_new=True,
                    scenario_code=scenario_code,
                    ground_truth_is_suspicious=True,
                    is_hard_example=False,
                    network_group_id=net_group,
                    bank_local_score=rng.uniform(45.0, 88.0),
                )
            )
        if scenario_code != "COMMON_RECIPIENT_FAN_IN":
            for rcv in receivers:
                t_cur += timedelta(seconds=rng.randint(20, 90))
                txs.append(
                    GeneratedRedTx(
                        transaction_id=f"TXN_RT_{uuid.uuid4().hex[:10].upper()}",
                        sender_account_id=hub["account_id"],
                        sender_bank=hub["bank"],
                        receiver_account_id=rcv["account_id"],
                        receiver_bank=rcv["bank"],
                        amount=rng.randint(35000, 120000),
                        channel="IMPS",
                        tx_timestamp=t_cur,
                        device_ip=_ip("Laptop"),
                        location=rng.choice(CITIES),
                        recipient_is_new=True,
                        scenario_code=scenario_code,
                        ground_truth_is_suspicious=True,
                        is_hard_example=False,
                        network_group_id=net_group,
                        bank_local_score=rng.uniform(55.0, 92.0),
                    )
                )
        return txs

    if scenario_code in ("MULTI_HOP_CHAIN", "CROSS_BANK_MOVEMENT", "STRUCTURALLY_COMPLEX_CHAIN"):
        chain = rng.sample(pool, k=min(len(pool), 4))
        t_cur = base_time
        amt = rng.randint(45000, 140000)
        for idx in range(len(chain) - 1):
            t_cur += timedelta(seconds=rng.randint(30, 180))
            amt = max(5000, int(amt * rng.uniform(0.88, 0.98)))
            txs.append(
                GeneratedRedTx(
                    transaction_id=f"TXN_RT_{uuid.uuid4().hex[:10].upper()}",
                    sender_account_id=chain[idx]["account_id"],
                    sender_bank=chain[idx]["bank"],
                    receiver_account_id=chain[idx + 1]["account_id"],
                    receiver_bank=chain[idx + 1]["bank"],
                    amount=amt,
                    channel="IMPS" if chain[idx]["bank"] != chain[idx + 1]["bank"] else "UPI",
                    tx_timestamp=t_cur,
                    device_ip=_ip(rng.choice(DEVICES)),
                    location=rng.choice(CITIES),
                    recipient_is_new=True,
                    scenario_code=scenario_code,
                    ground_truth_is_suspicious=True,
                    is_hard_example=(scenario_code == "STRUCTURALLY_COMPLEX_CHAIN"),
                    network_group_id=net_group,
                    bank_local_score=rng.uniform(48.0, 86.0),
                )
            )
        if scenario_code == "HIGH_CONNECTIVITY_NETWORK" and len(chain) >= 3:
            txs.append(
                GeneratedRedTx(
                    transaction_id=f"TXN_RT_{uuid.uuid4().hex[:10].upper()}",
                    sender_account_id=chain[-1]["account_id"],
                    sender_bank=chain[-1]["bank"],
                    receiver_account_id=chain[0]["account_id"],
                    receiver_bank=chain[0]["bank"],
                    amount=max(4000, int(amt * 0.9)),
                    channel="IMPS",
                    tx_timestamp=t_cur + timedelta(seconds=45),
                    device_ip=_ip("Laptop"),
                    location=rng.choice(CITIES),
                    recipient_is_new=True,
                    scenario_code=scenario_code,
                    ground_truth_is_suspicious=True,
                    is_hard_example=True,
                    network_group_id=net_group,
                    bank_local_score=rng.uniform(55.0, 89.0),
                )
            )
        return txs

    # Remaining scenarios: REPEATED_SMALL_TRANSFERS, DORMANT_REACTIVATION, HIGH_CONNECTIVITY_NETWORK, MIXED_GENUINE_AND_SUSPICIOUS
    t_cur = base_time
    s, r = _pick_pair(prefer_cross=True)
    for step in range(max(3, batch_size)):
        t_cur += timedelta(seconds=rng.randint(25, 300))
        if scenario_code == "MIXED_GENUINE_AND_SUSPICIOUS":
            # Mix legitimate low-value utility/merchant leg with suspicious cross-bank relay leg
            is_susp = (step % 2 == 1)
            is_hard = True
            amt = rng.randint(600, 4500) if not is_susp else rng.randint(28000, 74000)
        elif scenario_code == "REPEATED_SMALL_TRANSFERS":
            is_susp = True
            is_hard = True
            amt = rng.randint(1900, 4950)  # Smurfing below naive thresholds!
        else:
            is_susp = True
            is_hard = (scenario_code == "HIGH_CONNECTIVITY_NETWORK")
            amt = rng.randint(15000, 85000)

        s_step, r_step = (s, r) if step < 2 else _pick_pair(prefer_cross=True)
        txs.append(
            GeneratedRedTx(
                transaction_id=f"TXN_RT_{uuid.uuid4().hex[:10].upper()}",
                sender_account_id=s_step["account_id"],
                sender_bank=s_step["bank"],
                receiver_account_id=r_step["account_id"],
                receiver_bank=r_step["bank"],
                amount=amt,
                channel=rng.choice(CHANNELS),
                tx_timestamp=t_cur,
                device_ip=_ip(rng.choice(DEVICES)),
                location=rng.choice(CITIES),
                recipient_is_new=is_susp,
                scenario_code=scenario_code,
                ground_truth_is_suspicious=is_susp,
                is_hard_example=is_hard,
                network_group_id=net_group,
                bank_local_score=rng.uniform(22.0, 72.0) if is_hard else rng.uniform(52.0, 90.0),
            )
        )
    return txs
