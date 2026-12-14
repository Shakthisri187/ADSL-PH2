"""
Normal-only synthetic banking world for the novelty-detection experiments.

* World: in-memory three-bank account universe (mirrors the simulator's account
  fields; zero database access).
* generate_background(): ordinary personal and business traffic with stable
  counterparties, a heavy-tailed merchant popularity, diurnal timing and account
  churn. NO mule patterns are ever generated here.

Determinism
-----------
Everything uses local RNGs (random.Random / numpy Generator) seeded from the data
seed, EXCEPT amount sampling, which delegates to the existing
simulator.normal_transaction_generator.NormalTransactionGenerator.generate_amount
(it uses the process-global `random` module). build_background() therefore calls
random.seed(seed) once before using it. This is deterministic in a single thread
but not thread-safe.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from simulator.normal_transaction_generator import (
    BANK_NAMES,
    LOCATIONS,
    NormalTransactionGenerator,
)

from .events import Event

HOUR_WEIGHTS = np.array(
    [0.3] * 6 + [1.0, 1.0] + [3.0] * 14 + [1.0, 1.0], dtype=float
)
HOUR_WEIGHTS = HOUR_WEIGHTS / HOUR_WEIGHTS.sum()

PERSONAL_TYPES = (["UPI", "IMPS", "NEFT", "BANK_TRANSFER"], [0.55, 0.20, 0.10, 0.15])
BUSINESS_TYPES = (["UPI", "IMPS", "NEFT", "BANK_TRANSFER"], [0.30, 0.15, 0.30, 0.25])


class World:
    """In-memory account universe with the interface NetworkPatternGenerator expects."""

    def __init__(self, seed: int, n_per_bank: int = 600, business_every: int = 6):
        rng = random.Random(seed ^ 0xA5A5)
        self.seed = seed
        self.accounts: List[dict] = []
        self.accounts_by_bank: Dict[str, List[dict]] = {b: [] for b in BANK_NAMES}
        self.accounts_by_id: Dict[str, dict] = {}
        self._devices: Dict[str, str] = {}
        self._rng = rng
        for b in BANK_NAMES:
            for i in range(1, n_per_bank + 1):
                acc_id = f"{b}-ACC-{i:04d}"
                is_biz = (i % business_every == 0)
                bal = rng.randint(150_000, 1_200_000) if is_biz else rng.randint(15_000, 250_000)
                acc = {
                    "account_id": acc_id,
                    "bank": b,
                    "account_type": "BUSINESS" if is_biz else "PERSONAL",
                    "current_balance": bal,
                    "home_location": rng.choice(LOCATIONS),
                }
                self.accounts.append(acc)
                self.accounts_by_bank[b].append(acc)
                self.accounts_by_id[acc_id] = acc
                self._devices[acc_id] = (
                    f"Mobile:{rng.randint(10, 223)}.{rng.randint(0, 255)}."
                    f"{rng.randint(0, 255)}.{rng.randint(1, 254)}"
                )

    # Interface used by simulator.patterns.NetworkPatternGenerator
    def get_account_device(self, account_id: str, allow_device_switch: bool = False) -> str:
        if allow_device_switch:
            return (
                f"Desktop:{self._rng.randint(10, 223)}.{self._rng.randint(0, 255)}."
                f"{self._rng.randint(0, 255)}.{self._rng.randint(1, 254)}"
            )
        return self._devices.get(account_id, "Mobile:10.0.0.1")

    def get_account_location(self, sender: dict, allow_location_switch: bool = False) -> str:
        if allow_location_switch:
            return self._rng.choice(LOCATIONS)
        return sender.get("home_location", "Chennai")

    def personal(self) -> List[dict]:
        return [a for a in self.accounts if a["account_type"] == "PERSONAL"]

    def business(self) -> List[dict]:
        return [a for a in self.accounts if a["account_type"] == "BUSINESS"]


@dataclass
class BackgroundConfig:
    days: int = 56
    scale: float = 1.0                              # multiplies all per-account rates
    start: datetime = field(default_factory=lambda: datetime(2026, 3, 1, 0, 0, 0))
    personal_rate: Tuple[float, float] = (0.05, 0.30)   # outgoing tx / account / day
    business_rate: Tuple[float, float] = (0.30, 1.00)
    personal_contacts: Tuple[int, int] = (3, 8)
    business_suppliers: Tuple[int, int] = (3, 12)
    same_bank_contact_prob: float = 0.60
    personal_to_contact_prob: float = 0.70
    merchant_zipf_exponent: float = 0.90
    churn_fraction: float = 0.08                    # accounts that go permanently quiet
    churn_day_range: Tuple[float, float] = (3.0, 30.0)


def diurnal_time(nprng: np.random.Generator, day0: datetime, day_offset: int) -> datetime:
    hour = int(nprng.choice(24, p=HOUR_WEIGHTS))
    return day0 + timedelta(days=int(day_offset), hours=hour,
                            minutes=int(nprng.integers(0, 60)),
                            seconds=int(nprng.integers(0, 60)))


def choose_churn(
    world: World,
    rng: random.Random,
    cfg: BackgroundConfig,
    exclude: Set[str],
) -> Dict[str, datetime]:
    """Accounts that stop all activity after a random day. Returns account -> last-active time."""
    eligible = [a["account_id"] for a in world.accounts if a["account_id"] not in exclude]
    n = int(round(cfg.churn_fraction * len(eligible)))
    chosen = rng.sample(eligible, n)
    out: Dict[str, datetime] = {}
    for acc in chosen:
        day = rng.uniform(*cfg.churn_day_range)
        out[acc] = cfg.start + timedelta(days=day)
    return out


def is_alive(inactive_since: Dict[str, datetime], acc: str, ts: datetime) -> bool:
    cut = inactive_since.get(acc)
    return cut is None or ts <= cut


def generate_background(
    world: World,
    seed: int,
    cfg: BackgroundConfig,
    inactive_since: Dict[str, datetime],
) -> List[Event]:
    """Background normal traffic. Contains no mule patterns by construction."""
    rng = random.Random(seed * 31 + 7)
    nprng = np.random.default_rng(seed * 31 + 7)

    random.seed(seed)  # global RNG: only NormalTransactionGenerator uses it (see module docstring)
    normal_gen = NormalTransactionGenerator(world.accounts_by_bank, world.accounts_by_id)

    business = world.business()
    personal = world.personal()
    # Heavy-tailed merchant popularity (Zipf over a seeded random ranking)
    ranked = business[:]
    rng.shuffle(ranked)
    cum = np.cumsum([1.0 / ((i + 1) ** cfg.merchant_zipf_exponent) for i in range(len(ranked))])
    merchant_cum = cum.tolist()

    by_bank = world.accounts_by_bank
    contacts: Dict[str, List[str]] = {}
    suppliers: Dict[str, List[str]] = {}
    for a in world.accounts:
        aid = a["account_id"]
        if a["account_type"] == "PERSONAL":
            k = rng.randint(*cfg.personal_contacts)
            lst: List[str] = []
            while len(lst) < k:
                pool = by_bank[a["bank"]] if rng.random() < cfg.same_bank_contact_prob else world.accounts
                c = rng.choice(pool)["account_id"]
                if c != aid and c not in lst:
                    lst.append(c)
            contacts[aid] = lst
        else:
            k = rng.randint(*cfg.business_suppliers)
            lst = []
            while len(lst) < k:
                c = rng.choice(business)["account_id"]
                if c != aid and c not in lst:
                    lst.append(c)
            suppliers[aid] = lst

    events: List[Event] = []
    for a in world.accounts:
        aid = a["account_id"]
        is_biz = a["account_type"] == "BUSINESS"
        lo, hi = cfg.business_rate if is_biz else cfg.personal_rate
        rate = rng.uniform(lo, hi) * cfg.scale
        n_ev = int(nprng.poisson(rate * cfg.days))
        types, weights = BUSINESS_TYPES if is_biz else PERSONAL_TYPES
        for _ in range(n_ev):
            ts = diurnal_time(nprng, cfg.start, int(nprng.integers(0, cfg.days)))
            if is_biz:
                u = rng.random()
                if u < 0.60:
                    rcv = rng.choice(suppliers[aid])
                elif u < 0.85:
                    rcv = ranked[_zipf_index(merchant_cum, rng)]["account_id"]
                else:
                    rcv = rng.choice(personal)["account_id"]
            else:
                if rng.random() < cfg.personal_to_contact_prob:
                    rcv = rng.choice(contacts[aid])
                else:
                    rcv = ranked[_zipf_index(merchant_cum, rng)]["account_id"]
            if rcv == aid:
                continue
            if not (is_alive(inactive_since, aid, ts) and is_alive(inactive_since, rcv, ts)):
                continue
            tx_type = rng.choices(types, weights=weights, k=1)[0]
            amount = normal_gen.generate_amount(tx_type, a["current_balance"], is_business=is_biz)
            events.append(Event(ts, aid, rcv, int(amount), tx_type, "normal", "BACKGROUND", ""))
    return events


def _zipf_index(cum: Sequence[float], rng: random.Random) -> int:
    x = rng.random() * cum[-1]
    lo, hi = 0, len(cum) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if cum[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    return lo
