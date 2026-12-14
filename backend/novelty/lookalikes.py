"""
Innocent lookalikes: NORMAL behaviours that superficially resemble laundering.

They belong to the normal world, so they appear in the training, validation and
test graphs at the same rate. Ground truth marks them as NORMAL; the evaluation
reports false positives on them separately.

  SHOP       many small inbound payments from distinct customers, outflows are
             weekly supplier payments plus a weekly settlement to the owner
  PAYROLL    a company funded by clients pays 20-60 employees in a short burst
             (weekly / fortnightly / monthly) - resembles dispersion
  FAMILY     a payer settles a bill and 2-5 relatives reimburse within minutes-hours
  RECURRING  rent / EMI / utility payments on a fixed period

This module is part of the normal world and is safe to use in training pipelines.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Set, Tuple

import numpy as np

from .events import Event
from .world import BackgroundConfig, World


@dataclass
class LookalikeConfig:
    n_shops: int = 12
    n_payroll: int = 5
    n_family: int = 25
    recurring_fraction: float = 0.08
    shop_customers_per_day: Tuple[float, float] = (3.0, 10.0)
    shop_payment: Tuple[int, int] = (100, 2500)
    payroll_employees: Tuple[int, int] = (20, 60)
    payroll_periods_days: Tuple[int, ...] = (7, 14, 30)
    payroll_pay_gap_s: Tuple[float, float] = (2.0, 25.0)
    family_size: Tuple[int, int] = (3, 6)
    family_gap_days: float = 6.0


@dataclass
class LookalikePlan:
    shops: List[dict] = field(default_factory=list)          # {"owner", "settlement", "suppliers"}
    payrolls: List[dict] = field(default_factory=list)       # {"company", "employees", "period", "phase"}
    families: List[dict] = field(default_factory=list)       # {"members"} (members[0] is payer)
    recurring: List[dict] = field(default_factory=list)      # {"payer", "payee", "amount", "phase"}
    hub_kind: Dict[str, str] = field(default_factory=dict)   # account -> kind (hubs only)

    @property
    def reserved(self) -> Set[str]:
        return set(self.hub_kind.keys())


def plan_lookalikes(
    world: World, rng: random.Random, cfg: LookalikeConfig, exclude: Set[str]
) -> LookalikePlan:
    plan = LookalikePlan()
    taken: Set[str] = set(exclude)

    def take(pool: List[dict], n: int) -> List[dict]:
        cand = [a for a in pool if a["account_id"] not in taken]
        chosen = rng.sample(cand, n)
        taken.update(a["account_id"] for a in chosen)
        return chosen

    business = world.business()
    personal = world.personal()

    for owner in take(business, cfg.n_shops):
        settlement = rng.choice([a for a in world.accounts if a["account_id"] != owner["account_id"]])
        sup = rng.sample([b for b in business if b["account_id"] != owner["account_id"]], rng.randint(2, 5))
        plan.shops.append({
            "owner": owner["account_id"],
            "settlement": settlement["account_id"],
            "suppliers": [s["account_id"] for s in sup],
        })
        plan.hub_kind[owner["account_id"]] = "LOOKALIKE_SHOP"

    for company in take(business, cfg.n_payroll):
        n_emp = rng.randint(*cfg.payroll_employees)
        employees = rng.sample(personal, n_emp)
        plan.payrolls.append({
            "company": company["account_id"],
            "employees": [e["account_id"] for e in employees],
            "period": rng.choice(cfg.payroll_periods_days),
            "phase": rng.uniform(0.0, 7.0),
        })
        plan.hub_kind[company["account_id"]] = "LOOKALIKE_PAYROLL"

    for _ in range(cfg.n_family):
        size = rng.randint(*cfg.family_size)
        members = take(personal, size)
        plan.families.append({"members": [m["account_id"] for m in members]})
        for m in members:
            plan.hub_kind[m["account_id"]] = "LOOKALIKE_FAMILY"

    n_rec = int(round(cfg.recurring_fraction * len(personal)))
    for payer in take(personal, n_rec):
        payee_pool = business if rng.random() < 0.7 else personal
        payee = rng.choice([a for a in payee_pool if a["account_id"] != payer["account_id"]])
        plan.recurring.append({
            "payer": payer["account_id"],
            "payee": payee["account_id"],
            "amount": rng.randint(3000, 25000),
            "phase": rng.uniform(0.0, 30.0),
        })
        # recurring payers are ordinary customers, not "hubs": no hub_kind entry
    return plan


def _jitter(nprng: np.random.Generator, base: datetime, max_minutes: int = 90) -> datetime:
    return base + timedelta(minutes=int(nprng.integers(0, max_minutes)),
                            seconds=int(nprng.integers(0, 60)))


def generate_lookalike_events(
    plan: LookalikePlan,
    world: World,
    seed: int,
    cfg: LookalikeConfig,
    bg: BackgroundConfig,
) -> List[Event]:
    rng = random.Random(seed * 53 + 11)
    nprng = np.random.default_rng(seed * 53 + 11)
    personal = world.personal()
    business = world.business()
    start, days = bg.start, bg.days
    out: List[Event] = []
    horizon = start + timedelta(days=days)

    # ── Shops ────────────────────────────────────────────────────────────────
    for i, shop in enumerate(plan.shops):
        owner = shop["owner"]
        rate = rng.uniform(*cfg.shop_customers_per_day) * bg.scale
        revenue_by_day = [0] * days
        inbound: List[Event] = []
        for d in range(days):
            for _ in range(int(nprng.poisson(rate))):
                cust = rng.choice(personal)["account_id"]
                if cust == owner:
                    continue
                ts = _jitter(nprng, start + timedelta(days=d, hours=int(nprng.integers(8, 22))), 60)
                amt = int(np.exp(nprng.uniform(np.log(cfg.shop_payment[0]), np.log(cfg.shop_payment[1]))))
                tx_type = "UPI" if rng.random() < 0.8 else "IMPS"
                inbound.append(Event(ts, cust, owner, max(100, amt), tx_type, "normal",
                                     "LOOKALIKE_SHOP", f"SHOP-{i}"))
                revenue_by_day[d] += amt
        out.extend(inbound)
        offset = rng.randint(0, 6)
        for d in range(offset + 7, days, 7):
            week_rev = sum(revenue_by_day[max(0, d - 7):d])
            if week_rev <= 0:
                continue
            base = start + timedelta(days=d, hours=18)
            sup_share = rng.uniform(0.45, 0.65)
            for sup in shop["suppliers"]:
                amt = int(week_rev * sup_share / len(shop["suppliers"]))
                if amt >= 100:
                    out.append(Event(_jitter(nprng, base), owner, sup, amt,
                                     rng.choice(["NEFT", "IMPS", "BANK_TRANSFER"]),
                                     "normal", "LOOKALIKE_SHOP", f"SHOP-{i}"))
            settle = int(week_rev * rng.uniform(0.15, 0.30))
            if settle >= 100 and shop["settlement"] != owner:
                out.append(Event(_jitter(nprng, base + timedelta(hours=1)), owner, shop["settlement"],
                                 settle, "NEFT", "normal", "LOOKALIKE_SHOP", f"SHOP-{i}"))

    # ── Payroll ──────────────────────────────────────────────────────────────
    for i, pr in enumerate(plan.payrolls):
        company, emps, period = pr["company"], pr["employees"], pr["period"]
        scale = min(1.0, max(0.25, period / 30.0))
        salaries = {e: int(rng.uniform(15_000, 45_000) * scale) for e in emps}
        day = pr["phase"]
        while day < days:
            pay_start = start + timedelta(days=day, hours=10)
            total = sum(salaries.values())
            n_clients = rng.randint(3, 6)
            fund_total = total * rng.uniform(1.0, 1.1)
            clients = rng.sample([b for b in business if b["account_id"] != company], n_clients)
            for c in clients:
                ts = pay_start - timedelta(days=rng.uniform(1.0, 5.0))
                if ts >= start:
                    out.append(Event(ts, c["account_id"], company, max(100, int(fund_total / n_clients)),
                                     rng.choice(["NEFT", "BANK_TRANSFER"]), "normal",
                                     "LOOKALIKE_PAYROLL", f"PAY-{i}"))
            t = pay_start
            for e in emps:
                t = t + timedelta(seconds=rng.uniform(*cfg.payroll_pay_gap_s))
                out.append(Event(t, company, e, max(100, salaries[e]), "BANK_TRANSFER", "normal",
                                 "LOOKALIKE_PAYROLL", f"PAY-{i}"))
            day += period

    # ── Family bill splits ───────────────────────────────────────────────────
    for i, fam in enumerate(plan.families):
        members = fam["members"]
        payer, others = members[0], members[1:]
        t = start + timedelta(days=float(nprng.exponential(cfg.family_gap_days)))
        while t < horizon:
            merchant = rng.choice(business)["account_id"]
            bill = rng.randint(1500, 12_000)
            out.append(Event(t, payer, merchant, bill, "UPI", "normal", "LOOKALIKE_FAMILY", f"FAM-{i}"))
            share = max(100, bill // len(members))
            for o in others:
                out.append(Event(t + timedelta(seconds=rng.uniform(120.0, 10_800.0)), o, payer, share,
                                 "UPI", "normal", "LOOKALIKE_FAMILY", f"FAM-{i}"))
            t = t + timedelta(days=float(nprng.exponential(cfg.family_gap_days)))

    # ── Recurring payments ───────────────────────────────────────────────────
    for i, rec in enumerate(plan.recurring):
        day = rec["phase"]
        while day < days:
            ts = _jitter(nprng, start + timedelta(days=day, hours=9), 30)
            out.append(Event(ts, rec["payer"], rec["payee"], rec["amount"],
                             rng.choice(["NEFT", "UPI"]), "normal", "LOOKALIKE_RECURRING", f"REC-{i}"))
            day += 30.0

    out = [e for e in out if start <= e.ts < horizon and e.sender != e.receiver]
    return out
