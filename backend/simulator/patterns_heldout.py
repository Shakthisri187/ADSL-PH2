"""
Held-out mule topologies for novelty-detection evaluation.

IMPORTANT
---------
* This module is an EVALUATION-ONLY fixture. It must never be imported by any
  model-training, feature-engineering or live-platform code (gnn_detection*,
  xgboost_risk, adsl_opt, risk_engine, coordinator, network_monitoring,
  simulator/patterns.py ...). tests/test_patterns_heldout.py enforces this.
* The topologies are intentionally structurally different from the 7 known
  templates in simulator/patterns.py (multi-hop chain, fan-in, fan-out, rapid
  forwarding, diamond split/merge, circular flow, dispersion + sink).
* Every topology is deterministic given the RNG inside the TopologyContext and
  is configurable through its dataclass config.
* It is self-contained: it has no dependency on the database, the simulator
  engine, or any other repo module.

Topologies
----------
DORMANT_BURST   accounts silent for >= N days suddenly pass money through
PEEL_CHAIN      long linear chain; each hop forwards most funds and peels a little
SCATTER_GATHER  wide, shallow, multi-bank scatter then gather with random delays
SLOW_LAYERING   layered ladder with dwell times far above the 120 s rapid-forward
                threshold and sub-threshold chunking
MERCHANT_MASK   a mule that collects many small payments like a shop and then
                forwards most of it in one or two transfers

Ground-truth roles: "source", "intermediary", "collector", "cashout".
Positives for evaluation are POSITIVE_ROLES; IGNORED_ROLES are neither scored as
positives nor as negatives.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from typing import Callable, Dict, List, Optional, Set, Tuple

HELDOUT_TOPOLOGIES: Tuple[str, ...] = (
    "DORMANT_BURST",
    "PEEL_CHAIN",
    "SCATTER_GATHER",
    "SLOW_LAYERING",
    "MERCHANT_MASK",
)

# Names of the 7 known templates in simulator/patterns.py (for the disjointness test only).
KNOWN_TEMPLATE_NAMES: Tuple[str, ...] = (
    "MULTI_HOP_CHAIN",
    "FAN_IN",
    "FAN_OUT",
    "RAPID_FORWARDING",
    "DIAMOND_SPLIT_MERGE",
    "CIRCULAR_FLOW",
    "MULE_DISPERSION_AND_SINK",
)

POSITIVE_ROLES = frozenset({"intermediary", "collector"})
IGNORED_ROLES = frozenset({"source", "cashout"})

TX_TYPES: Tuple[str, ...] = ("UPI", "IMPS", "NEFT", "BANK_TRANSFER")

RAPID_FORWARD_THRESHOLD_S = 120.0  # same threshold as labels.py / graph_engine.py


class TopologyUnavailable(Exception):
    """Raised when the account pool cannot satisfy a topology's requirements."""


@dataclass(frozen=True)
class Step:
    ts: datetime
    sender: str
    receiver: str
    amount: int
    tx_type: str


@dataclass
class TopologyInstance:
    topology: str
    instance_id: str
    steps: List[Step]
    roles: Dict[str, str]


@dataclass
class TopologyContext:
    """
    rng             local RNG (never the global `random`)
    accounts        eligible accounts: dicts with account_id, bank, account_type, current_balance
    inactive_since  account_id -> last normal-activity time, for accounts that went
                    permanently inactive in the background world
    window_start/end  injection window (the instance start is drawn inside it)
    used            account ids already consumed by earlier instances (mutated)
    """
    rng: random.Random
    accounts: List[dict]
    inactive_since: Dict[str, datetime]
    window_start: datetime
    window_end: datetime
    used: Set[str] = field(default_factory=set)


# ── Configs ──────────────────────────────────────────────────────────────────

@dataclass
class DormantBurstConfig:
    dormant_days: float = 14.0
    n_mules: Tuple[int, int] = (3, 6)
    n_sources: Tuple[int, int] = (2, 4)
    n_collectors: Tuple[int, int] = (1, 2)
    amount: Tuple[int, int] = (20_000, 150_000)
    burst_duration_s: Tuple[float, float] = (300.0, 1800.0)
    forward_delay_s: Tuple[float, float] = (20.0, 600.0)
    forward_ratio: Tuple[float, float] = (0.85, 0.95)
    start_frac: Tuple[float, float] = (0.0, 0.6)


@dataclass
class PeelChainConfig:
    hops: Tuple[int, int] = (6, 15)
    peel_fraction: Tuple[float, float] = (0.02, 0.08)
    hop_delay_s: Tuple[float, float] = (150.0, 5400.0)
    peel_offset_s: Tuple[float, float] = (1.0, 45.0)
    n_cashout: Tuple[int, int] = (2, 3)
    amount: Tuple[int, int] = (40_000, 400_000)
    start_frac: Tuple[float, float] = (0.0, 0.5)


@dataclass
class ScatterGatherConfig:
    n_scatter: Tuple[int, int] = (8, 20)
    n_gather: Tuple[int, int] = (2, 4)
    amount: Tuple[int, int] = (200_000, 900_000)
    scatter_spread_s: Tuple[float, float] = (60.0, 3 * 3600.0)
    gather_delay_s: Tuple[float, float] = (600.0, 6 * 3600.0)
    forward_ratio: Tuple[float, float] = (0.88, 0.97)
    start_frac: Tuple[float, float] = (0.0, 0.5)


@dataclass
class SlowLayeringConfig:
    layers: Tuple[int, int] = (3, 4)
    width: Tuple[int, int] = (2, 3)
    dwell_s: Tuple[float, float] = (6 * 3600.0, 24 * 3600.0)   # >> 120 s
    chunk_spacing_s: Tuple[float, float] = (600.0, 5400.0)
    chunk_cap: int = 49_500            # sub-threshold chunking
    chunks_per_forward: Tuple[int, int] = (2, 4)
    amount: Tuple[int, int] = (120_000, 600_000)
    forward_ratio: Tuple[float, float] = (0.95, 0.99)
    start_frac: Tuple[float, float] = (0.0, 0.15)


@dataclass
class MerchantMaskConfig:
    n_payers: Tuple[int, int] = (30, 80)
    payment: Tuple[int, int] = (200, 3000)
    collect_hours: Tuple[float, float] = (24.0, 72.0)
    forward_delay_s: Tuple[float, float] = (3600.0, 12 * 3600.0)
    forward_ratio: Tuple[float, float] = (0.80, 0.92)
    n_forward_transfers: Tuple[int, int] = (1, 2)
    start_frac: Tuple[float, float] = (0.0, 0.5)


# ── Helpers ──────────────────────────────────────────────────────────────────

def _pick(
    ctx: TopologyContext,
    n: int,
    pred: Optional[Callable[[dict], bool]] = None,
) -> List[dict]:
    pool = [
        a for a in ctx.accounts
        if a["account_id"] not in ctx.used and (pred is None or pred(a))
    ]
    if len(pool) < n:
        raise TopologyUnavailable(f"need {n} accounts, only {len(pool)} eligible")
    chosen = ctx.rng.sample(pool, n)
    ctx.used.update(a["account_id"] for a in chosen)
    return chosen


def _rand_time(ctx: TopologyContext, frac: Tuple[float, float]) -> datetime:
    span = (ctx.window_end - ctx.window_start).total_seconds()
    off = ctx.rng.uniform(frac[0], frac[1]) * span
    return ctx.window_start + timedelta(seconds=off)


def _amt(rng: random.Random, lo: int, hi: int, cap: Optional[int] = None) -> int:
    v = rng.randint(int(lo), int(hi))
    if cap is not None:
        v = min(v, int(cap))
    return max(100, int(v))


def _tx(rng: random.Random) -> str:
    return rng.choice(TX_TYPES)


def _u(rng: random.Random, rg: Tuple[float, float]) -> float:
    return rng.uniform(rg[0], rg[1])


def _balance_cap(a: dict) -> int:
    return int(0.9 * float(a.get("current_balance", 0)))


# ── Topology builders ────────────────────────────────────────────────────────

def build_dormant_burst(ctx: TopologyContext, cfg: DormantBurstConfig, instance_id: str) -> TopologyInstance:
    rng = ctx.rng
    t0 = _rand_time(ctx, cfg.start_frac)
    cutoff = t0 - timedelta(days=cfg.dormant_days)

    def dormant(a: dict) -> bool:
        la = ctx.inactive_since.get(a["account_id"])
        return la is not None and la <= cutoff

    mules = _pick(ctx, rng.randint(*cfg.n_mules), dormant)
    sources = _pick(
        ctx, rng.randint(*cfg.n_sources),
        lambda a: a["account_id"] not in ctx.inactive_since and a["current_balance"] >= 30_000,
    )
    collectors = _pick(
        ctx, rng.randint(*cfg.n_collectors),
        lambda a: a["account_id"] not in ctx.inactive_since,
    )

    steps: List[Step] = []
    roles: Dict[str, str] = {}
    for s in sources:
        roles[s["account_id"]] = "source"
    for c in collectors:
        roles[c["account_id"]] = "collector"

    for m in mules:
        roles[m["account_id"]] = "intermediary"
        received = 0
        last_in = t0
        for s in rng.sample(sources, k=min(len(sources), rng.choice([1, 2]))):
            amount = _amt(rng, *cfg.amount, cap=_balance_cap(s))
            t = t0 + timedelta(seconds=rng.uniform(0.0, _u(rng, cfg.burst_duration_s)))
            steps.append(Step(t, s["account_id"], m["account_id"], amount, _tx(rng)))
            received += amount
            last_in = max(last_in, t)
        fwd_t = last_in + timedelta(seconds=_u(rng, cfg.forward_delay_s))
        dest = rng.choice(collectors)
        steps.append(Step(fwd_t, m["account_id"], dest["account_id"],
                          max(100, int(received * _u(rng, cfg.forward_ratio))), _tx(rng)))
    steps.sort(key=lambda s: s.ts)
    return TopologyInstance("DORMANT_BURST", instance_id, steps, roles)


def build_peel_chain(ctx: TopologyContext, cfg: PeelChainConfig, instance_id: str) -> TopologyInstance:
    rng = ctx.rng
    n = rng.randint(*cfg.hops)
    source = _pick(ctx, 1, lambda a: a["current_balance"] >= 60_000)[0]
    chain = _pick(ctx, n)
    collector = _pick(ctx, 1)[0]
    cashouts = _pick(ctx, rng.randint(*cfg.n_cashout))

    roles = {source["account_id"]: "source", collector["account_id"]: "collector"}
    for a in chain:
        roles[a["account_id"]] = "intermediary"
    for a in cashouts:
        roles[a["account_id"]] = "cashout"

    t = _rand_time(ctx, cfg.start_frac)
    amount = _amt(rng, *cfg.amount, cap=_balance_cap(source))
    steps = [Step(t, source["account_id"], chain[0]["account_id"], amount, _tx(rng))]
    for i, node in enumerate(chain):
        nxt = chain[i + 1] if i + 1 < n else collector
        t = t + timedelta(seconds=_u(rng, cfg.hop_delay_s))
        peel = int(amount * _u(rng, cfg.peel_fraction))
        fwd = amount - peel
        steps.append(Step(t, node["account_id"], nxt["account_id"], max(100, fwd), _tx(rng)))
        if peel >= 100:
            steps.append(Step(t + timedelta(seconds=_u(rng, cfg.peel_offset_s)),
                              node["account_id"], rng.choice(cashouts)["account_id"], peel, _tx(rng)))
        amount = fwd
    steps.sort(key=lambda s: s.ts)
    return TopologyInstance("PEEL_CHAIN", instance_id, steps, roles)


def build_scatter_gather(ctx: TopologyContext, cfg: ScatterGatherConfig, instance_id: str) -> TopologyInstance:
    rng = ctx.rng
    source = _pick(ctx, 1, lambda a: a["current_balance"] >= 150_000)[0]
    scatter = _pick(ctx, rng.randint(*cfg.n_scatter))
    gatherers = _pick(ctx, rng.randint(*cfg.n_gather))

    roles = {source["account_id"]: "source"}
    for a in scatter:
        roles[a["account_id"]] = "intermediary"
    for a in gatherers:
        roles[a["account_id"]] = "collector"

    t0 = _rand_time(ctx, cfg.start_frac)
    total = _amt(rng, *cfg.amount, cap=_balance_cap(source))
    weights = [rng.random() + 0.2 for _ in scatter]
    wsum = sum(weights)
    spread = _u(rng, cfg.scatter_spread_s)

    steps: List[Step] = []
    for a, w in zip(scatter, weights):
        part = max(100, int(total * w / wsum))
        t_in = t0 + timedelta(seconds=rng.uniform(0.0, spread))
        steps.append(Step(t_in, source["account_id"], a["account_id"], part, _tx(rng)))
        t_out = t_in + timedelta(seconds=_u(rng, cfg.gather_delay_s))
        dest = rng.choice(gatherers)
        steps.append(Step(t_out, a["account_id"], dest["account_id"],
                          max(100, int(part * _u(rng, cfg.forward_ratio))), _tx(rng)))
    steps.sort(key=lambda s: s.ts)
    return TopologyInstance("SCATTER_GATHER", instance_id, steps, roles)


def build_slow_layering(ctx: TopologyContext, cfg: SlowLayeringConfig, instance_id: str) -> TopologyInstance:
    rng = ctx.rng
    n_layers = rng.randint(*cfg.layers)
    width = rng.randint(*cfg.width)
    source = _pick(ctx, 1, lambda a: a["current_balance"] >= 150_000)[0]
    layers = [_pick(ctx, width) for _ in range(n_layers)]
    collector = _pick(ctx, 1)[0]

    roles = {source["account_id"]: "source", collector["account_id"]: "collector"}
    for layer in layers:
        for a in layer:
            roles[a["account_id"]] = "intermediary"

    t0 = _rand_time(ctx, cfg.start_frac)
    total = _amt(rng, *cfg.amount, cap=_balance_cap(source))

    steps: List[Step] = []
    inflows: Dict[str, List[Tuple[datetime, int]]] = {}

    def send(t: datetime, snd: str, rcv: str, amount: int) -> None:
        steps.append(Step(t, snd, rcv, max(100, int(amount)), _tx(rng)))
        inflows.setdefault(rcv, []).append((t, max(100, int(amount))))

    # Source -> layer 0, sub-threshold chunks
    n_chunks = max(rng.randint(*cfg.chunks_per_forward) * width, math.ceil(total / cfg.chunk_cap))
    chunk = total // n_chunks
    t = t0
    for k in range(n_chunks):
        send(t, source["account_id"], layers[0][k % width]["account_id"], chunk)
        t = t + timedelta(seconds=_u(rng, cfg.chunk_spacing_s))

    for li, layer in enumerate(layers):
        targets = layers[li + 1] if li + 1 < n_layers else [collector]
        for a in layer:
            recv = inflows.get(a["account_id"], [])
            if not recv:
                continue
            last_in = max(r[0] for r in recv)
            held = sum(r[1] for r in recv)
            out_total = int(held * _u(rng, cfg.forward_ratio))
            k_chunks = max(rng.randint(*cfg.chunks_per_forward), math.ceil(out_total / cfg.chunk_cap))
            piece = out_total // k_chunks
            t_send = last_in + timedelta(seconds=_u(rng, cfg.dwell_s))
            for _ in range(k_chunks):
                send(t_send, a["account_id"], rng.choice(targets)["account_id"], piece)
                t_send = t_send + timedelta(seconds=_u(rng, cfg.chunk_spacing_s))
    steps.sort(key=lambda s: s.ts)
    return TopologyInstance("SLOW_LAYERING", instance_id, steps, roles)


def build_merchant_mask(ctx: TopologyContext, cfg: MerchantMaskConfig, instance_id: str) -> TopologyInstance:
    rng = ctx.rng
    mask = _pick(ctx, 1, lambda a: a.get("account_type") == "BUSINESS")[0]
    payers = _pick(ctx, rng.randint(*cfg.n_payers),
                   lambda a: a.get("account_type") != "BUSINESS" and a["account_id"] not in ctx.inactive_since)
    collector = _pick(ctx, 1, lambda a: a["bank"] != mask["bank"] and a["account_id"] not in ctx.inactive_since)[0]

    roles = {mask["account_id"]: "intermediary", collector["account_id"]: "collector"}
    for p in payers:
        roles[p["account_id"]] = "source"

    t0 = _rand_time(ctx, cfg.start_frac)
    collect_s = _u(rng, cfg.collect_hours) * 3600.0
    steps: List[Step] = []
    collected = 0
    last_in = t0
    for p in payers:
        amount = _amt(rng, *cfg.payment, cap=_balance_cap(p))
        t = t0 + timedelta(seconds=rng.uniform(0.0, collect_s))
        steps.append(Step(t, p["account_id"], mask["account_id"], amount, "UPI"))
        collected += amount
        last_in = max(last_in, t)

    n_fwd = rng.randint(*cfg.n_forward_transfers)
    out_total = int(collected * _u(rng, cfg.forward_ratio))
    t_out = last_in + timedelta(seconds=_u(rng, cfg.forward_delay_s))
    for k in range(n_fwd):
        steps.append(Step(t_out, mask["account_id"], collector["account_id"],
                          max(100, out_total // n_fwd), _tx(rng)))
        t_out = t_out + timedelta(seconds=rng.uniform(600.0, 7200.0))
    steps.sort(key=lambda s: s.ts)
    return TopologyInstance("MERCHANT_MASK", instance_id, steps, roles)


# ── Public generator ─────────────────────────────────────────────────────────

class HeldoutTopologyGenerator:
    """Configurable, seedable facade over the five held-out topologies."""

    def __init__(
        self,
        dormant: Optional[DormantBurstConfig] = None,
        peel: Optional[PeelChainConfig] = None,
        scatter: Optional[ScatterGatherConfig] = None,
        slow: Optional[SlowLayeringConfig] = None,
        mask: Optional[MerchantMaskConfig] = None,
    ):
        self.configs = {
            "DORMANT_BURST": dormant or DormantBurstConfig(),
            "PEEL_CHAIN": peel or PeelChainConfig(),
            "SCATTER_GATHER": scatter or ScatterGatherConfig(),
            "SLOW_LAYERING": slow or SlowLayeringConfig(),
            "MERCHANT_MASK": mask or MerchantMaskConfig(),
        }
        self._builders = {
            "DORMANT_BURST": build_dormant_burst,
            "PEEL_CHAIN": build_peel_chain,
            "SCATTER_GATHER": build_scatter_gather,
            "SLOW_LAYERING": build_slow_layering,
            "MERCHANT_MASK": build_merchant_mask,
        }

    def generate(self, topology: str, ctx: TopologyContext, instance_id: str) -> TopologyInstance:
        if topology not in self._builders:
            raise KeyError(f"unknown held-out topology: {topology}")
        return self._builders[topology](ctx, self.configs[topology], instance_id)

    def describe(self) -> Dict[str, dict]:
        return {k: asdict(v) for k, v in self.configs.items()}
