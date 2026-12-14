"""
Dataset generator for the novelty-detection experiments.

Per data seed it produces five chronological transaction graphs:

  train         normal traffic in [0, 55%]          (normal-only)
  val           normal traffic in [0, 70%]          (normal-only)
  test_known    normal [0, 85%] + the 7 KNOWN mule templates injected in (70%, 85%]
  test_heldout  normal [0, 85%] + 5 HELD-OUT topologies injected in (70%, 85%]
  test_mixed    normal [0, 85%] + both

Graphs are cumulative (as in the existing 55/70/85 protocol) and are built with the
platform's own TransactionNetworkGraph, so the 22 node / 10 edge features produced
by gnn_detection.graph_features are directly applicable.

Ground truth comes from the generator (injected roles), never from labels.py.
Evaluation cohort per test graph = accounts with >= 1 transaction in the test window
(70%, 85%]; accounts whose only roles are "source"/"cashout" are ignored.

Nothing here touches PostgreSQL or any existing model file.
"""

from __future__ import annotations

import csv
import hashlib
import json
import pickle
import random
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from network_monitoring.graph_engine import TransactionNetworkGraph

from .events import Event
from .lookalikes import LookalikeConfig, generate_lookalike_events, plan_lookalikes
from .world import BackgroundConfig, World, choose_churn, generate_background, is_alive

GRAPH_NAMES = ("train", "val", "test_known", "test_heldout", "test_mixed")
TEST_GRAPHS = ("test_known", "test_heldout", "test_mixed")

KNOWN_PATTERN_METHODS = {
    "MULTI_HOP_CHAIN": "_schedule_multi_hop_chain",
    "FAN_IN": "_schedule_fan_in",
    "FAN_OUT": "_schedule_fan_out",
    "RAPID_FORWARDING": "_schedule_rapid_forwarding",
    "DIAMOND_SPLIT_MERGE": "_schedule_diamond_pattern",
    "CIRCULAR_FLOW": "_schedule_circular_flow",
    "MULE_DISPERSION_AND_SINK": "_schedule_mule_sink_flow",
}

POSITIVE_ROLES = frozenset({"intermediary", "collector"})
IGNORED_ROLES = frozenset({"source", "cashout", "terminal_innocent"})


@dataclass
class DatasetConfig:
    n_per_bank: int = 600
    train_frac: float = 0.55
    val_frac: float = 0.70
    test_frac: float = 0.85
    heldout_instances: Dict[str, int] = field(default_factory=lambda: {
        "DORMANT_BURST": 3,
        "PEEL_CHAIN": 3,
        "SCATTER_GATHER": 2,
        "SLOW_LAYERING": 3,
        "MERCHANT_MASK": 4,
    })
    known_instances_per_pattern: int = 3
    background: BackgroundConfig = field(default_factory=BackgroundConfig)
    lookalikes: LookalikeConfig = field(default_factory=LookalikeConfig)


@dataclass
class NoveltyDataset:
    seed: int
    config: DatasetConfig
    graphs: Dict[str, Any]                       # name -> networkx.DiGraph
    truth: List[Dict[str, str]]                  # account/instance rows (injected + lookalike)
    cohorts: Dict[str, List[str]]                # test graph -> evaluation cohort accounts
    manifest: Dict[str, Any]
    accounts: Dict[str, dict]                    # account_id -> account dict

    # ── Ground-truth helpers ────────────────────────────────────────────────
    def _families_in(self, graph_name: str) -> Set[str]:
        return {
            "train": set(), "val": set(),
            "test_known": {"known"}, "test_heldout": {"heldout"},
            "test_mixed": {"known", "heldout"},
        }[graph_name]

    def eval_rows(self, graph_name: str) -> List[Dict[str, Any]]:
        """
        One row per evaluated account in a test graph:
        account_id, y (1 = injected mule role present in this graph), family, topology,
        is_lookalike, lookalike_kind, bank, account_type.
        """
        fams = self._families_in(graph_name)
        roles: Dict[str, List[Tuple[str, str, str]]] = {}
        lookalike: Dict[str, str] = {}
        for r in self.truth:
            if r["family"] == "lookalike":
                lookalike[r["account_id"]] = r["topology"]
            elif r["family"] in fams:
                roles.setdefault(r["account_id"], []).append((r["family"], r["topology"], r["role"]))

        rows: List[Dict[str, Any]] = []
        for acc in self.cohorts.get(graph_name, []):
            rl = roles.get(acc, [])
            positive = [x for x in rl if x[2] in POSITIVE_ROLES]
            if not positive and rl and all(x[2] in IGNORED_ROLES for x in rl):
                continue  # ignored account
            fam = positive[0][0] if positive else "normal"
            topo = positive[0][1] if positive else "NORMAL"
            rows.append({
                "account_id": acc,
                "y": 1 if positive else 0,
                "family": fam,
                "topology": topo,
                "is_lookalike": acc in lookalike,
                "lookalike_kind": lookalike.get(acc, ""),
                "bank": self.accounts[acc]["bank"],
                "account_type": self.accounts[acc]["account_type"],
            })
        return rows

    # ── Persistence ─────────────────────────────────────────────────────────
    def save(self, out_dir: Path, save_graphs: bool = True) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "manifest.json").write_text(json.dumps(self.manifest, indent=2, default=str))
        (out_dir / "cohorts.json").write_text(json.dumps(self.cohorts))
        with open(out_dir / "ground_truth.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["account_id", "family", "topology", "instance_id", "role"])
            w.writeheader()
            w.writerows(self.truth)
        if save_graphs:
            for name, g in self.graphs.items():
                with open(out_dir / f"G_{name}.pkl", "wb") as f:
                    pickle.dump(g, f, protocol=pickle.HIGHEST_PROTOCOL)


# ── Graph construction ───────────────────────────────────────────────────────

def _events_hash(events: Iterable[Event]) -> str:
    h = hashlib.sha256()
    for e in sorted(events, key=lambda x: (x.ts, x.sender, x.receiver, x.amount, x.tx_id)):
        h.update(f"{e.ts.isoformat()}|{e.sender}|{e.receiver}|{e.amount}|{e.tx_type}|{e.tx_id}\n".encode())
    return h.hexdigest()[:16]


def build_graph(world: World, events: List[Event]) -> Any:
    """Chronologically replay events into the platform's TransactionNetworkGraph."""
    tg = TransactionNetworkGraph(max_history=10 ** 9)
    for a in world.accounts:
        tg.add_account_node(
            a["account_id"], a["bank"],
            account_type=a["account_type"], home_location=a["home_location"],
        )
    seen: Set[Tuple[str, str]] = set()
    for e in sorted(events, key=lambda x: (x.ts, x.tx_id)):
        pair = (e.sender, e.receiver)
        is_new = pair not in seen
        seen.add(pair)
        tg.add_transaction_edge({
            "transaction_id": e.tx_id,
            "sender_account_id": e.sender,
            "receiver_account_id": e.receiver,
            "sender_bank": world.accounts_by_id[e.sender]["bank"],
            "receiver_bank": world.accounts_by_id[e.receiver]["bank"],
            "amount": float(e.amount),
            "transaction_type": e.tx_type,
            "transaction_timestamp": e.ts.isoformat(),
            "recipient_is_new": is_new,
            "transaction_status": "COMPLETED",
        })
    return tg.graph


# ── Known-topology injection (the 7 templates in simulator/patterns.py) ──────

def _inject_known(
    world: World, seed: int, per_pattern: int, win_start: datetime, win_end: datetime
) -> Tuple[List[Event], List[Dict[str, str]], Dict[str, Any], Set[str]]:
    from simulator.patterns import NetworkPatternGenerator  # known side only

    pg = NetworkPatternGenerator(world)
    pool = {a["account_id"] for c in pg.clusters for a in c["all"]}
    random.seed(seed * 7919 + 13)  # the existing generator uses the global RNG

    span = (win_end - win_start).total_seconds()
    events: List[Event] = []
    truth: List[Dict[str, str]] = []
    info = {"placed": {}, "skipped": {}}
    for name, method in KNOWN_PATTERN_METHODS.items():
        info["placed"][name] = 0
        info["skipped"][name] = 0
        for k in range(per_pattern):
            cluster = random.choice(pg.clusters)
            base = win_start + timedelta(seconds=random.uniform(0.0, 0.9 * span))
            pg.pending_queue.clear()
            getattr(pg, method)(cluster, base)
            steps = list(pg.pending_queue)
            pg.pending_queue.clear()
            if not steps:
                info["skipped"][name] += 1
                continue
            inst = f"K-{name}-{k}"
            senders = {s.sender_account_id for s in steps}
            receivers = {s.receiver_account_id for s in steps}
            roles: Dict[str, str] = {}
            for acc in senders | receivers:
                if acc in senders and acc in receivers:
                    roles[acc] = "intermediary"
                elif acc in receivers:
                    # patterns.py sometimes ends a flow at an innocent merchant outside the
                    # mule clusters (its "genuine sink" case): that account is not a mule.
                    roles[acc] = "collector" if acc in pool else "terminal_innocent"
                else:
                    roles[acc] = "source"
            for s in steps:
                events.append(Event(s.scheduled_time, s.sender_account_id, s.receiver_account_id,
                                    int(s.amount), s.tx_type, "known", name, inst))
            for acc, role in roles.items():
                truth.append({"account_id": acc, "family": "known", "topology": name,
                              "instance_id": inst, "role": role})
            info["placed"][name] += 1
    return events, truth, info, pool


# ── Held-out injection ───────────────────────────────────────────────────────

def _inject_heldout(
    world: World,
    seed: int,
    cfg: DatasetConfig,
    win_start: datetime,
    win_end: datetime,
    excluded: Set[str],
    inactive_since: Dict[str, datetime],
) -> Tuple[List[Event], List[Dict[str, str]], Dict[str, Any]]:
    # Imported lazily and only here: held-out topologies must never be reachable from
    # model-training code paths.
    from simulator.patterns_heldout import (
        HeldoutTopologyGenerator,
        TopologyContext,
        TopologyUnavailable,
    )

    gen = HeldoutTopologyGenerator()
    eligible = [a for a in world.accounts if a["account_id"] not in excluded]
    used: Set[str] = set()
    events: List[Event] = []
    truth: List[Dict[str, str]] = []
    info: Dict[str, Any] = {"placed": {}, "skipped": {}, "config": gen.describe()}

    for topo, n in cfg.heldout_instances.items():
        info["placed"][topo] = 0
        info["skipped"][topo] = 0
        for k in range(n):
            ctx = TopologyContext(
                rng=random.Random(f"{seed}-{topo}-{k}"),
                accounts=eligible,
                inactive_since=inactive_since,
                window_start=win_start,
                window_end=win_end,
                used=used,
            )
            inst_id = f"H-{topo}-{k}"
            try:
                inst = gen.generate(topo, ctx, inst_id)
            except TopologyUnavailable:
                info["skipped"][topo] += 1
                continue
            for s in inst.steps:
                events.append(Event(s.ts, s.sender, s.receiver, int(s.amount), s.tx_type,
                                    "heldout", topo, inst_id))
            for acc, role in inst.roles.items():
                truth.append({"account_id": acc, "family": "heldout", "topology": topo,
                              "instance_id": inst_id, "role": role})
            info["placed"][topo] += 1
    return events, truth, info


# ── Main entry point ─────────────────────────────────────────────────────────

def build_dataset(seed: int, cfg: Optional[DatasetConfig] = None) -> NoveltyDataset:
    cfg = cfg or DatasetConfig()
    timings: Dict[str, float] = {}
    t_all = time.time()

    bg = cfg.background
    start = bg.start
    total = timedelta(days=bg.days)
    t_train = start + total * cfg.train_frac
    t_val = start + total * cfg.val_frac
    t_test = start + total * cfg.test_frac

    # 1. World, then the KNOWN injection first: the existing templates sometimes reach
    #    outside their account clusters (innocent terminal merchants, fallback pools), so
    #    every account they touch is reserved before lookalikes, churn and held-out
    #    topologies are placed. This keeps the three account groups disjoint.
    t = time.time()
    world = World(seed, n_per_bank=cfg.n_per_bank)
    known_events, known_truth, known_info, known_pool = _inject_known(
        world, seed, cfg.known_instances_per_pattern, t_val, t_test)
    known_participants = {r["account_id"] for r in known_truth}
    known_reserved = known_participants | known_pool

    rng = random.Random(seed * 101 + 3)
    plan = plan_lookalikes(world, rng, cfg.lookalikes, exclude=known_reserved)
    reserved = plan.reserved | known_reserved
    inactive_since = choose_churn(world, rng, bg, exclude=reserved)
    timings["world"] = time.time() - t

    # 2. Normal base: background + lookalikes, with churn filtering applied to both
    t = time.time()
    base = generate_background(world, seed, bg, inactive_since)
    base += generate_lookalike_events(plan, world, seed, cfg.lookalikes, bg)
    base = [e for e in base if is_alive(inactive_since, e.sender, e.ts) and is_alive(inactive_since, e.receiver, e.ts)]
    base.sort(key=lambda e: (e.ts, e.sender, e.receiver, e.amount))
    for i, e in enumerate(base):
        e.tx_id = f"N{seed}-{i:06d}"
    timings["base_events"] = time.time() - t

    # 3. Injections (only inside the test window)
    t = time.time()
    heldout_events, heldout_truth, heldout_info = _inject_heldout(
        world, seed, cfg, t_val, t_test, excluded=reserved, inactive_since=inactive_since)
    for i, e in enumerate(sorted(known_events, key=lambda x: (x.ts, x.sender, x.receiver))):
        e.tx_id = f"K{seed}-{i:05d}"
    for i, e in enumerate(sorted(heldout_events, key=lambda x: (x.ts, x.sender, x.receiver))):
        e.tx_id = f"H{seed}-{i:05d}"
    timings["injection"] = time.time() - t

    def upto(evs: List[Event], cut: datetime) -> List[Event]:
        return [e for e in evs if e.ts <= cut]

    event_sets = {
        "train": upto(base, t_train),
        "val": upto(base, t_val),
        "test_known": upto(base, t_test) + upto(known_events, t_test),
        "test_heldout": upto(base, t_test) + upto(heldout_events, t_test),
        "test_mixed": upto(base, t_test) + upto(known_events, t_test) + upto(heldout_events, t_test),
    }

    # 4. Normal-only guarantees (hard assertions)
    for name in ("train", "val"):
        bad = [e for e in event_sets[name] if e.family != "normal" or not e.tx_id.startswith("N")]
        assert not bad, f"{name} graph contains {len(bad)} injected events"
    inj_min = min((e.ts for e in known_events + heldout_events), default=None)
    assert inj_min is None or inj_min > t_val, "injected event before the test window opens"

    # 5. Build graphs
    t = time.time()
    graphs = {name: build_graph(world, evs) for name, evs in event_sets.items()}
    timings["graphs"] = time.time() - t

    # 6. Evaluation cohorts: accounts active in (t_val, t_test] in each test graph
    cohorts: Dict[str, List[str]] = {}
    for name in TEST_GRAPHS:
        active: Set[str] = set()
        for e in event_sets[name]:
            if e.ts > t_val:
                active.add(e.sender)
                active.add(e.receiver)
        cohorts[name] = sorted(active)

    # 7. Ground truth table
    truth = known_truth + heldout_truth
    for acc, kind in plan.hub_kind.items():
        truth.append({"account_id": acc, "family": "lookalike", "topology": kind,
                      "instance_id": "", "role": "hub"})

    # 8. Manifest
    def count(evs: List[Event], fam: str) -> int:
        return sum(1 for e in evs if e.family == fam)

    trunc: Dict[str, Dict[str, int]] = {}
    for evs, fam in ((known_events, "known"), (heldout_events, "heldout")):
        for e in evs:
            d = trunc.setdefault(f"{fam}:{e.topology}", {"steps": 0, "steps_after_cutoff": 0})
            d["steps"] += 1
            if e.ts > t_test:
                d["steps_after_cutoff"] += 1

    manifest = {
        "seed": seed,
        "config": asdict(cfg),
        "timeline": {
            "start": start.isoformat(), "t_train": t_train.isoformat(),
            "t_val": t_val.isoformat(), "t_test": t_test.isoformat(),
        },
        "graphs": {
            name: {
                "nodes": g.number_of_nodes(),
                "edges": g.number_of_edges(),
                "transactions": len(event_sets[name]),
                "injected_known_tx": count(event_sets[name], "known"),
                "injected_heldout_tx": count(event_sets[name], "heldout"),
                "events_sha256_16": _events_hash(event_sets[name]),
            }
            for name, g in graphs.items()
        },
        "cohort_sizes": {k: len(v) for k, v in cohorts.items()},
        "lookalike_hubs": {k: sum(1 for v in plan.hub_kind.values() if v == k)
                           for k in sorted(set(plan.hub_kind.values()))},
        "churned_accounts": len(inactive_since),
        "known_injection": known_info,
        "heldout_injection": {k: v for k, v in heldout_info.items() if k != "config"},
        "heldout_topology_configs": heldout_info["config"],
        "truncation_at_test_cutoff": trunc,
        "normal_only_assertions": {
            "train_injected_events": 0,
            "val_injected_events": 0,
            "first_injected_event_after_val_cutoff": True,
        },
        "timings_s": {**{k: round(v, 2) for k, v in timings.items()}, "total": round(time.time() - t_all, 2)},
    }

    return NoveltyDataset(
        seed=seed, config=cfg, graphs=graphs, truth=truth, cohorts=cohorts,
        manifest=manifest, accounts=world.accounts_by_id,
    )
