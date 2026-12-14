"""
Tests for the held-out mule topologies and the normal-only dataset generator.

Run from backend/:   python -m pytest tests/test_patterns_heldout.py -q
"""

import os
import random
import re
import sys
from datetime import datetime, timedelta

import pytest

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from simulator import patterns_heldout as ph  # noqa: E402
from novelty.dataset_gen import DatasetConfig, build_dataset  # noqa: E402
from novelty.world import BackgroundConfig, World  # noqa: E402

RAPID = ph.RAPID_FORWARD_THRESHOLD_S


def small_cfg() -> DatasetConfig:
    return DatasetConfig(n_per_bank=300, background=BackgroundConfig(scale=0.4))


@pytest.fixture(scope="module")
def ds():
    return build_dataset(101, small_cfg())


def make_ctx(seed=1, n_per_bank=300):
    world = World(seed, n_per_bank=n_per_bank)
    rng = random.Random(seed)
    start = datetime(2026, 4, 9)
    inactive = {a["account_id"]: datetime(2026, 3, 8) for a in rng.sample(world.accounts, 60)}
    ctx = ph.TopologyContext(
        rng=random.Random(seed + 1),
        accounts=world.accounts,
        inactive_since=inactive,
        window_start=start,
        window_end=start + timedelta(days=8),
    )
    return world, ctx


def flows(inst):
    sent, recv = {}, {}
    for s in inst.steps:
        sent.setdefault(s.sender, []).append(s)
        recv.setdefault(s.receiver, []).append(s)
    return sent, recv


# ── disjointness / registry ──────────────────────────────────────────────────

def test_heldout_names_disjoint_from_known_templates():
    assert set(ph.HELDOUT_TOPOLOGIES).isdisjoint(ph.KNOWN_TEMPLATE_NAMES)
    assert len(ph.HELDOUT_TOPOLOGIES) >= 4
    src = open(os.path.join(BACKEND_DIR, "simulator", "patterns.py"), encoding="utf-8").read()
    for name in ph.KNOWN_TEMPLATE_NAMES:
        assert f'"{name}"' in src, f"{name} not found in simulator/patterns.py"
    for name in ph.HELDOUT_TOPOLOGIES:
        assert f'"{name}"' not in src


def test_import_guard_heldout_never_imported_by_training_code():
    allow = {
        os.path.join("simulator", "patterns_heldout.py"),
        os.path.join("novelty", "dataset_gen.py"),
        os.path.join("tests", "test_patterns_heldout.py"),
    }
    offenders = []
    for root, dirs, files in os.walk(BACKEND_DIR):
        dirs[:] = [d for d in dirs if d not in ("__pycache__", ".pytest_cache", "artifacts")]
        for f in files:
            if not f.endswith(".py"):
                continue
            rel = os.path.relpath(os.path.join(root, f), BACKEND_DIR)
            if rel in allow:
                continue
            text = open(os.path.join(root, f), encoding="utf-8", errors="ignore").read()
            if re.search(r"^\s*(from|import)\s+[\w.]*patterns_heldout", text, re.M):
                offenders.append(rel)
    assert offenders == [], f"patterns_heldout imported outside the allow-list: {offenders}"


# ── determinism ──────────────────────────────────────────────────────────────

def test_dataset_is_deterministic_per_seed(ds):
    again = build_dataset(101, small_cfg())
    for name in ds.manifest["graphs"]:
        assert ds.manifest["graphs"][name]["events_sha256_16"] == again.manifest["graphs"][name]["events_sha256_16"]
    other = build_dataset(202, small_cfg())
    assert ds.manifest["graphs"]["test_mixed"]["events_sha256_16"] != other.manifest["graphs"]["test_mixed"]["events_sha256_16"]


@pytest.mark.parametrize("topo", ph.HELDOUT_TOPOLOGIES)
def test_each_topology_is_seedable(topo):
    out = []
    for _ in range(2):
        _, ctx = make_ctx(seed=7)
        out.append(ph.HeldoutTopologyGenerator().generate(topo, ctx, "t"))
    assert [(s.ts, s.sender, s.receiver, s.amount) for s in out[0].steps] == \
           [(s.ts, s.sender, s.receiver, s.amount) for s in out[1].steps]


# ── normal-only guarantee ────────────────────────────────────────────────────

def test_train_and_val_graphs_are_normal_only(ds):
    for name in ("train", "val"):
        g = ds.graphs[name]
        for _, _, d in g.edges(data=True):
            for rec in d["tx_records"]:
                assert rec["transaction_id"].startswith("N"), (name, rec["transaction_id"])
        m = ds.manifest["graphs"][name]
        assert m["injected_known_tx"] == 0 and m["injected_heldout_tx"] == 0


def test_injected_events_only_in_test_window(ds):
    t_val = datetime.fromisoformat(ds.manifest["timeline"]["t_val"])
    for name in ("test_known", "test_heldout", "test_mixed"):
        for _, _, d in ds.graphs[name].edges(data=True):
            for rec in d["tx_records"]:
                if rec["transaction_id"][0] in "KH":
                    assert rec["timestamp"] > t_val


def test_heldout_instances_have_disjoint_accounts(ds):
    seen = {}
    for r in ds.truth:
        if r["family"] != "heldout":
            continue
        assert seen.setdefault(r["account_id"], r["instance_id"]) == r["instance_id"], r


def test_lookalike_hubs_exist_in_training_graph(ds):
    hubs = [r["account_id"] for r in ds.truth if r["family"] == "lookalike"]
    assert hubs
    g = ds.graphs["train"]
    assert sum(1 for h in hubs if g.degree(h) > 0) >= 0.8 * len(hubs)


def test_known_and_heldout_pools_do_not_overlap(ds):
    k = {r["account_id"] for r in ds.truth if r["family"] == "known"}
    h = {r["account_id"] for r in ds.truth if r["family"] == "heldout"}
    l = {r["account_id"] for r in ds.truth if r["family"] == "lookalike"}
    assert not (k & h) and not (h & l) and not (k & l)


def test_eval_rows_positives_follow_graph_family(ds):
    rows = {r["account_id"]: r for r in ds.eval_rows("test_known")}
    assert all(r["family"] in ("known", "normal") for r in rows.values())
    rows = {r["account_id"]: r for r in ds.eval_rows("test_heldout")}
    assert all(r["family"] in ("heldout", "normal") for r in rows.values())
    mixed = ds.eval_rows("test_mixed")
    assert sum(r["y"] for r in mixed) > sum(r["y"] for r in ds.eval_rows("test_heldout"))


# ── structural invariants per topology ───────────────────────────────────────

def test_peel_chain_structure():
    _, ctx = make_ctx(3)
    inst = ph.HeldoutTopologyGenerator().generate("PEEL_CHAIN", ctx, "p")
    sent, recv = flows(inst)
    inter = [a for a, r in inst.roles.items() if r == "intermediary"]
    assert len(inter) >= 6
    for a in inter:
        assert len(sent[a]) <= 2                                   # low out-degree: next hop + one peel
        assert len({s.receiver for s in recv[a]}) == 1              # single inbound counterparty
        got = sum(s.amount for s in recv[a])
        out = sorted(sent[a], key=lambda s: -s.amount)
        assert out[0].amount >= 0.90 * got * 0.98                   # forwards most of the money
        if len(out) == 2:
            assert out[1].amount <= 0.10 * got                      # peels only a little


def test_scatter_gather_structure():
    _, ctx = make_ctx(4)
    inst = ph.HeldoutTopologyGenerator().generate("SCATTER_GATHER", ctx, "s")
    inter = [a for a, r in inst.roles.items() if r == "intermediary"]
    coll = [a for a, r in inst.roles.items() if r == "collector"]
    assert len(inter) >= 8 and 2 <= len(coll) <= 4
    banks = {ctx_acc["bank"] for ctx_acc in ctx.accounts if ctx_acc["account_id"] in inter}
    assert len(banks) >= 2
    delays = []
    sent, recv = flows(inst)
    for a in inter:
        delays.append((sent[a][0].ts - recv[a][0].ts).total_seconds())
    assert len({round(d) for d in delays}) > 1                      # randomised delays


def test_slow_layering_dwell_above_rapid_forward_threshold():
    _, ctx = make_ctx(5)
    inst = ph.HeldoutTopologyGenerator().generate("SLOW_LAYERING", ctx, "sl")
    cfg = ph.SlowLayeringConfig()
    sent, recv = flows(inst)
    for a, role in inst.roles.items():
        if role != "intermediary":
            continue
        last_in = max(s.ts for s in recv[a])
        for s in sent[a]:
            dwell = (s.ts - last_in).total_seconds()
            assert dwell > RAPID
            assert dwell >= cfg.dwell_s[0] - 1.0
    assert max(s.amount for s in inst.steps) <= cfg.chunk_cap       # sub-threshold chunking


def test_dormant_burst_accounts_were_inactive():
    _, ctx = make_ctx(6)
    inst = ph.HeldoutTopologyGenerator().generate("DORMANT_BURST", ctx, "d")
    first = min(s.ts for s in inst.steps)
    cfg = ph.DormantBurstConfig()
    mules = [a for a, r in inst.roles.items() if r == "intermediary"]
    assert len(mules) >= 3
    for m in mules:
        assert ctx.inactive_since[m] <= first - timedelta(days=cfg.dormant_days) + timedelta(seconds=cfg.burst_duration_s[1])
    sent, recv = flows(inst)
    for m in mules:                                                 # pass-through within minutes
        out = sent[m][0].ts - max(s.ts for s in recv[m])
        assert out.total_seconds() <= cfg.forward_delay_s[1] + 1.0


def test_merchant_mask_forwards_most_of_what_it_collects():
    _, ctx = make_ctx(8)
    inst = ph.HeldoutTopologyGenerator().generate("MERCHANT_MASK", ctx, "m")
    cfg = ph.MerchantMaskConfig()
    mask = next(a for a, r in inst.roles.items() if r == "intermediary")
    sent, recv = flows(inst)
    assert len(recv[mask]) >= cfg.n_payers[0]
    ratio = sum(s.amount for s in sent[mask]) / sum(s.amount for s in recv[mask])
    assert cfg.forward_ratio[0] - 0.02 <= ratio <= cfg.forward_ratio[1] + 0.02


def test_unknown_topology_rejected():
    _, ctx = make_ctx(9)
    with pytest.raises(KeyError):
        ph.HeldoutTopologyGenerator().generate("MULTI_HOP_CHAIN", ctx, "x")
