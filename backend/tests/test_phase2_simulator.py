"""
Phase 2 Simulator & Adaptive Attacker Verification Tests:
- Unified submission pipeline lifecycle (RECEIVED -> SCORING -> HELD* / SETTLED -> RELEASED / REFUNDED)
- Receiver is credited ONLY at real settle/release step (never during WATCH/LIEN/HONEYPOT holds)
- Blindness: ground-truth labels never leak into scoring payloads; attacker never sees scores/hold types
- Manual mode: preview + single submit + hop-by-hop chain stepping
- Automated mode: start/pause/resume/speed/stop + persona & hard-negative batches
- Scenario / Attacker mode: 7 YAML scenarios, seed reproducibility & replay, adaptation after holds across scripted/random/bandit, Mixed runs
"""

from __future__ import annotations

import os
import sys
import time
import uuid
from datetime import datetime
from fastapi.testclient import TestClient

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from adsl_core.db import get_conn
from simulator.attacker import AdaptiveAttackerRunner, BanditAttackerPolicy
from simulator.scenario_loader import load_all_scenarios
from simulator.submission_pipeline import (
    DecisionOutcome,
    FORBIDDEN_LEAK_KEYS,
    SenderObservableOutcome,
    SubmitTransactionRequest,
    UnifiedSubmissionPipeline,
)
from simulator.unified_orchestrator import AutomatedConfig, ManualHopSpec, UnifiedSimulatorOrchestrator


def _create_isolated_account_pair(suffix: str, s_bank: str = "SBI", r_bank: str = "AXIS", s_bal: int = 200000, r_bal: int = 30000):
    s_acc = f"{s_bank}-P2T-{suffix}-S"
    r_acc = f"{r_bank}-P2T-{suffix}-R"
    with get_conn(s_bank) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO accounts (account_id, account_number, customer_name, phone_number, account_type, persona, current_balance, held_balance, account_created_date, home_location)
                VALUES (%s, %s, 'P2 Sender', %s, 'SAVINGS', 'salaried', %s, 0, CURRENT_DATE, 'Chennai')
                """,
                (s_acc, f"81{suffix}", f"91{suffix}", s_bal),
            )
            cur.execute("INSERT INTO account_behavior_profile (account_id, bank_name) VALUES (%s, %s)", (s_acc, s_bank))
    with get_conn(r_bank) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO accounts (account_id, account_number, customer_name, phone_number, account_type, persona, current_balance, held_balance, account_created_date, home_location)
                VALUES (%s, %s, 'P2 Receiver', %s, 'SAVINGS', 'freelancer', %s, 0, CURRENT_DATE, 'Bengaluru')
                """,
                (r_acc, f"82{suffix}", f"92{suffix}", r_bal),
            )
            cur.execute("INSERT INTO account_behavior_profile (account_id, bank_name) VALUES (%s, %s)", (r_acc, r_bank))
    return s_acc, r_acc


def _cleanup_isolated_accounts(tx_prefix: str, s_bank: str, s_acc: str, r_bank: str, r_acc: str):
    for bank, acc in ((s_bank, s_acc), (r_bank, r_acc)):
        with get_conn(bank) as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM ledger_entries WHERE transaction_id LIKE %s", (f"{tx_prefix}%",))
                cur.execute("DELETE FROM honeypot_sessions WHERE transaction_id LIKE %s", (f"{tx_prefix}%",))
                cur.execute("DELETE FROM lien_holds WHERE transaction_id LIKE %s", (f"{tx_prefix}%",))
                cur.execute("DELETE FROM transactions WHERE transaction_id LIKE %s", (f"{tx_prefix}%",))
                cur.execute("DELETE FROM accounts WHERE account_id = %s", (acc,))
    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            cur.execute("DELETE FROM cross_bank_edges WHERE transaction_id LIKE %s", (f"{tx_prefix}%",))
            cur.execute("DELETE FROM shadow_edges WHERE transaction_id LIKE %s", (f"{tx_prefix}%",))


def test_receiver_credited_only_on_settle_and_release_and_refund_work():
    suffix = uuid.uuid4().hex[:8].upper()
    tx_prefix = f"TXN_P2L_{suffix}"
    s_acc, r_acc = _create_isolated_account_pair(suffix, "SBI", "AXIS", 150000, 20000)

    captured_payloads = []

    def hold_lien_scorer(payload):
        captured_payloads.append(payload)
        return DecisionOutcome(decision="LIEN", model_version="test-hold")

    def hold_honeypot_scorer(payload):
        captured_payloads.append(payload)
        return DecisionOutcome(decision="HONEYPOT", model_version="test-hp")

    pipe = UnifiedSubmissionPipeline(scoring_callback=hold_lien_scorer)
    try:
        # 1. LIEN -> HELD (receiver MUST NOT be credited; sender sees 'pending' only)
        tx1 = f"{tx_prefix}_1"
        rec1 = pipe.submit_transaction(
            SubmitTransactionRequest(
                transaction_id=tx1,
                sender_bank="SBI",
                sender_account_id=s_acc,
                receiver_bank="AXIS",
                receiver_account_id=r_acc,
                amount=30000,
                channel="IMPS",
            )
        )
        assert rec1.lifecycle_state == "HELD"
        assert rec1.receiver_credited is False
        assert rec1.sender_balance_after == 120000
        assert rec1.sender_held_after == 30000
        assert rec1.receiver_balance_after == 20000
        assert rec1.sender_view.observable_status == "pending"

        # Confirm in DB that AXIS receiver balance remained 20,000
        with get_conn("AXIS") as rconn:
            with rconn.cursor() as cur:
                cur.execute("SELECT current_balance FROM accounts WHERE account_id = %s", (r_acc,))
                assert cur.fetchone()[0] == 20000

        # Release -> RELEASED_TO_RECEIVER (NOW receiver is credited for real!)
        rel = pipe.release_held_transaction("SBI", tx1)
        assert rel["lifecycle_state"] == "RELEASED_TO_RECEIVER"
        assert rel["receiver_balance_after"] == 50000
        with get_conn("AXIS") as rconn:
            with rconn.cursor() as cur:
                cur.execute("SELECT current_balance FROM accounts WHERE account_id = %s", (r_acc,))
                assert cur.fetchone()[0] == 50000

        # 2. HONEYPOT -> HELD_SHADOW -> REFUNDED
        pipe.set_scoring_callback(hold_honeypot_scorer)
        tx2 = f"{tx_prefix}_2"
        rec2 = pipe.submit_transaction(
            SubmitTransactionRequest(
                transaction_id=tx2,
                sender_bank="SBI",
                sender_account_id=s_acc,
                receiver_bank="AXIS",
                receiver_account_id=r_acc,
                amount=15000,
                channel="UPI",
            )
        )
        assert rec2.lifecycle_state == "HELD_SHADOW"
        assert rec2.receiver_credited is False
        assert rec2.honeypot_session_id is not None
        assert rec2.sender_view.observable_status == "pending"

        ref = pipe.refund_held_transaction("SBI", tx2)
        assert ref["lifecycle_state"] == "REFUNDED_TO_SENDER"
        assert ref["sender_balance_after"] == 120000

        # Scoring payloads never contain forbidden ground-truth labels
        for pl in captured_payloads:
            assert FORBIDDEN_LEAK_KEYS.isdisjoint(pl.keys())
            assert FORBIDDEN_LEAK_KEYS.isdisjoint(pl.get("sender_behavior", {}).keys())
            assert FORBIDDEN_LEAK_KEYS.isdisjoint(pl.get("receiver_behavior", {}).keys())

        # SenderObservableOutcome schema never exposes scores/decisions
        sv_fields = set(SenderObservableOutcome.model_fields.keys())
        assert sv_fields == {"transaction_id", "observable_status", "amount", "channel", "timestamp"}
    finally:
        _cleanup_isolated_accounts(tx_prefix, "SBI", s_acc, "AXIS", r_acc)


def test_manual_preview_and_hop_by_hop_chain():
    suffix = uuid.uuid4().hex[:8].upper()
    s_acc, m_acc = _create_isolated_account_pair(suffix, "SBI", "AXIS", 100000, 15000)
    r2_acc = f"IOB-P2T-{suffix}-R2"
    with get_conn("IOB") as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO accounts (account_id, account_number, customer_name, phone_number, account_type, persona, current_balance, held_balance, account_created_date, home_location)
                VALUES (%s, %s, 'P2 Final Sink', %s, 'BUSINESS', 'merchant', 50000, 0, CURRENT_DATE, 'Madurai')
                """,
                (r2_acc, f"83{suffix}", f"93{suffix}"),
            )
            cur.execute("INSERT INTO account_behavior_profile (account_id, bank_name) VALUES (%s, 'IOB')", (r2_acc,))

    orch = UnifiedSimulatorOrchestrator(
        pipeline=UnifiedSubmissionPipeline(
            scoring_callback=lambda _p: DecisionOutcome(decision="ALLOW", model_version="test-manual-allow")
        )
    )
    chain_id = None
    try:
        prev = orch.preview_pair("SBI", s_acc, "AXIS", m_acc)
        assert prev["sender"]["account_id"] == s_acc
        assert "behavior_profile" in prev["sender"]
        assert "label" not in prev["sender"]

        created = orch.create_manual_chain([
            ManualHopSpec(sender_bank="SBI", sender_account_id=s_acc, receiver_bank="AXIS", receiver_account_id=m_acc, amount=25000, channel="IMPS"),
            ManualHopSpec(sender_bank="AXIS", sender_account_id=m_acc, receiver_bank="IOB", receiver_account_id=r2_acc, amount=22000, channel="UPI"),
        ])
        chain_id = created["chain_id"]
        assert created["hops_count"] == 2

        step0 = orch.step_manual_chain(chain_id)
        assert step0["executed_hop_idx"] == 0
        assert step0["status"] == "ACTIVE"
        assert step0["latest_receipt"]["lifecycle_state"] == "SETTLED"

        step1 = orch.step_manual_chain(chain_id)
        assert step1["executed_hop_idx"] == 1
        assert step1["status"] == "COMPLETED"
        assert step1["latest_receipt"]["receiver_balance_after"] == 72000
    finally:
        if chain_id:
            with get_conn("CENTRAL") as cconn:
                with cconn.cursor() as cur:
                    cur.execute("SELECT step_results FROM manual_chains WHERE chain_id = %s", (chain_id,))
                    row = cur.fetchone()
                    if row and row[0]:
                        for sr in row[0]:
                            txid = sr["transaction_id"]
                            for bk in ("SBI", "AXIS", "IOB"):
                                with get_conn(bk) as bconn:
                                    with bconn.cursor() as bcur:
                                        bcur.execute("DELETE FROM ledger_entries WHERE transaction_id = %s", (txid,))
                                        bcur.execute("DELETE FROM transactions WHERE transaction_id = %s", (txid,))
                            cur.execute("DELETE FROM cross_bank_edges WHERE transaction_id = %s", (txid,))
                    cur.execute("DELETE FROM manual_chains WHERE chain_id = %s", (chain_id,))
        _cleanup_isolated_accounts(f"NO_TX_{suffix}", "SBI", s_acc, "AXIS", m_acc)
        with get_conn("IOB") as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM accounts WHERE account_id = %s", (r2_acc,))


def test_all_7_yaml_scenarios_loaded():
    catalog = load_all_scenarios()
    expected = {
        "smurfing_fan_out",
        "layered_cross_bank_chain",
        "circular_round_tripping",
        "mule_herd",
        "account_takeover_burst",
        "scam_push_rapid_onward",
        "rapid_cash_out",
    }
    assert expected.issubset(catalog.keys())
    for sc in catalog.values():
        assert sc.version == "1.0"
        assert len(sc.adaptation_options) >= 5


def test_attacker_adapts_after_hold_across_all_policies():
    """
    Holds the initial high-amount submission (returning 'pending' ONLY via sender_view),
    then settles once the attacker adapts (splits smaller / slows down / switches route / drops mule).
    """
    for policy_type in ("scripted", "random_parameter", "bandit"):
        calls = {"n": 0}

        def adaptive_trigger_scorer(payload):
            calls["n"] += 1
            if calls["n"] == 1:
                return DecisionOutcome(decision="WATCH", model_version="test-stall-first")
            return DecisionOutcome(decision="ALLOW", model_version="test-allow-after-adapt")

        pipe = UnifiedSubmissionPipeline(scoring_callback=adaptive_trigger_scorer)
        runner = AdaptiveAttackerRunner(pipeline=pipe)
        bandit = BanditAttackerPolicy() if policy_type == "bandit" else None

        res = runner.run_scenario(
            scenario_id="layered_cross_bank_chain",
            policy_type=policy_type,
            seed=303,
            param_overrides={"amount": 40000, "chain_length": 3, "max_adaptations": 5},
            bandit_policy=bandit,
        )
        assert res["stats"]["stall_count"] >= 1, f"{policy_type} did not trigger stall"
        assert res["stats"]["adaptations_count"] >= 1, f"{policy_type} did not adapt"
        assert res["adaptations"][0]["observed"] == "pending"
        assert res["adaptations"][0]["action"] in ("retry", "slow_down", "split_smaller", "switch_route", "drop_mule")
        assert res["stats"]["money_through"] > 0

        if bandit is not None:
            snap = bandit.snapshot()
            assert len(snap) >= 1


def test_scenario_reproducible_by_seed_and_replay_and_mixed():
    det_pipe = UnifiedSubmissionPipeline(
        scoring_callback=lambda _p: DecisionOutcome(decision="ALLOW", model_version="test-replay-allow")
    )
    runner = AdaptiveAttackerRunner(pipeline=det_pipe)
    r1 = runner.run_scenario(scenario_id="circular_round_tripping", policy_type="scripted", seed=8888, param_overrides={"amount": 24000})
    r2 = runner.replay_run(r1["run_id"])

    assert r2["seed"] == r1["seed"] == 8888
    assert r2["scenario_id"] == r1["scenario_id"]
    assert r2["stats"]["money_through"] == r1["stats"]["money_through"]
    assert [d.get("action") for d in r2["decisions"]] == [d.get("action") for d in r1["decisions"]]
    assert [d.get("amount") for d in r2["decisions"]] == [d.get("amount") for d in r1["decisions"]]
    assert [d.get("channel") for d in r2["decisions"]] == [d.get("channel") for d in r1["decisions"]]

    # Test Automated start / pause / speed / resume / stop lifecycle + Mixed run
    orch = UnifiedSimulatorOrchestrator(
        pipeline=UnifiedSubmissionPipeline(
            scoring_callback=lambda _p: DecisionOutcome(decision="ALLOW", model_version="test-manual-allow")
        )
    )
    st = orch.start_automated(AutomatedConfig(seed=42, rate_per_sec=5.0, speed=2.0, hard_negative_ratio=0.3))
    assert st["running"] is True
    time.sleep(0.15)
    assert orch.pause_automated()["paused"] is True
    assert orch.set_automated_speed(4.0)["config"]["speed"] == 4.0
    assert orch.resume_automated()["paused"] is False
    assert orch.stop_automated()["running"] is False

    mixed = orch.run_mixed(
        benign_count=6,
        scenario_ids=["mule_herd", "rapid_cash_out"],
        policy_type="bandit",
        seed=5151,
        hard_negative_ratio=0.40,
    )
    assert mixed["mode"] == "MIXED"
    assert mixed["benign_summary"]["generated"] == 6
    assert len(mixed["attacker_results"]) == 2


def test_simulator_v2_fastapi_routes():
    import main

    client = TestClient(main.app)
    res_sc = client.get("/api/simulator/v2/scenarios")
    assert res_sc.status_code == 200
    assert res_sc.json()["count"] == 7

    res_st = client.get("/api/simulator/v2/automated/status")
    assert res_st.status_code == 200
    assert "config" in res_st.json()
