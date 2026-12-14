"""
Phase 5 Verification Suite — Refactored Coordinator, TGNMemory+GATv2, Stacking Meta-Learner,
Sequential Bayesian Belief, Contextual Bandit & PPO Policy, Chain Scoring, and <200ms Latency:
1. Per-transaction 6-stage evaluation runs under 200 ms target and logs per-stage latency.
2. Primary PyG TGNMemory + GATv2 and lightweight GRU + GATv2 fallback both produce valid role & graph risk outputs.
3. Sequential Bayesian belief updates across transactions, device matches, honeypot observations, and analyst labels.
4. Innocent-account fixtures ('normal', 'victim') are NEVER honeypotted (across both PPO & Bandit);
   'unwitting' accounts never receive HONEYPOT (only LIEN + verification / CHALLENGE / ALLOW / WATCH).
5. Per-hop AND cumulative chain scores along A->B->C->D, plus cross-bank ring edge growth via shadow continuation.
6. FastAPI /api/coordinator/v2/* routes & UnifiedSubmissionPipeline integration pass on ports 8000 & 8002.
"""

from __future__ import annotations

import os
import sys
import uuid
from datetime import datetime, timedelta

import numpy as np
import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from adsl_core.db import get_conn
from adsl_core.signing import tokenize_account
from coordinator_v2.bayesian_belief import BayesianBeliefTracker, GLOBAL_BELIEF_TRACKER
from coordinator_v2.orchestrator import PHASE5_COORDINATOR, score_submission_with_phase5_coordinator
from coordinator_v2.policy_engine import GLOBAL_POLICY_MANAGER, compute_eligible_actions
from coordinator_v2.temporal_graph_model import ROLE_LABELS, TemporalGraphEngine
from safety_layer import CONTROL_SERVICE, get_extended_ring_graph
from simulator.submission_pipeline import DecisionOutcome, SubmitTransactionRequest, UnifiedSubmissionPipeline


def _make_acc(bank: str, acc_id: str, suffix: str, bal: int = 200_000):
    with get_conn(bank) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO accounts (
                    account_id, account_number, customer_name, phone_number,
                    account_type, persona, current_balance, held_balance,
                    account_created_date, home_location
                ) VALUES (%s, %s, %s, %s, 'SAVINGS', 'salaried', %s, 0, DATE '2024-05-01', 'Chennai')
                """,
                (acc_id, suffix, f"P5 {acc_id}", suffix, bal),
            )
            cur.execute("INSERT INTO account_behavior_profile (account_id, bank_name) VALUES (%s, %s)", (acc_id, bank))


def _cleanup_p5(banks_accs: list[tuple[str, str]], tx_prefix: str):
    toks = [tokenize_account(b, a) for b, a in banks_accs]
    for b, a in banks_accs:
        with get_conn(b) as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM ledger_entries WHERE transaction_id LIKE %s", (f"{tx_prefix}%",))
                cur.execute("DELETE FROM shadow_ledger_entries WHERE sender_account_id = %s OR receiver_account_id = %s", (a, a))
                cur.execute("DELETE FROM honeypot_sessions WHERE transaction_id LIKE %s OR account_id = %s OR target_account_id = %s", (f"{tx_prefix}%", a, a))
                cur.execute("DELETE FROM lien_holds WHERE transaction_id LIKE %s OR account_id = %s", (f"{tx_prefix}%", a))
                cur.execute("DELETE FROM transactions WHERE transaction_id LIKE %s OR sender_account_id = %s OR receiver_account_id = %s", (f"{tx_prefix}%", a, a))
                cur.execute("DELETE FROM accounts WHERE account_id = %s", (a,))
    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as ccur:
            ccur.execute("DELETE FROM coordinator_policy_experiences WHERE transaction_id LIKE %s", (f"{tx_prefix}%",))
            ccur.execute("DELETE FROM coordinator_v2_decisions WHERE transaction_id LIKE %s", (f"{tx_prefix}%",))
            ccur.execute("DELETE FROM cross_bank_edges WHERE transaction_id LIKE %s", (f"{tx_prefix}%",))
            ccur.execute("DELETE FROM shadow_edges WHERE transaction_id LIKE %s OR parent_transaction_id LIKE %s", (f"{tx_prefix}%", f"{tx_prefix}%"))
            ccur.execute("DELETE FROM account_bayesian_beliefs WHERE account_token = ANY(%s)", (toks,))
    for tok in toks:
        GLOBAL_BELIEF_TRACKER._cache.pop(tok, None)


def test_all_6_stages_under_200ms_latency_report():
    uid = uuid.uuid4().hex[:8].upper()
    s_acc = f"SBI-P5LAT-{uid}"
    r_acc = f"AXIS-P5LAT-{uid}"
    tx_prefix = f"TXN_P5LAT_{uid}"
    _make_acc("SBI", s_acc, f"51{uid}", 250_000)
    _make_acc("AXIS", r_acc, f"52{uid}", 50_000)

    try:
        # 1 warmup call to hydrate lazy DB/module state, then measure 5 sequential transactions
        PHASE5_COORDINATOR.evaluate_transaction(
            transaction_id=f"{tx_prefix}_WARM",
            sender_bank="SBI",
            sender_account_id=s_acc,
            receiver_bank="AXIS",
            receiver_account_id=r_acc,
            amount=3500,
            channel="UPI",
        )
        latencies = []
        for i in range(5):
            out = PHASE5_COORDINATOR.evaluate_transaction(
                transaction_id=f"{tx_prefix}_{i}",
                sender_bank="SBI",
                sender_account_id=s_acc,
                receiver_bank="AXIS",
                receiver_account_id=r_acc,
                amount=4000 + i * 250,
                channel="UPI",
            )
            lb = out["latency_breakdown_ms"]
            for stage_k in (
                "stage1_bank_model_ms",
                "stage2_ego_subgraph_ms",
                "stage3_temporal_graph_ms",
                "stage4_meta_learner_ms",
                "stage5_bayesian_belief_ms",
                "stage6_policy_ms",
                "total_latency_ms",
            ):
                assert stage_k in lb
            assert 0.0 <= out["meta_learner"]["probability"] <= 1.0
            assert out["meta_learner"]["conformal_label"] in ("CONFIDENT_FRAUD", "CONFIDENT_GENUINE", "UNCERTAIN")
            latencies.append(lb["total_latency_ms"])

        mean_ms = float(np.mean(latencies))
        max_ms = float(np.max(latencies))
        assert mean_ms < 200.0, f"Mean Phase 5 latency exceeded 200ms target: {mean_ms:.2f}ms ({latencies})"
        assert max_ms < 200.0, f"Max Phase 5 latency exceeded 200ms target: {max_ms:.2f}ms ({latencies})"
    finally:
        _cleanup_p5([("SBI", s_acc), ("AXIS", r_acc)], tx_prefix)


def test_tgn_memory_and_gru_gatv2_fallback_backends():
    uid = uuid.uuid4().hex[:8].upper()
    s_tok = tokenize_account("SBI", f"SBI-TGN-{uid}")
    r_tok = tokenize_account("IOB", f"IOB-TGN-{uid}")
    ego = {
        "nodes": [s_tok, r_tok],
        "edges": [],
        "node_count": 2,
        "edge_count": 0,
        "shadow_edge_count": 0,
        "cross_bank_ratio": 1.0,
    }
    ts = datetime(2026, 12, 14, 15, 0, 0)

    tgn_engine = TemporalGraphEngine(use_fallback=False)
    gru_engine = TemporalGraphEngine(use_fallback=True)

    out_tgn = tgn_engine.update_and_predict(
        sender_token=s_tok, receiver_token=r_tok, amount=22000, channel="IMPS", is_cross_bank=True, tx_ts=ts, ego_data=ego
    )
    out_gru = gru_engine.update_and_predict(
        sender_token=s_tok, receiver_token=r_tok, amount=22000, channel="IMPS", is_cross_bank=True, tx_ts=ts, ego_data=ego
    )

    assert out_tgn["backend"] == "TGN_MEMORY_GATV2"
    assert out_gru["backend"] == "GRU_GATV2_FALLBACK"
    for res in (out_tgn, out_gru):
        assert 0.0 <= res["graph_risk"] <= 1.0
        assert 0.0 <= res["anomaly_signal"] <= 1.0
        assert res["sender_role"] in ROLE_LABELS
        assert res["receiver_role"] in ROLE_LABELS


def test_sequential_bayesian_belief_updates_and_persistence():
    uid = uuid.uuid4().hex[:8].upper()
    mule_tok = tokenize_account("AXIS", f"AXIS-BEL-M-{uid}")
    clean_tok = tokenize_account("SBI", f"SBI-BEL-C-{uid}")
    tracker = BayesianBeliefTracker()

    try:
        init = tracker.get_belief(mule_tok, "AXIS")
        assert abs(init["belief"] - 0.05) < 1e-4

        b1 = tracker.update_belief(account_token=mule_tok, bank_name="AXIS", evidence_type="transaction", strength=0.80, predicted_role="mule", evidence_ref="T1")
        b2 = tracker.update_belief(account_token=mule_tok, bank_name="AXIS", evidence_type="device_match", strength=0.85, evidence_ref="DEV1")
        b3 = tracker.update_belief(account_token=mule_tok, bank_name="AXIS", evidence_type="honeypot_observation", strength=0.95, evidence_ref="HP1")
        b4 = tracker.update_belief(account_token=mule_tok, bank_name="AXIS", evidence_type="analyst_label", strength=1.0, predicted_role="mule", evidence_ref="REV1")

        assert b1["belief"] > init["belief"]
        assert b2["belief"] > b1["belief"]
        assert b3["belief"] > b2["belief"]
        assert b4["belief"] > b3["belief"]
        assert b4["confidence"] > b1["confidence"]

        # Genuine feedback drives clean account belief lower and confidence higher
        c1 = tracker.update_belief(account_token=clean_tok, bank_name="SBI", evidence_type="transaction", strength=0.05, predicted_role="normal", evidence_ref="TC1")
        c2 = tracker.update_belief(account_token=clean_token if False else clean_tok, bank_name="SBI", evidence_type="analyst_label", strength=0.02, predicted_role="normal", evidence_ref="REVC")
        assert c2["belief"] < b4["belief"]
        assert c2["confidence"] > c1["confidence"]
    finally:
        with get_conn("CENTRAL") as c_conn:
            with c_conn.cursor() as cur:
                cur.execute("DELETE FROM account_bayesian_beliefs WHERE account_token = ANY(%s)", ([mule_tok, clean_tok],))
        GLOBAL_BELIEF_TRACKER._cache.pop(mule_tok, None)
        GLOBAL_BELIEF_TRACKER._cache.pop(clean_tok, None)


def test_innocent_never_honeypotted_and_unwitting_lien_verification_only():
    rng = np.random.default_rng(77)
    for mode in ("ppo", "bandit"):
        # 40 innocent / victim fixtures across varied amounts & beliefs -> MUST NEVER select HONEYPOT
        for role in ("normal", "victim"):
            for _ in range(20):
                p = float(rng.uniform(0.01, 0.92))
                clabel = "CONFIDENT_GENUINE" if p < 0.25 else ("CONFIDENT_FRAUD" if p > 0.85 else "UNCERTAIN")
                res = GLOBAL_POLICY_MANAGER.choose_action(
                    sender_belief=p * 0.4,
                    sender_confidence=0.6,
                    receiver_belief=p * 0.4,
                    receiver_confidence=0.6,
                    meta_prob=p,
                    meta_conformal_label=clabel,
                    sender_role=role,
                    receiver_role=role,
                    chain_hop_index=0,
                    amount=int(rng.integers(500, 90000)),
                    policy_mode_override=mode,
                )
                assert res["action"] != "HONEYPOT", f"Innocent role={role} was honeypotted under {mode}!"

        # Unwitting accounts -> NEVER HONEYPOT, high-suspicion triggers LIEN + verification_required
        unw = GLOBAL_POLICY_MANAGER.choose_action(
            sender_belief=0.45,
            sender_confidence=0.70,
            receiver_belief=0.55,
            receiver_confidence=0.70,
            meta_prob=0.88,
            meta_conformal_label="CONFIDENT_FRAUD",
            sender_role="unwitting",
            receiver_role="normal",
            chain_hop_index=1,
            amount=45000,
            policy_mode_override=mode,
        )
        assert unw["action"] != "HONEYPOT"
        if unw["action"] in ("LIEN", "CHALLENGE"):
            assert unw["verification_required"] is True

    # Strictly mule + CONFIDENT_FRAUD unlocks HONEYPOT eligibility
    elig_mule = compute_eligible_actions(subject_role="mule", meta_conformal_label="CONFIDENT_FRAUD")
    assert "HONEYPOT" in [
        ("ALLOW", "CHALLENGE", "WATCH", "LIEN", "HONEYPOT")[i] for i in elig_mule
    ]
    elig_uncertain_mule = compute_eligible_actions(subject_role="mule", meta_conformal_label="UNCERTAIN")
    assert "HONEYPOT" not in [
        ("ALLOW", "CHALLENGE", "WATCH", "LIEN", "HONEYPOT")[i] for i in elig_uncertain_mule
    ]


def test_chain_scoring_and_ring_growth_via_shadow_continuation():
    uid = uuid.uuid4().hex[:8].upper()
    a_acc = f"SBI-P5C-{uid}-A"
    b_acc = f"AXIS-P5C-{uid}-B"
    c_acc = f"IOB-P5C-{uid}-C"
    d_acc = f"SBI-P5C-{uid}-D"
    tx_prefix = f"TXN_P5C_{uid}"

    _make_acc("SBI", a_acc, f"53{uid}", 200_000)
    _make_acc("AXIS", b_acc, f"54{uid}", 20_000)
    _make_acc("IOB", c_acc, f"55{uid}", 20_000)
    _make_acc("SBI", d_acc, f"56{uid}", 20_000)

    t0 = datetime(2026, 12, 14, 16, 0, 0)

    try:
        # 1. Evaluate chain A -> B -> C -> D and verify cumulative chain score propagation
        tok_a = tokenize_account("SBI", a_acc)
        tok_b = tokenize_account("AXIS", b_acc)
        tok_c = tokenize_account("IOB", c_acc)
        ev0 = PHASE5_COORDINATOR.evaluate_transaction(
            transaction_id=f"{tx_prefix}_H0",
            sender_bank="SBI", sender_account_id=a_acc,
            receiver_bank="AXIS", receiver_account_id=b_acc,
            amount=40_000, channel="IMPS", tx_ts=t0,
        )
        # Persist edge in cross_bank_edges just as settlement does, then evaluate hop 1: B -> C
        with get_conn("CENTRAL") as c_conn:
            with c_conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO cross_bank_edges (edge_id, transaction_id, sender_token, receiver_token, source_bank, destination_bank, amount, channel, tx_timestamp)
                    VALUES (%s, %s, %s, %s, 'SBI', 'AXIS', 40000, 'IMPS', %s)
                    """,
                    (f"EDGE_{uid}_0", f"{tx_prefix}_H0", tok_a, tok_b, t0),
                )
            c_conn.commit()

        ev1 = PHASE5_COORDINATOR.evaluate_transaction(
            transaction_id=f"{tx_prefix}_H1",
            sender_bank="AXIS", sender_account_id=b_acc,
            receiver_bank="IOB", receiver_account_id=c_acc,
            amount=38_000, channel="IMPS", tx_ts=t0 + timedelta(seconds=60),
        )
        with get_conn("CENTRAL") as c_conn:
            with c_conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO cross_bank_edges (edge_id, transaction_id, sender_token, receiver_token, source_bank, destination_bank, amount, channel, tx_timestamp)
                    VALUES (%s, %s, %s, %s, 'AXIS', 'IOB', 38000, 'IMPS', %s)
                    """,
                    (f"EDGE_{uid}_1", f"{tx_prefix}_H1", tok_b, tok_c, t0 + timedelta(seconds=60)),
                )
            c_conn.commit()

        ev2 = PHASE5_COORDINATOR.evaluate_transaction(
            transaction_id=f"{tx_prefix}_H2",
            sender_bank="IOB", sender_account_id=c_acc,
            receiver_bank="SBI", receiver_account_id=d_acc,
            amount=35_000, channel="UPI", tx_ts=t0 + timedelta(seconds=120),
        )
        assert ev0["chain_hop_index"] == 0
        assert ev1["chain_hop_index"] == 1
        assert ev2["chain_hop_index"] == 2
        assert ev0["chain_id"] == ev1["chain_id"] == ev2["chain_id"]
        assert ev2["cumulative_chain_score"] >= ev1["cumulative_chain_score"] >= ev0["cumulative_chain_score"]

        # 2. HONEYPOT on A -> B followed by shadow continuation B -> C -> A extends cross-bank ring edges
        hp_pipe = UnifiedSubmissionPipeline(
            scoring_callback=lambda _p: DecisionOutcome(decision="HONEYPOT", model_version="p5-hp-ring")
        )
        r_div = hp_pipe.submit_transaction(
            SubmitTransactionRequest(
                transaction_id=f"{tx_prefix}_HP0",
                sender_bank="SBI", sender_account_id=a_acc,
                receiver_bank="AXIS", receiver_account_id=b_acc,
                amount=45_000, channel="IMPS", tx_timestamp=t0 + timedelta(minutes=5),
            )
        )
        assert r_div.lifecycle_state == "HELD_SHADOW"

        r_sh1 = hp_pipe.submit_transaction(
            SubmitTransactionRequest(
                transaction_id=f"{tx_prefix}_SH1",
                sender_bank="AXIS", sender_account_id=b_acc,
                receiver_bank="IOB", receiver_account_id=c_acc,
                amount=42_000, channel="IMPS", tx_timestamp=t0 + timedelta(minutes=6),
            )
        )
        r_sh2 = hp_pipe.submit_transaction(
            SubmitTransactionRequest(
                transaction_id=f"{tx_prefix}_SH2",
                sender_bank="IOB", sender_account_id=c_acc,
                receiver_bank="SBI", receiver_account_id=a_acc,
                amount=39_000, channel="UPI", tx_timestamp=t0 + timedelta(minutes=7),
            )
        )
        assert r_sh1.lifecycle_state == "SHADOW_ROUTED"
        assert r_sh2.lifecycle_state == "SHADOW_ROUTED"

        ring = get_extended_ring_graph(account_token=tok_b)
        assert ring["has_ring"] is True
        assert any(len(cyc) == 3 for cyc in ring["rings"])

        # Subsequent Phase 5 evaluation sees grown shadow_edges in ego-subgraph
        ev_post_shadow = PHASE5_COORDINATOR.evaluate_transaction(
            transaction_id=f"{tx_prefix}_POST_SHAD",
            sender_bank="AXIS", sender_account_id=b_acc,
            receiver_bank="IOB", receiver_account_id=c_acc,
            amount=35_000, channel="IMPS", tx_ts=t0 + timedelta(minutes=8),
        )
        assert ev_post_shadow["ego_subgraph"]["shadow_edge_count"] >= 2
    finally:
        _cleanup_p5([("SBI", a_acc), ("AXIS", b_acc), ("IOB", c_acc), ("SBI", d_acc)], tx_prefix)


def test_coordinator_v2_routes_and_pipeline_integration():
    import main
    import coordinator_api

    uid = uuid.uuid4().hex[:8].upper()
    s_acc = f"SBI-P5API-{uid}-S"
    r_acc = f"IOB-P5API-{uid}-R"
    tx_prefix = f"TXN_P5API_{uid}"
    _make_acc("SBI", s_acc, f"57{uid}", 150_000)
    _make_acc("IOB", r_acc, f"58{uid}", 50_000)

    try:
        for app_obj in (main.app, coordinator_api.app):
            client = TestClient(app_obj)
            st = client.get("/api/coordinator/v2/policy/status")
            assert st.status_code == 200
            assert st.json()["ppo_loaded"] is True
            assert st.json()["bandit_loaded"] is True

        c_client = TestClient(coordinator_api.app)
        ev_res = c_client.post(
            "/api/coordinator/v2/evaluate",
            json={
                "transaction_id": f"{tx_prefix}_API1",
                "sender_bank": "SBI",
                "sender_account_id": s_acc,
                "receiver_bank": "IOB",
                "receiver_account_id": r_acc,
                "amount": 6000,
                "channel": "UPI",
            },
        )
        assert ev_res.status_code == 200
        body = ev_res.json()
        assert body["policy_action"] in ("ALLOW", "CHALLENGE", "WATCH", "LIEN", "HONEYPOT")
        assert body["latency_breakdown_ms"]["total_latency_ms"] < 500.0

        fb_res = c_client.post(
            "/api/coordinator/v2/feedback",
            json={
                "transaction_id": f"{tx_prefix}_API1",
                "account_bank": "SBI",
                "account_id": s_acc,
                "verdict": "CONFIRMED_GENUINE",
                "extra_ring_accounts_discovered": 0,
            },
        )
        assert fb_res.status_code == 200
        assert "updated_belief" in fb_res.json()

        lat_res = c_client.get("/api/coordinator/v2/latency-stats")
        assert lat_res.status_code == 200
        assert lat_res.json()["count"] >= 1

        # Test UnifiedSubmissionPipeline using score_submission_with_phase5_coordinator
        pipe = UnifiedSubmissionPipeline(scoring_callback=score_submission_with_phase5_coordinator)
        sub_rec = pipe.submit_transaction(
            SubmitTransactionRequest(
                transaction_id=f"{tx_prefix}_E2E",
                sender_bank="SBI",
                sender_account_id=s_acc,
                receiver_bank="IOB",
                receiver_account_id=r_acc,
                amount=3200,
                channel="UPI",
            )
        )
        assert sub_rec.lifecycle_state in ("SETTLED", "HELD_WATCH", "HELD", "HELD_SHADOW")
    finally:
        _cleanup_p5([("SBI", s_acc), ("IOB", r_acc)], tx_prefix)
