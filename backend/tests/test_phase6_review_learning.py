"""
Phase 6 Verification Suite — Extended Review Queue, Case Memory, Online Replay Buffer,
Evidently Drift Detection & Shadow Evaluation / Regression Blocking:
1. Review queue strictly ordered by uncertainty and impact.
2. Reviewer label (FRAUD / GENUINE / UNSURE + comment):
   (a) high-weight replay sample fine-tunes bank, graph & meta models with mistake oversampling
   (b) wrongly held genuine account -> large negative policy reward & Bayesian belief update
   (c) saved into anonymized case memory & retrieved by similarity
3. Controlled test: labeled mistake measurably changes the next prediction after promotion.
4. Promotion is BLOCKED whenever candidate model is worse than live champion.
5. Evidently DataDriftPreset detects shift and automatically triggers retraining; honeypot outcome updates & extended reports work.
"""

from __future__ import annotations

import os
import shutil
import sys
import uuid
from datetime import datetime

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from adsl_core.db import get_conn
from adsl_core.signing import tokenize_account
from coordinator_v2.bayesian_belief import GLOBAL_BELIEF_TRACKER
from coordinator_v2.meta_learner import GLOBAL_META_LEARNER
from coordinator_v2.orchestrator import PHASE5_COORDINATOR
from coordinator_v2.temporal_graph_model import GLOBAL_TEMPORAL_GRAPH_MODEL
from learning_review.drift_detector import check_drift_and_trigger_retrain
from learning_review.online_learner import COORD_MODELS_DIR, GLOBAL_ONLINE_LEARNER
from learning_review.review_service import (
    enqueue_review_case,
    generate_extended_case_report,
    get_prioritized_review_queue,
    record_honeypot_outcome,
    retrieve_similar_review_cases,
    submit_reviewer_label,
)
from ml_banks.predictor import BANK_PREDICTORS, reload_bank_predictor
from ml_banks.registry import get_active_model_record, promote_model_version


def _make_acc(bank: str, acc_id: str, suffix: str, bal: int = 200_000):
    with get_conn(bank) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO accounts (
                    account_id, account_number, customer_name, phone_number,
                    account_type, persona, current_balance, held_balance,
                    account_created_date, home_location
                ) VALUES (%s, %s, %s, %s, 'SAVINGS', 'salaried', %s, 0, DATE '2024-06-01', 'Chennai')
                """,
                (acc_id, suffix, f"P6 {acc_id}", suffix, bal),
            )
            cur.execute("INSERT INTO account_behavior_profile (account_id, bank_name) VALUES (%s, %s)", (acc_id, bank))


def _cleanup_p6(banks_accs: list[tuple[str, str]], tx_prefix: str, case_ids: list[str] | None = None):
    toks = [tokenize_account(b, a) for b, a in banks_accs]
    for b, a in banks_accs:
        with get_conn(b) as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM transactions WHERE transaction_id LIKE %s OR sender_account_id = %s OR receiver_account_id = %s", (f"{tx_prefix}%", a, a))
                cur.execute("DELETE FROM accounts WHERE account_id = %s", (a,))
    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            if case_ids:
                cur.execute("DELETE FROM reports WHERE case_id = ANY(%s)", (case_ids,))
                cur.execute("DELETE FROM review_case_memory WHERE case_id = ANY(%s)", (case_ids,))
                cur.execute("DELETE FROM reviews WHERE case_id = ANY(%s)", (case_ids,))
                cur.execute("DELETE FROM cases WHERE case_id = ANY(%s)", (case_ids,))
            cur.execute("DELETE FROM online_replay_buffer WHERE transaction_id LIKE %s", (f"{tx_prefix}%",))
            cur.execute("DELETE FROM coordinator_policy_experiences WHERE transaction_id LIKE %s", (f"{tx_prefix}%",))
            cur.execute("DELETE FROM coordinator_v2_decisions WHERE transaction_id LIKE %s", (f"{tx_prefix}%",))
            if toks:
                cur.execute("DELETE FROM account_bayesian_beliefs WHERE account_token = ANY(%s)", (toks,))
    for t in toks:
        GLOBAL_BELIEF_TRACKER._cache.pop(t, None)


def test_review_queue_ordered_by_uncertainty_and_impact():
    uid = uuid.uuid4().hex[:8].upper()
    tx_low = f"TXN_P6Q_{uid}_LOW"
    tx_mid = f"TXN_P6Q_{uid}_MID"
    tx_top = f"TXN_P6Q_{uid}_TOP"
    cids = [f"CASE_{tx_low}", f"CASE_{tx_mid}", f"CASE_{tx_top}"]

    try:
        enqueue_review_case(
            transaction_id=tx_low,
            sender_account_id="SBI-00001", receiver_account_id="SBI-00002",
            source_bank="SBI", destination_bank="SBI",
            amount=1000, meta_prob=0.05, conformal_label="CONFIDENT_GENUINE", policy_action="ALLOW",
        )
        enqueue_review_case(
            transaction_id=tx_mid,
            sender_account_id="AXIS-00001", receiver_account_id="IOB-00001",
            source_bank="AXIS", destination_bank="IOB",
            amount=25_000, meta_prob=0.52, conformal_label="UNCERTAIN", policy_action="WATCH",
        )
        enqueue_review_case(
            transaction_id=tx_top,
            sender_account_id="IOB-00001", receiver_account_id="SBI-00002",
            source_bank="IOB", destination_bank="SBI",
            amount=250_000, meta_prob=0.50, conformal_label="UNCERTAIN", policy_action="LIEN", cumulative_chain_score=0.90,
        )

        queue = get_prioritized_review_queue(status="OPEN", limit=100)
        q_ids = [item["case_id"] for item in queue if item["case_id"] in cids]
        assert q_ids == [f"CASE_{tx_top}", f"CASE_{tx_mid}", f"CASE_{tx_low}"]
    finally:
        _cleanup_p6([], f"TXN_P6Q_{uid}", cids)


def test_feedback_rewards_policy_saves_case_memory_and_handles_unsure():
    uid = uuid.uuid4().hex[:8].upper()
    s_acc = f"SBI-P6FB-{uid}-S"
    r_acc = f"AXIS-P6FB-{uid}-R"
    tx_prefix = f"TXN_P6FB_{uid}"
    _make_acc("SBI", s_acc, f"61{uid}", 150_000)
    _make_acc("AXIS", r_acc, f"62{uid}", 40_000)
    tx1 = f"{tx_prefix}_1"
    tx2 = f"{tx_prefix}_2"
    cids = [f"CASE_{tx1}", f"CASE_{tx2}"]

    try:
        # Evaluate tx1 to populate coordinator_policy_experiences & coordinator_v2_decisions
        ev = PHASE5_COORDINATOR.evaluate_transaction(
            transaction_id=tx1, sender_bank="SBI", sender_account_id=s_acc,
            receiver_bank="AXIS", receiver_account_id=r_acc, amount=42000, channel="IMPS",
        )
        # Enqueue as a wrongly held genuine account (policy_action='LIEN', meta_prob=0.72)
        c1 = enqueue_review_case(
            transaction_id=tx1,
            sender_account_id=s_acc, receiver_account_id=r_acc,
            source_bank="SBI", destination_bank="AXIS",
            amount=42000, meta_prob=0.72, conformal_label="CONFIDENT_FRAUD",
            policy_action="LIEN", predicted_role="mule",
        )
        res_gen = submit_reviewer_label(
            case_id=c1["case_id"],
            label="GENUINE",
            comment="Verified legitimate supplier settlement — false positive hold",
            reviewer_id="ANALYST_P6",
            run_online_update=False,
        )
        assert res_gen["is_mistake"] is True
        assert res_gen["sample_weight"] >= 8.0
        # Wrongly held genuine account MUST receive large negative reward (-15.0)
        assert res_gen["policy_reward"] <= -15.0
        assert res_gen["replay_sample"]["binary_label"] == 0

        # Retrieve from case memory (c)
        similar = retrieve_similar_review_cases(
            descriptor_vector=[0.70, 0.50, 0.70, 0.1, 1.0, 0.0, 0.7, 1.0],
            case_id=f"CASE_{tx2}",
            top_k=5,
        )
        assert any(m["case_id"] == c1["case_id"] and "supplier settlement" in m["reviewer_comment"] for m in similar)

        # UNSURE label transitions case to NEEDS_MORE_EVIDENCE without creating training bias
        c2 = enqueue_review_case(
            transaction_id=tx2, sender_account_id=s_acc, receiver_account_id=r_acc,
            source_bank="SBI", destination_bank="AXIS",
            amount=18000, meta_prob=0.51, conformal_label="UNCERTAIN", policy_action="WATCH",
        )
        res_unsure = submit_reviewer_label(
            case_id=c2["case_id"], label="UNSURE", comment="Awaiting invoice copy", run_online_update=False
        )
        assert res_unsure["case_status"] == "NEEDS_MORE_EVIDENCE"
        assert res_unsure["replay_sample"] is None
    finally:
        _cleanup_p6([("SBI", s_acc), ("AXIS", r_acc)], tx_prefix, cids)


def test_labeled_mistake_changes_next_prediction_controlled():
    uid = uuid.uuid4().hex[:8].upper()
    s_acc = f"SBI-P6M-{uid}-S"
    r_acc = f"AXIS-P6M-{uid}-R"
    tx_prefix = f"TXN_P6M_{uid}"
    _make_acc("SBI", s_acc, f"63{uid}", 250_000)
    _make_acc("AXIS", r_acc, f"64{uid}", 50_000)

    # Backup live champion artifacts so we cleanly restore repository checkpoints in finally
    orig_sbi = get_active_model_record("SBI")
    meta_p = os.path.join(COORD_MODELS_DIR, "stacking_meta.joblib")
    tgn_p = os.path.join(COORD_MODELS_DIR, "tgn_role_model.pt")
    meta_bak = meta_p + ".p6bak"
    tgn_bak = tgn_p + ".p6bak"
    if os.path.exists(meta_p):
        shutil.copy2(meta_p, meta_bak)
    if os.path.exists(tgn_p):
        shutil.copy2(tgn_p, tgn_bak)

    created_cand_vers: list[str] = []
    created_cand_paths: list[str] = []
    tx_id = f"{tx_prefix}_1"
    cid = f"CASE_{tx_id}"

    try:
        # Build rapid high-value outgoing transactions on s_acc before target tx_id
        t_ref = datetime(2026, 12, 14, 18, 0, 0)
        with get_conn("SBI") as conn:
            with conn.cursor() as cur:
                for k in range(3):
                    cur.execute(
                        """
                        INSERT INTO transactions (
                            transaction_id, sender_account_id, sender_bank, receiver_account_id, receiver_bank,
                            amount, transaction_timestamp, ts, transaction_type, channel,
                            transaction_status, lifecycle_state, simulation_source, device_ip, location
                        ) VALUES (%s, %s, 'SBI', %s, 'AXIS', 38000, %s, %s, 'IMPS', 'IMPS', 'COMPLETED', 'SETTLED', 'TEST', 'Laptop:9.9.9.9', 'Delhi')
                        """,
                        (f"{tx_prefix}_HIST_{k}", s_acc, r_acc, t_ref, t_ref),
                    )
            conn.commit()

        # 1. Measure initial bank + coordinator predictions BEFORE correction
        pred_before = BANK_PREDICTORS["SBI"].predict_transaction(
            account_id=s_acc, amount=48000, channel="IMPS", tx_ts=t_ref, counterpart_id=r_acc, is_cross_bank=True, device_ip="Laptop:9.9.9.9"
        )
        p_bank_before = float(pred_before["calibrated_probability"])

        # Enqueue as a missed fraud mistake (model predicted < 0.50; analyst corrects to FRAUD)
        target_label = "FRAUD" if p_bank_before < 0.70 else "GENUINE"
        enqueue_review_case(
            transaction_id=tx_id,
            sender_account_id=s_acc, receiver_account_id=r_acc,
            source_bank="SBI", destination_bank="AXIS",
            amount=48000, meta_prob=p_bank_before, conformal_label=pred_before["conformal_label"],
            policy_action="ALLOW" if target_label == "FRAUD" else "LIEN", predicted_role="normal",
            channel="IMPS",
        )

        # 2. Reviewer labels mistake -> weighted replay oversampling + shadow-gated promotion
        fb = submit_reviewer_label(
            case_id=cid,
            label=target_label,
            comment="Controlled test mistake correction",
            reviewer_id="LEAD_ANALYST",
            run_online_update=True,
        )
        upd = fb["online_update"]
        assert upd is not None
        assert upd["bank_gate"]["decision"] == "PROMOTED", f"Unexpected gate block: {upd['bank_gate']}"
        assert upd["meta_gate"]["decision"] == "PROMOTED"
        cand_ver = upd["bank_gate"]["candidate_version"]
        created_cand_vers.append(cand_ver)
        rec_now = get_active_model_record("SBI")
        if rec_now and rec_now["model_version"] == cand_ver:
            created_cand_paths.append(rec_now["artifact_path"])

        # 3. Re-score exact same transaction -> prediction MUST shift meaningfully in corrected direction!
        pred_after = BANK_PREDICTORS["SBI"].predict_transaction(
            account_id=s_acc, amount=48000, channel="IMPS", tx_ts=t_ref, counterpart_id=r_acc, is_cross_bank=True, device_ip="Laptop:9.9.9.9"
        )
        p_bank_after = float(pred_after["calibrated_probability"])

        assert pred_after["model_version"] == cand_ver
        if target_label == "FRAUD":
            assert p_bank_after > p_bank_before + 0.05, f"Expected higher fraud prob after FRAUD correction: {p_bank_before} -> {p_bank_after}"
        else:
            assert p_bank_after < p_bank_before - 0.05, f"Expected lower fraud prob after GENUINE correction: {p_bank_before} -> {p_bank_after}"
    finally:
        # Restore original live champion artifacts & clean up test candidate rows
        if orig_sbi:
            promote_model_version(orig_sbi["model_name"], orig_sbi["model_version"], actor="TEST_RESTORE")
        if created_cand_vers:
            with get_conn("CENTRAL") as c_conn:
                with c_conn.cursor() as cur:
                    cur.execute("DELETE FROM model_registry WHERE model_version = ANY(%s)", (created_cand_vers,))
                c_conn.commit()
        for cp in created_cand_paths:
            if os.path.exists(cp):
                os.remove(cp)
        if os.path.exists(meta_bak):
            shutil.move(meta_bak, meta_p)
        if os.path.exists(tgn_bak):
            shutil.move(tgn_bak, tgn_p)
        GLOBAL_META_LEARNER._try_load()
        GLOBAL_TEMPORAL_GRAPH_MODEL.reload()
        reload_bank_predictor("SBI")
        _cleanup_p6([("SBI", s_acc), ("AXIS", r_acc)], tx_prefix, [cid])


def test_promotion_blocked_when_new_model_is_worse():
    live_before = get_active_model_record("SBI")
    live_ver_before = live_before["model_version"] if live_before else "untrained"

    # 1. Natural regression guard (no force_block): worse ROC-AUC, F1, and Brier MUST be blocked!
    worse_gate = GLOBAL_ONLINE_LEARNER.shadow_evaluate_and_promote(
        component_name="bank_model_SBI",
        live_metrics={"roc_auc": 0.92, "f1": 0.85, "brier_score": 0.06, "accuracy": 0.90},
        candidate_metrics={"roc_auc": 0.61, "f1": 0.35, "brier_score": 0.32, "accuracy": 0.60},
        candidate_version="sbi-regressed-probe",
        live_version=live_ver_before,
        force_block=False,
    )
    assert worse_gate["passed_gate"] is False
    assert worse_gate["decision"] == "BLOCKED_REGRESSION"

    # 2. Full update cycle with degraded/corrupt candidate must NOT overwrite live model_registry champion
    upd_bad = GLOBAL_ONLINE_LEARNER.run_online_update_cycle(
        target_bank="SBI",
        trigger_source="REGRESSION_TEST",
        corrupt_candidate_for_test=True,
    )
    assert upd_bad["bank_gate"]["passed_gate"] is False
    assert upd_bad["bank_gate"]["decision"] == "BLOCKED_REGRESSION"
    assert upd_bad["meta_gate"]["decision"] == "BLOCKED_REGRESSION"
    assert upd_bad["graph_gate"]["decision"] == "BLOCKED_REGRESSION"

    cand_ver = upd_bad["bank_gate"]["candidate_version"]
    try:
        live_after = get_active_model_record("SBI")
        assert live_after["model_version"] == live_ver_before
        assert BANK_PREDICTORS["SBI"].status()["model_version"] == live_ver_before
    finally:
        with get_conn("CENTRAL") as c_conn:
            with c_conn.cursor() as cur:
                cur.execute("SELECT artifact_path FROM model_registry WHERE model_version = %s", (cand_ver,))
                row = cur.fetchone()
                if row and row[0] and os.path.exists(row[0]):
                    os.remove(row[0])
                cur.execute("DELETE FROM model_registry WHERE model_version = %s", (cand_ver,))
            c_conn.commit()


def test_evidently_drift_honeypot_outcome_and_extended_report_routes():
    import coordinator_api
    import main

    # Restore backups if created
    orig_sbi = get_active_model_record("SBI")
    meta_p = os.path.join(COORD_MODELS_DIR, "stacking_meta.joblib")
    tgn_p = os.path.join(COORD_MODELS_DIR, "tgn_role_model.pt")
    meta_bak = meta_p + ".p6bak2"
    tgn_bak = tgn_p + ".p6bak2"
    if os.path.exists(meta_p):
        shutil.copy2(meta_p, meta_bak)
    if os.path.exists(tgn_p):
        shutil.copy2(tgn_p, tgn_bak)

    uid = uuid.uuid4().hex[:8].upper()
    s_acc = f"SBI-P6D-{uid}-S"
    r_acc = f"IOB-P6D-{uid}-R"
    tx_prefix = f"TXN_P6D_{uid}"
    _make_acc("SBI", s_acc, f"65{uid}", 150_000)
    _make_acc("IOB", r_acc, f"66{uid}", 40_000)
    cid = f"CASE_{tx_prefix}_RPT"
    drift_cand_ver = None

    try:
        # 1. Evidently DataDriftPreset detects strong distribution shift and triggers online retraining
        rng = np.random.default_rng(12)
        ref_df = pd.DataFrame({
            "amount": rng.normal(4000, 800, 40),
            "bank_prob": rng.uniform(0.02, 0.18, 40),
            "graph_risk": rng.uniform(0.03, 0.20, 40),
            "anomaly_signal": rng.uniform(0.02, 0.15, 40),
            "meta_prob": rng.uniform(0.02, 0.20, 40),
        })
        cur_df = pd.DataFrame({
            "amount": rng.normal(75000, 12000, 40),
            "bank_prob": rng.uniform(0.65, 0.96, 40),
            "graph_risk": rng.uniform(0.70, 0.95, 40),
            "anomaly_signal": rng.uniform(0.60, 0.92, 40),
            "meta_prob": rng.uniform(0.70, 0.98, 40),
        })
        dft = check_drift_and_trigger_retrain(reference_df=ref_df, current_df=cur_df, auto_retrain=True)
        assert dft["dataset_drift_detected"] is True
        assert dft["drifted_columns_count"] >= 4
        assert dft["triggered_retrain"] is True
        assert dft["retrain_result"] is not None
        drift_cand_ver = dft["retrain_result"]["bank_gate"]["candidate_version"]

        # 2. Honeypot outcome feedback + extended case report + FastAPI routes
        hp_res = record_honeypot_outcome(
            transaction_id=f"{tx_prefix}_HP",
            source_bank="SBI", sender_account_id=s_acc,
            destination_bank="IOB", receiver_account_id=r_acc,
            amount=55000, confirmed_fraud=True, extra_ring_accounts=2, run_online_update=False,
        )
        assert hp_res["policy_reward"] > 0

        enqueue_review_case(
            transaction_id=f"{tx_prefix}_RPT",
            sender_account_id=s_acc, receiver_account_id=r_acc,
            source_bank="SBI", destination_bank="IOB",
            amount=55000, meta_prob=0.61, conformal_label="UNCERTAIN", policy_action="WATCH",
        )

        for app_obj in (coordinator_api.app, main.app):
            client = TestClient(app_obj)
            q_res = client.get("/api/review-learning/queue")
            assert q_res.status_code == 200
            r_res = client.get(f"/api/review-learning/cases/{cid}/report")
            assert r_res.status_code == 200
            assert "recent_shadow_evaluations" in r_res.json()
            ev_res = client.get("/api/review-learning/evaluations")
            assert ev_res.status_code == 200
            assert len(ev_res.json()["shadow_evaluations"]) >= 1
            assert len(ev_res.json()["drift_runs"]) >= 1
    finally:
        if orig_sbi:
            promote_model_version(orig_sbi["model_name"], orig_sbi["model_version"], actor="TEST_RESTORE")
        if drift_cand_ver:
            with get_conn("CENTRAL") as c_conn:
                with c_conn.cursor() as cur:
                    cur.execute("SELECT artifact_path FROM model_registry WHERE model_version = %s", (drift_cand_ver,))
                    row = cur.fetchone()
                    if row and row[0] and os.path.exists(row[0]):
                        os.remove(row[0])
                    cur.execute("DELETE FROM model_registry WHERE model_version = %s", (drift_cand_ver,))
                c_conn.commit()
        if os.path.exists(meta_bak):
            shutil.move(meta_bak, meta_p)
        if os.path.exists(tgn_bak):
            shutil.move(tgn_bak, tgn_p)
        GLOBAL_META_LEARNER._try_load()
        GLOBAL_TEMPORAL_GRAPH_MODEL.reload()
        reload_bank_predictor("SBI")
        _cleanup_p6([("SBI", s_acc), ("IOB", r_acc)], tx_prefix, [cid])
