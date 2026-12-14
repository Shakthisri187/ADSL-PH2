"""
Phase 3 Verification Suite — Learned Per-Bank Fraud Models, Point-in-Time Features, Calibration & Rollback:
1. Point-in-time feature pipeline has zero future leakage (ts < tx_ts, exclude target tx).
2. Inference modules never read the ground_truth table.
3. Distinct architectures per bank (SBI=GRU, AXIS=Transformer/TCN, IOB=Autoencoder+Head).
4. Calibrated probabilities strictly in [0.0, 1.0] + MAPIE conformal labels in {CONFIDENT_FRAUD, CONFIDENT_GENUINE, UNCERTAIN}.
5. Per-bank evaluation reports include metrics, calibration curves, and ablation baselines.
6. Model registry versioning, promotion, rollback, and SHA-256 tamper rejection work end-to-end.
7. FastAPI /api/bank-models/* endpoints and UnifiedSubmissionPipeline integration pass on ports 8000 & 8001.
"""

from __future__ import annotations

import ast
import os
import sys
import tempfile
import uuid
from datetime import datetime, timedelta

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from adsl_core.db import get_conn
from adsl_core.errors import ValidationError
from ml_banks.architectures import (
    AXISTransformerTCNModel,
    IOBAutoencoderClassifier,
    SBIGRUSequenceModel,
    create_bank_architecture,
)
from ml_banks.calibration import CalibratedConformalWrapper

VALID_CONFORMAL_LABELS = {"CONFIDENT_FRAUD", "CONFIDENT_GENUINE", "UNCERTAIN"}
from ml_banks.feature_pipeline import SUMMARY_DIM, STEP_DIM, SEQ_LEN, extract_features_at_timestamp
from ml_banks.predictor import BANK_PREDICTORS, score_submission_with_bank_model
from ml_banks.registry import (
    compute_file_sha256,
    get_active_model_record,
    promote_model_version,
    register_bank_model_version,
    rollback_model_version,
)
from simulator.submission_pipeline import (
    DecisionOutcome,
    SubmitTransactionRequest,
    UnifiedSubmissionPipeline,
)


def _extract_non_docstring_string_literals(path: str) -> list[str]:
    with open(path, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=path)

    doc_node_ids = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant):
                doc_node_ids.add(id(node.body[0].value))

    literals: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_node_ids:
            literals.append(node.value)
    return literals


def test_point_in_time_feature_pipeline_zero_future_leakage():
    suffix = uuid.uuid4().hex[:8].upper()
    s_acc = f"SBI-P3T-{suffix}"
    r_acc = f"AXIS-P3R-{suffix}"
    tx_prefix = f"TXN_P3PIT_{suffix}"
    t_ref = datetime(2026, 9, 15, 14, 30, 0)

    try:
        with get_conn("SBI") as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO accounts (account_id, account_number, customer_name, phone_number, account_type, persona, current_balance, held_balance, account_created_date, home_location)
                    VALUES (%s, %s, 'PIT Test Sender', %s, 'SAVINGS', 'salaried', 200000, 0, DATE '2025-01-10', 'Chennai')
                    """,
                    (s_acc, f"71{suffix}", f"81{suffix}"),
                )
                # Insert two valid historical transactions BEFORE t_ref
                cur.execute(
                    """
                    INSERT INTO transactions (
                        transaction_id, sender_account_id, sender_bank, receiver_account_id, receiver_bank,
                        amount, transaction_timestamp, ts, transaction_type, channel, transaction_status,
                        lifecycle_state, simulation_source, device_ip, location
                    ) VALUES
                    (%s, %s, 'SBI', %s, 'AXIS', 1200, %s, %s, 'UPI', 'UPI', 'COMPLETED', 'SETTLED', 'TEST', 'Mobile:10.0.0.1', 'Chennai'),
                    (%s, %s, 'SBI', %s, 'SBI', 3400, %s, %s, 'IMPS', 'IMPS', 'COMPLETED', 'SETTLED', 'TEST', 'Mobile:10.0.0.1', 'Chennai')
                    """,
                    (
                        f"{tx_prefix}_PAST1", s_acc, r_acc, t_ref - timedelta(hours=3), t_ref - timedelta(hours=3),
                        f"{tx_prefix}_PAST2", s_acc, "SBI-00001", t_ref - timedelta(minutes=25), t_ref - timedelta(minutes=25),
                    ),
                )

        seq_before, sum_before = extract_features_at_timestamp(
            "SBI",
            s_acc,
            amount=5500,
            channel="UPI",
            tx_ts=t_ref,
            counterpart_id=r_acc,
            is_cross_bank=True,
            device_ip="Mobile:10.0.0.1",
        )

        # Inject a MASSIVE future burst transaction AFTER t_ref + one exact-timestamp self-tx
        with get_conn("SBI") as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO transactions (
                        transaction_id, sender_account_id, sender_bank, receiver_account_id, receiver_bank,
                        amount, transaction_timestamp, ts, transaction_type, channel, transaction_status,
                        lifecycle_state, simulation_source, device_ip, location
                    ) VALUES
                    (%s, %s, 'SBI', %s, 'AXIS', 995000, %s, %s, 'IMPS', 'IMPS', 'COMPLETED', 'SETTLED', 'TEST', 'Laptop:99.9.9.9', 'Delhi'),
                    (%s, %s, 'SBI', %s, 'AXIS', 5500, %s, %s, 'UPI', 'UPI', 'COMPLETED', 'SETTLED', 'TEST', 'Mobile:10.0.0.1', 'Chennai')
                    """,
                    (
                        f"{tx_prefix}_FUTURE1", s_acc, r_acc, t_ref + timedelta(minutes=5), t_ref + timedelta(minutes=5),
                        f"{tx_prefix}_SELF", s_acc, r_acc, t_ref, t_ref,
                    ),
                )

        seq_after, sum_after = extract_features_at_timestamp(
            "SBI",
            s_acc,
            amount=5500,
            channel="UPI",
            tx_ts=t_ref,
            counterpart_id=r_acc,
            is_cross_bank=True,
            device_ip="Mobile:10.0.0.1",
            exclude_transaction_id=f"{tx_prefix}_SELF",
        )

        assert seq_before.shape == (SEQ_LEN, STEP_DIM)
        assert sum_before.shape == (SUMMARY_DIM,)
        np.testing.assert_allclose(seq_before, seq_after, atol=1e-7)
        np.testing.assert_allclose(sum_before, sum_after, atol=1e-7)
    finally:
        with get_conn("SBI") as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM transactions WHERE transaction_id LIKE %s", (f"{tx_prefix}%",))
                cur.execute("DELETE FROM accounts WHERE account_id = %s", (s_acc,))


def test_inference_modules_never_read_ground_truth():
    inference_files = [
        os.path.join(BACKEND_DIR, "ml_banks", "feature_pipeline.py"),
        os.path.join(BACKEND_DIR, "ml_banks", "predictor.py"),
        os.path.join(BACKEND_DIR, "ml_banks", "architectures.py"),
        os.path.join(BACKEND_DIR, "simulator", "submission_pipeline.py"),
    ]
    for path in inference_files:
        for literal in _extract_non_docstring_string_literals(path):
            low = " ".join(literal.lower().split())
            assert "from ground_truth" not in low and "join ground_truth" not in low, (
                f"Forbidden ground_truth read in inference file {path}: {literal[:80]}"
            )


def test_distinct_per_bank_architectures_calibration_and_mapie():
    sbi_m = create_bank_architecture("SBI")
    axis_m = create_bank_architecture("AXIS")
    iob_m = create_bank_architecture("IOB")

    assert isinstance(sbi_m, SBIGRUSequenceModel) and sbi_m.model_family == "SBI_GRU"
    assert isinstance(axis_m, AXISTransformerTCNModel) and axis_m.model_family == "AXIS_TRANSFORMER_TCN"
    assert isinstance(iob_m, IOBAutoencoderClassifier) and iob_m.model_family == "IOB_AUTOENCODER_HEAD"

    rng = np.random.default_rng(42)
    seq = torch.tensor(rng.normal(0, 1, (8, SEQ_LEN, STEP_DIM)), dtype=torch.float32)
    summary = torch.tensor(rng.normal(0, 1, (8, SUMMARY_DIM)), dtype=torch.float32)

    assert sbi_m.forward_logits(seq, summary).shape == (8,)
    assert axis_m.forward_logits(seq, summary).shape == (8,)
    assert iob_m.forward_logits(seq, summary).shape == (8,)

    for method in ("platt", "isotonic"):
        cal_logits = np.concatenate([rng.normal(-3.0, 0.8, 120), rng.normal(3.0, 0.8, 40)])
        cal_y = np.concatenate([np.zeros(120, dtype=int), np.ones(40, dtype=int)])
        wrapper = CalibratedConformalWrapper(method=method, alpha=0.10, seed=42).fit_and_conformalize(cal_logits, cal_y)
        probs, labels = wrapper.predict_with_conformal(np.array([-10.0, 0.0, 10.0]))
        assert np.all((probs >= 0.0) & (probs <= 1.0))
        assert set(labels).issubset(VALID_CONFORMAL_LABELS)


def test_live_trained_bank_models_and_evaluation_reports():
    expected_families = {
        "SBI": "SBI_GRU",
        "AXIS": "AXIS_TRANSFORMER_TCN",
        "IOB": "IOB_AUTOENCODER_HEAD",
    }
    for bank, exp_family in expected_families.items():
        rec = get_active_model_record(bank)
        assert rec is not None, f"No active Phase 3 model registered for {bank}"
        assert rec["model_family"] == exp_family
        assert os.path.exists(rec["artifact_path"])
        assert compute_file_sha256(rec["artifact_path"]) == rec["artifact_hash"]
        assert rec["training_window_start"] is not None
        assert rec["training_window_end"] is not None

        rpt = rec["eval_report"]
        for k in ("precision", "recall", "f1", "pr_auc", "roc_auc", "fpr", "brier_score", "calibration_curve", "conformal_breakdown"):
            assert k in rpt, f"{bank} eval_report missing {k}"
        assert "baselines" in rpt
        assert "shared_single_model" in rpt["baselines"]
        assert "xgboost_ablation_baseline" in rpt["baselines"]

        # Predict using an existing seeded account in that bank
        with get_conn(bank) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT account_id FROM accounts LIMIT 1")
                acc_id = cur.fetchone()[0]
        pred = BANK_PREDICTORS[bank].predict_transaction(
            account_id=acc_id,
            amount=15000,
            channel="UPI",
            is_cross_bank=True,
        )
        assert pred["model_loaded"] is True
        assert pred["model_family"] == exp_family
        assert 0.0 <= float(pred["calibrated_probability"]) <= 1.0
        assert pred["conformal_label"] in VALID_CONFORMAL_LABELS


def test_registry_versioning_promotion_rollback_and_tamper_check():
    probe_name = f"p3_probe_model_{uuid.uuid4().hex[:6]}"
    v1 = f"{probe_name}-v1"
    v2 = f"{probe_name}-v2"

    with tempfile.TemporaryDirectory() as tmpdir:
        p1 = os.path.join(tmpdir, f"{v1}.pt")
        p2 = os.path.join(tmpdir, f"{v2}.pt")
        torch.save({"dummy": 1}, p1)
        torch.save({"dummy": 2}, p2)

        try:
            r1 = register_bank_model_version(
                bank_name="SBI",
                model_name=probe_name,
                model_version=v1,
                model_family="SBI_GRU",
                artifact_path=p1,
                metrics={"f1": 0.51},
                eval_report={"f1": 0.51},
                training_window_start=datetime(2026, 6, 1),
                training_window_end=datetime(2026, 9, 1),
                promote_if_active=True,
            )
            assert r1["status"] == "ACTIVE"

            r2 = register_bank_model_version(
                bank_name="SBI",
                model_name=probe_name,
                model_version=v2,
                model_family="SBI_GRU",
                artifact_path=p2,
                metrics={"f1": 0.62},
                eval_report={"f1": 0.62},
                training_window_start=datetime(2026, 6, 1),
                training_window_end=datetime(2026, 10, 1),
                promote_if_active=True,
            )
            assert r2["status"] == "ACTIVE"

            rb = rollback_model_version(probe_name)
            assert rb["active_version"] == v1
            assert rb["rolled_back_from"] == v2

            pr = promote_model_version(probe_name, v2)
            assert pr["active_version"] == v2

            # Tamper p1 on disk -> rollback must reject via SHA-256 verification
            with open(p1, "ab") as f:
                f.write(b"TAMPER")
            with pytest.raises(ValidationError):
                rollback_model_version(probe_name, target_version=v1)
        finally:
            with get_conn("CENTRAL") as conn:
                with conn.cursor() as cur:
                    cur.execute("DELETE FROM model_registry WHERE model_name = %s", (probe_name,))


def test_fastapi_routes_and_pipeline_end_to_end():
    import main
    import risk_api

    for app_obj in (main.app, risk_api.app):
        client = TestClient(app_obj)
        reg = client.get("/api/bank-models/registry")
        assert reg.status_code == 200
        data = reg.json()
        assert "predictors" in data
        assert data["predictors"]["SBI"]["model_family"] == "SBI_GRU"
        assert data["predictors"]["AXIS"]["model_family"] == "AXIS_TRANSFORMER_TCN"
        assert data["predictors"]["IOB"]["model_family"] == "IOB_AUTOENCODER_HEAD"

        rpt = client.get("/api/bank-models/AXIS/report")
        assert rpt.status_code == 200
        assert rpt.json()["active"] is True

        p_res = client.post(
            "/api/bank-models/SBI/predict",
            json={"account_id": "SBI-00001", "amount": 5000, "channel": "UPI", "is_cross_bank": True},
        )
        assert p_res.status_code == 200
        p_body = p_res.json()
        assert 0.0 <= float(p_body["calibrated_probability"]) <= 1.0
        assert p_body["conformal_label"] in VALID_CONFORMAL_LABELS

    # Test UnifiedSubmissionPipeline end-to-end with learned scorer
    suffix = uuid.uuid4().hex[:8].upper()
    s_acc = f"SBI-P3E2E-{suffix}-S"
    r_acc = f"IOB-P3E2E-{suffix}-R"
    tx_id = f"TXN_P3E2E_{suffix}"
    try:
        with get_conn("SBI") as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO accounts (account_id, account_number, customer_name, phone_number, account_type, persona, current_balance, held_balance, account_created_date, home_location)
                    VALUES (%s, %s, 'P3 E2E Sender', %s, 'SAVINGS', 'salaried', 120000, 0, DATE '2024-03-01', 'Chennai')
                    """,
                    (s_acc, f"75{suffix}", f"85{suffix}"),
                )
                cur.execute("INSERT INTO account_behavior_profile (account_id, bank_name) VALUES (%s, 'SBI')", (s_acc,))
        with get_conn("IOB") as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO accounts (account_id, account_number, customer_name, phone_number, account_type, persona, current_balance, held_balance, account_created_date, home_location)
                    VALUES (%s, %s, 'P3 E2E Receiver', %s, 'BUSINESS', 'merchant', 80000, 0, DATE '2024-03-01', 'Madurai')
                    """,
                    (r_acc, f"76{suffix}", f"86{suffix}"),
                )
                cur.execute("INSERT INTO account_behavior_profile (account_id, bank_name) VALUES (%s, 'IOB')", (r_acc,))

        pipe = UnifiedSubmissionPipeline(scoring_callback=score_submission_with_bank_model)
        rec = pipe.submit_transaction(
            SubmitTransactionRequest(
                transaction_id=tx_id,
                sender_bank="SBI",
                sender_account_id=s_acc,
                receiver_bank="IOB",
                receiver_account_id=r_acc,
                amount=2400,
                channel="UPI",
            )
        )
        assert rec.lifecycle_state in ("SETTLED", "HELD_WATCH", "HELD")
        assert rec.decision in ("ALLOW", "WATCH", "LIEN")
        assert rec.sender_view.observable_status in ("completed", "pending")
    finally:
        for bk, acc in (("SBI", s_acc), ("IOB", r_acc)):
            with get_conn(bk) as conn:
                with conn.cursor() as cur:
                    cur.execute("DELETE FROM ledger_entries WHERE transaction_id = %s", (tx_id,))
                    cur.execute("DELETE FROM lien_holds WHERE transaction_id = %s", (tx_id,))
                    cur.execute("DELETE FROM transactions WHERE transaction_id = %s", (tx_id,))
                    cur.execute("DELETE FROM accounts WHERE account_id = %s", (acc,))
        with get_conn("CENTRAL") as c_conn:
            with c_conn.cursor() as cur:
                cur.execute("DELETE FROM cross_bank_edges WHERE transaction_id = %s", (tx_id,))
