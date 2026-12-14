"""
Comprehensive Master Phase II Tests (Part 19):
- Bank Adapter & HMAC-SHA256 Tokenization & Isolation Tests
- Red Team Manual / Autonomous / Reproducibility / Adaptive Feedback Tests
- Blue Team 7-Agent Investigation, Dynamic Graph, GATv2 & Calibrated ML Tests
- Human Review, Conflict Preservation, Dataset Versioning, Retraining, Promotion & Rollback Tests
- RL Q-Learning Episode, Human Outcome Reward & Baseline Comparison Tests
- Action Authorization, Rollback & Bank-Scoped Visual PDF Report Tests
- Complete End-to-End Red Team -> Blue Team -> Review -> Learning -> New Simulation Cycle
"""

import os
import sys

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from adapters.registry import get_adapter
from adapters.tokenization import authorize_bank_access, sanitize_account_for_viewer, tokenize_account_id
from api_v1.routes import wire_red_team_to_blue_team
from blue_team.actions_and_reports import (
    apply_authorized_action,
    generate_bank_forensic_report,
    render_bank_forensic_pdf,
    rollback_authorized_action,
)
from blue_team.graph_manager import GLOBAL_DYNAMIC_GRAPH
from blue_team.ml_models import promote_or_rollback_model, retrain_candidate_model
from blue_team.review_learning import submit_human_review
from blue_team.rl_agent import GLOBAL_BLUE_RL_AGENT
from coordinator_api import app
from phase2.schema import get_central_pg_connection, initialize_master_phase2_tables
from red_team.engine import GLOBAL_RED_TEAM_ENGINE
from red_team.scenarios import build_synthetic_accounts, generate_scenario_batch


def test_bank_adapters_tokenization_and_isolation():
    # Consistent HMAC-SHA256 tokenization
    t1 = tokenize_account_id("SBI", "SBI-A0001")
    t2 = tokenize_account_id("sbi", "sbi-a0001")
    t3 = tokenize_account_id("AXIS", "AXIS-B0001")
    assert t1 == t2 and t1.startswith("TOK_SBI_")
    assert t1 != t3

    # Bank-level authorization & PII redaction
    assert authorize_bank_access("SBI", "SBI") is True
    assert authorize_bank_access("SBI", "AXIS") is False
    assert authorize_bank_access("CONSORTIUM", "IOB") is True

    raw_acc = {"account_id": "SBI-A0001", "customer_name": "Neha Rao", "current_balance": 152229, "home_location": "Kolkata"}
    own_view = sanitize_account_for_viewer(raw_acc, "SBI", "SBI")
    cross_view = sanitize_account_for_viewer(raw_acc, "SBI", "AXIS")
    assert own_view["pii_redacted"] is False and own_view["customer_name"] == "Neha Rao"
    assert cross_view["pii_redacted"] is True and "customer_name" not in cross_view and "current_balance" not in cross_view

    # Bank-specific field aliases & original score preservation (different scales!)
    sbi_res = get_adapter("SBI").adapt_payload({
        "sbi_txn_ref": "TX_AD_SBI_1",
        "remitter_acct_id": "SBI-A0001",
        "beneficiary_acct_id": "AXIS-B0001",
        "receiver_bank": "AXIS",
        "txn_amt_inr": 15000,
        "sbi_risk_score": 68.5,
    })
    axis_res = get_adapter("AXIS").adapt_payload({
        "axis_utr": "TX_AD_AXIS_1",
        "dr_account_id": "AXIS-B0001",
        "cr_account_id": "IOB-C0001",
        "receiver_bank": "IOB",
        "dr_amount": 22000,
        "axis_anomaly_index": 740.0,
    })
    iob_res = get_adapter("IOB").adapt_payload({
        "iob_ref_no": "TX_AD_IOB_1",
        "origin_acct": "IOB-C0001",
        "dest_acct": "SBI-A0001",
        "receiver_bank": "SBI",
        "transfer_value": 9500,
        "iob_sentinel_prob": 0.42,
    })
    assert sbi_res.success and sbi_res.canonical_transaction.original_score_metadata.score_range == "0-100"
    assert axis_res.success and axis_res.canonical_transaction.original_score_metadata.score_range == "0-1000"
    assert iob_res.success and iob_res.canonical_transaction.original_score_metadata.score_range == "0.0-1.0"

    # Malformed amount rejected cleanly with explicit error record
    bad_res = get_adapter("SBI").adapt_payload({"sbi_txn_ref": "BAD1", "remitter_acct_id": "A", "beneficiary_acct_id": "B", "txn_amt_inr": -10})
    assert bad_res.success is False
    assert bad_res.errors[0].error_code == "INVALID_AMOUNT"


def test_red_team_reproducibility_and_scenarios():
    import random
    rng1 = random.Random(12345)
    rng2 = random.Random(12345)
    accs1 = build_synthetic_accounts(rng1, ["SBI", "AXIS", "IOB"], 12, "MULTI_HOP_CHAIN")
    accs2 = build_synthetic_accounts(rng2, ["SBI", "AXIS", "IOB"], 12, "MULTI_HOP_CHAIN")
    assert [a["account_id"] for a in accs1] == [a["account_id"] for a in accs2]

    from datetime import datetime
    t0 = datetime(2026, 12, 12, 12, 0, 0)
    b1 = generate_scenario_batch(rng1, "MULTI_HOP_CHAIN", accs1, ["SBI", "AXIS", "IOB"], True, 3, t0, 3)
    b2 = generate_scenario_batch(rng2, "MULTI_HOP_CHAIN", accs2, ["SBI", "AXIS", "IOB"], True, 3, t0, 3)
    assert [(x.sender_account_id, x.receiver_account_id, x.amount) for x in b1] == [
        (x.sender_account_id, x.receiver_account_id, x.amount) for x in b2
    ]


def test_rl_q_learning_and_baseline_eval():
    res = GLOBAL_BLUE_RL_AGENT.train_and_evaluate_vs_baseline(num_episodes=20, seed=7)
    assert res["episodes_evaluated"] == 20
    assert res["q_states_learned"] >= 1
    assert res["rl_avg_reward"] >= res["baseline_avg_reward"]


def test_full_red_to_blue_review_learning_actions_reports_cycle():
    initialize_master_phase2_tables()
    wire_red_team_to_blue_team()
    client = TestClient(app)

    # 1. Start Red Team autonomous mixed session synchronously for deterministic test
    rt_res = client.post("/api/v1/red-team/start", json={
        "mode": "AUTONOMOUS",
        "banks": ["SBI", "AXIS", "IOB"],
        "num_accounts": 12,
        "num_transactions": 10,
        "speed_ms": 0,
        "suspicious_ratio": 0.5,
        "cross_bank_enabled": True,
        "connected_banks": 3,
        "seed": 99,
        "run_sync": True,
    })
    assert rt_res.status_code == 200
    assert rt_res.json()["latest_session"]["generated_count"] == 10

    # 2. Verify Blue Team ingested & investigated all transactions
    inv_res = client.get("/api/v1/investigations?limit=20")
    assert inv_res.status_code == 200
    invs = inv_res.json()["investigations"]
    assert len(invs) >= 10

    # Inspect detail of an investigation (7 agents + graph + evidence + calibrated probability)
    target_inv = invs[0]["investigation_id"]
    det_res = client.get(f"/api/v1/investigations/{target_inv}")
    assert det_res.status_code == 200
    det = det_res.json()["investigation"]
    agent_names = {a["agent_name"] for a in det["agent_executions"]}
    assert {
        "TransactionIntelligenceAgent",
        "AccountBehaviourAgent",
        "CrossBankIntelligenceAgent",
        "GraphIntelligenceAgent",
        "MuleDetectionAgent",
        "InvestigationLeadAgent",
        "EvidenceAuditorAgent",
    }.issubset(agent_names)
    assert 0.0 <= det["calibrated_probability"] <= 1.0
    assert 0.0 <= det["uncertainty_score"] <= 1.0

    # 3. Test Human Review, Conflict Preservation, and Dataset Accumulation
    # Submit reviews across >= 10 investigations (mix of CONFIRMED_MULE, CONFIRMED_SUSPICIOUS, GENUINE, INCONCLUSIVE)
    for idx, inv in enumerate(invs[:10]):
        dec = "CONFIRMED_MULE" if idx % 2 == 0 else "GENUINE"
        r = client.post("/api/v1/reviews", json={
            "investigation_id": inv["investigation_id"],
            "analyst_id": "ANALYST_ALPHA",
            "human_decision": dec,
            "explanation": f"Verified test decision {dec}",
        })
        assert r.status_code == 200

    # Conflict detection: submit opposite decision by a second analyst on invs[9] (which was GENUINE)
    conflict_r = client.post("/api/v1/reviews", json={
        "investigation_id": invs[9]["investigation_id"],
        "analyst_id": "ANALYST_BETA",
        "human_decision": "CONFIRMED_MULE",
        "explanation": "Disagreeing interpretation — escalating for adjudication",
    })
    assert conflict_r.status_code == 200
    assert conflict_r.json()["adjudication_status"] == "CONFLICT_PENDING_ADJUDICATION"
    assert conflict_r.json()["dataset_sample_eligible"] is False

    # Seed additional verified human reviews if needed to exceed 16 threshold for retraining gate
    if len(invs) >= 18:
        for idx, inv in enumerate(invs[10:18]):
            dec = "CONFIRMED_SUSPICIOUS" if idx % 2 == 0 else "GENUINE"
            client.post("/api/v1/reviews", json={
                "investigation_id": inv["investigation_id"],
                "analyst_id": "ANALYST_ALPHA",
                "human_decision": dec,
                "explanation": "Additional review sample for controlled retrain",
            })
    else:
        # Run a second small Red Team batch to accumulate >16 distinct verified reviews
        client.post("/api/v1/red-team/start", json={
            "mode": "MANUAL",
            "banks": ["SBI", "AXIS", "IOB"],
            "num_accounts": 12,
            "num_transactions": 10,
            "speed_ms": 0,
            "seed": 101,
            "run_sync": True,
        })
        more_invs = client.get("/api/v1/investigations?limit=20").json()["investigations"]
        for idx, inv in enumerate(more_invs[:10]):
            dec = "CONFIRMED_MULE" if idx % 2 == 0 else "GENUINE"
            client.post("/api/v1/reviews", json={
                "investigation_id": inv["investigation_id"],
                "analyst_id": "ANALYST_ALPHA",
                "human_decision": dec,
                "explanation": "Second batch verified review",
            })

    # 4. Controlled Retraining, Held-out Evaluation, Promotion & Rollback
    retrain_res = client.post("/api/v1/learning/retrain", json={"auto_promote_if_better": False, "run_sync": True})
    assert retrain_res.status_code == 200
    rt_data = retrain_res.json()
    assert rt_data["status"] in ("CANDIDATE_EVALUATED", "TRAINED_AND_PROMOTED")
    cand_ver = rt_data["candidate_version"]
    base_ver = rt_data["baseline_version"]

    prom = client.post("/api/v1/learning/promote-model", json={"model_version": cand_ver, "action": "PROMOTE"})
    assert prom.status_code == 200
    assert prom.json()["active_version"] == cand_ver

    # Rollback test
    rb = client.post("/api/v1/learning/promote-model", json={"model_version": base_ver, "action": "ROLLBACK"})
    assert rb.status_code == 200
    # Restore candidate as active for final cycle test
    client.post("/api/v1/learning/promote-model", json={"model_version": cand_ver, "action": "PROMOTE"})

    # 5. Run a new Red Team simulation and verify updated model version is used
    rt2 = client.post("/api/v1/red-team/start", json={
        "mode": "AUTONOMOUS",
        "banks": ["SBI", "AXIS", "IOB"],
        "num_accounts": 8,
        "num_transactions": 4,
        "speed_ms": 0,
        "seed": 202,
        "run_sync": True,
    })
    assert rt2.status_code == 200
    newest_inv = client.get("/api/v1/investigations?limit=1").json()["investigations"][0]
    assert newest_inv["model_version"] == cand_ver

    # 6. Action authorization, isolation & rollback
    target_bank = det["primary_bank"]
    other_bank = "AXIS" if target_bank != "AXIS" else "SBI"
    denied = client.post("/api/v1/actions", headers={"X-Bank-Scope": other_bank}, json={
        "investigation_id": target_inv,
        "action_type": "MONITOR",
        "reason": "Cross-bank unauthorized attempt",
    })
    assert denied.status_code == 403

    act_res = client.post("/api/v1/actions", headers={"X-Bank-Scope": target_bank}, json={
        "investigation_id": target_inv,
        "action_type": "SHADOW_LIEN",
        "reason": "Simulated shadow lien pending analyst verification",
        "authorized_by": "COMPLIANCE_LEAD_01",
    })
    assert act_res.status_code == 200
    act_id = act_res.json()["action_id"]

    rb_act = client.post(f"/api/v1/actions/{act_id}/rollback", headers={"X-Bank-Scope": target_bank}, json={
        "authorized_by": "COMPLIANCE_LEAD_01",
        "reason": "Verification complete",
    })
    assert rb_act.status_code == 200

    # 7. Bank-specific Visual PDF Report generation & bank-level isolation check
    rep_res = client.post("/api/v1/reports/generate", headers={"X-Bank-Scope": target_bank}, json={
        "investigation_id": target_inv,
        "bank_scope": target_bank,
    })
    assert rep_res.status_code == 200
    report_id = rep_res.json()["report"]["report_id"]

    forbidden_pdf = client.get(f"/api/v1/reports/{report_id}/pdf", headers={"X-Bank-Scope": other_bank})
    assert forbidden_pdf.status_code == 403

    pdf_res = client.get(f"/api/v1/reports/{report_id}/pdf", headers={"X-Bank-Scope": target_bank})
    assert pdf_res.status_code == 200
    assert pdf_res.headers["content-type"] == "application/pdf"
    assert pdf_res.content.startswith(b"%PDF-")

    # 8. Red Team policy outcomes populated
    rt_out = client.get("/api/v1/red-team/outcomes")
    assert rt_out.status_code == 200
    assert len(rt_out.json()["recent_feedback"]) >= 1
