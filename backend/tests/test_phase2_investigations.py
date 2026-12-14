"""
Tests for ADSL Phase II:
- PostgreSQL migrations & schema
- Controlled evidence retrieval against actual bank DBs
- LangGraph collaborative 5-agent workflow & Evidence Auditor guardrails
- Fraud Intelligence Memory storage, similarity search, and human outcome updates
- 14-section forensic dossier, Draft->Approved lifecycle, PDF download, and Q&A Assistant
- FastAPI router endpoints on coordinator_api.app
"""

import os
import sys

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from investigations.agents import run_evidence_auditor
from investigations.evidence_tools import collect_full_case_evidence, mask_account_id
from investigations.graph_workflow import (
    get_investigation_case,
    list_investigation_cases,
    start_or_get_investigation,
)
from investigations.memory_service import (
    retrieve_similar_cases,
    save_case_to_memory,
    update_memory_human_outcome,
)
from investigations.pdf_generator import render_forensic_pdf_bytes
from investigations.report_service import (
    answer_analyst_question,
    approve_forensic_report,
    generate_forensic_report,
)
from investigations.schema import get_phase2_connection, initialize_phase2_tables
from investigations.schemas import (
    BehaviourAnalystOutput,
    GraphInvestigatorOutput,
    TransactionAnalystOutput,
)
from simulator.db_connection import get_bank_connection


def _pick_flagged_accounts(limit: int = 2):
    """Selects real flagged accounts from existing PostgreSQL bank databases."""
    picks = []
    for bank in ("AXIS", "SBI", "IOB"):
        conn = get_bank_connection(bank)
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT sender_account_id, transaction_id
                    FROM transaction_risk_assessments
                    WHERE flagged = TRUE AND sender_bank = %s
                    ORDER BY combined_risk_score DESC, id ASC
                    LIMIT 2
                    """,
                    (bank,),
                )
                for acc_id, tx_id in cur.fetchall():
                    picks.append((bank, acc_id, tx_id))
        finally:
            conn.close()
    assert len(picks) >= limit, "Expected at least 2 flagged accounts in bank DBs"
    return picks[:limit]


def test_phase2_schema_idempotent():
    assert initialize_phase2_tables() is True
    assert initialize_phase2_tables() is True
    conn = get_phase2_connection()
    try:
        with conn.cursor() as cur:
            for tbl in (
                "investigation_cases",
                "investigation_agent_findings",
                "investigation_memory",
                "investigation_embeddings",
                "investigation_case_links",
                "investigation_outcomes",
                "forensic_reports",
            ):
                cur.execute("SELECT to_regclass(%s)", (f"public.{tbl}",))
                assert cur.fetchone()[0] == tbl
    finally:
        conn.close()


def test_evidence_auditor_catches_unsupported_claims_and_caps_loop():
    picks = _pick_flagged_accounts(1)
    bank, acc_id, tx_id = picks[0]
    evidence = collect_full_case_evidence(acc_id, bank=bank, trigger_tx_id=tx_id)

    bad_tx_out = TransactionAnalystOutput(
        summary="This is confirmed fraud based on fabricated transaction.",
        velocity_assessment="High velocity",
        supporting_tx_ids=["TXN_FAKE_DOES_NOT_EXIST"],
        confidence=0.9,
    )
    graph_out = GraphInvestigatorOutput(summary="Graph analyzed", confidence=0.8)
    beh_out = BehaviourAnalystOutput(summary="Behaviour analyzed", confidence=0.8)

    audit1, _, _, _ = run_evidence_auditor(
        "CASE_TEST_AUDIT", evidence, bad_tx_out, graph_out, beh_out, iteration=1, max_iterations=2
    )
    assert any("TXN_FAKE_DOES_NOT_EXIST" in u for u in audit1.unsupported_claims)
    assert any("confirmed fraud" in u.lower() for u in audit1.unsupported_claims)
    assert audit1.reinvestigation_requested is True

    # At max_iterations, reinvestigation must stop
    audit2, _, _, _ = run_evidence_auditor(
        "CASE_TEST_AUDIT", evidence, bad_tx_out, graph_out, beh_out, iteration=2, max_iterations=2
    )
    assert audit2.reinvestigation_requested is False


def test_end_to_end_investigation_memory_report_pdf_and_assistant():
    picks = _pick_flagged_accounts(2)
    bank1, acc1, tx1 = picks[0]
    bank2, acc2, tx2 = picks[1]

    # 1. Start first investigation & confirm PostgreSQL persistence
    case1 = start_or_get_investigation(
        account_id=acc1,
        bank=bank1,
        transaction_id=tx1,
        trigger_source="PYTEST",
        force_new=True,
    )
    assert case1["status"] == "COMPLETED"
    assert case1["lead_summary"]["confirmed_fraud"] is False
    agent_names = {f["agent_name"] for f in case1["agent_findings"]}
    assert {
        "transaction_analyst",
        "graph_investigator",
        "behaviour_analyst",
        "evidence_auditor",
        "lead_investigator",
    }.issubset(agent_names)

    # 2. Record human review outcome & verify memory retains no raw PII
    update_memory_human_outcome(
        case_id=case1["case_id"],
        human_status="CONFIRMED_SUSPICIOUS",
        reviewer_id="TEST_ANALYST",
        notes="Verified suspicious rapid cross-bank relay pattern.",
    )
    conn = get_phase2_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT masked_account_id, summary_text, human_review_status FROM investigation_memory WHERE case_id = %s",
                (case1["case_id"],),
            )
            mrow = cur.fetchone()
            assert mrow is not None
            assert mrow[0] == mask_account_id(acc1)
            assert acc1 not in mrow[1]  # Raw account ID must not leak into summary_text
            assert mrow[2] == "CONFIRMED_SUSPICIOUS"
    finally:
        conn.close()

    # 3. Start second investigation & confirm retrieval of similar historical case
    case2 = start_or_get_investigation(
        account_id=acc2,
        bank=bank2,
        transaction_id=tx2,
        trigger_source="PYTEST",
        force_new=True,
    )
    assert case2["status"] == "COMPLETED"
    assert len(case2["similar_cases"]) >= 1
    top_sim = case2["similar_cases"][0]
    assert 0.0 <= top_sim["similarity_score"] <= 1.0
    assert len(top_sim["shared_characteristics"]) >= 1

    # 4. Generate 14-section forensic dossier (DRAFT), regenerate (v2), approve, and render PDF
    rpt1 = generate_forensic_report(case2["case_id"])
    assert rpt1["status"] == "DRAFT"
    assert rpt1["version"] == 1
    assert len(rpt1["report_payload"]["sections"]) == 14

    rpt2 = approve_forensic_report(case2["case_id"], approved_by="TEST_LEAD", notes="Approved dossier")
    assert rpt2["status"] == "APPROVED"
    assert rpt2["approved_by"] == "TEST_LEAD"

    pdf_bytes = render_forensic_pdf_bytes(rpt2)
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 1500

    # 5. Analyst Q&A grounded check + refusal on unsupported data
    ans_ok = answer_analyst_question(case2["case_id"], "Why was this account flagged?")
    assert ans_ok.grounded_in_evidence is True
    assert len(ans_ok.evidence_citations) >= 1

    ans_refuse = answer_analyst_question(case2["case_id"], "What is the customer's CIBIL score and Aadhaar number?")
    assert ans_refuse.grounded_in_evidence is False
    assert "do not contain" in ans_refuse.answer.lower()


def test_fastapi_investigations_endpoints():
    from coordinator_api import app

    client = TestClient(app)
    status_res = client.get("/api/investigations/status")
    assert status_res.status_code == 200
    assert status_res.json()["status"] == "ok"

    list_res = client.get("/api/investigations?limit=5")
    assert list_res.status_code == 200
    cases = list_res.json()["cases"]
    assert len(cases) >= 1
    cid = cases[0]["case_id"]

    detail_res = client.get(f"/api/investigations/{cid}")
    assert detail_res.status_code == 200
    assert detail_res.json()["case"]["case_id"] == cid

    pdf_res = client.get(f"/api/investigations/{cid}/report/pdf")
    assert pdf_res.status_code == 200
    assert pdf_res.headers["content-type"] == "application/pdf"
    assert pdf_res.content.startswith(b"%PDF-")

    qa_res = client.post(
        f"/api/investigations/{cid}/assistant",
        json={"question": "Summarize the investigation."},
    )
    assert qa_res.status_code == 200
    assert qa_res.json()["case_id"] == cid
