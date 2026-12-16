"""
Phase 7 Verification Suite — Refactored Read-Only LangGraph Investigator Agent:
1. Unified LLMClient uses Google Gemini API with deterministic evidence-grounded fallback; existing LangGraph agents reuse it.
2. Agent NEVER sits in the real-time transaction scoring/settlement path (AST check + dry-run zero DB mutation).
3. All write attempts (lien, ledger, shadow, SQL injection) are strictly rejected (HTTP 403 / AuthorizationError).
4. Local FAISS RAG indexes reviewed cases + fraud_typologies folder; agent answers explicitly cite retrieved case IDs.
5. Graph-embedding FAISS nearest-neighbor matcher identifies structurally similar ring & chain topologies.
6. Draft dossier generation reuses existing ReportLab renderer (`render_forensic_pdf_bytes`).
"""

from __future__ import annotations

import ast
import os
import sys
import uuid

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from adsl_core.db import get_conn
from adsl_core.errors import AuthorizationError
from adsl_core.llm import GLOBAL_LLM_CLIENT
from investigations.llm_client import GLOBAL_GEMINI_CLIENT
from investigations_v2 import (
    GLOBAL_INVESTIGATOR_AGENT,
    GLOBAL_TOOL_EXECUTOR,
    GLOBAL_TOPOLOGY_MATCHER,
)
from learning_review.review_service import enqueue_review_case, submit_reviewer_label


def _make_acc(bank: str, acc_id: str, suffix: str, bal: int = 120_000):
    with get_conn(bank) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO accounts (
                    account_id, account_number, customer_name, phone_number,
                    account_type, persona, current_balance, held_balance,
                    account_created_date, home_location
                ) VALUES (%s, %s, %s, %s, 'SAVINGS', 'salaried', %s, 0, DATE '2024-08-01', 'Chennai')
                """,
                (acc_id, suffix, f"P7 {acc_id}", suffix, bal),
            )
            cur.execute("INSERT INTO account_behavior_profile (account_id, bank_name) VALUES (%s, %s)", (acc_id, bank))


def _cleanup_p7(banks_accs: list[tuple[str, str]], tx_prefix: str, case_ids: list[str]):
    for b, a in banks_accs:
        with get_conn(b) as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM transactions WHERE transaction_id LIKE %s OR sender_account_id = %s", (f"{tx_prefix}%", a))
                cur.execute("DELETE FROM accounts WHERE account_id = %s", (a,))
    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            if case_ids:
                cur.execute("DELETE FROM reports WHERE case_id = ANY(%s)", (case_ids,))
                cur.execute("DELETE FROM review_case_memory WHERE case_id = ANY(%s)", (case_ids,))
                cur.execute("DELETE FROM reviews WHERE case_id = ANY(%s)", (case_ids,))
                cur.execute("DELETE FROM cases WHERE case_id = ANY(%s)", (case_ids,))
            cur.execute("DELETE FROM online_replay_buffer WHERE transaction_id LIKE %s", (f"{tx_prefix}%",))


def test_llm_client_gemini_and_fallback(monkeypatch):
    assert GLOBAL_GEMINI_CLIENT is GLOBAL_LLM_CLIENT
    assert GLOBAL_LLM_CLIENT.provider == "gemini"
    assert GLOBAL_LLM_CLIENT.status()["provider"] == "gemini"

    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")
    assert GLOBAL_LLM_CLIENT.gemini_model == "gemini-2.5-flash"


def test_agent_never_imported_in_realtime_path():
    realtime_files = [
        os.path.join(BACKEND_DIR, "simulator", "submission_pipeline.py"),
        os.path.join(BACKEND_DIR, "coordinator_v2", "orchestrator.py"),
        os.path.join(BACKEND_DIR, "coordinator_v2", "policy_engine.py"),
        os.path.join(BACKEND_DIR, "ml_banks", "predictor.py"),
        os.path.join(BACKEND_DIR, "safety_layer", "control_service.py"),
    ]
    for path in realtime_files:
        with open(path, "r", encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "investigations" not in alias.name, f"{path} imports {alias.name}"
                    assert "llm" not in alias.name, f"{path} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert "investigations" not in node.module, f"{path} imports {node.module}"
                assert "llm" not in node.module, f"{path} imports {node.module}"


def test_write_operations_strictly_rejected():
    import coordinator_api

    write_tools = [
        ("place_lien", {"account_id": "SBI-00001"}),
        ("release_lien", {"lien_id": "HOLD_123"}),
        ("release_to_receiver", {"sender_bank": "SBI", "transaction_id": "TXN_1"}),
        ("refund_to_sender", {"sender_bank": "SBI", "transaction_id": "TXN_1"}),
        ("execute_double_entry_settlement", {"amount": 5000}),
        ("route_onward_to_shadow_ledger", {"amount": 5000}),
        ("activate_honeypot_trap", {"amount": 5000}),
        ("modify_ledger", {}),
        ("execute_sql", {"sql": "DELETE FROM accounts"}),
    ]
    for tool_name, args in write_tools:
        with pytest.raises(AuthorizationError):
            GLOBAL_TOOL_EXECUTOR.execute_tool(tool_name, args)

    # SQL write payload smuggled into read-only parameter is also blocked
    with pytest.raises(AuthorizationError):
        GLOBAL_TOOL_EXECUTOR.execute_tool(
            "query_account_history",
            {"bank": "SBI", "account_id": "SBI-00001; UPDATE accounts SET current_balance = 0"},
        )

    client = TestClient(coordinator_api.app)
    res = client.post("/api/agent/v2/tools/execute", json={"tool_name": "release_to_receiver", "args": {"transaction_id": "TX1"}})
    assert res.status_code == 403


def test_rag_cites_retrieved_cases_and_no_realtime_db_writes():
    uid = uuid.uuid4().hex[:8].upper()
    s_acc = f"SBI-P7A-{uid}-S"
    r_acc = f"AXIS-P7A-{uid}-R"
    tx_prefix = f"TXN_P7A_{uid}"
    _make_acc("SBI", s_acc, f"71{uid}", 150_000)
    _make_acc("AXIS", r_acc, f"72{uid}", 40_000)

    c_smurf = enqueue_review_case(
        transaction_id=f"{tx_prefix}_SMURF",
        sender_account_id=s_acc, receiver_account_id=r_acc,
        source_bank="SBI", destination_bank="AXIS",
        amount=47000, meta_prob=0.81, conformal_label="CONFIDENT_FRAUD",
        policy_action="LIEN", predicted_role="mule", channel="IMPS",
    )
    c_ring = enqueue_review_case(
        transaction_id=f"{tx_prefix}_RING",
        sender_account_id=s_acc, receiver_account_id=r_acc,
        source_bank="SBI", destination_bank="AXIS",
        amount=49000, meta_prob=0.89, conformal_label="CONFIDENT_FRAUD",
        policy_action="HONEYPOT", predicted_role="mule", channel="IMPS",
    )
    cids = [c_smurf["case_id"], c_ring["case_id"]]

    try:
        submit_reviewer_label(
            case_id=c_smurf["case_id"], label="FRAUD",
            comment="Cross-bank IMPS smurfing burst relay", run_online_update=False,
        )
        submit_reviewer_label(
            case_id=c_ring["case_id"], label="FRAUD",
            comment="Circular SBI AXIS IOB shell mule ring with shadow continuation", run_online_update=False,
        )

        # Verify agent dry-run does NOT write to coordinator_v2_decisions
        dry_tx = f"{tx_prefix}_DRYCHECK"
        res = GLOBAL_INVESTIGATOR_AGENT.investigate(
            bank="SBI",
            account_id=s_acc,
            counterpart_id=r_acc,
            destination_bank="AXIS",
            amount=48000,
            channel="IMPS",
            transaction_id=dry_tx,
            question="Are there similar circular cross-bank IMPS smurfing ring cases?",
        )

        ana = res["analysis"]
        rag = res["evidence"]["rag_matches"]
        assert any(m["doc_type"] == "REVIEWED_CASE" for m in rag)
        assert any(m["doc_type"] == "TYPOLOGY" for m in rag)
        assert len(ana["cited_case_ids"]) >= 1
        assert any(cid in ana["answer_to_question"] for cid in ana["cited_case_ids"])
        assert len(ana["decision_reasoning"]) > 20

        with get_conn("CENTRAL") as c_conn:
            with c_conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM coordinator_v2_decisions WHERE transaction_id = %s", (dry_tx,))
                assert cur.fetchone()[0] == 0
    finally:
        _cleanup_p7([("SBI", s_acc), ("AXIS", r_acc)], tx_prefix, cids)


def test_topology_matching_finds_similar_rings():
    # 1. Query 3-bank cycle -> must match 3-bank circular ring archetype / observed shadow ring
    cycle_nodes = ["U1", "U2", "U3"]
    cycle_edges = [
        {"sender_token": "U1", "receiver_token": "U2", "source_bank": "SBI", "destination_bank": "AXIS", "is_shadow": True},
        {"sender_token": "U2", "receiver_token": "U3", "source_bank": "AXIS", "destination_bank": "IOB", "is_shadow": True},
        {"sender_token": "U3", "receiver_token": "U1", "source_bank": "IOB", "destination_bank": "SBI", "is_shadow": True},
    ]
    matches_cyc = GLOBAL_TOPOLOGY_MATCHER.find_similar_rings(cycle_nodes, cycle_edges, top_k=3)
    assert len(matches_cyc) >= 1
    assert matches_cyc[0]["similarity"] > 0.85

    # 2. Query 4-hop layered chain -> must rank layered chain closely
    chain_nodes = ["X1", "X2", "X3", "X4", "X5"]
    chain_edges = [
        {"sender_token": "X1", "receiver_token": "X2", "source_bank": "SBI", "destination_bank": "AXIS"},
        {"sender_token": "X2", "receiver_token": "X3", "source_bank": "AXIS", "destination_bank": "IOB"},
        {"sender_token": "X3", "receiver_token": "X4", "source_bank": "IOB", "destination_bank": "SBI"},
        {"sender_token": "X4", "receiver_token": "X5", "source_bank": "SBI", "destination_bank": "AXIS"},
    ]
    matches_chain = GLOBAL_TOPOLOGY_MATCHER.find_similar_rings(chain_nodes, chain_edges, top_k=3)
    assert len(matches_chain) >= 1
    assert matches_chain[0]["similarity"] > 0.85


def test_agent_v2_routes_and_reportlab_draft_pdf():
    import coordinator_api
    import main

    uid = uuid.uuid4().hex[:8].upper()
    s_acc = f"SBI-P7PDF-{uid}-S"
    r_acc = f"IOB-P7PDF-{uid}-R"
    tx_prefix = f"TXN_P7PDF_{uid}"
    _make_acc("SBI", s_acc, f"73{uid}", 110_000)
    _make_acc("IOB", r_acc, f"74{uid}", 30_000)

    try:
        for app_obj in (coordinator_api.app, main.app):
            client = TestClient(app_obj)
            llm_st = client.get("/api/agent/v2/llm/status")
            assert llm_st.status_code == 200
            assert llm_st.json()["provider"] == "gemini"

        c_client = TestClient(coordinator_api.app)
        inv_res = c_client.post(
            "/api/agent/v2/investigate",
            json={"bank": "SBI", "account_id": s_acc, "question": "Why was this account flagged?"},
        )
        assert inv_res.status_code == 200
        assert len(inv_res.json().get("multi_agent_findings", [])) == 5

        bad_q = c_client.post(
            "/api/agent/v2/ask",
            json={"bank": "SBI", "account_id": s_acc, "question": "2+2=?"},
        )
        assert bad_q.status_code == 200
        assert bad_q.json()["out_of_scope"] is True
        assert bad_q.json()["analysis"]["llm_mode"] == "domain_guardrail"

        pdf_res = c_client.post(
            "/api/agent/v2/dossier/pdf",
            json={
                "bank": "SBI",
                "account_id": s_acc,
                "counterpart_id": r_acc,
                "destination_bank": "IOB",
                "amount": 25000,
                "question": "Summarize reasoning and similar topologies.",
            },
        )
        assert pdf_res.status_code == 200
        assert pdf_res.headers["content-type"] == "application/pdf"
        assert pdf_res.content.startswith(b"%PDF-")
        assert len(pdf_res.content) > 1500
    finally:
        _cleanup_p7([("SBI", s_acc), ("IOB", r_acc)], tx_prefix, [])
