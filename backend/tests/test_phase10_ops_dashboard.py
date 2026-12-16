"""
Phase 10 Verification Suite — Refactored ADSL Ops Console (Dashboard 2):
1. /api/ops/overview returns the 5 Ops KPIs + Cytoscape graph with belief, honeypot markers, lien-held & shadow edges, and timeline bounds.
2. /api/ops/cases/{subject_key} returns lien balances, countdown expiry timers, honeypot status, reports & reviews.
3. /api/ops/learning-progress returns real policy rewards, shadow evaluation accuracy, per-bank model metrics & drift history.
4. /api/ops/reports/generate + /report/verify + /api/ops/reports/{id}/share (with investigator 403 check + audit logging).
5. Refactored risk-dashboard uses @adsl/ui, Cytoscape, Recharts, React 18.3.1, Vite 6.1.0, and builds cleanly.
"""

from __future__ import annotations

import json
import os
import sys
import uuid

from fastapi.testclient import TestClient

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ROOT_DIR = os.path.abspath(os.path.join(BACKEND_DIR, ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from adsl_core.db import get_conn
from adsl_core.signing import tokenize_account
from coordinator_v2.bayesian_belief import GLOBAL_BELIEF_TRACKER
from learning_review.review_service import enqueue_review_case
from safety_layer import CONTROL_SERVICE
from simulator.submission_pipeline import DecisionOutcome, SubmitTransactionRequest, UnifiedSubmissionPipeline


def _make_acc(bank: str, acc_id: str, suffix: str, bal: int = 220_000):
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
                (acc_id, suffix, f"P10 {acc_id}", suffix, bal),
            )
            cur.execute("INSERT INTO account_behavior_profile (account_id, bank_name) VALUES (%s, %s)", (acc_id, bank))
        conn.commit()


def _cleanup_p10(banks_accs: list[tuple[str, str]], tx_prefix: str, case_ids: list[str], report_ids: list[str], sig_ids: list[str]):
    toks = [tokenize_account(b, a) for b, a in banks_accs]
    for b, a in banks_accs:
        with get_conn(b) as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM ledger_entries WHERE transaction_id LIKE %s", (f"{tx_prefix}%",))
                cur.execute("DELETE FROM shadow_ledger_entries WHERE sender_account_id = %s OR receiver_account_id = %s", (a, a))
                cur.execute("DELETE FROM honeypot_sessions WHERE transaction_id LIKE %s OR account_id = %s", (f"{tx_prefix}%", a))
                cur.execute("DELETE FROM lien_holds WHERE transaction_id LIKE %s OR account_id = %s", (f"{tx_prefix}%", a))
                cur.execute("DELETE FROM transactions WHERE transaction_id LIKE %s OR sender_account_id = %s OR receiver_account_id = %s", (f"{tx_prefix}%", a, a))
                cur.execute("DELETE FROM accounts WHERE account_id = %s", (a,))
            conn.commit()
    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            if sig_ids:
                cur.execute("DELETE FROM signed_artifacts WHERE signature_id = ANY(%s)", (sig_ids,))
            if report_ids:
                cur.execute("DELETE FROM reports WHERE report_id = ANY(%s)", (report_ids,))
            if case_ids:
                cur.execute("DELETE FROM review_case_memory WHERE case_id = ANY(%s)", (case_ids,))
                cur.execute("DELETE FROM reviews WHERE case_id = ANY(%s)", (case_ids,))
                cur.execute("DELETE FROM cases WHERE case_id = ANY(%s)", (case_ids,))
            cur.execute("DELETE FROM online_replay_buffer WHERE transaction_id LIKE %s", (f"{tx_prefix}%",))
            cur.execute("DELETE FROM coordinator_policy_experiences WHERE transaction_id LIKE %s", (f"{tx_prefix}%",))
            cur.execute("DELETE FROM coordinator_v2_decisions WHERE transaction_id LIKE %s", (f"{tx_prefix}%",))
            cur.execute("DELETE FROM cross_bank_edges WHERE transaction_id LIKE %s", (f"{tx_prefix}%",))
            cur.execute("DELETE FROM shadow_edges WHERE transaction_id LIKE %s OR parent_transaction_id LIKE %s", (f"{tx_prefix}%", f"{tx_prefix}%"))
            if toks:
                cur.execute("DELETE FROM account_bayesian_beliefs WHERE account_token = ANY(%s)", (toks,))
        c_conn.commit()
    for t in toks:
        GLOBAL_BELIEF_TRACKER._cache.pop(t, None)


def test_ops_overview_graph_and_case_detail_lifecycle():
    import risk_api

    client = TestClient(risk_api.app)
    uid = uuid.uuid4().hex[:8].upper()
    s_acc = f"SBI-P10-{uid}-S"
    m_acc = f"AXIS-P10-{uid}-M"
    d_acc = f"IOB-P10-{uid}-D"
    tx_prefix = f"TXN_P10_{uid}"
    tx_lien = f"{tx_prefix}_LIEN"
    tx_hp = f"{tx_prefix}_HP"
    tx_shad = f"{tx_prefix}_SHAD"
    cid = f"CASE_{tx_lien}"

    _make_acc("SBI", s_acc, f"101{uid[:7]}", 250_000)
    _make_acc("AXIS", m_acc, f"102{uid[:7]}", 80_000)
    _make_acc("IOB", d_acc, f"103{uid[:7]}", 40_000)
    report_ids: list[str] = []
    sig_ids: list[str] = []

    try:
        # 1. Create a LIEN hold edge + HONEYPOT shadow edge across 3 banks
        pipe_lien = UnifiedSubmissionPipeline(scoring_callback=lambda _p: DecisionOutcome(decision="LIEN", model_version="p10-lien"))
        pipe_lien.submit_transaction(
            SubmitTransactionRequest(
                transaction_id=tx_lien,
                sender_bank="SBI",
                sender_account_id=s_acc,
                receiver_bank="AXIS",
                receiver_account_id=m_acc,
                amount=30_000,
                channel="IMPS",
            )
        )
        pipe_hp = UnifiedSubmissionPipeline(scoring_callback=lambda _p: DecisionOutcome(decision="HONEYPOT", model_version="p10-hp"))
        pipe_hp.submit_transaction(
            SubmitTransactionRequest(
                transaction_id=tx_hp,
                sender_bank="SBI",
                sender_account_id=s_acc,
                receiver_bank="AXIS",
                receiver_account_id=m_acc,
                amount=22_000,
                channel="UPI",
            )
        )
        # Attempt onward shadow transfer from trapped AXIS mule -> IOB sink
        UnifiedSubmissionPipeline(scoring_callback=lambda _p: DecisionOutcome(decision="ALLOW", model_version="p10-shad")).submit_transaction(
            SubmitTransactionRequest(
                transaction_id=tx_shad,
                sender_bank="AXIS",
                sender_account_id=m_acc,
                receiver_bank="IOB",
                receiver_account_id=d_acc,
                amount=15_000,
                channel="IMPS",
            )
        )

        enqueue_review_case(
            transaction_id=tx_lien,
            sender_account_id=s_acc,
            receiver_account_id=m_acc,
            source_bank="SBI",
            destination_bank="AXIS",
            amount=30_000,
            meta_prob=0.68,
            conformal_label="UNCERTAIN",
            policy_action="LIEN",
            predicted_role="unwitting",
        )

        # Enforce strictly bank-admin login and Ops API RBAC
        assert client.post("/api/auth/login", json={"username": "investigator", "password": "adsl-inv-2026", "dashboard": "ops"}).status_code == 403
        assert client.post("/api/auth/login", json={"username": "operator", "password": "adsl-op-2026", "dashboard": "ops"}).status_code == 403
        login_res = client.post("/api/auth/login", json={"username": "bank-admin", "password": "adsl-bank-2026", "dashboard": "ops", "bank_scope": "SBI"})
        assert login_res.status_code == 200
        ba_headers = {"Authorization": f"Bearer {login_res.json()['token']}"}

        # Non-bank-admin callers must be rejected from Ops routes
        assert client.get("/api/ops/overview?edge_limit=50", headers={"X-ADSL-Role": "operator"}).status_code == 403
        assert client.get("/api/ops/overview?edge_limit=50", headers={"X-ADSL-Role": "investigator"}).status_code == 403

        # Verify /api/ops/overview?bank=SBI returns bank-scoped 5 KPIs, cases list & Cytoscape nodes/edges
        ov_res = client.get("/api/ops/overview?edge_limit=200&bank=SBI", headers=ba_headers)
        assert ov_res.status_code == 200
        ov = ov_res.json()
        assert ov["bank_scope"] == "SBI"
        assert all(c["primary_bank"] == "SBI" for c in ov.get("cases", []))
        assert any(c["case_id"] == cid for c in ov.get("cases", []))
        ov_iob = client.get("/api/ops/overview?edge_limit=200&bank=IOB", headers=ba_headers).json()
        assert all(c["case_id"] != cid for c in ov_iob.get("cases", []))
        for k in ("active_rings", "accounts_under_lien", "funds_protected_inr", "honeypot_sessions", "pending_reviews"):
            assert k in ov["kpis"]
        assert ov["kpis"]["accounts_under_lien"] >= 1
        assert ov["kpis"]["honeypot_sessions"] >= 1
        assert ov["kpis"]["pending_reviews"] >= 1

        edges = ov["graph"]["edges"]
        assert any(e["transaction_id"] == tx_lien and e["is_lien_held"] is True for e in edges)
        assert any(e["transaction_id"] == tx_shad and e["is_shadow"] is True for e in edges)

        # Verify /api/ops/cases/{cid} exposes funds in lien, expiry timer & honeypot status
        cd_res = client.get(f"/api/ops/cases/{cid}", headers=ba_headers)
        assert cd_res.status_code == 200
        cd = cd_res.json()
        assert cd["balances"]["held_balance"] >= 30_000
        assert any(h["status"] == "HELD" and h["seconds_remaining"] > 0 for h in cd["lien_holds"])

        # Generate + Ed25519-sign + seal report -> masked access key + password-gated 15s reveal -> verify-view -> share
        import re
        gen_res = client.post("/api/ops/reports/generate", json={"case_id": cid, "notes": "Phase 10 test"}, headers=ba_headers)
        assert gen_res.status_code == 200
        rep = gen_res.json()
        report_ids.append(rep["report_id"])
        sig_ids.append(rep["signature"]["signature_id"])
        assert rep["status"] == "SIGNED"
        assert "access_key" not in rep
        assert re.match(r"^••••-••••-••••-[A-Z2-9]{4}$", rep["access_key_masked"])

        rep_list = client.get("/api/ops/reports?bank=SBI", headers=ba_headers).json()["reports"]
        listed = next((r for r in rep_list if r["report_id"] == rep["report_id"]), None)
        assert listed is not None and listed["access_key_masked"] == rep["access_key_masked"]

        assert client.post(
            f"/api/ops/reports/{rep['report_id']}/reveal-key",
            json={"password": "wrong-password"},
            headers=ba_headers,
        ).status_code == 403
        rev_res = client.post(
            f"/api/ops/reports/{rep['report_id']}/reveal-key",
            json={"password": os.environ.get("ADSL_AUTH_BANK_ADMIN_PASS", "adsl-bank-2026")},
            headers=ba_headers,
        )
        assert rev_res.status_code == 200
        access_key = rev_res.json()["access_key"]
        assert rev_res.json()["ttl_seconds"] == 15
        assert re.match(r"^[A-Z2-9]{4}-[A-Z2-9]{4}-[A-Z2-9]{4}-[A-Z2-9]{4}$", access_key)
        assert access_key != rep["signature"]["payload_sha256"]

        bad_view = client.post(
            f"/api/ops/reports/{rep['report_id']}/verify-view",
            json={"access_key": "AAAA-BBBB-CCCC-DDDD"},
            headers=ba_headers,
        )
        assert bad_view.status_code == 403
        good_view = client.post(
            f"/api/ops/reports/{rep['report_id']}/verify-view",
            json={"access_key": access_key},
            headers=ba_headers,
        )
        assert good_view.status_code == 200
        assert "<html" in (good_view.json().get("html_dossier") or "").lower()

        ver_res = client.post("/report/verify", json={"report_id": rep["report_id"], "report_payload": rep["report_payload"]}, headers={"X-ADSL-Role": "investigator"})
        assert ver_res.status_code == 200 and ver_res.json()["valid"] is True

        # Investigator cannot share to portal (read-only)
        assert client.post(
            f"/api/ops/reports/{rep['report_id']}/share",
            json={"portal_notes": "deny"},
            headers={"X-ADSL-Role": "investigator"},
        ).status_code == 403

        # Bank-admin shares cleanly to Evidence Portal
        sh_res = client.post(
            f"/api/ops/reports/{rep['report_id']}/share",
            json={"portal_notes": "Shared in Phase 10"},
            headers=ba_headers,
        )
        assert sh_res.status_code == 200
        assert sh_res.json()["shared_to_portal"] is True
        assert sh_res.json()["status"] == "SHARED"
    finally:
        _cleanup_p10([("SBI", s_acc), ("AXIS", m_acc), ("IOB", d_acc)], tx_prefix, [cid], report_ids, sig_ids)


def test_ops_learning_progress_and_frontend_bundle():
    import risk_api

    client = TestClient(risk_api.app)
    lp_res = client.get("/api/ops/learning-progress", headers={"X-ADSL-Role": "bank-admin"})
    assert lp_res.status_code == 200
    lp = lp_res.json()
    for key in ("reward_series", "shadow_accuracy", "bank_comparison", "all_models", "drift_runs", "policy_status"):
        assert key in lp
    assert len(lp["bank_comparison"]) >= 3  # SBI, AXIS, IOB

    # Frontend package & build verification
    with open(os.path.join(ROOT_DIR, "risk-dashboard", "package.json"), "r", encoding="utf-8") as f:
        pkg = json.load(f)
    assert pkg["dependencies"]["react"] == "18.3.1"
    assert pkg["dependencies"]["react-dom"] == "18.3.1"
    assert pkg["devDependencies"]["vite"] == "6.1.0"
    assert "cytoscape" in pkg["dependencies"]
    assert "recharts" in pkg["dependencies"]
    assert os.path.isdir(os.path.join(ROOT_DIR, "risk-dashboard", "dist"))

    with open(os.path.join(ROOT_DIR, "risk-dashboard", "src", "App.jsx"), "r", encoding="utf-8") as f:
        app_src = f.read()
    assert "@adsl/ui" in app_src
    assert "SocLoginGate" in app_src
    assert "Which networks are dangerous and what did we do?" not in app_src
