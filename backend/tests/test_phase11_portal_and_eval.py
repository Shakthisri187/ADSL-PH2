"""
Phase 11 Verification Suite — Evidence Portal & Complete Evaluation Harness:
1. /api/portal/cases + /api/portal/cases/{case_id}/dossier + /api/portal/notifications with live Ed25519 signature verification,
   evidence-request ask -> answer cycle, bundle signature verification, and strict investigator read-only enforcement.
2. Refactored coordinator-dashboard uses @adsl/ui, React 18.3.1, Vite 6.1.0, and builds cleanly.
3. Evaluation harness outputs (evaluation_summary.json, 4 CSV/LaTeX tables, 4 PNG figures, adsl_evaluation_harness.ipynb)
   and validates key comparative findings across ablations, BLOCK-FIRST vs WATCH/SHADOW, held-out arms race, and Elliptic benchmark.
"""

from __future__ import annotations

import json
import os
import sys
import uuid

import nbformat as nbf
from fastapi.testclient import TestClient

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ROOT_DIR = os.path.abspath(os.path.join(BACKEND_DIR, ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from adsl_core.db import get_conn
from adsl_core.signing import tokenize_account
from coordinator_v2.bayesian_belief import GLOBAL_BELIEF_TRACKER
from learning_review.review_service import enqueue_review_case
from simulator.submission_pipeline import DecisionOutcome, SubmitTransactionRequest, UnifiedSubmissionPipeline


def _make_acc(bank: str, acc_id: str, suffix: str, bal: int = 240_000):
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
                (acc_id, suffix, f"P11 {acc_id}", suffix, bal),
            )
            cur.execute("INSERT INTO account_behavior_profile (account_id, bank_name) VALUES (%s, %s)", (acc_id, bank))
        conn.commit()


def _cleanup_p11(banks_accs: list[tuple[str, str]], tx_prefix: str, case_ids: list[str], report_ids: list[str], sig_ids: list[str]):
    toks = [tokenize_account(b, a) for b, a in banks_accs]
    for b, a in banks_accs:
        with get_conn(b) as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM ledger_entries WHERE transaction_id LIKE %s", (f"{tx_prefix}%",))
                cur.execute("DELETE FROM honeypot_sessions WHERE transaction_id LIKE %s OR account_id = %s", (f"{tx_prefix}%", a))
                cur.execute("DELETE FROM lien_holds WHERE transaction_id LIKE %s OR account_id = %s", (f"{tx_prefix}%", a))
                cur.execute("DELETE FROM transactions WHERE transaction_id LIKE %s OR sender_account_id = %s OR receiver_account_id = %s", (f"{tx_prefix}%", a, a))
                cur.execute("DELETE FROM accounts WHERE account_id = %s", (a,))
            conn.commit()
    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            if case_ids:
                cur.execute("DELETE FROM evidence_requests WHERE case_id = ANY(%s)", (case_ids,))
                cur.execute("DELETE FROM reports WHERE case_id = ANY(%s)", (case_ids,))
                cur.execute("DELETE FROM review_case_memory WHERE case_id = ANY(%s)", (case_ids,))
                cur.execute("DELETE FROM reviews WHERE case_id = ANY(%s)", (case_ids,))
                cur.execute("DELETE FROM cases WHERE case_id = ANY(%s)", (case_ids,))
            if sig_ids:
                cur.execute("DELETE FROM signed_artifacts WHERE signature_id = ANY(%s)", (sig_ids,))
            cur.execute("DELETE FROM online_replay_buffer WHERE transaction_id LIKE %s", (f"{tx_prefix}%",))
            cur.execute("DELETE FROM coordinator_policy_experiences WHERE transaction_id LIKE %s", (f"{tx_prefix}%",))
            cur.execute("DELETE FROM coordinator_v2_decisions WHERE transaction_id LIKE %s", (f"{tx_prefix}%",))
            cur.execute("DELETE FROM cross_bank_edges WHERE transaction_id LIKE %s", (f"{tx_prefix}%",))
            if toks:
                cur.execute("DELETE FROM account_bayesian_beliefs WHERE account_token = ANY(%s)", (toks,))
        c_conn.commit()
    for t in toks:
        GLOBAL_BELIEF_TRACKER._cache.pop(t, None)


def test_evidence_portal_dossier_requests_and_rbac():
    import risk_api

    client = TestClient(risk_api.app)
    uid = uuid.uuid4().hex[:8].upper()
    s_acc = f"SBI-P11-{uid}-S"
    r_acc = f"AXIS-P11-{uid}-R"
    tx_prefix = f"TXN_P11_{uid}"
    tx_id = f"{tx_prefix}_01"
    cid = f"CASE_{tx_id}"
    report_ids: list[str] = []
    sig_ids: list[str] = []

    try:
        _make_acc("SBI", s_acc, f"91{uid[:8]}")
        _make_acc("AXIS", r_acc, f"92{uid[:8]}")

        pipe = UnifiedSubmissionPipeline(
            scoring_callback=lambda _p: DecisionOutcome(
                decision="LIEN",
                policy_action="LIEN",
                final_risk_score=74.0,
                meta_prob=0.74,
                conformal_label="UNCERTAIN",
                predicted_role="unwitting",
                reason="Phase 11 Evidence Portal test lien",
            )
        )
        pipe.submit_transaction(
            SubmitTransactionRequest(
                transaction_id=tx_id,
                sender_account_id=s_acc,
                sender_bank="SBI",
                receiver_account_id=r_acc,
                receiver_bank="AXIS",
                amount=36_000,
                channel="IMPS",
                device_ip="Mobile:10.11.0.1",
                location="Chennai",
                simulation_source="MANUAL",
            )
        )
        enqueued = enqueue_review_case(
            transaction_id=tx_id,
            sender_account_id=s_acc,
            receiver_account_id=r_acc,
            source_bank="SBI",
            destination_bank="AXIS",
            amount=36_000,
            meta_prob=0.74,
            conformal_label="UNCERTAIN",
            policy_action="LIEN",
            predicted_role="unwitting",
        )
        cid = str(enqueued.get("case_id") or cid)

        # Strict role-based login gates: bank-admin allowed ONLY on ops; investigator allowed ONLY on portal
        assert client.post("/api/auth/login", json={"username": "bank-admin", "password": "adsl-bank-2026", "dashboard": "portal"}).status_code == 403
        assert client.post("/api/auth/login", json={"username": "operator", "password": "adsl-op-2026", "dashboard": "portal"}).status_code == 403
        ba_login = client.post("/api/auth/login", json={"username": "bank-admin", "password": "adsl-bank-2026", "dashboard": "ops", "bank_scope": "AXIS"})
        inv_login = client.post("/api/auth/login", json={"username": "investigator", "password": "adsl-inv-2026", "dashboard": "portal"})
        assert ba_login.status_code == 200 and inv_login.status_code == 200

        ba_hdr = {"Authorization": f"Bearer {ba_login.json()['token']}"}
        inv_hdr = {"Authorization": f"Bearer {inv_login.json()['token']}"}
        axis_admin_hdr = {"X-ADSL-Role": "bank-admin", "X-ADSL-Actor": f"AXIS_ADMIN_{uid}"}

        # Bank-admin and operator blocked from /api/portal/*
        assert client.get("/api/portal/cases", headers=ba_hdr).status_code == 403
        assert client.get("/api/portal/cases", headers={"X-ADSL-Role": "operator"}).status_code == 403

        # Generate + Sign + Seal report -> reveal random access key via admin password -> Share to Evidence Portal
        import re
        gen = client.post("/api/ops/reports/generate", json={"case_id": cid, "notes": "P11 portal share"}, headers=ba_hdr)
        assert gen.status_code == 200
        rep = gen.json()
        report_ids.append(rep["report_id"])
        sig_ids.append(rep["signature"]["signature_id"])
        assert "access_key" not in rep
        assert re.match(r"^••••-••••-••••-[A-Z2-9]{4}$", rep["access_key_masked"])

        rev = client.post(
            f"/api/ops/reports/{rep['report_id']}/reveal-key",
            json={"password": os.environ.get("ADSL_AUTH_BANK_ADMIN_PASS", "adsl-bank-2026")},
            headers=ba_hdr,
        )
        assert rev.status_code == 200
        access_key = rev.json()["access_key"]
        assert re.match(r"^[A-Z2-9]{4}-[A-Z2-9]{4}-[A-Z2-9]{4}-[A-Z2-9]{4}$", access_key)
        assert access_key != rep["signature"]["payload_sha256"]

        sh = client.post(f"/api/ops/reports/{rep['report_id']}/share", json={"portal_notes": "Shared to Evidence Portal"}, headers=ba_hdr)
        assert sh.status_code == 200
        assert sh.json()["shared_to_portal"] is True
        assert "access_key" not in sh.json()

        # Investigator lists shared portal cases
        lst = client.get("/api/portal/cases?shared_only=true", headers=inv_hdr)
        assert lst.status_code == 200
        body = lst.json()
        assert body["kpis"]["shared_dossiers"] >= 1
        assert body["kpis"]["verified_signatures"] >= 1
        assert any(c["case_id"] == cid for c in body["cases"])

        # Investigator reads dossier -> report MUST be LOCKED & unverified (no plaintext payload or access key leaked)
        dos = client.get(f"/api/portal/cases/{cid}/dossier", headers=inv_hdr)
        assert dos.status_code == 200
        djson = dos.json()
        assert djson["case"]["case_id"] == cid
        assert len(djson["reports"]) == 1
        rep_meta = djson["reports"][0]
        assert rep_meta["locked"] is True
        assert rep_meta["unlocked"] is False
        assert rep_meta["access_key_masked"] == rep["access_key_masked"]
        assert rep_meta["signature_verification"] is None
        assert "report_payload" not in rep_meta
        assert "payload_sha256" not in rep_meta
        assert any(ev["transaction_id"] == tx_id for ev in djson["timeline"])

        # Wrong access key or missing key is rejected with 403 everywhere
        assert client.post(
            f"/api/portal/reports/{rep['report_id']}/verify-unlock",
            json={"access_key": "AAAA-BBBB-CCCC-DDDD"},
            headers=inv_hdr,
        ).status_code == 403
        assert client.get(f"/api/portal/reports/{rep['report_id']}/pdf", headers=inv_hdr).status_code == 403
        assert client.get(
            f"/api/portal/reports/{rep['report_id']}/pdf",
            headers={**inv_hdr, "X-Report-Access-Key": "BAD-KEY"},
        ).status_code == 403

        # Investigator manually enters random access key -> decrypts + verifies Ed25519 + returns editorial HTML & PDF
        unl = client.post(
            f"/api/portal/reports/{rep['report_id']}/verify-unlock",
            json={"access_key": access_key},
            headers=inv_hdr,
        )
        assert unl.status_code == 200
        ujson = unl.json()
        assert ujson["unlocked"] is True
        assert ujson["signature_verification"]["valid"] is True
        html_doc = ujson["html_dossier"]
        assert "Case dossier" in html_doc
        assert "Where the money came from and where it went" in html_doc
        assert "Recent payments" in html_doc
        for forbidden in ("XGBoost", "GATv2", "TGN", "PPO", "policy_action"):
            assert forbidden not in html_doc

        pdf_res = client.get(
            f"/api/portal/reports/{rep['report_id']}/pdf",
            headers={**inv_hdr, "X-Report-Access-Key": access_key},
        )
        assert pdf_res.status_code == 200
        assert pdf_res.content.startswith(b"%PDF-")

        # Investigator fills, modifies comments, and resends decision back to Ops Admin using the SAME random access key
        assert client.post(
            f"/api/portal/reports/{rep['report_id']}/submit-decision",
            json={"access_key": "AAAA-BBBB-CCCC-DDDD", "choice": "CONFIRMED_MULE", "reason": "bad key"},
            headers=inv_hdr,
        ).status_code == 403
        sub1 = client.post(
            f"/api/portal/reports/{rep['report_id']}/submit-decision",
            json={
                "access_key": access_key,
                "choice": "NEEDS_MORE_EVIDENCE",
                "reason": "Initial note awaiting branch KYC.",
                "reviewed_by": "INVESTIGATOR_01",
                "signature_ref": "INV-SIG-01",
            },
            headers=inv_hdr,
        )
        assert sub1.status_code == 200 and sub1.json()["investigator_decision"]["edit_count"] == 1

        sub2 = client.post(
            f"/api/portal/reports/{rep['report_id']}/submit-decision",
            json={
                "access_key": access_key,
                "choice": "CONFIRMED_MULE",
                "reason": "Updated comments: cross-bank rapid forwarding confirmed.",
                "reviewed_by": "INVESTIGATOR_01",
                "signature_ref": "INV-SIG-01",
            },
            headers=inv_hdr,
        )
        assert sub2.status_code == 200
        sjson = sub2.json()
        assert sjson["decision_submitted"] is True
        assert sjson["status"] == "INVESTIGATOR_SUBMITTED"
        assert sjson["investigator_decision"]["edit_count"] == 2
        assert "Updated comments: cross-bank rapid forwarding confirmed." in sjson["html_dossier"]

        ops_back = client.post(
            f"/api/ops/reports/{rep['report_id']}/verify-view",
            json={"access_key": access_key},
            headers=ba_hdr,
        )
        assert ops_back.status_code == 200
        ob = ops_back.json()
        assert ob["investigator_decision"]["choice"] == "CONFIRMED_MULE"
        assert ob["investigator_decision"]["edit_count"] == 2
        assert "Updated comments: cross-bank rapid forwarding confirmed." in ob["html_dossier"]

        # Investigator asks bank-admin for more evidence -> bank-admin fulfills -> signed bundle verified in dossier
        ask = client.post(
            "/api/security/evidence-requests",
            json={
                "case_id": cid,
                "target_bank": "AXIS",
                "target_account_id": r_acc,
                "evidence_type": "ACCOUNT_HISTORY_AND_HOLDS",
                "question_notes": "Confirm recipient bank KYC tier and hold ledger.",
            },
            headers=inv_hdr,
        )
        assert ask.status_code == 200
        req_id = ask.json()["request_id"]

        ans = client.post(
            f"/api/security/evidence-requests/{req_id}/answer",
            json={"answer_notes": "KYC verified; shadow/lien hold confirmed.", "status": "FULFILLED"},
            headers=axis_admin_hdr,
        )
        assert ans.status_code == 200
        sig_ids.append(ans.json()["signature"]["signature_id"])

        dos2 = client.get(f"/api/portal/cases/{cid}/dossier", headers=inv_hdr)
        assert dos2.status_code == 200
        reqs = dos2.json()["evidence_requests"]
        fulfilled = [r for r in reqs if r["request_id"] == req_id]
        assert fulfilled and fulfilled[0]["status"] == "FULFILLED"
        assert fulfilled[0]["bundle_verification"]["valid"] is True

        # Notifications stream records unlock, share & evidence request updates
        notif = client.get("/api/portal/notifications?limit=30", headers=inv_hdr)
        assert notif.status_code == 200
        actions = {n["action"] for n in notif.json()["notifications"]}
        assert "REPORT_SHARED_TO_PORTAL" in actions
        assert "EVIDENCE_REQUEST_ANSWERED" in actions

        # Investigator strictly read-only on Ops mutations & bank-admin answer endpoint
        assert client.post("/api/ops/reports/generate", json={"case_id": cid}, headers=inv_hdr).status_code == 403
        assert client.post(f"/api/security/evidence-requests/{req_id}/answer", json={"answer_notes": "bad"}, headers=inv_hdr).status_code == 403
    finally:
        _cleanup_p11([("SBI", s_acc), ("AXIS", r_acc)], tx_prefix, [cid], report_ids, sig_ids)


def test_evidence_portal_frontend_bundle_and_versions():
    portal_dir = os.path.join(ROOT_DIR, "coordinator-dashboard")
    with open(os.path.join(portal_dir, "package.json"), "r", encoding="utf-8") as f:
        pkg = json.load(f)
    assert pkg["dependencies"]["react"] == "18.3.1"
    assert pkg["dependencies"]["react-dom"] == "18.3.1"
    assert pkg["devDependencies"]["vite"] == "6.1.0"
    assert os.path.isdir(os.path.join(portal_dir, "dist"))

    with open(os.path.join(portal_dir, "src", "App.jsx"), "r", encoding="utf-8") as f:
        app_src = f.read()
    assert "@adsl/ui" in app_src
    assert "SocLoginGate" in app_src
    assert "What do we know and what else is needed?" not in app_src

    with open(os.path.join(portal_dir, "src", "components", "DossierViewer.jsx"), "r", encoding="utf-8") as f:
        d_src = f.read()
    assert "Verify & Open Report" in d_src
    assert "Investigator Decision Box" in d_src


def test_evaluation_harness_outputs_and_notebook():
    eval_root = os.path.join(ROOT_DIR, "paper", "results", "phase11_eval")
    summary_path = os.path.join(eval_root, "evaluation_summary.json")
    assert os.path.isfile(summary_path)

    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    assert len(summary["seeds"]) == 3
    abl = {r["variant"]: r for r in summary["ablation_suite"]}
    for expected in ("Full_ADSL", "No_Graph_Model", "No_Per_Bank_Models", "No_Feedback", "No_RL_Policy", "baseline-rules"):
        assert expected in abl

    # Scientific findings must hold: Full ADSL outperforms rule baseline & every ablation
    assert abl["Full_ADSL"]["pr_auc"] > abl["baseline-rules"]["pr_auc"]
    assert abl["Full_ADSL"]["pr_auc"] > abl["No_Graph_Model"]["pr_auc"]
    assert abl["Full_ADSL"]["pr_auc"] > abl["No_Per_Bank_Models"]["pr_auc"]
    assert abl["Full_ADSL"]["pr_auc"] > abl["No_Feedback"]["pr_auc"]
    assert abl["Full_ADSL"]["mule_ring_recall"] > abl["No_RL_Policy"]["mule_ring_recall"]

    pol = {r["policy"]: r for r in summary["block_vs_shadow"]}
    assert pol["ADSL_WATCH_SHADOW"]["ring_recall_pct"] > pol["BLOCK-FIRST"]["ring_recall_pct"]
    assert pol["ADSL_WATCH_SHADOW"]["money_exposed_pct"] < pol["BLOCK-FIRST"]["money_exposed_pct"]
    assert pol["ADSL_WATCH_SHADOW"]["genuine_user_friction_pct"] < pol["BLOCK-FIRST"]["genuine_user_friction_pct"]

    arms = {(r["model"], r["split"]): r for r in summary["heldout_arms_race"]}
    assert arms[("Full_ADSL", "heldout_attacker")]["pr_auc"] > arms[("baseline-rules", "heldout_attacker")]["pr_auc"]

    assert len(summary["public_elliptic_benchmark"]) >= 4

    for stem in ("table1_ablation_suite", "table2_block_vs_shadow_policy", "table3_heldout_arms_race", "table4_public_elliptic_benchmark"):
        assert os.path.isfile(os.path.join(eval_root, "tables", f"{stem}.csv"))
        assert os.path.isfile(os.path.join(eval_root, "tables", f"{stem}.tex"))

    for fig_name in (
        "fig1_ablation_pr_recall.png",
        "fig2_block_vs_shadow_tradeoff.png",
        "fig3_arms_race_generalization.png",
        "fig4_latency_and_public_benchmark.png",
    ):
        fpath = os.path.join(eval_root, "figures", fig_name)
        assert os.path.isfile(fpath) and os.path.getsize(fpath) > 10_000

    nb = nbf.read(os.path.join(ROOT_DIR, "paper", "eval_harness", "adsl_evaluation_harness.ipynb"), as_version=4)
    assert len(nb.cells) >= 10
