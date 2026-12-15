"""
Phase 8 Verification Suite:
1. Hash-chained tamper-evident CENTRAL.audit_log (tampering any row breaks verification + DB trigger blocks mutation).
2. Every access, coordinator decision, safety lien/watch/honeypot action, analyst label, and report view logged cleanly.
3. Ed25519 signing & /report/verify across reports (payload + PDF bytes), model assessments,
   evidence bundles, and stored model-version SHA-256 hashes (any 1-byte tamper breaks verification).
4. RBAC role enforcement across operator, bank-admin, investigator (read-only), and top-authority (full audit view).
5. Evidence-request workflow (investigator asks -> bank-admin answers -> signed bundle + full audit trail).
"""

from __future__ import annotations

import base64
import json
import os
import sys
import uuid

import psycopg2
import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from adsl_core.audit import verify_audit_chain
from adsl_core.db import get_conn
from adsl_core.signing import tokenize_account
from coordinator_v2.bayesian_belief import GLOBAL_BELIEF_TRACKER
from coordinator_v2.orchestrator import PHASE5_COORDINATOR
from learning_review.review_service import enqueue_review_case, submit_reviewer_label
from safety_layer import CONTROL_SERVICE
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
                ) VALUES (%s, %s, %s, %s, 'SAVINGS', 'salaried', %s, 0, DATE '2024-06-01', 'Chennai')
                """,
                (acc_id, suffix, f"P8 {acc_id}", suffix, bal),
            )
            cur.execute("INSERT INTO account_behavior_profile (account_id, bank_name) VALUES (%s, %s)", (acc_id, bank))
        conn.commit()


def _cleanup_p8(banks_accs: list[tuple[str, str]], tx_prefix: str, case_ids: list[str] | None = None, sig_ids: list[str] | None = None):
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


def test_tampering_log_row_breaks_verification():
    import coordinator_api

    client = TestClient(coordinator_api.app)
    res_ok = client.get("/api/security/audit-logs/verify", headers={"X-ADSL-Role": "top-authority"})
    assert res_ok.status_code == 200
    assert res_ok.json()["valid"] is True
    assert res_ok.json()["append_only_trigger_active"] is True

    # Ensure at least one row exists and verify DB trigger prevents direct UPDATE
    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            cur.execute("SELECT audit_id, action, payload FROM audit_log ORDER BY audit_id DESC LIMIT 1")
            row = cur.fetchone()
            assert row is not None
            target_id, orig_action, orig_payload = int(row[0]), str(row[1]), dict(row[2] or {})

            with pytest.raises(psycopg2.Error):
                cur.execute("UPDATE audit_log SET action = 'TAMPERED' WHERE audit_id = %s", (target_id,))
        c_conn.rollback()

    # Simulate an out-of-band / privileged storage tamper (bypassing trigger momentarily)
    try:
        with get_conn("CENTRAL") as c_conn:
            with c_conn.cursor() as cur:
                cur.execute("ALTER TABLE audit_log DISABLE TRIGGER trg_prevent_audit_log_mutation")
                cur.execute(
                    "UPDATE audit_log SET payload = %s::jsonb WHERE audit_id = %s",
                    (json.dumps({**orig_payload, "tamper": "1-byte-change"}), target_id),
                )
                cur.execute("ALTER TABLE audit_log ENABLE TRIGGER trg_prevent_audit_log_mutation")
            c_conn.commit()

        res_bad = client.get("/api/security/audit-logs/verify", headers={"X-ADSL-Role": "top-authority"})
        assert res_bad.status_code == 200
        body_bad = res_bad.json()
        assert body_bad["valid"] is False
        assert f"audit_id={target_id}" in (body_bad["error"] or "")

        with get_conn("CENTRAL") as c_conn:
            ok_db, err_db = verify_audit_chain(c_conn)
            assert ok_db is False
            assert f"audit_id={target_id}" in (err_db or "")
    finally:
        # Restore exact original un-tampered payload so chain remains healthy for subsequent tests
        with get_conn("CENTRAL") as c_conn:
            with c_conn.cursor() as cur:
                cur.execute("ALTER TABLE audit_log DISABLE TRIGGER trg_prevent_audit_log_mutation")
                cur.execute(
                    "UPDATE audit_log SET action = %s, payload = %s::jsonb WHERE audit_id = %s",
                    (orig_action, json.dumps(orig_payload), target_id),
                )
                cur.execute("ALTER TABLE audit_log ENABLE TRIGGER trg_prevent_audit_log_mutation")
            c_conn.commit()
        res_restored = client.get("/api/security/audit-logs/verify", headers={"X-ADSL-Role": "top-authority"})
        assert res_restored.json()["valid"] is True


def test_rbac_roles_enforced_strictly():
    import coordinator_api

    client = TestClient(coordinator_api.app)

    # 1. Full audit-log view strictly reserved for top-authority
    for denied_role in ("operator", "bank-admin", "investigator", "unknown-role"):
        r1 = client.get("/api/security/audit-logs", headers={"X-ADSL-Role": denied_role, "X-ADSL-Actor": f"USER_{denied_role}"})
        assert r1.status_code == 403, f"Expected 403 for audit-logs with role={denied_role}, got {r1.status_code}"
        r2 = client.get("/api/security/audit-logs/verify", headers={"X-ADSL-Role": denied_role})
        assert r2.status_code == 403

    r_anon = client.get("/api/security/audit-logs")
    assert r_anon.status_code == 403

    # top-authority succeeds and returns valid chain + RBAC_ACCESS_DENIED records from above
    r_ta = client.get("/api/security/audit-logs", headers={"X-ADSL-Role": "top-authority", "X-ADSL-Actor": "CONSORTIUM_CHIEF"})
    assert r_ta.status_code == 200
    assert r_ta.json()["valid"] is True
    assert any(e["action"] == "RBAC_ACCESS_DENIED" for e in r_ta.json()["entries"])

    # 2. Investigator is strictly read-only on mutating routes (safety, review submission, signing)
    inv_headers = {"X-ADSL-Role": "investigator", "X-ADSL-Actor": "INV_READONLY"}
    assert client.post("/api/safety/withdraw", json={"bank": "SBI", "account_id": "X", "amount": 100}, headers=inv_headers).status_code == 403
    assert client.post("/api/safety/holds/SBI/TX1/release", json={"actor": "CONTROL_SERVICE", "reason": "x"}, headers=inv_headers).status_code == 403
    assert client.post("/api/review-learning/submit", json={"case_id": "CASE_X", "label": "GENUINE"}, headers=inv_headers).status_code == 403
    assert client.post("/api/security/report/sign", json={"report_id": "R1", "case_id": "C1", "report_payload": {}}, headers=inv_headers).status_code == 403
    assert client.post("/api/security/assessments/sign", json={"decision_id": "D1", "assessment_payload": {}}, headers=inv_headers).status_code == 403

    # Investigator IS allowed to read model hashes & public key
    assert client.get("/api/security/model-hashes", headers=inv_headers).status_code == 200
    assert client.get("/api/security/public-key", headers=inv_headers).status_code == 200

    # Operator CANNOT approve reports or answer bank-admin evidence requests
    op_headers = {"X-ADSL-Role": "operator", "X-ADSL-Actor": "OP_01"}
    assert client.post("/api/investigations/CASE_X/report/approve", json={"approved_by": "OP_01", "notes": "no"}, headers=op_headers).status_code == 403
    assert client.post("/api/security/evidence-requests/EVREQ_NONE/answer", json={"answer_notes": "no"}, headers=op_headers).status_code == 403


def test_ed25519_single_byte_tampering_breaks_verification():
    import coordinator_api

    client = TestClient(coordinator_api.app)
    uid = uuid.uuid4().hex[:8].upper()
    s_acc = f"SBI-P8SIG-{uid}"
    r_acc = f"AXIS-P8SIG-{uid}"
    tx_prefix = f"TXN_P8SIG_{uid}"
    tx_id = f"{tx_prefix}_1"
    cid = f"CASE_{tx_id}"
    _make_acc("SBI", s_acc, f"81{uid}", 250_000)
    _make_acc("AXIS", r_acc, f"82{uid}", 50_000)
    sig_ids: list[str] = []

    try:
        # 1. Coordinator decision creates & Ed25519-signs MODEL_ASSESSMENT + stores model_version_hashes
        ev = PHASE5_COORDINATOR.evaluate_transaction(
            transaction_id=tx_id,
            sender_bank="SBI",
            sender_account_id=s_acc,
            receiver_bank="AXIS",
            receiver_account_id=r_acc,
            amount=35_000,
            channel="IMPS",
            persist_decision=True,
        )
        assert "model_version_hashes" in ev
        assert "composite_sha256" in ev["model_version_hashes"]
        assert len(ev["model_version_hashes"]["bank_models"]) >= 1
        assess_sig = ev["assessment_signature"]
        sig_ids.append(assess_sig["signature_id"])

        assess_payload = {
            "decision_id": ev["decision_id"],
            "transaction_id": tx_id,
            "source_bank": "SBI",
            "destination_bank": "AXIS",
            "bank_prob": ev["bank_model"]["probability"],
            "graph_risk": ev["temporal_graph"]["graph_risk"],
            "meta_prob": ev["meta_learner"]["probability"],
            "policy_action": ev["policy_action"],
        }
        ver_a_ok = client.post(
            "/api/security/assessments/verify",
            json={"artifact_id": ev["decision_id"], "payload": assess_payload},
            headers={"X-ADSL-Role": "investigator"},
        )
        assert ver_a_ok.status_code == 200
        assert ver_a_ok.json()["valid"] is True

        # Tamper 1 byte in model assessment payload -> MUST fail!
        tampered_assess = dict(assess_payload)
        tampered_assess["policy_action"] = "HONEYPOT" if assess_payload["policy_action"] != "HONEYPOT" else "ALLOW"
        ver_a_bad = client.post(
            "/api/security/assessments/verify",
            json={"artifact_id": ev["decision_id"], "payload": tampered_assess},
            headers={"X-ADSL-Role": "investigator"},
        )
        assert ver_a_bad.status_code == 200
        assert ver_a_bad.json()["valid"] is False

        # 2. Signed draft PDF dossier via Phase 7 endpoint -> /report/verify
        pdf_res = client.post(
            "/api/agent/v2/dossier/pdf",
            json={
                "bank": "SBI",
                "account_id": s_acc,
                "counterpart_id": r_acc,
                "destination_bank": "AXIS",
                "amount": 35_000,
                "transaction_id": tx_id,
                "case_id": cid,
                "question": "Check safety and ring structure",
            },
            headers={"X-ADSL-Role": "investigator"},
        )
        assert pdf_res.status_code == 200
        pdf_bytes = pdf_res.content
        assert pdf_bytes.startswith(b"%PDF")
        rep_id = pdf_res.headers["X-Report-ID"]
        sig_ids.append(pdf_res.headers["X-Report-Signature-ID"])
        pdf_b64 = base64.b64encode(pdf_bytes).decode("ascii")

        # Verify PDF via literal /report/verify endpoint
        vr_ok = client.post(
            "/report/verify",
            json={"report_id": rep_id, "pdf_b64": pdf_b64},
            headers={"X-ADSL-Role": "investigator"},
        )
        assert vr_ok.status_code == 200
        assert vr_ok.json()["valid"] is True
        assert vr_ok.json()["pdf_sha256"]

        # Flip 1 byte in PDF bytes -> /report/verify MUST fail!
        bad_pdf_bytes = bytearray(pdf_bytes)
        bad_pdf_bytes[-10] ^= 0x01
        vr_bad_pdf = client.post(
            "/report/verify",
            json={"report_id": rep_id, "pdf_b64": base64.b64encode(bytes(bad_pdf_bytes)).decode("ascii")},
            headers={"X-ADSL-Role": "investigator"},
        )
        assert vr_bad_pdf.status_code == 200
        assert vr_bad_pdf.json()["valid"] is False

        # 3. Signed extended JSON report + model-version hash check -> /report/verify
        enqueue_review_case(
            transaction_id=tx_id,
            sender_account_id=s_acc,
            receiver_account_id=r_acc,
            source_bank="SBI",
            destination_bank="AXIS",
            amount=35_000,
            meta_prob=ev["meta_learner"]["probability"],
            conformal_label=ev["meta_learner"]["conformal_label"],
            policy_action=ev["policy_action"],
            predicted_role=ev["beliefs"]["sender"]["role"],
        )
        ext_res = client.get(f"/api/review-learning/cases/{cid}/report", headers={"X-ADSL-Role": "operator"})
        assert ext_res.status_code == 200
        ext_rep = ext_res.json()
        ext_rep_id = ext_rep["report_id"]
        sig_ids.append(ext_rep["signature"]["signature_id"])

        vr_ext_ok = client.post(
            "/report/verify",
            json={"report_id": ext_rep_id, "report_payload": ext_rep},
            headers={"X-ADSL-Role": "top-authority"},
        )
        assert vr_ext_ok.status_code == 200
        assert vr_ext_ok.json()["valid"] is True
        assert vr_ext_ok.json()["model_version_hashes"]["composite_sha256"]

        # Flip 1 byte in report payload OR signature -> /report/verify MUST fail!
        tampered_rep = dict(ext_rep)
        tampered_rep["status"] = "TAMPERED_APPROVED"
        vr_ext_bad_body = client.post(
            "/report/verify",
            json={"report_id": ext_rep_id, "report_payload": tampered_rep},
            headers={"X-ADSL-Role": "top-authority"},
        )
        assert vr_ext_bad_body.json()["valid"] is False

        orig_sig = ext_rep["signature"]["signature_b64"]
        tampered_sig = ("A" if orig_sig[0] != "A" else "B") + orig_sig[1:]
        vr_ext_bad_sig = client.post(
            "/report/verify",
            json={"report_id": ext_rep_id, "report_payload": ext_rep, "signature_b64": tampered_sig},
            headers={"X-ADSL-Role": "top-authority"},
        )
        assert vr_ext_bad_sig.json()["valid"] is False

        # Tamper stored model-version hash -> MUST fail!
        tampered_hashes = dict(ext_rep["signature"]["model_version_hashes"])
        tampered_hashes["composite_sha256"] = "0" * 64
        vr_bad_hash = client.post(
            "/report/verify",
            json={"report_id": ext_rep_id, "model_version_hashes": tampered_hashes},
            headers={"X-ADSL-Role": "top-authority"},
        )
        assert vr_bad_hash.json()["valid"] is False
    finally:
        _cleanup_p8([("SBI", s_acc), ("AXIS", r_acc)], tx_prefix, [cid], sig_ids)


def test_evidence_request_workflow_and_full_audit_coverage():
    import coordinator_api

    client = TestClient(coordinator_api.app)
    uid = uuid.uuid4().hex[:8].upper()
    s_acc = f"SBI-P8EV-{uid}"
    r_acc = f"AXIS-P8EV-{uid}"
    tx_prefix = f"TXN_P8EV_{uid}"
    tx_id = f"{tx_prefix}_1"
    cid = f"CASE_{tx_id}"
    _make_acc("SBI", s_acc, f"83{uid}", 200_000)
    _make_acc("AXIS", r_acc, f"84{uid}", 50_000)
    sig_ids: list[str] = []

    try:
        # Place a LIEN hold + refund + analyst review so every audit category fires
        pipe = UnifiedSubmissionPipeline(
            scoring_callback=lambda _p: DecisionOutcome(decision="LIEN", model_version="p8-lien-test")
        )
        pipe.submit_transaction(
            SubmitTransactionRequest(
                transaction_id=tx_id,
                sender_bank="SBI",
                sender_account_id=s_acc,
                receiver_bank="AXIS",
                receiver_account_id=r_acc,
                amount=25_000,
                channel="IMPS",
            )
        )
        CONTROL_SERVICE.refund_to_sender("SBI", tx_id, actor="CONTROL_SERVICE", reason="Phase 8 refund check")

        enqueue_review_case(
            transaction_id=tx_id,
            sender_account_id=s_acc,
            receiver_account_id=r_acc,
            source_bank="SBI",
            destination_bank="AXIS",
            amount=25_000,
            meta_prob=0.55,
            conformal_label="UNCERTAIN",
            policy_action="LIEN",
            predicted_role="unwitting",
        )
        submit_reviewer_label(case_id=cid, label="GENUINE", comment="Verified Phase 8", reviewer_id="ANALYST_P8", run_online_update=False)

        # Evidence-request workflow: investigator asks -> bank-admin (SBI) answers
        inv_hdr = {"X-ADSL-Role": "investigator", "X-ADSL-Actor": "INV_ALICE"}
        op_hdr = {"X-ADSL-Role": "operator", "X-ADSL-Actor": "OP_BOB"}
        axis_admin_hdr = {"X-ADSL-Role": "bank-admin", "X-ADSL-Actor": "ADMIN_AXIS", "X-ADSL-Bank": "AXIS"}
        sbi_admin_hdr = {"X-ADSL-Role": "bank-admin", "X-ADSL-Actor": "ADMIN_SBI", "X-ADSL-Bank": "SBI"}

        # Operator cannot ask as investigator
        assert client.post(
            "/api/security/evidence-requests",
            json={"case_id": cid, "target_bank": "SBI", "target_account_id": s_acc},
            headers=op_hdr,
        ).status_code == 403

        # Investigator asks
        ask_res = client.post(
            "/api/security/evidence-requests",
            json={
                "case_id": cid,
                "target_bank": "SBI",
                "target_account_id": s_acc,
                "evidence_type": "ACCOUNT_HISTORY_AND_HOLDS",
                "question_notes": "Provide bank-local hold history and last 15 transactions.",
            },
            headers=inv_hdr,
        )
        assert ask_res.status_code == 200
        req_id = ask_res.json()["request_id"]
        assert ask_res.json()["status"] == "PENDING"

        # Cross-bank admin (AXIS) cannot answer SBI's evidence request
        assert client.post(
            f"/api/security/evidence-requests/{req_id}/answer",
            json={"answer_notes": "Attempted cross-bank answer"},
            headers=axis_admin_hdr,
        ).status_code == 403

        # Investigator cannot answer their own request
        assert client.post(
            f"/api/security/evidence-requests/{req_id}/answer",
            json={"answer_notes": "Attempted investigator write"},
            headers=inv_hdr,
        ).status_code == 403

        # SBI bank-admin answers cleanly -> signed EVIDENCE_BUNDLE
        ans_res = client.post(
            f"/api/security/evidence-requests/{req_id}/answer",
            json={
                "answer_notes": "Confirmed SBI lien refunded and account history attached.",
                "status": "FULFILLED",
                "supplemental_facts": {"verified_kyc": "FULL_KYC"},
            },
            headers=sbi_admin_hdr,
        )
        assert ans_res.status_code == 200
        ans_body = ans_res.json()
        assert ans_body["status"] == "FULFILLED"
        bundle_id = ans_body["bundle_payload"]["bundle_id"]
        sig_ids.append(ans_body["signature"]["signature_id"])
        assert ans_body["bundle_payload"]["bank_evidence"]["lien_and_watch_holds"]

        # Verify signed EVIDENCE_BUNDLE & confirm 1-byte tamper breaks verification
        vb_ok = client.post(
            "/api/security/bundles/verify",
            json={"artifact_id": bundle_id, "payload": ans_body["bundle_payload"]},
            headers=inv_hdr,
        )
        assert vb_ok.json()["valid"] is True

        tampered_bundle = dict(ans_body["bundle_payload"])
        tampered_bundle["answer_notes"] = tampered_bundle["answer_notes"] + "!"
        vb_bad = client.post(
            "/api/security/bundles/verify",
            json={"artifact_id": bundle_id, "payload": tampered_bundle},
            headers=inv_hdr,
        )
        assert vb_bad.json()["valid"] is False

        # View via GET & check top-authority audit logs cover every required lifecycle action
        assert client.get(f"/api/security/evidence-requests/{req_id}", headers=inv_hdr).status_code == 200
        audit_res = client.get(
            "/api/security/audit-logs?limit=200",
            headers={"X-ADSL-Role": "top-authority", "X-ADSL-Actor": "TOP_AUTH_01"},
        )
        assert audit_res.status_code == 200
        ab = audit_res.json()
        assert ab["valid"] is True
        actions = {e["action"] for e in ab["entries"]}
        for expected_action in (
            "TX_HELD",
            "TX_REFUNDED_TO_SENDER",
            "CASE_REVIEW_GENUINE",
            "EVIDENCE_REQUEST_CREATED",
            "EVIDENCE_BUNDLE_SIGNED",
            "EVIDENCE_REQUEST_ANSWERED",
            "EVIDENCE_REQUEST_VIEWED",
            "EVIDENCE_BUNDLE_VERIFIED",
            "EVIDENCE_BUNDLE_VERIFICATION_FAILED",
            "RBAC_ACCESS_DENIED",
        ):
            assert expected_action in actions, f"Missing {expected_action} in audit log; got {sorted(actions)}"
    finally:
        _cleanup_p8([("SBI", s_acc), ("AXIS", r_acc)], tx_prefix, [cid], sig_ids)
