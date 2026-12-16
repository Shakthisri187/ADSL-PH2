"""
Phase 9 Verification Suite:
1. Backend live telemetry snapshot (/api/simulator/v2/dashboard), sample accounts, & right-drawer detail endpoint.
2. Live SSE (/api/simulator/v2/stream?once=true) and WebSocket (/api/simulator/v2/ws) streaming.
3. Shared @adsl/ui package structure, strict SOC tokens (green/amber/red + Inter + JetBrains Mono),
   and alias wiring across all 3 frontend Vite configs + refactored Dashboard 1 components.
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
from simulator.submission_pipeline import GLOBAL_SUBMISSION_PIPELINE, SubmitTransactionRequest


def _make_acc(bank: str, acc_id: str, suffix: str, bal: int = 180_000):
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
                (acc_id, suffix, f"P9 {acc_id}", suffix, bal),
            )
            cur.execute("INSERT INTO account_behavior_profile (account_id, bank_name) VALUES (%s, %s)", (acc_id, bank))
        conn.commit()


def _cleanup_p9(banks_accs: list[tuple[str, str]], tx_prefix: str):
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
            cur.execute("DELETE FROM coordinator_policy_experiences WHERE transaction_id LIKE %s", (f"{tx_prefix}%",))
            cur.execute("DELETE FROM coordinator_v2_decisions WHERE transaction_id LIKE %s", (f"{tx_prefix}%",))
            cur.execute("DELETE FROM cross_bank_edges WHERE transaction_id LIKE %s", (f"{tx_prefix}%",))
            if toks:
                cur.execute("DELETE FROM account_bayesian_beliefs WHERE account_token = ANY(%s)", (toks,))
        c_conn.commit()
    for t in toks:
        GLOBAL_BELIEF_TRACKER._cache.pop(t, None)


def test_dashboard_snapshot_and_drawer_detail():
    import main

    client = TestClient(main.app)
    uid = uuid.uuid4().hex[:8].upper()
    s_acc = f"SBI-P9-{uid}-S"
    r_acc = f"AXIS-P9-{uid}-R"
    tx_prefix = f"TXN_P9_{uid}"
    tx_id = f"{tx_prefix}_1"
    _make_acc("SBI", s_acc, f"91{uid}", 200_000)
    _make_acc("AXIS", r_acc, f"92{uid}", 50_000)

    try:
        GLOBAL_SUBMISSION_PIPELINE.submit_transaction(
            SubmitTransactionRequest(
                transaction_id=tx_id,
                sender_bank="SBI",
                sender_account_id=s_acc,
                receiver_bank="AXIS",
                receiver_account_id=r_acc,
                amount=18_500,
                channel="IMPS",
            )
        )

        # 0. Simulator login gate (operator allowed, investigator rejected)
        bad_login = client.post("/api/auth/login", json={"username": "investigator", "password": os.environ.get("ADSL_INVESTIGATOR_PASSWORD", "adsl-inv-2026"), "dashboard": "simulator"})
        assert bad_login.status_code == 403
        op_login = client.post("/api/auth/login", json={"username": "operator", "password": os.environ.get("ADSL_OPERATOR_PASSWORD", "adsl-op-2026"), "dashboard": "simulator"})
        assert op_login.status_code == 200
        op_hdrs = {"Authorization": f"Bearer {op_login.json()['token']}"}

        # 1. Dashboard KPIs & feed
        dash_res = client.get("/api/simulator/v2/dashboard?limit=20", headers=op_hdrs)
        assert dash_res.status_code == 200
        dash = dash_res.json()
        for key in ("txns_per_sec", "pct_allowed", "pct_held", "avg_latency_ms", "funds_in_lien_inr", "active_holds_count"):
            assert key in dash["kpis"]
        assert any(row["transaction_id"] == tx_id for row in dash["feed"])

        # 2. Right-drawer detail: top 3 signals, belief/confidence badge & baselines
        det_res = client.get(f"/api/simulator/v2/transactions/{tx_id}/detail", headers={"X-ADSL-Role": "operator"})
        assert det_res.status_code == 200
        det = det_res.json()
        assert len(det["top_3_signals"]) == 3
        assert "sender_belief" in det["belief_badge"]
        assert "sender_confidence" in det["belief_badge"]
        assert det["sender_baseline"]["found"] is True
        assert det["sender_baseline"]["bank"] == "SBI"
        assert det["receiver_baseline"]["found"] is True
        assert det["receiver_baseline"]["bank"] == "AXIS"

        # 3. Sample accounts per bank
        samp = client.get("/api/simulator/v2/accounts/sample?limit_per_bank=3")
        assert samp.status_code == 200
        for b in ("SBI", "AXIS", "IOB"):
            assert len(samp.json()[b]) >= 1
    finally:
        _cleanup_p9([("SBI", s_acc), ("AXIS", r_acc)], tx_prefix)


def test_live_sse_and_websocket_streams():
    import main

    client = TestClient(main.app)

    # SSE single-frame verification
    sse_res = client.get("/api/simulator/v2/stream?once=true&limit=10")
    assert sse_res.status_code == 200
    assert "event: snapshot" in sse_res.text
    data_line = [ln for ln in sse_res.text.splitlines() if ln.startswith("data: ")][0]
    payload = json.loads(data_line[len("data: "):])
    assert "kpis" in payload and "feed" in payload

    # WebSocket live frame verification
    with client.websocket_connect("/api/simulator/v2/ws") as ws:
        msg = ws.receive_json()
        assert "kpis" in msg and "feed" in msg
        ws.send_text("close")


def test_shared_ui_package_and_three_app_wiring():
    ui_dir = os.path.join(ROOT_DIR, "packages", "adsl-ui", "src")
    for rel in (
        "tokens.css",
        "index.js",
        "components/SocShell.jsx",
        "components/KpiStrip.jsx",
        "components/SideDrawer.jsx",
        "components/ActionChip.jsx",
        "components/RiskGaugeBar.jsx",
        "components/BeliefBadge.jsx",
        "components/StatePanel.jsx",
    ):
        assert os.path.isfile(os.path.join(ui_dir, rel)), f"Missing shared UI file: {rel}"

    with open(os.path.join(ui_dir, "tokens.css"), "r", encoding="utf-8") as f:
        tokens = f.read()
    assert "--soc-green: #10b981;" in tokens
    assert "--soc-amber: #f59e0b;" in tokens
    assert "--soc-red: #ef4444;" in tokens
    assert "JetBrains Mono" in tokens
    assert "Inter" in tokens

    for app_dir in ("frontend", "risk-dashboard", "coordinator-dashboard"):
        vcfg = os.path.join(ROOT_DIR, app_dir, "vite.config.js")
        with open(vcfg, "r", encoding="utf-8") as f:
            txt = f.read()
        assert "@adsl/ui" in txt, f"@adsl/ui alias missing in {app_dir}/vite.config.js"
        assert os.path.isdir(os.path.join(ROOT_DIR, app_dir, "dist")), f"Missing Vite dist build in {app_dir}"

    with open(os.path.join(ROOT_DIR, "frontend", "src", "App.jsx"), "r", encoding="utf-8") as f:
        app_txt = f.read()
    assert "@adsl/ui" in app_txt
    assert "SocLoginGate" not in app_txt
    assert "What is happening?" not in app_txt
