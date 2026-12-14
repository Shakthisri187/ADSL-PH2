"""
Phase 0 Baseline Tests:
- Unified adsl_core configuration & .env.example completeness
- Pinned backend/requirements.txt and pinned React 18.3.1 / Vite 6.1.0 across all 3 frontends
- Isolated PostgreSQL test database readiness & rollback isolation
- FastAPI /health and X-Request-ID instrumentation across all 3 services (8000, 8001, 8002)
"""

from __future__ import annotations

import json
import os
import sys
from fastapi.testclient import TestClient

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ROOT_DIR = os.path.abspath(os.path.join(BACKEND_DIR, ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from adsl_core.config import get_settings
from adsl_core.errors import ValidationError


def test_env_example_and_pinned_requirements():
    env_example = os.path.join(BACKEND_DIR, ".env.example")
    with open(env_example, "r", encoding="utf-8") as f:
        env_text = f.read()
    for required_key in (
        "POSTGRES_HOST",
        "POSTGRES_PORT",
        "POSTGRES_USER",
        "POSTGRES_PASSWORD",
        "SBI_DATABASE_URL",
        "AXIS_DATABASE_URL",
        "IOB_DATABASE_URL",
        "ADSL_TEST_DB",
        "ADSL_TOKEN_SECRET",
        "ADSL_LLM_PROVIDER",
        "OLLAMA_BASE_URL",
        "GEMINI_API_KEY",
    ):
        assert required_key in env_text, f"Missing {required_key} in .env.example"

    req_path = os.path.join(BACKEND_DIR, "requirements.txt")
    with open(req_path, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("#")]
    assert len(lines) >= 15
    for ln in lines:
        assert "==" in ln, f"Requirement not pinned with ==: {ln}"

    settings = get_settings()
    assert settings.postgres_port == 5432


def test_all_three_frontends_pinned_react_18_vite_6():
    for app_dir in ("frontend", "risk-dashboard", "coordinator-dashboard"):
        pkg_path = os.path.join(ROOT_DIR, app_dir, "package.json")
        with open(pkg_path, "r", encoding="utf-8") as f:
            pkg = json.load(f)
        deps = pkg.get("dependencies", {})
        dev_deps = pkg.get("devDependencies", {})
        assert deps.get("react") == "18.3.1", f"{app_dir} react={deps.get('react')}"
        assert deps.get("react-dom") == "18.3.1", f"{app_dir} react-dom={deps.get('react-dom')}"
        assert dev_deps.get("vite") == "6.1.0", f"{app_dir} vite={dev_deps.get('vite')}"


def test_isolated_test_database_schema_and_rollback(test_pg_conn):
    with test_pg_conn.cursor() as cur:
        cur.execute("SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'")
        tables = {r[0] for r in cur.fetchall()}
        assert {"accounts", "transactions", "ledger_entries", "ground_truth", "audit_log"}.issubset(tables)

        cur.execute(
            """
            INSERT INTO customers (customer_id, full_name, occupation, city, persona)
            VALUES ('CUST_TEST_ROLLBACK', 'Rollback Test', 'Student', 'Chennai', 'student')
            """
        )
        cur.execute("SELECT full_name FROM customers WHERE customer_id = 'CUST_TEST_ROLLBACK'")
        assert cur.fetchone()[0] == "Rollback Test"


def test_all_services_health_and_request_id():
    import main
    import risk_api
    import coordinator_api

    checks = [
        (main.app, "adsl-simulator-api", 8000),
        (risk_api.app, "adsl-bank-risk-api", 8001),
        (coordinator_api.app, "adsl-coordinator-api", 8002),
    ]
    for app, expected_name, expected_port in checks:
        client = TestClient(app)
        resp = client.get("/health", headers={"X-Request-ID": "req_phase0_check"})
        assert resp.status_code == 200
        assert resp.headers.get("X-Request-ID") == "req_phase0_check"
        body = resp.json()
        assert body["status"] == "ok"
        assert body["service"] == expected_name
        assert body["port"] == expected_port
        assert body["databases"] == {"SBI": "ok", "AXIS": "ok", "IOB": "ok", "CENTRAL": "ok"}

    err = ValidationError("bad input", details={"field": "amount"})
    assert err.status_code == 400 and err.code == "VALIDATION_ERROR"
