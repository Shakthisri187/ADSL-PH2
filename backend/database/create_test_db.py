"""
Creates/initializes an isolated PostgreSQL test database (default: adsl_test_db)
and applies baseline bank & central Phase 1 SQL schemas without touching live databases.
"""

from __future__ import annotations

import os
import sys
import psycopg2

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from adsl_core.config import get_settings


def ensure_test_database(db_name: str | None = None) -> str:
    settings = get_settings()
    target_db = db_name or os.environ.get("ADSL_TEST_DB", "adsl_test_db")

    admin_conn = psycopg2.connect(
        host=settings.postgres_host,
        port=settings.postgres_port,
        user=settings.postgres_user,
        password=settings.postgres_password,
        dbname="postgres",
    )
    admin_conn.autocommit = True
    try:
        with admin_conn.cursor() as cur:
            cur.execute("SELECT 1 FROM pg_database WHERE datname = %s", (target_db,))
            if cur.fetchone() is None:
                cur.execute(f'CREATE DATABASE "{target_db}"')
    finally:
        admin_conn.close()

    test_conn = psycopg2.connect(
        host=settings.postgres_host,
        port=settings.postgres_port,
        user=settings.postgres_user,
        password=settings.postgres_password,
        dbname=target_db,
    )
    try:
        base_schema = os.path.join(BACKEND_DIR, "database", "schema.sql")
        bank_dir = os.path.join(BACKEND_DIR, "migrations", "bank")
        bank_migs = [os.path.join(bank_dir, f) for f in sorted(os.listdir(bank_dir)) if f.endswith(".sql")]
        central_dir = os.path.join(BACKEND_DIR, "migrations", "central")
        central_migs = [os.path.join(central_dir, f) for f in sorted(os.listdir(central_dir)) if f.endswith(".sql")]
        with test_conn.cursor() as cur:
            for sql_file in [base_schema] + bank_migs + central_migs:
                with open(sql_file, "r", encoding="utf-8") as f:
                    cur.execute(f.read())
        test_conn.commit()
    except Exception:
        test_conn.rollback()
        raise
    finally:
        test_conn.close()

    return target_db


if __name__ == "__main__":
    name = ensure_test_database()
    print(f"Test database ready: {name}")
