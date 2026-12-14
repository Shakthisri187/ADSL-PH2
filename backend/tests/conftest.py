"""
Shared pytest configuration & isolated PostgreSQL test database fixture.
"""

from __future__ import annotations

import os
import sys
import psycopg2
import pytest

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from adsl_core.config import get_settings
from database.create_test_db import ensure_test_database

# Legacy v0 tests from removed SQLAlchemy app.* prototype (marked TODO delete in files)
collect_ignore = [
    "test_api.py",
    "test_scenarios.py",
    "test_simulation_clock.py",
    "test_topology_generator.py",
]


@pytest.fixture(scope="session")
def test_db_name() -> str:
    return ensure_test_database()


@pytest.fixture()
def test_pg_conn(test_db_name: str):
    settings = get_settings()
    conn = psycopg2.connect(
        host=settings.postgres_host,
        port=settings.postgres_port,
        user=settings.postgres_user,
        password=settings.postgres_password,
        dbname=test_db_name,
    )
    try:
        yield conn
    finally:
        conn.rollback()
        conn.close()
