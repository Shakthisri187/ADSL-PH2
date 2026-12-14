"""
Idempotent database migration script for `novelty_account_assessments`.

Run from backend/:
    python -m novelty.migrate_novelty
"""

from __future__ import annotations

import os
import sys

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from novelty.schema import init_pg_novelty_schema, init_sqlite_novelty_schema  # noqa: E402
from novelty.storage import COORD_DB_PATH, _get_sqlite_conn  # noqa: E402


def run_migration() -> None:
    # 1. SQLite coordinator store
    sconn = _get_sqlite_conn()
    init_sqlite_novelty_schema(sconn)
    sconn.close()
    print(f"[migrate_novelty] SQLite table ready: {COORD_DB_PATH}")

    # 2. PostgreSQL bank databases (SBI, AXIS, IOB) — graceful if DBs are offline
    try:
        from simulator.db_connection import BANK_NAMES, get_bank_connection
        for bank in BANK_NAMES:
            try:
                conn = get_bank_connection(bank)
                init_pg_novelty_schema(conn)
                conn.close()
                print(f"[migrate_novelty] PostgreSQL table ready on {bank}")
            except Exception as exc:
                print(f"[migrate_novelty] Skipped PG {bank} (offline/unavailable): {exc}")
    except Exception as exc:
        print(f"[migrate_novelty] PG helper unavailable: {exc}")


if __name__ == "__main__":
    run_migration()
