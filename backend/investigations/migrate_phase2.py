"""
Idempotent migration script for ADSL Phase II tables in PostgreSQL.

Run from backend/:
    python -m investigations.migrate_phase2
"""

import os
import sys

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from investigations.schema import get_phase2_connection, initialize_phase2_tables


def run_migration() -> None:
    initialize_phase2_tables()
    conn = get_phase2_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT name FROM pg_available_extensions WHERE name ILIKE '%vector%'")
            vec_ext = cur.fetchall()
            print(f"[Phase2 Migration] pgvector available: {bool(vec_ext)} (using PG array+JSONB fallback={not bool(vec_ext)})")
            for tbl in (
                "investigation_cases",
                "investigation_agent_findings",
                "investigation_memory",
                "investigation_embeddings",
                "investigation_case_links",
                "investigation_outcomes",
                "forensic_reports",
            ):
                cur.execute(f'SELECT COUNT(*) FROM "{tbl}"')
                cnt = cur.fetchone()[0]
                print(f"  [OK] {tbl}: ready ({cnt} rows)")
    finally:
        conn.close()


if __name__ == "__main__":
    run_migration()
