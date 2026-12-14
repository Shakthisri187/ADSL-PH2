"""
Idempotent Master Phase II Migration Script.
Run from backend/:
    python -m phase2.migrate_phase2_master
"""

import os
import sys

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from phase2.schema import get_central_pg_connection, initialize_master_phase2_tables


TABLES = [
    "red_team_sessions",
    "red_team_accounts",
    "red_team_transactions",
    "red_team_scenario_policies",
    "red_team_feedback_history",
    "canonical_transactions",
    "blue_investigations",
    "blue_evidence_items",
    "blue_agent_executions",
    "graph_snapshots",
    "human_reviews",
    "learning_dataset_samples",
    "model_versions",
    "model_evaluation_runs",
    "rl_episodes",
    "rl_transitions",
    "rl_policy_snapshots",
    "action_authorizations",
    "phase2_audit_logs",
    "bank_forensic_reports",
]


def run_migration() -> None:
    initialize_master_phase2_tables()
    conn = get_central_pg_connection()
    try:
        with conn.cursor() as cur:
            for t in TABLES:
                cur.execute(f'SELECT COUNT(*) FROM "{t}"')
                print(f"  [OK] {t}: {cur.fetchone()[0]} rows")
    finally:
        conn.close()


if __name__ == "__main__":
    run_migration()
