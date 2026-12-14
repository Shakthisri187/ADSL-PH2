"""
Database schema for Unsupervised Novelty Detection (Phase 5).

Adds a NEW table `novelty_account_assessments` without modifying any existing
table columns. Supports both:
  - Per-bank PostgreSQL databases (sbi_db, axis_db, iob_db) via psycopg2
  - Independent SQLite coordinator store (coordinator/coordinator.db)
"""

from __future__ import annotations

PG_CREATE_NOVELTY_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS novelty_account_assessments (
    id SERIAL PRIMARY KEY,
    assessment_id VARCHAR UNIQUE NOT NULL,
    account_id VARCHAR NOT NULL,
    bank VARCHAR NOT NULL,
    novelty_score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    raw_anomaly_score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    risk_level VARCHAR NOT NULL DEFAULT 'LOW',
    is_anomalous BOOLEAN NOT NULL DEFAULT FALSE,
    model_version VARCHAR NOT NULL DEFAULT 'v1.0.0-edge-gae',
    top_contributing_features JSONB NOT NULL DEFAULT '[]'::jsonb,
    reasons JSONB NOT NULL DEFAULT '[]'::jsonb,
    trigger_transaction_id VARCHAR,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_nov_acc_id ON novelty_account_assessments(account_id);
CREATE INDEX IF NOT EXISTS idx_nov_score ON novelty_account_assessments(novelty_score DESC);
CREATE INDEX IF NOT EXISTS idx_nov_anom ON novelty_account_assessments(is_anomalous);
"""

SQLITE_CREATE_NOVELTY_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS novelty_account_assessments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    assessment_id TEXT UNIQUE NOT NULL,
    account_id TEXT NOT NULL,
    bank TEXT NOT NULL,
    novelty_score REAL NOT NULL DEFAULT 0.0,
    raw_anomaly_score REAL NOT NULL DEFAULT 0.0,
    risk_level TEXT NOT NULL DEFAULT 'LOW',
    is_anomalous INTEGER NOT NULL DEFAULT 0,
    model_version TEXT NOT NULL DEFAULT 'v1.0.0-edge-gae',
    top_contributing_features TEXT NOT NULL DEFAULT '[]',
    reasons TEXT NOT NULL DEFAULT '[]',
    trigger_transaction_id TEXT,
    created_at TEXT DEFAULT (datetime('now')),
    updated_at TEXT DEFAULT (datetime('now'))
);
"""

SQLITE_INDEXES = [
    "CREATE INDEX IF NOT EXISTS idx_nov_acc_id ON novelty_account_assessments(account_id);",
    "CREATE INDEX IF NOT EXISTS idx_nov_score ON novelty_account_assessments(novelty_score DESC);",
    "CREATE INDEX IF NOT EXISTS idx_nov_anom ON novelty_account_assessments(is_anomalous);",
]


def init_pg_novelty_schema(conn) -> None:
    """Applies the idempotent PostgreSQL migration on a bank DB connection."""
    with conn.cursor() as cur:
        cur.execute(PG_CREATE_NOVELTY_TABLE_SQL)
    conn.commit()


def init_sqlite_novelty_schema(conn) -> None:
    """Applies the idempotent SQLite migration on coordinator.db."""
    with conn:
        conn.execute(SQLITE_CREATE_NOVELTY_TABLE_SQL)
        for stmt in SQLITE_INDEXES:
            conn.execute(stmt)
