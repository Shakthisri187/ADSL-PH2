"""
PostgreSQL Schema & Connection Helpers for ADSL Phase II:
- Collaborative Multi-Agent Investigations (`investigation_cases`, `investigation_agent_findings`)
- Fraud Intelligence Memory (`investigation_memory`, `investigation_embeddings`, `investigation_case_links`, `investigation_outcomes`)
- Agentic Forensic Reports (`forensic_reports`)

Uses direct psycopg2 against POSTGRES_DB (keeping sbi_db, axis_db, and iob_db isolated).
"""

import os
import psycopg2
from dotenv import load_dotenv

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ENV_PATH = os.path.join(BACKEND_DIR, ".env")


def get_phase2_connection() -> psycopg2.extensions.connection:
    """Returns a direct psycopg2 connection to the Phase II PostgreSQL database."""
    load_dotenv(ENV_PATH)
    return psycopg2.connect(
        host=os.environ.get("POSTGRES_HOST", "localhost"),
        port=os.environ.get("POSTGRES_PORT", "5432"),
        user=os.environ.get("POSTGRES_USER", "postgres"),
        password=os.environ.get("POSTGRES_PASSWORD", "postgres"),
        dbname=os.environ.get("POSTGRES_DB", "postgres"),
    )


PHASE2_DDL_SQL = """
CREATE TABLE IF NOT EXISTS investigation_cases (
    id SERIAL PRIMARY KEY,
    case_id VARCHAR UNIQUE NOT NULL,
    target_account_id VARCHAR NOT NULL,
    masked_account_id VARCHAR NOT NULL,
    bank VARCHAR NOT NULL,
    trigger_source VARCHAR NOT NULL DEFAULT 'MANUAL',
    trigger_transaction_id VARCHAR,
    status VARCHAR NOT NULL DEFAULT 'OPEN',
    xgboost_score DOUBLE PRECISION DEFAULT 0.0,
    behaviour_score DOUBLE PRECISION DEFAULT 0.0,
    gnn_classification VARCHAR DEFAULT 'UNKNOWN',
    gnn_mule_probability DOUBLE PRECISION DEFAULT 0.0,
    rl_action VARCHAR DEFAULT 'NONE',
    lead_summary JSONB NOT NULL DEFAULT '{}'::jsonb,
    recommended_next_step TEXT DEFAULT '',
    audit_status VARCHAR NOT NULL DEFAULT 'PENDING',
    human_review_status VARCHAR NOT NULL DEFAULT 'PENDING_REVIEW',
    reviewed_by VARCHAR,
    review_notes TEXT,
    iteration_count INTEGER NOT NULL DEFAULT 0,
    execution_ms INTEGER NOT NULL DEFAULT 0,
    llm_mode VARCHAR NOT NULL DEFAULT 'deterministic_evidence_fallback',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_inv_cases_account ON investigation_cases(target_account_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_inv_cases_bank_status ON investigation_cases(bank, status);
CREATE INDEX IF NOT EXISTS idx_inv_cases_tx ON investigation_cases(trigger_transaction_id);

CREATE TABLE IF NOT EXISTS investigation_agent_findings (
    id SERIAL PRIMARY KEY,
    case_id VARCHAR NOT NULL REFERENCES investigation_cases(case_id) ON DELETE CASCADE,
    agent_name VARCHAR NOT NULL,
    iteration INTEGER NOT NULL DEFAULT 1,
    status VARCHAR NOT NULL DEFAULT 'COMPLETED',
    structured_findings JSONB NOT NULL DEFAULT '{}'::jsonb,
    evidence_refs JSONB NOT NULL DEFAULT '[]'::jsonb,
    execution_ms INTEGER NOT NULL DEFAULT 0,
    model_used VARCHAR NOT NULL DEFAULT 'deterministic_fallback',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_inv_findings_case ON investigation_agent_findings(case_id, iteration, id);

CREATE TABLE IF NOT EXISTS investigation_memory (
    id SERIAL PRIMARY KEY,
    memory_id VARCHAR UNIQUE NOT NULL,
    case_id VARCHAR NOT NULL REFERENCES investigation_cases(case_id) ON DELETE CASCADE,
    masked_account_id VARCHAR NOT NULL,
    bank VARCHAR NOT NULL,
    summary_text TEXT NOT NULL,
    anonymized_tx_profile JSONB NOT NULL DEFAULT '{}'::jsonb,
    graph_descriptors JSONB NOT NULL DEFAULT '{}'::jsonb,
    gatv2_findings JSONB NOT NULL DEFAULT '{}'::jsonb,
    rl_action VARCHAR DEFAULT 'NONE',
    investigation_outcome VARCHAR NOT NULL DEFAULT 'SUSPICIOUS_UNDER_REVIEW',
    human_review_status VARCHAR NOT NULL DEFAULT 'PENDING_REVIEW',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_inv_mem_bank ON investigation_memory(bank, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_inv_mem_case ON investigation_memory(case_id);

CREATE TABLE IF NOT EXISTS investigation_embeddings (
    memory_id VARCHAR PRIMARY KEY REFERENCES investigation_memory(memory_id) ON DELETE CASCADE,
    embedding_model VARCHAR NOT NULL DEFAULT 'structural-descriptor-v1',
    embedding_dim INTEGER NOT NULL DEFAULT 16,
    embedding_vector DOUBLE PRECISION[] NOT NULL,
    descriptor_vector DOUBLE PRECISION[] NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS investigation_case_links (
    id SERIAL PRIMARY KEY,
    source_case_id VARCHAR NOT NULL REFERENCES investigation_cases(case_id) ON DELETE CASCADE,
    similar_memory_id VARCHAR NOT NULL REFERENCES investigation_memory(memory_id) ON DELETE CASCADE,
    similarity_score DOUBLE PRECISION NOT NULL,
    shared_characteristics JSONB NOT NULL DEFAULT '[]'::jsonb,
    key_differences JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(source_case_id, similar_memory_id)
);

CREATE INDEX IF NOT EXISTS idx_inv_links_source ON investigation_case_links(source_case_id, similarity_score DESC);

CREATE TABLE IF NOT EXISTS investigation_outcomes (
    id SERIAL PRIMARY KEY,
    case_id VARCHAR NOT NULL REFERENCES investigation_cases(case_id) ON DELETE CASCADE,
    human_status VARCHAR NOT NULL,
    reviewer_id VARCHAR NOT NULL,
    notes TEXT DEFAULT '',
    reviewed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_inv_outcomes_case ON investigation_outcomes(case_id, reviewed_at DESC);

CREATE TABLE IF NOT EXISTS forensic_reports (
    id SERIAL PRIMARY KEY,
    report_id VARCHAR UNIQUE NOT NULL,
    case_id VARCHAR NOT NULL REFERENCES investigation_cases(case_id) ON DELETE CASCADE,
    version INTEGER NOT NULL DEFAULT 1,
    status VARCHAR NOT NULL DEFAULT 'DRAFT',
    report_payload JSONB NOT NULL,
    approved_by VARCHAR,
    approved_at TIMESTAMP,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_forensic_reports_case ON forensic_reports(case_id, version DESC);
"""


def initialize_phase2_tables() -> bool:
    """Idempotently creates all Phase II PostgreSQL tables and indices."""
    conn = get_phase2_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(PHASE2_DDL_SQL)
        conn.commit()
        return True
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
