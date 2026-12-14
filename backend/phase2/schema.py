"""
PostgreSQL Master Schema for ADSL Phase II Red Team vs Blue Team Platform.
Retains sbi_db, axis_db, and iob_db as isolated private bank databases.
Stores central Red Team simulation state, Canonical Ingestion records,
Blue Team investigations, Human Review & Learning datasets/models,
RL episodes/policies, Action Authorizations, Audit Logs, and Bank Reports
in POSTGRES_DB (default: postgres) using direct psycopg2.
"""

from __future__ import annotations

import os
import psycopg2
from dotenv import load_dotenv

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ENV_PATH = os.path.join(BACKEND_DIR, ".env")


def get_central_pg_connection() -> psycopg2.extensions.connection:
    load_dotenv(ENV_PATH)
    return psycopg2.connect(
        host=os.environ.get("POSTGRES_HOST", "localhost"),
        port=os.environ.get("POSTGRES_PORT", "5432"),
        user=os.environ.get("POSTGRES_USER", "postgres"),
        password=os.environ.get("POSTGRES_PASSWORD", "postgres"),
        dbname=os.environ.get("POSTGRES_DB", "postgres"),
    )


MASTER_PHASE2_DDL = """
-- ── RED TEAM TABLES (Scenario ground truth isolated from Blue Team inference) ──
CREATE TABLE IF NOT EXISTS red_team_sessions (
    id SERIAL PRIMARY KEY,
    session_id VARCHAR UNIQUE NOT NULL,
    mode VARCHAR NOT NULL,                 -- 'MANUAL' | 'AUTONOMOUS'
    status VARCHAR NOT NULL DEFAULT 'RUNNING', -- 'RUNNING' | 'PAUSED' | 'STOPPED' | 'COMPLETED'
    seed INTEGER NOT NULL DEFAULT 42,
    config JSONB NOT NULL DEFAULT '{}'::jsonb,
    generated_count INTEGER NOT NULL DEFAULT 0,
    target_count INTEGER NOT NULL DEFAULT 20,
    started_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    ended_at TIMESTAMP
);

CREATE TABLE IF NOT EXISTS red_team_accounts (
    id SERIAL PRIMARY KEY,
    session_id VARCHAR NOT NULL REFERENCES red_team_sessions(session_id) ON DELETE CASCADE,
    account_id VARCHAR NOT NULL,
    bank VARCHAR NOT NULL,
    ground_truth_role VARCHAR NOT NULL,    -- 'GENUINE' | 'MULE' | 'SUSPICIOUS_NOISE' | 'DECEPTIVE_GENUINE'
    scenario_code VARCHAR NOT NULL,
    initial_balance BIGINT NOT NULL DEFAULT 50000,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(session_id, account_id)
);

CREATE TABLE IF NOT EXISTS red_team_transactions (
    id SERIAL PRIMARY KEY,
    session_id VARCHAR NOT NULL REFERENCES red_team_sessions(session_id) ON DELETE CASCADE,
    transaction_id VARCHAR UNIQUE NOT NULL,
    sender_account_id VARCHAR NOT NULL,
    sender_bank VARCHAR NOT NULL,
    receiver_account_id VARCHAR NOT NULL,
    receiver_bank VARCHAR NOT NULL,
    amount BIGINT NOT NULL,
    channel VARCHAR NOT NULL,
    tx_timestamp TIMESTAMP NOT NULL,
    scenario_code VARCHAR NOT NULL,
    ground_truth_is_suspicious BOOLEAN NOT NULL,
    is_hard_example BOOLEAN NOT NULL DEFAULT FALSE,
    network_group_id VARCHAR,
    observable_outcome VARCHAR DEFAULT 'PENDING', -- 'DETECTED_SUSPICIOUS' | 'MISSED_SUSPICIOUS' | 'FALSE_POSITIVE_GENUINE' | 'SENT_FOR_REVIEW' | 'INCONCLUSIVE' | 'PENDING'
    investigation_id VARCHAR,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_rt_tx_session ON red_team_transactions(session_id, id DESC);
CREATE INDEX IF NOT EXISTS idx_rt_tx_scenario ON red_team_transactions(scenario_code);

CREATE TABLE IF NOT EXISTS red_team_scenario_policies (
    scenario_code VARCHAR PRIMARY KEY,
    scenario_name VARCHAR NOT NULL,
    category VARCHAR NOT NULL,             -- 'GENUINE' | 'SUSPICIOUS' | 'MIXED'
    attempts INTEGER NOT NULL DEFAULT 0,
    detected_count INTEGER NOT NULL DEFAULT 0,
    missed_count INTEGER NOT NULL DEFAULT 0,
    false_positive_count INTEGER NOT NULL DEFAULT 0,
    review_count INTEGER NOT NULL DEFAULT 0,
    inconclusive_count INTEGER NOT NULL DEFAULT 0,
    bandit_weight DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    q_value DOUBLE PRECISION NOT NULL DEFAULT 0.5,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS red_team_feedback_history (
    id SERIAL PRIMARY KEY,
    session_id VARCHAR,
    transaction_id VARCHAR NOT NULL,
    scenario_code VARCHAR NOT NULL,
    observable_outcome VARCHAR NOT NULL,
    reward_signal DOUBLE PRECISION NOT NULL,
    policy_weight_after DOUBLE PRECISION NOT NULL,
    recorded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- ── CANONICAL INGESTION & BLUE TEAM INVESTIGATION TABLES ──
CREATE TABLE IF NOT EXISTS canonical_transactions (
    id SERIAL PRIMARY KEY,
    transaction_id VARCHAR UNIQUE NOT NULL,
    sender_token VARCHAR NOT NULL,
    receiver_token VARCHAR NOT NULL,
    sender_account_ref VARCHAR NOT NULL,
    receiver_account_ref VARCHAR NOT NULL,
    source_bank VARCHAR NOT NULL,
    destination_bank VARCHAR NOT NULL,
    amount BIGINT NOT NULL,
    currency VARCHAR NOT NULL DEFAULT 'INR',
    tx_timestamp TIMESTAMP NOT NULL,
    channel VARCHAR NOT NULL,
    tx_status VARCHAR NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    original_score_metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    adapter_provenance JSONB NOT NULL DEFAULT '{}'::jsonb,
    data_quality_status VARCHAR NOT NULL DEFAULT 'VALID',
    source_system VARCHAR NOT NULL DEFAULT 'BANK_LEDGER',
    investigation_id VARCHAR,
    ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_can_tx_banks ON canonical_transactions(source_bank, destination_bank, tx_timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_can_tx_tokens ON canonical_transactions(sender_token, receiver_token);

CREATE TABLE IF NOT EXISTS blue_investigations (
    id SERIAL PRIMARY KEY,
    investigation_id VARCHAR UNIQUE NOT NULL,
    transaction_id VARCHAR NOT NULL,
    subject_token VARCHAR NOT NULL,
    subject_account_ref VARCHAR NOT NULL,
    primary_bank VARCHAR NOT NULL,
    participating_banks JSONB NOT NULL DEFAULT '[]'::jsonb,
    status VARCHAR NOT NULL DEFAULT 'OPEN', -- 'OPEN' | 'IN_PROGRESS' | 'PENDING_REVIEW' | 'REVIEWED' | 'CONFLICT_ADJUDICATION'
    predicted_finding VARCHAR NOT NULL DEFAULT 'UNCERTAIN', -- learned classification, not hardcoded tier
    calibrated_probability DOUBLE PRECISION,
    uncertainty_score DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    gnn_mule_probability DOUBLE PRECISION,
    gnn_classification VARCHAR DEFAULT 'UNKNOWN',
    rl_recommended_action VARCHAR DEFAULT 'STOP_AND_PREPARE_REVIEW',
    recommended_disposition VARCHAR NOT NULL DEFAULT 'SEND_FOR_ANALYST_REVIEW',
    model_version VARCHAR NOT NULL DEFAULT 'v1.0.0',
    evidence_sufficiency DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    lead_summary JSONB NOT NULL DEFAULT '{}'::jsonb,
    audit_report JSONB NOT NULL DEFAULT '{}'::jsonb,
    llm_mode VARCHAR NOT NULL DEFAULT 'deterministic_evidence_fallback',
    execution_ms INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_blue_inv_status ON blue_investigations(status, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_blue_inv_bank ON blue_investigations(primary_bank, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_blue_inv_tx ON blue_investigations(transaction_id);

CREATE TABLE IF NOT EXISTS blue_evidence_items (
    id SERIAL PRIMARY KEY,
    evidence_id VARCHAR UNIQUE NOT NULL,
    investigation_id VARCHAR NOT NULL REFERENCES blue_investigations(investigation_id) ON DELETE CASCADE,
    agent_or_model VARCHAR NOT NULL,
    evidence_kind VARCHAR NOT NULL,        -- 'OBSERVED_FACT' | 'MODEL_PREDICTION' | 'MISSING_EVIDENCE' | 'CONTRADICTORY_EVIDENCE'
    description TEXT NOT NULL,
    supporting_tx_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    supporting_account_tokens JSONB NOT NULL DEFAULT '[]'::jsonb,
    graph_relationships JSONB NOT NULL DEFAULT '[]'::jsonb,
    source_bank VARCHAR NOT NULL,
    provenance JSONB NOT NULL DEFAULT '{}'::jsonb,
    confidence DOUBLE PRECISION,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_blue_ev_inv ON blue_evidence_items(investigation_id);

CREATE TABLE IF NOT EXISTS blue_agent_executions (
    id SERIAL PRIMARY KEY,
    investigation_id VARCHAR NOT NULL REFERENCES blue_investigations(investigation_id) ON DELETE CASCADE,
    agent_name VARCHAR NOT NULL,
    iteration INTEGER NOT NULL DEFAULT 1,
    structured_output JSONB NOT NULL DEFAULT '{}'::jsonb,
    model_used VARCHAR NOT NULL DEFAULT 'deterministic_evidence_fallback',
    execution_ms INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_blue_agent_inv ON blue_agent_executions(investigation_id, iteration, id);

CREATE TABLE IF NOT EXISTS graph_snapshots (
    id SERIAL PRIMARY KEY,
    snapshot_id VARCHAR UNIQUE NOT NULL,
    investigation_id VARCHAR NOT NULL REFERENCES blue_investigations(investigation_id) ON DELETE CASCADE,
    node_count INTEGER NOT NULL DEFAULT 0,
    edge_count INTEGER NOT NULL DEFAULT 0,
    cross_bank_edge_count INTEGER NOT NULL DEFAULT 0,
    graph_payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- ── HUMAN REVIEW & CONTROLLED LEARNING PIPELINE ──
CREATE TABLE IF NOT EXISTS human_reviews (
    id SERIAL PRIMARY KEY,
    review_id VARCHAR UNIQUE NOT NULL,
    investigation_id VARCHAR NOT NULL REFERENCES blue_investigations(investigation_id) ON DELETE CASCADE,
    analyst_id VARCHAR NOT NULL,
    human_decision VARCHAR NOT NULL,       -- 'CONFIRMED_MULE' | 'CONFIRMED_SUSPICIOUS' | 'GENUINE' | 'INCONCLUSIVE' | 'INSUFFICIENT_EVIDENCE' | 'REQUIRES_FURTHER_INVESTIGATION'
    explanation TEXT NOT NULL DEFAULT '',
    corrected_interpretation TEXT DEFAULT '',
    additional_evidence JSONB NOT NULL DEFAULT '[]'::jsonb,
    supporting_tx_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    previous_model_output JSONB NOT NULL DEFAULT '{}'::jsonb,
    previous_model_version VARCHAR NOT NULL DEFAULT 'v1.0.0',
    analyst_confidence DOUBLE PRECISION DEFAULT 0.9,
    conflicts_with_review_id VARCHAR,
    adjudication_status VARCHAR NOT NULL DEFAULT 'ACCEPTED', -- 'ACCEPTED' | 'CONFLICT_PENDING_ADJUDICATION' | 'ADJUDICATED'
    reviewed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_reviews_inv ON human_reviews(investigation_id, reviewed_at DESC);

CREATE TABLE IF NOT EXISTS learning_dataset_samples (
    id SERIAL PRIMARY KEY,
    sample_id VARCHAR UNIQUE NOT NULL,
    dataset_version VARCHAR NOT NULL,
    investigation_id VARCHAR NOT NULL,
    transaction_id VARCHAR NOT NULL,
    subject_token VARCHAR NOT NULL,
    feature_vector JSONB NOT NULL,
    label_source VARCHAR NOT NULL,         -- 'HUMAN_REVIEWED' | 'CONFIRMED_GROUND_TRUTH' | 'DISPUTED' | 'INCONCLUSIVE'
    binary_label INTEGER,                  -- 1 = confirmed mule/suspicious, 0 = genuine, NULL = inconclusive/disputed
    split_bucket VARCHAR NOT NULL DEFAULT 'TRAIN', -- 'TRAIN' | 'VAL' | 'TEST'
    eligible_for_training BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_lds_ver ON learning_dataset_samples(dataset_version, eligible_for_training);

CREATE TABLE IF NOT EXISTS model_versions (
    id SERIAL PRIMARY KEY,
    model_name VARCHAR NOT NULL,           -- 'blue_tabular_classifier' | 'gatv2_mule_detector'
    model_version VARCHAR UNIQUE NOT NULL,
    dataset_version VARCHAR NOT NULL,
    artifact_path VARCHAR NOT NULL,
    status VARCHAR NOT NULL DEFAULT 'CANDIDATE', -- 'ACTIVE' | 'CANDIDATE' | 'ROLLED_BACK' | 'REJECTED'
    metrics JSONB NOT NULL DEFAULT '{}'::jsonb,
    promoted_by VARCHAR,
    promoted_at TIMESTAMP,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS model_evaluation_runs (
    id SERIAL PRIMARY KEY,
    eval_id VARCHAR UNIQUE NOT NULL,
    model_name VARCHAR NOT NULL,
    candidate_version VARCHAR NOT NULL,
    baseline_version VARCHAR,
    dataset_version VARCHAR NOT NULL,
    precision_score DOUBLE PRECISION NOT NULL,
    recall_score DOUBLE PRECISION NOT NULL,
    f1_score DOUBLE PRECISION NOT NULL,
    roc_auc DOUBLE PRECISION,
    pr_auc DOUBLE PRECISION,
    brier_score DOUBLE PRECISION,
    confusion_matrix JSONB NOT NULL DEFAULT '[]'::jsonb,
    class_distribution JSONB NOT NULL DEFAULT '{}'::jsonb,
    passed_promotion_gate BOOLEAN NOT NULL DEFAULT FALSE,
    gate_reason TEXT DEFAULT '',
    evaluated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- ── REINFORCEMENT LEARNING (Q-LEARNING) TABLES ──
CREATE TABLE IF NOT EXISTS rl_episodes (
    id SERIAL PRIMARY KEY,
    episode_id VARCHAR UNIQUE NOT NULL,
    investigation_id VARCHAR,
    policy_version VARCHAR NOT NULL DEFAULT 'rl-q-v1',
    total_reward DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    steps_count INTEGER NOT NULL DEFAULT 0,
    final_action VARCHAR NOT NULL,
    human_outcome VARCHAR,
    baseline_comparison JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS rl_transitions (
    id SERIAL PRIMARY KEY,
    episode_id VARCHAR NOT NULL REFERENCES rl_episodes(episode_id) ON DELETE CASCADE,
    step_idx INTEGER NOT NULL,
    state_key VARCHAR NOT NULL,
    state_vector JSONB NOT NULL,
    action VARCHAR NOT NULL,
    reward DOUBLE PRECISION NOT NULL,
    next_state_key VARCHAR NOT NULL,
    q_before DOUBLE PRECISION NOT NULL,
    q_after DOUBLE PRECISION NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS rl_policy_snapshots (
    policy_version VARCHAR PRIMARY KEY,
    q_table JSONB NOT NULL DEFAULT '{}'::jsonb,
    episodes_trained INTEGER NOT NULL DEFAULT 0,
    avg_episode_reward DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    baseline_avg_reward DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- ── ACTION AUTHORIZATION, AUDIT LOGS & BANK-SCOPED REPORTS ──
CREATE TABLE IF NOT EXISTS action_authorizations (
    id SERIAL PRIMARY KEY,
    action_id VARCHAR UNIQUE NOT NULL,
    investigation_id VARCHAR NOT NULL,
    transaction_id VARCHAR,
    subject_token VARCHAR NOT NULL,
    bank VARCHAR NOT NULL,
    action_type VARCHAR NOT NULL,          -- 'HONEYPOT_DIVERSION' | 'SHADOW_LIEN' | 'ESCALATE' | 'MONITOR' | 'RELEASE' | 'ROLLBACK'
    status VARCHAR NOT NULL DEFAULT 'APPLIED', -- 'APPLIED' | 'ROLLED_BACK'
    reason TEXT NOT NULL,
    authorized_by VARCHAR NOT NULL,
    service_identity VARCHAR NOT NULL DEFAULT 'ADSL_HUMAN_AUTH_SERVICE',
    rollback_of_action_id VARCHAR,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS phase2_audit_logs (
    id SERIAL PRIMARY KEY,
    actor_id VARCHAR NOT NULL,
    actor_role VARCHAR NOT NULL,
    bank_scope VARCHAR NOT NULL DEFAULT 'CONSORTIUM',
    event_type VARCHAR NOT NULL,
    resource_id VARCHAR NOT NULL,
    details JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS bank_forensic_reports (
    id SERIAL PRIMARY KEY,
    report_id VARCHAR UNIQUE NOT NULL,
    investigation_id VARCHAR NOT NULL REFERENCES blue_investigations(investigation_id) ON DELETE CASCADE,
    bank_scope VARCHAR NOT NULL,           -- 'SBI' | 'AXIS' | 'IOB' | 'CONSORTIUM'
    version INTEGER NOT NULL DEFAULT 1,
    status VARCHAR NOT NULL DEFAULT 'DRAFT',
    report_payload JSONB NOT NULL,
    model_version VARCHAR NOT NULL DEFAULT 'v1.0.0',
    dataset_version VARCHAR NOT NULL DEFAULT 'ds-v1',
    created_by VARCHAR NOT NULL DEFAULT 'BLUE_TEAM_ENGINE',
    approved_by VARCHAR,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_bank_rep_inv ON bank_forensic_reports(investigation_id, bank_scope, version DESC);
"""


def initialize_master_phase2_tables() -> bool:
    conn = get_central_pg_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(MASTER_PHASE2_DDL)
        conn.commit()
        return True
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
