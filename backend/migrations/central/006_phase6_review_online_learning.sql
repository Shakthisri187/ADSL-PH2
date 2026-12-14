-- Additive Phase 6 Review Queue, Online Replay Buffer, Case Memory, Drift & Shadow Evaluation Migration

-- 1. Extend central cases & reviews additively for uncertainty + impact prioritization & FRAUD/GENUINE/UNSURE workflow
ALTER TABLE cases ADD COLUMN IF NOT EXISTS uncertainty_score DOUBLE PRECISION NOT NULL DEFAULT 0.5;
ALTER TABLE cases ADD COLUMN IF NOT EXISTS impact_amount BIGINT NOT NULL DEFAULT 0;
ALTER TABLE cases ADD COLUMN IF NOT EXISTS priority_score DOUBLE PRECISION NOT NULL DEFAULT 0.5;
ALTER TABLE cases ADD COLUMN IF NOT EXISTS conformal_label VARCHAR NOT NULL DEFAULT 'UNCERTAIN';
ALTER TABLE cases ADD COLUMN IF NOT EXISTS policy_action VARCHAR NOT NULL DEFAULT 'WATCH';
ALTER TABLE cases ADD COLUMN IF NOT EXISTS predicted_role VARCHAR NOT NULL DEFAULT 'normal';

CREATE INDEX IF NOT EXISTS idx_cases_priority_queue ON cases(status, priority_score DESC, uncertainty_score DESC);

ALTER TABLE reviews ADD COLUMN IF NOT EXISTS is_mistake BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE reviews ADD COLUMN IF NOT EXISTS policy_reward DOUBLE PRECISION NOT NULL DEFAULT 0.0;
ALTER TABLE reviews ADD COLUMN IF NOT EXISTS sample_weight DOUBLE PRECISION NOT NULL DEFAULT 1.0;

-- 2. Online Replay Buffer (mistake oversampling + honeypot outcomes + high-weight analyst feedback)
CREATE TABLE IF NOT EXISTS online_replay_buffer (
    sample_id VARCHAR PRIMARY KEY,
    transaction_id VARCHAR NOT NULL,
    account_token VARCHAR NOT NULL,
    account_id VARCHAR,
    source_bank VARCHAR NOT NULL,
    destination_bank VARCHAR NOT NULL,
    amount BIGINT NOT NULL DEFAULT 0,
    bank_seq JSONB NOT NULL,
    bank_sum JSONB NOT NULL,
    meta_vec JSONB NOT NULL,
    graph_vec JSONB NOT NULL,
    binary_label INTEGER NOT NULL CHECK (binary_label IN (0, 1)),
    predicted_prob_before DOUBLE PRECISION NOT NULL DEFAULT 0.5,
    label_source VARCHAR NOT NULL,
    sample_weight DOUBLE PRECISION NOT NULL DEFAULT 1.0 CHECK (sample_weight > 0),
    is_mistake BOOLEAN NOT NULL DEFAULT FALSE,
    times_replayed INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_replay_buf_bank_mistake ON online_replay_buffer(source_bank, is_mistake, created_at DESC);

-- 3. Case Memory for Reviewed Cases & Retrieval (no raw PII stored)
CREATE TABLE IF NOT EXISTS review_case_memory (
    memory_id VARCHAR PRIMARY KEY,
    case_id VARCHAR UNIQUE NOT NULL REFERENCES cases(case_id) ON DELETE CASCADE,
    subject_token VARCHAR NOT NULL,
    primary_bank VARCHAR NOT NULL,
    reviewer_label VARCHAR NOT NULL CHECK (reviewer_label IN ('FRAUD', 'GENUINE', 'UNSURE')),
    reviewer_comment TEXT NOT NULL DEFAULT '',
    summary_text TEXT NOT NULL,
    policy_action VARCHAR NOT NULL,
    predicted_role VARCHAR NOT NULL,
    descriptor_vector DOUBLE PRECISION[] NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_rev_case_mem_bank ON review_case_memory(primary_bank, created_at DESC);

-- 4. Evidently Drift Detection Runs
CREATE TABLE IF NOT EXISTS drift_detection_runs (
    drift_id VARCHAR PRIMARY KEY,
    drifted_columns_count INTEGER NOT NULL DEFAULT 0,
    drift_share DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    dataset_drift_detected BOOLEAN NOT NULL DEFAULT FALSE,
    column_p_values JSONB NOT NULL DEFAULT '{}'::jsonb,
    reference_count INTEGER NOT NULL DEFAULT 0,
    current_count INTEGER NOT NULL DEFAULT 0,
    triggered_retrain BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_drift_runs_ts ON drift_detection_runs(created_at DESC);

-- 5. Shadow Evaluation History (candidate vs live champion; blocks promotion on regression)
CREATE TABLE IF NOT EXISTS shadow_model_evaluations (
    eval_id VARCHAR PRIMARY KEY,
    component_name VARCHAR NOT NULL,
    candidate_version VARCHAR NOT NULL,
    live_version VARCHAR,
    candidate_metrics JSONB NOT NULL DEFAULT '{}'::jsonb,
    live_metrics JSONB NOT NULL DEFAULT '{}'::jsonb,
    passed_gate BOOLEAN NOT NULL DEFAULT FALSE,
    decision VARCHAR NOT NULL CHECK (decision IN ('PROMOTED', 'BLOCKED_REGRESSION', 'ROLLED_BACK')),
    reason TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_shadow_evals_comp ON shadow_model_evaluations(component_name, created_at DESC);
