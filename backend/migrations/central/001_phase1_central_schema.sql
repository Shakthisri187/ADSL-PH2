-- Additive Phase 1 Central Schema Migration (non-destructive)
-- Runs on central POSTGRES_DB (default: postgres).

-- 1. Cross-bank tokenized edges (HMAC-SHA256 tokens only, zero raw PII)
CREATE TABLE IF NOT EXISTS cross_bank_edges (
    edge_id VARCHAR PRIMARY KEY,
    transaction_id VARCHAR UNIQUE NOT NULL,
    sender_token VARCHAR NOT NULL,
    receiver_token VARCHAR NOT NULL,
    source_bank VARCHAR NOT NULL,
    destination_bank VARCHAR NOT NULL,
    amount BIGINT NOT NULL CHECK (amount > 0),
    channel VARCHAR NOT NULL,
    tx_timestamp TIMESTAMP NOT NULL,
    lifecycle_state VARCHAR NOT NULL DEFAULT 'SETTLED',
    seed_tag VARCHAR,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_cbe_tokens ON cross_bank_edges(sender_token, receiver_token);
CREATE INDEX IF NOT EXISTS idx_cbe_banks_ts ON cross_bank_edges(source_bank, destination_bank, tx_timestamp DESC);

-- 2. Shadow edges (honeypot telemetry edges)
CREATE TABLE IF NOT EXISTS shadow_edges (
    shadow_edge_id VARCHAR PRIMARY KEY,
    transaction_id VARCHAR NOT NULL,
    honeypot_session_id VARCHAR,
    sender_token VARCHAR NOT NULL,
    receiver_token VARCHAR NOT NULL,
    source_bank VARCHAR NOT NULL,
    destination_bank VARCHAR NOT NULL,
    amount BIGINT NOT NULL CHECK (amount >= 0),
    channel VARCHAR NOT NULL,
    tx_timestamp TIMESTAMP NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_shadow_edges_tx ON shadow_edges(transaction_id);

-- 3. Investigation cases
CREATE TABLE IF NOT EXISTS cases (
    case_id VARCHAR PRIMARY KEY,
    subject_token VARCHAR NOT NULL,
    primary_bank VARCHAR NOT NULL,
    trigger_transaction_id VARCHAR,
    status VARCHAR NOT NULL DEFAULT 'OPEN',
    disposition VARCHAR NOT NULL DEFAULT 'PENDING_REVIEW',
    model_confidence DOUBLE PRECISION,
    evidence_summary JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_cases_status ON cases(status, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_cases_token ON cases(subject_token);

-- 4. Analyst reviews
CREATE TABLE IF NOT EXISTS reviews (
    review_id VARCHAR PRIMARY KEY,
    case_id VARCHAR NOT NULL REFERENCES cases(case_id) ON DELETE CASCADE,
    analyst_id VARCHAR NOT NULL,
    decision VARCHAR NOT NULL,
    notes TEXT NOT NULL DEFAULT '',
    confidence DOUBLE PRECISION NOT NULL DEFAULT 0.9,
    reviewed_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_reviews_case ON reviews(case_id, reviewed_at DESC);

-- 5. Model registry
CREATE TABLE IF NOT EXISTS model_registry (
    model_id VARCHAR PRIMARY KEY,
    model_name VARCHAR NOT NULL,
    model_version VARCHAR UNIQUE NOT NULL,
    model_family VARCHAR NOT NULL,
    status VARCHAR NOT NULL DEFAULT 'CANDIDATE',
    artifact_path VARCHAR NOT NULL,
    metrics JSONB NOT NULL DEFAULT '{}'::jsonb,
    is_ablation_only BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    promoted_at TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_model_reg_status ON model_registry(model_name, status);

-- 6. Tamper-evident hash-chained audit log
CREATE TABLE IF NOT EXISTS audit_log (
    audit_id SERIAL PRIMARY KEY,
    event_id VARCHAR UNIQUE NOT NULL,
    request_id VARCHAR,
    actor VARCHAR NOT NULL,
    action VARCHAR NOT NULL,
    resource_type VARCHAR NOT NULL,
    resource_id VARCHAR NOT NULL,
    bank_scope VARCHAR NOT NULL DEFAULT 'CONSORTIUM',
    payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    prev_hash VARCHAR NOT NULL,
    entry_hash VARCHAR NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_audit_log_resource ON audit_log(resource_type, resource_id);

-- 7. Forensic reports metadata
CREATE TABLE IF NOT EXISTS reports (
    report_id VARCHAR PRIMARY KEY,
    case_id VARCHAR NOT NULL REFERENCES cases(case_id) ON DELETE CASCADE,
    bank_scope VARCHAR NOT NULL,
    version INTEGER NOT NULL DEFAULT 1,
    status VARCHAR NOT NULL DEFAULT 'DRAFT',
    payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    pdf_path VARCHAR,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    approved_at TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_reports_case ON reports(case_id, bank_scope, version DESC);

-- 8. Evidence requests
CREATE TABLE IF NOT EXISTS evidence_requests (
    request_id VARCHAR PRIMARY KEY,
    case_id VARCHAR NOT NULL REFERENCES cases(case_id) ON DELETE CASCADE,
    requested_by VARCHAR NOT NULL,
    target_bank VARCHAR NOT NULL,
    target_token VARCHAR NOT NULL,
    evidence_type VARCHAR NOT NULL,
    status VARCHAR NOT NULL DEFAULT 'PENDING',
    response_payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    fulfilled_at TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_ev_req_case ON evidence_requests(case_id, status);

-- 9. Strictly separate Ground Truth table (NEVER queried during inference)
CREATE TABLE IF NOT EXISTS ground_truth (
    gt_id SERIAL PRIMARY KEY,
    entity_type VARCHAR NOT NULL CHECK (entity_type IN ('ACCOUNT', 'TRANSACTION', 'NETWORK')),
    entity_key VARCHAR UNIQUE NOT NULL,
    bank_name VARCHAR NOT NULL,
    account_token VARCHAR,
    transaction_id VARCHAR,
    label VARCHAR NOT NULL CHECK (label IN ('GENUINE', 'MULE', 'COMPROMISED', 'HARD_NEGATIVE')),
    persona VARCHAR,
    pattern_type VARCHAR NOT NULL,
    is_hard_negative BOOLEAN NOT NULL DEFAULT FALSE,
    seed_tag VARCHAR,
    notes TEXT DEFAULT '',
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_gt_label ON ground_truth(label, is_hard_negative);
CREATE INDEX IF NOT EXISTS idx_gt_bank ON ground_truth(bank_name, entity_type);
CREATE INDEX IF NOT EXISTS idx_gt_tx ON ground_truth(transaction_id);
CREATE INDEX IF NOT EXISTS idx_gt_tok ON ground_truth(account_token);
