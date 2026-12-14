-- Additive Phase 5 Coordinator Migration:
-- Bayesian per-account beliefs, coordinated v2 decisions with per-stage latency,
-- and RL/Bandit experience history.

-- 1. Sequential Per-Account Bayesian Belief Store
CREATE TABLE IF NOT EXISTS account_bayesian_beliefs (
    account_token VARCHAR PRIMARY KEY,
    bank_name VARCHAR NOT NULL,
    alpha DOUBLE PRECISION NOT NULL DEFAULT 1.0 CHECK (alpha > 0),
    beta DOUBLE PRECISION NOT NULL DEFAULT 19.0 CHECK (beta > 0),
    belief_mean DOUBLE PRECISION NOT NULL DEFAULT 0.05 CHECK (belief_mean >= 0.0 AND belief_mean <= 1.0),
    belief_confidence DOUBLE PRECISION NOT NULL DEFAULT 0.0 CHECK (belief_confidence >= 0.0 AND belief_confidence <= 1.0),
    predicted_role VARCHAR NOT NULL DEFAULT 'normal' CHECK (predicted_role IN ('mule', 'victim', 'unwitting', 'normal')),
    evidence_count INTEGER NOT NULL DEFAULT 0,
    evidence_log JSONB NOT NULL DEFAULT '[]'::jsonb,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_bayesian_belief_mean ON account_bayesian_beliefs(belief_mean DESC);

-- 2. Coordinated Phase 5 Transaction Decisions (per-hop + cumulative chain + stage latencies)
CREATE TABLE IF NOT EXISTS coordinator_v2_decisions (
    decision_id VARCHAR PRIMARY KEY,
    transaction_id VARCHAR UNIQUE NOT NULL,
    correlation_id VARCHAR,
    chain_id VARCHAR,
    chain_hop_index INTEGER NOT NULL DEFAULT 0,
    sender_token VARCHAR NOT NULL,
    receiver_token VARCHAR NOT NULL,
    source_bank VARCHAR NOT NULL,
    destination_bank VARCHAR NOT NULL,
    amount BIGINT NOT NULL CHECK (amount > 0),
    bank_prob DOUBLE PRECISION NOT NULL,
    bank_conformal_label VARCHAR NOT NULL,
    graph_risk DOUBLE PRECISION NOT NULL,
    anomaly_signal DOUBLE PRECISION NOT NULL,
    predicted_sender_role VARCHAR NOT NULL,
    predicted_receiver_role VARCHAR NOT NULL,
    meta_prob DOUBLE PRECISION NOT NULL,
    meta_conformal_label VARCHAR NOT NULL,
    sender_belief DOUBLE PRECISION NOT NULL,
    receiver_belief DOUBLE PRECISION NOT NULL,
    sender_confidence DOUBLE PRECISION NOT NULL,
    receiver_confidence DOUBLE PRECISION NOT NULL,
    hop_score DOUBLE PRECISION NOT NULL,
    cumulative_chain_score DOUBLE PRECISION NOT NULL,
    policy_action VARCHAR NOT NULL CHECK (policy_action IN ('ALLOW', 'CHALLENGE', 'WATCH', 'LIEN', 'HONEYPOT')),
    derived_risk_level VARCHAR NOT NULL,
    policy_source VARCHAR NOT NULL,
    latency_breakdown_ms JSONB NOT NULL DEFAULT '{}'::jsonb,
    total_latency_ms DOUBLE PRECISION NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_coord_v2_chain ON coordinator_v2_decisions(chain_id, chain_hop_index);
CREATE INDEX IF NOT EXISTS idx_coord_v2_tokens ON coordinator_v2_decisions(sender_token, receiver_token, created_at DESC);

-- 3. Contextual Bandit & PPO Policy Experience Store
CREATE TABLE IF NOT EXISTS coordinator_policy_experiences (
    exp_id SERIAL PRIMARY KEY,
    transaction_id VARCHAR NOT NULL,
    policy_source VARCHAR NOT NULL,
    state_vector JSONB NOT NULL,
    action VARCHAR NOT NULL CHECK (action IN ('ALLOW', 'CHALLENGE', 'WATCH', 'LIEN', 'HONEYPOT')),
    reward DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    outcome_metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_coord_exp_tx ON coordinator_policy_experiences(transaction_id);
