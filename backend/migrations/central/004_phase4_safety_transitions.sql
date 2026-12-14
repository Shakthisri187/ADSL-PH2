-- Additive Phase 4 Central Money-Safety & Shadow Ring-Graph Migration

-- 1. Extend shadow_edges with cross-bank lineage and parent transaction links
ALTER TABLE shadow_edges ADD COLUMN IF NOT EXISTS edge_kind VARCHAR NOT NULL DEFAULT 'DIVERTED_HOP';
ALTER TABLE shadow_edges ADD COLUMN IF NOT EXISTS parent_transaction_id VARCHAR;
ALTER TABLE shadow_edges ADD COLUMN IF NOT EXISTS is_cross_bank BOOLEAN NOT NULL DEFAULT FALSE;
CREATE INDEX IF NOT EXISTS idx_shadow_edges_tokens ON shadow_edges(sender_token, receiver_token, tx_timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_shadow_edges_session ON shadow_edges(honeypot_session_id, tx_timestamp ASC);

-- 2. Consortium-wide immutable state-transition log (cross-bank mirror)
CREATE TABLE IF NOT EXISTS safety_state_transitions (
    transition_id SERIAL PRIMARY KEY,
    event_uid VARCHAR UNIQUE NOT NULL,
    hold_id VARCHAR,
    honeypot_session_id VARCHAR,
    transaction_id VARCHAR NOT NULL,
    bank_name VARCHAR NOT NULL,
    safety_mode VARCHAR NOT NULL CHECK (safety_mode IN ('LIEN', 'WATCH', 'HONEYPOT', 'CONTROL')),
    from_state VARCHAR NOT NULL,
    to_state VARCHAR NOT NULL,
    actor VARCHAR NOT NULL,
    reason TEXT NOT NULL DEFAULT '',
    amount BIGINT NOT NULL DEFAULT 0 CHECK (amount >= 0),
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_central_safety_trans_tx ON safety_state_transitions(transaction_id, created_at ASC);
CREATE INDEX IF NOT EXISTS idx_central_safety_trans_hold ON safety_state_transitions(hold_id, created_at ASC);

CREATE OR REPLACE FUNCTION prevent_central_safety_transition_mutation()
RETURNS TRIGGER AS $$
BEGIN
    RAISE EXCEPTION 'central safety_state_transitions is immutable: UPDATE and DELETE are forbidden';
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_central_safety_transitions_immutable ON safety_state_transitions;
CREATE TRIGGER trg_central_safety_transitions_immutable
BEFORE UPDATE OR DELETE ON safety_state_transitions
FOR EACH ROW EXECUTE FUNCTION prevent_central_safety_transition_mutation();
