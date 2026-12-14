-- Additive Phase 4 Money-Safety Layer Migration (non-destructive)
-- Safe to run on sbi_db, axis_db, iob_db, and adsl_test_db.

-- 1. Extend ledger_entries bucket constraint to support INTERNAL_SUSPENSE and SHADOW_LEDGER
ALTER TABLE ledger_entries DROP CONSTRAINT IF EXISTS ledger_entries_ledger_bucket_check;
ALTER TABLE ledger_entries
    ADD CONSTRAINT ledger_entries_ledger_bucket_check
    CHECK (ledger_bucket IN (
        'AVAILABLE',
        'HOLD_ESCROW',
        'INTERNAL_SUSPENSE',
        'SETTLEMENT_CLEARING',
        'SHADOW_HONEYPOT',
        'SHADOW_LEDGER'
    ));

-- 2. Extend accounts with explicit watch credit-with-lien & honeypot illusory balances
ALTER TABLE accounts ADD COLUMN IF NOT EXISTS watch_credited_balance BIGINT NOT NULL DEFAULT 0;
ALTER TABLE accounts ADD COLUMN IF NOT EXISTS honeypot_illusory_balance BIGINT NOT NULL DEFAULT 0;
ALTER TABLE accounts ADD COLUMN IF NOT EXISTS is_honeypot_trapped BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE accounts ADD COLUMN IF NOT EXISTS account_lien_blocked BOOLEAN NOT NULL DEFAULT FALSE;

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'chk_accounts_watch_credited_nonneg') THEN
        ALTER TABLE accounts ADD CONSTRAINT chk_accounts_watch_credited_nonneg CHECK (watch_credited_balance >= 0);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'chk_accounts_hp_illusory_nonneg') THEN
        ALTER TABLE accounts ADD CONSTRAINT chk_accounts_hp_illusory_nonneg CHECK (honeypot_illusory_balance >= 0);
    END IF;
END $$;

-- 3. Extend lien_holds with suspense, receiver, exposure cap, learned duration & control locks
ALTER TABLE lien_holds ADD COLUMN IF NOT EXISTS suspense_account_id VARCHAR;
ALTER TABLE lien_holds ADD COLUMN IF NOT EXISTS receiver_bank VARCHAR;
ALTER TABLE lien_holds ADD COLUMN IF NOT EXISTS receiver_account_id VARCHAR;
ALTER TABLE lien_holds ADD COLUMN IF NOT EXISTS hold_scope VARCHAR NOT NULL DEFAULT 'TRANSACTION';
ALTER TABLE lien_holds ADD COLUMN IF NOT EXISTS max_exposure_cap BIGINT;
ALTER TABLE lien_holds ADD COLUMN IF NOT EXISTS watch_duration_seconds INTEGER;
ALTER TABLE lien_holds ADD COLUMN IF NOT EXISTS blocks_withdrawal BOOLEAN NOT NULL DEFAULT TRUE;
ALTER TABLE lien_holds ADD COLUMN IF NOT EXISTS blocks_transfer BOOLEAN NOT NULL DEFAULT TRUE;
ALTER TABLE lien_holds ADD COLUMN IF NOT EXISTS control_owner VARCHAR NOT NULL DEFAULT 'CONTROL_SERVICE';

CREATE INDEX IF NOT EXISTS idx_lien_holds_active_expiry
    ON lien_holds(expires_at)
    WHERE status IN ('HELD', 'HELD_WATCH', 'HELD_SHADOW');

-- 4. Extend honeypot_sessions with target receiver account (within-bank or cross-bank trap)
ALTER TABLE honeypot_sessions ADD COLUMN IF NOT EXISTS target_account_id VARCHAR;
ALTER TABLE honeypot_sessions ADD COLUMN IF NOT EXISTS target_bank VARCHAR;
ALTER TABLE honeypot_sessions ADD COLUMN IF NOT EXISTS illusory_balance BIGINT NOT NULL DEFAULT 0;

-- 5. Dedicated Shadow Ledger (attacker onward attempts routed here; real balances NEVER change)
CREATE TABLE IF NOT EXISTS shadow_ledger_entries (
    shadow_entry_id VARCHAR PRIMARY KEY,
    honeypot_session_id VARCHAR NOT NULL,
    transaction_id VARCHAR NOT NULL,
    sender_account_id VARCHAR NOT NULL,
    sender_bank VARCHAR NOT NULL,
    receiver_account_id VARCHAR NOT NULL,
    receiver_bank VARCHAR NOT NULL,
    amount BIGINT NOT NULL CHECK (amount > 0),
    channel VARCHAR NOT NULL,
    simulated_sender_balance_after BIGINT NOT NULL CHECK (simulated_sender_balance_after >= 0),
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_shadow_ledger_acc ON shadow_ledger_entries(sender_account_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_shadow_ledger_session ON shadow_ledger_entries(honeypot_session_id);

-- 6. Immutable append-only state-transition log for every LIEN / WATCH / HONEYPOT state change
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
CREATE INDEX IF NOT EXISTS idx_safety_trans_tx ON safety_state_transitions(transaction_id, created_at ASC);
CREATE INDEX IF NOT EXISTS idx_safety_trans_hold ON safety_state_transitions(hold_id, created_at ASC);

CREATE OR REPLACE FUNCTION prevent_safety_transition_mutation()
RETURNS TRIGGER AS $$
BEGIN
    RAISE EXCEPTION 'safety_state_transitions is immutable: UPDATE and DELETE are forbidden';
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_safety_transitions_immutable ON safety_state_transitions;
CREATE TRIGGER trg_safety_transitions_immutable
BEFORE UPDATE OR DELETE ON safety_state_transitions
FOR EACH ROW EXECUTE FUNCTION prevent_safety_transition_mutation();
