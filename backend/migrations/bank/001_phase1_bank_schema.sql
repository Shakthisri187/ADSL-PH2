-- Additive Phase 1 Bank Schema Migration (non-destructive)
-- Safe to run on existing sbi_db, axis_db, and iob_db instances.

-- 1. Customers table (KYC tier, age band, occupation, city, persona)
CREATE TABLE IF NOT EXISTS customers (
    customer_id VARCHAR PRIMARY KEY,
    full_name VARCHAR NOT NULL,
    kyc_tier VARCHAR NOT NULL DEFAULT 'FULL_KYC',
    age_band VARCHAR NOT NULL DEFAULT '26_35',
    occupation VARCHAR NOT NULL DEFAULT 'Salaried Employee',
    city VARCHAR NOT NULL DEFAULT 'Chennai',
    persona VARCHAR NOT NULL DEFAULT 'salaried',
    segment VARCHAR NOT NULL DEFAULT 'RETAIL',
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_customers_persona ON customers(persona);
CREATE INDEX IF NOT EXISTS idx_customers_city ON customers(city);

-- 2. Extend existing accounts table additively (preserve existing rows & constraints)
ALTER TABLE accounts ADD COLUMN IF NOT EXISTS customer_id VARCHAR;
ALTER TABLE accounts ADD COLUMN IF NOT EXISTS persona VARCHAR;
ALTER TABLE accounts ADD COLUMN IF NOT EXISTS kyc_tier VARCHAR NOT NULL DEFAULT 'FULL_KYC';
ALTER TABLE accounts ADD COLUMN IF NOT EXISTS held_balance BIGINT NOT NULL DEFAULT 0;
ALTER TABLE accounts ADD COLUMN IF NOT EXISTS is_dormant BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE accounts ADD COLUMN IF NOT EXISTS opened_at TIMESTAMP;
ALTER TABLE accounts ADD COLUMN IF NOT EXISTS last_activity_at TIMESTAMP;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint WHERE conname = 'chk_accounts_held_balance_nonneg'
    ) THEN
        ALTER TABLE accounts ADD CONSTRAINT chk_accounts_held_balance_nonneg CHECK (held_balance >= 0);
    END IF;
END $$;

CREATE INDEX IF NOT EXISTS idx_accounts_customer_id ON accounts(customer_id);
CREATE INDEX IF NOT EXISTS idx_accounts_persona ON accounts(persona);
CREATE INDEX IF NOT EXISTS idx_accounts_dormant ON accounts(is_dormant);

-- 3. Devices table
CREATE TABLE IF NOT EXISTS devices (
    device_id VARCHAR PRIMARY KEY,
    account_id VARCHAR NOT NULL REFERENCES accounts(account_id) ON DELETE CASCADE,
    device_fingerprint VARCHAR NOT NULL,
    device_type VARCHAR NOT NULL,
    os_family VARCHAR NOT NULL DEFAULT 'Android',
    ip_prefix VARCHAR NOT NULL DEFAULT '103.21.0.0/16',
    is_trusted BOOLEAN NOT NULL DEFAULT TRUE,
    first_seen_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    last_seen_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_devices_account ON devices(account_id);
CREATE INDEX IF NOT EXISTS idx_devices_fp ON devices(device_fingerprint);

-- 4. Extend existing transactions table additively
ALTER TABLE transactions ADD COLUMN IF NOT EXISTS channel VARCHAR;
ALTER TABLE transactions ADD COLUMN IF NOT EXISTS ts TIMESTAMP;
ALTER TABLE transactions ADD COLUMN IF NOT EXISTS counterpart_token VARCHAR;
ALTER TABLE transactions ADD COLUMN IF NOT EXISTS device_id VARCHAR;
ALTER TABLE transactions ADD COLUMN IF NOT EXISTS lifecycle_state VARCHAR NOT NULL DEFAULT 'SETTLED';
ALTER TABLE transactions ADD COLUMN IF NOT EXISTS correlation_id VARCHAR;
ALTER TABLE transactions ADD COLUMN IF NOT EXISTS persona_scenario VARCHAR;
ALTER TABLE transactions ADD COLUMN IF NOT EXISTS seed_tag VARCHAR;

CREATE INDEX IF NOT EXISTS idx_txn_ts_col ON transactions(ts DESC);
CREATE INDEX IF NOT EXISTS idx_txn_counterpart_token ON transactions(counterpart_token);
CREATE INDEX IF NOT EXISTS idx_txn_lifecycle_state ON transactions(lifecycle_state);
CREATE INDEX IF NOT EXISTS idx_txn_seed_tag ON transactions(seed_tag);

-- 5. Rolling per-account behavior profile (no fraud labels or hand-coded risk scores)
CREATE TABLE IF NOT EXISTS account_behavior_profile (
    account_id VARCHAR PRIMARY KEY REFERENCES accounts(account_id) ON DELETE CASCADE,
    bank_name VARCHAR NOT NULL,
    tx_count_total INTEGER NOT NULL DEFAULT 0,
    tx_count_24h INTEGER NOT NULL DEFAULT 0,
    tx_count_7d INTEGER NOT NULL DEFAULT 0,
    tx_count_30d INTEGER NOT NULL DEFAULT 0,
    sent_count INTEGER NOT NULL DEFAULT 0,
    received_count INTEGER NOT NULL DEFAULT 0,
    total_sent BIGINT NOT NULL DEFAULT 0 CHECK (total_sent >= 0),
    total_received BIGINT NOT NULL DEFAULT 0 CHECK (total_received >= 0),
    rolling_avg_amount DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    rolling_m2_amount DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    rolling_std_amount DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    rolling_max_amount BIGINT NOT NULL DEFAULT 0,
    avg_pass_through_seconds DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    fan_in_unique INTEGER NOT NULL DEFAULT 0,
    fan_out_unique INTEGER NOT NULL DEFAULT 0,
    distinct_counterpart_count INTEGER NOT NULL DEFAULT 0,
    distinct_device_count INTEGER NOT NULL DEFAULT 0,
    night_tx_count INTEGER NOT NULL DEFAULT 0,
    night_tx_ratio DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    upi_count INTEGER NOT NULL DEFAULT 0,
    upi_ratio DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    cash_like_count INTEGER NOT NULL DEFAULT 0,
    cash_like_ratio DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    cross_bank_count INTEGER NOT NULL DEFAULT 0,
    cross_bank_ratio DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    seen_counterparts JSONB NOT NULL DEFAULT '[]'::jsonb,
    seen_senders JSONB NOT NULL DEFAULT '[]'::jsonb,
    seen_receivers JSONB NOT NULL DEFAULT '[]'::jsonb,
    seen_devices JSONB NOT NULL DEFAULT '[]'::jsonb,
    last_inflow_ts TIMESTAMP,
    last_tx_ts TIMESTAMP,
    last_channel VARCHAR,
    last_counterpart_token VARCHAR,
    last_device_id VARCHAR,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_abp_bank ON account_behavior_profile(bank_name);
CREATE INDEX IF NOT EXISTS idx_abp_last_tx ON account_behavior_profile(last_tx_ts DESC);

-- 6. Lien & Watch holds (timeout defaults to refund)
CREATE TABLE IF NOT EXISTS lien_holds (
    hold_id VARCHAR PRIMARY KEY,
    transaction_id VARCHAR NOT NULL,
    account_id VARCHAR NOT NULL REFERENCES accounts(account_id) ON DELETE CASCADE,
    bank_name VARCHAR NOT NULL,
    amount BIGINT NOT NULL CHECK (amount > 0),
    hold_type VARCHAR NOT NULL CHECK (hold_type IN ('LIEN', 'WATCH', 'HONEYPOT')),
    status VARCHAR NOT NULL DEFAULT 'HELD',
    expires_at TIMESTAMP NOT NULL,
    resolved_at TIMESTAMP,
    resolution_reason TEXT,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_lien_holds_acc_status ON lien_holds(account_id, status);
CREATE INDEX IF NOT EXISTS idx_lien_holds_expiry ON lien_holds(expires_at) WHERE status IN ('HELD', 'HELD_WATCH', 'HELD_SHADOW');
CREATE INDEX IF NOT EXISTS idx_lien_holds_tx ON lien_holds(transaction_id);

-- 7. Double-entry ledger entries (conserves funds per tx_group_id)
CREATE TABLE IF NOT EXISTS ledger_entries (
    entry_id VARCHAR PRIMARY KEY,
    transaction_id VARCHAR NOT NULL,
    tx_group_id VARCHAR NOT NULL,
    account_id VARCHAR NOT NULL,
    bank_name VARCHAR NOT NULL,
    entry_side VARCHAR NOT NULL CHECK (entry_side IN ('DEBIT', 'CREDIT')),
    ledger_bucket VARCHAR NOT NULL CHECK (ledger_bucket IN ('AVAILABLE', 'HOLD_ESCROW', 'SETTLEMENT_CLEARING', 'SHADOW_HONEYPOT')),
    amount BIGINT NOT NULL CHECK (amount > 0),
    balance_after BIGINT NOT NULL CHECK (balance_after >= 0),
    currency VARCHAR NOT NULL DEFAULT 'INR',
    description TEXT,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_ledger_tx ON ledger_entries(transaction_id);
CREATE INDEX IF NOT EXISTS idx_ledger_group ON ledger_entries(tx_group_id);
CREATE INDEX IF NOT EXISTS idx_ledger_acc_ts ON ledger_entries(account_id, created_at DESC);

-- 8. Honeypot sessions
CREATE TABLE IF NOT EXISTS honeypot_sessions (
    session_id VARCHAR PRIMARY KEY,
    transaction_id VARCHAR NOT NULL,
    account_id VARCHAR NOT NULL REFERENCES accounts(account_id) ON DELETE CASCADE,
    bank_name VARCHAR NOT NULL,
    counterpart_token VARCHAR,
    diverted_amount BIGINT NOT NULL CHECK (diverted_amount >= 0),
    status VARCHAR NOT NULL DEFAULT 'HELD_SHADOW',
    expires_at TIMESTAMP NOT NULL,
    telemetry JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    closed_at TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_honeypot_acc ON honeypot_sessions(account_id, status);
CREATE INDEX IF NOT EXISTS idx_honeypot_tx ON honeypot_sessions(transaction_id);
