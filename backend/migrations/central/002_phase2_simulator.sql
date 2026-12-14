-- Additive Phase 2 Central Simulator Migration (non-destructive)
-- Tracks simulator runs (Manual, Automated, Scenario, Mixed), manual step chains,
-- and adaptive attacker FSM decisions & sender-observable outcomes for replay.

CREATE TABLE IF NOT EXISTS simulator_runs (
    run_id VARCHAR PRIMARY KEY,
    mode VARCHAR NOT NULL CHECK (mode IN ('MANUAL', 'AUTOMATED', 'SCENARIO', 'MIXED')),
    seed INTEGER NOT NULL,
    status VARCHAR NOT NULL DEFAULT 'RUNNING',
    scenario_id VARCHAR,
    scenario_version VARCHAR,
    policy_type VARCHAR,
    config JSONB NOT NULL DEFAULT '{}'::jsonb,
    stats JSONB NOT NULL DEFAULT '{}'::jsonb,
    replay_of_run_id VARCHAR,
    started_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    ended_at TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_sim_runs_mode_ts ON simulator_runs(mode, started_at DESC);

CREATE TABLE IF NOT EXISTS attacker_decisions (
    id SERIAL PRIMARY KEY,
    run_id VARCHAR NOT NULL REFERENCES simulator_runs(run_id) ON DELETE CASCADE,
    step_idx INTEGER NOT NULL,
    hop_idx INTEGER NOT NULL,
    fsm_state VARCHAR NOT NULL,
    scenario_id VARCHAR NOT NULL,
    policy_type VARCHAR NOT NULL,
    action_chosen VARCHAR NOT NULL,
    parameters_used JSONB NOT NULL DEFAULT '{}'::jsonb,
    transaction_id VARCHAR,
    observable_outcome VARCHAR NOT NULL,
    reward DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_att_dec_run ON attacker_decisions(run_id, step_idx);

CREATE TABLE IF NOT EXISTS manual_chains (
    chain_id VARCHAR PRIMARY KEY,
    hops JSONB NOT NULL DEFAULT '[]'::jsonb,
    current_hop_idx INTEGER NOT NULL DEFAULT 0,
    status VARCHAR NOT NULL DEFAULT 'ACTIVE',
    step_results JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);
