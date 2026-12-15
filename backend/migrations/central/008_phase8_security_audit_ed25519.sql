-- Additive Phase 8 Migration (non-destructive):
-- 1. Append-only immutability trigger on CENTRAL.audit_log + role metadata column
-- 2. Ed25519 public key registry (signing_keys) & signed_artifacts registry
-- 3. Cryptographic signature & model-version hash extensions on reports & coordinator_v2_decisions
-- 4. Evidence-request workflow extensions on evidence_requests

-- 1. Audit log role tracking & PostgreSQL immutability trigger
ALTER TABLE audit_log ADD COLUMN IF NOT EXISTS actor_role VARCHAR NOT NULL DEFAULT 'system';
CREATE INDEX IF NOT EXISTS idx_audit_log_created ON audit_log(audit_id DESC);
CREATE INDEX IF NOT EXISTS idx_audit_log_role_action ON audit_log(actor_role, action);

CREATE OR REPLACE FUNCTION prevent_audit_log_mutation()
RETURNS TRIGGER AS $$
BEGIN
    RAISE EXCEPTION 'CENTRAL.audit_log is strictly append-only; % is forbidden', TG_OP;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_prevent_audit_log_mutation ON audit_log;
CREATE TRIGGER trg_prevent_audit_log_mutation
BEFORE UPDATE OR DELETE ON audit_log
FOR EACH ROW EXECUTE FUNCTION prevent_audit_log_mutation();

-- 2. Ed25519 public key registry (private key kept outside DB in env / backend/.keys/*.pem)
CREATE TABLE IF NOT EXISTS signing_keys (
    key_id VARCHAR PRIMARY KEY,
    algorithm VARCHAR NOT NULL DEFAULT 'Ed25519',
    public_key_pem TEXT NOT NULL,
    public_key_sha256 VARCHAR NOT NULL,
    status VARCHAR NOT NULL DEFAULT 'ACTIVE' CHECK (status IN ('ACTIVE', 'RETIRED')),
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 3. Ed25519 Signed Artifacts (reports, model assessments, evidence bundles)
CREATE TABLE IF NOT EXISTS signed_artifacts (
    signature_id VARCHAR PRIMARY KEY,
    artifact_type VARCHAR NOT NULL CHECK (artifact_type IN ('REPORT', 'MODEL_ASSESSMENT', 'EVIDENCE_BUNDLE')),
    artifact_id VARCHAR NOT NULL,
    key_id VARCHAR NOT NULL REFERENCES signing_keys(key_id),
    signer_actor VARCHAR NOT NULL,
    signer_role VARCHAR NOT NULL DEFAULT 'system',
    payload_sha256 VARCHAR NOT NULL,
    pdf_sha256 VARCHAR,
    model_version_hashes JSONB NOT NULL DEFAULT '{}'::jsonb,
    signature_b64 TEXT NOT NULL,
    canonical_payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_signed_artifacts_lookup ON signed_artifacts(artifact_type, artifact_id, created_at DESC);

-- 4. Signed forensic report extensions on CENTRAL.reports
ALTER TABLE reports ADD COLUMN IF NOT EXISTS signature_id VARCHAR;
ALTER TABLE reports ADD COLUMN IF NOT EXISTS payload_sha256 VARCHAR;
ALTER TABLE reports ADD COLUMN IF NOT EXISTS pdf_sha256 VARCHAR;
ALTER TABLE reports ADD COLUMN IF NOT EXISTS signature_b64 TEXT;
ALTER TABLE reports ADD COLUMN IF NOT EXISTS signing_key_id VARCHAR;
ALTER TABLE reports ADD COLUMN IF NOT EXISTS model_version_hashes JSONB NOT NULL DEFAULT '{}'::jsonb;

-- 5. Model-version hash & signature tracking on coordinator_v2_decisions
ALTER TABLE coordinator_v2_decisions ADD COLUMN IF NOT EXISTS model_version_hashes JSONB NOT NULL DEFAULT '{}'::jsonb;
ALTER TABLE coordinator_v2_decisions ADD COLUMN IF NOT EXISTS assessment_signature_id VARCHAR;
ALTER TABLE coordinator_v2_decisions ADD COLUMN IF NOT EXISTS assessment_signature_b64 TEXT;

-- 6. Evidence-request workflow extensions on CENTRAL.evidence_requests
ALTER TABLE evidence_requests ADD COLUMN IF NOT EXISTS requested_by_role VARCHAR NOT NULL DEFAULT 'investigator';
ALTER TABLE evidence_requests ADD COLUMN IF NOT EXISTS answered_by VARCHAR;
ALTER TABLE evidence_requests ADD COLUMN IF NOT EXISTS answered_by_role VARCHAR;
ALTER TABLE evidence_requests ADD COLUMN IF NOT EXISTS question_notes TEXT NOT NULL DEFAULT '';
ALTER TABLE evidence_requests ADD COLUMN IF NOT EXISTS answer_notes TEXT NOT NULL DEFAULT '';
ALTER TABLE evidence_requests ADD COLUMN IF NOT EXISTS bundle_signature_id VARCHAR;
ALTER TABLE evidence_requests ADD COLUMN IF NOT EXISTS bundle_payload_sha256 VARCHAR;
ALTER TABLE evidence_requests ADD COLUMN IF NOT EXISTS bundle_signature_b64 TEXT;
ALTER TABLE evidence_requests ADD COLUMN IF NOT EXISTS updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP;
