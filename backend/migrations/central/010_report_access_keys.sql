-- Additive migration: per-report random access key verification hash (Argon2id),
-- AES-256-GCM encrypted copy (server-side master key, admin reveal only), and masked display.

ALTER TABLE reports ADD COLUMN IF NOT EXISTS access_key_hash TEXT;
ALTER TABLE reports ADD COLUMN IF NOT EXISTS access_key_encrypted TEXT;
ALTER TABLE reports ADD COLUMN IF NOT EXISTS access_key_masked VARCHAR(64);
