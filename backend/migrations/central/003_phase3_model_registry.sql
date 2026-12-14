-- Additive Phase 3 Model Registry Extensions (non-destructive)
-- Tracks artifact SHA-256 hash, bank ownership, training window, calibration & conformal settings.

ALTER TABLE model_registry ADD COLUMN IF NOT EXISTS bank_name VARCHAR;
ALTER TABLE model_registry ADD COLUMN IF NOT EXISTS artifact_hash VARCHAR;
ALTER TABLE model_registry ADD COLUMN IF NOT EXISTS training_window_start TIMESTAMP;
ALTER TABLE model_registry ADD COLUMN IF NOT EXISTS training_window_end TIMESTAMP;
ALTER TABLE model_registry ADD COLUMN IF NOT EXISTS calibration_method VARCHAR DEFAULT 'isotonic';
ALTER TABLE model_registry ADD COLUMN IF NOT EXISTS conformal_alpha DOUBLE PRECISION DEFAULT 0.10;
ALTER TABLE model_registry ADD COLUMN IF NOT EXISTS eval_report JSONB NOT NULL DEFAULT '{}'::jsonb;
ALTER TABLE model_registry ADD COLUMN IF NOT EXISTS rolled_back_from VARCHAR;

CREATE INDEX IF NOT EXISTS idx_model_reg_bank_status ON model_registry(bank_name, status, created_at DESC);
