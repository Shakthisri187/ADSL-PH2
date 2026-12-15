-- Additive Phase 10 Migration (non-destructive):
-- Adds portal sharing metadata columns on CENTRAL.reports for Ops Dashboard -> Evidence Portal workflow.

ALTER TABLE reports ADD COLUMN IF NOT EXISTS shared_to_portal BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE reports ADD COLUMN IF NOT EXISTS shared_at TIMESTAMP;
ALTER TABLE reports ADD COLUMN IF NOT EXISTS shared_by VARCHAR;

CREATE INDEX IF NOT EXISTS idx_reports_shared ON reports(shared_to_portal, shared_at DESC);
