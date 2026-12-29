-- misc/phase2_ws5_rate_limit_counters.sql
-- ─────────────────────────────────────────────────────────────────
-- STATUS: PENDING AUTHORISATION. Do NOT apply until John authorises
-- the DDL. This file is included with the Phase 2 Workstream 5 pull
-- request for review only.
--
-- What it does: adds the rate_limit_counters table that
-- services/rate_limiter.py uses as the shared store for session
-- issuance and chat rate limits, so the limits are enforced as
-- stated with two workers and survive a redeploy (Phase 2 WS5, G1).
-- Until this table exists the limiter falls back to per-worker
-- memory, which is the previous behaviour, so chat keeps working.
--
-- Apply: run this file in the Supabase SQL editor (or psql) against
-- the production project. It is idempotent: re-running it changes
-- nothing. No existing table is altered and no data is deleted.
--
-- Pruning: stale rows (daily_reset_at in the past and no recent
-- minute hits) are small and bounded by session churn; a scheduled
-- job may delete them, e.g.
--   DELETE FROM rate_limit_counters
--   WHERE daily_reset_at < extract(epoch FROM now()) - 86400
--     AND (minute_hits IS NULL OR jsonb_array_length(minute_hits) = 0);
-- ─────────────────────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS rate_limit_counters (
    key TEXT PRIMARY KEY,
    minute_hits JSONB NOT NULL DEFAULT '[]'::jsonb,
    daily_count INT NOT NULL DEFAULT 0,
    daily_reset_at DOUBLE PRECISION NOT NULL DEFAULT 0
);

-- No RLS is enabled on this table on purpose: the service role reads
-- and writes it, and it is never exposed through the REST API.
-- (Consistent with the audit tables, which have RLS disabled and are
-- not exposed via the REST API.)
