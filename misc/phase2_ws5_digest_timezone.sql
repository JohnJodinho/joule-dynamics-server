-- misc/phase2_ws5_digest_timezone.sql
-- ─────────────────────────────────────────────────────────────────
-- STATUS: PENDING AUTHORISATION. Do NOT apply until John authorises
-- the DDL. This file is included with the Phase 2 Workstream 5 pull
-- request for review only.
--
-- What it does: adds the subscriber_timezone column to
-- alert_subscriptions (Phase 2 WS5, G3), defaulting to Africa/Lagos,
-- and backfills legacy digest rows with a NULL digest_hour to the
-- default 08:00 UTC, so they are sent instead of skipped forever.
-- The application code tolerates the column being missing and
-- backfills NULL hours at run time, so this migration is a
-- persistence of behaviour the code already performs, not a
-- prerequisite for it.
--
-- Apply: run this file in the Supabase SQL editor (or psql) against
-- the production project. It is idempotent: re-running it changes
-- nothing. No existing column is altered and no row is deleted.
-- ─────────────────────────────────────────────────────────────────

ALTER TABLE alert_subscriptions
    ADD COLUMN IF NOT EXISTS subscriber_timezone TEXT DEFAULT 'Africa/Lagos';

UPDATE alert_subscriptions
    SET digest_hour = 8
    WHERE criteria_type = 'digest'
      AND status = 'active'
      AND confirmed = true
      AND digest_hour IS NULL;
