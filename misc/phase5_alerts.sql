-- Phase 5 alerts migration. DO NOT APPLY without John's approval naming
-- this exact DDL. Apply before merging the Phase 5 backend PR, because the
-- workers select digest_hour, last_fired_value and needs_attention.
--
-- digest_hour: subscriber chosen digest hour, 0 to 23 UTC (decision 11),
-- stored in a dedicated column, not in the criteria jsonb (decision 13).
-- last_fired_value: value that last fired, so unchanged data does not
-- fire again (ALR-02). needs_attention: set when a row carries an unknown
-- criteria_type (ALR-06).

ALTER TABLE public.alert_subscriptions
    ADD COLUMN IF NOT EXISTS digest_hour SMALLINT
        CHECK (digest_hour IS NULL OR (digest_hour >= 0 AND digest_hour <= 23)),
    ADD COLUMN IF NOT EXISTS last_fired_value JSONB,
    ADD COLUMN IF NOT EXISTS needs_attention BOOLEAN NOT NULL DEFAULT false;

-- The backend reads, inserts, updates and deletes alert_subscriptions
-- through service_role (create, confirm, unsubscribe, evaluate, digest,
-- cleanup). RLS being on with no policies does not grant table privilege,
-- so grant every operation the code uses in this same migration.
GRANT SELECT, INSERT, UPDATE, DELETE ON public.alert_subscriptions TO service_role;
