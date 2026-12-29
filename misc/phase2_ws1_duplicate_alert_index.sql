-- Phase 2 Workstream 1, item 1.4: partial unique index blocking duplicate
-- alert subscriptions.
--
-- STATUS: PENDING AUTHORISATION. Do NOT apply until John authorises the
-- DDL. The application-level duplicate check in
-- services/alert_service.py (_find_duplicate_subscription) already blocks
-- duplicates created through Pulse chat; this index is the database-level
-- backstop so no second active or pending row for the same
-- (email, criteria_type, criteria) can exist even if a row is inserted
-- by another path.
--
-- Apply in the Supabase SQL Editor (Dashboard -> SQL Editor -> New Query).

CREATE UNIQUE INDEX IF NOT EXISTS idx_alert_subs_no_duplicates
    ON public.alert_subscriptions (email, criteria_type, criteria)
    WHERE status IN ('active', 'pending');
