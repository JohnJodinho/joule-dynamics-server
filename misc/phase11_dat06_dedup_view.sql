-- Stage 2 Phase 11, DAT-06: deduped rate history view.
--
-- One row per property per stay_date, the latest observation by created_at.
-- The raw rate_history table stays the audit trail; nothing is deleted.
-- The KPI and the spike counts use this view so each (property, stay_date)
-- is counted once, instead of once per scrape that observed it.
--
-- The unique index on (property_id, stay_date, created_at) supports the
-- view. Verified live 28 Dec 2026 before applying: zero duplicate
-- (property_id, stay_date, created_at) triples, so the index builds.

CREATE OR REPLACE VIEW public.v_rate_history_latest AS
SELECT DISTINCT ON (rh.property_id, rh.stay_date)
  rh.id,
  rh.property_id,
  rh.stay_date,
  rh.nightly_rate,
  rh.is_available,
  rh.currency,
  rh.meta_data,
  rh.created_at,
  rh.updated_at
FROM public.rate_history rh
ORDER BY rh.property_id, rh.stay_date, rh.created_at DESC;

CREATE UNIQUE INDEX ix_rate_history_property_stay_created
  ON public.rate_history (property_id, stay_date, created_at);
