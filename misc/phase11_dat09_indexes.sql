-- Stage 2 Phase 11, DAT-09: missing indexes.
--
-- ix_rate_history_stay_date already exists live (proved by the addendum),
-- so it is created IF NOT EXISTS; the other three are new. Recorded in
-- backend/misc/schema.sql from DAT-03.

CREATE INDEX IF NOT EXISTS ix_rate_history_property_created
  ON public.rate_history (property_id, created_at);
CREATE INDEX IF NOT EXISTS ix_rate_history_stay_date
  ON public.rate_history (stay_date);
CREATE INDEX IF NOT EXISTS ix_properties_market
  ON public.properties (market);
CREATE INDEX IF NOT EXISTS ix_properties_is_active
  ON public.properties (is_active);
