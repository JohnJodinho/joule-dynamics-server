-- Stage 2 Phase 11, RET-01 + DAT-04 + DAT-06 + DAT-08: get_dashboard_kpis
-- returns only the real_estate block.
--
-- RET-01: the pricing and leads blocks are removed. The products, leads,
-- lead_targets, price_history, price_alerts and clients tables are retired;
-- no KPI block may read them. The 7 argument signature is kept exactly,
-- so RealEstatePage.tsx and the backend /dashboard/kpis route keep working.
--
-- DAT-04: the zero argument overload is dropped, so only the 7 argument
-- form exists and a no-arg call is no longer ambiguous (Postgres 42725 /
-- PostgREST PGRST203). Live 28 Dec 2026 the zero-arg overload was already
-- gone; this DROP IF EXISTS makes the migration self-contained.
--
-- DAT-06 + DAT-08: rate_changes_7d no longer uses a correlated subquery
-- per row, and no longer compares rows across different stay_dates.
-- It is the proper per-stay_date count: a window function LAG over
-- (property_id, stay_date) ordered by created_at, counting rows in the
-- last 7 days whose rate differs from the previous observation of the
-- same stay_date. spikes_7d counts distinct (property_id, stay_date)
-- spike events from v_rate_volatility, so one event is counted once
-- instead of once per scrape that observed it.
--
-- DAT-04 label basis: the real_estate block also returns total_properties
-- (every row in properties, unfiltered) and properties_reporting_7d
-- (distinct properties with a rate_history row in the last 7 days), so
-- the page can state what its tracked count is out of. Live 28 Dec 2026:
-- total 75, reporting 59.
--
-- DAT-08 window table (backend/config.py RATE_WINDOW_DAYS): the KPI
-- window here is rate changes 7 days, matching the table.

DROP FUNCTION IF EXISTS public.get_dashboard_kpis();

DROP FUNCTION IF EXISTS public.get_dashboard_kpis(text, text, integer, boolean, uuid[], date, date);

CREATE OR REPLACE FUNCTION public.get_dashboard_kpis(
  p_market        TEXT     DEFAULT NULL,
  p_platform      TEXT     DEFAULT NULL,
  p_bedrooms      INTEGER  DEFAULT NULL,
  p_is_active     BOOLEAN  DEFAULT NULL,
  p_property_ids  UUID[]   DEFAULT NULL,
  p_start_date    DATE     DEFAULT NULL,
  p_end_date      DATE     DEFAULT NULL
)
RETURNS json
LANGUAGE sql
SECURITY DEFINER
AS $function$
  WITH target_props AS (
    SELECT DISTINCT p.id, p.market, p.platform, p.bedrooms, p.is_active
    FROM properties p
    WHERE (p_market       IS NULL OR p.market    = p_market)
      AND (p_platform     IS NULL OR p.platform  = p_platform)
      AND (p_bedrooms     IS NULL OR p.bedrooms  = p_bedrooms)
      AND (p_is_active    IS NULL OR p.is_active = p_is_active)
      AND (p_property_ids IS NULL OR p.id        = ANY(p_property_ids))
  ),
  latest_scrape AS (
    SELECT DISTINCT ON (rh.property_id)
      rh.property_id,
      rh.is_available,
      rh.nightly_rate
    FROM rate_history rh
    JOIN target_props tp ON tp.id = rh.property_id
    ORDER BY rh.property_id, rh.created_at DESC
  ),
  -- DAT-06 + DAT-08: proper per-stay_date change series. One row per
  -- observation of a stay_date, with the previous observation's rate.
  change_series AS (
    SELECT rh.property_id,
      rh.nightly_rate,
      LAG(rh.nightly_rate) OVER (
        PARTITION BY rh.property_id, date(rh.stay_date)
        ORDER BY rh.created_at
      ) AS prev_rate
    FROM rate_history rh
    JOIN target_props tp ON tp.id = rh.property_id
    WHERE rh.created_at >= NOW() - INTERVAL '7 days'
      AND rh.nightly_rate IS NOT NULL
  )
  SELECT json_build_object(
    'real_estate', json_build_object(
      -- Properties Tracked (exact count from target_props)
      'properties_tracked',     (SELECT COUNT(*) FROM target_props),

      -- Basis for the tracked count (DAT-04 label)
      'total_properties',       (SELECT COUNT(*) FROM properties),
      'properties_reporting_7d', (
        SELECT COUNT(DISTINCT property_id) FROM rate_history
        WHERE created_at >= NOW() - INTERVAL '7 days'
      ),

      -- Live Availability Breakdown
      'available_count',        (SELECT COUNT(*) FROM latest_scrape WHERE is_available = true),
      'unavailable_count',      (SELECT COUNT(*) FROM latest_scrape WHERE is_available = false OR is_available IS NULL),
      'availability_rate_pct',  (
        SELECT ROUND(
          (COUNT(*) FILTER (WHERE is_available = true)::numeric / NULLIF(COUNT(*), 0)::numeric) * 100.0,
          2
        )
        FROM latest_scrape
      ),

      -- Rate Changes 7d (proper per-stay_date count, window function)
      'rate_changes_7d', (
        SELECT COUNT(*) FROM change_series
        WHERE prev_rate IS NOT NULL AND nightly_rate <> prev_rate
      ),

      -- Spikes 7d (distinct (property, stay_date) events, >= 25% deviation)
      'spikes_7d', (
        SELECT COUNT(DISTINCT (v.property_id, date(v.stay_date)))
        FROM v_rate_volatility v
        JOIN target_props tp ON tp.id = v.property_id
        WHERE ABS(v.pct_above_trailing_avg) >= 25
          AND v.recorded_at >= NOW() - INTERVAL '7 days'
          AND (p_start_date IS NULL OR v.stay_date >= p_start_date)
          AND (p_end_date   IS NULL OR v.stay_date <= p_end_date)
      ),

      'tracking_since',     (SELECT MIN(created_at) FROM properties),
      'last_scrape_status', (
        SELECT COALESCE(json_object_agg(platform, last_status), '{}'::json)
        FROM v_scrape_health
        WHERE job_type = 'REAL_ESTATE_MONITOR'
      )
    )
  );
$function$;

-- Permissions
GRANT EXECUTE ON FUNCTION public.get_dashboard_kpis(TEXT, TEXT, INTEGER, BOOLEAN, UUID[], DATE, DATE) TO anon;
