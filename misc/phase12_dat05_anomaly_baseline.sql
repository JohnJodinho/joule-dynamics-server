-- Phase 12, DAT-05: get_rate_anomaly_report baseline_avg_rate now
-- reads the dashboard trailing average (latest v_rate_volatility row
-- for the property) instead of averaging raw rate_history rows, so
-- Pulse and the dashboard agree on the same property.
--
-- 6. get_rate_anomaly_report
-- ============================================================================
DROP FUNCTION IF EXISTS public.get_rate_anomaly_report(text, integer, double precision);

CREATE OR REPLACE FUNCTION public.get_rate_anomaly_report(
  p_property_search text,
  p_days integer DEFAULT 30,
  p_deviation_threshold double precision DEFAULT 25.0
)
RETURNS json
LANGUAGE plpgsql
STABLE SECURITY DEFINER
AS $function$
DECLARE
  v_property_id uuid;
  v_property_name text;
  v_market text;
  v_platform text;
  v_is_active boolean;
  v_total_readings integer;
  v_anomaly_count integer;
  v_normal_min numeric;
  v_normal_max numeric;
  v_recent_anomalies json;
  v_trailing_avg numeric;
BEGIN
  -- Resolve property
  SELECT id, name, market, platform, is_active
  INTO v_property_id, v_property_name, v_market, v_platform, v_is_active
  FROM public.properties
  WHERE id::text = p_property_search
     OR LOWER(name) = LOWER(p_property_search)
     OR LOWER(name) LIKE '%' || LOWER(p_property_search) || '%'
  LIMIT 1;

  IF v_property_id IS NULL THEN
    RETURN json_build_object('status', 'error', 'message', 'Property not found: ' || p_property_search);
  END IF;

  -- Total observations in window
  SELECT COUNT(*)
  INTO v_total_readings
  FROM public.rate_history
  WHERE property_id = v_property_id
    AND created_at >= NOW() - (p_days || ' days')::interval
    AND nightly_rate IS NOT NULL;

  -- Phase 12, DAT-05: the baseline is the dashboard's trailing
  -- average, the latest v_rate_volatility row for the property, not
  -- a separate average over raw rate_history rows. Pulse and the
  -- dashboard now agree on the same property. NULL when the view has
  -- no trailing average for the property (fewer than 3 days of
  -- data), exactly as the dashboard shows it.
  SELECT ROUND(trailing_avg_rate::numeric, 2)
  INTO v_trailing_avg
  FROM public.v_rate_volatility
  WHERE property_id = v_property_id
  ORDER BY recorded_at DESC
  LIMIT 1;

  -- Anomalous rows (join on v.id = rh.id)
  SELECT COUNT(*)
  INTO v_anomaly_count
  FROM public.rate_history rh
  JOIN public.v_rate_volatility v ON v.id = rh.id
  WHERE rh.property_id = v_property_id
    AND rh.created_at >= NOW() - (p_days || ' days')::interval
    AND rh.nightly_rate IS NOT NULL
    AND ABS(v.pct_above_trailing_avg) >= p_deviation_threshold;

  -- Normal rate baseline (explicitly qualified rh.nightly_rate)
  SELECT
    ROUND(MIN(rh.nightly_rate)::numeric, 2),
    ROUND(MAX(rh.nightly_rate)::numeric, 2)
  INTO v_normal_min, v_normal_max
  FROM public.rate_history rh
  JOIN public.v_rate_volatility v ON v.id = rh.id
  WHERE rh.property_id = v_property_id
    AND rh.created_at >= NOW() - (p_days || ' days')::interval
    AND rh.nightly_rate IS NOT NULL
    AND ABS(v.pct_above_trailing_avg) < p_deviation_threshold;

  -- Most recent 5 anomalies
  SELECT json_agg(r)
  INTO v_recent_anomalies
  FROM (
    SELECT
      rh.stay_date::date AS stay_date,
      ROUND(rh.nightly_rate::numeric, 2) AS nightly_rate,
      ROUND(v.trailing_avg_rate::numeric, 2) AS trailing_avg_rate,
      ROUND(v.pct_above_trailing_avg::numeric, 2) AS pct_above_trailing_avg,
      rh.created_at AS recorded_at
    FROM public.rate_history rh
    JOIN public.v_rate_volatility v ON v.id = rh.id
    WHERE rh.property_id = v_property_id
      AND rh.created_at >= NOW() - (p_days || ' days')::interval
      AND rh.nightly_rate IS NOT NULL
      AND ABS(v.pct_above_trailing_avg) >= p_deviation_threshold
    ORDER BY rh.created_at DESC
    LIMIT 5
  ) r;

  RETURN json_build_object(
    'status', 'success',
    'property_id', v_property_id,
    'property_name', v_property_name,
    'market', v_market,
    'platform', v_platform,
    'is_active', v_is_active,
    'lookback_days', p_days,
    'deviation_threshold_pct', p_deviation_threshold,
    'baseline_avg_rate', v_trailing_avg,
    'normal_rate_range', json_build_object('min', v_normal_min, 'max', v_normal_max),
    'total_observations', v_total_readings,
    'anomaly_count', v_anomaly_count,
    'anomaly_rate_pct', ROUND((v_anomaly_count::numeric / NULLIF(v_total_readings, 0) * 100.0), 2),
    'recent_anomalies', COALESCE(v_recent_anomalies, '[]'::json)
  );
END;
$function$;

GRANT EXECUTE ON FUNCTION public.get_rate_anomaly_report(text, integer, double precision) TO anon, authenticated, service_role;
