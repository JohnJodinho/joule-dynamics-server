-- Stage 2, Phase 1, SEC-01: revoke anon access to the dashboard views and
-- RPCs, and deny anon all access to alert_subscriptions.
--
-- Project: jd-price-monitor-lead-gen (fzjxcgsfdditrlrgwqhy).
--
-- DO NOT APPLY until the frontend reads the dashboard through the backend
-- routes in backend/routes/v1/real_estate.py (/api/v1/real-estate/dashboard/*)
-- and that frontend is live. The production frontend on main still reads
-- Supabase direct from the browser, so applying this first breaks the live
-- /real-estate and /live-systems pages. Apply it only once the frontend fix
-- is merged and deployed.
--
-- HOW TO APPLY: run this file in the Supabase dashboard SQL editor for the
-- project above. The Supabase Price Monitor connector is read only and
-- cannot apply it. Verify afterwards with the publishable key only: a
-- SELECT on each view below and a call to each RPC below must return an
-- error or empty, while the backend dashboard routes still return data.
--
-- The backend already reads through the service role key after SEC-01
-- (services/supabase_service.py, unified_ingest.py), so this revoke does
-- not affect the backend, the chat tools, ingestion, or the alert workers.
-- get_market_rate_changes has no anon grant live, so it is not listed here.

-- 1. Revoke anon SELECT and the extra grants on the 9 views.
REVOKE SELECT, MAINTAIN, REFERENCES, TRIGGER, TRUNCATE ON TABLE public.v_category_price_index FROM anon;
REVOKE SELECT, MAINTAIN, REFERENCES, TRIGGER, TRUNCATE ON TABLE public.v_price_spread_latest FROM anon;
REVOKE SELECT, MAINTAIN, REFERENCES, TRIGGER, TRUNCATE ON TABLE public.v_price_volatility FROM anon;
REVOKE SELECT, MAINTAIN, REFERENCES, TRIGGER, TRUNCATE ON TABLE public.v_rate_volatility FROM anon;
REVOKE SELECT, MAINTAIN, REFERENCES, TRIGGER, TRUNCATE ON TABLE public.v_recent_alerts FROM anon;
REVOKE SELECT, MAINTAIN, REFERENCES, TRIGGER, TRUNCATE ON TABLE public.v_recent_leads FROM anon;
REVOKE SELECT, MAINTAIN, REFERENCES, TRIGGER, TRUNCATE ON TABLE public.v_recent_prices FROM anon;
REVOKE SELECT, MAINTAIN, REFERENCES, TRIGGER, TRUNCATE ON TABLE public.v_recent_runs FROM anon;
REVOKE SELECT, MAINTAIN, REFERENCES, TRIGGER, TRUNCATE ON TABLE public.v_scrape_health FROM anon;

-- 2. Revoke anon EXECUTE on the 19 RPCs. Signatures are the live ones,
-- checked 24 Dec 2026.
REVOKE EXECUTE ON FUNCTION public.compare_properties(text[]) FROM anon;
REVOKE EXECUTE ON FUNCTION public.get_availability_rate(text, text) FROM anon;
REVOKE EXECUTE ON FUNCTION public.get_dashboard_kpis() FROM anon;
REVOKE EXECUTE ON FUNCTION public.get_dashboard_kpis(text, text, integer, boolean, uuid[], date, date) FROM anon;
REVOKE EXECUTE ON FUNCTION public.get_market_averages(text) FROM anon;
REVOKE EXECUTE ON FUNCTION public.get_market_snapshot(text, date, date) FROM anon;
REVOKE EXECUTE ON FUNCTION public.get_market_trend(text, integer, text, boolean) FROM anon;
REVOKE EXECUTE ON FUNCTION public.get_most_volatile_properties(text, integer, integer, text) FROM anon;
REVOKE EXECUTE ON FUNCTION public.get_nearby_properties(numeric, numeric, numeric, integer) FROM anon;
REVOKE EXECUTE ON FUNCTION public.get_properties_by_filter(text, text, boolean, integer) FROM anon;
REVOKE EXECUTE ON FUNCTION public.get_property_detail(text, integer) FROM anon;
REVOKE EXECUTE ON FUNCTION public.get_property_rate_changes(text, integer, integer, date, date, integer) FROM anon;
REVOKE EXECUTE ON FUNCTION public.get_property_rate_history(text, integer) FROM anon;
REVOKE EXECUTE ON FUNCTION public.get_property_snapshot(text) FROM anon;
REVOKE EXECUTE ON FUNCTION public.get_rate_anomaly_report(text, integer, double precision) FROM anon;
REVOKE EXECUTE ON FUNCTION public.get_real_estate_kpis(text, text, integer, boolean, uuid[], date, date) FROM anon;
REVOKE EXECUTE ON FUNCTION public.get_recently_changed_tracking(integer) FROM anon;
REVOKE EXECUTE ON FUNCTION public.get_spike_alerts(numeric, integer, text, integer, text) FROM anon;
REVOKE EXECUTE ON FUNCTION public.match_re_methodology(vector, double precision, integer) FROM anon;
REVOKE EXECUTE ON FUNCTION public.search_properties(text, text, text, integer, boolean, boolean, text, text, integer) FROM anon;

-- 3. alert_subscriptions: revoke the anon SELECT grant and write the deny
-- down as an explicit policy, so the state no longer relies on zero
-- policies. The backend service role path is unaffected.
REVOKE SELECT ON TABLE public.alert_subscriptions FROM anon;
CREATE POLICY deny_anon_all ON public.alert_subscriptions
  FOR ALL TO anon USING (false) WITH CHECK (false);
