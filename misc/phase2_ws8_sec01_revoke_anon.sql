-- Phase 2, Workstream 8: SEC-01 database half, Option A (revoke the grants).
-- Applied live 29 Dec 2026 as migration phase2_ws8_sec01_revoke_anon.
--
-- Closes the hole where anon could read 3 of the 4 public views and call
-- all 23 public functions with no login (all 23 are SECURITY DEFINER, and
-- the views run as their owner with RLS off, so both bypassed RLS).
--
-- GRANT first so there is no window without access. Six functions the
-- backend calls at runtime work today only through the PUBLIC grant
-- (get_availability_rate, get_dashboard_kpis, get_market_rate_changes,
-- get_tracked_markets, match_re_methodology, get_distance_km), so the
-- re-grant to service_role must be in the same migration.
--
-- Standing rule: new functions default to EXECUTE to PUBLIC in Postgres,
-- so any future migration that creates a function must revoke it too.
--
-- Acceptance, run live 29 Dec 2026: anon holds 0 table grants and 0
-- function grants, PUBLIC holds 0 function grants, service_role holds
-- EXECUTE on all 23 functions; anon reads on the 3 views and RPC calls
-- to get_dashboard_kpis, get_property_snapshot and match_re_methodology
-- all answer 42501 insufficient privilege; backend health and ready 200
-- with a dashboard KPIs turn and a methodology RAG turn both 200.

GRANT EXECUTE ON ALL FUNCTIONS IN SCHEMA public TO service_role;
REVOKE ALL PRIVILEGES ON ALL TABLES IN SCHEMA public FROM anon;
REVOKE EXECUTE ON ALL FUNCTIONS IN SCHEMA public FROM anon;
REVOKE EXECUTE ON ALL FUNCTIONS IN SCHEMA public FROM PUBLIC;
