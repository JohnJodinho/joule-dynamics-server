-- Stage 2 Phase 11, RET-01, separate explicit step: delete the
-- PRICE_MONITOR and LEAD_GEN scrape_runs rows.
--
-- The table stays, and the REAL_ESTATE_MONITOR rows stay. The deleted
-- rows are the history of the retired systems: 666 PRICE_MONITOR rows
-- and 453 LEAD_GEN rows, last run 30 Oct 2026. They were backed up
-- 28 Dec 2026 (hidden_files/stage-2/phase-11/backup/
-- scrape_runs_price_monitor_lead_gen.json, 1,119 rows) and the backup
-- was verified by restoring it into a local Postgres.
--
-- This is a data purge, not a schema change, kept as its own step so it
-- can be reviewed and reversed from the backup on its own.

DELETE FROM public.scrape_runs
WHERE job_type IN ('PRICE_MONITOR', 'LEAD_GEN');
