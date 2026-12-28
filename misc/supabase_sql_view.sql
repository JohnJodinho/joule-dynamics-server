-- backend/misc/supabase_sql_view.sql — live view definitions (DAT-03).
-- Generated 28 Dec 2026 from the live jd-price-monitor-lead-gen
-- database (fzjxcgsfdditrlrgwqhy), public schema, via the Supabase
-- Price Monitor connection.
-- Snapshot note: the pricing and leads views (v_category_price_index,
-- v_price_spread_latest, v_price_volatility, v_recent_alerts,
-- v_recent_leads, v_recent_prices) are still present here. They are
-- dropped by the RET-01 database step, which is pending a dated
-- amendment to the drop order (see the Phase 11 run log).

-- View: public.v_category_price_index
CREATE OR REPLACE VIEW public.v_category_price_index AS
 WITH bucketed AS (
         SELECT p.category,
            ph.product_id,
            date_trunc('hour'::text, ph.created_at) AS bucket,
            avg(ph.price) AS avg_price
           FROM (price_history ph
             JOIN products p ON ((p.id = ph.product_id)))
          WHERE (ph.price IS NOT NULL)
          GROUP BY p.category, ph.product_id, (date_trunc('hour'::text, ph.created_at))
        ), baseline AS (
         SELECT DISTINCT ON (bucketed.product_id) bucketed.product_id,
            bucketed.avg_price AS baseline_price
           FROM bucketed
          ORDER BY bucketed.product_id, bucketed.bucket
        )
 SELECT b.category,
    b.bucket,
    count(DISTINCT b.product_id) AS products_reporting,
    round(avg(((b.avg_price / NULLIF(bl.baseline_price, (0)::numeric)) * (100)::numeric)), 2) AS category_index
   FROM (bucketed b
     JOIN baseline bl ON ((bl.product_id = b.product_id)))
  GROUP BY b.category, b.bucket
  ORDER BY b.category, b.bucket;;

-- View: public.v_price_spread_latest
CREATE OR REPLACE VIEW public.v_price_spread_latest AS
 WITH latest AS (
         SELECT DISTINCT ON (price_history.product_id) price_history.product_id,
            price_history.price,
            price_history.created_at
           FROM price_history
          WHERE (price_history.price IS NOT NULL)
          ORDER BY price_history.product_id, price_history.created_at DESC
        )
 SELECT p.sku,
    p.name,
    p.category,
    count(*) AS retailers_tracked,
    min(l.price) AS min_price,
    max(l.price) AS max_price,
    avg(l.price) AS avg_price,
    (max(l.price) - min(l.price)) AS spread,
    round((((max(l.price) - min(l.price)) / NULLIF(min(l.price), (0)::numeric)) * (100)::numeric), 2) AS spread_pct,
    max(l.created_at) AS last_checked
   FROM (latest l
     JOIN products p ON ((p.id = l.product_id)))
  GROUP BY p.sku, p.name, p.category;;

-- View: public.v_price_volatility
CREATE OR REPLACE VIEW public.v_price_volatility AS
 WITH valid_prices AS (
         SELECT price_history.id,
            price_history.product_id,
            price_history.created_at,
            price_history.price,
            avg(price_history.price) OVER (PARTITION BY price_history.product_id ORDER BY price_history.created_at ROWS BETWEEN 6 PRECEDING AND 1 PRECEDING) AS trailing_avg_price
           FROM price_history
          WHERE (price_history.price IS NOT NULL)
        )
 SELECT ph.id,
    pr.id AS product_id,
    pr.name,
    pr.sku,
    pr.retailer,
    pr.category,
    ph.created_at,
    ph.price,
    vp.trailing_avg_price,
    round((((ph.price - vp.trailing_avg_price) / NULLIF(vp.trailing_avg_price, (0)::numeric)) * (100)::numeric), 2) AS pct_above_trailing_avg
   FROM ((price_history ph
     JOIN products pr ON ((pr.id = ph.product_id)))
     LEFT JOIN valid_prices vp ON ((vp.id = ph.id)));;

-- View: public.v_rate_volatility
CREATE OR REPLACE VIEW public.v_rate_volatility AS
 WITH day_ranked AS (
         SELECT rh_1.id,
            rh_1.property_id,
            rh_1.stay_date,
            rh_1.nightly_rate,
            rh_1.is_available,
            rh_1.currency,
            rh_1.meta_data,
            rh_1.created_at,
            rh_1.updated_at,
            dense_rank() OVER (PARTITION BY rh_1.property_id ORDER BY (date((rh_1.created_at AT TIME ZONE 'America/New_York'::text)))) AS day_rank
           FROM rate_history rh_1
          WHERE (rh_1.nightly_rate IS NOT NULL)
        ), daily_avg AS (
         SELECT day_ranked.property_id,
            day_ranked.day_rank,
            avg(day_ranked.nightly_rate) AS day_avg
           FROM day_ranked
          GROUP BY day_ranked.property_id, day_ranked.day_rank
        ), trailing_data AS (
         SELECT daily_avg.property_id,
            daily_avg.day_rank,
            avg(daily_avg.day_avg) OVER (PARTITION BY daily_avg.property_id ORDER BY daily_avg.day_rank ROWS BETWEEN 6 PRECEDING AND 1 PRECEDING) AS trailing_avg_rate
           FROM daily_avg
        ), valid_rates AS (
         SELECT dr.id,
            dr.property_id,
            dr.stay_date,
            dr.nightly_rate,
            dr.created_at,
            t.trailing_avg_rate
           FROM (day_ranked dr
             JOIN trailing_data t ON (((t.property_id = dr.property_id) AND (t.day_rank = dr.day_rank))))
        )
 SELECT rh.id,
    p.id AS property_id,
    p.name AS property_name,
    p.url,
    p.market,
    p.platform,
    p.latitude,
    p.longitude,
    p.bedrooms,
    p.avg_rating,
    p.review_count,
    p.is_active,
    rh.stay_date,
    rh.nightly_rate,
    rh.is_available,
    rh.currency,
    rh.created_at AS recorded_at,
    vr.trailing_avg_rate,
    round((((rh.nightly_rate - vr.trailing_avg_rate) / NULLIF(vr.trailing_avg_rate, (0)::numeric)) * (100)::numeric), 2) AS pct_above_trailing_avg
   FROM ((rate_history rh
     JOIN properties p ON ((p.id = rh.property_id)))
     LEFT JOIN valid_rates vr ON ((vr.id = rh.id)));;

-- View: public.v_recent_alerts
CREATE OR REPLACE VIEW public.v_recent_alerts AS
 SELECT pa.id,
    pa.alert_type,
    p.name AS product_name,
    p.url,
    pa.price_at_alert,
    pa.target_price,
    pa.previous_price,
    pa.pct_change,
    pa.created_at,
    pa.acknowledged
   FROM (price_alerts pa
     JOIN products p ON ((p.id = pa.product_id)))
  WHERE (pa.created_at >= (now() - '30 days'::interval))
  ORDER BY pa.created_at DESC;;

-- View: public.v_recent_leads
CREATE OR REPLACE VIEW public.v_recent_leads AS
 SELECT id,
    target_url,
    category,
    contacts,
    socials,
    company_name,
    source_url,
    created_at
   FROM ( SELECT DISTINCT ON (l.company_name) l.id,
            lt.url AS target_url,
            lt.category,
            l.contacts,
            l.socials,
            l.company_name,
            l.source_url,
            l.created_at
           FROM (leads l
             JOIN lead_targets lt ON ((lt.id = l.target_id)))
          WHERE (l.created_at >= (now() - '7 days'::interval))
          ORDER BY l.company_name, l.created_at DESC) t
  ORDER BY created_at DESC;;

-- View: public.v_recent_prices
CREATE OR REPLACE VIEW public.v_recent_prices AS
 SELECT ph.id,
    p.id AS product_id,
    p.name AS product_name,
    p.url,
    ph.price,
    ph.currency,
    ph.created_at,
    ph.tier_used,
    lag(ph.price) OVER (PARTITION BY ph.product_id ORDER BY ph.created_at) AS previous_price,
    round((((ph.price - lag(ph.price) OVER (PARTITION BY ph.product_id ORDER BY ph.created_at)) / NULLIF(lag(ph.price) OVER (PARTITION BY ph.product_id ORDER BY ph.created_at), (0)::numeric)) * (100)::numeric), 2) AS pct_change
   FROM (price_history ph
     JOIN products p ON ((p.id = ph.product_id)))
  WHERE (ph.created_at >= (now() - '30 days'::interval))
  ORDER BY ph.created_at DESC;;

-- View: public.v_recent_runs
CREATE OR REPLACE VIEW public.v_recent_runs AS
 SELECT id,
    job_type,
    status,
    started_at,
    finished_at,
    items_attempted,
    items_succeeded,
    items_failed,
    error_summary
   FROM scrape_runs
  ORDER BY started_at DESC;;

-- View: public.v_scrape_health
CREATE OR REPLACE VIEW public.v_scrape_health AS
 WITH recent AS (
         SELECT scrape_runs.job_type,
            scrape_runs.status,
            scrape_runs.started_at,
            scrape_runs.finished_at,
            scrape_runs.items_attempted,
            scrape_runs.items_succeeded,
            scrape_runs.items_failed,
            scrape_runs.error_summary,
            scrape_runs.id,
            scrape_runs.created_at,
            scrape_runs.updated_at,
            scrape_runs.platform,
            scrape_runs.meta_data,
            row_number() OVER (PARTITION BY scrape_runs.job_type, scrape_runs.platform ORDER BY scrape_runs.started_at DESC) AS rn
           FROM scrape_runs
        )
 SELECT job_type,
    platform,
    status AS last_status,
    started_at AS last_started_at,
    finished_at AS last_finished_at,
    EXTRACT(epoch FROM (finished_at - started_at)) AS last_duration_seconds,
    items_attempted,
    items_succeeded,
    items_failed,
    meta_data,
    error_summary,
        CASE
            WHEN ((status)::text = 'failed'::text) THEN true
            ELSE false
        END AS is_failed,
        CASE
            WHEN (((items_failed)::double precision / (NULLIF(items_attempted, 0))::double precision) > (0.20)::double precision) THEN true
            ELSE false
        END AS high_failure_rate,
        CASE
            WHEN (((meta_data ->> 'blocked_count'::text))::integer > 0) THEN true
            ELSE false
        END AS has_blocks
   FROM recent
  WHERE (rn = 1);;

