-- Stage 2 Phase 11, DAT-05: trailing average over the prior 7 calendar days.
--
-- Before: avg(day_avg) OVER (PARTITION BY property_id ORDER BY day_rank
-- ROWS BETWEEN 6 PRECEDING AND 1 PRECEDING), the mean of the prior 6
-- scraped days. A property with a gap in its rows got an average over
-- fewer days, and the first 6 scraped days per property returned NULL.
--
-- After: the trailing average is the mean of the daily averages over the
-- 7 calendar days before the row's scrape date (RANGE BETWEEN INTERVAL
-- '7 days' PRECEDING AND INTERVAL '1 day' PRECEDING), so a gap in the
-- rows still yields an average over the last 7 calendar days. It returns
-- NULL only when fewer than 3 days of data exist in that window.
--
-- The view's output columns are unchanged. Grants are preserved by
-- CREATE OR REPLACE VIEW.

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
            date((rh_1.created_at AT TIME ZONE 'America/New_York'::text)) AS scrape_date
           FROM rate_history rh_1
          WHERE rh_1.nightly_rate IS NOT NULL
        ), daily_avg AS (
         SELECT day_ranked.property_id,
            day_ranked.scrape_date,
            avg(day_ranked.nightly_rate) AS day_avg
           FROM day_ranked
          GROUP BY day_ranked.property_id, day_ranked.scrape_date
        ), trailing_data AS (
         SELECT daily_avg.property_id,
            daily_avg.scrape_date,
            CASE WHEN count(*) OVER w >= 3
              THEN avg(daily_avg.day_avg) OVER w
              ELSE NULL
            END AS trailing_avg_rate
           FROM daily_avg
          WINDOW w AS (PARTITION BY daily_avg.property_id ORDER BY daily_avg.scrape_date
            RANGE BETWEEN INTERVAL '7 days' PRECEDING AND INTERVAL '1 day' PRECEDING)
        ), valid_rates AS (
         SELECT dr.id,
            dr.property_id,
            dr.stay_date,
            dr.nightly_rate,
            dr.created_at,
            t.trailing_avg_rate
           FROM day_ranked dr
             JOIN trailing_data t ON t.property_id = dr.property_id AND t.scrape_date = dr.scrape_date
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
    round((rh.nightly_rate - vr.trailing_avg_rate) / NULLIF(vr.trailing_avg_rate, 0::numeric) * 100::numeric, 2) AS pct_above_trailing_avg
   FROM rate_history rh
     JOIN properties p ON p.id = rh.property_id
     LEFT JOIN valid_rates vr ON vr.id = rh.id;
