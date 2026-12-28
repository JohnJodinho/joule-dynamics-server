-- backend/misc/schema.sql — live public schema snapshot (DAT-03).
-- Generated 28 Dec 2026 from the live jd-price-monitor-lead-gen
-- database (fzjxcgsfdditrlrgwqhy), public schema, via the Supabase
-- Price Monitor connection. Tables, primary keys, foreign keys,
-- unique and check constraints, and indexes. Views live in
-- supabase_sql_view.sql; RPC functions live in
-- supabase_frontend_realest_views_n_rpcs.sql and
-- pulse_ai_revamped_rpcs.sql.
-- Snapshot note: the products, leads, lead_targets, price_history,
-- price_alerts and clients tables are still present here. They are
-- dropped by the RET-01 database step, which is pending a dated
-- amendment to the drop order (see the Phase 11 run log).

-- Table: public.alembic_version
CREATE TABLE public."alembic_version" (
  "version_num" character varying(32) NOT NULL,
  CONSTRAINT "alembic_version_pkc" PRIMARY KEY (version_num)
);

-- Table: public.alert_subscriptions
CREATE TABLE public."alert_subscriptions" (
  "id" uuid DEFAULT gen_random_uuid() NOT NULL,
  "email" text NOT NULL,
  "criteria_type" text NOT NULL,
  "criteria" jsonb NOT NULL,
  "raw_request_text" text,
  "confirmed" boolean DEFAULT false NOT NULL,
  "confirmation_token" text NOT NULL,
  "unsubscribe_token" text NOT NULL,
  "status" text DEFAULT 'pending'::text NOT NULL,
  "created_at" timestamp with time zone DEFAULT now() NOT NULL,
  "confirmed_at" timestamp with time zone,
  "last_checked_at" timestamp with time zone,
  "last_fired_at" timestamp with time zone,
  "digest_hour" smallint,
  "last_fired_value" jsonb,
  "needs_attention" boolean DEFAULT false NOT NULL,
  CONSTRAINT "alert_subscriptions_confirmation_token_key" UNIQUE (confirmation_token),
  CONSTRAINT "alert_subscriptions_criteria_type_check" CHECK ((criteria_type = ANY (ARRAY['spike'::text, 'rate_change'::text, 'price_threshold'::text, 'availability_change'::text, 'new_listing'::text, 'tracking_removed'::text, 'anomaly'::text, 'volatility'::text, 'trend_reversal'::text, 'digest'::text]))),
  CONSTRAINT "alert_subscriptions_digest_hour_check" CHECK (((digest_hour IS NULL) OR ((digest_hour >= 0) AND (digest_hour <= 23)))),
  CONSTRAINT "alert_subscriptions_pkey" PRIMARY KEY (id),
  CONSTRAINT "alert_subscriptions_unsubscribe_token_key" UNIQUE (unsubscribe_token)
);

-- Table: public.app_logs
CREATE TABLE public."app_logs" (
  "id" uuid DEFAULT gen_random_uuid() NOT NULL,
  "created_at" timestamp with time zone DEFAULT now() NOT NULL,
  "level" text NOT NULL,
  "logger" text DEFAULT ''::text NOT NULL,
  "request_id" text DEFAULT ''::text NOT NULL,
  "session_id" text DEFAULT ''::text NOT NULL,
  "route" text DEFAULT ''::text NOT NULL,
  "message" text NOT NULL,
  "details" jsonb DEFAULT '{}'::jsonb NOT NULL,
  CONSTRAINT "app_logs_pkey" PRIMARY KEY (id)
);

-- Table: public.clients
CREATE TABLE public."clients" (
  "company_name" character varying(500) NOT NULL,
  "contact_email" character varying(300),
  "vertical" character varying(20) NOT NULL,
  "is_active" boolean NOT NULL,
  "id" uuid NOT NULL,
  "created_at" timestamp with time zone DEFAULT now() NOT NULL,
  "updated_at" timestamp with time zone DEFAULT now() NOT NULL,
  CONSTRAINT "clients_pkey" PRIMARY KEY (id)
);

-- Table: public.lead_targets
CREATE TABLE public."lead_targets" (
  "url" text NOT NULL,
  "category" character varying(200),
  "is_active" boolean NOT NULL,
  "id" uuid NOT NULL,
  "created_at" timestamp with time zone DEFAULT now() NOT NULL,
  "updated_at" timestamp with time zone DEFAULT now() NOT NULL,
  CONSTRAINT "lead_targets_pkey" PRIMARY KEY (id),
  CONSTRAINT "lead_targets_url_key" UNIQUE (url)
);

-- Table: public.leads
CREATE TABLE public."leads" (
  "target_id" uuid NOT NULL,
  "company_name" character varying(500),
  "source_url" text,
  "id" uuid NOT NULL,
  "created_at" timestamp with time zone DEFAULT now() NOT NULL,
  "updated_at" timestamp with time zone DEFAULT now() NOT NULL,
  "contacts" jsonb NOT NULL,
  "socials" jsonb NOT NULL,
  "related_alert_id" uuid,
  "pitch_summary" text,
  "outreach_status" character varying(20) DEFAULT 'NOT_CONTACTED'::character varying NOT NULL,
  CONSTRAINT "leads_pkey" PRIMARY KEY (id),
  CONSTRAINT "uq_lead_target_url" UNIQUE (target_id, source_url)
);

-- Table: public.price_alerts
CREATE TABLE public."price_alerts" (
  "product_id" uuid NOT NULL,
  "alert_type" character varying(20) NOT NULL,
  "price_at_alert" numeric(10,2) NOT NULL,
  "target_price" numeric(10,2),
  "previous_price" numeric(10,2),
  "pct_change" numeric(5,2),
  "acknowledged" boolean NOT NULL,
  "id" uuid NOT NULL,
  "created_at" timestamp with time zone DEFAULT now() NOT NULL,
  "updated_at" timestamp with time zone DEFAULT now() NOT NULL,
  CONSTRAINT "chk_valid_alert_data" CHECK (((((alert_type)::text = 'THRESHOLD'::text) AND (target_price IS NOT NULL) AND (previous_price IS NULL) AND (pct_change IS NULL)) OR (((alert_type)::text = 'CHANGE'::text) AND (previous_price IS NOT NULL) AND (pct_change IS NOT NULL) AND (target_price IS NULL)))),
  CONSTRAINT "price_alerts_pkey" PRIMARY KEY (id)
);

-- Table: public.price_history
CREATE TABLE public."price_history" (
  "product_id" uuid NOT NULL,
  "price" numeric(10,2),
  "currency" character varying(10) NOT NULL,
  "tier_used" integer NOT NULL,
  "id" uuid NOT NULL,
  "created_at" timestamp with time zone DEFAULT now() NOT NULL,
  "updated_at" timestamp with time zone DEFAULT now() NOT NULL,
  "in_stock" boolean DEFAULT true NOT NULL,
  "merchant" character varying(255),
  "meta_data" jsonb DEFAULT '{}'::jsonb NOT NULL,
  CONSTRAINT "price_history_pkey" PRIMARY KEY (id)
);

-- Table: public.products
CREATE TABLE public."products" (
  "name" character varying(500) NOT NULL,
  "url" text NOT NULL,
  "target_price" numeric(10,2),
  "is_active" boolean NOT NULL,
  "id" uuid NOT NULL,
  "created_at" timestamp with time zone DEFAULT now() NOT NULL,
  "updated_at" timestamp with time zone DEFAULT now() NOT NULL,
  "sku" character varying(200),
  "category" character varying(200),
  "retailer" character varying(100) DEFAULT 'Unknown'::character varying NOT NULL,
  "client_id" uuid,
  "consecutive_404s" integer DEFAULT 0 NOT NULL,
  CONSTRAINT "products_pkey" PRIMARY KEY (id),
  CONSTRAINT "products_url_key" UNIQUE (url)
);

-- Table: public.properties
CREATE TABLE public."properties" (
  "name" character varying(500) NOT NULL,
  "property_key" character varying(200),
  "platform" character varying(50) NOT NULL,
  "url" text NOT NULL,
  "market" character varying(200) NOT NULL,
  "bedrooms" integer,
  "host_name" character varying(300),
  "cleaning_fee" numeric(10,2),
  "review_count" integer,
  "avg_rating" numeric(3,2),
  "latitude" numeric(10,7),
  "longitude" numeric(10,7),
  "is_active" boolean NOT NULL,
  "client_id" uuid,
  "id" uuid NOT NULL,
  "created_at" timestamp with time zone DEFAULT now() NOT NULL,
  "updated_at" timestamp with time zone DEFAULT now() NOT NULL,
  "consecutive_404s" integer DEFAULT 0 NOT NULL,
  "host_profile_url" character varying(500),
  CONSTRAINT "properties_pkey" PRIMARY KEY (id),
  CONSTRAINT "properties_url_key" UNIQUE (url)
);

-- Table: public.rate_history
CREATE TABLE public."rate_history" (
  "property_id" uuid NOT NULL,
  "stay_date" timestamp with time zone NOT NULL,
  "nightly_rate" numeric(10,2),
  "is_available" boolean NOT NULL,
  "currency" character varying(10) NOT NULL,
  "meta_data" jsonb NOT NULL,
  "id" uuid NOT NULL,
  "created_at" timestamp with time zone DEFAULT now() NOT NULL,
  "updated_at" timestamp with time zone DEFAULT now() NOT NULL,
  "dlq_html_url" text,
  "dlq_screenshot_url" text,
  CONSTRAINT "rate_history_pkey" PRIMARY KEY (id)
);

-- Table: public.re_knowledge_base
CREATE TABLE public."re_knowledge_base" (
  "id" uuid NOT NULL,
  "section_title" character varying(255) NOT NULL,
  "chunk_content" text NOT NULL,
  "metadata" jsonb DEFAULT '{}'::jsonb,
  "embedding" vector(768),
  "created_at" timestamp with time zone DEFAULT now() NOT NULL,
  CONSTRAINT "re_knowledge_base_pkey" PRIMARY KEY (id)
);

-- Table: public.scrape_runs
CREATE TABLE public."scrape_runs" (
  "job_type" character varying(20) NOT NULL,
  "status" character varying(20) NOT NULL,
  "started_at" timestamp with time zone NOT NULL,
  "finished_at" timestamp with time zone,
  "items_attempted" integer NOT NULL,
  "items_succeeded" integer NOT NULL,
  "items_failed" integer NOT NULL,
  "error_summary" text,
  "id" uuid NOT NULL,
  "created_at" timestamp with time zone DEFAULT now() NOT NULL,
  "updated_at" timestamp with time zone DEFAULT now() NOT NULL,
  "platform" character varying(200),
  "meta_data" jsonb DEFAULT '{}'::jsonb NOT NULL,
  "anomalies_captured" integer DEFAULT 0 NOT NULL,
  CONSTRAINT "scrape_runs_pkey" PRIMARY KEY (id)
);

-- Table: public.sessions
CREATE TABLE public."sessions" (
  "id" text NOT NULL,
  "messages" jsonb DEFAULT '[]'::jsonb NOT NULL,
  "created_at" timestamp with time zone DEFAULT now() NOT NULL,
  "updated_at" timestamp with time zone DEFAULT now() NOT NULL,
  "expires_at" timestamp with time zone,
  CONSTRAINT "sessions_pkey" PRIMARY KEY (id)
);

-- Foreign keys (after all tables exist)
ALTER TABLE public."leads" ADD CONSTRAINT "leads_related_alert_id_fkey" FOREIGN KEY (related_alert_id) REFERENCES price_alerts(id) ON DELETE SET NULL;
ALTER TABLE public."leads" ADD CONSTRAINT "leads_target_id_fkey" FOREIGN KEY (target_id) REFERENCES lead_targets(id) ON DELETE CASCADE;
ALTER TABLE public."price_alerts" ADD CONSTRAINT "price_alerts_product_id_fkey" FOREIGN KEY (product_id) REFERENCES products(id) ON DELETE CASCADE;
ALTER TABLE public."price_history" ADD CONSTRAINT "price_history_product_id_fkey" FOREIGN KEY (product_id) REFERENCES products(id) ON DELETE CASCADE;
ALTER TABLE public."products" ADD CONSTRAINT "products_client_id_fkey" FOREIGN KEY (client_id) REFERENCES clients(id) ON DELETE SET NULL;
ALTER TABLE public."properties" ADD CONSTRAINT "properties_client_id_fkey" FOREIGN KEY (client_id) REFERENCES clients(id) ON DELETE SET NULL;
ALTER TABLE public."rate_history" ADD CONSTRAINT "rate_history_property_id_fkey" FOREIGN KEY (property_id) REFERENCES properties(id) ON DELETE CASCADE;

-- Indexes
CREATE INDEX idx_alert_subs_email ON public.alert_subscriptions USING btree (email);
CREATE INDEX idx_alert_subs_status ON public.alert_subscriptions USING btree (status) WHERE (status = 'active'::text);
CREATE INDEX idx_alert_subs_token ON public.alert_subscriptions USING btree (confirmation_token);
CREATE INDEX idx_alert_subs_unsub ON public.alert_subscriptions USING btree (unsubscribe_token);
CREATE INDEX app_logs_created_at_idx ON public.app_logs USING btree (created_at DESC);
CREATE INDEX app_logs_request_id_idx ON public.app_logs USING btree (request_id);
CREATE INDEX ix_clients_vertical ON public.clients USING btree (vertical);
CREATE INDEX ix_leads_target_id ON public.leads USING btree (target_id);
CREATE INDEX ix_price_alerts_product_id ON public.price_alerts USING btree (product_id);
CREATE INDEX ix_price_history_product_id ON public.price_history USING btree (product_id);
CREATE INDEX ix_products_category ON public.products USING btree (category);
CREATE INDEX ix_products_client_id ON public.products USING btree (client_id);
CREATE INDEX ix_products_retailer ON public.products USING btree (retailer);
CREATE INDEX ix_products_sku ON public.products USING btree (sku);
CREATE INDEX ix_properties_client_id ON public.properties USING btree (client_id);
CREATE INDEX ix_properties_platform ON public.properties USING btree (platform);
CREATE INDEX ix_properties_property_key ON public.properties USING btree (property_key);
CREATE INDEX ix_rate_history_property_id ON public.rate_history USING btree (property_id);
CREATE INDEX ix_rate_history_stay_date ON public.rate_history USING btree (stay_date);
CREATE INDEX idx_re_kb_embedding ON public.re_knowledge_base USING hnsw (embedding vector_cosine_ops);
CREATE INDEX ix_scrape_runs_job_type ON public.scrape_runs USING btree (job_type);
CREATE INDEX sessions_expires_at_idx ON public.sessions USING btree (expires_at);

-- Grants (anon / authenticated / service_role only)
-- alembic_version: anon REFERENCES
-- alembic_version: anon TRIGGER
-- alembic_version: anon TRUNCATE
-- alembic_version: authenticated REFERENCES
-- alembic_version: authenticated TRIGGER
-- alembic_version: authenticated TRUNCATE
-- alembic_version: service_role REFERENCES
-- alembic_version: service_role TRIGGER
-- alembic_version: service_role TRUNCATE
-- alert_subscriptions: anon REFERENCES
-- alert_subscriptions: anon SELECT
-- alert_subscriptions: anon TRIGGER
-- alert_subscriptions: anon TRUNCATE
-- alert_subscriptions: authenticated REFERENCES
-- alert_subscriptions: authenticated SELECT
-- alert_subscriptions: authenticated TRIGGER
-- alert_subscriptions: authenticated TRUNCATE
-- alert_subscriptions: service_role DELETE
-- alert_subscriptions: service_role INSERT
-- alert_subscriptions: service_role REFERENCES
-- alert_subscriptions: service_role SELECT
-- alert_subscriptions: service_role TRIGGER
-- alert_subscriptions: service_role TRUNCATE
-- alert_subscriptions: service_role UPDATE
-- app_logs: anon REFERENCES
-- app_logs: anon TRIGGER
-- app_logs: anon TRUNCATE
-- app_logs: authenticated REFERENCES
-- app_logs: authenticated TRIGGER
-- app_logs: authenticated TRUNCATE
-- app_logs: service_role INSERT
-- app_logs: service_role REFERENCES
-- app_logs: service_role SELECT
-- app_logs: service_role TRIGGER
-- app_logs: service_role TRUNCATE
-- clients: anon REFERENCES
-- clients: anon TRIGGER
-- clients: anon TRUNCATE
-- clients: authenticated REFERENCES
-- clients: authenticated TRIGGER
-- clients: authenticated TRUNCATE
-- clients: service_role REFERENCES
-- clients: service_role TRIGGER
-- clients: service_role TRUNCATE
-- lead_targets: authenticated REFERENCES
-- lead_targets: authenticated TRIGGER
-- lead_targets: authenticated TRUNCATE
-- lead_targets: service_role REFERENCES
-- lead_targets: service_role TRIGGER
-- lead_targets: service_role TRUNCATE
-- leads: authenticated REFERENCES
-- leads: authenticated TRIGGER
-- leads: authenticated TRUNCATE
-- leads: service_role REFERENCES
-- leads: service_role TRIGGER
-- leads: service_role TRUNCATE
-- price_alerts: authenticated REFERENCES
-- price_alerts: authenticated TRIGGER
-- price_alerts: authenticated TRUNCATE
-- price_alerts: service_role REFERENCES
-- price_alerts: service_role TRIGGER
-- price_alerts: service_role TRUNCATE
-- price_history: authenticated REFERENCES
-- price_history: authenticated TRIGGER
-- price_history: authenticated TRUNCATE
-- price_history: service_role REFERENCES
-- price_history: service_role TRIGGER
-- price_history: service_role TRUNCATE
-- products: authenticated REFERENCES
-- products: authenticated TRIGGER
-- products: authenticated TRUNCATE
-- products: service_role REFERENCES
-- products: service_role TRIGGER
-- products: service_role TRUNCATE
-- properties: authenticated REFERENCES
-- properties: authenticated TRIGGER
-- properties: authenticated TRUNCATE
-- properties: service_role REFERENCES
-- properties: service_role SELECT
-- properties: service_role TRIGGER
-- properties: service_role TRUNCATE
-- rate_history: authenticated REFERENCES
-- rate_history: authenticated TRIGGER
-- rate_history: authenticated TRUNCATE
-- rate_history: service_role REFERENCES
-- rate_history: service_role TRIGGER
-- rate_history: service_role TRUNCATE
-- re_knowledge_base: anon REFERENCES
-- re_knowledge_base: anon SELECT
-- re_knowledge_base: anon TRIGGER
-- re_knowledge_base: anon TRUNCATE
-- re_knowledge_base: authenticated REFERENCES
-- re_knowledge_base: authenticated SELECT
-- re_knowledge_base: authenticated TRIGGER
-- re_knowledge_base: authenticated TRUNCATE
-- re_knowledge_base: service_role DELETE
-- re_knowledge_base: service_role INSERT
-- re_knowledge_base: service_role REFERENCES
-- re_knowledge_base: service_role SELECT
-- re_knowledge_base: service_role TRIGGER
-- re_knowledge_base: service_role TRUNCATE
-- re_knowledge_base: service_role UPDATE
-- scrape_runs: authenticated REFERENCES
-- scrape_runs: authenticated TRIGGER
-- scrape_runs: authenticated TRUNCATE
-- scrape_runs: service_role REFERENCES
-- scrape_runs: service_role TRIGGER
-- scrape_runs: service_role TRUNCATE
-- sessions: anon REFERENCES
-- sessions: anon TRIGGER
-- sessions: anon TRUNCATE
-- sessions: authenticated REFERENCES
-- sessions: authenticated TRIGGER
-- sessions: authenticated TRUNCATE
-- sessions: service_role DELETE
-- sessions: service_role INSERT
-- sessions: service_role REFERENCES
-- sessions: service_role SELECT
-- sessions: service_role TRIGGER
-- sessions: service_role TRUNCATE
-- sessions: service_role UPDATE
-- v_category_price_index: anon REFERENCES
-- v_category_price_index: anon SELECT
-- v_category_price_index: anon TRIGGER
-- v_category_price_index: anon TRUNCATE
-- v_category_price_index: authenticated REFERENCES
-- v_category_price_index: authenticated TRIGGER
-- v_category_price_index: authenticated TRUNCATE
-- v_category_price_index: service_role REFERENCES
-- v_category_price_index: service_role TRIGGER
-- v_category_price_index: service_role TRUNCATE
-- v_price_spread_latest: anon REFERENCES
-- v_price_spread_latest: anon SELECT
-- v_price_spread_latest: anon TRIGGER
-- v_price_spread_latest: anon TRUNCATE
-- v_price_spread_latest: authenticated REFERENCES
-- v_price_spread_latest: authenticated TRIGGER
-- v_price_spread_latest: authenticated TRUNCATE
-- v_price_spread_latest: service_role REFERENCES
-- v_price_spread_latest: service_role TRIGGER
-- v_price_spread_latest: service_role TRUNCATE
-- v_price_volatility: anon REFERENCES
-- v_price_volatility: anon SELECT
-- v_price_volatility: anon TRIGGER
-- v_price_volatility: anon TRUNCATE
-- v_price_volatility: authenticated REFERENCES
-- v_price_volatility: authenticated TRIGGER
-- v_price_volatility: authenticated TRUNCATE
-- v_price_volatility: service_role REFERENCES
-- v_price_volatility: service_role TRIGGER
-- v_price_volatility: service_role TRUNCATE
-- v_rate_volatility: anon REFERENCES
-- v_rate_volatility: anon SELECT
-- v_rate_volatility: anon TRIGGER
-- v_rate_volatility: anon TRUNCATE
-- v_rate_volatility: authenticated REFERENCES
-- v_rate_volatility: authenticated TRIGGER
-- v_rate_volatility: authenticated TRUNCATE
-- v_rate_volatility: service_role REFERENCES
-- v_rate_volatility: service_role SELECT
-- v_rate_volatility: service_role TRIGGER
-- v_rate_volatility: service_role TRUNCATE
-- v_recent_alerts: anon REFERENCES
-- v_recent_alerts: anon SELECT
-- v_recent_alerts: anon TRIGGER
-- v_recent_alerts: anon TRUNCATE
-- v_recent_alerts: authenticated REFERENCES
-- v_recent_alerts: authenticated TRIGGER
-- v_recent_alerts: authenticated TRUNCATE
-- v_recent_alerts: service_role REFERENCES
-- v_recent_alerts: service_role TRIGGER
-- v_recent_alerts: service_role TRUNCATE
-- v_recent_leads: anon REFERENCES
-- v_recent_leads: anon SELECT
-- v_recent_leads: anon TRIGGER
-- v_recent_leads: anon TRUNCATE
-- v_recent_leads: authenticated REFERENCES
-- v_recent_leads: authenticated TRIGGER
-- v_recent_leads: authenticated TRUNCATE
-- v_recent_leads: service_role REFERENCES
-- v_recent_leads: service_role TRIGGER
-- v_recent_leads: service_role TRUNCATE
-- v_recent_prices: anon REFERENCES
-- v_recent_prices: anon SELECT
-- v_recent_prices: anon TRIGGER
-- v_recent_prices: anon TRUNCATE
-- v_recent_prices: authenticated REFERENCES
-- v_recent_prices: authenticated TRIGGER
-- v_recent_prices: authenticated TRUNCATE
-- v_recent_prices: service_role REFERENCES
-- v_recent_prices: service_role TRIGGER
-- v_recent_prices: service_role TRUNCATE
-- v_recent_runs: anon REFERENCES
-- v_recent_runs: anon SELECT
-- v_recent_runs: anon TRIGGER
-- v_recent_runs: anon TRUNCATE
-- v_recent_runs: authenticated REFERENCES
-- v_recent_runs: authenticated TRIGGER
-- v_recent_runs: authenticated TRUNCATE
-- v_recent_runs: service_role REFERENCES
-- v_recent_runs: service_role SELECT
-- v_recent_runs: service_role TRIGGER
-- v_recent_runs: service_role TRUNCATE
-- v_scrape_health: anon REFERENCES
-- v_scrape_health: anon SELECT
-- v_scrape_health: anon TRIGGER
-- v_scrape_health: anon TRUNCATE
-- v_scrape_health: authenticated REFERENCES
-- v_scrape_health: authenticated TRIGGER
-- v_scrape_health: authenticated TRUNCATE
-- v_scrape_health: service_role REFERENCES
-- v_scrape_health: service_role SELECT
-- v_scrape_health: service_role TRIGGER
-- v_scrape_health: service_role TRUNCATE
