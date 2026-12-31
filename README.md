# Joule Dynamics Real Estate Intelligence Server (Pulse AI)

[![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi)](https://fastapi.tiangolo.com)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org)
[![Groq LPU](https://img.shields.io/badge/Groq-LPU_Inference-F05A28?style=for-the-badge)](https://groq.com)
[![Supabase](https://img.shields.io/badge/Supabase-PostgreSQL_%26_pgvector-3ECF8E?style=for-the-badge&logo=supabase&logoColor=white)](https://supabase.com)
[![Resend](https://img.shields.io/badge/Resend-HTTPS_Email-000000?style=for-the-badge&logo=resend&logoColor=white)](https://resend.com)
[![Langfuse](https://img.shields.io/badge/Langfuse-Observability-000000?style=for-the-badge&logo=langfuse&logoColor=white)](https://langfuse.com)
[![Render](https://img.shields.io/badge/Render-Docker-46E3B7?style=for-the-badge&logo=render&logoColor=black)](https://render.com)

The backend for the Joule Dynamics real estate dashboard at
[jouledynamics.me](https://jouledynamics.me). It answers natural
language questions about short-let markets, rates, availability and
price changes, and it runs the alert and digest system that watches
those markets and emails subscribers. It also hosts Amara, a
customer support RAG assistant for Amara Home and Kitchen.

The service is a FastAPI application in Python 3.11, deployed as a
Docker container on Render with two uvicorn workers. Market data
lives in Supabase (PostgreSQL with pgvector). Language model calls
go to Groq. Embeddings come from a separate authenticated inference
service that serves BGE-base 768-dim. Email goes through Resend,
with SMTP as a fallback.

## What this service does

- **Pulse AI chat.** A visitor asks a question in plain language,
  for example the average nightly rate in a market, or which
  listings changed price this week. The service routes the question,
  picks the relevant database tools by embedding similarity, runs
  them against Supabase stored procedures, and synthesises an answer
  with the large model. Answers arrive as a normal JSON reply or as
  a streamed Server-Sent Events feed.
- **Dashboard data.** Read endpoints serve the KPIs, market
  averages, volatility, property detail, scrape health and run
  history that the frontend dashboard renders.
- **Methodology RAG.** Questions about how the numbers are
  calculated are answered from a methodology knowledge base stored
  in Supabase, retrieved by vector similarity.
- **Amara RAG.** Customer support questions for Amara Home and
  Kitchen are answered from a curated knowledge base, through its
  own admission gate and its own route.
- **Alert subscriptions.** A visitor can ask to be alerted about
  price spikes, rate changes, price thresholds, availability
  changes, new listings, removed listings, anomalies, volatility
  or trend reversals, or to receive a scheduled market digest.
  Subscriptions are double opt-in: a confirmation email must be
  clicked before anything is sent. Background workers evaluate
  active subscriptions, send digests at the hour each subscriber
  chose, and clean up unconfirmed subscriptions.
- **Operator alerts.** A daily failure summary and immediate
  notices go to the operator by email when the quota is exhausted,
  the scheduler misses runs, background sends fail repeatedly, the
  embedding service fails repeatedly, or the database is down.

## How a chat turn works

```
Client question
  -> session check and rate limit (10/min, 50/day per session)
  -> admission gate (1 turn per worker, 2 workers)
  -> router model (gpt-oss-20b) classifies the question
  -> tool discovery: BGE embeddings rank the tool registry,
     top 3 tools plus universal actions are exposed
  -> synthesis loop (gpt-oss-120b), up to 3 main-model calls
     per turn, with fallback chain 120b, qwen3.8-27b, gpt-oss-20b
  -> tools run against Supabase stored procedures and pgvector
  -> answer returned as JSON, or streamed as SSE events
```

The router classifies each question into a pathway: live market
data, methodology, both, greeting, commercial handoff, or out of
scope. Alert requests are gated straight to the subscription tool
instead of general retrieval. Tool schemas are ranked against the
question (enriched with conversation history) so only the relevant
tools reach the synthesis model, which keeps prompt tokens down.

The synthesis loop calls tools, reads the results, and answers.
Terminal tools (create an alert subscription, generate a data
export, generate contact buttons, suggest follow-up actions) run
immediately in one turn. If the turn reaches the cap of 3
main-model calls, it still answers from the data already retrieved,
marks the reply degraded, and tells the user the answer is
partial. The non-streaming reply carries `cap_hit` and `degraded`
flags; the SSE `done` event carries them too.

Limits that shape every turn:

- Route budget: 30 seconds per chat turn. A turn that runs past it
  answers 504.
- Per-call timeout: 30 seconds on each Groq call.
- Main-model cap: 3 calls per turn
  (`GROQ_MAX_MAIN_MODEL_CALLS_PER_TURN`), 3 fallback calls per
  turn, 3 retries per call (`GROQ_MAX_RETRIES_PER_CALL`). A retry
  is never started if its wait would push the turn past about 20
  seconds; the caller moves on to the fallback model instead.
- Groq free tier, per model: 10 requests per minute, 100 requests
  per day, 8,000 tokens per minute, 200,000 tokens per day. The
  per-minute token limit is what bites first under load, not the
  daily request limit.
- Daily chat turn budget: 25 turns a day. This is an operating
  envelope, not a limit enforced in code. The enforced limits are
  the per-session 10 per minute and 50 per day, and the Groq daily
  quota.
- Admission: one chat turn at a time per worker, and there are 2
  workers, so 2 chat turns can run at once system-wide. A further
  turn is answered 429 at once with "At capacity. Please try again
  in N seconds." and burns no quota. Amara has its own independent
  gate of the same shape, so 2 Amara turns can also run at once.

## API reference

Interactive documentation is at `/docs` when the service is
running. All JSON routes below are under `/api/v1` unless noted.

### Health and service root

| Method | Endpoint | Description |
| ------ | -------- | ----------- |
| GET | `/` | Service name, version and a link to the readiness probe. |
| GET, HEAD | `/health` | Liveness probe. Answers `{"status": "ok", "version": "v1"}`. |
| GET, HEAD | `/api/v1/health` | Versioned health check. |
| GET, HEAD | `/api/v1/ready` | Readiness probe. Answers 200 only when Supabase, Groq and the embedding service all answer; otherwise 503 naming the dependency that failed. |

HEAD is declared explicitly on the health endpoints. FastAPI 0.115.0
does not add HEAD to GET routes the way plain Starlette routes do,
so without the explicit declaration a HEAD probe answers 405. The
UptimeRobot monitor checks with HEAD, so this matters; see
Operations.

### Pulse AI chat (`/api/v1/real-estate`)

| Method | Endpoint | Description |
| ------ | -------- | ----------- |
| POST | `/api/v1/real-estate/session` | Issues a server-signed session id, returned in the body and set as an HttpOnly cookie (1 hour). Issuance is rate limited per caller IP at 10 per minute and 50 per day. Answers 503 if no signing secret is configured. |
| GET | `/api/v1/real-estate/session/history` | Conversation history for the current session. |
| POST | `/api/v1/real-estate/chat` | Non-streaming chat. Returns the full reply as JSON, with `reply`, `tools_called`, `suggested_actions`, `degraded` and `cap_hit`. |
| POST | `/api/v1/real-estate/chat/stream` | Streaming chat over Server-Sent Events. |
| GET | `/api/v1/real-estate/chat/starters` | Suggested starter prompts for the chat UI. |

Chat request body:

```json
{
  "message": "What is the average nightly rate in Miami for 2-bedroom listings?",
  "session_id": "usr_session_8f92a"
}
```

`message` is required, 1 to 2000 characters. `session_id` is
optional; a session is issued by `POST /session` when none is
given. The context window keeps the last 6 turns of a session.

SSE event types on the stream: `status` (routing state),
`tool_call` (the database call being run), `token` (live answer
text), `done` (final payload with the reply, tools called and
suggested actions), and `error` when a turn fails.

### Dashboard data (`/api/v1/real-estate/dashboard`)

| Method | Endpoint | Description |
| ------ | -------- | ----------- |
| GET | `/api/v1/real-estate/dashboard/kpis` | Portfolio KPIs: active properties, 7 day delta, surge count, scrape health. |
| GET | `/api/v1/real-estate/dashboard/volatility` | Most volatile properties. |
| GET | `/api/v1/real-estate/dashboard/volatility/paged` | Paged volatility list. |
| GET | `/api/v1/real-estate/dashboard/properties` | Property list. |
| GET | `/api/v1/real-estate/dashboard/markets` | Tracked markets and listing volumes. |
| GET | `/api/v1/real-estate/dashboard/property/{property_id}` | One property in detail. |
| GET | `/api/v1/real-estate/dashboard/scrape-health` | Scraper health by market. |
| GET | `/api/v1/real-estate/dashboard/recent-runs` | Recent scrape runs. |
| GET | `/api/v1/real-estate/dashboard/runs` | Scrape run history. |

Rate windows used by the market tools, in days: trend 14, anomaly
30, spike 7, volatile 14, rate changes 7.

### Amara RAG (`/api/v1/rag`)

| Method | Endpoint | Description |
| ------ | -------- | ----------- |
| POST | `/api/v1/rag/chat` | Customer support chat for Amara Home and Kitchen, answered from the curated knowledge base in `kb_docs.py`. |
| POST | `/api/v1/rag/refresh` | Reloads the Amara knowledge base embeddings without a restart. |

The deprecated `POST /api/rag/chat` route still forwards to
`/api/v1/rag/chat` for backwards compatibility.

### Alert subscriptions (`/api/v1/alerts`)

| Method | Endpoint | Description |
| ------ | -------- | ----------- |
| GET | `/api/v1/alerts/confirm?token=...` | Activates a pending subscription. Returns a styled HTML confirmation page and sends the welcome email. Bogus tokens answer 400. |
| POST | `/api/v1/alerts/resend-confirmation` | Resends the confirmation email for a pending subscription. |
| GET | `/api/v1/alerts/unsubscribe?token=...` | Cancels a subscription at once. Clicking again answers "Already Unsubscribed". Bogus tokens answer 400. |

Subscription rules: confirmation links expire after 48 hours.
A fired alert does not fire again for the same subscription
within 24 hours. At most 5 subscriptions per email address.
Digests are sent only at the hour each subscriber chose (UTC);
a missed due hour is sent at the next worker run.

Criteria types: `spike`, `rate_change`, `price_threshold`,
`availability_change`, `new_listing`, `tracking_removed`,
`anomaly`, `volatility`, `trend_reversal`, `digest`.

### Internal worker endpoints (`/api/v1/internal`)

All of these require the header `X-Internal-Key:
<INTERNAL_API_KEY>`. They are called by GitHub Actions, not by
users. An optional IP allowlist (`INTERNAL_ALLOWED_IPS`) can add
a second barrier.

| Method | Endpoint | Description |
| ------ | -------- | ----------- |
| POST | `/api/v1/internal/evaluate-alerts` | Evaluates active subscriptions against current telemetry and fires the ones whose criteria are met. |
| POST | `/api/v1/internal/send-digests` | Compiles and sends digests that are due. |
| POST | `/api/v1/internal/cleanup-alerts` | Deletes unconfirmed subscriptions older than 48 hours. |
| POST | `/api/v1/internal/check-scheduler-heartbeat` | Checks that a successful worker heartbeat exists inside the missed-run window. |
| POST | `/api/v1/internal/send-daily-summary` | Sends the daily failure summary to the operator. |
| POST | `/api/v1/internal/run-all-workers` | Runs evaluate, digests and cleanup in sequence. |

## Configuration

All configuration comes from environment variables; code defaults
apply when a variable is unset, and an explicitly set variable
always wins. Never put a real secret in source control. The
`.env` file is for local development only.

### Required

| Variable | Purpose |
| -------- | ------- |
| `GROQ_API_KEY` | Groq API key, used for routing, synthesis and Amara chat. |
| `SUPABASE_URL` | Supabase project URL. |
| `SUPABASE_KEY` | Supabase app key, used for database access. |
| `EMBEDDING_MODEL_API_KEY` | Key for the embedding inference service. `RAG_API_KEY` is accepted as a compatibility fallback. |
| `CONTACT_EMAIL` | Business contact email shown in contact actions. The app fails at startup with a named error if this is unset. |
| `INTERNAL_API_KEY` | Secret for the `X-Internal-Key` header on the internal worker endpoints. |

### Models and call budgets

| Variable | Default | Purpose |
| -------- | ------- | ------- |
| `GROQ_ROUTE_MODEL` | `openai/gpt-oss-20b` | Routing and classification model. |
| `GROQ_FALLBACK_ROUTE_MODEL` | `qwen/qwen3.8-27b` | Fallback routing model. |
| `GROQ_SYNTHESIS_MODEL` | `openai/gpt-oss-120b` | Main synthesis model. |
| `GROQ_FALLBACK_SYNTHESIS_MODEL` | `qwen/qwen3.8-27b` | Fallback synthesis model. |
| `GROQ_THIRD_SYNTHESIS_MODEL` | Value of `GROQ_ROUTE_MODEL` | Third model in the synthesis chain, so no model is tried twice. Chain: 120b, then qwen3.8-27b, then gpt-oss-20b. |
| `GROQ_MAX_MAIN_MODEL_CALLS_PER_TURN` | `3` | Cap on main-model calls per chat turn. |
| `GROQ_MAX_FALLBACK_CALLS_PER_TURN` | `3` | Cap on fallback-model calls per chat turn. |
| `GROQ_MAX_RETRIES_PER_CALL` | `3` | Retries per Groq call. |
| `CHAT_MAX_CONCURRENT_TURNS` | `1` | Chat turns admitted per worker. Effective system-wide limit is 2, one per worker. Raise only with a paid Groq tier. |
| `CHAT_ADMISSION_RETRY_AFTER_SECONDS` | `30` | Fallback try-again seconds for the admission 429 when no running turn is tracked. |
| `RAG_MAX_CONCURRENT_TURNS` | `1` | Amara turns admitted per worker. Independent of the chat gate. |
| `RAG_ADMISSION_RETRY_AFTER_SECONDS` | `30` | Fallback try-again seconds for the Amara admission 429. |
| `METHODOLOGY_RAG_THRESHOLD` | `0.5` | Similarity threshold for methodology retrieval. |
| `EMBEDDING_MODEL_ALIAS` | `bge-base-768-v1` | Embedding model served by the inference service (768-dim, one model for every caller). |
| `EMBEDDING_API_BASE_URL` | `https://johnalbarkaibrahim-sentimentscope.hf.space` | Base URL of the embedding inference service. |

### Supabase and sessions

| Variable | Default | Purpose |
| -------- | ------- | ------- |
| `SUPABASE_SERVICE_ROLE_KEY` | Value of `SUPABASE_KEY` | Service role key for privileged workers. Set it in Render; the app key is only a fallback. |
| `SESSION_SIGNING_KEY` | (none) | Secret used to sign session ids. Without it, session issuance answers 503. |
| `ALLOWED_ORIGINS` | `https://jouledynamics.me,https://www.jouledynamics.me` | Comma separated CORS origins. |

### Alerts and email

| Variable | Default | Purpose |
| -------- | ------- | ------- |
| `ALERT_BASE_URL` | `RENDER_EXTERNAL_URL`, then `CONFIRMATION_BASE_URL` | Public base URL used to build confirmation and unsubscribe links. Must be the public Render URL, or links in emails break. |
| `RESEND_API_KEY` | (none) | Resend API key, the primary email transport over HTTPS. |
| `RESEND_FROM_ADDRESS` | `Pulse AI <onboarding@resend.dev>` | Sender identity for Resend. Must be an address on a domain verified in Resend for visitors to receive mail. |
| `EMAIL_SMTP_HOST` | `smtp.gmail.com` | SMTP host for fallback email delivery. |
| `EMAIL_SMTP_PORT` | `587` | SMTP port. |
| `EMAIL_FROM_ADDRESS` | `jouledynamicscto@gmail.com` | Sender address for SMTP fallback. |
| `EMAIL_SMTP_PASSWORD` | (none) | SMTP app password for fallback delivery. |
| `ALERT_COOLDOWN_HOURS` | `24` | Hours before the same subscription can fire again. |
| `MAX_SUBSCRIPTIONS_PER_EMAIL` | `5` | Subscription cap per email address. |
| `CONFIRMATION_EXPIRY_HOURS` | `48` | Lifetime of a pending confirmation link. |
| `OPERATOR_ALERT_EMAIL` | `john.albarka.ibrahim@gmail.com` | Address for the daily failure summary and immediate operator notices. |
| `OPERATOR_MISSED_RUN_HOURS` | `2` | Hours without a successful worker heartbeat before the Tier 3 missed-run notice fires. |
| `INTERNAL_ALLOWED_IPS` | (empty) | Comma separated IPs or CIDR blocks allowed to call the internal endpoints, in addition to the key header. Empty means no IP check. |

### Other services and observability

| Variable | Default | Purpose |
| -------- | ------- | ------- |
| `APP_WRITE_PROJECT_ID` | (none) | Appwrite project for report exports. |
| `APP_WRITE_API_ENDPOINT` | (none) | Appwrite API endpoint. |
| `APP_WRITE_API_KEY` | (none) | Appwrite API key. |
| `APP_WRITE_BUCKET_ID` | (none) | Appwrite bucket for export files. |
| `MAPBOX_ACCESS_TOKEN` | (none) | Mapbox token for address geocoding. |
| `CONTACT_WHATSAPP` | (none) | WhatsApp number shown in contact actions. |
| `MARKET_CACHE_TTL_SECONDS` | `300` | Market registry refresh interval in seconds. |
| `GEOCODE_COUNTRY_FILTER` | (none) | ISO country code filter for Mapbox geocoding. |
| `LANGFUSE_PUBLIC_KEY` | (none) | Langfuse public key for model-call tracing. |
| `LANGFUSE_SECRET_KEY` | (none) | Langfuse secret key. |
| `LANGFUSE_HOST` | `https://cloud.langfuse.com` | Langfuse host. |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | (none) | OpenTelemetry traces are exported only when this is set. |
| `DISABLE_DB_LOGGING` | (none) | Set to `1` in tests so no log rows are written to Supabase. |

Render supplies `PORT` (10000 is the local fallback) and
`RENDER_EXTERNAL_URL` at runtime; do not hard-code them.

## Running locally

Prerequisites: Python 3.11, Git, and a virtual environment.

```bash
git clone https://github.com/JohnJodinho/joule-dynamics-server.git
cd joule-dynamics-server

python -m venv venv
source venv/bin/activate

pip install -r requirements.txt
```

Create a `.env` file in the project root with the required
variables from the Configuration section above (at minimum
`GROQ_API_KEY`, `SUPABASE_URL`, `SUPABASE_KEY`,
`EMBEDDING_MODEL_API_KEY`, `CONTACT_EMAIL` and
`INTERNAL_API_KEY`).

```bash
uvicorn main:app --host 0.0.0.0 --port 10000 --reload
```

Interactive API documentation is at `http://localhost:10000/docs`.

The Docker image is built from the root `Dockerfile` (Python
3.11 slim, runs as a non-root user) and starts two uvicorn
workers with a 60 second keep-alive timeout. A container health
check calls `/health` every 30 seconds.

## Testing

The suite is pytest, with mocked Groq, Supabase, embedding
service and network calls. No test touches a live service.

```bash
pip install pytest
python -m pytest tests/ -q
```

Test environment (the suite sets these itself where needed, but
they are required for a manual run):

```bash
export CONTACT_EMAIL=test@example.com
export INTERNAL_API_KEY=test-internal-key
export DISABLE_DB_LOGGING=1
export SUPABASE_URL=https://dummy.supabase.co
export SUPABASE_KEY=dummy-jwt-shaped-value
export no_proxy=localhost,127.0.0.1
export NO_PROXY=localhost,127.0.0.1
```

Unset the proxy variables for the test run, so mocked calls are
not routed through any egress proxy. Two tests are known to fail
when run with the full suite but pass in isolation (wording tests
in `test_phase2_ws5_failure_handling.py`); a third, the daily
quota notice test in `test_phase2_ws7_operator_alerts.py`, is
time sensitive around the date boundary. Treat any other failure
as a real regression.

## Deployment

Render deploys this repository using the root `Dockerfile`. The
container listens on the `PORT` Render injects, with 10000 as the
local fallback. Set the environment variables in the Render
service's Environment page, keeping secret values out of the
repository.

Two GitHub Actions workflows run against the deployed service:

- `.github/workflows/render-wake.yml` calls `/health` hourly. It
  needs the repository Actions secret `RENDER_API_ENDPOINT`
  (the public health URL). On Render's free plan an hourly ping
  wakes a sleeping service but does not keep it continuously
  awake.
- `.github/workflows/alert-scheduler.yml` runs the alert workers:
  hourly it calls `POST /api/v1/internal/evaluate-alerts` and
  `POST /api/v1/internal/send-digests`, and once a day at 03:15
  UTC it calls `POST /api/v1/internal/cleanup-alerts` and the
  daily summary. It needs two repository Actions secrets,
  `RENDER_API_ENDPOINT` and `INTERNAL_API_KEY`, the second holding
  the same value as the Render env var of that name.

A UptimeRobot monitor ("Joule Dynamics backend") checks
`HEAD /health` every 5 minutes and keeps the service awake on
the free plan. It checks with HEAD, which is why the health
endpoints answer HEAD explicitly.

## Operations and monitoring

### Logs

Every log record is one JSON object with timestamp, level, logger
name, request id, session id, route, message and a details object.
Records go to stderr (so they appear in the Render log stream)
and to the `public.app_logs` table in Supabase, written by a
background listener thread in small batches, so logging never
slows a request. Logs are never written to a local file.

Useful row markers in `app_logs`: `[groq_call]` for model calls,
`[agent_loop] cap_hit` for turns that hit the call cap,
`[agent_loop] db_summary` for database calls per turn,
`[agent_loop] admission_rejected` and `[rag] admission_rejected`
for turns turned away at capacity, `[worker-heartbeat]` for
worker runs, `[operator-alert]` for notices already sent.

Every Groq attempt writes a `[groq_call]` row, including failed
attempts, which are marked `error` with the error text and Groq
code, so the ledger counts attempts and not just successes. When
a retry is skipped by the deadline check, the final error names
the attempts actually made instead of claiming the retries were
exhausted. One gap remains: the streaming synthesis path calls
the Groq client directly and writes no `[groq_call]` row, so
streamed turns are missing from the ledger.

### Tracing

Model calls are traced with Langfuse; the client is created at
startup and a failed auth check is logged but never stops the
app. OpenTelemetry instruments FastAPI requests, httpx calls and
Groq calls, and exports spans only when
`OTEL_EXPORTER_OTLP_ENDPOINT` is set.

### Operator alerts

A daily failure summary arrives by email at about 03:15 UTC
with the daily cleanup job. It lists failure counts for the last
24 hours by mode (`groq_call`, `embed`, `rpc`, `resend_send`,
`digest_send`, `session_store`, `dashboard_read`,
`admission_control`, `cap_hit`), or "No failures recorded."
Immediate (Tier 3) notices arrive at once, at most once per
window: daily Groq allowance used up, no scheduler heartbeat in
2 hours, background sends failing 3 runs in a row, embedding
failing 3 turns in a row, database down for more than one check.

When the daily Groq allowance is used up, chat answers "The
daily AI allowance is used up. Chat will be back tomorrow."
until midnight UTC. Nothing is broken; do not retry turns, as
each retry spends quota that is already gone.

To check the scheduler heartbeat, look at recent runs of the
Alert scheduler workflow in GitHub Actions, or query `app_logs`
for `[worker-heartbeat]` rows in the last 2 hours.

### Known limits

- One turn at a time works, but only just: a single turn took
  26.6 seconds against the 30 second budget in the 30 Dec 2026
  evaluation. Two turns admitted at once both timed out, because
  each needs about 3 main-model calls and those calls ran about
  11 seconds each under token-limit pressure.
- The per-minute token limit (8,000) is the concurrency
  bottleneck, not the daily 100 requests.
- The free tier supports roughly 30 chat turns a day before the
  daily quota is gone; the operating budget is 25 turns a day.
- The scheduler depends on GitHub Actions; missed runs delay
  alerts and digests until the next run that lands.
- Amara and tool discovery log an embedding failure but no
  success row, so the "embedding failing 3 turns in a row"
  notice counts methodology turns only.

## Measured performance

Measured in a single evaluation pass on 30 Dec 2026, 07:06 to
08:11 UTC, against the live Render deployment on the Groq free
tier with 2 workers. Conditions: route model gpt-oss-20b,
synthesis model gpt-oss-120b, fallback qwen3.8-27b, embedding
BGE-base 768-dim, 30 second route budget, 3 main-model calls
per turn.

| Area | Result |
| ---- | ------ |
| Amara RAG (15 questions) | 15 of 15 retrieved and grounded, p50 1.46s, max 3.28s |
| Methodology RAG (12 questions) | 11 of 12 retrieved, 12 of 12 answers correct, p50 about 6.5s |
| Single chat turn | 26.61s against the 30s budget |
| Streaming, time to first token | 3.46s and 3.94s in two turns |
| Load, 1 concurrent turn | 1 of 1 completed |
| Load, 2 concurrent turns | 1 of 2 completed, 1 admission 429 in 1.19s |
| Load, 3 concurrent turns | 0 of 3, 1 admission 429, 2 timed out at 30s |
| Load, 5 concurrent turns | 0 of 5, 3 admission 429s, 2 timed out at 30s |
| Cap probe | 3 main-model calls, exactly the cap, degraded flag and notice shown |
| Amara gate probe | 1 of 2 turns admitted, the other answered 429 in 0.8s |
| Groq use, main model | 63 attempts in the run; dashboard showed 70 requests that day, the difference being attempts outside the run plus failed attempts the old ledger did not record |
| Resend | Confirmation, unsubscribe, digest send and first live alert fire all proven with real links and real mails |

## Project structure

```
.
├── main.py                  FastAPI app, middleware, tracing setup, service root
├── config.py                Every setting, read from environment variables
├── requirements.txt         Pinned dependencies
├── Dockerfile               Python 3.11 slim, 2 uvicorn workers
├── kb_docs.py               Amara Home and Kitchen knowledge base
├── methodology_kb.json      Methodology knowledge base for PATH_B questions
├── unified_ingest.py        Idempotent sync of methodology documents and embeddings
├── routes/
│   ├── __init__.py          Mounts the v1 router
│   └── v1/
│       ├── __init__.py      Aggregates the v1 sub-routers
│       ├── real_estate.py   Pulse AI chat, sessions, dashboard data
│       ├── rag.py           Amara RAG chat and knowledge base refresh
│       ├── health.py        Liveness, health and readiness probes
│       └── alerts.py        Alert confirm and unsubscribe, internal workers
├── services/
│   ├── agent_loop.py        Chat turn orchestration, admission, streaming
│   ├── query_router.py      Intent classification (PATH_A, PATH_B, BOTH, ...)
│   ├── groq_client.py       Groq calls, retries, call budget, failure logging
│   ├── groq_service.py      Groq client setup
│   ├── embedding_service.py BGE embedding calls to the inference service
│   ├── tool_executor.py     Tool dispatch to Supabase RPCs
│   ├── tools.py             Tool registry and execution
│   ├── tool_schemas.py      Tool schemas for the synthesis model
│   ├── property_tool_schemas.py  Market and property tool schemas
│   ├── tool_compressor.py   Dynamic tool discovery by embedding rank
│   ├── universal_tool_schemas.py Universal action tools
│   ├── alert_tool_schema.py Alert subscription tool schema
│   ├── action_resolver.py   Follow-up action chips
│   ├── supabase_service.py  Supabase client and data access
│   ├── market_registry.py   Market registry cache
│   ├── session.py           Session issue, verification, history
│   ├── rate_limiter.py      Per-session and per-IP rate limits
│   ├── rag_admission.py     Amara admission gate
│   ├── alert_service.py     Alert subscription provisioning and email
│   ├── email_service.py     Resend primary and SMTP fallback dispatch
│   ├── operator_alerts.py   Daily summary and Tier 3 operator notices
│   ├── worker_heartbeat.py  Worker heartbeat rows in app_logs
│   ├── observability.py     Structured JSON logging to stderr and app_logs
│   ├── prompts.py           System prompts
│   └── appwrite_service.py  Report exports to Appwrite storage
├── workers/
│   ├── alert_evaluator.py   Evaluates active subscriptions
│   ├── digest_sender.py     Compiles and sends digests
│   └── alert_cleanup.py     Deletes unconfirmed subscriptions
└── tests/                   Pytest suite, mocked external calls
```

## Security notes

- Anonymous database access to price data is revoked; live
  anonymous read attempts are rejected. Privileged workers use
  the service role key, and the rate-limit store is writable by
  the service role only.
- The internal worker endpoints are protected by the
  `X-Internal-Key` header, with an optional IP allowlist as a
  second barrier.
- Session ids are server-signed with `SESSION_SIGNING_KEY` and
  carried in an HttpOnly cookie.
- No secret belongs in source control. Keys live in Render
  environment variables and GitHub Actions secrets only.
