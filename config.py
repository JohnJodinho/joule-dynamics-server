"""
Configuration constants loaded from environment variables for Joule Dynamics backend.

Key settings:
  - MARKET_CACHE_TTL_SECONDS: Background refresh interval for market registry (default 300s).
  - GEOCODE_COUNTRY_FILTER: Optional ISO 3166-1 alpha-2 country code(s) to restrict Mapbox geocoding.
"""

import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")

GROQ_ROUTE_MODEL = os.environ.get("GROQ_ROUTE_MODEL", "openai/gpt-oss-20b")
GROQ_FALLBACK_ROUTE_MODEL = os.environ.get(
    "GROQ_FALLBACK_ROUTE_MODEL", "qwen/qwen3.8-27b"
)

GROQ_SYNTHESIS_MODEL = os.environ.get(
    "GROQ_SYNTHESIS_MODEL", "openai/gpt-oss-120b")
GROQ_FALLBACK_SYNTHESIS_MODEL = os.environ.get(
    "GROQ_FALLBACK_SYNTHESIS_MODEL", "qwen/qwen3.8-27b"
)

# Phase 2 WS5 (FM6): the third distinct model in the synthesis chain.
# The chain used to try qwen/qwen3.8-27b twice (fallback synthesis and
# fallback route are the same model). The third attempt is now the route
# model, openai/gpt-oss-20b, which has its own quota and is a verified
# live model. Chain: 120b, then qwen/qwen3.8-27b, then gpt-oss-20b,
# with no model tried twice. Overridable by env var.
GROQ_THIRD_SYNTHESIS_MODEL = os.environ.get(
    "GROQ_THIRD_SYNTHESIS_MODEL", GROQ_ROUTE_MODEL)


def _parse_int_env(name: str, default: int) -> int:
    """Reads an int env var, falling back to the default when missing
    or not an integer, clamped to a minimum of 1."""
    try:
        value = int(os.environ.get(name, "") or default)
    except (TypeError, ValueError):
        return default
    return max(1, value)


# Phase 2 WS4 (C1, C2, C3): the per-turn call budget for the main model
# and the fallback models, plus the retry count. Raising the tier means
# setting GROQ_MAX_MAIN_MODEL_CALLS_PER_TURN higher in Render only.
# No code change, no redeploy beyond the config change.
GROQ_MAX_MAIN_MODEL_CALLS_PER_TURN = _parse_int_env(
    "GROQ_MAX_MAIN_MODEL_CALLS_PER_TURN", 3)
GROQ_MAX_FALLBACK_CALLS_PER_TURN = _parse_int_env(
    "GROQ_MAX_FALLBACK_CALLS_PER_TURN", 3)
GROQ_MAX_RETRIES_PER_CALL = _parse_int_env("GROQ_MAX_RETRIES_PER_CALL", 3)

# Phase 2 WS6 (L1, L2, L4, L5): admission control, not concurrency.
# John's decision 29 Dec 2026: turns run one at a time. The free tier
# cannot run 5 concurrent turns (the first-call burst alone breaches
# the 8,000 TPM limit), so excess turns are answered immediately with
# 429 instead of burning quota for 30 seconds and then 504. Raising
# the tier means setting CHAT_MAX_CONCURRENT_TURNS higher in Render
# only, plus a paid Groq tier with the headroom; no code change.
# CHAT_ADMISSION_RETRY_AFTER_SECONDS is the fallback N for the
# try-again message when no running turn is tracked (defensive only;
# normally N comes from the running turn's remaining route budget).
CHAT_MAX_CONCURRENT_TURNS = _parse_int_env(
    "CHAT_MAX_CONCURRENT_TURNS", 1)
CHAT_ADMISSION_RETRY_AFTER_SECONDS = _parse_int_env(
    "CHAT_ADMISSION_RETRY_AFTER_SECONDS", 30)

# Amara gate (John's decision 29 Dec 2026: "Amara gets its own gate
# as well"): the Amara RAG route shares the chat Groq quotas through
# a direct client, so it gets its own admission semaphore,
# independent of the chat gate. Defaults to 1 concurrent Amara turn.
# RAG_ADMISSION_RETRY_AFTER_SECONDS is the fallback N for the
# try-again message when no running turn is tracked (defensive only;
# normally N comes from the running turn's remaining route budget).
RAG_MAX_CONCURRENT_TURNS = _parse_int_env(
    "RAG_MAX_CONCURRENT_TURNS", 1)
RAG_ADMISSION_RETRY_AFTER_SECONDS = _parse_int_env(
    "RAG_ADMISSION_RETRY_AFTER_SECONDS", 30)

SUPABASE_URL = os.environ.get("SUPABASE_URL", "")
SUPABASE_KEY = os.environ.get("SUPABASE_KEY", "")
EMBEDDING_MODEL_API_KEY = os.environ.get(
    "EMBEDDING_MODEL_API_KEY", os.environ.get("RAG_API_KEY", "")
)
EMBEDDING_API_BASE_URL = os.environ.get(
    "EMBEDDING_API_BASE_URL",
    "https://johnalbarkaibrahim-sentimentscope.hf.space",
).rstrip("/")

# Phase 7: one embedding model for every caller, BGE 768-dim, served by
# the shared inference service. No per-caller model parameter exists.
EMBEDDING_MODEL_ALIAS = os.environ.get(
    "EMBEDDING_MODEL_ALIAS", "bge-base-768-v1")
EMBEDDING_DIMENSIONS = 768

# Phase 7, RAG-02: the methodology RAG similarity threshold, in one place.
# It matches the match_re_methodology SQL default of 0.5.
METHODOLOGY_RAG_THRESHOLD = float(
    os.environ.get("METHODOLOGY_RAG_THRESHOLD", "0.5"))

# Phase 7, RAG-04: one normalize flag per product. Flipping a flag in
# config changes ingest and query together for that product.
# Real estate paths (methodology ingest and search, tool discovery) use
# False; Amara RAG (KB docs and question) uses True.
REAL_ESTATE_EMBEDDING_NORMALIZE = False
AMARA_EMBEDDING_NORMALIZE = True

# DAT-08: the one window table for rate change windows, in days. Every
# default below (SQL functions in misc/pulse_ai_revamped_rpcs.sql and the
# Python normalizers in services/supabase_service.py) reads from this
# table, and the reference doc states the same values. Trend 14, anomaly
# 30, spike 7, volatile 14, rate changes 7.
RATE_WINDOW_DAYS = {
    "trend": 14,
    "anomaly": 30,
    "spike": 7,
    "volatile": 14,
    "rate_changes": 7,
}

APP_WRITE_PROJECT_ID = os.environ.get("APP_WRITE_PROJECT_ID", "")
APP_WRITE_API_ENDPOINT = os.environ.get("APP_WRITE_API_ENDPOINT", "")
APP_WRITE_API_KEY = os.environ.get("APP_WRITE_API_KEY", "")
APP_WRITE_BUCKET_ID = os.environ.get("APP_WRITE_BUCKET_ID", "")

MAPBOX_ACCESS_TOKEN = os.environ.get("MAPBOX_ACCESS_TOKEN", "")
CONTACT_EMAIL = os.environ.get("CONTACT_EMAIL", "")
CONTACT_WHATSAPP = os.environ.get("CONTACT_WHATSAPP", "")

# BE-11: the contact defaults were placeholders (hello@example.com and
# 1234567890) that leaked into user-facing output. They are empty now,
# and the app fails at startup with a named error if CONTACT_EMAIL is
# unset, instead of silently sending users to a fake address.
if not CONTACT_EMAIL:
    raise RuntimeError(
        "CONTACT_EMAIL is not set. Set CONTACT_EMAIL to the business "
        "contact email (e.g. john@jouledynamics.me)."
    )

MARKET_CACHE_TTL_SECONDS = int(
    os.environ.get("MARKET_CACHE_TTL_SECONDS", "300"))
GEOCODE_COUNTRY_FILTER = os.environ.get("GEOCODE_COUNTRY_FILTER", "")

EMAIL_SMTP_HOST = os.environ.get("EMAIL_SMTP_HOST", "smtp.gmail.com")
EMAIL_SMTP_PORT = int(os.environ.get("EMAIL_SMTP_PORT", "587"))
EMAIL_FROM_ADDRESS = os.environ.get(
    "EMAIL_FROM_ADDRESS", "jouledynamicscto@gmail.com")
EMAIL_SMTP_PASSWORD = os.environ.get("EMAIL_SMTP_PASSWORD", "")
RESEND_API_KEY = os.environ.get("RESEND_API_KEY", "")
RESEND_FROM_ADDRESS = os.environ.get(
    "RESEND_FROM_ADDRESS",
    "Pulse AI <onboarding@resend.dev>",
)
ALERT_BASE_URL = os.environ.get(
    "ALERT_BASE_URL",
    os.environ.get("RENDER_EXTERNAL_URL", os.environ.get(
        "CONFIRMATION_BASE_URL", "")),
)
SUPABASE_SERVICE_ROLE_KEY = os.environ.get(
    "SUPABASE_SERVICE_ROLE_KEY", os.environ.get("SUPABASE_KEY", "")
)
INTERNAL_API_KEY = os.environ.get("INTERNAL_API_KEY", "")

# Phase 2 WS2 2.4 (Q9): operator notices go by email to this address.
# Overridable by env var; the default is the address John chose.
OPERATOR_ALERT_EMAIL = os.environ.get(
    "OPERATOR_ALERT_EMAIL", "john.albarka.ibrahim@gmail.com")
# Phase 2 WS2 2.4: the Tier 3 missed-run window, in hours. Flag when
# no successful worker heartbeat row exists inside this window.
OPERATOR_MISSED_RUN_HOURS = int(
    os.environ.get("OPERATOR_MISSED_RUN_HOURS", "2"))

# SEC-06: second barrier for the internal worker endpoints. Comma
# separated list of caller IPs or CIDR blocks allowed to call them,
# in addition to the X-Internal-Key header. Empty means no IP check:
# the GitHub Actions runner IPs change on every run and cannot be
# listed, so the header stays the only barrier until a list is set.
INTERNAL_ALLOWED_IPS = [
    entry.strip()
    for entry in os.environ.get("INTERNAL_ALLOWED_IPS", "").split(",")
    if entry.strip()
]
SESSION_SIGNING_KEY = os.environ.get("SESSION_SIGNING_KEY", "")
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.environ.get(
        "ALLOWED_ORIGINS",
        "https://jouledynamics.me,https://www.jouledynamics.me",
    ).split(",")
    if origin.strip()
]
ALERT_COOLDOWN_HOURS = int(os.environ.get("ALERT_COOLDOWN_HOURS", "24"))
MAX_SUBSCRIPTIONS_PER_EMAIL = int(
    os.environ.get("MAX_SUBSCRIPTIONS_PER_EMAIL", "5"))
CONFIRMATION_EXPIRY_HOURS = int(
    os.environ.get("CONFIRMATION_EXPIRY_HOURS", "48"))
