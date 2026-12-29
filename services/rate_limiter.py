"""
services/rate_limiter.py
────────────────────────
Session rate limiter enforcing minute and daily rate limits.

Phase 2 WS5 (G1, Q1): the counters live in a shared store, so the
limits are enforced as stated with two workers and survive a
redeploy. The shared store is the rate_limit_counters table (see
misc/phase2_ws5_rate_limit_counters.sql, PENDING AUTHORISATION). Until
that table exists, the Supabase store fails fast and the limiter falls
back to per-worker memory, which is the previous behaviour, so chat
keeps working before the migration lands. The daily window is a
rolling 24 hours from the first request, per Q1.
"""

import time
from fastapi import HTTPException, Request

from services.observability import setup_logger

logger = setup_logger(__name__)

# Phase 2 WS5 (G1): the rate_limit_counters table. One row per key
# (a raw session id for chat, "issue:<ip>" for issuance).
_RATE_LIMIT_TABLE = "rate_limit_counters"

# How long a failed shared store stays disabled before the limiter
# tries it again: one fast failure per minute per worker at most,
# instead of one per turn while the table is missing.
_STORE_DISABLE_SECONDS = 60


def get_client_ip(request: Request) -> str:
    """Returns the caller IP for rate limiting, stable behind proxies.

    The service runs behind Cloudflare and Render, so request.client.host
    is the direct peer IP, which varies from call to call and makes a
    per IP limit unenforceable live. Prefer the header the proxy chain
    sets: CF-Connecting-IP is set by Cloudflare to the IP it saw, then
    the leftmost entry of X-Forwarded-For, then the direct peer IP.
    Only the leftmost X-Forwarded-For entry is used, so extra entries
    appended downstream do not change the key.
    """
    forwarded = request.headers.get("cf-connecting-ip")
    if forwarded:
        forwarded = forwarded.strip()
        if forwarded:
            return forwarded
    xff = request.headers.get("x-forwarded-for")
    if xff:
        first = xff.split(",")[0].strip()
        if first:
            return first
    if request.client:
        return request.client.host
    return "unknown"


class _StoreUnavailable(Exception):
    """Raised when the shared store cannot be read or written."""


def _fresh_state() -> dict:
    """An empty counter state: no minute hits, no daily count, and a
    daily reset in the past so the first request starts a fresh
    rolling 24 hour window."""
    return {"minute_hits": [], "daily_count": 0, "daily_reset_at": 0.0}


class _MemoryRateLimitStore:
    """Per-process counter store: the previous behaviour, kept as the
    fallback while the shared table is missing and as the store tests
    share between limiter instances to simulate two workers."""

    def __init__(self):
        self._rows: dict[str, dict] = {}

    def load(self, key: str) -> dict | None:
        row = self._rows.get(key)
        return dict(row) if row is not None else None

    def save(self, key: str, state: dict) -> None:
        self._rows[key] = dict(state)

    def delete_stale(self, cutoff: float) -> None:
        stale = [
            key for key, row in self._rows.items()
            if row.get("daily_reset_at", 0) < cutoff
            and not any(t >= cutoff for t in row.get("minute_hits", []))
        ]
        for key in stale:
            del self._rows[key]


class _SupabaseRateLimitStore:
    """Shared counter store backed by the rate_limit_counters table.

    One row per key, with minute_hits as a JSONB list of epoch
    seconds, daily_count, and daily_reset_at as an epoch float. On any
    database error (including the table not existing yet) the store
    raises _StoreUnavailable and disables itself for a minute, so the
    limiter falls back to memory instead of failing the turn.
    """

    def __init__(self, client=None):
        # The client is resolved lazily so importing this module never
        # builds a Supabase client at import time.
        self._client = client
        self._disabled_until = 0.0

    def _get_client(self):
        if self._client is None:
            from services.supabase_service import supabase_admin
            self._client = supabase_admin
        return self._client

    def _check_available(self) -> None:
        if time.monotonic() < self._disabled_until:
            raise _StoreUnavailable("shared rate limit store disabled")
        try:
            self._get_client()
        except Exception as exc:
            self._disable(f"client unavailable: {exc}")

    def _disable(self, reason: str) -> None:
        self._disabled_until = time.monotonic() + _STORE_DISABLE_SECONDS
        logger.warning(
            "[rate_limiter] shared store unavailable, falling back "
            f"to memory: {reason}")

    def load(self, key: str) -> dict | None:
        self._check_available()
        try:
            res = (
                self._get_client().table(_RATE_LIMIT_TABLE)
                .select("minute_hits,daily_count,daily_reset_at")
                .eq("key", key)
                .execute()
            )
        except Exception as exc:
            self._disable(str(exc)[:200])
            raise _StoreUnavailable(str(exc)) from exc
        rows = res.data or []
        if not rows:
            return None
        row = rows[0]
        return {
            "minute_hits": [float(t) for t in (row.get("minute_hits") or [])],
            "daily_count": int(row.get("daily_count") or 0),
            "daily_reset_at": float(row.get("daily_reset_at") or 0),
        }

    def save(self, key: str, state: dict) -> None:
        self._check_available()
        try:
            self._get_client().table(_RATE_LIMIT_TABLE).upsert({
                "key": key,
                "minute_hits": [float(t) for t in state["minute_hits"]],
                "daily_count": int(state["daily_count"]),
                "daily_reset_at": float(state["daily_reset_at"]),
            }).execute()
        except Exception as exc:
            self._disable(str(exc)[:200])
            raise _StoreUnavailable(str(exc)) from exc

    def delete_stale(self, cutoff: float) -> None:
        # Stale shared rows are pruned by the migration's note, not on
        # the request path: a delete on every turn would cost a
        # database call per chat turn. This is a no-op here.
        return None


def _is_idle_state(state: dict, cutoff: float) -> bool:
    """True when a counter state has no recent activity."""
    hits = state.get("minute_hits") or []
    return (not hits or max(hits) < cutoff) \
        and state.get("daily_reset_at", 0) < cutoff


class SessionRateLimiter:
    """Tracks per-session requests against RPM and daily quotas.

    The counters live in the shared store passed in, or the Supabase
    table by default, so two workers enforce one limit. When the
    shared store is unavailable the limiter falls back to a
    per-process memory store for that call, so chat keeps working.
    """

    def __init__(self, requests_per_minute: int = 10, max_daily: int = 50,
                 store=None):
        self.rpm = requests_per_minute
        self.max_daily = max_daily
        self._store = store if store is not None else _SupabaseRateLimitStore()
        self._memory_fallback = _MemoryRateLimitStore()

    def evict_stale(self, max_idle_seconds: int = 90_000) -> None:
        """Evicts fallback counters idle for longer than max_idle_seconds
        to prevent memory leaks. The shared table is not pruned here:
        a delete on every turn would cost a database call per chat."""
        cutoff = time.time() - max_idle_seconds
        self._memory_fallback.delete_stale(cutoff)

    def _load_state(self, client_id: str) -> dict:
        """Loads the counter state, falling back to memory when the
        shared store is unavailable."""
        try:
            state = self._store.load(client_id)
        except _StoreUnavailable:
            return self._memory_fallback.load(client_id) or _fresh_state()
        return state or _fresh_state()

    def _save_state(self, client_id: str, state: dict) -> None:
        """Saves the counter state, falling back to memory when the
        shared store is unavailable."""
        try:
            self._store.save(client_id, state)
        except _StoreUnavailable:
            self._memory_fallback.save(client_id, state)

    def _daily_message(self, kind: str) -> str:
        """The daily-limit wording names the cap that tripped (G1):
        new chats for issuance, messages for a chat session."""
        if kind == "issue":
            return (
                f"Daily limit of {self.max_daily} new chats reached. "
                "Please try again tomorrow."
            )
        return (
            f"Daily limit of {self.max_daily} messages reached for "
            "this session."
        )

    def _rpm_message(self, kind: str) -> str:
        """The minute-limit wording names issuance (G1): opening new
        chats is not 'sending another question'."""
        if kind == "issue":
            return (
                "Too many new chats. Please wait a minute before "
                "starting another."
            )
        return (
            "Rate limit exceeded. Please wait 1 minute before sending "
            "another question."
        )

    def _check_daily_limit(self, client_id: str, now: float, state: dict,
                           kind: str):
        """Verifies the rolling 24-hour request quota (Q1: rolling 24
        hours, not a calendar day)."""
        if now > state["daily_reset_at"]:
            state["daily_count"] = 0
            state["daily_reset_at"] = now + 86400

        if state["daily_count"] >= self.max_daily:
            raise HTTPException(
                status_code=429,
                detail=self._daily_message(kind)
            )

    def _check_rpm_limit(self, client_id: str, now: float, state: dict,
                         kind: str):
        """Verifies the rolling 60-second window quota."""
        window = [t for t in state["minute_hits"] if now - t < 60]
        state["minute_hits"] = window

        if len(window) >= self.rpm:
            raise HTTPException(
                status_code=429,
                detail=self._rpm_message(kind)
            )

    def check_rate_limit(self, client_id: str, kind: str = "chat"):
        """Validates a request against the minute and daily quotas.

        kind is "chat" for a chat turn (keyed by raw session id) or
        "issue" for session issuance (keyed by caller IP), so each
        wording names the limit that tripped. The state is loaded from
        the shared store, both limits are checked, and the counts are
        saved only when the request passes both, so a rejected request
        never consumes quota.
        """
        now = time.time()
        self.evict_stale()
        state = self._load_state(client_id)
        self._check_daily_limit(client_id, now, state, kind)
        self._check_rpm_limit(client_id, now, state, kind)

        state["minute_hits"].append(now)
        state["daily_count"] += 1
        self._save_state(client_id, state)


limiter = SessionRateLimiter()
