"""Phase 2 follow-on tests: the two logging fixes from the final
evaluation (findings 3 and 4).

Finding 3: a structurally failed Groq attempt left no [groq_call]
row, so an ok-row ledger undercounted what Groq actually saw (the
dashboard showed 70 main-model requests against 63 log rows).
Finding 4: the final "all 3 retries exhausted" error overstated the
attempts made when a retry was skipped by the deadline check.

All Groq calls mocked: no Groq, Supabase, embedding service or
network calls happen here. DISABLE_DB_LOGGING=1 is set by the test
run, so setup_logger never attempts a Supabase write.
"""

import asyncio
import contextlib
import logging
import os
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

os.environ.setdefault("SUPABASE_URL", "https://dummy.supabase.co")
os.environ.setdefault(
    "SUPABASE_KEY",
    "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6ImR1bW15Iiwicm9sZSI6InNlcnZpY2Vfcm9sZSIsImlhdCI6MTcwMDAwMDAwMCwiZXhwIjoyMDAwMDAwMDAwfQ.dummy-signature")
os.environ.setdefault("SUPABASE_SERVICE_ROLE_KEY", os.environ["SUPABASE_KEY"])
os.environ.setdefault("GROQ_API_KEY", "test-groq-key")
os.environ.setdefault("EMBEDDING_MODEL_API_KEY", "test-embedding-key")
os.environ.setdefault("SESSION_SIGNING_KEY", "test-signing-key")
os.environ.setdefault("CONTACT_EMAIL", "test@example.com")

from config import (
    GROQ_FALLBACK_SYNTHESIS_MODEL,
    GROQ_ROUTE_MODEL,
    GROQ_SYNTHESIS_MODEL,
)


def run(coro):
    return asyncio.run(coro)


class _Capture(logging.Handler):
    """Collects log records emitted on one logger."""

    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(record)


@contextlib.contextmanager
def _captured(logger):
    handler = _Capture()
    logger.addHandler(handler)
    try:
        yield handler.records
    finally:
        logger.removeHandler(handler)


def _details(record):
    return getattr(record, "details", {}) or {}


def _groq_rows(records):
    return [r for r in records
            if r.getMessage().startswith("[groq_call]")]


class _FakeGroq:
    """Fake groq_client.chat.completions.create. `behavior` decides
    the response (or raises) per call. Every call is recorded in
    order, so tests count attempts per model."""

    def __init__(self, behavior):
        self.behavior = behavior
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.behavior(kwargs, len(self.calls))

    @property
    def client(self):
        return SimpleNamespace(chat=SimpleNamespace(completions=self))


def _fake_error(message, status, code, headers=None):
    """A Groq-shaped error: status on .response, headers on
    .response, and the message plus code in .body, as the real SDK
    raises."""
    exc = Exception(message)
    exc.response = SimpleNamespace(
        status_code=status, headers=headers or {})
    exc.body = {"error": {"message": message, "code": code}}
    return exc


def _structural_error():
    return _fake_error(
        "Bad request: invalid tool call payload", 400,
        "invalid_request_error")


def _unauthorized_error():
    return _fake_error(
        "Invalid API key provided", 401, "invalid_api_key")


def _per_minute_limit_error():
    return _fake_error(
        "Rate limit reached for model openai/gpt-oss-120b in organization "
        "org-x on requests per minute (RPM): Limit 10, Used 10, Requested 1. "
        "Please try again in 6s.",
        429, "rate_limit_exceeded",
        headers={"x-ratelimit-remaining-requests": "0"})


def _fake_response(content="ok"):
    return SimpleNamespace(
        usage=SimpleNamespace(
            prompt_tokens=10, completion_tokens=5, total_tokens=15),
        choices=[SimpleNamespace(
            message=SimpleNamespace(content=content, tool_calls=[]))],
    )


# --- Finding 3: failed attempts log a [groq_call] row ------------------------


@pytest.mark.parametrize("model", [
    GROQ_SYNTHESIS_MODEL,
    GROQ_ROUTE_MODEL,
    GROQ_FALLBACK_SYNTHESIS_MODEL,
])
def test_structural_400_logs_error_row_on_every_model(model, monkeypatch):
    """A structural 400 used to raise with no [groq_call] row at all.
    Now one error row lands, carrying the model, the Groq code and the
    error text, so the ledger counts the attempt."""
    import services.groq_client as gc

    fake = _FakeGroq(
        lambda kwargs, n: (_ for _ in ()).throw(_structural_error()))
    monkeypatch.setattr(gc, "groq_client", fake.client)
    with _captured(gc.logger) as records:
        with pytest.raises(Exception, match="invalid tool call payload"):
            run(gc.groq_call(
                model=model,
                messages=[{"role": "user", "content": "hi"}]))
    assert len(fake.calls) == 1
    rows = _groq_rows(records)
    assert len(rows) == 1
    details = _details(rows[0])
    assert details["model"] == model
    assert details["status"] == "error"
    assert details["groq_code"] == "invalid_request_error"
    assert "invalid tool call payload" in details["error"]
    assert details["latency_ms"] >= 0
    assert "ratelimit_remaining_requests" in details
    assert "ratelimit_remaining_tokens" in details


def test_non_retryable_401_logs_error_row(monkeypatch):
    """A non-retryable failure that is not structural (a 401 here)
    also used to raise with no row. It now logs the same error row."""
    import services.groq_client as gc

    fake = _FakeGroq(
        lambda kwargs, n: (_ for _ in ()).throw(_unauthorized_error()))
    monkeypatch.setattr(gc, "groq_client", fake.client)
    with _captured(gc.logger) as records:
        with pytest.raises(Exception, match="Invalid API key"):
            run(gc.groq_call(
                model=GROQ_ROUTE_MODEL,
                messages=[{"role": "user", "content": "hi"}]))
    assert len(fake.calls) == 1
    rows = _groq_rows(records)
    assert len(rows) == 1
    details = _details(rows[0])
    assert details["model"] == GROQ_ROUTE_MODEL
    assert details["status"] == "error"
    assert details["groq_code"] == "invalid_api_key"


def test_groq_call_sync_logs_error_row_on_failure(monkeypatch):
    """The sync variant already logged its failures; this pins that
    behaviour so a later change cannot silently drop it."""
    import services.groq_client as gc

    fake = _FakeGroq(
        lambda kwargs, n: (_ for _ in ()).throw(_structural_error()))
    with _captured(gc.logger) as records:
        with pytest.raises(Exception, match="invalid tool call payload"):
            gc.groq_call_sync(
                model=GROQ_SYNTHESIS_MODEL,
                messages=[{"role": "user", "content": "hi"}],
                client=fake.client)
    assert len(fake.calls) == 1
    rows = _groq_rows(records)
    assert len(rows) == 1
    assert _details(rows[0])["status"] == "error"
    assert _details(rows[0])["model"] == GROQ_SYNTHESIS_MODEL


# --- Finding 4: the final error names the attempts actually made -------------


def test_retry_skipped_by_deadline_names_attempts_made(monkeypatch):
    """One per-minute 429 with 3 seconds left: the 6 second named
    wait plus a typical 5 second call would pass the deadline, so no
    retry starts. The error must say 1 of 3 attempts were made, never
    that the retries were exhausted."""
    import services.groq_client as gc

    fake = _FakeGroq(
        lambda kwargs, n: (_ for _ in ()).throw(_per_minute_limit_error()))
    monkeypatch.setattr(gc, "groq_client", fake.client)
    sleeps = []
    monkeypatch.setattr(
        gc.asyncio, "sleep",
        AsyncMock(side_effect=lambda d: sleeps.append(d)))
    with _captured(gc.logger) as records:
        with pytest.raises(RuntimeError) as excinfo:
            run(gc.groq_call(
                model=GROQ_SYNTHESIS_MODEL,
                messages=[{"role": "user", "content": "hi"}],
                turn_deadline=time.monotonic() + 3))
    assert len(fake.calls) == 1
    assert sleeps == []
    assert "1 of 3 attempts made" in str(excinfo.value)
    assert "retry skipped" in str(excinfo.value)
    assert "retries exhausted" not in str(excinfo.value)
    skipped = [r for r in records
               if _details(r).get("status") == "retry_skipped_deadline"]
    assert len(skipped) == 1


def test_all_attempts_made_names_all_attempts_failed(monkeypatch):
    """Three per-minute 429s with no deadline: all 3 attempts run,
    and the error says all 3 attempts failed, not that 3 retries were
    exhausted (3 attempts are 1 first try and 2 retries)."""
    import services.groq_client as gc

    fake = _FakeGroq(
        lambda kwargs, n: (_ for _ in ()).throw(_per_minute_limit_error()))
    monkeypatch.setattr(gc, "groq_client", fake.client)
    sleeps = []
    monkeypatch.setattr(
        gc.asyncio, "sleep",
        AsyncMock(side_effect=lambda d: sleeps.append(d)))
    with pytest.raises(RuntimeError) as excinfo:
        run(gc.groq_call(
            model=GROQ_SYNTHESIS_MODEL,
            messages=[{"role": "user", "content": "hi"}]))
    assert len(fake.calls) == 3
    assert sleeps == [6.0, 6.0]
    assert "all 3 attempts failed" in str(excinfo.value)
    assert "retries exhausted" not in str(excinfo.value)
