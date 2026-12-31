"""Phase 2 follow-on tests: streamed synthesis writes [groq_call] rows.

The streaming synthesis path used to call the Groq client directly
and bypass groq_call, so a streamed attempt never wrote a [groq_call]
row, success or failure, and the ledger undercounted what Groq
actually saw. Every streamed attempt now writes one row, like the
non-streaming path does after PR #31. The stream exposes no usage
object, so a success row carries model, latency and status, with no
token counts. This matters because the production frontend calls the
streaming endpoint (/api/v1/real-estate/chat/stream), so real turns
take this path.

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
    GROQ_SYNTHESIS_MODEL,
    GROQ_THIRD_SYNTHESIS_MODEL,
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


def _fake_chunk(content):
    return SimpleNamespace(choices=[SimpleNamespace(
        delta=SimpleNamespace(content=content))])


class _FakeGroq:
    """Fake groq_client.chat.completions.create. `behavior` decides
    the response (or raises) per call. A call with stream=True
    returns a list of chunks instead of a completion. `.client` is
    the shaped client object _stream_synthesis calls through."""

    def __init__(self, behavior):
        self.behavior = behavior
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.behavior(kwargs, len(self.calls))

    @property
    def client(self):
        return SimpleNamespace(chat=SimpleNamespace(completions=self))


def _groq_error(message, status, code, headers=None):
    """A Groq-shaped error: status on .response, headers on .response,
    and the message plus code in .body, as the real SDK raises."""
    exc = Exception(message)
    exc.response = SimpleNamespace(
        status_code=status, headers=headers or {})
    exc.body = {"error": {"message": message, "code": code}}
    return exc


def _server_error():
    return _groq_error("Internal server error", 500, "internal_error")


def _daily_limit_error():
    return _groq_error(
        "Rate limit reached for model openai/gpt-oss-120b in organization "
        "org-x on requests per day (RPD): Limit 100, Used 100, Requested 1. "
        "Please try again in 23h59m59s.",
        429, "rate_limit_exceeded",
        headers={"x-ratelimit-remaining-requests": "0",
                 "x-ratelimit-remaining-tokens": "0"})


def _drain(monkeypatch, fake, messages=None):
    """Drains _stream_synthesis with the fake client and returns the
    streamed tokens joined."""
    import services.agent_loop as al
    import services.groq_client as gc

    monkeypatch.setattr(al, "_gc", fake.client)

    async def drain():
        events = []
        async for event in al._stream_synthesis(
                messages or [{"role": "user", "content": "hi"}],
                asyncio.get_running_loop(),
                budget=gc.MainModelBudget()):
            events.append(event)
        return events

    events = run(drain())
    return "".join(e["token"] for e in events if e["type"] == "token")


def test_streamed_success_logs_groq_call_row(monkeypatch):
    """A streamed synthesis that answers used to write no [groq_call]
    row at all. Now one ok row lands, carrying the model, the latency
    and the stream marker, with no token counts, because the stream
    exposes no usage object."""
    import services.groq_client as gc

    fake = _FakeGroq(lambda kwargs, n: [_fake_chunk("Streamed answer.")])
    with _captured(gc.logger) as records:
        tokens = _drain(monkeypatch, fake)
    assert tokens == "Streamed answer."
    assert len(fake.calls) == 1
    assert fake.calls[0]["stream"] is True
    rows = _groq_rows(records)
    assert len(rows) == 1
    details = _details(rows[0])
    assert details["model"] == GROQ_SYNTHESIS_MODEL
    assert details["status"] == "ok"
    assert details["stream"] is True
    assert details["prompt_tokens"] is None
    assert details["completion_tokens"] is None
    assert details["total_tokens"] is None
    assert details["latency_ms"] >= 0


def test_streamed_failure_then_success_logs_both_rows(monkeypatch):
    """A streamed attempt that fails on the first model and answers
    on the second writes one error row for the failed model and one
    ok row for the model that answered, so the ledger counts both
    attempts."""
    import services.groq_client as gc

    def behavior(kwargs, n):
        if n == 1:
            raise _server_error()
        return [_fake_chunk("Streamed answer.")]

    fake = _FakeGroq(behavior)
    with _captured(gc.logger) as records:
        tokens = _drain(monkeypatch, fake)
    assert tokens == "Streamed answer."
    assert len(fake.calls) == 2
    rows = _groq_rows(records)
    assert len(rows) == 2
    failed = _details(rows[0])
    assert failed["model"] == GROQ_SYNTHESIS_MODEL
    assert failed["status"] == "error"
    assert failed["groq_code"] == "internal_error"
    assert "Internal server error" in failed["error"]
    answered = _details(rows[1])
    assert answered["model"] == GROQ_FALLBACK_SYNTHESIS_MODEL
    assert answered["status"] == "ok"
    assert answered["stream"] is True


def test_streamed_daily_limit_logs_error_row_then_succeeds(monkeypatch):
    """A daily limit on the first streamed model writes an error row
    for it, and the stream still falls through to the next model and
    answers, with an ok row for that model."""
    import services.groq_client as gc

    def behavior(kwargs, n):
        if n == 1:
            raise _daily_limit_error()
        return [_fake_chunk("Streamed answer.")]

    fake = _FakeGroq(behavior)
    with _captured(gc.logger) as records:
        tokens = _drain(monkeypatch, fake)
    assert tokens == "Streamed answer."
    assert len(fake.calls) == 2
    rows = _groq_rows(records)
    assert len(rows) == 2
    failed = _details(rows[0])
    assert failed["model"] == GROQ_SYNTHESIS_MODEL
    assert failed["status"] == "error"
    assert failed["groq_code"] == "rate_limit_exceeded"
    assert _details(rows[1])["status"] == "ok"


def test_streamed_timeout_logs_timeout_row(monkeypatch):
    """A streamed attempt that times out on every model writes one
    timeout row per model, and the stream answers with the fallback
    token."""
    import services.agent_loop as al
    import services.groq_client as gc

    def behavior(kwargs, n):
        time.sleep(1)
        return [_fake_chunk("too late")]

    fake = _FakeGroq(behavior)
    monkeypatch.setattr(al, "GROQ_CALL_TIMEOUT_SECONDS", 0.2)
    started = time.monotonic()
    with _captured(gc.logger) as records:
        tokens = _drain(monkeypatch, fake)
    elapsed = time.monotonic() - started
    assert elapsed < 3
    assert tokens == al._REPLY_FALLBACK
    assert len(fake.calls) == 3
    rows = _groq_rows(records)
    assert len(rows) == 3
    for row in rows:
        details = _details(row)
        assert details["status"] == "timeout"
        assert details["latency_ms"] == 200
    assert [d["model"] for d in (_details(r) for r in rows)] == [
        GROQ_SYNTHESIS_MODEL,
        GROQ_FALLBACK_SYNTHESIS_MODEL,
        GROQ_THIRD_SYNTHESIS_MODEL,
    ]
