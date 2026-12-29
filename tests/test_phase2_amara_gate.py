"""Amara admission gate tests.

John's decision 29 Dec 2026: "Amara gets its own gate as well."
The Amara RAG route shares the chat Groq quotas through a direct
client, so it gets its own admission semaphore, independent of the
chat gate in services/agent_loop. A semaphore of 1 guards the route
and an excess turn is answered immediately with 429 and a try-again
message, instead of burning quota for 30 seconds and then 504.

All Groq, embedding and Supabase calls are mocked: no Groq,
embedding service or network calls happen here. Route-level tests
run through the real FastAPI app in process, over httpx ASGI
transport, with the per-IP rate limiter stubbed out (it is not what
this file tests). The dummy env values are exported by the test run,
not by this file. DISABLE_DB_LOGGING=1 is set by the test run, so
setup_logger never attempts a Supabase write.
"""

import asyncio
import contextlib
import logging
import os
import threading
import time
from types import SimpleNamespace

import pytest

os.environ.setdefault("SUPABASE_URL", "https://dummy.supabase.co")
os.environ.setdefault(
    "SUPABASE_KEY",
    "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6ImR1bW15Iiwicm9sZSI6InNlcnZpY2Vfcm9sZSIsImlhdCI6MTcwMDAwMDAwMCwiZXhwIjoyMDAwMDAwMDAwfQ.dummy-signature")
os.environ.setdefault("SUPABASE_SERVICE_ROLE_KEY", os.environ["SUPABASE_KEY"])
os.environ.setdefault("GROQ_API_KEY", "test-groq-key")
os.environ.setdefault("EMBEDDING_MODEL_API_KEY", "test-embedding-key")
os.environ.setdefault("SESSION_SIGNING_KEY", "test-signing-key")

_ANSWER = "Amara answer: delivery takes 3 to 5 business days."
_SOURCES = ["delivery"]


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


def _rejection_rows(records):
    return [r for r in records
            if r.getMessage() == "[rag] admission_rejected"]


def _stub_limiter(monkeypatch):
    """The per-IP rate limiter is not under test here; stub it out
    so the gate tests never trip the 10 per minute cap."""
    import routes.v1.rag as rag

    monkeypatch.setattr(
        rag, "limiter",
        SimpleNamespace(check_rate_limit=lambda *a, **k: None))


def _blocking_run(monkeypatch, entered, release):
    """Replaces _run_rag with a turn that blocks until `release` is
    set, so the turn holds the admission slot. Sets `entered` on
    entry, so the test knows the slot is held before it fires the
    second turn. Runs in a worker thread (the route calls it through
    asyncio.to_thread), so the events are threading events."""
    import routes.v1.rag as rag

    def _run(question):
        entered.set()
        release.wait(timeout=10)
        return _ANSWER, list(_SOURCES)

    monkeypatch.setattr(rag, "_run_rag", _run)
    return rag


def _quick_run(monkeypatch):
    """Replaces _run_rag with a turn that answers at once."""
    import routes.v1.rag as rag

    monkeypatch.setattr(
        rag, "_run_rag", lambda q: (_ANSWER, list(_SOURCES)))
    return rag


async def _rag_client():
    import httpx
    from main import app

    transport = httpx.ASGITransport(app=app)
    return httpx.AsyncClient(transport=transport, base_url="http://test")


# --- Config --------------------------------------------------------------------


def test_1_config_defaults_and_fallback(monkeypatch):
    import config
    import services.rag_admission as ra

    assert config.RAG_MAX_CONCURRENT_TURNS == 1
    assert config.RAG_ADMISSION_RETRY_AFTER_SECONDS == 30
    # The gate reads the same values the config module parsed.
    assert ra.RAG_MAX_CONCURRENT_TURNS == 1
    assert ra.RAG_ADMISSION_RETRY_AFTER_SECONDS == 30
    # An invalid value falls back to the default, as with the WS4 vars.
    monkeypatch.setenv("AMARA_TEST_VAR", "not-an-int")
    assert config._parse_int_env("AMARA_TEST_VAR", 1) == 1
    monkeypatch.setenv("AMARA_TEST_VAR", "0")
    assert config._parse_int_env("AMARA_TEST_VAR", 1) == 1
    monkeypatch.setenv("AMARA_TEST_VAR", "-5")
    assert config._parse_int_env("AMARA_TEST_VAR", 1) == 1
    monkeypatch.setenv("AMARA_TEST_VAR", "2")
    assert config._parse_int_env("AMARA_TEST_VAR", 1) == 2
    assert config._parse_int_env("AMARA_MISSING_VAR", 1) == 1


# --- Acceptance 1: a second concurrent Amara turn is answered 429 immediately -----


def test_2_second_concurrent_turn_returns_429_at_the_route(monkeypatch):
    import services.rag_admission as ra

    _stub_limiter(monkeypatch)
    entered = threading.Event()
    release = threading.Event()
    _blocking_run(monkeypatch, entered, release)

    async def _run():
        async with await _rag_client() as client:
            first = asyncio.create_task(client.post(
                "/api/v1/rag/chat",
                json={"question": "How long does delivery take?"}))
            # Wait until the first turn is inside _run_rag, holding
            # the slot, before firing the second turn.
            await asyncio.to_thread(entered.wait, 5)
            assert entered.is_set()
            started = time.monotonic()
            second = await client.post(
                "/api/v1/rag/chat",
                json={"question": "How long does delivery take?"})
            elapsed = time.monotonic() - started
            # 429 immediately, not after the 30 second route budget.
            assert elapsed < 1.0
            assert second.status_code == 429
            body = second.json()
            assert body["error"]["code"] == "RAG_BUSY"
            assert body["error"]["retryable"] is True
            retry_after = int(second.headers["Retry-After"])
            assert 1 <= retry_after <= 30
            assert body["error"]["message"] == (
                "At capacity. Please try "
                f"again in {retry_after} seconds.")
            # The running turn is fresh, so N is close to the full 30
            # second route budget: an honest upper bound on the wait.
            assert retry_after >= 25
            release.set()
            first_resp = await first
            assert first_resp.status_code == 200
            assert _ANSWER in first_resp.json()["answer"]
            assert first_resp.json()["sources"] == _SOURCES
            return second

    with _captured(ra.logger) as records:
        second = run(_run())
    # Exactly one rejection row, carrying the request id and the
    # retry-after value the route answered with. The Amara route has
    # no session id, so that field is empty.
    rows = _rejection_rows(records)
    assert len(rows) == 1
    details = _details(rows[0])
    assert details["retry_after_seconds"] == int(
        second.headers["Retry-After"])
    assert details["request_id"] != ""
    assert details["session_id"] == ""
    assert details["route"] == "rag_chat"
    assert details["max_concurrent_turns"] == 1
    assert details["user_message_sent"] == (
        "At capacity. Please try again in "
        f"{details['retry_after_seconds']} seconds.")


def test_2b_second_concurrent_turn_raises_at_the_gate(monkeypatch):
    import services.rag_admission as ra
    from services.rag_admission import RagTurnBusy

    _stub_limiter(monkeypatch)
    entered = threading.Event()
    release = threading.Event()
    _blocking_run(monkeypatch, entered, release)

    async def _run():
        async with await _rag_client() as client:
            first = asyncio.create_task(client.post(
                "/api/v1/rag/chat",
                json={"question": "How long does delivery take?"}))
            await asyncio.to_thread(entered.wait, 5)
            assert entered.is_set()
            # The gate itself raises RagTurnBusy with the same
            # message and retry-after the route answers with.
            with pytest.raises(RagTurnBusy) as excinfo:
                async with ra.rag_turn_slot():
                    pass
            retry_after = excinfo.value.retry_after_seconds
            assert 1 <= retry_after <= 30
            assert excinfo.value.args[0] == (
                "At capacity. Please try again in "
                f"{retry_after} seconds.")
            assert retry_after >= 25
            release.set()
            first_resp = await first
            assert first_resp.status_code == 200
            # The gate is free again once the first turn finishes.
            assert ra.rag_turn_busy()[0] is False

    with _captured(ra.logger) as records:
        run(_run())
    # Exactly one rejection row for the one rejected turn.
    assert len(_rejection_rows(records)) == 1


# --- Acceptance 2: sequential turns complete normally ----------------------------


def test_3_sequential_turns_complete_normally(monkeypatch):
    import services.rag_admission as ra

    _stub_limiter(monkeypatch)
    _quick_run(monkeypatch)

    async def _run():
        async with await _rag_client() as client:
            first = await client.post(
                "/api/v1/rag/chat",
                json={"question": "How long does delivery take?"})
            assert first.status_code == 200
            assert _ANSWER in first.json()["answer"]
            second = await client.post(
                "/api/v1/rag/chat",
                json={"question": "What is the returns policy?"})
            assert second.status_code == 200
            assert _ANSWER in second.json()["answer"]
            assert ra.rag_turn_busy()[0] is False

    with _captured(ra.logger) as records:
        run(_run())
    # No turn was rejected: sequential turns never contend.
    assert _rejection_rows(records) == []


# --- Acceptance 3: the env var override is respected ------------------------------


def test_4_env_override_allows_two_concurrent_turns(monkeypatch):
    import services.rag_admission as ra
    from services.rag_admission import RagTurnBusy

    # Override the limit to 2 inside a context, resetting the cached
    # semaphore so it is recreated with the overridden value.
    with monkeypatch.context() as m:
        m.setattr(ra, "RAG_MAX_CONCURRENT_TURNS", 2)
        m.setattr(ra, "_rag_turn_semaphore", None)
        m.setattr(ra, "_rag_turn_semaphore_loop", None)

        async def _run():
            entered1 = asyncio.Event()
            entered2 = asyncio.Event()
            release = asyncio.Event()

            async def _hold(entered):
                async with ra.rag_turn_slot():
                    entered.set()
                    await release.wait()

            first = asyncio.create_task(_hold(entered1))
            second = asyncio.create_task(_hold(entered2))
            await asyncio.wait_for(entered1.wait(), 5)
            await asyncio.wait_for(entered2.wait(), 5)
            # Two turns hold the two slots. A third is rejected.
            with pytest.raises(RagTurnBusy):
                async with ra.rag_turn_slot():
                    pass
            release.set()
            await first
            await second
            assert ra.rag_turn_busy()[0] is False

        with _captured(ra.logger) as records:
            run(_run())
        assert len(_rejection_rows(records)) == 1

    # The context exited: the value is restored to 1. Reset the
    # cached semaphore so the next creation reads the restored value,
    # and prove the gate is back to one turn at a time.
    ra._rag_turn_semaphore = None
    ra._rag_turn_semaphore_loop = None
    assert ra.RAG_MAX_CONCURRENT_TURNS == 1

    async def _run_restored():
        async with ra.rag_turn_slot():
            with pytest.raises(RagTurnBusy):
                async with ra.rag_turn_slot():
                    pass
        assert ra.rag_turn_busy()[0] is False

    run(_run_restored())


# --- Acceptance 4: a failed turn releases the gate --------------------------------


def test_5_failed_turn_releases_the_gate(monkeypatch):
    import services.rag_admission as ra

    async def _run():
        # A turn that fails inside the gate must not wedge it: the
        # next turn runs normally.
        with pytest.raises(RuntimeError, match="retrieval down"):
            async with ra.rag_turn_slot():
                raise RuntimeError("retrieval down")
        assert ra.rag_turn_busy()[0] is False
        async with ra.rag_turn_slot():
            pass
        assert ra.rag_turn_busy()[0] is False

    run(_run())


def test_5b_cancelled_turn_releases_the_gate(monkeypatch):
    import services.rag_admission as ra

    entered = asyncio.Event()
    release = asyncio.Event()

    async def _run():
        # A turn cancelled mid-flight, as the 30 second route budget
        # does with asyncio.wait_for, must release the slot too.
        async def _hold():
            async with ra.rag_turn_slot():
                entered.set()
                await release.wait()

        first = asyncio.create_task(_hold())
        await asyncio.wait_for(entered.wait(), 5)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert ra.rag_turn_busy()[0] is False
        release.set()
        async with ra.rag_turn_slot():
            pass
        assert ra.rag_turn_busy()[0] is False

    run(_run())
