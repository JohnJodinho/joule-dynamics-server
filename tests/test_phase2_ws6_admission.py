"""Phase 2 Workstream 6 tests: admission control (findings L1, L2, L4, L5).

Decision (John, 29 Dec 2026): turns run one at a time. The free tier
cannot run concurrent turns, so a semaphore of 1 guards the two chat
entry points and an excess turn is answered immediately with 429 and a
try-again message, instead of burning quota for 30 seconds and then
504. That is queueing, not concurrency.

All Groq calls mocked: no Groq, Supabase, embedding service or network
calls happen here. Route-level tests run through the real FastAPI app
in process, over httpx ASGI transport, with a fake session store. The
dummy env values are exported by the test run, not by this file.
DISABLE_DB_LOGGING=1 is set by the test run, so setup_logger never
attempts a Supabase write.
"""

import asyncio
import contextlib
import json
import logging
import os
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

os.environ.setdefault("SUPABASE_URL", "https://dummy.supabase.co")
os.environ.setdefault(
    "SUPABASE_KEY",
    "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6ImR1bW15Iiwicm9sZSI6InNlcnZpY2Vfcm9sZSIsImlhdCI6MTcwMDAwMDAwMCwiZXhwIjoyMDAwMDAwMDAwfQ.dummy-signature")
os.environ.setdefault("SUPABASE_SERVICE_ROLE_KEY", os.environ["SUPABASE_KEY"])
os.environ.setdefault("GROQ_API_KEY", "test-groq-key")
os.environ.setdefault("EMBEDDING_MODEL_API_KEY", "test-embedding-key")
os.environ.setdefault("SESSION_SIGNING_KEY", "test-signing-key")

from config import (
    GROQ_FALLBACK_SYNTHESIS_MODEL,
    GROQ_ROUTE_MODEL,
    GROQ_SYNTHESIS_MODEL,
)


def run(coro):
    return asyncio.run(coro)


@pytest.fixture(autouse=True)
def _fresh_db_counter():
    """Each test starts with no per-request counter, and leaves none
    behind, so a counter set here never leaks into another test file
    running in the same pytest process."""
    from services.observability import db_counter_var

    token = db_counter_var.set(None)
    try:
        yield
    finally:
        db_counter_var.reset(token)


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
            if r.getMessage() == "[agent_loop] admission_rejected"]


# --- Fake Groq ---------------------------------------------------------------


class _MockFunction:
    def __init__(self, name, arguments):
        self.name = name
        self.arguments = arguments


class _MockToolCall:
    def __init__(self, call_id, name, arguments):
        self.id = call_id
        self.function = _MockFunction(name, json.dumps(arguments))


def _tool_call(name, arguments):
    return _MockToolCall(f"call_{name}", name, arguments)


def _fake_response(content="", tool_calls=None):
    return SimpleNamespace(
        usage=SimpleNamespace(
            prompt_tokens=10, completion_tokens=5, total_tokens=15),
        choices=[SimpleNamespace(
            message=SimpleNamespace(
                content=content, tool_calls=tool_calls or []))],
    )


def _fake_chunk(content):
    return SimpleNamespace(choices=[SimpleNamespace(
        delta=SimpleNamespace(content=content))])


class _FakeGroq:
    """Fake groq_client.chat.completions.create. `behavior` decides the
    response (or raises) per call. A call with stream=True returns a
    list of chunks instead of a completion. `.client` is the shaped
    client object groq_call and _stream_synthesis call through."""

    def __init__(self, behavior):
        self.behavior = behavior
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.behavior(kwargs, len(self.calls))

    @property
    def client(self):
        return SimpleNamespace(chat=SimpleNamespace(completions=self))


def _multi_market_behavior(kwargs, n):
    """A multi-market turn that would normally take 4 successful
    main-model calls: 3 retrieval rounds plus synthesis. Retrieval
    rounds always return a tool call, so the loop only stops when the
    budget (or MAX_TOOL_ROUNDS) stops it."""
    model = kwargs["model"]
    if model == GROQ_ROUTE_MODEL:
        # Action resolver: return suggested actions on the first model.
        return _fake_response(tool_calls=[
            _tool_call("suggest_actions", {"actions": ["Compare markets"]})])
    if kwargs.get("tools"):
        # Retrieval round: call a data tool.
        return _fake_response(tool_calls=[
            _tool_call("get_market_averages",
                       {"market_param": "Lagos"})])
    if kwargs.get("stream"):
        return [_fake_chunk(
            "Synthesized multi-market answer: Lagos and Abuja averages.")]
    # Synthesis (no tools).
    return _fake_response(
        content="Synthesized multi-market answer: Lagos and Abuja averages.")


# --- Fake session store --------------------------------------------------------


class _FakeSessionTable:
    """Minimal sessions table fake: select, insert and update against
    an in-memory dict, keyed by id."""

    def __init__(self, store):
        self.store = store
        self._op = None
        self._payload = None
        self._eq_id = None

    def select(self, *args, **kwargs):
        self._op = "select"
        return self

    def insert(self, payload):
        self._op = "insert"
        self._payload = payload
        return self

    def update(self, payload):
        self._op = "update"
        self._payload = payload
        return self

    def eq(self, field, value):
        self._eq_id = value
        return self

    def limit(self, n):
        return self

    def execute(self):
        if self._op == "select":
            row = self.store.get(self._eq_id)
            return SimpleNamespace(data=[row] if row else [])
        if self._op == "insert":
            row = dict(self._payload)
            self.store[row["id"]] = row
            return SimpleNamespace(data=[row])
        if self._op == "update":
            row = self.store.get(self._eq_id)
            if row is not None:
                row.update(self._payload)
            return SimpleNamespace(data=[row] if row else [])
        return SimpleNamespace(data=None)


class _FakeSessionAdmin:
    def __init__(self):
        self.store = {}

    def table(self, name):
        return _FakeSessionTable(self.store)


_FAKE_TOOL = {
    "type": "function",
    "function": {
        "name": "get_market_averages",
        "description": "Average nightly rate for a market.",
        "parameters": {"type": "object", "properties": {}},
    },
}


def _install_turn_mocks(monkeypatch, fake_groq):
    """Mocks for a full non-streaming turn: classification, tool
    discovery, tool execution, the session store, the markets list,
    and the Groq client."""
    import services.agent_loop as al
    import services.groq_client as gc
    import services.session as ses

    monkeypatch.setattr(gc, "groq_client", fake_groq.client)
    monkeypatch.setattr(ses, "supabase_admin", _FakeSessionAdmin())
    monkeypatch.setattr(
        al, "classify_query",
        AsyncMock(return_value=("PATH_A", [])))
    monkeypatch.setattr(
        al, "_resolve_active_tools", lambda *a: [_FAKE_TOOL])
    monkeypatch.setattr(
        al, "market_registry",
        SimpleNamespace(get_markets=lambda: ["Lagos", "Abuja"]))
    monkeypatch.setattr(
        al, "execute_tool_by_name",
        AsyncMock(return_value={
            "status": "success", "avg": 100}))
    return al


def _blocking_classify(monkeypatch, entered, release):
    """Replaces classify_query with a mock that blocks until `release`
    is set, so the turn holds the admission slot. Sets `entered` on
    the first call, so the test knows the slot is held before it
    fires the second turn."""
    import services.agent_loop as al

    calls = {"n": 0}

    async def _classify(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            entered.set()
            await release.wait()
        return ("PATH_A", [])

    monkeypatch.setattr(al, "classify_query", _classify)
    return al


async def _two_sessions(client):
    """Issues two real session tokens through the app, against the
    fake session store, so the two concurrent turns are independent."""
    tokens = []
    for _ in range(2):
        resp = await client.post("/api/v1/real-estate/session")
        assert resp.status_code == 200
        tokens.append(resp.json()["session_id"])
    return tokens


# --- Config --------------------------------------------------------------------


def test_6_config_defaults_and_fallback(monkeypatch):
    import config
    import services.agent_loop as al

    assert config.CHAT_MAX_CONCURRENT_TURNS == 1
    assert config.CHAT_ADMISSION_RETRY_AFTER_SECONDS == 30
    # The gate reads the same values the config module parsed.
    assert al.CHAT_MAX_CONCURRENT_TURNS == 1
    assert al.CHAT_ADMISSION_RETRY_AFTER_SECONDS == 30
    # An invalid value falls back to the default, as with the WS4 vars.
    monkeypatch.setenv("WS6_TEST_VAR", "not-an-int")
    assert config._parse_int_env("WS6_TEST_VAR", 1) == 1
    monkeypatch.setenv("WS6_TEST_VAR", "0")
    assert config._parse_int_env("WS6_TEST_VAR", 1) == 1
    monkeypatch.setenv("WS6_TEST_VAR", "-5")
    assert config._parse_int_env("WS6_TEST_VAR", 1) == 1
    monkeypatch.setenv("WS6_TEST_VAR", "2")
    assert config._parse_int_env("WS6_TEST_VAR", 1) == 2
    assert config._parse_int_env("WS6_MISSING_VAR", 1) == 1


# --- Acceptance 1: a second concurrent turn is answered 429 immediately ---------


def test_1_second_concurrent_turn_returns_429_immediately(monkeypatch):
    import services.agent_loop as al
    from services.agent_loop import ChatTurnBusy

    fake = _FakeGroq(_multi_market_behavior)
    _install_turn_mocks(monkeypatch, fake)
    entered = asyncio.Event()
    release = asyncio.Event()
    _blocking_classify(monkeypatch, entered, release)

    async def _run():
        first = asyncio.create_task(al.process_chat_message(
            "Compare Lagos and Abuja rates", "sess-1", {}))
        await entered.wait()
        # The first turn holds the slot. The second must be rejected
        # immediately, in well under 1 second, not after a 30 second
        # wait. The gate raises before any work is done.
        started = time.monotonic()
        with pytest.raises(ChatTurnBusy) as excinfo:
            await al.process_chat_message(
                "Compare Lagos and Abuja rates", "sess-2", {})
        elapsed = time.monotonic() - started
        assert elapsed < 1.0
        retry_after = excinfo.value.retry_after_seconds
        assert 1 <= retry_after <= 30
        assert excinfo.value.args[0] == (
            "Another chat turn is already running. Please try again in "
            f"{retry_after} seconds.")
        # The running turn is fresh, so N is close to the full 30
        # second route budget: an honest upper bound on the wait.
        assert retry_after >= 25
        release.set()
        result = await first
        assert "Synthesized multi-market answer" in result["reply"]
        # The gate is free again once the first turn finishes.
        assert al.chat_turn_busy()[0] is False
        return result

    with _captured(al.logger) as records:
        run(_run())
    # Exactly one rejection row for the one rejected turn.
    assert len(_rejection_rows(records)) == 1


def test_1b_second_concurrent_turn_returns_429_at_the_route(monkeypatch):
    import httpx
    import services.agent_loop as al
    from main import app

    fake = _FakeGroq(_multi_market_behavior)
    _install_turn_mocks(monkeypatch, fake)
    entered = asyncio.Event()
    release = asyncio.Event()
    _blocking_classify(monkeypatch, entered, release)

    async def _run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
                transport=transport, base_url="http://test") as client:
            token1, token2 = await _two_sessions(client)
            first = asyncio.create_task(client.post(
                "/api/v1/real-estate/chat",
                json={"message": "Compare Lagos and Abuja rates",
                      "session_id": token1}))
            await entered.wait()
            started = time.monotonic()
            second = await client.post(
                "/api/v1/real-estate/chat",
                json={"message": "Compare Lagos and Abuja rates",
                      "session_id": token2})
            elapsed = time.monotonic() - started
            # 429 immediately, not after the 30 second route budget.
            assert elapsed < 1.0
            assert second.status_code == 429
            body = second.json()
            assert body["error"]["code"] == "TURN_BUSY"
            assert body["error"]["retryable"] is True
            retry_after = int(second.headers["Retry-After"])
            assert 1 <= retry_after <= 30
            assert body["error"]["message"] == (
                "Another chat turn is already running. Please try "
                f"again in {retry_after} seconds.")
            release.set()
            first_resp = await first
            assert first_resp.status_code == 200
            assert "Synthesized multi-market answer" in (
                first_resp.json()["reply"])
            return second

    with _captured(al.logger) as records:
        second = run(_run())
    # Exactly one rejection row, carrying the request id and the
    # retry-after value the route answered with.
    rows = _rejection_rows(records)
    assert len(rows) == 1
    details = _details(rows[0])
    assert details["retry_after_seconds"] == int(
        second.headers["Retry-After"])
    assert details["request_id"] != ""
    assert details["session_id"] != ""
    assert details["user_message_sent"] == (
        "Another chat turn is already running. Please try again in "
        f"{details['retry_after_seconds']} seconds.")


# --- Acceptance 2: sequential turns complete normally ----------------------------


def test_2_sequential_turns_complete_normally(monkeypatch):
    import services.agent_loop as al

    fake = _FakeGroq(_multi_market_behavior)
    _install_turn_mocks(monkeypatch, fake)

    async def _run():
        first = await al.process_chat_message(
            "Compare Lagos and Abuja rates", "sess-1", {})
        assert "Synthesized multi-market answer" in first["reply"]
        second = await al.process_chat_message(
            "Compare Lagos and Abuja rates", "sess-1", {})
        assert "Synthesized multi-market answer" in second["reply"]
        assert al.chat_turn_busy()[0] is False
        return first, second

    with _captured(al.logger) as records:
        run(_run())
    # No turn was rejected: sequential turns never contend.
    assert _rejection_rows(records) == []


# --- Acceptance 3: the streaming entry point is gated the same way -----------------


def test_3_second_concurrent_stream_gets_429(monkeypatch):
    import httpx
    import services.agent_loop as al
    from main import app

    fake = _FakeGroq(_multi_market_behavior)
    _install_turn_mocks(monkeypatch, fake)
    monkeypatch.setattr(al, "_gc", fake.client)
    entered = asyncio.Event()
    release = asyncio.Event()
    _blocking_classify(monkeypatch, entered, release)

    async def _run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
                transport=transport, base_url="http://test") as client:
            token1, token2 = await _two_sessions(client)

            async def _open_first_stream():
                async with client.stream(
                        "POST", "/api/v1/real-estate/chat/stream",
                        json={"message": "Compare Lagos and Abuja rates",
                              "session_id": token1}) as resp:
                    body = await resp.aread()
                    return resp.status_code, body

            first = asyncio.create_task(_open_first_stream())
            await entered.wait()
            # The first stream holds the slot. The second stream is
            # answered 429 at once, not stalled waiting for the first.
            started = time.monotonic()
            second = await client.post(
                "/api/v1/real-estate/chat/stream",
                json={"message": "Compare Lagos and Abuja rates",
                      "session_id": token2})
            elapsed = time.monotonic() - started
            assert elapsed < 1.0
            assert second.status_code == 429
            body = second.json()
            assert body["error"]["code"] == "TURN_BUSY"
            retry_after = int(second.headers["Retry-After"])
            assert body["error"]["message"] == (
                "Another chat turn is already running. Please try "
                f"again in {retry_after} seconds.")
            release.set()
            status1, body1 = await first
            assert status1 == 200
            assert b"Synthesized multi-market answer" in body1
            assert b'"type": "done"' in body1 or b'"type":"done"' in body1

    with _captured(al.logger) as records:
        run(_run())
    assert len(_rejection_rows(records)) == 1


def test_3b_streaming_gate_raises_before_the_first_event(monkeypatch):
    import services.agent_loop as al
    from services.agent_loop import ChatTurnBusy

    fake = _FakeGroq(_multi_market_behavior)
    _install_turn_mocks(monkeypatch, fake)
    monkeypatch.setattr(al, "_gc", fake.client)
    entered = asyncio.Event()
    release = asyncio.Event()
    _blocking_classify(monkeypatch, entered, release)

    async def _drain(stream):
        events = []
        async for event in stream:
            events.append(event)
        return events

    async def _run():
        first = asyncio.create_task(_drain(al.stream_chat_message(
            "Compare Lagos and Abuja rates", "sess-1", {})))
        await entered.wait()
        # The second stream raises ChatTurnBusy on its first event,
        # immediately, instead of stalling behind the first stream.
        started = time.monotonic()
        with pytest.raises(ChatTurnBusy) as excinfo:
            await _drain(al.stream_chat_message(
                "Compare Lagos and Abuja rates", "sess-2", {}))
        assert time.monotonic() - started < 1.0
        retry_after = excinfo.value.retry_after_seconds
        assert 1 <= retry_after <= 30
        assert "try again in " in str(excinfo.value)
        release.set()
        events = await first
        done = [e for e in events if e["type"] == "done"]
        assert len(done) == 1
        assert al.chat_turn_busy()[0] is False

    run(_run())


# --- Acceptance 4: the rejection writes exactly one log row -------------------------


def test_4_rejection_writes_exactly_one_log_row(monkeypatch):
    import services.agent_loop as al
    from services.agent_loop import ChatTurnBusy

    fake = _FakeGroq(_multi_market_behavior)
    _install_turn_mocks(monkeypatch, fake)
    entered = asyncio.Event()
    release = asyncio.Event()
    _blocking_classify(monkeypatch, entered, release)

    async def _run():
        first = asyncio.create_task(al.process_chat_message(
            "Compare Lagos and Abuja rates", "sess-1", {}))
        await entered.wait()
        with pytest.raises(ChatTurnBusy):
            await al.process_chat_message(
                "Compare Lagos and Abuja rates", "sess-2", {})
        release.set()
        await first

    with _captured(al.logger) as records:
        run(_run())
    rows = _rejection_rows(records)
    assert len(rows) == 1
    details = _details(rows[0])
    assert 1 <= details["retry_after_seconds"] <= 30
    # The row carries the request id and session id fields (empty
    # outside a request; the route-level test asserts them filled)
    # and the exact message the user was sent.
    assert "request_id" in details
    assert "session_id" in details
    assert details["user_message_sent"] == (
        "Another chat turn is already running. Please try again in "
        f"{details['retry_after_seconds']} seconds.")
    assert details["failure_point"] == "admission_control"


# --- Acceptance 5: the semaphore is released when a turn fails ------------------------


def test_5_failed_turn_releases_the_gate(monkeypatch):
    import services.agent_loop as al

    fake = _FakeGroq(_multi_market_behavior)
    _install_turn_mocks(monkeypatch, fake)
    calls = {"n": 0}

    async def _flaky_classify(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("classifier down")
        return ("PATH_A", [])

    monkeypatch.setattr(al, "classify_query", _flaky_classify)

    async def _run():
        # The first turn fails inside the gate. The gate must not
        # wedge: the next turn runs normally.
        with pytest.raises(RuntimeError, match="classifier down"):
            await al.process_chat_message(
                "Compare Lagos and Abuja rates", "sess-1", {})
        assert al.chat_turn_busy()[0] is False
        result = await al.process_chat_message(
            "Compare Lagos and Abuja rates", "sess-1", {})
        assert "Synthesized multi-market answer" in result["reply"]

    run(_run())


def test_5b_cancelled_turn_releases_the_gate(monkeypatch):
    import services.agent_loop as al

    fake = _FakeGroq(_multi_market_behavior)
    _install_turn_mocks(monkeypatch, fake)
    entered = asyncio.Event()
    release = asyncio.Event()
    _blocking_classify(monkeypatch, entered, release)

    async def _run():
        # A turn cancelled mid-flight, as the 30 second route budget
        # does with asyncio.wait_for, must release the slot too.
        first = asyncio.create_task(al.process_chat_message(
            "Compare Lagos and Abuja rates", "sess-1", {}))
        await entered.wait()
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert al.chat_turn_busy()[0] is False
        release.set()
        result = await al.process_chat_message(
            "Compare Lagos and Abuja rates", "sess-1", {})
        assert "Synthesized multi-market answer" in result["reply"]

    run(_run())


def test_5c_failed_stream_releases_the_gate(monkeypatch):
    import services.agent_loop as al

    fake = _FakeGroq(_multi_market_behavior)
    _install_turn_mocks(monkeypatch, fake)
    monkeypatch.setattr(al, "_gc", fake.client)
    calls = {"n": 0}

    async def _flaky_classify(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("classifier down")
        return ("PATH_A", [])

    monkeypatch.setattr(al, "classify_query", _flaky_classify)

    async def _drain(stream):
        events = []
        async for event in stream:
            events.append(event)
        return events

    async def _run():
        with pytest.raises(RuntimeError, match="classifier down"):
            await _drain(al.stream_chat_message(
                "Compare Lagos and Abuja rates", "sess-1", {}))
        assert al.chat_turn_busy()[0] is False
        events = await _drain(al.stream_chat_message(
            "Compare Lagos and Abuja rates", "sess-1", {}))
        done = [e for e in events if e["type"] == "done"]
        assert len(done) == 1

    run(_run())
