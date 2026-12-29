"""Phase 2 Workstream 4 tests: calls-per-turn cap (findings C1, C2, C3).

All Groq calls mocked: no Groq, Supabase, embedding service or network
calls happen here, except the route-level test, which uses the FastAPI
TestClient in process with a fake session store. The dummy env values
are exported by the test run, not by this file. DISABLE_DB_LOGGING=1
is set by the test run, so setup_logger never attempts a Supabase write.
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


def _cap_hit_rows(records):
    return [r for r in records
            if r.getMessage() == "[agent_loop] cap_hit"]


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
    response (or raises) per call. Every call is recorded in order, so
    tests count attempts per model. A call with stream=True returns a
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


def _rate_limit_error(message):
    """A Groq 429 shaped like the real one: status on .response and
    the wait named in the message."""
    exc = Exception(message)
    exc.response = SimpleNamespace(status_code=429)
    exc.body = {"error": {"message": message, "code": "rate_limit_exceeded"}}
    return exc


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


def _install_turn_mocks(monkeypatch, fake_groq, cap_main=3,
                        cap_fallback=3):
    """Mocks for a full non-streaming turn: classification, tool
    discovery, tool execution, the session store, the markets list,
    and the Groq client, with the cap set from the arguments."""
    import services.agent_loop as al
    import services.groq_client as gc
    import services.session as ses

    monkeypatch.setattr(
        gc, "GROQ_MAX_MAIN_MODEL_CALLS_PER_TURN", cap_main)
    monkeypatch.setattr(
        gc, "GROQ_MAX_FALLBACK_CALLS_PER_TURN", cap_fallback)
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


def _main_calls(fake_groq):
    return [c for c in fake_groq.calls
            if c["model"] == GROQ_SYNTHESIS_MODEL]


# --- Config parsing ------------------------------------------------------------


def test_config_parsing_falls_back_and_clamps(monkeypatch):
    import config

    assert config._parse_int_env("WS4_MISSING_VAR", 3) == 3
    monkeypatch.setenv("WS4_TEST_VAR", "not-an-int")
    assert config._parse_int_env("WS4_TEST_VAR", 3) == 3
    monkeypatch.setenv("WS4_TEST_VAR", "0")
    assert config._parse_int_env("WS4_TEST_VAR", 3) == 1
    monkeypatch.setenv("WS4_TEST_VAR", "-5")
    assert config._parse_int_env("WS4_TEST_VAR", 3) == 1
    monkeypatch.setenv("WS4_TEST_VAR", "6")
    assert config._parse_int_env("WS4_TEST_VAR", 3) == 6
    assert config.GROQ_MAX_MAIN_MODEL_CALLS_PER_TURN == 3
    assert config.GROQ_MAX_FALLBACK_CALLS_PER_TURN == 3
    assert config.GROQ_MAX_RETRIES_PER_CALL == 3


# --- Budget object ---------------------------------------------------------------


def test_budget_acquire_counts_attempts_and_raises_at_zero():
    from services.groq_client import BudgetExhausted, MainModelBudget

    budget = MainModelBudget(main_cap=2, fallback_cap=1)
    assert budget.remaining == 2
    assert budget.spent == {"main": 0, "fallback": 0}
    budget.acquire(GROQ_SYNTHESIS_MODEL)
    budget.acquire(GROQ_SYNTHESIS_MODEL)
    assert budget.remaining == 0
    assert budget.spent == {"main": 2, "fallback": 0}
    with pytest.raises(BudgetExhausted):
        budget.acquire(GROQ_SYNTHESIS_MODEL)
    # Fallback-model calls count against the fallback counter.
    budget.acquire(GROQ_FALLBACK_SYNTHESIS_MODEL)
    assert budget.spent == {"main": 2, "fallback": 1}
    with pytest.raises(BudgetExhausted):
        budget.acquire(GROQ_FALLBACK_SYNTHESIS_MODEL)
    # A budget with no cap passed still reads the config default.
    assert MainModelBudget().main_cap == 3


def test_budget_note_cap_hit_logs_once_per_phase():
    from services.groq_client import MainModelBudget

    budget = MainModelBudget(main_cap=3)
    first = budget.note_cap_hit("retrieval", GROQ_SYNTHESIS_MODEL)
    assert first is not None
    assert first["cap"] == 3
    assert first["phase"] == "retrieval"
    assert first["model"] == GROQ_SYNTHESIS_MODEL
    assert first["spent"] == {"main": 0, "fallback": 0}
    assert first["request_id"] == ""
    assert first["session_id"] == ""
    assert budget.cap_hit is True
    # A second hit in the same phase returns nothing: one row per phase.
    assert budget.note_cap_hit("retrieval", GROQ_SYNTHESIS_MODEL) is None
    # A different phase still logs.
    assert budget.note_cap_hit("synthesis", GROQ_SYNTHESIS_MODEL) is not None


# --- Retry-after parsing -----------------------------------------------------------


def test_retry_after_parsing():
    import services.groq_client as gc

    assert gc._retry_after_seconds(_rate_limit_error(
        "Rate limit reached for model openai/gpt-oss-120b on requests "
        "per minute (RPM): Limit 10, Used 10, Requested 1. "
        "Please try again in 6s.")) == 6.0
    assert gc._retry_after_seconds(_rate_limit_error(
        "Rate limit reached on tokens per minute (TPM). "
        "Please try again in 0.9s.")) == 0.9
    assert gc._retry_after_seconds(_rate_limit_error(
        "Rate limit reached on tokens per minute (TPM). "
        "Please try again in 8.3s.")) == 8.3
    assert gc._retry_after_seconds(
        Exception("Rate limit reached.")) is None
    assert gc._retry_delay(
        _rate_limit_error("Please try again in 6s."),
        attempt=0, base_delay=1.0) == 6.0
    # A non-429 keeps the deterministic exponential backoff.
    exc = Exception("boom")
    exc.response = SimpleNamespace(status_code=500)
    assert gc._retry_delay(exc, attempt=1, base_delay=1.0) == 2.0


# --- Acceptance 1: cap at 3, multi-market turn ---------------------------------------


def test_1_cap_3_multi_market_turn(monkeypatch):
    import services.agent_loop as al

    fake = _FakeGroq(_multi_market_behavior)
    _install_turn_mocks(monkeypatch, fake, cap_main=3)
    with _captured(al.logger) as records:
        result = run(al.process_chat_message(
            "Compare Lagos and Abuja rates", "sess-1", {}))
    # At most 3 main-model attempts in total across retrieval,
    # synthesis and resolver, counting retries: 2 retrieval rounds
    # plus synthesis, with round 3 stopped by the reserve rule.
    assert len(_main_calls(fake)) == 3
    assert len(fake.calls) == 4
    # The turn still returns an answer.
    assert "Synthesized multi-market answer" in result["reply"]
    # The answer is partial, so the case 2 notice rides on it, with
    # the number from the configured cap at runtime.
    assert ("I answered from the data I had already retrieved. This "
            "turn reached its limit of 3 calls to the main model, so I "
            "did not run further checks. Ask a narrower question if "
            "you need more detail.") in result["reply"]
    assert result["degraded"] is True
    assert result["cap_hit"] is True
    assert result["notice"] != ""
    # A [agent_loop] cap_hit row was logged when the cap fired.
    rows = _cap_hit_rows(records)
    assert len(rows) == 1
    assert _details(rows[0])["phase"] == "retrieval"
    assert _details(rows[0])["cap"] == 3
    assert _details(rows[0])["model"] == GROQ_SYNTHESIS_MODEL
    assert _details(rows[0])["spent"] == {"main": 2, "fallback": 0}


# --- Acceptance 2: cap at 1, graceful degradation, HTTP 200 ------------------------------


def test_2_cap_1_turn_degrades_with_http_200(monkeypatch):
    import services.agent_loop as al

    fake = _FakeGroq(_multi_market_behavior)
    _install_turn_mocks(monkeypatch, fake, cap_main=1)
    # The route-level check runs through the real FastAPI app with the
    # fake session store installed above, so the status code is the
    # real one.
    from fastapi.testclient import TestClient
    from main import app

    client = TestClient(app, raise_server_exceptions=False)
    session_resp = client.post("/api/v1/real-estate/session")
    assert session_resp.status_code == 200
    token = session_resp.json()["session_id"]
    with _captured(al.logger) as records:
        resp = client.post(
            "/api/v1/real-estate/chat",
            json={"message": "Compare Lagos and Abuja rates",
                  "session_id": token})
    # HTTP 200, not 504: the turn answered, degraded.
    assert resp.status_code == 200
    body = resp.json()
    assert body["degraded"] is True
    # The reply contains the case 3 wording naming the limit.
    assert ("I could not answer this question because the turn reached "
            "its limit of 1 calls to the main model before any data "
            "was retrieved. Please try again in a moment, or ask a "
            "narrower question.") in body["reply"]
    assert body["notice"] != ""
    # No main-model attempt was spent on retrieval: the reserve rule
    # kept the one attempt for synthesis, and synthesis was skipped
    # because no data was retrieved.
    assert _main_calls(fake) == []
    rows = _cap_hit_rows(records)
    assert len(rows) == 1
    assert _details(rows[0])["phase"] == "retrieval"
    assert _details(rows[0])["cap"] == 1


# --- Acceptance 3: cap at 6, the same turn completes ---------------------------------------


def test_3_cap_6_same_turn_completes(monkeypatch):
    import services.agent_loop as al

    fake = _FakeGroq(_multi_market_behavior)
    _install_turn_mocks(monkeypatch, fake, cap_main=6)
    with _captured(al.logger) as records:
        result = run(al.process_chat_message(
            "Compare Lagos and Abuja rates", "sess-1", {}))
    # The same multi-market turn completes with 4 main-model calls:
    # 3 retrieval rounds plus synthesis.
    assert len(_main_calls(fake)) == 4
    assert "Synthesized multi-market answer" in result["reply"]
    # No cap notice: the cap rose by config, so nothing degraded.
    assert "reached its limit of" not in result["reply"]
    assert result["degraded"] is False
    assert result["cap_hit"] is False
    assert result["notice"] == ""
    assert _cap_hit_rows(records) == []


# --- Acceptance 4: retry counting --------------------------------------------------------


def test_4_retry_counts_against_budget_and_moves_to_fallback(monkeypatch):
    import services.agent_loop as al
    import services.groq_client as gc
    from services.groq_client import BudgetExhausted, MainModelBudget

    # Part A: the first main-model attempt raises a 429, the retry
    # counts as a second attempt against the budget, and the retry
    # honours the wait Groq names (6s) instead of the fixed backoff.
    attempts = {"n": 0}

    def _flaky_create(**kw):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise _rate_limit_error(
                "Rate limit reached. Please try again in 6s.")
        return _fake_response(content="ok")

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(
            create=_flaky_create)))
    monkeypatch.setattr(gc, "groq_client", fake_client)
    sleeps = []
    monkeypatch.setattr(
        gc.asyncio, "sleep",
        AsyncMock(side_effect=lambda d: sleeps.append(d)))
    budget = MainModelBudget(main_cap=3, fallback_cap=3)
    result = run(gc.groq_call(
        model=GROQ_SYNTHESIS_MODEL,
        messages=[{"role": "user", "content": "hi"}],
        budget=budget, base_delay=1.0))
    assert result.choices[0].message.content == "ok"
    assert attempts["n"] == 2
    assert budget.spent_main == 2
    assert sleeps == [6.0]

    # Part B: when the budget is exhausted the code moves to the
    # fallback model instead of retrying. Cap 1 on the main model:
    # the first attempt raises a 429 and there is no retry, because
    # min(max_retries, remaining) is 1.
    def _main_429_then_fallback_ok(kwargs, n):
        if kwargs["model"] == GROQ_SYNTHESIS_MODEL:
            raise _rate_limit_error(
                "Rate limit reached. Please try again in 6s.")
        return _fake_response(tool_calls=[
            _tool_call("get_market_averages",
                       {"market_param": "Lagos"})])

    fake = _FakeGroq(_main_429_then_fallback_ok)
    monkeypatch.setattr(gc, "groq_client", fake.client)
    budget = MainModelBudget(main_cap=1, fallback_cap=3)
    with _captured(al.logger):
        msg = run(al._call_retrieval_model(
            [{"role": "user", "content": "hi"}], [_FAKE_TOOL], 1, [],
            budget=budget))
    assert msg is not None
    assert len(msg.tool_calls) == 1
    main_attempts = [c for c in fake.calls
                     if c["model"] == GROQ_SYNTHESIS_MODEL]
    fallback_attempts = [c for c in fake.calls
                         if c["model"] == GROQ_FALLBACK_SYNTHESIS_MODEL]
    assert len(main_attempts) == 1
    assert len(fallback_attempts) == 1
    assert budget.spent == {"main": 1, "fallback": 1}
    # The retry on the main model never happened: no sleep was taken.
    assert sleeps == [6.0]

    # Part C: groq_call itself raises BudgetExhausted when the budget
    # runs out mid-retry, instead of a generic retry-exhausted error.
    monkeypatch.setattr(gc, "groq_client", fake.client)
    budget = MainModelBudget(main_cap=1, fallback_cap=3)
    with pytest.raises(BudgetExhausted):
        run(gc.groq_call(
            model=GROQ_SYNTHESIS_MODEL,
            messages=[{"role": "user", "content": "hi"}],
            budget=budget, base_delay=1.0))


def test_4b_deadline_blocks_a_retry_that_cannot_finish(monkeypatch):
    import services.groq_client as gc
    from services.groq_client import MainModelBudget

    def _always_429(**kw):
        raise _rate_limit_error(
            "Rate limit reached. Please try again in 6s.")

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(
            create=_always_429)))
    monkeypatch.setattr(gc, "groq_client", fake_client)
    sleeps = []
    monkeypatch.setattr(
        gc.asyncio, "sleep",
        AsyncMock(side_effect=lambda d: sleeps.append(d)))
    # 7 seconds of route time left: the 6 second sleep plus a typical
    # call does not fit, so no retry is started at all.
    budget = MainModelBudget(
        main_cap=3, fallback_cap=3,
        turn_deadline=time.monotonic() + 7)
    with pytest.raises(RuntimeError):
        run(gc.groq_call(
            model=GROQ_SYNTHESIS_MODEL,
            messages=[{"role": "user", "content": "hi"}],
            budget=budget, base_delay=1.0))
    assert sleeps == []


# --- Acceptance 5: streaming ------------------------------------------------------------------


def test_5_streaming_synthesis_counts_against_budget(monkeypatch):
    import services.agent_loop as al
    import services.groq_client as gc

    fake = _FakeGroq(_multi_market_behavior)
    _install_turn_mocks(monkeypatch, fake, cap_main=3)
    # _stream_synthesis calls the client through agent_loop._gc, not
    # through groq_call, so the fake must sit there too.
    monkeypatch.setattr(al, "_gc", fake.client)
    monkeypatch.setattr(gc, "groq_client", fake.client)

    async def drain():
        events = []
        async for event in al.stream_chat_message(
                "Compare Lagos and Abuja rates", "sess-1", {}):
            events.append(event)
        return events

    with _captured(al.logger) as records:
        events = run(drain())
    done = [e for e in events if e["type"] == "done"]
    assert len(done) == 1
    assert done[0]["cap_hit"] is True
    assert done[0]["degraded"] is True
    tokens = "".join(
        e["token"] for e in events if e["type"] == "token")
    assert "Synthesized multi-market answer" in tokens
    assert "reached its limit of 3 calls to the main model" in tokens
    # Same as test 1 through the streaming path: at most 3
    # main-model attempts, and the streaming synthesis call counted
    # as one of them (a streamed call, not a groq_call).
    assert len(_main_calls(fake)) == 3
    streamed_main = [c for c in fake.calls
                     if c["model"] == GROQ_SYNTHESIS_MODEL
                     and c.get("stream")]
    assert len(streamed_main) == 1
    rows = _cap_hit_rows(records)
    assert len(rows) == 1
    assert _details(rows[0])["phase"] == "retrieval"


# --- Acceptance 6: resolver ----------------------------------------------------------------------


def test_6_resolver_makes_no_calls_when_budget_is_spent(monkeypatch):
    import services.action_resolver as ar
    from services.groq_client import GROQ_SYNTHESIS_MODEL as MAIN
    from services.groq_client import MainModelBudget

    # Part A, direct: synthesis consumed the whole budget, so the
    # resolver makes zero main-model calls and returns no actions.
    budget = MainModelBudget(main_cap=3, fallback_cap=3)
    for _ in range(3):
        budget.acquire(MAIN)
        budget.acquire(GROQ_FALLBACK_SYNTHESIS_MODEL)
    assert budget.main_remaining == 0
    assert budget.fallback_remaining == 0
    groq_mock = AsyncMock(return_value=_fake_response())
    monkeypatch.setattr(ar, "groq_call", groq_mock)
    with _captured(ar.logger) as records:
        actions = run(ar.resolve_actions_safely(
            "Compare Lagos and Abuja rates",
            "Synthesized multi-market answer: Lagos and Abuja averages.",
            [], budget))
    assert actions == []
    assert groq_mock.await_count == 0
    rows = _cap_hit_rows(records)
    assert len(rows) == 1
    assert _details(rows[0])["phase"] == "resolver"

    # Part B, wired through the loop: a mocked synthesis consumes the
    # whole budget, and the resolver that follows makes no call.
    import services.agent_loop as al
    import services.groq_client as gc

    fake = _FakeGroq(_multi_market_behavior)
    _install_turn_mocks(monkeypatch, fake, cap_main=3)

    async def _greedy_synthesis(messages, directive=None,
                                tool_results=None, budget=None):
        # Synthesis spends everything left: the reserved main attempt
        # plus the whole fallback counter.
        while budget.main_remaining > 0:
            budget.acquire(MAIN)
        while budget.fallback_remaining > 0:
            budget.acquire(GROQ_FALLBACK_SYNTHESIS_MODEL)
        return "Synthesized multi-market answer."

    monkeypatch.setattr(al, "_synthesize_markdown", _greedy_synthesis)
    suggested = []
    with _captured(ar.logger) as records:
        reply = run(al.run_agent_loop(
            [{"role": "user", "content": "Compare Lagos and Abuja rates"}],
            [_FAKE_TOOL], [], user_query="Compare Lagos and Abuja rates",
            suggested_actions_out=suggested,
            budget=MainModelBudget(main_cap=3, fallback_cap=3)))
    # The answer stands, with the case 2 notice appended because
    # retrieval rounds were skipped, but no actions were suggested.
    assert reply.startswith("Synthesized multi-market answer.")
    assert "reached its limit of 3 calls to the main model" in reply
    assert suggested == []
    # Only the 2 retrieval rounds called the model; the resolver
    # made no call at all after synthesis.
    assert len(fake.calls) == 2
    assert len(_main_calls(fake)) == 2
    rows = _cap_hit_rows(records)
    assert len(rows) == 1
    assert _details(rows[0])["phase"] == "resolver"


# --- Synthesis failure reply is kept ------------------------------------------------------------


def test_synthesis_failure_reply_kept_when_every_model_fails(monkeypatch):
    import services.agent_loop as al
    import services.groq_client as gc

    def _always_500(**kw):
        exc = Exception("boom")
        exc.response = SimpleNamespace(status_code=500)
        raise exc

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(
            create=_always_500)))
    monkeypatch.setattr(gc, "groq_client", fake_client)
    reply = run(al._synthesize_markdown(
        [{"role": "user", "content": "How are rates in Lagos?"}]))
    assert reply == (
        "I could not complete the market analysis answer because the "
        "synthesis step failed after trying the available models. "
        "Please try rephrasing your question.")
