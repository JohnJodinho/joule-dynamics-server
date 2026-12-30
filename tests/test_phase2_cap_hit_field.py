"""Phase 2 follow-on tests: cap_hit on the non-streaming chat response.

Finding from the final evaluation, 30 Dec 2026: ChatResponse had no
cap_hit field, so the non-streaming chat response dropped the flag
when the calls-per-turn cap was hit, while the SSE done event already
carries it. The route now threads cap_hit from the agent loop result
into ChatResponse.

All Groq calls mocked: no Groq, Supabase, embedding service or
network calls happen here. The route-level tests use the FastAPI
TestClient in process with a fake session store. The dummy env values
are exported by the test run, not by this file. DISABLE_DB_LOGGING=1
is set by the test run, so setup_logger never attempts a Supabase write.
"""

import json
import os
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

from config import (
    GROQ_ROUTE_MODEL,
    GROQ_SYNTHESIS_MODEL,
)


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
    tests count attempts per model."""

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
        return _fake_response(tool_calls=[
            _tool_call("suggest_actions", {"actions": ["Compare markets"]})])
    if kwargs.get("tools"):
        return _fake_response(tool_calls=[
            _tool_call("get_market_averages",
                       {"market_param": "Lagos"})])
    if kwargs.get("stream"):
        return [_fake_chunk(
            "Synthesized multi-market answer: Lagos and Abuja averages.")]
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


def _chat_client(monkeypatch, fake_groq, cap_main):
    """A TestClient on the real app with the turn mocks installed,
    plus a fresh session token for the chat route."""
    from fastapi.testclient import TestClient
    from main import app

    _install_turn_mocks(monkeypatch, fake_groq, cap_main=cap_main)
    client = TestClient(app, raise_server_exceptions=False)
    session_resp = client.post("/api/v1/real-estate/session")
    assert session_resp.status_code == 200
    return client, session_resp.json()["session_id"]


# --- The fix -----------------------------------------------------------------


def test_route_response_carries_cap_hit_true_on_cap_hit(monkeypatch):
    """A multi-market turn at the default cap of 3 hits the cap, and
    the non-streaming JSON response now carries cap_hit true."""
    fake = _FakeGroq(_multi_market_behavior)
    client, token = _chat_client(monkeypatch, fake, cap_main=3)
    resp = client.post(
        "/api/v1/real-estate/chat",
        json={"message": "Compare Lagos and Abuja rates",
              "session_id": token})
    assert resp.status_code == 200
    body = resp.json()
    assert body["cap_hit"] is True
    assert body["degraded"] is True
    assert body["notice"] != ""
    assert "reached its limit of 3 calls" in body["reply"]


def test_route_response_carries_cap_hit_false_without_cap_hit(monkeypatch):
    """The same turn with the cap raised to 6 completes without
    hitting the cap, and the response carries cap_hit false."""
    fake = _FakeGroq(_multi_market_behavior)
    client, token = _chat_client(monkeypatch, fake, cap_main=6)
    resp = client.post(
        "/api/v1/real-estate/chat",
        json={"message": "Compare Lagos and Abuja rates",
              "session_id": token})
    assert resp.status_code == 200
    body = resp.json()
    assert body["cap_hit"] is False
    assert body["degraded"] is False
    assert body["notice"] == ""
    assert "reached its limit of" not in body["reply"]


def test_chat_response_model_defaults_cap_hit_false():
    """ChatResponse keeps a neutral default, so existing clients and
    any construction site that does not pass the flag are unaffected,
    and an explicit True round-trips through the model."""
    from routes.v1.real_estate import ChatResponse

    defaulted = ChatResponse(reply="ok", path_used="PATH_A")
    assert defaulted.cap_hit is False
    assert defaulted.model_dump()["cap_hit"] is False
    flagged = ChatResponse(
        reply="ok", path_used="PATH_A", degraded=True, cap_hit=True)
    assert flagged.cap_hit is True
    assert flagged.model_dump()["cap_hit"] is True
