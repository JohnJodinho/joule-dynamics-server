"""Stage 2 Phase 14 tests: one Pulse greeting from the backend (FE-25).

The backend owns a single greeting constant. The fixed GREETING reply,
the session issuance response and the session history response all
return that same text, so the widget opens with the backend's own words
instead of a hard coded copy.
"""

import asyncio

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from unittest.mock import AsyncMock

import config
from services.rate_limiter import SessionRateLimiter

TEST_SECRET = "test-signing-secret-for-phase14"


def run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


class _FakeResponse:
    def __init__(self, data):
        self.data = data


class _FakeQuery:
    def __init__(self, store, table, kind, payload=None):
        self._store = store
        self._table = table
        self._kind = kind
        self._payload = payload
        self._filters = []

    def eq(self, column, value):
        self._filters.append(("eq", column, value))
        return self

    def gt(self, column, value):
        self._filters.append(("gt", column, value))
        return self

    def _match(self, row):
        for op, column, value in self._filters:
            if op == "eq" and row.get(column) != value:
                return False
            if op == "gt" and not (str(row.get(column) or "") > str(value)):
                return False
        return True

    def execute(self):
        rows = self._store.setdefault(self._table, {})
        if self._kind == "select":
            return _FakeResponse([r for r in rows.values() if self._match(r)])
        if self._kind == "insert":
            payload = dict(self._payload)
            rows[payload["id"]] = payload
            return _FakeResponse([payload])
        if self._kind == "update":
            changed = []
            for row in rows.values():
                if self._match(row):
                    row.update(self._payload)
                    changed.append(row)
            return _FakeResponse(changed)
        if self._kind == "delete":
            removed = [r for r in rows.values() if self._match(r)]
            for row in removed:
                del rows[row["id"]]
            return _FakeResponse(removed)
        raise AssertionError(f"unknown kind {self._kind}")


class _FakeTable:
    def __init__(self, store, table):
        self._store = store
        self._table = table

    def select(self, _columns="*"):
        return _FakeQuery(self._store, self._table, "select")

    def insert(self, payload):
        return _FakeQuery(self._store, self._table, "insert", payload)

    def update(self, payload):
        return _FakeQuery(self._store, self._table, "update", payload)

    def delete(self):
        return _FakeQuery(self._store, self._table, "delete")


class _FakeSupabase:
    def __init__(self):
        self.store = {}

    def table(self, name):
        return _FakeTable(self.store, name)


@pytest.fixture
def api_client(monkeypatch):
    """Test client for the real estate router only, fake DB, fresh limiter."""
    import services.session as session
    import routes.v1.real_estate as real_estate

    monkeypatch.setattr(session, "supabase_admin", _FakeSupabase())
    monkeypatch.setattr(config, "SESSION_SIGNING_KEY", TEST_SECRET)
    monkeypatch.setattr(real_estate, "limiter", SessionRateLimiter())
    monkeypatch.setattr(
        real_estate,
        "process_chat_message",
        AsyncMock(return_value={"reply": "ok", "path_used": "test"}),
    )

    async def _fake_stream(**kwargs):
        yield {"type": "done"}

    monkeypatch.setattr(real_estate, "stream_chat_message", _fake_stream)
    app = FastAPI()
    app.include_router(real_estate.router)
    return TestClient(app)


def test_greeting_is_one_constant():
    """The fixed GREETING reply is the single PULSE_GREETING constant."""
    import services.agent_loop as al
    from services.prompts import PULSE_GREETING

    assert al._REPLY_GREETING == PULSE_GREETING
    assert al._FIXED_RESPONSES["GREETING"] == PULSE_GREETING
    assert PULSE_GREETING.startswith("Hello! I'm Pulse AI, ")
    assert "Pulse AI" in PULSE_GREETING


def test_session_issuance_returns_the_greeting(api_client):
    """POST /session returns the backend greeting with the id."""
    from services.prompts import PULSE_GREETING

    res = api_client.post("/api/v1/real-estate/session")
    assert res.status_code == 200
    body = res.json()
    assert body["session_id"]
    assert body["greeting"] == PULSE_GREETING


def test_session_history_returns_the_greeting(api_client):
    """GET /session/history returns the greeting for a live empty session."""
    from services.prompts import PULSE_GREETING

    issued = api_client.post("/api/v1/real-estate/session")
    token = issued.json()["session_id"]
    res = api_client.get(
        "/api/v1/real-estate/session/history",
        params={"session_id": token},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["messages"] == []
    assert body["greeting"] == PULSE_GREETING


def test_greeting_turn_returns_the_greeting(monkeypatch):
    """A hello turn answers with the one greeting, not a model reply."""
    import services.agent_loop as al
    from services.prompts import PULSE_GREETING

    async def _fake_classify(*args, **kwargs):
        return "GREETING", []

    monkeypatch.setattr(al, "classify_query", _fake_classify)
    monkeypatch.setattr(al, "get_context_window", lambda *a, **k: [])
    result = run(al.process_chat_message("Hello how are you?", "sess-test", {}))
    assert result["reply"] == PULSE_GREETING
    assert result["path_used"] == "GREETING"
    assert result["tools_called"] == []
