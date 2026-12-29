"""Phase 4 (SES-01) tests: server issued sessions, database backed history.

All tests use a mocked Supabase client, because the sessions table does
not exist live yet and the migration is not applied. No live database
writes happen here.
"""

import hashlib
import hmac
import importlib
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import config
from services.rate_limiter import SessionRateLimiter

TEST_SECRET = "phase4-test-signing-secret"


class FakeResponse:
    """Minimal stand in for a supabase-py response."""

    def __init__(self, data):
        self.data = data


class FakeQuery:
    """Chained query builder over one in-memory table."""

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
            return FakeResponse([r for r in rows.values() if self._match(r)])
        if self._kind == "insert":
            payload = dict(self._payload)
            rows[payload["id"]] = payload
            return FakeResponse([payload])
        if self._kind == "update":
            changed = []
            for row in rows.values():
                if self._match(row):
                    row.update(self._payload)
                    changed.append(row)
            return FakeResponse(changed)
        if self._kind == "delete":
            removed = [r for r in rows.values() if self._match(r)]
            for row in removed:
                del rows[row["id"]]
            return FakeResponse(removed)
        raise AssertionError(f"unknown kind {self._kind}")


class FakeTable:
    """Stand in for a supabase-py table handle."""

    def __init__(self, store, table):
        self._store = store
        self._table = table

    def select(self, _columns="*"):
        return FakeQuery(self._store, self._table, "select")

    def insert(self, payload):
        return FakeQuery(self._store, self._table, "insert", payload)

    def update(self, payload):
        return FakeQuery(self._store, self._table, "update", payload)

    def delete(self):
        return FakeQuery(self._store, self._table, "delete")


class FakeSupabase:
    """In-memory Supabase client: tables are dicts keyed by row id."""

    def __init__(self):
        self.store = {}

    def table(self, name):
        return FakeTable(self.store, name)


def _sign(raw_id: str) -> str:
    """Builds a valid token for a raw id with the test secret."""
    signature = hmac.new(
        TEST_SECRET.encode("utf-8"), raw_id.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    return f"{raw_id}.{signature}"


@pytest.fixture
def fake_db(monkeypatch):
    """Fake Supabase client wired into the session store, with a secret."""
    import services.session as session

    fake = FakeSupabase()
    monkeypatch.setattr(session, "supabase_admin", fake)
    monkeypatch.setattr(config, "SESSION_SIGNING_KEY", TEST_SECRET)
    return fake


@pytest.fixture
def api_client(fake_db, monkeypatch):
    """Test client for the real estate router only, fresh rate limiter."""
    import routes.v1.real_estate as real_estate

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


def test_issue_returns_verifiable_signed_id(api_client, fake_db):
    """Issuing a session returns a signed id the store can verify."""
    import services.session as session

    res = api_client.post("/api/v1/real-estate/session")
    assert res.status_code == 200
    token = res.json()["session_id"]
    raw_id = session.verify_session_token(token)
    assert raw_id is not None and len(raw_id) == 32
    assert session.is_session_live(raw_id)
    assert "session_id=" in res.headers["set-cookie"]
    assert "HttpOnly" in res.headers["set-cookie"]


def test_issue_without_secret_returns_503(api_client, monkeypatch):
    """Issuance fails closed when no signing secret is configured."""
    monkeypatch.setattr(config, "SESSION_SIGNING_KEY", "")
    monkeypatch.setattr(config, "INTERNAL_API_KEY", "")
    res = api_client.post("/api/v1/real-estate/session")
    assert res.status_code == 503


def test_invented_id_gets_400_on_chat_and_history(api_client):
    """A client invented id is rejected on chat and on history."""
    invented = "ab" * 16 + "." + "00" * 32
    res = api_client.post(
        "/api/v1/real-estate/chat",
        json={"message": "hello", "session_id": invented},
    )
    assert res.status_code == 400
    assert res.json()["error"]["code"] == "INVALID_SESSION"
    res = api_client.get(
        "/api/v1/real-estate/session/history",
        params={"session_id": invented},
    )
    assert res.status_code == 400
    assert res.json()["error"]["code"] == "INVALID_SESSION"


def test_tampered_signature_gets_400(api_client):
    """Flipping one signature character breaks verification."""
    token = api_client.post("/api/v1/real-estate/session").json()["session_id"]
    raw, signature = token.split(".")
    tampered = raw + "." + ("0" if signature[-1] != "0" else "1") + signature[1:]
    res = api_client.post(
        "/api/v1/real-estate/chat",
        json={"message": "hello", "session_id": tampered},
    )
    assert res.status_code == 400
    assert res.json()["error"]["code"] == "INVALID_SESSION"


def test_missing_session_id_gets_400(api_client):
    """A chat request with no session id gets a 400, not a 422."""
    res = api_client.post("/api/v1/real-estate/chat", json={"message": "hello"})
    assert res.status_code == 400
    assert res.json()["error"]["code"] == "INVALID_SESSION"


def test_two_issued_ids_have_separate_histories(fake_db):
    """Two server issued ids keep separate histories in the store."""
    import services.session as session

    first = session.verify_session_token(session.issue_session_id())
    second = session.verify_session_token(session.issue_session_id())
    assert first != second
    session.append_message(first, {"role": "user", "content": "first question"})
    session.append_message(second, {"role": "user", "content": "second question"})
    assert session.get_history(first) == [
        {"role": "user", "content": "first question"}
    ]
    assert session.get_history(second) == [
        {"role": "user", "content": "second question"}
    ]


def test_rotating_ids_does_not_reset_rate_limit(api_client):
    """Issuance is IP limited, so rotating ids cannot dodge the cap."""
    tokens = []
    for _ in range(10):
        res = api_client.post("/api/v1/real-estate/session")
        assert res.status_code == 200
        tokens.append(res.json()["session_id"])
    res = api_client.post("/api/v1/real-estate/session")
    assert res.status_code == 429
    # A fresh id still chats, but no further fresh id can be issued.
    res = api_client.post(
        "/api/v1/real-estate/chat",
        json={"message": "hello", "session_id": tokens[-1]},
    )
    assert res.status_code == 200


def test_chat_rate_limit_is_per_session_id(api_client):
    """Ten chats on one id pass, the eleventh is rate limited."""
    token = api_client.post("/api/v1/real-estate/session").json()["session_id"]
    for _ in range(10):
        res = api_client.post(
            "/api/v1/real-estate/chat",
            json={"message": "hello", "session_id": token},
        )
        assert res.status_code == 200
    res = api_client.post(
        "/api/v1/real-estate/chat",
        json={"message": "hello", "session_id": token},
    )
    assert res.status_code == 429


def test_history_survives_restart(fake_db, monkeypatch):
    """Re-instantiating the store against the same database keeps history."""
    import services.session as session

    raw_id = session.verify_session_token(session.issue_session_id())
    session.append_message(raw_id, {"role": "user", "content": "before restart"})
    session.append_message(
        raw_id, {"role": "assistant", "content": "before restart reply"}
    )
    importlib.reload(session)
    monkeypatch.setattr(session, "supabase_admin", fake_db)
    assert session.get_history(raw_id) == [
        {"role": "user", "content": "before restart"},
        {"role": "assistant", "content": "before restart reply"},
    ]


def test_ttl_expiry_returns_empty_and_400(api_client, fake_db):
    """An expired session reads as empty and is rejected on chat."""
    import services.session as session

    raw_id = "cd" * 16
    past = (datetime.now(timezone.utc) - timedelta(seconds=7200)).isoformat()
    fake_db.store.setdefault("sessions", {})[raw_id] = {
        "id": raw_id,
        "messages": [{"role": "user", "content": "old"}],
        "created_at": past,
        "updated_at": past,
        "expires_at": past,
    }
    assert session.get_history(raw_id) == []
    assert not session.is_session_live(raw_id)
    res = api_client.post(
        "/api/v1/real-estate/chat",
        json={"message": "hello", "session_id": _sign(raw_id)},
    )
    assert res.status_code == 400
    # Phase 2 WS5 (G1, Q2): an expired session gets its own code and
    # the expired wording, not the invalid-session answer.
    assert res.json()["error"]["code"] == "SESSION_EXPIRED"
    assert "expired" in res.json()["error"]["message"]


def test_ten_message_cap_trims(fake_db):
    """Appending past 10 messages keeps only the last 10."""
    import services.session as session

    raw_id = session.verify_session_token(session.issue_session_id())
    for i in range(12):
        session.append_message(raw_id, {"role": "user", "content": f"msg {i}"})
    history = session.get_history(raw_id)
    assert len(history) == 10
    assert history[0]["content"] == "msg 2"
    assert history[-1]["content"] == "msg 11"


def test_history_endpoint_roundtrip_and_404(api_client, fake_db):
    """History returns stored turns, 404 for an unknown id, cookie works."""
    import services.session as session

    token = api_client.post("/api/v1/real-estate/session").json()["session_id"]
    raw_id = session.verify_session_token(token)
    session.append_message(raw_id, {"role": "user", "content": "saved question"})
    res = api_client.get(
        "/api/v1/real-estate/session/history", params={"session_id": token}
    )
    assert res.status_code == 200
    assert res.json()["messages"] == [{"role": "user", "content": "saved question"}]
    # Cookie alone is accepted when no query parameter is given.
    api_client.cookies.set("session_id", token)
    res = api_client.get("/api/v1/real-estate/session/history")
    assert res.status_code == 200
    api_client.cookies.clear()
    # Deleting the row makes the same valid id unknown: 404.
    session.clear_session(raw_id)
    res = api_client.get(
        "/api/v1/real-estate/session/history", params={"session_id": token}
    )
    assert res.status_code == 404


def test_chat_with_valid_id_uses_raw_id(api_client, monkeypatch):
    """A valid chat passes the raw id, not the signed token, downstream."""
    import routes.v1.real_estate as real_estate

    token = api_client.post("/api/v1/real-estate/session").json()["session_id"]
    res = api_client.post(
        "/api/v1/real-estate/chat",
        json={"message": "hello", "session_id": token},
    )
    assert res.status_code == 200
    assert res.json()["reply"] == "ok"
    called_id = real_estate.process_chat_message.call_args.kwargs["session_id"]
    assert called_id == token.split(".")[0]
    assert "." not in called_id


def test_stream_rejects_invented_id(api_client):
    """An invented id on the stream route gets a 400, not an SSE error."""
    invented = "ab" * 16 + "." + "00" * 32
    res = api_client.post(
        "/api/v1/real-estate/chat/stream",
        json={"message": "hello", "session_id": invented},
    )
    assert res.status_code == 400
    assert res.json()["error"]["code"] == "INVALID_SESSION"
