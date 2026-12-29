"""Phase 2 Workstream 3 tests: observability, database calls and RAG
logging (findings D1, D2, D3, G7, L6).

All calls mocked: no Supabase, Groq, embedding service or network calls
happen here. The dummy env values are exported by the test run, not by
this file. DISABLE_DB_LOGGING=1 is set by the test run, so setup_logger
never attempts a Supabase write.
"""

import pytest
import asyncio
import contextlib
import json
import logging
import os
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest

os.environ.setdefault("SUPABASE_URL", "https://dummy.supabase.co")
os.environ.setdefault(
    "SUPABASE_KEY",
    "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6ImR1bW15Iiwicm9sZSI6InNlcnZpY2Vfcm9sZSIsImlhdCI6MTcwMDAwMDAwMCwiZXhwIjoyMDAwMDAwMDAwfQ.dummy-signature")
os.environ.setdefault("SUPABASE_SERVICE_ROLE_KEY", os.environ["SUPABASE_KEY"])
os.environ.setdefault("GROQ_API_KEY", "test-groq-key")
os.environ.setdefault("EMBEDDING_MODEL_API_KEY", "test-embedding-key")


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


def _record_text(record):
    return record.getMessage() + json.dumps(_details(record), default=str)


def _fake_groq_response(content="ok"):
    return SimpleNamespace(
        usage=SimpleNamespace(
            prompt_tokens=10, completion_tokens=5, total_tokens=15),
        choices=[SimpleNamespace(
            message=SimpleNamespace(content=content))],
    )


# --- Counter -----------------------------------------------------------------


def test_counter_records_and_summary():
    from services.observability import (
        ensure_db_counter,
        get_db_counter,
        reset_db_counter,
    )

    reset_db_counter()
    counter = ensure_db_counter()
    counter.record("select", "table:sessions", 12.5)
    counter.record("rpc", "get_property_snapshot", 40.0)
    counter.record("select", "table:sessions", 7.5)
    summary = counter.summary("PATH_A")
    assert summary["db_calls_total"] == 3
    assert summary["db_calls_by_operation"] == {"select": 2, "rpc": 1}
    assert summary["db_calls_by_name"] == {
        "table:sessions": 2, "get_property_snapshot": 1}
    assert summary["db_total_ms"] == 60.0
    assert summary["path_used"] == "PATH_A"
    assert get_db_counter() is counter


def test_counter_reset_starts_fresh():
    from services.observability import ensure_db_counter, reset_db_counter

    reset_db_counter()
    ensure_db_counter().record("select", "table:sessions", 1.0)
    ensure_db_counter().record("select", "table:sessions", 1.0)
    reset_db_counter()
    ensure_db_counter().record("rpc", "get_tracked_markets", 1.0)
    summary = ensure_db_counter().summary("PATH_A")
    assert summary["db_calls_total"] == 1
    assert summary["db_calls_by_name"] == {"get_tracked_markets": 1}


def test_log_db_call_writes_row_and_counts():
    from services.observability import log_db_call, reset_db_counter

    reset_db_counter()
    logger = logging.getLogger("ws3-test-logger")
    logger.setLevel(logging.INFO)
    with _captured(logger) as records:
        log_db_call(
            logger,
            db_call="get_property_snapshot",
            operation="rpc",
            table="properties",
            latency_ms=42.3,
            rows_returned=2,
            status="ok",
            args_keys=["p_property_search"],
            payload_bytes=128,
        )
    assert len(records) == 1
    details = _details(records[0])
    assert details["db_call"] == "get_property_snapshot"
    assert details["operation"] == "rpc"
    assert details["table"] == "properties"
    assert details["latency_ms"] == 42.3
    assert details["rows_returned"] == 2
    assert details["status"] == "ok"
    assert details["args_keys"] == ["p_property_search"]
    assert details["payload_bytes"] == 128
    assert "error" not in details
    assert "[db] get_property_snapshot rpc ok" in records[0].getMessage()


def test_log_db_call_error_row_carries_error_only_on_failure():
    from services.observability import log_db_call, reset_db_counter

    reset_db_counter()
    logger = logging.getLogger("ws3-test-logger")
    logger.setLevel(logging.INFO)
    with _captured(logger) as records:
        log_db_call(
            logger,
            db_call="match_re_methodology",
            operation="rpc",
            table="re_knowledge_base",
            latency_ms=5.0,
            rows_returned=0,
            status="error",
            error="connection refused",
            args_keys=["query_embedding"],
        )
    details = _details(records[0])
    assert details["status"] == "error"
    assert details["error"] == "connection refused"


# --- Fake Supabase clients ---------------------------------------------------


class _FakeRpc:
    def __init__(self, data=None, exc=None):
        self.data = data
        self.exc = exc
        self.calls = []

    def __call__(self, func_name, params):
        self.calls.append((func_name, params))
        return self

    def execute(self):
        if self.exc is not None:
            raise self.exc
        return SimpleNamespace(data=self.data)


class _FakeTableQuery:
    def __init__(self, data):
        self._data = data
        self.op = None

    def select(self, *args, **kwargs):
        self.op = "select"
        return self

    def insert(self, *args, **kwargs):
        self.op = "insert"
        return self

    def update(self, *args, **kwargs):
        self.op = "update"
        return self

    def delete(self, *args, **kwargs):
        self.op = "delete"
        return self

    def eq(self, *args, **kwargs):
        return self

    def in_(self, *args, **kwargs):
        return self

    def gt(self, *args, **kwargs):
        return self

    def execute(self):
        if self.op == "select":
            return SimpleNamespace(data=self._data)
        return SimpleNamespace(data=None)


class _FakeSupabase:
    def __init__(self, rpc=None, table_data=None):
        self._rpc = rpc or _FakeRpc(data=[])
        self._table_data = table_data if table_data is not None else []

    def rpc(self, func_name, params):
        return self._rpc(func_name, params)

    def table(self, name):
        return _FakeTableQuery(self._table_data)


# --- 3.1: per-call rows from _call_supabase_rpc -------------------------------


def test_call_supabase_rpc_logs_per_call_row_without_values(monkeypatch):
    import services.supabase_service as ss
    from services.observability import reset_db_counter

    reset_db_counter()
    fake = _FakeSupabase(
        rpc=_FakeRpc(data=[{"name": "a"}, {"name": "b"}]))
    monkeypatch.setattr(ss, "supabase", fake)
    with _captured(ss.logger) as records:
        result = run(ss.execute_tool_rpc(
            "get_property_snapshot",
            {"p_property_search": "Little Something"}))
    assert result["status"] == "success"
    db_rows = [r for r in records
               if r.getMessage().startswith("[db]")]
    assert len(db_rows) == 1
    details = _details(db_rows[0])
    assert details["db_call"] == "get_property_snapshot"
    assert details["operation"] == "rpc"
    assert details["table"] == "properties"
    assert details["rows_returned"] == 2
    assert details["status"] == "ok"
    assert details["args_keys"] == ["p_property_search"]
    assert details["latency_ms"] >= 0
    assert "payload_bytes" in details
    assert "Little Something" not in _record_text(db_rows[0])


def test_call_supabase_rpc_logs_error_row(monkeypatch):
    import services.supabase_service as ss
    from services.observability import reset_db_counter

    reset_db_counter()
    fake = _FakeSupabase(
        rpc=_FakeRpc(exc=Exception("PGRST202 bad args")))
    monkeypatch.setattr(ss, "supabase", fake)
    with _captured(ss.logger) as records:
        result = run(ss.execute_tool_rpc(
            "get_property_snapshot",
            {"p_property_search": "Little Something"}))
    assert result["status"] == "error"
    assert "schema mismatch" in result["message"]
    db_rows = [r for r in records
               if r.getMessage().startswith("[db]")]
    assert len(db_rows) == 1
    details = _details(db_rows[0])
    assert details["status"] == "error"
    assert "PGRST202" in details["error"]


def test_db_rows_never_carry_argument_values(monkeypatch):
    import services.supabase_service as ss
    from services.observability import reset_db_counter

    reset_db_counter()
    fake = _FakeSupabase(rpc=_FakeRpc(data=[]))
    monkeypatch.setattr(ss, "supabase", fake)
    with _captured(ss.logger) as records:
        run(ss._call_supabase_rpc("get_property_snapshot", {
            "p_property_search": "Little Something",
            "p_email": "someone@example.com",
        }))
    assert records, "expected at least one log row"
    for record in records:
        text = _record_text(record)
        assert "Little Something" not in text
        assert "someone@example.com" not in text


# --- 3.1: methodology RAG rows -------------------------------------------------


def test_search_methodology_rag_logs_rpc_select_and_retrieval(monkeypatch):
    import services.supabase_service as ss
    from services.observability import reset_db_counter

    reset_db_counter()
    monkeypatch.setattr(
        ss, "aembed_texts",
        AsyncMock(return_value=[np.zeros(768)]))
    fake = _FakeSupabase(
        rpc=_FakeRpc(data=[{
            "section_title": "T1",
            "chunk_content": "content",
            "similarity": 0.9,
        }]),
        table_data=[{
            "section_title": "T1",
            "embedding": [0.0] * 768,
        }],
    )
    monkeypatch.setattr(ss, "supabase", fake)
    with _captured(ss.logger) as records:
        result = run(ss.search_methodology_rag("what do the cards mean?"))
    assert result == [{
        "section_title": "T1",
        "chunk_content": "content",
        "similarity": 0.9,
    }]
    db_rows = [r for r in records if r.getMessage().startswith("[db]")]
    assert [ _details(r)["db_call"] for r in db_rows ] == [
        "match_re_methodology", "table:re_knowledge_base"]
    assert _details(db_rows[0])["operation"] == "rpc"
    assert _details(db_rows[0])["table"] == "re_knowledge_base"
    assert _details(db_rows[0])["rows_returned"] == 1
    assert _details(db_rows[1])["operation"] == "select"
    assert _details(db_rows[1])["table"] == "re_knowledge_base"
    retrieval = [r for r in records
                 if r.getMessage() == "[rag] methodology_retrieval"]
    assert len(retrieval) == 1
    details = _details(retrieval[0])
    assert details["retrieved"] == 1
    assert details["kept"] == 1
    assert details["chunks"] == [
        {"section_title": "T1", "similarity": 0.9}]


def test_search_methodology_rag_failure_keeps_error_row(monkeypatch):
    import services.supabase_service as ss
    from services.observability import reset_db_counter

    reset_db_counter()
    monkeypatch.setattr(
        ss, "aembed_texts",
        AsyncMock(side_effect=RuntimeError("embedding down")))
    fake = _FakeSupabase()
    monkeypatch.setattr(ss, "supabase", fake)
    with _captured(ss.logger) as records:
        # Phase 2 WS5 (FM3): the failure raises, so the caller
        # answers with the contract message instead of an
        # ungrounded answer.
        with pytest.raises(ss.MethodologyRetrievalError):
            run(ss.search_methodology_rag("what do the cards mean?"))
    assert any("Methodology RAG retrieval failed" in r.getMessage()
               for r in records)
    assert not [r for r in records
                if r.getMessage().startswith("[db]")]


# --- 3.1: session helpers ------------------------------------------------------


def test_session_helpers_log_rows_without_values(monkeypatch):
    import services.session as ses
    from services.observability import reset_db_counter

    reset_db_counter()
    session_id = "abcdef0123456789abcdef0123456789"
    row = {
        "id": session_id,
        "messages": [],
        "created_at": "2026-12-29T00:00:00+00:00",
        "updated_at": "2026-12-29T00:00:00+00:00",
        "expires_at": "2026-12-29T01:00:00+00:00",
    }
    fake = _FakeSupabase(table_data=[row])
    monkeypatch.setattr(ses, "supabase_admin", fake)
    now = datetime(2026, 12, 29, tzinfo=timezone.utc)
    with _captured(ses.logger) as records:
        assert ses._fetch_row(session_id) == row
        ses._insert_row(session_id, [], now)
        ses._update_row(session_id, [], now)
    db_rows = [r for r in records if r.getMessage().startswith("[db]")]
    assert len(db_rows) == 3
    assert [_details(r)["operation"] for r in db_rows] == [
        "select", "insert", "update"]
    assert all(_details(r)["table"] == "sessions" for r in db_rows)
    assert all(_details(r)["db_call"] == "table:sessions"
               for r in db_rows)
    assert _details(db_rows[0])["rows_returned"] == 1
    assert _details(db_rows[0])["args_keys"] == ["session_id"]
    for record in db_rows:
        assert session_id not in _record_text(record)


# --- 3.1: market registry ------------------------------------------------------


def test_market_registry_refresh_logs_only_on_fetch(monkeypatch):
    import services.market_registry as mr
    import services.supabase_service as ss
    from services.market_registry import MarketRegistry
    from services.observability import reset_db_counter

    reset_db_counter()
    fake = _FakeSupabase(
        rpc=_FakeRpc(data=[{"market": "Lagos"}, {"market": "Abuja"}]))
    monkeypatch.setattr(ss, "supabase", fake)
    # Importing services.tools for the first time runs a market
    # registry refresh of its own: the tool schemas call market_desc()
    # at import time, which refreshes the singleton. Do that import
    # before capturing, so only this test's refresh is counted.
    import services.tools  # noqa: F401
    fake._rpc.calls.clear()
    registry = MarketRegistry()
    with _captured(mr.logger) as records:
        markets = registry.refresh()
        cached = registry.get_markets()
    assert markets == ["Lagos", "Abuja"]
    assert cached == ["Lagos", "Abuja"]
    db_rows = [r for r in records if r.getMessage().startswith("[db]")]
    assert len(db_rows) == 1
    details = _details(db_rows[0])
    assert details["db_call"] == "get_tracked_markets"
    assert details["operation"] == "rpc"
    assert details["rows_returned"] == 2
    assert details["status"] == "ok"
    assert len(fake._rpc.calls) == 1


# --- 3.1: summary row per turn --------------------------------------------------


def _fake_session_admin():
    session_id = "abcdef0123456789abcdef0123456789"
    row = {
        "id": session_id,
        "messages": [],
        "created_at": "2026-12-29T00:00:00+00:00",
        "updated_at": "2026-12-29T00:00:00+00:00",
        "expires_at": "2026-12-29T01:00:00+00:00",
    }
    return _FakeSupabase(table_data=[row])


def test_process_chat_message_logs_db_summary(monkeypatch):
    import services.agent_loop as al
    import services.session as ses
    from services.observability import reset_db_counter

    reset_db_counter()
    monkeypatch.setattr(ses, "supabase_admin", _fake_session_admin())
    monkeypatch.setattr(
        al, "classify_query",
        AsyncMock(return_value=("PATH_A", [])))
    monkeypatch.setattr(al, "_resolve_active_tools", lambda *a: [])
    monkeypatch.setattr(
        al, "run_agent_loop", AsyncMock(return_value="Grounded answer."))
    monkeypatch.setattr(
        al, "market_registry",
        SimpleNamespace(get_markets=lambda: ["Lagos"]))
    with _captured(al.logger) as loop_records, \
            _captured(ses.logger) as session_records:
        result = run(al.process_chat_message(
            "what are rates in Lagos?", "sess-1", {}))
    assert result["reply"] == "Grounded answer."
    assert result["path_used"] == "PATH_A"
    summaries = [r for r in loop_records
                 if r.getMessage() == "[agent_loop] db_summary"]
    assert len(summaries) == 1
    details = _details(summaries[0])
    db_rows = [r for r in session_records
               if r.getMessage().startswith("[db]")]
    # 1 context select, then append user (select plus update),
    # 1 context select, then append assistant (select plus update).
    assert len(db_rows) == 6
    assert details["db_calls_total"] == 6
    assert details["db_calls_by_operation"] == {"select": 4, "update": 2}
    assert details["db_calls_by_name"] == {"table:sessions": 6}
    assert details["path_used"] == "PATH_A"
    assert details["db_total_ms"] >= 0


def test_stream_chat_message_logs_db_summary(monkeypatch):
    import services.agent_loop as al
    import services.session as ses
    from services.observability import reset_db_counter

    reset_db_counter()
    monkeypatch.setattr(ses, "supabase_admin", _fake_session_admin())
    monkeypatch.setattr(
        al, "classify_query",
        AsyncMock(return_value=("PATH_A", [])))
    monkeypatch.setattr(al, "_resolve_active_tools", lambda *a: [])
    monkeypatch.setattr(
        al, "market_registry",
        SimpleNamespace(get_markets=lambda: ["Lagos"]))

    async def fake_stream(*args, **kwargs):
        yield {"type": "token", "token": "Grounded "}
        yield {"type": "token", "token": "answer."}
        yield {"type": "done", "tools_called": [],
               "suggested_actions": [], "sources": []}

    monkeypatch.setattr(al, "run_agent_loop_streaming", fake_stream)

    async def drain():
        events = []
        async for event in al.stream_chat_message(
                "what are rates in Lagos?", "sess-1", {}):
            events.append(event)
        return events

    with _captured(al.logger) as loop_records, \
            _captured(ses.logger) as session_records:
        events = run(drain())
    assert [e["type"] for e in events] == [
        "status", "token", "token", "done"]
    summaries = [r for r in loop_records
                 if r.getMessage() == "[agent_loop] db_summary"]
    assert len(summaries) == 1
    details = _details(summaries[0])
    db_rows = [r for r in session_records
               if r.getMessage().startswith("[db]")]
    assert len(db_rows) == 6
    assert details["db_calls_total"] == len(db_rows)
    assert details["path_used"] == "PATH_A"


# --- 3.2: tool discovery failure ------------------------------------------------


def test_discover_tools_failure_is_logged(monkeypatch):
    import services.tools as tools

    monkeypatch.setattr(
        tools, "_get_tool_embeddings",
        Mock(side_effect=RuntimeError("embedding service down")))
    with _captured(tools.logger) as records:
        selected = tools.discover_tools("hello")
    # The three hardcoded fallback tools, plus the universal export
    # tool discovery always appends.
    assert [t["function"]["name"] for t in selected] == [
        "get_market_averages", "get_market_snapshot", "get_spike_alerts",
        "generate_data_export"]
    failures = [r for r in records
                if "discover_tools failed" in r.getMessage()]
    assert len(failures) == 1
    assert _details(failures[0])["error"] == "embedding service down"
    assert _details(failures[0])["fallback_tools"] == [
        "get_market_averages", "get_market_snapshot", "get_spike_alerts"]


# --- 3.2 and 3.3: Amara Groq rows and remaining counts ---------------------------


def test_amara_ask_groq_logs_groq_row(monkeypatch):
    import routes.v1.rag as rag
    import services.groq_client as gc

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(
            create=Mock(
                side_effect=lambda **kw: _fake_groq_response("answer")))))
    monkeypatch.setattr(rag, "_get_groq", lambda: fake_client)
    with _captured(gc.logger) as records:
        assert rag._ask_groq("q", "ctx") == "answer"
    groq_rows = [r for r in records
                 if r.getMessage().startswith("[groq_call]")]
    assert len(groq_rows) == 1
    details = _details(groq_rows[0])
    assert details["model"] == "openai/gpt-oss-120b"
    assert details["prompt_tokens"] == 10
    assert details["completion_tokens"] == 5
    assert details["total_tokens"] == 15
    assert details["latency_ms"] >= 0
    assert "ratelimit_remaining_requests" in details
    assert "ratelimit_remaining_tokens" in details


def test_ratelimit_remaining_parsing():
    import services.groq_client as gc

    assert gc._ratelimit_remaining(
        {"X-RateLimit-Remaining-Requests": "42",
         "x-ratelimit-remaining-tokens": "9000"}) == {
        "ratelimit_remaining_requests": 42,
        "ratelimit_remaining_tokens": 9000}
    assert gc._ratelimit_remaining(
        {"x-ratelimit-remaining-requests": "soon"}) == {
        "ratelimit_remaining_requests": None,
        "ratelimit_remaining_tokens": None}
    assert gc._ratelimit_remaining(None) == {
        "ratelimit_remaining_requests": None,
        "ratelimit_remaining_tokens": None}
    assert gc._ratelimit_remaining({}) == {
        "ratelimit_remaining_requests": None,
        "ratelimit_remaining_tokens": None}


class _RawFakeCompletions:
    """A fake whose create is a real bound method, so the raw-response
    path in groq_client treats it as an SDK client."""

    def __init__(self):
        self.create_calls = []
        self.with_raw_response = SimpleNamespace(create=self._raw_create)

    def create(self, **kw):
        self.create_calls.append(kw)
        raise AssertionError("plain create must not run on the raw path")

    def _raw_create(self, **kw):
        return SimpleNamespace(
            headers={
                "X-RateLimit-Remaining-Requests": "42",
                "X-RateLimit-Remaining-Tokens": "9000",
            },
            parse=lambda: _fake_groq_response(),
        )


def test_groq_call_sync_logs_remaining_from_raw_headers(monkeypatch):
    import services.groq_client as gc

    fake = SimpleNamespace(
        chat=SimpleNamespace(completions=_RawFakeCompletions()))
    monkeypatch.setattr(
        gc, "_SDK_CREATE_FUNC", _RawFakeCompletions.create)
    with _captured(gc.logger) as records:
        result = gc.groq_call_sync(
            model="openai/gpt-oss-120b",
            messages=[{"role": "user", "content": "hi"}],
            client=fake)
    assert result.choices[0].message.content == "ok"
    assert fake.chat.completions.create_calls == []
    groq_rows = [r for r in records
                 if r.getMessage().startswith("[groq_call]")]
    assert len(groq_rows) == 1
    details = _details(groq_rows[0])
    assert details["ratelimit_remaining_requests"] == 42
    assert details["ratelimit_remaining_tokens"] == 9000


def test_groq_call_logs_remaining_from_raw_headers(monkeypatch):
    import services.groq_client as gc

    fake = SimpleNamespace(
        chat=SimpleNamespace(completions=_RawFakeCompletions()))
    monkeypatch.setattr(gc, "groq_client", fake)
    monkeypatch.setattr(
        gc, "_SDK_CREATE_FUNC", _RawFakeCompletions.create)
    with _captured(gc.logger) as records:
        result = run(gc.groq_call(
            model="openai/gpt-oss-120b",
            messages=[{"role": "user", "content": "hi"}]))
    assert result.choices[0].message.content == "ok"
    assert fake.chat.completions.create_calls == []
    groq_rows = [r for r in records
                 if r.getMessage().startswith("[groq_call]")]
    assert len(groq_rows) == 1
    details = _details(groq_rows[0])
    assert details["ratelimit_remaining_requests"] == 42
    assert details["ratelimit_remaining_tokens"] == 9000
    assert details["model"] == "openai/gpt-oss-120b"
