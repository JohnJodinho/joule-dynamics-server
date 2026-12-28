"""Stage 2 Phase 9 tests: controls (OBS-01, OBS-02, BE-09, SEC-06).

All calls mocked: no LLM, Supabase, embedding service or network calls
happen here. The dummy env values are exported by the test run (see the
Phase 9 run log), not by this file, so importing main picks them up.
DISABLE_DB_LOGGING=1 is set by the test run, so setup_logger never
attempts a Supabase write.
"""

import asyncio
import json
import logging
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

import services.observability as observability
from services.observability import (
    DatabaseLogHandler,
    JsonFormatter,
    disable_db_logging,
    set_request_id,
    set_route,
    set_session_id,
    setup_logger,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(coro):
    return asyncio.run(coro)


class _ListHandler(logging.Handler):
    """Collects formatted log records for assertions."""

    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(record)


# --- OBS-01: one JSON object per record -----------------------------------


def test_json_formatter_emits_one_object_with_required_fields():
    set_request_id("req-abc")
    set_session_id("sess-123")
    set_route("/api/v1/real-estate/chat")
    try:
        formatter = JsonFormatter()
        record = logging.LogRecord(
            "services.test", logging.INFO, __file__, 1,
            "hello %s", ("world",), None)
        record.details = {"tool": "get_market_averages", "latency_ms": 12.5}
        line = formatter.format(record)
        obj = json.loads(line)
        assert obj["level"] == "INFO"
        assert obj["logger"] == "services.test"
        assert obj["request_id"] == "req-abc"
        assert obj["session_id"] == "sess-123"
        assert obj["route"] == "/api/v1/real-estate/chat"
        assert obj["message"] == "hello world"
        assert obj["details"]["tool"] == "get_market_averages"
        assert obj["details"]["latency_ms"] == 12.5
        assert "timestamp" in obj
    finally:
        set_request_id("")
        set_session_id("")
        set_route("")


def test_setup_logger_writes_no_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    disable_db_logging()
    logger = setup_logger("phase9.test.no_file")
    assert not any(isinstance(h, logging.FileHandler)
                   for h in logger.handlers)
    logger.info("nothing on disk")
    assert not (tmp_path / "logs").exists()
    assert not list(tmp_path.iterdir())


def test_observability_source_has_no_file_handler():
    source = open(os.path.join(REPO_ROOT, "services",
                               "observability.py")).read()
    assert "RotatingFileHandler" not in source
    assert "FileHandler" not in source
    assert "makedirs" not in source


def test_main_source_has_no_print():
    source = open(os.path.join(REPO_ROOT, "main.py")).read()
    assert "print(" not in source


# --- OBS-01: request id middleware ----------------------------------------


def _quiet_startup(monkeypatch):
    import unified_ingest
    from services.market_registry import market_registry
    monkeypatch.setattr(unified_ingest, "ensure_ingested", lambda: None)
    monkeypatch.setattr(market_registry, "refresh", lambda: None)


def test_request_id_header_present_and_unique(monkeypatch):
    from fastapi.testclient import TestClient
    import main
    _quiet_startup(monkeypatch)
    with TestClient(main.app) as client:
        first = client.get("/health")
        second = client.get("/health")
    assert first.status_code == 200
    assert second.status_code == 200
    first_id = first.headers.get("x-request-id")
    second_id = second.headers.get("x-request-id")
    assert first_id and len(first_id) == 32
    assert second_id and second_id != first_id


def test_startup_line_names_embedding_host(monkeypatch):
    from fastapi.testclient import TestClient
    import main
    _quiet_startup(monkeypatch)
    captured = _ListHandler()
    logging.getLogger("main").addHandler(captured)
    try:
        with TestClient(main.app):
            pass
    finally:
        logging.getLogger("main").removeHandler(captured)
    lines = [r.getMessage() for r in captured.records]
    assert any("Embedding service host:" in line for line in lines)


# --- OBS-01: Groq call logging --------------------------------------------


def test_groq_call_logs_latency_and_tokens(monkeypatch):
    import services.groq_client as groq_client
    captured = _ListHandler()
    logging.getLogger("services.groq_client").addHandler(captured)
    try:
        usage = SimpleNamespace(
            prompt_tokens=120, completion_tokens=45, total_tokens=165)
        response = SimpleNamespace(
            usage=usage, choices=[SimpleNamespace(
                message=SimpleNamespace(content="ok"))])
        fake_create = Mock(return_value=response)
        fake_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(
                create=fake_create)))
        monkeypatch.setattr(groq_client, "groq_client", fake_client)
        result = run(groq_client.groq_call(
            model="openai/gpt-oss-20b",
            messages=[{"role": "user", "content": "hi"}]))
        assert result is response
    finally:
        logging.getLogger("services.groq_client").removeHandler(captured)
    logged = [r for r in captured.records
              if "groq_call" in r.getMessage()
              and getattr(r, "details", {}).get("model")
              == "openai/gpt-oss-20b"]
    assert logged, "no groq_call log record with model details"
    details = logged[0].details
    assert isinstance(details["latency_ms"], (int, float))
    assert details["latency_ms"] >= 0
    assert details["prompt_tokens"] == 120
    assert details["completion_tokens"] == 45
    assert details["total_tokens"] == 165


# --- OBS-01: tool call logging --------------------------------------------


def test_tool_call_logs_name_and_latency(monkeypatch):
    import services.agent_loop as agent_loop
    captured = _ListHandler()
    logging.getLogger("services.agent_loop").addHandler(captured)
    try:
        monkeypatch.setattr(
            agent_loop, "execute_tool_by_name",
            AsyncMock(return_value={"status": "success", "data": []}))
        tool_call = SimpleNamespace(
            id="call_1",
            function=SimpleNamespace(
                name="get_market_averages",
                arguments='{"market": "Lagos"}'))
        run(agent_loop._execute_tool_calls([tool_call], [], []))
    finally:
        logging.getLogger("services.agent_loop").removeHandler(captured)
    logged = [r for r in captured.records
              if getattr(r, "details", {}).get("tool")
              == "get_market_averages"]
    assert logged, "no tool log record with tool details"
    details = logged[0].details
    assert isinstance(details["latency_ms"], (int, float))
    assert details["latency_ms"] >= 0
    assert details["status"] == "ok"


# --- OBS-01: database log handler ------------------------------------------


class _FakeTable:
    def __init__(self, calls):
        self._calls = calls

    def insert(self, rows):
        self._calls.append(list(rows))
        return self

    def execute(self):
        return {"data": []}


class _FakeSupabaseClient:
    def __init__(self, calls):
        self._calls = calls

    def table(self, name):
        assert name == "app_logs"
        return _FakeTable(self._calls)


def _make_record(message="hello", **attrs):
    record = logging.LogRecord(
        "services.test", logging.INFO, __file__, 1, message, (), None)
    record.request_id = attrs.get("request_id", "req-1")
    record.session_id = attrs.get("session_id", "sess-1")
    record.route = attrs.get("route", "/api/v1/real-estate/chat")
    record.details = attrs.get("details", {"tool": "get_kpis"})
    return record


def test_db_handler_writes_rows_with_context(monkeypatch):
    calls = []
    handler = DatabaseLogHandler()
    monkeypatch.setattr(
        handler, "_get_client",
        lambda: _FakeSupabaseClient(calls))
    handler.emit(_make_record("turn done"))
    handler.flush()
    assert len(calls) == 1
    row = calls[0][0]
    assert row["level"] == "INFO"
    assert row["logger"] == "services.test"
    assert row["request_id"] == "req-1"
    assert row["session_id"] == "sess-1"
    assert row["route"] == "/api/v1/real-estate/chat"
    assert row["message"] == "turn done"
    assert row["details"]["tool"] == "get_kpis"


def test_db_handler_disables_itself_after_failure(monkeypatch):
    class _FailingTable:
        def insert(self, rows):
            raise RuntimeError("supabase down")

        def execute(self):
            raise RuntimeError("supabase down")

    class _FailingClient:
        def table(self, name):
            return _FailingTable()

    handler = DatabaseLogHandler()
    monkeypatch.setattr(handler, "_get_client", lambda: _FailingClient())
    handler.emit(_make_record("first"))
    handler.flush()
    assert handler._disabled
    handler.emit(_make_record("second"))
    handler.flush()
    # No second insert attempt: the handler stays disabled.
    assert handler._buffer == []


# --- SEC-06: IP allow list ---------------------------------------------------


def _internal_request(key, ip):
    from fastapi import Request
    headers = [
        (b"x-internal-key", key.encode()),
        (b"cf-connecting-ip", ip.encode()),
    ]
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/internal/cleanup-alerts",
        "headers": headers,
        "client": (ip, 12345),
    }
    return Request(scope)


def test_internal_auth_header_only_when_list_empty(monkeypatch):
    import routes.v1.alerts as alerts
    monkeypatch.setattr(alerts, "INTERNAL_API_KEY", "secret")
    monkeypatch.setattr(alerts, "INTERNAL_ALLOWED_IPS", [])
    assert alerts._is_internal_authorized(
        _internal_request("secret", "1.2.3.4")) is True
    assert alerts._is_internal_authorized(
        _internal_request("wrong", "1.2.3.4")) is False
    assert alerts._is_internal_authorized(
        _internal_request("", "1.2.3.4")) is False


def test_internal_auth_empty_key_never_authorizes(monkeypatch):
    import routes.v1.alerts as alerts
    monkeypatch.setattr(alerts, "INTERNAL_API_KEY", "")
    monkeypatch.setattr(alerts, "INTERNAL_ALLOWED_IPS", [])
    assert alerts._is_internal_authorized(
        _internal_request("", "1.2.3.4")) is False


def test_internal_auth_ip_allow_list(monkeypatch):
    import routes.v1.alerts as alerts
    monkeypatch.setattr(alerts, "INTERNAL_API_KEY", "secret")
    monkeypatch.setattr(alerts, "INTERNAL_ALLOWED_IPS", ["1.2.3.4"])
    assert alerts._is_internal_authorized(
        _internal_request("secret", "1.2.3.4")) is True
    assert alerts._is_internal_authorized(
        _internal_request("secret", "9.9.9.9")) is False
    # Right IP but wrong key still fails: the header is the first barrier.
    assert alerts._is_internal_authorized(
        _internal_request("wrong", "1.2.3.4")) is False


def test_internal_auth_ip_cidr_blocks(monkeypatch):
    import routes.v1.alerts as alerts
    monkeypatch.setattr(alerts, "INTERNAL_API_KEY", "secret")
    monkeypatch.setattr(alerts, "INTERNAL_ALLOWED_IPS", ["1.2.3.0/24"])
    assert alerts._is_internal_authorized(
        _internal_request("secret", "1.2.3.200")) is True
    assert alerts._is_internal_authorized(
        _internal_request("secret", "1.2.4.1")) is False


def test_ip_matches_plain_and_cidr():
    import routes.v1.alerts as alerts
    assert alerts._ip_matches("1.2.3.4", "1.2.3.4") is True
    assert alerts._ip_matches("1.2.3.4", "1.2.3.0/24") is True
    assert alerts._ip_matches("1.2.3.4", "10.0.0.0/8") is False
    assert alerts._ip_matches("unknown", "1.2.3.4") is False


# --- BE-09: pinned deps and Dockerfile --------------------------------------


def test_requirements_fully_pinned():
    lines = [line.strip() for line in open(
        os.path.join(REPO_ROOT, "requirements.txt"))
        if line.strip() and not line.strip().startswith("#")]
    for line in lines:
        assert "==" in line, f"unpinned dependency: {line}"
    joined = "\n".join(lines)
    assert "requests==2.34.2" in joined
    assert "langfuse==5.3.0" in joined
    assert "openinference-instrumentation-groq==0.1.47" in joined
    assert "opentelemetry-api==1.46.2" in joined
    assert "opentelemetry-sdk==1.46.2" in joined
    assert "opentelemetry-instrumentation-fastapi==0.67b2" in joined
    assert "opentelemetry-instrumentation-httpx==0.67b2" in joined
    assert "opentelemetry-exporter-otlp-proto-http==1.46.2" in joined


def test_dockerfile_workers_timeout_healthcheck():
    text = open(os.path.join(REPO_ROOT, "Dockerfile")).read()
    assert "--workers 2" in text
    # Phase 9 fix: uvicorn 0.32.0 has no --timeout flag; the valid
    # equivalent is --timeout-keep-alive. The old assertion ("--timeout 60")
    # matched the invalid flag and was updated with the fix.
    assert "--timeout-keep-alive 60" in text
    assert "--timeout 60" not in text
    assert "HEALTHCHECK" in text
    assert "curl" in text and "/health" in text
    assert "mkdir -p /app/logs" not in text
