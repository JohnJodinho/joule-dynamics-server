"""Stage 2 Phase 6 tests: tool loop soundness (BE-01, BE-02, BE-03, BE-07, BE-10, TST-01).

Live fixtures copy the exact keys and sample values recorded in the
Stage 1 addendum (live-db r4, r5, r10). All calls mocked: no LLM,
Supabase, SMTP or network calls happen here.
"""

import asyncio
import json
import re
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException


# --- Live JSON fixtures from the addendum -----------------------------------

SPIKES_LAGOS = {
    "status": "success", "total_matching_count": 2, "returned_count": 2,
    "rank_position": "top",
    "items": [
        {"property_name": "Upscale VI Flat | Work & Leisure", "market": "Lagos",
         "nightly_rate": 222, "trailing_avg_rate": 135.17, "pct_above_trailing_avg": 64.24},
        {"property_name": "The 81 Apartments 2-F1", "market": "Lagos",
         "nightly_rate": 83, "trailing_avg_rate": 51.95, "pct_above_trailing_avg": 59.77},
    ],
}
RATE_CHANGES = {
    "status": "success", "market_filter": "Lagos", "period_days": 7,
    "properties_with_changes": 2, "total_change_events": 2, "increases": 2,
    "decreases": 0, "avg_abs_pct_change": 49.52,
    "examples": [
        {"property_name": "The 81 Apartments 2-F1", "market": "Lagos",
         "from_rate": 49.5, "to_rate": 83, "pct_change": 67.68, "direction": "INCREASE"},
        {"property_name": "Upscale VI Flat | Work & Leisure", "market": "Lagos",
         "from_rate": 169, "to_rate": 222, "pct_change": 31.36, "direction": "INCREASE"},
    ],
}


def run(coro):
    return asyncio.run(coro)


# --- BE-01: synthesis 400 recovery ------------------------------------------


def _structural_400():
    """A Groq 400 carrying a failed generation, as the live 400 does."""
    exc = Exception("tool choice is none")
    exc.body = {"error": {
        "code": "tool_use_failed",
        "message": "tool choice is none",
        "failed_generation": json.dumps({
            "name": "get_market_snapshot",
            "arguments": {"p_market": "Lagos", "p_start_date": "2026-12-17",
                          "p_end_date": "2026-12-24"},
        }),
    }}
    return exc


class TestSynthesisRecovery:
    def test_max_tool_rounds_is_three(self):
        from services.agent_loop import MAX_TOOL_ROUNDS
        assert MAX_TOOL_ROUNDS == 3

    def test_fallback_models_are_qwen_38(self):
        from config import GROQ_FALLBACK_ROUTE_MODEL, GROQ_FALLBACK_SYNTHESIS_MODEL
        assert GROQ_FALLBACK_ROUTE_MODEL == "qwen/qwen3.8-27b"
        assert GROQ_FALLBACK_SYNTHESIS_MODEL == "qwen/qwen3.8-27b"

    def test_synthesis_400_recovery_retries_once(self):
        from services.agent_loop import _synthesize_markdown
        good = SimpleNamespace(choices=[
            SimpleNamespace(message=SimpleNamespace(content="Recovered market summary"))])
        with patch("services.agent_loop.groq_call",
                   new=AsyncMock(side_effect=[_structural_400(), good])), \
             patch("services.agent_loop.execute_tool_by_name",
                   new=AsyncMock(return_value={"status": "success", "data": []})) as exec_mock:
            result = run(_synthesize_markdown([], None, []))
        assert result == "Recovered market summary"
        assert exec_mock.call_count == 1
        assert exec_mock.call_args[0][0] == "get_market_snapshot"

    def test_synthesis_total_failure_names_the_answer_type(self):
        from services.agent_loop import _REPLY_FALLBACK, _synthesize_markdown
        with patch("services.agent_loop.groq_call",
                   new=AsyncMock(side_effect=Exception("boom"))):
            result = run(_synthesize_markdown([], None, []))
        assert "market analysis" in result
        assert result != _REPLY_FALLBACK

    def test_synthesis_total_failure_names_action_confirmation(self):
        from services.agent_loop import _ACTION_DIRECTIVE, _synthesize_markdown
        with patch("services.agent_loop.groq_call",
                   new=AsyncMock(side_effect=Exception("boom"))):
            result = run(_synthesize_markdown([], _ACTION_DIRECTIVE, []))
        assert "action confirmation" in result


# --- BE-02: timeouts ----------------------------------------------------------


class TestTimeouts:
    def test_groq_call_times_out(self, monkeypatch):
        import services.groq_client as gc

        monkeypatch.setattr(gc, "GROQ_CALL_TIMEOUT_SECONDS", 0.05)

        def _hang(**kwargs):
            time.sleep(1)
            return SimpleNamespace(choices=[])

        with patch.object(gc.groq_client.chat.completions, "create", new=_hang):
            with pytest.raises(TimeoutError):
                run(gc.groq_call(model="test-model",
                                 messages=[{"role": "user", "content": "hi"}]))

    def test_chat_route_returns_504_on_timeout(self, monkeypatch):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from routes.v1 import real_estate as re_module

        monkeypatch.setattr(re_module, "_CHAT_TIMEOUT_SECONDS", 0.05)

        async def _slow(**kwargs):
            await asyncio.sleep(1)

        app = FastAPI()
        app.include_router(re_module.router)
        # Phase 2 WS5 (G1): the route resolves the session status,
        # not just the raw id.
        with patch.object(re_module, "_resolve_session_status",
                          return_value=("raw-session-id", "ok")), \
             patch.object(re_module, "_check_rate_limit", return_value=None), \
             patch.object(re_module, "process_chat_message", new=_slow):
            resp = TestClient(app).post(
                "/api/v1/real-estate/chat",
                json={"message": "hello", "session_id": "x"})
        assert resp.status_code == 504
        assert resp.json()["error"]["code"] == "UPSTREAM_TIMEOUT"

    def test_rag_route_returns_504_on_timeout(self, monkeypatch):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from routes.v1 import rag as rag_module

        monkeypatch.setattr(rag_module, "_RAG_TIMEOUT_SECONDS", 0.05)

        def _slow(question):
            time.sleep(1)
            return "too late"

        app = FastAPI()
        app.include_router(rag_module.router)
        with patch.object(rag_module, "_run_rag", new=_slow):
            resp = TestClient(app).post(
                "/api/v1/rag/chat", json={"question": "What is your returns policy?"})
        assert resp.status_code == 504
        assert resp.json()["error"]["code"] == "UPSTREAM_TIMEOUT"


# --- BE-03: bad casts return tool errors, never a 500 -------------------------


class TestBadArgumentsAreToolErrors:
    def test_bedrooms_two_returns_tool_error(self):
        from services.supabase_service import _norm_kpis, execute_tool_rpc
        out = _norm_kpis({"p_bedrooms": "two"})
        assert out["status"] == "error" and "p_bedrooms" in out["message"]
        result = run(execute_tool_rpc(
            "search_properties", {"p_market": "Abuja", "p_bedrooms": "two"}))
        assert result["status"] == "error"
        assert "p_bedrooms" in result["message"]

    def test_bad_numeric_args_return_tool_errors(self):
        from services.supabase_service import (
            _norm_nearby_properties,
            _norm_rate_anomaly_report,
            _norm_spike_alerts,
        )
        assert _norm_spike_alerts({"threshold_param": "high"})["status"] == "error"
        assert _norm_rate_anomaly_report(
            {"p_deviation_threshold": "wide"})["status"] == "error"
        assert _norm_nearby_properties(
            {"p_latitude": "abc", "p_longitude": 7.4})["status"] == "error"
        assert _norm_nearby_properties(
            {"p_latitude": 9.0, "p_longitude": 7.4,
             "p_radius_km": "far"})["status"] == "error"

    def test_tool_dispatch_never_raises(self):
        from services.tool_executor import execute_tool_by_name
        with patch("services.tool_executor.execute_tool_rpc",
                   new=AsyncMock(side_effect=RuntimeError("rpc down"))):
            result = run(execute_tool_by_name(
                "get_market_snapshot",
                {"p_market": "Lagos", "p_start_date": "2026-12-17",
                 "p_end_date": "2026-12-24"}))
        assert result["status"] == "error"


# --- BE-07: prompts, schemas and normalisers agree ----------------------------


class TestSchemaAgreement:
    def test_every_prompt_report_name_is_a_registered_tool(self):
        from services.alert_tool_schema import CREATE_ALERT_SUBSCRIPTION_TOOL
        from services.prompts import _PROMPT_REPORTS
        from services.tool_schemas import REAL_ESTATE_TOOLS, SUGGEST_ACTIONS_TOOL
        registered = {t["function"]["name"] for t in REAL_ESTATE_TOOLS}
        registered.add(SUGGEST_ACTIONS_TOOL["function"]["name"])
        registered.add(CREATE_ALERT_SUBSCRIPTION_TOOL["function"]["name"])
        registered.update({"generate_contact_buttons", "geocode_address"})
        names = set(re.findall(r"`([a-z_]+)`", _PROMPT_REPORTS))
        assert names, "no tool names found in _PROMPT_REPORTS"
        assert "get_dashboard_kpis" not in _PROMPT_REPORTS
        missing = names - registered
        assert not missing, f"prompt names with no tool schema: {missing}"

    def test_snapshot_requires_both_dates(self):
        from services.supabase_service import _norm_market_snapshot
        from services.tool_schemas import REAL_ESTATE_TOOLS
        assert _norm_market_snapshot({"p_market": "Lagos"})["status"] == "error"
        schema = next(t for t in REAL_ESTATE_TOOLS
                      if t["function"]["name"] == "get_market_snapshot")
        assert set(schema["function"]["parameters"]["required"]) == {
            "p_market", "p_start_date", "p_end_date"}

    def test_compare_properties_caps_at_five(self):
        from services.supabase_service import _norm_compare_properties
        ids = [f"prop-{i}" for i in range(8)]
        out = _norm_compare_properties({"p_property_ids": ids})
        assert len(out["p_property_ids"]) == 5
        assert _norm_compare_properties(
            {"p_property_ids": ["only-one"]})["status"] == "error"

    def test_property_rate_changes_needs_a_property(self):
        from services.supabase_service import _norm_property_rate_changes
        out = _norm_property_rate_changes({"p_market": "Lagos"})
        assert out["status"] == "error"
        assert "property" in out["message"].lower()
        ok = _norm_property_rate_changes(
            {"property_search": "The 81 Apartments 2-F1"})
        assert ok["property_search"] == "The 81 Apartments 2-F1"


# --- BE-10: compressor recognises the live shapes ------------------------------


def _spike_rows(n):
    return [{"property_name": f"Flat {i}", "market": "Lagos",
             "nightly_rate": 100 + i, "trailing_avg_rate": 90.0,
             "pct_above_trailing_avg": 30.0 + i} for i in range(n)]


class TestCompressorLiveShapes:
    def test_spike_shape_truncates_and_names_the_cut(self):
        from services.tool_compressor import compress_tool_output
        payload = {"status": "success", "total_matching_count": 40,
                   "returned_count": 40, "items": _spike_rows(40)}
        out = compress_tool_output("get_spike_alerts", payload)
        assert "Truncated to 30 of 40 rows (10 cut)" in out
        body_lines = [ln for ln in out.splitlines() if ln.startswith("Flat ")]
        assert len(body_lines) == 30

    def test_examples_envelope_is_recognised(self):
        from services.tool_compressor import compress_tool_output
        payload = {"status": "success", "total_change_events": 35,
                   "examples": [
                       {"property_name": f"Flat {i}", "from_rate": 50,
                        "to_rate": 80, "pct_change": 60.0} for i in range(35)]}
        out = compress_tool_output("get_market_rate_changes", payload)
        assert "Truncated to 30 of 35 rows (5 cut)" in out
        assert "Tool 'get_market_rate_changes' result:" not in out


# --- TST-01: session isolation, rate limiting, evaluator, email, RAG -----------


class _FakeResponse:
    def __init__(self, data):
        self.data = data


class _FakeQuery:
    """Chained query builder over one in-memory table."""

    def __init__(self, store, table, kind, payload=None):
        self._store = store
        self._table = table
        self._kind = kind
        self._payload = payload
        self._filters = []

    def eq(self, column, value):
        self._filters.append((column, value))
        return self

    def _match(self, row):
        return all(row.get(c) == v for c, v in self._filters)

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
            for r in removed:
                del rows[r["id"]]
            return _FakeResponse(removed)
        raise AssertionError(self._kind)


class _FakeTable:
    def __init__(self, store, table):
        self._store = store
        self._table = table

    def select(self, _cols="*"):
        return _FakeQuery(self._store, self._table, "select")

    def insert(self, payload):
        return _FakeQuery(self._store, self._table, "insert", payload)

    def update(self, payload):
        return _FakeQuery(self._store, self._table, "update", payload)

    def delete(self):
        return _FakeQuery(self._store, self._table, "delete")


class _FakeSupabase:
    def __init__(self, store):
        self._store = store

    def table(self, name):
        return _FakeTable(self._store, name)


class TestSessionIsolation:
    def test_two_sessions_keep_separate_histories(self):
        store = {}
        with patch("services.session.supabase_admin", _FakeSupabase(store)):
            from services.session import append_message, get_history
            append_message("session-a", {"role": "user", "content": "hello from A"})
            append_message("session-b", {"role": "user", "content": "hello from B"})
            append_message("session-a", {"role": "user", "content": "second from A"})
            assert get_history("session-a") == [
                {"role": "user", "content": "hello from A"},
                {"role": "user", "content": "second from A"},
            ]
            assert get_history("session-b") == [
                {"role": "user", "content": "hello from B"}]
            assert get_history("session-unknown") == []


class TestRateLimiting:
    def test_minute_limit_blocks_the_third_call(self):
        from services.rate_limiter import SessionRateLimiter
        limiter = SessionRateLimiter(requests_per_minute=2, max_daily=50)
        limiter.check_rate_limit("s1")
        limiter.check_rate_limit("s1")
        with pytest.raises(HTTPException) as exc_info:
            limiter.check_rate_limit("s1")
        assert exc_info.value.status_code == 429

    def test_daily_limit_blocks_after_the_cap(self):
        from services.rate_limiter import SessionRateLimiter
        limiter = SessionRateLimiter(requests_per_minute=100, max_daily=2)
        limiter.check_rate_limit("s2")
        limiter.check_rate_limit("s2")
        with pytest.raises(HTTPException) as exc_info:
            limiter.check_rate_limit("s2")
        assert exc_info.value.status_code == 429


def _evaluate(fn_name, criteria, rpc_result):
    from workers import alert_evaluator as ev
    with patch.object(ev, "execute_tool_rpc",
                      new=AsyncMock(return_value=rpc_result)):
        return run(getattr(ev, fn_name)(criteria))


class TestEvaluatorLiveJson:
    def test_spike_lagos_fires(self):
        met, body, value = _evaluate(
            "_evaluate_spike", {"market": "Lagos", "threshold_pct": 25}, SPIKES_LAGOS)
        assert met and "Upscale VI Flat" in body and value == 64.24

    def test_rate_change_fires_with_live_keys(self):
        met, body, value = _evaluate(
            "_evaluate_rate_change", {"market": "Lagos", "direction": "up"}, RATE_CHANGES)
        assert met and "The 81 Apartments 2-F1" in body and value == 49.52


class _FakeAlertClient:
    """Records alert_subscriptions updates made by the evaluator."""

    def __init__(self):
        self.updates = []

    def table(self, _name):
        return self

    def update(self, fields):
        self._pending = fields
        return self

    def eq(self, _col, _val):
        self.updates.append(self._pending)
        return self

    def execute(self):
        return SimpleNamespace(data=[])


class TestEmailFailureMarking:
    def test_email_failure_leaves_last_fired_at_unchanged(self):
        from workers.alert_evaluator import _evaluate_subscription
        sub = {"id": "sub-1", "email": "a@example.com", "criteria_type": "spike",
               "criteria": {"market": "Lagos", "threshold_pct": 25},
               "unsubscribe_token": "tok", "last_fired_at": None,
               "last_fired_value": None}
        client = _FakeAlertClient()
        with patch("workers.alert_evaluator.execute_tool_rpc",
                   new=AsyncMock(return_value=SPIKES_LAGOS)), \
             patch("workers.alert_evaluator.send_alert_email",
                   new=AsyncMock(return_value=False)), \
             patch("workers.alert_evaluator._get_service_client",
                   return_value=client):
            fired = run(_evaluate_subscription(sub))
        assert fired is False
        assert client.updates, "expected an update recording last_checked_at"
        assert all("last_fired_at" not in u for u in client.updates)
        assert any("last_checked_at" in u for u in client.updates)


class TestRagRouteDown:
    def test_rag_route_returns_503_when_embedding_down(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from routes.v1 import rag as rag_module

        rag_module._kb_embeddings = None
        app = FastAPI()
        app.include_router(rag_module.router)
        with patch.object(rag_module, "embed_texts",
                          side_effect=RuntimeError("embedding down")):
            resp = TestClient(app).post(
                "/api/v1/rag/chat", json={"question": "What is your returns policy?"})
        assert resp.status_code == 503
        assert resp.json()["error"]["code"] == "EMBEDDING_SERVICE_UNAVAILABLE"
