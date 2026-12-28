"""Stage 2 Phase 12 tests: determinism (BE-06) and one trailing-average
definition for Pulse and the dashboard (DAT-05).

All calls mocked: no LLM, Supabase, embedding service or network calls
happen here. The dummy env values are exported by the test run, not by
this file. DISABLE_DB_LOGGING=1 is set by the test run.
"""

import asyncio
import json
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import numpy as np
import pytest


def run(coro):
    return asyncio.run(coro)


# --- BE-06: seed and top_p pass through groq_call ----------------------------


def _fake_groq_response(content="ok"):
    return SimpleNamespace(
        usage=SimpleNamespace(
            prompt_tokens=10, completion_tokens=5, total_tokens=15),
        choices=[SimpleNamespace(
            message=SimpleNamespace(content=content))],
    )


def test_groq_call_passes_seed_and_top_p(monkeypatch):
    import services.groq_client as gc

    captured = {}
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(
            create=Mock(
                side_effect=lambda **kw: captured.update(kw) or
                _fake_groq_response()))))
    monkeypatch.setattr(gc, "groq_client", fake_client)
    run(gc.groq_call(
        model="openai/gpt-oss-20b",
        messages=[{"role": "user", "content": "hi"}],
        seed=42, top_p=0.9))
    assert captured["seed"] == 42
    assert captured["top_p"] == 0.9
    assert captured["temperature"] == 0.2


def test_groq_call_without_seed_and_top_p_sends_neither(monkeypatch):
    import services.groq_client as gc

    captured = {}
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(
            create=Mock(
                side_effect=lambda **kw: captured.update(kw) or
                _fake_groq_response()))))
    monkeypatch.setattr(gc, "groq_client", fake_client)
    run(gc.groq_call(
        model="openai/gpt-oss-20b",
        messages=[{"role": "user", "content": "hi"}]))
    assert "seed" not in captured
    assert "top_p" not in captured


def test_groq_call_retry_delay_is_deterministic(monkeypatch):
    import services.groq_client as gc

    def _retryable():
        exc = Exception("boom")
        exc.response = SimpleNamespace(status_code=500)
        return exc

    calls = {"n": 0}

    def _create(**kw):
        calls["n"] += 1
        if calls["n"] < 3:
            raise _retryable()
        return _fake_groq_response()

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_create)))
    monkeypatch.setattr(gc, "groq_client", fake_client)
    sleeps = []
    monkeypatch.setattr(
        gc.asyncio, "sleep",
        AsyncMock(side_effect=lambda d: sleeps.append(d)))
    result = run(gc.groq_call(
        model="openai/gpt-oss-20b",
        messages=[{"role": "user", "content": "hi"}],
        max_retries=3, base_delay=1.0))
    assert result.choices[0].message.content == "ok"
    # Fixed exponential backoff, no random jitter.
    assert sleeps == [1.0, 2.0]


# --- BE-06: call sites pass the plan's seed and top_p ------------------------


def test_router_passes_seed_42_top_p_1(monkeypatch):
    import services.query_router as qr

    captured = {}
    response = _fake_groq_response(json.dumps({
        "classification": "PATH_A", "tool_categories": []}))

    async def _fake_call(**kw):
        captured.update(kw)
        return response

    monkeypatch.setattr(qr, "groq_call", _fake_call)
    classification, _ = run(qr.classify_query("How are rates in Lagos?"))
    assert classification == "PATH_A"
    assert captured["seed"] == 42
    assert captured["top_p"] == 1.0
    assert captured["temperature"] == 0.0


def test_action_resolver_passes_seed_42_top_p_1(monkeypatch):
    import services.action_resolver as ar

    captured = {}
    tool_call = SimpleNamespace(
        function=SimpleNamespace(arguments=json.dumps(
            {"actions": ["Compare market averages"]})))
    response = SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(tool_calls=[tool_call]))])

    async def _fake_call(**kw):
        captured.update(kw)
        return response

    monkeypatch.setattr(ar, "groq_call", _fake_call)
    actions = run(ar.resolve_suggested_actions(
        "How are rates in Lagos?",
        "Lagos averages $127.29 across 20 properties."))
    assert actions == ["Compare market averages"]
    assert captured["seed"] == 42
    assert captured["top_p"] == 1.0
    assert captured["temperature"] == 0.0


def test_retrieval_model_passes_seed_42_top_p_09(monkeypatch):
    import services.agent_loop as al

    captured = {}

    async def _fake_call(**kw):
        captured.update(kw)
        return _fake_groq_response()

    monkeypatch.setattr(al, "groq_call", _fake_call)
    msg = run(al._call_retrieval_model(
        [{"role": "user", "content": "hi"}], [], 1, []))
    assert msg.content == "ok"
    assert captured["seed"] == 42
    assert captured["top_p"] == 0.9
    assert captured["temperature"] == 0.2


def test_synthesis_passes_seed_42_top_p_09(monkeypatch):
    import services.agent_loop as al

    captured = {}

    async def _fake_call(**kw):
        captured.update(kw)
        return _fake_groq_response("Lagos averages $127.29.")

    monkeypatch.setattr(al, "groq_call", _fake_call)
    reply = run(al._synthesize_markdown(
        [{"role": "user", "content": "How are rates in Lagos?"}]))
    assert "Lagos" in reply
    assert captured["seed"] == 42
    assert captured["top_p"] == 0.9
    assert captured["temperature"] == 0.2


# --- BE-06: recovery id is a counter, not the clock ---------------------------


def test_recovery_ids_are_sequential_counter(monkeypatch):
    import services.agent_loop as al

    async def _fake_tool(fn, args):
        return {"status": "success"}

    monkeypatch.setattr(al, "execute_tool_by_name", _fake_tool)
    exc = Exception("tool choice is none")
    exc.body = {"error": {
        "code": "tool_use_failed",
        "message": "tool choice is none",
        "failed_generation": json.dumps({
            "name": "get_market_snapshot",
            "arguments": {"p_market": "Lagos",
                          "p_start_date": "2026-12-17",
                          "p_end_date": "2026-12-24"}})}}
    messages, tool_results = [], []
    assert run(al._recover_failed_generation(exc, messages, tool_results))
    first_id = messages[-1]["tool_call_id"]
    assert run(al._recover_failed_generation(exc, messages, tool_results))
    second_id = messages[-1]["tool_call_id"]
    first_n = int(re.match(r"recov_(\d+)$", first_id).group(1))
    second_n = int(re.match(r"recov_(\d+)$", second_id).group(1))
    assert second_n == first_n + 1


# --- BE-06: stable sorts break ties by doc index ------------------------------


def test_rag_retrieve_ties_keep_doc_order(monkeypatch):
    import routes.v1.rag as rag

    kb = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    monkeypatch.setattr(rag, "_get_kb_embeddings", lambda: kb)
    monkeypatch.setattr(
        rag, "embed_texts", lambda *a, **k: [np.array([1.0, 1.0])])
    monkeypatch.setattr(rag, "KB_DOCS", [
        {"id": f"doc {i}", "text": f"text {i}"} for i in range(4)])
    # Every doc scores 1.0, a four-way tie. The old argsort()[::-1]
    # returned them reversed; the stable sort keeps doc index order.
    results = rag._retrieve("question", top_k=3)
    assert [r["title"] for r in results] == ["doc 0", "doc 1", "doc 2"]


def test_tool_rank_ties_keep_candidate_order(monkeypatch):
    import services.tools as tools

    vectors = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    monkeypatch.setattr(
        "services.embedding_service.embed_texts",
        lambda *a, **k: [np.array([1.0, 1.0])])
    ranked = tools._rank_candidate_tools(
        vectors, [0, 1, 2], "question", top_k=2)
    assert ranked == [tools.TOOL_REGISTRY[0]["schema"],
                      tools.TOOL_REGISTRY[1]["schema"]]


def test_rag_ask_groq_passes_seed_42_top_p_09(monkeypatch):
    import routes.v1.rag as rag

    captured = {}
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(
            create=Mock(
                side_effect=lambda **kw: captured.update(kw) or
                SimpleNamespace(choices=[SimpleNamespace(
                    message=SimpleNamespace(content="answer"))])))))
    monkeypatch.setattr(rag, "_get_groq", lambda: fake_client)
    assert rag._ask_groq("q", "ctx") == "answer"
    assert captured["seed"] == 42
    assert captured["top_p"] == 0.9
    assert captured["temperature"] == 0.2


# --- BE-06: embedding retry delay is deterministic ----------------------------


def test_embedding_retry_delay_is_deterministic(monkeypatch):
    import services.embedding_service as es

    def _resp(status):
        return SimpleNamespace(
            status_code=status, headers={},
            raise_for_status=Mock())

    calls = {"n": 0}

    def _method(url, **kw):
        calls["n"] += 1
        if calls["n"] < 3:
            return _resp(503)
        return _resp(200)

    sleeps = []
    monkeypatch.setattr(es.time, "sleep", lambda d: sleeps.append(d))
    result = es._request(_method, "https://example.invalid/v1/models")
    assert result.status_code == 200
    # Fixed backoff, no random jitter.
    assert sleeps == [0.5, 1.0]


# --- DAT-05: anomaly baseline reads the dashboard view ------------------------


def _repo_root():
    return Path(__file__).resolve().parents[1]


def test_anomaly_baseline_reads_dashboard_view():
    migration = (
        _repo_root() / "misc" / "phase12_dat05_anomaly_baseline.sql"
    ).read_text()
    shipped = (
        _repo_root() / "misc" / "pulse_ai_revamped_rpcs.sql"
    ).read_text()
    # The baseline now comes from the latest v_rate_volatility row.
    assert "FROM public.v_rate_volatility" in migration
    assert "ORDER BY recorded_at DESC" in migration
    # No separate average over raw rate_history rows remains.
    assert "AVG(nightly_rate)" not in migration
    # The shipped RPC file carries the identical new definition.
    assert "SELECT ROUND(trailing_avg_rate::numeric, 2)" in shipped
    assert "INTO v_trailing_avg" in shipped
    start = shipped.index("-- 6. get_rate_anomaly_report")
    end = shipped.index(
        "GRANT EXECUTE ON FUNCTION public.get_rate_anomaly_report")
    assert "AVG(nightly_rate)" not in shipped[start:end]
