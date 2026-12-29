"""Stage 2 Phase 8 tests: startup and readiness (BE-04, BE-05, DEP-04, DEP-05).

All calls mocked: no LLM, Supabase, embedding service or network calls
happen here. The dummy env values are exported by the test run (see the
Phase 8 run log), not by this file, so importing main picks them up.
"""

import asyncio
import time
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest

import services.embedding_service as embedding_service


def run(coro):
    return asyncio.run(coro)


def _bge_model_info():
    return {"alias": "bge-base-768-v1",
            "dimensions": 768, "max_input_texts": 4}


# --- BE-05: model info TTL -----------------------------------------------


class TestModelInfoTtl:
    def test_second_call_within_ttl_uses_cache(self, monkeypatch):
        calls = []

        def fake_request(method, url, **kwargs):
            calls.append(url)
            response = Mock()
            response.json.return_value = {"data": [_bge_model_info()]}
            return response

        monkeypatch.setattr(embedding_service,
                            "EMBEDDING_MODEL_API_KEY", "test-key")
        monkeypatch.setattr(embedding_service, "_request", fake_request)
        embedding_service._model_info.cache_clear()
        first = embedding_service._model_info()
        second = embedding_service._model_info()
        assert first is second
        assert len(calls) == 1
        embedding_service._model_info.cache_clear()

    def test_expired_cache_refetches(self, monkeypatch):
        calls = []

        def fake_request(method, url, **kwargs):
            calls.append(url)
            response = Mock()
            response.json.return_value = {"data": [_bge_model_info()]}
            return response

        monkeypatch.setattr(embedding_service,
                            "EMBEDDING_MODEL_API_KEY", "test-key")
        monkeypatch.setattr(embedding_service, "_request", fake_request)
        embedding_service._model_info.cache_clear()
        embedding_service._model_info()
        assert len(calls) == 1
        # Age the cached record past the one hour TTL.
        embedding_service._model_info_cache["fetched_at"] -= 3601
        embedding_service._model_info()
        assert len(calls) == 2
        embedding_service._model_info.cache_clear()

    def test_cache_clear_forces_refetch(self, monkeypatch):
        calls = []

        def fake_request(method, url, **kwargs):
            calls.append(url)
            response = Mock()
            response.json.return_value = {"data": [_bge_model_info()]}
            return response

        monkeypatch.setattr(embedding_service,
                            "EMBEDDING_MODEL_API_KEY", "test-key")
        monkeypatch.setattr(embedding_service, "_request", fake_request)
        embedding_service._model_info.cache_clear()
        embedding_service._model_info()
        embedding_service._model_info.cache_clear()
        embedding_service._model_info()
        assert len(calls) == 2
        embedding_service._model_info.cache_clear()


# --- BE-05: _request timeout ----------------------------------------------


def test_request_defaults_to_be02_timeout():
    seen = {}

    def fake_method(url, **kwargs):
        seen.update(kwargs)
        response = Mock()
        response.status_code = 200
        return response

    embedding_service._request(fake_method, "https://example.invalid/v1/models")
    assert seen.get("timeout") == 30
    assert seen["timeout"] == embedding_service.EMBEDDING_REQUEST_TIMEOUT_SECONDS


def test_request_keeps_explicit_timeout():
    seen = {}

    def fake_method(url, **kwargs):
        seen.update(kwargs)
        response = Mock()
        response.status_code = 200
        return response

    embedding_service._request(
        fake_method, "https://example.invalid/v1/models", timeout=5)
    assert seen.get("timeout") == 5


# --- BE-05: aembed_texts runs off the loop --------------------------------


def test_aembed_texts_does_not_block_loop(monkeypatch):
    def slow_embed(texts, normalize_embeddings=True, input_type=None):
        time.sleep(0.3)
        return np.zeros((len(texts), 768), dtype=np.float32)

    monkeypatch.setattr(embedding_service, "embed_texts", slow_embed)

    async def main():
        ticks = []

        async def ticker():
            for _ in range(6):
                await asyncio.sleep(0.05)
                ticks.append(1)

        first, second, _ = await asyncio.gather(
            embedding_service.aembed_texts(["one"], input_type="query"),
            embedding_service.aembed_texts(["two"], input_type="query"),
            ticker(),
        )
        return first, second, ticks

    first, second, ticks = run(main())
    assert first.shape == (1, 768)
    assert second.shape == (1, 768)
    # The loop kept ticking while both slow embeds ran in threads.
    assert len(ticks) == 6


# --- BE-05: tool discovery runs off the loop ------------------------------


def test_second_chat_turn_rejected_while_first_runs_slow_discovery(monkeypatch):
    # Phase 2 WS6 (John's decision, 29 Dec 2026): this test used to
    # assert both turns finish together. Admission control replaces
    # that: turns run one at a time, and the second concurrent turn
    # is rejected immediately with ChatTurnBusy (429 at the route).
    # What this test still proves, its original point, is that the
    # slow discovery call runs in a thread and does not stall the
    # event loop: the ticker still completes all 6 ticks while the
    # first turn is inside the slow call.
    import services.agent_loop as al
    from services.agent_loop import ChatTurnBusy

    monkeypatch.setattr(al, "get_context_window", lambda *a, **k: [])
    monkeypatch.setattr(
        al, "classify_query",
        AsyncMock(return_value=("PATH_A", [])))

    def slow_resolve(*args):
        time.sleep(0.3)
        return []

    monkeypatch.setattr(al, "_resolve_active_tools", slow_resolve)
    monkeypatch.setattr(
        al, "run_agent_loop", AsyncMock(return_value="Grounded answer."))
    monkeypatch.setattr(al, "append_message", lambda *a: None)
    monkeypatch.setattr(al, "extract_clarification_options", lambda r: [])

    async def main():
        ticks = []

        async def ticker():
            for _ in range(6):
                await asyncio.sleep(0.05)
                ticks.append(1)

        first, second, _ = await asyncio.gather(
            al.process_chat_message("what are rates in Lagos?", "s1", {}),
            al.process_chat_message("what are rates in Abuja?", "s2", {}),
            ticker(),
            return_exceptions=True,
        )
        return first, second, ticks

    first, second, ticks = run(main())
    assert first["reply"] == "Grounded answer."
    # The second turn was rejected immediately instead of queueing
    # behind the slow call.
    assert isinstance(second, ChatTurnBusy)
    assert second.retry_after_seconds >= 1
    # The loop stayed responsive during the slow discovery call.
    assert len(ticks) == 6


def test_resolve_active_tools_stays_sync_for_existing_callers():
    import inspect

    import services.agent_loop as al
    assert not inspect.iscoroutinefunction(al._resolve_active_tools)


# --- BE-04: lifespan survives failing startup work ------------------------


def _quiet_startup(monkeypatch):
    """Stop the lifespan from touching the network in app tests."""
    import unified_ingest
    from services.market_registry import market_registry
    monkeypatch.setattr(unified_ingest, "ensure_ingested", lambda: None)
    monkeypatch.setattr(market_registry, "refresh", lambda: None)


def test_app_starts_when_startup_work_fails(monkeypatch):
    import unified_ingest
    from fastapi.testclient import TestClient
    from services.market_registry import market_registry

    import main
    monkeypatch.setattr(
        unified_ingest, "ensure_ingested",
        Mock(side_effect=RuntimeError("supabase down")))
    monkeypatch.setattr(
        market_registry, "refresh",
        Mock(side_effect=RuntimeError("registry down")))
    with TestClient(main.app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/api/v1/health").status_code == 200


def test_lifespan_runs_ingest_and_registry_refresh(monkeypatch):
    import unified_ingest
    from fastapi.testclient import TestClient
    from services.market_registry import market_registry

    import main
    ingest = Mock()
    refresh = Mock()
    monkeypatch.setattr(unified_ingest, "ensure_ingested", ingest)
    monkeypatch.setattr(market_registry, "refresh", refresh)
    with TestClient(main.app):
        pass
    ingest.assert_called_once_with()
    refresh.assert_called_once_with()


# --- BE-04: /ready ---------------------------------------------------------


def test_ready_200_when_all_checks_ok(monkeypatch):
    from fastapi.testclient import TestClient
    from routes.v1 import health as health_routes

    import main
    _quiet_startup(monkeypatch)
    monkeypatch.setattr(health_routes, "_check_supabase", lambda: None)
    monkeypatch.setattr(health_routes, "_check_groq", lambda: None)
    monkeypatch.setattr(health_routes, "_check_embedding", lambda: None)
    with TestClient(main.app) as client:
        resp = client.get("/api/v1/ready")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ready"
    assert body["checks"] == {
        "supabase": "ok", "groq": "ok", "embedding": "ok"}


def _ready_with_failure(monkeypatch, failing_name):
    from fastapi.testclient import TestClient
    from routes.v1 import health as health_routes

    import main
    _quiet_startup(monkeypatch)
    checks = {
        "supabase": lambda: None,
        "groq": lambda: None,
        "embedding": lambda: None,
    }

    def fail():
        raise RuntimeError(f"{failing_name} down")

    checks[failing_name] = fail
    monkeypatch.setattr(health_routes, "_check_supabase", checks["supabase"])
    monkeypatch.setattr(health_routes, "_check_groq", checks["groq"])
    monkeypatch.setattr(health_routes, "_check_embedding", checks["embedding"])
    with TestClient(main.app) as client:
        return client.get("/api/v1/ready")


def test_ready_503_names_supabase(monkeypatch):
    resp = _ready_with_failure(monkeypatch, "supabase")
    assert resp.status_code == 503
    body = resp.json()
    assert body["status"] == "not_ready"
    assert body["failing"] == ["supabase"]
    assert body["checks"]["supabase"] == "error"
    assert body["checks"]["groq"] == "ok"
    assert body["checks"]["embedding"] == "ok"


def test_ready_503_names_groq(monkeypatch):
    resp = _ready_with_failure(monkeypatch, "groq")
    assert resp.status_code == 503
    assert resp.json()["failing"] == ["groq"]


def test_ready_503_names_embedding(monkeypatch):
    resp = _ready_with_failure(monkeypatch, "embedding")
    assert resp.status_code == 503
    assert resp.json()["failing"] == ["embedding"]


# --- DEP-05: root route ----------------------------------------------------


def test_root_route_and_health_routes(monkeypatch):
    from fastapi.testclient import TestClient

    import main
    _quiet_startup(monkeypatch)
    with TestClient(main.app) as client:
        resp = client.get("/")
        assert resp.status_code == 200
        body = resp.json()
        assert body["service"] == "Joule Dynamics Intelligence API"
        assert body["version"] == "1.0.0"
        assert body["ready"] == "/api/v1/ready"
        assert client.get("/health").status_code == 200
        assert client.get("/api/v1/health").status_code == 200
