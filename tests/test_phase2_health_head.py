"""Phase 2 follow-on tests: HEAD support on the health endpoints.

Finding, 30 Dec 2026: GET /health answered 200 but HEAD answered 405,
so UptimeRobot's free-plan monitor, which checks with HEAD, reported
the backend down while it was healthy. Cause: FastAPI 0.115.0's
APIRoute sets self.methods from the declared methods only, without
the HEAD auto-add that plain Starlette routes get, so every
@router.get route in this app carried GET alone. The health routes
now declare HEAD explicitly, with the same status and no body.

All calls mocked: no Groq, Supabase, embedding service or network
calls happen here. The dummy env values are exported by the test run,
not by this file. DISABLE_DB_LOGGING=1 is set by the test run, so
setup_logger never attempts a Supabase write.
"""

import os
from unittest.mock import Mock

import pytest

os.environ.setdefault("SUPABASE_URL", "https://dummy.supabase.co")
os.environ.setdefault(
    "SUPABASE_KEY",
    "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6ImR1bW15Iiwicm9sZSI6InNlcnZpY2Vfcm9sZSIsImlhdCI6MTcwMDAwMDAwMCwiZXhwIjoyMDAwMDAwMDAwfQ.dummy-signature")
os.environ.setdefault("SUPABASE_SERVICE_ROLE_KEY", os.environ["SUPABASE_KEY"])
os.environ.setdefault("GROQ_API_KEY", "test-groq-key")
os.environ.setdefault("EMBEDDING_MODEL_API_KEY", "test-embedding-key")
os.environ.setdefault("SESSION_SIGNING_KEY", "test-signing-key")


def _client():
    from fastapi.testclient import TestClient
    from main import app

    return TestClient(app, raise_server_exceptions=False)


def _patch_checks(monkeypatch, failing=None):
    """Make the readiness dependency checks pass, except the named one."""
    import routes.v1.health as health

    for name in ("_check_supabase", "_check_groq", "_check_embedding"):
        if name == failing:
            monkeypatch.setattr(
                health, name, Mock(side_effect=RuntimeError("boom")))
        else:
            monkeypatch.setattr(health, name, Mock(return_value=None))


# --- /health ---------------------------------------------------------------

def test_head_health_returns_200_with_no_body():
    client = _client()
    for path in ("/health", "/api/v1/health"):
        resp = client.head(path)
        assert resp.status_code == 200
        assert resp.content == b""


def test_get_health_unchanged():
    client = _client()
    for path in ("/health", "/api/v1/health"):
        resp = client.get(path)
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok", "version": "v1"}


# --- /api/v1/ready ---------------------------------------------------------

def test_head_ready_matches_get_when_dependencies_ok(monkeypatch):
    _patch_checks(monkeypatch)
    client = _client()
    get_resp = client.get("/api/v1/ready")
    assert get_resp.status_code == 200
    assert get_resp.json() == {
        "status": "ready",
        "checks": {"supabase": "ok", "groq": "ok", "embedding": "ok"},
    }
    head_resp = client.head("/api/v1/ready")
    assert head_resp.status_code == 200
    assert head_resp.content == b""


def test_head_ready_matches_get_when_dependency_fails(monkeypatch):
    _patch_checks(monkeypatch, failing="_check_groq")
    client = _client()
    get_resp = client.get("/api/v1/ready")
    assert get_resp.status_code == 503
    assert get_resp.json()["failing"] == ["groq"]
    head_resp = client.head("/api/v1/ready")
    assert head_resp.status_code == 503
    assert head_resp.content == b""


# --- Route table guard -----------------------------------------------------

def test_health_routes_carry_head_method():
    from main import app

    methods = {}
    for route in app.routes:
        path = getattr(route, "path", None)
        if path in ("/health", "/api/v1/health", "/api/v1/ready"):
            methods.setdefault(path, set()).update(
                getattr(route, "methods", set()) or set())
    for path in ("/health", "/api/v1/health", "/api/v1/ready"):
        assert "GET" in methods[path]
        assert "HEAD" in methods[path], f"{path} carries no HEAD method"
