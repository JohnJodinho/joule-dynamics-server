"""Phase 4 issuance limit fix: caller IP comes from forwarded headers.

Live, the issuance rate limit never bit (22 of 22 issuances returned
200) because the limit keyed on request.client.host, the direct peer IP
as seen behind Render's proxy, which varies from call to call. The fix
derives the IP from CF-Connecting-IP, then the leftmost X-Forwarded-For
entry, then the direct peer IP. These tests use a minimal fake database
that only accepts the insert issuance performs. No live writes happen.
"""

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import config
from services.rate_limiter import SessionRateLimiter, get_client_ip

TEST_SECRET = "test-signing-secret-for-issuance-limit"


class _FakeClient:
    """Stand in for request.client."""

    def __init__(self, host):
        self.host = host


class _FakeRequest:
    """Stand in for a Starlette request, headers and client only."""

    def __init__(self, headers=None, host="testclient"):
        self.headers = headers or {}
        self.client = _FakeClient(host) if host is not None else None


class _InsertOnlyQuery:
    def execute(self):
        return SimpleNamespace(data=[])


class _InsertOnlyTable:
    def insert(self, payload):
        return _InsertOnlyQuery()


class _InsertOnlyDB:
    def table(self, name):
        return _InsertOnlyTable()


@pytest.fixture
def api_client(monkeypatch):
    """Test client for the real estate router only, fresh rate limiter."""
    import routes.v1.real_estate as real_estate
    import services.session as session

    monkeypatch.setattr(session, "supabase_admin", _InsertOnlyDB())
    monkeypatch.setattr(config, "SESSION_SIGNING_KEY", TEST_SECRET)
    monkeypatch.setattr(real_estate, "limiter", SessionRateLimiter())
    app = FastAPI()
    app.include_router(real_estate.router)
    return TestClient(app)


def test_cf_connecting_ip_wins_over_xff():
    """CF-Connecting-IP is used even when X-Forwarded-For differs."""
    req = _FakeRequest(
        headers={
            "cf-connecting-ip": "203.0.113.9",
            "x-forwarded-for": "198.51.100.4, 192.0.2.1",
        }
    )
    assert get_client_ip(req) == "203.0.113.9"


def test_xff_leftmost_entry_only():
    """Only the leftmost X-Forwarded-For entry is used, stripped."""
    req = _FakeRequest(headers={"x-forwarded-for": "203.0.113.9, 198.51.100.4"})
    assert get_client_ip(req) == "203.0.113.9"
    req = _FakeRequest(headers={"x-forwarded-for": "  203.0.113.9  "})
    assert get_client_ip(req) == "203.0.113.9"


def test_empty_forwarded_headers_fall_through():
    """Blank header values are ignored and the next source is used."""
    req = _FakeRequest(
        headers={"cf-connecting-ip": "   ", "x-forwarded-for": "203.0.113.9"}
    )
    assert get_client_ip(req) == "203.0.113.9"
    req = _FakeRequest(headers={"x-forwarded-for": " , "})
    assert get_client_ip(req) == "testclient"


def test_no_forwarded_header_falls_back_to_peer_ip():
    """Without forwarded headers the direct peer IP is the key."""
    req = _FakeRequest(headers={})
    assert get_client_ip(req) == "testclient"


def test_no_client_returns_unknown():
    """With no forwarded header and no client, the key is unknown."""
    req = _FakeRequest(headers={}, host=None)
    assert get_client_ip(req) == "unknown"


def test_issuance_limit_keys_on_forwarded_ip(api_client):
    """Ten issuances from one forwarded IP pass, the eleventh is 429."""
    headers = {"cf-connecting-ip": "203.0.113.9"}
    for _ in range(10):
        res = api_client.post("/api/v1/real-estate/session", headers=headers)
        assert res.status_code == 200
    res = api_client.post("/api/v1/real-estate/session", headers=headers)
    assert res.status_code == 429


def test_issuance_limit_is_per_forwarded_ip(api_client):
    """Two forwarded IPs do not share one issuance bucket."""
    for i in range(11):
        ip = "203.0.113.9" if i % 2 == 0 else "198.51.100.4"
        res = api_client.post(
            "/api/v1/real-estate/session", headers={"cf-connecting-ip": ip}
        )
        assert res.status_code == 200


def test_issuance_limit_uses_xff_leftmost(api_client):
    """A trailing X-Forwarded-For entry does not change the bucket."""
    headers = {"x-forwarded-for": "203.0.113.9, 198.51.100.4"}
    for _ in range(10):
        res = api_client.post("/api/v1/real-estate/session", headers=headers)
        assert res.status_code == 200
    res = api_client.post(
        "/api/v1/real-estate/session",
        headers={"x-forwarded-for": "203.0.113.9, 10.0.0.1"},
    )
    assert res.status_code == 429
    res = api_client.post(
        "/api/v1/real-estate/session",
        headers={"x-forwarded-for": "198.51.100.7, 203.0.113.9"},
    )
    assert res.status_code == 200
