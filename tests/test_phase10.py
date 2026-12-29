"""Stage 2 Phase 10 tests: frontend data path (FE-02, FE-08, FE-09, FE-12,
FE-14, DAT-11).

All calls mocked: no LLM, Supabase, embedding service or network calls
happen here. The dummy env values are exported by the test run (see the
Phase 10 run log), not by this file, so importing the routes picks them up.
DISABLE_DB_LOGGING=1 is set by the test run, so setup_logger never
attempts a Supabase write.
"""

import asyncio
import datetime
from types import SimpleNamespace

import pytest

import routes.v1.real_estate as re_routes
import services.agent_loop as al


def run(coro):
    return asyncio.run(coro)


# --- Fake Supabase query builder -------------------------------------------


class _FakeQuery:
    """Chainable stand-in for a supabase-py query builder.

    Every call is recorded on `calls` as (method, args, kwargs) so tests
    can assert which filters, ordering and ranges the route applied.
    """

    def __init__(self, calls, data=None, count=None):
        self.calls = calls
        self._data = list(data or [])
        self._count = count

    def select(self, *args, **kwargs):
        self.calls.append(("select", args, kwargs))
        return self

    def eq(self, col, val):
        self.calls.append(("eq", (col, val), {}))
        return self

    def in_(self, col, vals):
        self.calls.append(("in_", (col, list(vals)), {}))
        return self

    def gte(self, col, val):
        self.calls.append(("gte", (col, val), {}))
        return self

    def lte(self, col, val):
        self.calls.append(("lte", (col, val), {}))
        return self

    def order(self, col, desc=False):
        self.calls.append(("order", (col,), {"desc": desc}))
        return self

    def limit(self, n):
        self.calls.append(("limit", (n,), {}))
        return self

    def range(self, lo, hi):
        self.calls.append(("range", (lo, hi), {}))
        return self

    def execute(self):
        return SimpleNamespace(data=list(self._data), count=self._count)


class _FakeAdmin:
    """Stand-in for supabase_admin with per-table canned results."""

    def __init__(self):
        self.calls = []
        self.tables = {}
        self.rpc_data = []
        self.rpc_calls = []

    def table(self, name):
        data, count = self.tables.get(name, ([], None))
        q = _FakeQuery(self.calls, data=data, count=count)
        self.calls.append(("table", (name,), {}))
        return q

    def rpc(self, name, params):
        self.rpc_calls.append((name, params))
        fake = _FakeQuery(self.calls, data=self.rpc_data)
        return fake


@pytest.fixture
def fake_admin(monkeypatch):
    admin = _FakeAdmin()
    monkeypatch.setattr(re_routes, "supabase_admin", admin)
    return admin


def _call_names(calls, method):
    return [c for c in calls if c[0] == method]


# --- FE-02: paged volatility route ------------------------------------------


def test_paged_route_returns_rows_total_and_page(fake_admin):
    rows = [{"property_id": f"p{i}", "nightly_rate": 100 + i} for i in range(3)]
    fake_admin.tables["v_rate_volatility"] = (rows, 1288)
    res = run(re_routes.get_dashboard_volatility_paged(
        market=None, markets=None, platform=None, bedrooms=None,
        is_active=None, property_ids=None, start_date=None, end_date=None,
        page=2, page_size=500,
    ))
    assert res["rows"] == rows
    assert res["total"] == 1288
    assert res["page"] == 2
    assert res["page_size"] == 500
    assert res["loaded"] == 3
    ranges = _call_names(fake_admin.calls, "range")
    assert ranges == [("range", (500, 999), {})]


def test_paged_route_applies_filters_and_default_7d_window(fake_admin):
    fake_admin.tables["v_rate_volatility"] = ([], 0)
    today = datetime.date.today()
    start = (today - datetime.timedelta(days=7)).isoformat()
    res = run(re_routes.get_dashboard_volatility_paged(
        market="Lagos", markets=None, platform="Airbnb", bedrooms=None,
        is_active=None, property_ids=None, start_date=None, end_date=None,
        page=1, page_size=500,
    ))
    assert res["total"] == 0
    assert ("eq", ("market", "Lagos"), {}) in fake_admin.calls
    assert ("eq", ("platform", "Airbnb"), {}) in fake_admin.calls
    assert ("gte", ("stay_date", start), {}) in fake_admin.calls
    assert ("lte", ("stay_date", today.isoformat()), {}) in fake_admin.calls


def test_paged_route_keeps_explicit_dates(fake_admin):
    fake_admin.tables["v_rate_volatility"] = ([], 0)
    run(re_routes.get_dashboard_volatility_paged(
        market=None, markets=None, platform=None, bedrooms=None,
        is_active=None, property_ids=None,
        start_date="2026-12-01", end_date="2026-12-20",
        page=1, page_size=500,
    ))
    assert ("gte", ("stay_date", "2026-12-01"), {}) in fake_admin.calls
    assert ("lte", ("stay_date", "2026-12-20"), {}) in fake_admin.calls
    today = datetime.date.today().isoformat()
    assert ("lte", ("stay_date", today), {}) not in fake_admin.calls


# --- FE-08: markets route ----------------------------------------------------


def test_markets_route_comes_from_rpc_with_country(fake_admin):
    fake_admin.rpc_data = [
        {"market": "Lagos", "active_properties": 20},
        {"market": "New Market", "active_properties": 3},
    ]
    res = run(re_routes.get_dashboard_markets())
    # FE-37 fix round 1: one get_market_averages call per market, so a
    # market with no priced latest row still carries a last seen rate.
    # The fake returns the tracked-markets list for every RPC, which is
    # not a dict, so the averages fall back to null here.
    assert fake_admin.rpc_calls == [
        ("get_tracked_markets", {}),
        ("get_market_averages", {"market_param": "Lagos"}),
        ("get_market_averages", {"market_param": "New Market"}),
    ]
    assert res[0] == {
        "market": "Lagos", "country": "Nigeria", "active_properties": 20,
        "last_seen_avg": None, "priced_properties": 0,
    }
    assert res[1] == {
        "market": "New Market", "country": "Other", "active_properties": 3,
        "last_seen_avg": None, "priced_properties": 0,
    }


# --- FE-12: single property route --------------------------------------------


def test_property_route_returns_profile_and_latest_rate(fake_admin):
    fake_admin.tables["properties"] = (
        [{"id": "p1", "name": "Test Flat", "market": "Lagos",
          "platform": "Airbnb", "bedrooms": 2, "url": "https://x",
          "latitude": 6.5, "longitude": 3.4, "is_active": True,
          "host_name": "Ada", "avg_rating": 4.8, "review_count": 10}],
        None,
    )
    fake_admin.tables["v_rate_volatility"] = (
        [{"nightly_rate": 120, "recorded_at": "2026-12-28T10:00:00",
          "stay_date": "2026-12-28", "currency": "USD",
          "trailing_avg_rate": 100, "pct_above_trailing_avg": 20.0,
          "is_available": True}],
        None,
    )
    res = run(re_routes.get_dashboard_property("p1"))
    assert res["name"] == "Test Flat"
    assert res["latest_rate"]["nightly_rate"] == 120
    assert ("eq", ("id", "p1"), {}) in fake_admin.calls
    assert ("eq", ("property_id", "p1"), {}) in fake_admin.calls


def test_property_route_404_for_unknown_id(fake_admin):
    fake_admin.tables["properties"] = ([], None)
    res = run(re_routes.get_dashboard_property("missing"))
    assert res.status_code == 404


# --- FE-09 / FE-14: chat request context merge -------------------------------


def test_merge_chat_context_folds_selected_property_and_ids():
    payload = re_routes.ChatRequest(
        message="what is the rate trend for this property",
        selected_property_id="prop-9",
        selected_property_name="Sunset Flat",
        row_count=1288,
        property_ids=["prop-9", "prop-10"],
        context={"market": "Lagos"},
    )
    ctx = re_routes._merge_chat_context(payload)
    assert ctx["market"] == "Lagos"
    assert ctx["selected_property_id"] == "prop-9"
    assert ctx["selected_property_name"] == "Sunset Flat"
    assert ctx["row_count"] == 1288
    assert ctx["property_ids"] == ["prop-9", "prop-10"]


def test_merge_chat_context_without_selection_keeps_context_only():
    payload = re_routes.ChatRequest(
        message="hello", context={"country": "all"},
    )
    ctx = re_routes._merge_chat_context(payload)
    assert ctx == {"country": "all"}


# --- FE-09: agent loop selected property directive ---------------------------


def test_build_chat_messages_adds_selected_property_directive(monkeypatch):
    monkeypatch.setattr(al, "build_system_prompt", lambda *a, **k: "sys")
    monkeypatch.setattr(al.market_registry, "get_markets", lambda: ["Lagos"])
    monkeypatch.setattr(al, "append_message", lambda *a: None)
    monkeypatch.setattr(al, "get_context_window", lambda *a, **k: [])
    ctx = {
        "selected_property_id": "prop-9",
        "selected_property_name": "Sunset Flat",
    }
    messages, sources, _retrieval_failed, _trimmed = run(
        al._build_chat_messages("what is the rate trend", "sess-1", ctx, "PATH_A")
    )
    directive = [m for m in messages if m["role"] == "system"
                 and "Sunset Flat" in m["content"]]
    assert len(directive) == 1
    assert "prop-9" in directive[0]["content"]
    assert "get_property_detail" in directive[0]["content"]
    assert sources == []


def test_build_chat_messages_without_selection_adds_no_directive(monkeypatch):
    monkeypatch.setattr(al, "build_system_prompt", lambda *a, **k: "sys")
    monkeypatch.setattr(al.market_registry, "get_markets", lambda: ["Lagos"])
    monkeypatch.setattr(al, "append_message", lambda *a: None)
    monkeypatch.setattr(al, "get_context_window", lambda *a, **k: [])
    messages, _sources, _retrieval_failed, _trimmed = run(
        al._build_chat_messages("hello", "sess-1", {}, "PATH_A")
    )
    assert len(messages) == 1
    assert messages[0]["content"] == "sys"
