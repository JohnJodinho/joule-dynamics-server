"""Stage 2 Phase 14 fix round 1 tests: FE-35 gone listings and FE-37
last seen market averages.

The KPI route names the listings that did not report in the last 24
hours, from the existing tables, so the reporting strip can state the
same total as the KPI card and name the gone listings. The markets
route carries the last seen average from the get_market_averages RPC
Pulse already uses, so a market whose latest rows all carry no rate
still shows a rate on its card. Both degrade gracefully: a failure in
the extra query leaves the route's previous payload intact.
"""

from datetime import datetime, timedelta, timezone

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient


def _now_iso():
    return datetime.now(timezone.utc).isoformat()


class _FakeResponse:
    def __init__(self, data):
        self.data = data


class _FakeQuery:
    def __init__(self, fake, table, rows):
        self._fake = fake
        self._table = table
        self._rows = rows
        self._filters = []
        self._limit = None

    def eq(self, column, value):
        self._filters.append(("eq", column, value))
        return self

    def in_(self, column, values):
        self._filters.append(("in", column, list(values)))
        return self

    def gte(self, column, value):
        self._filters.append(("gte", column, value))
        return self

    def limit(self, n):
        self._limit = n
        return self

    def _match(self, row):
        for op, column, value in self._filters:
            got = row.get(column)
            if op == "eq" and got != value:
                return False
            if op == "in" and got not in value:
                return False
            if op == "gte" and not (str(got or "") >= str(value)):
                return False
        return True

    def execute(self):
        if self._fake.fail_tables and self._table in self._fake.fail_tables:
            raise RuntimeError(f"fake {self._table} failure")
        rows = [r for r in self._rows if self._match(r)]
        if self._limit is not None:
            rows = rows[: self._limit]
        return _FakeResponse(rows)


class _FakeTable:
    def __init__(self, fake, table, rows):
        self._fake = fake
        self._table = table
        self._rows = rows

    def select(self, _columns="*"):
        return _FakeQuery(self._fake, self._table, self._rows)


class _FakeSupabase:
    """Fake service client: table reads plus the two RPCs this fix uses."""

    def __init__(self, tables=None, rpcs=None, fail_tables=None, fail_rpcs=None):
        self._tables = tables or {}
        self._rpcs = rpcs or {}
        self.fail_tables = set(fail_tables or [])
        self.fail_rpcs = set(fail_rpcs or [])

    def table(self, name):
        return _FakeTable(self, name, self._tables.get(name, []))

    def rpc(self, name, params):
        return _FakeRpc(self, name, params)


class _FakeRpc:
    def __init__(self, fake, name, params):
        self._fake = fake
        self._name = name
        self._params = params

    def execute(self):
        if self._name in self._fake.fail_rpcs:
            raise RuntimeError(f"fake {self._name} failure")
        handler = self._fake._rpcs.get(self._name)
        if handler is None:
            raise AssertionError(f"no fake RPC handler for {self._name}")
        return _FakeResponse(handler(self._params))


def _kpi_data():
    return {
        "real_estate": {
            "properties_tracked": 3,
            "total_properties": 4,
            "properties_reporting_7d": 2,
            "rate_changes_7d": 0,
            "spikes_7d": 0,
        }
    }


def _client(fake, monkeypatch):
    import routes.v1.real_estate as real_estate

    monkeypatch.setattr(real_estate, "supabase_admin", fake)
    app = FastAPI()
    app.include_router(real_estate.router)
    return TestClient(app)


def _tables():
    now = _now_iso()
    old = (datetime.now(timezone.utc) - timedelta(days=30)).isoformat()
    return {
        "properties": [
            {"id": "a", "name": "Alpha Flat", "market": "Lagos",
             "platform": "airbnb", "bedrooms": 2, "is_active": True},
            {"id": "b", "name": "Beta Flat", "market": "Lagos",
             "platform": "airbnb", "bedrooms": 1, "is_active": True},
            {"id": "c", "name": "Gamma House", "market": "Abuja",
             "platform": "airbnb", "bedrooms": 3, "is_active": True},
            {"id": "d", "name": "Delta House", "market": "Lagos",
             "platform": "airbnb", "bedrooms": 2, "is_active": False},
        ],
        "rate_history": [
            {"property_id": "a", "created_at": now},
            {"property_id": "c", "created_at": now},
            # B reported 30 days ago only, so it is gone in the last 24h.
            {"property_id": "b", "created_at": old},
        ],
    }


def _rpcs():
    def kpis(_params):
        return _kpi_data()

    def tracked(_params):
        return [
            {"market": "Lagos", "active_properties": 20},
            {"market": "Abuja", "active_properties": 20},
        ]

    def averages(params):
        return {
            "Lagos": {"status": "success", "market": "Lagos",
                      "active_properties_with_rates": 19,
                      "avg_nightly_rate": 127.29},
            "Abuja": {"status": "success", "market": "Abuja",
                      "active_properties_with_rates": 18,
                      "avg_nightly_rate": 73.53},
        }[params["market_param"]]

    return {
        "get_dashboard_kpis": kpis,
        "get_tracked_markets": tracked,
        "get_market_averages": averages,
    }


def test_kpis_attach_gone_listings_for_active_filter(monkeypatch):
    """With is_active=true, the gone list names only the active
    property with no row in the last 24 hours."""
    client = _client(_FakeSupabase(_tables(), _rpcs()), monkeypatch)
    res = client.get("/api/v1/real-estate/dashboard/kpis",
                     params={"is_active": True})
    assert res.status_code == 200
    block = res.json()["real_estate"]
    assert block["properties_tracked"] == 3
    assert block["gone_listings"] == [
        {"id": "b", "name": "Beta Flat", "market": "Lagos"},
    ]


def test_kpis_gone_list_follows_the_same_filters(monkeypatch):
    """A market filter narrows the gone list to that market."""
    client = _client(_FakeSupabase(_tables(), _rpcs()), monkeypatch)
    res = client.get("/api/v1/real-estate/dashboard/kpis",
                     params={"is_active": True, "market": "Abuja"})
    assert res.status_code == 200
    assert res.json()["real_estate"]["gone_listings"] == []


def test_kpis_gone_list_without_active_filter(monkeypatch):
    """With no is_active filter, an inactive property with no recent
    row is gone too."""
    client = _client(_FakeSupabase(_tables(), _rpcs()), monkeypatch)
    res = client.get("/api/v1/real-estate/dashboard/kpis")
    assert res.status_code == 200
    gone = res.json()["real_estate"]["gone_listings"]
    assert [g["id"] for g in gone] == ["b", "d"]


def test_kpis_survive_gone_listings_failure(monkeypatch):
    """If the gone computation fails, the KPI call still returns its
    previous payload with no gone_listings key."""
    fake = _FakeSupabase(_tables(), _rpcs(), fail_tables={"rate_history"})
    client = _client(fake, monkeypatch)
    res = client.get("/api/v1/real-estate/dashboard/kpis",
                     params={"is_active": True})
    assert res.status_code == 200
    block = res.json()["real_estate"]
    assert block["properties_tracked"] == 3
    assert "gone_listings" not in block


def test_markets_attach_last_seen_avg(monkeypatch):
    """Each market carries the last seen average from the
    get_market_averages RPC."""
    client = _client(_FakeSupabase(_tables(), _rpcs()), monkeypatch)
    res = client.get("/api/v1/real-estate/dashboard/markets")
    assert res.status_code == 200
    rows = {r["market"]: r for r in res.json()}
    assert rows["Lagos"]["last_seen_avg"] == 127.29
    assert rows["Lagos"]["priced_properties"] == 19
    assert rows["Abuja"]["last_seen_avg"] == 73.53
    assert rows["Abuja"]["priced_properties"] == 18
    assert rows["Lagos"]["active_properties"] == 20


def test_markets_survive_averages_failure(monkeypatch):
    """If the averages RPC fails, the market list still returns with a
    null last seen average instead of a 503."""
    fake = _FakeSupabase(_tables(), _rpcs(),
                         fail_rpcs={"get_market_averages"})
    client = _client(fake, monkeypatch)
    res = client.get("/api/v1/real-estate/dashboard/markets")
    assert res.status_code == 200
    rows = {r["market"]: r for r in res.json()}
    assert rows["Lagos"]["last_seen_avg"] is None
    assert rows["Lagos"]["priced_properties"] == 0
    assert rows["Lagos"]["active_properties"] == 20
