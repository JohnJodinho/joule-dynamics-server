"""Phase 5 alert tests against the live RPC shapes proved on 24 Dec 2026.

Fixtures copy the exact keys and sample values recorded in
hidden_files/live-db/ (r4 to r12) in the goal workspace. All calls mocked.
"""

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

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
RECENTLY_CHANGED = {
    "status": "success", "period_days": 7, "newly_added_count": 0,
    "newly_added": [], "untracked_count": 10,
    "untracked_or_removed": [
        {"property_name": "Property 5094007", "market": "NYC/NJ Metro",
         "platform": "vrbo", "is_active": False},
        {"property_name": "Budget 1BR for 2 Guests in Pavonia", "market": "NYC/NJ Metro",
         "platform": "vrbo", "is_active": False},
    ],
}
VOLATILE = {
    "status": "success", "market_filter": "Lagos", "period_days": 14,
    "total_matching_count": 4, "returned_count": 4, "rank_position": "top",
    "items": [
        {"property_name": "Nirvana apartments", "market": "Lagos", "rate_stddev": 26.87,
         "spike_count": 0, "avg_rate": 136, "min_rate": 117, "max_rate": 155,
         "observation_count": 2},
        {"property_name": "MBJ Lofts 2 Bedroom By Rinovato", "market": "Lagos",
         "rate_stddev": 11.55, "spike_count": 0, "avg_rate": 135, "min_rate": 125,
         "max_rate": 145, "observation_count": 4},
    ],
}
TREND = {
    "status": "success", "market": "Lagos", "platform": None,
    "properties_analyzed": 20, "period_days": 14, "early_period_avg": 105.35,
    "recent_period_avg": 152.5, "pct_change": 44.76, "trend_direction": "UP",
}
SNAPSHOT = {
    "status": "success", "market": "Lagos", "active_properties": 20,
    "total_tracked": 20, "available_count": 0, "unavailable_count": 20,
    "availability_rate_pct": 0, "avg_nightly_rate": 152.5,
    "min_nightly_rate": 83, "max_nightly_rate": 222, "volatility_events": 2,
}
AVERAGES = {
    "status": "success", "market": "Lagos", "active_properties_with_rates": 19,
    "avg_nightly_rate": 126.18, "avg_trailing_7d_rate": 118.26,
    "min_nightly_rate": 70, "max_nightly_rate": 237,
}


def run(coro):
    return asyncio.run(coro)


def evaluate(fn_name, criteria, rpc_result):
    from workers import alert_evaluator as ev
    with patch.object(ev, "execute_tool_rpc", new=AsyncMock(return_value=rpc_result)):
        return run(getattr(ev, fn_name)(criteria))


class TestEvaluatorsLiveShapes:
    def test_spike_lagos_fires(self):
        met, body, value = evaluate("_evaluate_spike", {"market": "Lagos", "threshold_pct": 25}, SPIKES_LAGOS)
        assert met and "Upscale VI Flat" in body and "64.24" in body
        assert value == 64.24

    def test_rate_change_fires_with_live_keys(self):
        met, body, value = evaluate("_evaluate_rate_change", {"market": "Lagos", "direction": "up"}, RATE_CHANGES)
        assert met and "The 81 Apartments 2-F1" in body and "67.68" in body
        assert value == 49.52

    def test_rate_change_direction_gate(self):
        met, _body, _value = evaluate("_evaluate_rate_change", {"market": "Lagos", "direction": "down"}, RATE_CHANGES)
        assert not met

    def test_new_listing_empty_live_shape_does_not_fire(self):
        met, _body, _value = evaluate("_evaluate_new_listing", {"market": "Lagos"}, RECENTLY_CHANGED)
        assert not met

    def test_new_listing_fires_when_added_present(self):
        payload = dict(RECENTLY_CHANGED, newly_added=[
            {"property_name": "New Lagos Flat", "market": "Lagos", "is_active": True}])
        met, body, value = evaluate("_evaluate_new_listing", {"market": "Lagos"}, payload)
        assert met and "New Lagos Flat" in body and value == ["New Lagos Flat"]

    def test_tracking_removed_fires(self):
        met, body, value = evaluate("_evaluate_tracking_removed", {"market": "NYC/NJ Metro"}, RECENTLY_CHANGED)
        assert met and "Property 5094007" in body and len(value) == 2

    def test_volatility_fires(self):
        met, body, value = evaluate("_evaluate_volatility", {"market": "Lagos", "top_n": 5}, VOLATILE)
        assert met and "Nirvana apartments" in body and "26.87" in body
        assert value == 26.87

    def test_trend_rising_fires_falling_does_not(self):
        met, body, value = evaluate("_evaluate_trend_reversal", {"market": "Lagos", "watch_for": "rising"}, TREND)
        assert met and "44.76" in body and value == 44.76
        met, _b, _v = evaluate("_evaluate_trend_reversal", {"market": "Lagos", "watch_for": "falling"}, TREND)
        assert not met

    def test_trend_fewer_than_seven_properties_does_not_fire(self):
        payload = dict(TREND, properties_analyzed=6)
        met, _b, _v = evaluate("_evaluate_trend_reversal", {"market": "Lagos", "watch_for": "rising"}, payload)
        assert not met

    def test_price_availability_anomaly_shapes_still_work(self):
        snap = {"status": "success", "property_name": "Flat A", "current_rate": 80,
                "is_available": True}
        met, _b, value = evaluate("_evaluate_price_threshold",
                                  {"property_search": "Flat A", "operator": "below", "value": 100}, snap)
        assert met and value == 80.0
        met, _b, value = evaluate("_evaluate_availability",
                                  {"property_search": "Flat A", "watch_for": "available"}, snap)
        assert met and value == 1
        anomaly = {"status": "success", "property_name": "Flat A", "anomaly_count": 1}
        met, _b, value = evaluate("_evaluate_anomaly",
                                  {"property_search": "Flat A", "deviation_threshold": 25}, anomaly)
        assert met and value == 1

    def test_unwrap_helper(self):
        from workers.alert_evaluator import unwrap_rpc_result
        rows, summary = unwrap_rpc_result(SPIKES_LAGOS, "items")
        assert len(rows) == 2 and summary["total_matching_count"] == 2
        rows, summary = unwrap_rpc_result(TREND)
        assert rows == [] and summary["pct_change"] == 44.76


class TestChangeGuard:
    def test_same_value_no_change(self):
        from workers.alert_evaluator import _has_changed
        assert not _has_changed(64.24, 64.24, {"threshold_pct": 25})

    def test_move_within_threshold_no_change_beyond_fires(self):
        from workers.alert_evaluator import _has_changed
        assert not _has_changed(80.0, 64.24, {"threshold_pct": 25})
        assert _has_changed(95.0, 64.24, {"threshold_pct": 25})

    def test_no_stored_value_and_list_change(self):
        from workers.alert_evaluator import _has_changed
        assert _has_changed(10, None, {})
        assert not _has_changed(["A"], ["A"], {})
        assert _has_changed(["A", "B"], ["A"], {})


class FakeTable:
    def __init__(self, client):
        self.client = client

    def select(self, *_a, **_k):
        return self

    def eq(self, *_a, **_k):
        return self

    def in_(self, *_a, **_k):
        return self

    def lt(self, *_a, **_k):
        return self

    def insert(self, row):
        self.client.inserted.append(row)
        return self

    def update(self, fields):
        self.client.updates.append(fields)
        return self

    def delete(self):
        self.client.deleted += 1
        return self

    def execute(self):
        result = MagicMock()
        result.data = self.client.rows
        result.count = self.client.count
        return result


class FakeClient:
    def __init__(self, rows=None, count=0):
        self.rows = rows or []
        self.count = count
        self.inserted = []
        self.updates = []
        self.deleted = 0

    def table(self, _name):
        return FakeTable(self)


def make_sub(**overrides):
    sub = {
        "id": "sub-1", "email": "user@example.com", "criteria_type": "spike",
        "criteria": {"market": "Lagos", "threshold_pct": 25},
        "unsubscribe_token": "unsub", "last_fired_at": None,
        "last_fired_value": None, "needs_attention": False,
    }
    sub.update(overrides)
    return sub


class TestEvaluateSubscription:
    def _run_sub(self, sub, send_result):
        from workers import alert_evaluator as ev
        client = FakeClient()
        with patch.object(ev, "execute_tool_rpc", new=AsyncMock(return_value=SPIKES_LAGOS)), \
                patch.object(ev, "send_alert_email", new=AsyncMock(return_value=send_result)), \
                patch.object(ev, "_get_service_client", return_value=client):
            fired = run(ev._evaluate_subscription(sub))
        return fired, client

    def test_success_updates_last_fired_and_value(self):
        fired, client = self._run_sub(make_sub(), True)
        assert fired
        assert client.updates[-1]["last_fired_value"] == 64.24
        assert "last_fired_at" in client.updates[-1]

    def test_mail_failure_leaves_last_fired_unchanged(self):
        fired, client = self._run_sub(make_sub(), False)
        assert not fired
        assert all("last_fired_at" not in u for u in client.updates)
        assert all("last_fired_value" not in u for u in client.updates)

    def test_same_data_second_run_no_change(self):
        sub = make_sub(last_fired_value=64.24)
        fired, client = self._run_sub(sub, True)
        assert not fired
        assert client.updates == []

    def test_changed_value_fires_again(self):
        sub = make_sub(last_fired_value=10.0)
        fired, _client = self._run_sub(sub, True)
        assert fired

    def test_unknown_criteria_marks_needs_attention(self):
        from workers import alert_evaluator as ev
        client = FakeClient()
        with patch.object(ev, "_get_service_client", return_value=client):
            fired = run(ev._evaluate_subscription(make_sub(criteria_type="bogus")))
        assert not fired
        assert client.updates == [{"needs_attention": True}]


class TestDigest:
    def test_compile_from_live_shapes(self):
        from workers import digest_sender as ds
        spikes = {"status": "success", "total_matching_count": 25, "items": [
            {"property_name": f"Spike Property {i}", "pct_above_trailing_avg": 30 + i,
             "nightly_rate": 100 + i} for i in range(25)]}
        results = {"get_market_snapshot": SNAPSHOT, "get_market_averages": AVERAGES,
                   "get_spike_alerts": spikes}

        async def fake_rpc(name, _args):
            return results[name]

        with patch.object(ds, "execute_tool_rpc", side_effect=fake_rpc):
            body = run(ds._compile_market_digest("Lagos"))
        assert "?" not in body
        assert "Active Properties: 20" in body
        assert "152.5" in body and "126.18" in body and "118.26" in body
        assert "Spike Property 0" in body and "Spike Property 24" in body

    def _digest_sub(self, hour):
        return {"id": "d1", "email": "user@example.com",
                "criteria": {"market": "Lagos", "frequency": "daily"},
                "unsubscribe_token": "unsub", "last_fired_at": None,
                "digest_hour": hour}

    def test_sends_only_at_chosen_hour(self):
        from workers import digest_sender as ds
        now = datetime(2026, 12, 27, 7, 5, tzinfo=timezone.utc)
        for hour, expected in ((7, 1), (8, 0)):
            client = FakeClient(rows=[self._digest_sub(hour)])
            with patch.object(ds, "_get_service_client", return_value=client), \
                    patch.object(ds, "_compile_market_digest", new=AsyncMock(return_value="<p>x</p>")), \
                    patch.object(ds, "send_alert_email", new=AsyncMock(return_value=True)):
                result = run(ds.send_pending_digests(now=now))
            assert result["sent"] == expected

    def test_digest_mail_failure_leaves_last_fired_unchanged(self):
        from workers import digest_sender as ds
        now = datetime(2026, 12, 27, 7, 5, tzinfo=timezone.utc)
        client = FakeClient(rows=[self._digest_sub(7)])
        with patch.object(ds, "_get_service_client", return_value=client), \
                patch.object(ds, "_compile_market_digest", new=AsyncMock(return_value="<p>x</p>")), \
                patch.object(ds, "send_alert_email", new=AsyncMock(return_value=False)):
            result = run(ds.send_pending_digests(now=now))
        assert result["sent"] == 0
        assert all("last_fired_at" not in u for u in client.updates)


class TestAlertService:
    def _create(self, client, send_result=True, count=0, **kwargs):
        from services import alert_service as svc
        args = {"email": "user@example.com", "criteria_type": "spike",
                "criteria": {"market": "Lagos"}, "raw_text": "alert me"}
        args.update(kwargs)
        with patch.object(svc, "_service_client", client), \
                patch.object(svc, "_count_active_subscriptions",
                             new=AsyncMock(return_value=count)), \
                patch.object(svc, "send_confirmation_email",
                             new=AsyncMock(return_value=send_result)):
            return run(svc.create_pending_subscription(**args))

    def test_bad_email_and_bad_type_create_no_row(self):
        client = FakeClient()
        result = self._create(client, email="not-an-email")
        assert result["status_code"] == 400 and client.inserted == []
        result = self._create(client, criteria_type="bogus")
        assert result["status_code"] == 400 and client.inserted == []

    def test_digest_requires_and_stores_chosen_hour_in_column(self):
        client = FakeClient()
        result = self._create(client, criteria_type="digest",
                              criteria={"market": "Lagos", "frequency": "daily"})
        assert result["status_code"] == 400 and client.inserted == []
        result = self._create(client, criteria_type="digest",
                              criteria={"market": "Lagos", "frequency": "daily",
                                        "digest_hour": 8})
        assert result["status"] == "pending"
        # Phase 2 WS5 (G3, Q4): the hour is asked in WAT and stored
        # in UTC, so 8am WAT lands as hour 7.
        assert client.inserted[0]["digest_hour"] == 7
        assert "digest_hour" not in client.inserted[0]["criteria"]

    def test_mail_failure_is_error_not_false_success(self):
        client = FakeClient()
        result = self._create(client, send_result=False)
        assert result["status"] == "error"
        assert "could not be sent" in result["message"]
        assert len(client.inserted) == 1
        assert client.inserted[0]["status"] == "pending"

    def test_count_failure_fails_closed(self):
        from services import alert_service as svc
        client = FakeClient()
        with patch.object(svc, "_service_client", client), \
                patch.object(svc, "_count_active_subscriptions",
                             new=AsyncMock(side_effect=RuntimeError("db down"))):
            result = run(svc.create_pending_subscription(
                "user@example.com", "spike", {"market": "Lagos"}, "alert me"))
        assert result["status"] == "error" and client.inserted == []

    def _confirm(self, created_at):
        from services import alert_service as svc
        row = {"id": "s1", "email": "user@example.com", "criteria_type": "spike",
               "criteria": {"market": "Lagos"}, "unsubscribe_token": "unsub",
               "status": "pending", "created_at": created_at}
        client = FakeClient(rows=[row])
        with patch.object(svc, "_service_client", client), \
                patch.object(svc, "send_subscription_active_email",
                             new=AsyncMock(return_value=True)):
            result = run(svc.confirm_subscription("token"))
        return result, client

    def test_confirm_expired_row_kept_for_resend(self):
        # Phase 2 WS1 1.3: an expired row is kept, not deleted, so the
        # expired page can offer a one-tap resend that refreshes it.
        # The cleanup worker still removes stale pending rows.
        old = (datetime.now(timezone.utc) - timedelta(hours=49)).isoformat()
        result, client = self._confirm(old)
        assert result["status"] == "expired" and client.deleted == 0
        assert "expired" in result["message"]

    def test_confirm_fresh_row_activates(self):
        fresh = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
        result, client = self._confirm(fresh)
        assert result["status"] == "active" and client.deleted == 0


class TestPhase5Artifacts:
    def test_migration_columns_and_grant(self):
        sql = (Path(__file__).parent.parent / "misc" / "phase5_alerts.sql").read_text()
        for column in ("digest_hour", "last_fired_value", "needs_attention"):
            assert column in sql
        assert "GRANT SELECT, INSERT, UPDATE, DELETE ON public.alert_subscriptions TO service_role" in sql

    def test_scheduler_workflow(self):
        workflow = (Path(__file__).parent.parent / ".github" / "workflows"
                    / "alert-scheduler.yml").read_text()
        assert '"0 * * * *"' in workflow
        assert '"15 3 * * *"' in workflow
        for endpoint in ("evaluate-alerts", "send-digests", "cleanup-alerts"):
            assert endpoint in workflow
        assert "X-Internal-Key" in workflow
