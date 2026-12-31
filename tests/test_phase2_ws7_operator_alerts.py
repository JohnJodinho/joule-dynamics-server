"""Phase 2 Workstream 7 operator alerting tests (findings section H).

All calls mocked: no Supabase, Resend, Groq or network calls happen
here. The dummy env values are exported by the test run, not by this
file, so importing the service picks them up. DISABLE_DB_LOGGING=1 is
set by the test run, so setup_logger never attempts a Supabase write.
INTERNAL_API_KEY is set by the test run to "test-internal-key".

The missed-run check itself is covered by the WS2 tests
(test_phase2_ws2_scheduler.py, TestMissedRunDetection); this file
re-verifies it through the combined heartbeat check, which is the
path the scheduler now calls, and does not duplicate the WS2 cases.
"""

import asyncio
import json
import logging
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import routes.v1.alerts as alert_routes
import services.embedding_service as es
import services.groq_client as gc
import services.operator_alerts as oa
import services.worker_heartbeat as hb
from services.observability import JsonFormatter

INTERNAL_KEY = "test-internal-key"
# Fixed clock for the direct-call tests, which pass now=NOW explicitly.
# The endpoint tests below stamp their fake rows relative to real
# current time instead, because the endpoints call the checks with
# no now argument and the checks then use real time. Stamping an
# endpoint row relative to this fixed clock would go stale once
# real time moves past the window (that is how
# test_heartbeat_endpoint_ok_when_healthy broke on 30 Dec 2026).
NOW = datetime(2026, 12, 30, 10, 0, tzinfo=timezone.utc)


def run(coro):
    return asyncio.run(coro)


# --- Fakes -------------------------------------------------------------------


class FakeTable:
    def __init__(self, client):
        self.client = client

    def select(self, *_a, **_k):
        return self

    def eq(self, *_a, **_k):
        return self

    def in_(self, *_a, **_k):
        return self

    def gte(self, *_a, **_k):
        return self

    def lt(self, *_a, **_k):
        return self

    def order(self, *_a, **_k):
        return self

    def limit(self, *_a, **_k):
        return self

    def execute(self):
        result = MagicMock()
        result.data = self.client.rows
        return result


class FakeClient:
    def __init__(self, rows=None):
        self.rows = rows if rows is not None else []

    def table(self, _name):
        return FakeTable(self)


class LogCapture:
    """Collects parsed JSON log records from one logger."""

    def __init__(self, logger):
        self.rows = []
        self._logger = logger
        self._handler = None

    def __enter__(self):
        captured = self.rows

        class Capture(logging.Handler):
            def emit(self, record):
                try:
                    obj = json.loads(self.format(record))
                except Exception:
                    return
                captured.append(obj)

        self._handler = Capture()
        self._handler.setFormatter(JsonFormatter())
        self._logger.addHandler(self._handler)
        return self

    def __exit__(self, *exc):
        self._logger.removeHandler(self._handler)
        return False


def _at(minutes_ago, base=NOW):
    return (base - timedelta(minutes=minutes_ago)).isoformat()


def _notice_row(alert, minutes_ago=30, base=NOW):
    return {"message": oa.OPERATOR_ALERT_MESSAGE,
            "details": {"alert": alert, "sent": True},
            "created_at": _at(minutes_ago, base=base)}


def _heartbeat_row(worker, run_id, minutes_ago, phase="complete",
                   status="success", failed=0, base=NOW):
    return {"message": hb.HEARTBEAT_MESSAGE,
            "details": {"worker": worker, "run_id": run_id,
                        "phase": phase, "status": status,
                        "checked": 1, "fired": 0, "sent": 0,
                        "failed": failed},
            "created_at": _at(minutes_ago, base=base)}


def _mail_patch():
    return patch.object(oa, "send_email",
                        new=AsyncMock(return_value=True))


# --- Tier 3a: daily quota exhausted ------------------------------------------


class TestDailyQuotaNotice:
    def test_first_daily_limit_sends_one_email(self):
        client = FakeClient(rows=[])
        with _mail_patch() as mail:
            result = run(oa.notify_daily_quota_exhausted(
                now=NOW, client=client))
        assert result["status"] == "sent"
        assert result["sent"] is True
        mail.assert_awaited_once()
        assert mail.await_args.args[0] == "john.albarka.ibrahim@gmail.com"
        assert "daily" in mail.await_args.args[1].lower()

    def test_second_daily_limit_same_day_sends_none(self):
        client = FakeClient(rows=[
            _notice_row(oa.ALERT_DAILY_QUOTA_EXHAUSTED, minutes_ago=60)])
        with _mail_patch() as mail:
            result = run(oa.notify_daily_quota_exhausted(
                now=NOW, client=client))
        assert result["status"] == "already_notified"
        assert result["sent"] is False
        mail.assert_not_awaited()

    def test_daily_limit_next_day_sends_again(self):
        client = FakeClient(rows=[
            _notice_row(oa.ALERT_DAILY_QUOTA_EXHAUSTED,
                        minutes_ago=60 + 24 * 60)])
        with _mail_patch() as mail:
            result = run(oa.notify_daily_quota_exhausted(
                now=NOW, client=client))
        assert result["status"] == "sent"
        mail.assert_awaited_once()

    def test_route_daily_limit_fires_once_then_not_again(self):
        """Acceptance (1): two exhausted turns the same day send
        exactly one Tier 3 email. The second turn finds the first
        notice row (seeded here as the database log write would
        have stored it) and sends nothing."""
        from routes.v1 import real_estate as re_module

        app = FastAPI()
        app.include_router(re_module.router)
        fake = FakeClient(rows=[])
        with patch.object(oa, "_get_service_client",
                          return_value=fake), \
             _mail_patch() as mail, \
             patch.object(re_module, "_resolve_session_status",
                          return_value=("raw-session-id", "ok")), \
             patch.object(re_module, "_check_rate_limit",
                          return_value=None), \
             patch.object(re_module, "process_chat_message",
                          new=AsyncMock(side_effect=gc.DailyLimitExceeded(
                              model=gc.GROQ_SYNTHESIS_MODEL))):
            first = TestClient(app).post(
                "/api/v1/real-estate/chat",
                json={"message": "hello", "session_id": "x"})
            assert first.status_code == 429
            assert first.json()["error"]["code"] == "DAILY_LIMIT_EXCEEDED"
            assert mail.await_count == 1
            # The first notice row lands in app_logs through the log
            # handler; seed it here as that write would have stored it.
            # This is an endpoint test, so the row is stamped relative
            # to real current time: the route calls the notice check
            # with no now argument, so a row dated from the fixed NOW
            # clock would fall outside the real-today window once
            # real time moves on (the same staleness PR #29 fixed in
            # the heartbeat endpoint tests).
            fake.rows.append(
                _notice_row(oa.ALERT_DAILY_QUOTA_EXHAUSTED,
                            minutes_ago=5,
                            base=datetime.now(timezone.utc)))
            second = TestClient(app).post(
                "/api/v1/real-estate/chat",
                json={"message": "hello", "session_id": "x"})
            assert second.status_code == 429
            assert second.json()["error"]["code"] == "DAILY_LIMIT_EXCEEDED"
            assert mail.await_count == 1


# --- Tier 3b: missed scheduler run, reused from WS2 --------------------------


class TestMissedRunReused:
    """Acceptance (2): the WS2 missed-run check is reused, not
    rebuilt. These tests run it through the combined heartbeat
    check the scheduler now calls; the WS2 cases in
    test_phase2_ws2_scheduler.py TestMissedRunDetection still cover
    the check itself."""

    def test_combined_check_flags_missed_run_by_email(self):
        client = FakeClient(rows=[])
        with _mail_patch() as mail:
            result = run(oa.check_operator_alerts(now=NOW, client=client))
        assert result["status"] == "flagged"
        assert result["checks"]["missed_worker_runs"]["status"] == "flagged"
        assert result["checks"]["background_send_failures"]["status"] == "ok"
        assert result["checks"]["embedding_failures"]["status"] == "ok"
        assert result["checks"]["supabase_down"]["status"] == "ok"
        mail.assert_awaited_once()

    def test_combined_check_ok_when_heartbeat_recent(self):
        client = FakeClient(rows=[
            _heartbeat_row("evaluator", "r1", minutes_ago=30)])
        with _mail_patch() as mail:
            result = run(oa.check_operator_alerts(now=NOW, client=client))
        assert result["status"] == "ok"
        mail.assert_not_awaited()


# --- Tier 3c: background sends failing three runs in a row -------------------


class TestBackgroundSendStreak:
    def test_three_consecutive_failed_runs_flag(self):
        rows = [
            _heartbeat_row("evaluator", "r3", minutes_ago=30, failed=1),
            _heartbeat_row("evaluator", "r2", minutes_ago=90, failed=2),
            _heartbeat_row("evaluator", "r1", minutes_ago=150, failed=1),
            _heartbeat_row("evaluator", "r0", minutes_ago=210, failed=0),
        ]
        client = FakeClient(rows=rows)
        with _mail_patch() as mail:
            result = run(oa.check_consecutive_background_send_failures(
                now=NOW, client=client))
        assert result["status"] == "flagged"
        assert result["sent"] is True
        assert result["workers"] == {"evaluator": 3}
        mail.assert_awaited_once()
        assert "3 runs" in mail.await_args.args[1]

    def test_two_failed_runs_do_not_flag(self):
        rows = [
            _heartbeat_row("evaluator", "r2", minutes_ago=30, failed=1),
            _heartbeat_row("evaluator", "r1", minutes_ago=90, failed=1),
            _heartbeat_row("evaluator", "r0", minutes_ago=150, failed=0),
        ]
        client = FakeClient(rows=rows)
        with _mail_patch() as mail:
            result = run(oa.check_consecutive_background_send_failures(
                now=NOW, client=client))
        assert result["status"] == "ok"
        mail.assert_not_awaited()

    def test_clean_run_breaks_the_streak(self):
        rows = [
            _heartbeat_row("evaluator", "r4", minutes_ago=30, failed=0),
            _heartbeat_row("evaluator", "r3", minutes_ago=90, failed=1),
            _heartbeat_row("evaluator", "r2", minutes_ago=150, failed=1),
            _heartbeat_row("evaluator", "r1", minutes_ago=210, failed=1),
        ]
        client = FakeClient(rows=rows)
        with _mail_patch() as mail:
            result = run(oa.check_consecutive_background_send_failures(
                now=NOW, client=client))
        assert result["status"] == "ok"
        mail.assert_not_awaited()

    def test_digest_worker_streak_flags(self):
        rows = [
            _heartbeat_row("digest", "d3", minutes_ago=30, failed=1),
            _heartbeat_row("digest", "d2", minutes_ago=90, failed=1),
            _heartbeat_row("digest", "d1", minutes_ago=150, failed=1),
        ]
        client = FakeClient(rows=rows)
        with _mail_patch() as mail:
            result = run(oa.check_consecutive_background_send_failures(
                now=NOW, client=client))
        assert result["status"] == "flagged"
        assert result["workers"] == {"digest": 3}
        mail.assert_awaited_once()

    def test_streak_does_not_resend_inside_24_hours(self):
        rows = [
            _heartbeat_row("evaluator", "r3", minutes_ago=30, failed=1),
            _heartbeat_row("evaluator", "r2", minutes_ago=90, failed=1),
            _heartbeat_row("evaluator", "r1", minutes_ago=150, failed=1),
            _notice_row(oa.ALERT_BACKGROUND_SEND_FAILURES,
                        minutes_ago=60),
        ]
        client = FakeClient(rows=rows)
        with _mail_patch() as mail:
            result = run(oa.check_consecutive_background_send_failures(
                now=NOW, client=client))
        assert result["status"] == "flagged"
        assert result["already_notified"] is True
        mail.assert_not_awaited()


# --- Tier 2: daily failure summary -------------------------------------------


def _summary_rows(base=NOW):
    def at(minutes_ago):
        return _at(minutes_ago, base=base)

    rows = [
        {"message": "[groq_call] model=x ok", "details": {"status": "retry"},
         "created_at": at(60)},
        {"message": "[groq_call] model=x ok", "details": {"status": "retry"},
         "created_at": at(120)},
        {"message": "[groq_call] model=x daily limit",
         "details": {"status": "daily_limit"}, "created_at": at(180)},
        {"message": "Methodology RAG retrieval failed: boom",
         "details": {}, "created_at": at(60)},
        {"message": "[email] failed to=a@b.c: refused",
         "details": {}, "created_at": at(60)},
        {"message": "[digest] digest email failed for subscription s1",
         "details": {}, "created_at": at(60)},
        {"message": "Session lookup failed: refused",
         "details": {}, "created_at": at(60)},
        {"message": "Dashboard read failed: refused",
         "details": {}, "created_at": at(60)},
        {"message": "[agent_loop] admission_rejected",
         "details": {"failure_point": "admission_control"},
         "created_at": at(60)},
        {"message": "[agent_loop] cap_hit",
         "details": {"cap": 3}, "created_at": at(60)},
        {"message": "[db] get_property_snapshot rpc error",
         "details": {"db_call": "get_property_snapshot",
                     "operation": "rpc", "status": "error"},
         "created_at": at(60)},
        # Not failures: a successful Groq call, a successful db call,
        # and a failure row older than the 24 hour window.
        {"message": "[groq_call] model=x ok", "details": {"status": "ok"},
         "created_at": at(60)},
        {"message": "[db] get_property_snapshot rpc ok",
         "details": {"db_call": "get_property_snapshot",
                     "operation": "rpc", "status": "ok"},
         "created_at": at(60)},
        {"message": "[email] failed to=a@b.c: refused",
         "details": {}, "created_at": at(60 + 24 * 60)},
    ]
    return rows


class TestDailyFailureSummary:
    def test_summary_lists_counts_by_failure_mode_and_nothing_else(self):
        client = FakeClient(rows=_summary_rows())
        with _mail_patch() as mail:
            result = run(oa.send_daily_failure_summary(
                now=NOW, client=client))
        assert result["status"] == "sent"
        assert result["counts"] == {
            "groq_call": 3,
            "embed": 1,
            "resend_send": 1,
            "digest_send": 1,
            "session_store": 1,
            "dashboard_read": 1,
            "admission_control": 1,
            "cap_hit": 1,
            "rpc:get_property_snapshot": 1,
        }
        mail.assert_awaited_once()
        body = mail.await_args.args[2]
        assert "groq_call: 3" in body
        assert "rpc:get_property_snapshot: 1" in body
        assert "cap_hit: 1" in body
        assert "a@b.c" not in body
        assert "boom" not in body

    def test_summary_sent_once_per_day(self):
        rows = _summary_rows() + [
            _notice_row(oa.ALERT_DAILY_FAILURE_SUMMARY, minutes_ago=60)]
        client = FakeClient(rows=rows)
        with _mail_patch() as mail:
            result = run(oa.send_daily_failure_summary(
                now=NOW, client=client))
        assert result["status"] == "already_sent"
        assert result["sent"] is False
        mail.assert_not_awaited()

    def test_empty_window_summary_says_no_failures(self):
        client = FakeClient(rows=[])
        with _mail_patch() as mail:
            result = run(oa.send_daily_failure_summary(
                now=NOW, client=client))
        assert result["status"] == "sent"
        assert result["counts"] == {}
        body = mail.await_args.args[2]
        assert "No failures recorded." in body


# --- Tier 3: embedding failing three turns in a row --------------------------


class TestEmbeddingFailureStreak:
    def _failure_row(self, request_id, minutes_ago):
        return {"message": "Methodology RAG retrieval failed: down",
                "details": {}, "request_id": request_id,
                "created_at": _at(minutes_ago)}

    def test_three_failed_turns_flag(self):
        rows = [
            self._failure_row("req-3", 30),
            self._failure_row("req-2", 90),
            self._failure_row("req-1", 150),
        ]
        client = FakeClient(rows=rows)
        with _mail_patch() as mail:
            result = run(oa.check_embedding_failure_streak(
                now=NOW, client=client))
        assert result["status"] == "flagged"
        assert result["failed_turns"] == 3
        mail.assert_awaited_once()

    def test_two_failed_turns_do_not_flag(self):
        rows = [self._failure_row("req-2", 30),
                self._failure_row("req-1", 90)]
        client = FakeClient(rows=rows)
        with _mail_patch() as mail:
            result = run(oa.check_embedding_failure_streak(
                now=NOW, client=client))
        assert result["status"] == "ok"
        mail.assert_not_awaited()

    def test_successful_turn_breaks_the_streak(self):
        rows = [
            {"message": "[rag] methodology_retrieval",
             "details": {"retrieved": 3, "kept": 3},
             "request_id": "req-4", "created_at": _at(30)},
            self._failure_row("req-3", 90),
            self._failure_row("req-2", 150),
            self._failure_row("req-1", 210),
        ]
        client = FakeClient(rows=rows)
        with _mail_patch() as mail:
            result = run(oa.check_embedding_failure_streak(
                now=NOW, client=client))
        assert result["status"] == "ok"
        mail.assert_not_awaited()


# --- Tier 3: Supabase down for more than one check in a row ------------------


class TestSupabaseFailureStreak:
    def test_two_error_checks_in_a_row_flag(self):
        rows = [
            _heartbeat_row("evaluator", "r2", minutes_ago=30,
                           status="error"),
            _heartbeat_row("digest", "r1", minutes_ago=90,
                           status="error"),
        ]
        client = FakeClient(rows=rows)
        with _mail_patch() as mail:
            result = run(oa.check_supabase_failure_streak(
                now=NOW, client=client))
        assert result["status"] == "flagged"
        assert result["failed_checks"] == 2
        mail.assert_awaited_once()

    def test_one_error_check_does_not_flag(self):
        rows = [_heartbeat_row("evaluator", "r1", minutes_ago=30,
                               status="error")]
        client = FakeClient(rows=rows)
        with _mail_patch() as mail:
            result = run(oa.check_supabase_failure_streak(
                now=NOW, client=client))
        assert result["status"] == "ok"
        mail.assert_not_awaited()

    def test_successful_check_breaks_the_streak(self):
        rows = [
            _heartbeat_row("evaluator", "r3", minutes_ago=30,
                           status="success"),
            _heartbeat_row("evaluator", "r2", minutes_ago=90,
                           status="error"),
            _heartbeat_row("digest", "r1", minutes_ago=150,
                           status="error"),
        ]
        client = FakeClient(rows=rows)
        with _mail_patch() as mail:
            result = run(oa.check_supabase_failure_streak(
                now=NOW, client=client))
        assert result["status"] == "ok"
        mail.assert_not_awaited()


# --- Tier 1: transient failure that retried and succeeded --------------------


class TestTier1TransientFailures:
    def test_groq_retry_then_success_logs_rows_and_fires_no_notice(self):
        """Acceptance (5), Groq path: a per-minute 429 retried once
        then succeeding writes a retry row and a success row, and no
        operator alert row."""

        class FakeRateLimit(Exception):
            def __init__(self):
                super().__init__(
                    "Rate limit reached for model. Please try again in 1s.")
                self.response = SimpleNamespace(status_code=429)
                self.body = {"error": {
                    "code": "rate_limit_exceeded",
                    "message": "Rate limit reached: requests per minute "
                               "(RPM). Please try again in 1s."}}

        calls = {"n": 0}

        def fake_create(client, kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise FakeRateLimit()
            usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5,
                                    total_tokens=15)
            return SimpleNamespace(usage=usage), {}

        with patch.object(gc, "_invoke_create",
                          side_effect=fake_create), \
             LogCapture(gc.logger) as captured, \
             _mail_patch() as mail:
            result = run(gc.groq_call(
                model=gc.GROQ_SYNTHESIS_MODEL,
                messages=[{"role": "user", "content": "hi"}],
                max_retries=3, base_delay=0.01))
        assert result.usage.total_tokens == 15
        assert calls["n"] == 2
        messages = [row["message"] for row in captured.rows]
        assert any("retrying in" in m for m in messages)
        assert any("ok" in m for m in messages)
        assert not any("[operator-alert]" in m for m in messages)
        mail.assert_not_awaited()

    def test_embedding_retry_then_success_logs_row_and_fires_no_notice(self):
        """Acceptance (5), embedding path: a 503 retried once then
        succeeding writes the new Tier 1 row, and no operator alert
        row."""

        class FakeResponse:
            def __init__(self, status_code):
                self.status_code = status_code
                self.headers = {}

            def raise_for_status(self):
                return None

        responses = [FakeResponse(503), FakeResponse(200)]

        def fake_method(url, **kwargs):
            return responses.pop(0)

        with patch.object(es.time, "sleep", return_value=None), \
             LogCapture(es.logger) as captured, \
             _mail_patch() as mail:
            result = es._request(fake_method, "http://127.0.0.1:1/v1/embed")
        assert result.status_code == 200
        rows = [row for row in captured.rows
                if row["message"] == "[embedding] request succeeded after retry"]
        assert len(rows) == 1
        assert rows[0]["details"]["attempts"] == 2
        assert rows[0]["details"]["failure_point"] == "embed"
        assert not any("[operator-alert]" in row["message"]
                       for row in captured.rows)
        mail.assert_not_awaited()


# --- Internal endpoints -------------------------------------------------------


class TestInternalEndpoints:
    def _app(self):
        app = FastAPI()
        app.include_router(alert_routes.router)
        return app

    def test_send_daily_summary_endpoint(self):
        # The endpoint calls the summary with no now argument, so it
        # counts rows in the last 24 hours from real current time.
        # The fake rows are stamped relative to real now, not the
        # fixed NOW above, or this test would go stale the same way
        # the heartbeat test below did.
        now = datetime.now(timezone.utc)
        client = FakeClient(rows=_summary_rows(base=now))
        with patch.object(oa, "_get_service_client",
                          return_value=client), \
             _mail_patch() as mail:
            resp = TestClient(self._app()).post(
                "/api/v1/internal/send-daily-summary",
                headers={"X-Internal-Key": INTERNAL_KEY})
        assert resp.status_code == 200
        assert resp.json()["status"] == "sent"
        assert resp.json()["counts"]["groq_call"] == 3
        mail.assert_awaited_once()

    def test_send_daily_summary_endpoint_rejects_no_key(self):
        resp = TestClient(self._app()).post(
            "/api/v1/internal/send-daily-summary")
        assert resp.status_code == 403

    def test_heartbeat_endpoint_runs_combined_checks(self):
        client = FakeClient(rows=[])
        with patch.object(oa, "_get_service_client",
                          return_value=client), \
             _mail_patch() as mail:
            resp = TestClient(self._app()).post(
                "/api/v1/internal/check-scheduler-heartbeat",
                headers={"X-Internal-Key": INTERNAL_KEY})
        assert resp.status_code == 502
        assert resp.json()["status"] == "flagged"
        assert resp.json()["checks"]["missed_worker_runs"]["status"] \
            == "flagged"
        mail.assert_awaited_once()

    def test_heartbeat_endpoint_ok_when_healthy(self):
        # The endpoint calls the checks with no now argument, so the
        # healthy row is stamped 30 minutes before real current
        # time. Stamping it relative to the fixed NOW above made
        # this test fail once real time moved past 11:30 UTC on
        # 30 Dec 2026, when the row fell out of the 2 hour window.
        now = datetime.now(timezone.utc)
        client = FakeClient(rows=[
            _heartbeat_row("evaluator", "r1", minutes_ago=30, base=now)])
        with patch.object(oa, "_get_service_client",
                          return_value=client), \
             _mail_patch() as mail:
            resp = TestClient(self._app()).post(
                "/api/v1/internal/check-scheduler-heartbeat",
                headers={"X-Internal-Key": INTERNAL_KEY})
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"
        mail.assert_not_awaited()
