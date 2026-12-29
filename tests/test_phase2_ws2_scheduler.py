"""Phase 2 Workstream 2 scheduler honesty and reliability tests
(findings FM1, FM2, FM9; questions Q5, Q9).

All calls mocked: no Supabase, Resend, Groq or network calls happen
here. The dummy env values are exported by the test run, not by this
file, so importing the service picks them up. DISABLE_DB_LOGGING=1 is
set by the test run, so setup_logger never attempts a Supabase write.
INTERNAL_API_KEY is set by the test run to "test-internal-key".

Heartbeat rows are asserted from the JSON log records the heartbeat
helper emits, captured with a handler on the heartbeat logger.
"""

import asyncio
import json
import logging
import subprocess
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import routes.v1.alerts as alert_routes
import services.operator_alerts as oa
import services.worker_heartbeat as hb
import workers.alert_cleanup as cleanup
import workers.alert_evaluator as ev
import workers.digest_sender as ds
from services.observability import JsonFormatter

INTERNAL_KEY = "test-internal-key"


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
        if self.client.fail_execute_with is not None:
            raise self.client.fail_execute_with
        result = MagicMock()
        result.data = self.client.rows
        result.count = self.client.count
        return result


class FakeClient:
    def __init__(self, rows=None, count=0, fail_execute_with=None):
        self.rows = rows if rows is not None else []
        self.count = count
        self.inserted = []
        self.updates = []
        self.deleted = 0
        self.fail_execute_with = fail_execute_with
        self._table = FakeTable(self)

    def table(self, _name):
        return self._table


class HeartbeatCapture:
    """Collects parsed heartbeat log records from the heartbeat logger."""

    def __init__(self):
        self.rows = []
        self._handler = None

    def __enter__(self):
        captured = self.rows

        class Capture(logging.Handler):
            def emit(self, record):
                try:
                    obj = json.loads(self.format(record))
                except Exception:
                    return
                if obj.get("message") == hb.HEARTBEAT_MESSAGE:
                    captured.append(obj)

        self._handler = Capture()
        self._handler.setFormatter(JsonFormatter())
        hb.logger.addHandler(self._handler)
        return self

    def __exit__(self, *_exc):
        hb.logger.removeHandler(self._handler)
        return False

    def for_worker(self, worker):
        return [r for r in self.rows
                if r["details"].get("worker") == worker]

    def start_and_complete(self, worker):
        rows = self.for_worker(worker)
        starts = [r for r in rows if r["details"].get("phase") == "start"]
        completes = [r for r in rows
                     if r["details"].get("phase") == "complete"]
        assert len(starts) == 1, rows
        assert len(completes) == 1, rows
        assert starts[0]["details"]["run_id"] == completes[0]["details"]["run_id"]
        assert starts[0]["details"]["run_id"]
        return starts[0]["details"], completes[0]["details"]


def _internal_request():
    """A POST request carrying the test internal key."""
    from starlette.requests import Request

    scope = {
        "type": "http",
        "method": "POST",
        "headers": [(b"x-internal-key", INTERNAL_KEY.encode())],
        "path": "/api/v1/internal/evaluate-alerts",
        "query_string": b"",
    }
    return Request(scope)


def _dead_client():
    return FakeClient(
        fail_execute_with=ConnectionRefusedError("[Errno 111] Connection refused"))


# --- 2.1 Worker failure must fail the run ------------------------------------


class TestWorkerFailureFailsTheRun:
    """2.1 (FM1): a dead database makes each internal endpoint answer
    non-200; a healthy run answers 200 with the counts in the body."""

    def test_evaluate_endpoint_is_502_on_dead_database(self):
        with patch.object(ev, "_get_service_client",
                          return_value=_dead_client()):
            resp = run(alert_routes.trigger_alert_evaluation(_internal_request()))
        assert resp.status_code == 502
        body = json.loads(resp.body.decode())
        assert body["status"] == "error"
        assert body["checked"] == 0 and body["fired"] == 0 and body["failed"] == 0

    def test_digest_endpoint_is_502_on_dead_database(self):
        with patch.object(ds, "_get_service_client",
                          return_value=_dead_client()):
            resp = run(alert_routes.trigger_send_digests(_internal_request()))
        assert resp.status_code == 502
        body = json.loads(resp.body.decode())
        assert body["status"] == "error"
        assert body["checked"] == 0 and body["sent"] == 0 and body["failed"] == 0

    def test_cleanup_endpoint_is_502_on_dead_database(self):
        with patch.object(cleanup, "_get_service_client",
                          return_value=_dead_client()):
            resp = run(alert_routes.trigger_cleanup_alerts(_internal_request()))
        assert resp.status_code == 502
        body = json.loads(resp.body.decode())
        assert body["status"] == "error"
        assert body["deleted_count"] == 0

    def test_run_all_workers_is_502_when_any_worker_errors(self):
        with patch.object(ev, "_get_service_client",
                          return_value=_dead_client()), \
                patch.object(ds, "_get_service_client",
                             return_value=FakeClient(rows=[])), \
                patch.object(cleanup, "_get_service_client",
                             return_value=FakeClient(rows=[])):
            resp = run(alert_routes.trigger_all_workers(_internal_request()))
        assert resp.status_code == 502
        body = json.loads(resp.body.decode())
        assert body["status"] == "error"
        assert body["evaluator"]["status"] == "error"
        assert body["digests"]["status"] == "success"
        assert body["cleaned_subscriptions"] == 0

    def test_healthy_runs_are_200_with_counts(self):
        with patch.object(ev, "_get_service_client",
                          return_value=FakeClient(rows=[])):
            resp = run(alert_routes.trigger_alert_evaluation(_internal_request()))
        assert resp.status_code == 200
        body = json.loads(resp.body.decode())
        assert body == {"status": "success", "checked": 0,
                        "fired": 0, "failed": 0}

        with patch.object(ds, "_get_service_client",
                          return_value=FakeClient(rows=[])):
            resp = run(alert_routes.trigger_send_digests(_internal_request()))
        assert resp.status_code == 200
        body = json.loads(resp.body.decode())
        assert body == {"status": "success", "checked": 0,
                        "sent": 0, "failed": 0}

        with patch.object(cleanup, "_get_service_client",
                          return_value=FakeClient(rows=[])):
            resp = run(alert_routes.trigger_cleanup_alerts(_internal_request()))
        assert resp.status_code == 200
        body = json.loads(resp.body.decode())
        assert body == {"status": "success", "deleted_count": 0}

    def test_unauthorized_internal_call_stays_403(self):
        from starlette.requests import Request

        scope = {
            "type": "http",
            "method": "POST",
            "headers": [],
            "path": "/api/v1/internal/evaluate-alerts",
            "query_string": b"",
        }
        resp = run(alert_routes.trigger_alert_evaluation(Request(scope)))
        assert resp.status_code == 403

    def test_workflow_step_logic_fails_on_error_and_failed_counts(self):
        """Runs the body check shipped in alert-scheduler.yml against
        sample bodies and asserts the step outcome for each."""
        text = (Path(__file__).parent.parent / ".github" / "workflows"
                / "alert-scheduler.yml").read_text()
        start = text.index("<<'PYEOF'") + len("<<'PYEOF'")
        end = text.index("PYEOF", start)
        # The block is indented in the YAML file; the shell strips
        # that indent, so dedent here to run the shipped logic as-is.
        import textwrap

        checker = textwrap.dedent(text[start:end])
        assert 'body.get("status") == "error"' in checker
        assert 'body.get("failed", 0)' in checker

        cases = [
            ({"status": "error", "message": "boom"}, 1),
            ({"status": "success", "checked": 2, "fired": 0, "failed": 1}, 1),
            ({"status": "success", "checked": 2, "fired": 1, "failed": 0}, 0),
            ({"status": "success", "deleted_count": 0}, 0),
            ({"not": "json"}, 0),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            checker_path = Path(tmp) / "check.py"
            checker_path.write_text(checker)
            for body, expected in cases:
                body_path = Path(tmp) / "body.json"
                if isinstance(body, dict):
                    body_path.write_text(json.dumps(body))
                else:
                    body_path.write_text("not json")
                proc = subprocess.run(
                    ["python3", str(checker_path), str(body_path),
                     "evaluate-alerts"],
                    capture_output=True, text=True)
                assert proc.returncode == expected, (body, proc.stdout)

        # An unparseable body also fails the step.
        with tempfile.TemporaryDirectory() as tmp:
            checker_path = Path(tmp) / "check.py"
            checker_path.write_text(checker)
            body_path = Path(tmp) / "body.json"
            body_path.write_text("{not json")
            proc = subprocess.run(
                ["python3", str(checker_path), str(body_path),
                 "evaluate-alerts"],
                capture_output=True, text=True)
            assert proc.returncode == 1


# --- 2.2 Heartbeat rows -------------------------------------------------------


class TestHeartbeatRows:
    """2.2 (FM2): every worker run writes a start and a completion
    heartbeat row to app_logs with matching run ids and the counts."""

    def test_evaluator_heartbeats_with_matching_run_id(self):
        client = FakeClient(rows=[])
        with HeartbeatCapture() as cap, \
                patch.object(ev, "_get_service_client", return_value=client):
            result = run(ev.evaluate_all_active_subscriptions())
        assert result == {"status": "success", "checked": 0,
                          "fired": 0, "failed": 0}
        _start, complete = cap.start_and_complete("evaluator")
        assert complete["status"] == "success"
        assert complete["checked"] == 0 and complete["fired"] == 0
        assert complete["failed"] == 0

    def test_evaluator_failed_run_heartbeats_error(self):
        with HeartbeatCapture() as cap, \
                patch.object(ev, "_get_service_client",
                             return_value=_dead_client()):
            result = run(ev.evaluate_all_active_subscriptions())
        assert result["status"] == "error"
        _start, complete = cap.start_and_complete("evaluator")
        assert complete["status"] == "error"
        assert "error" in complete

    def test_digest_heartbeats_with_counts(self):
        sub = {"id": "d1", "email": "user@example.com",
               "criteria": {"market": "Lagos", "frequency": "daily"},
               "unsubscribe_token": "unsub", "last_fired_at": None,
               "digest_hour": 7}
        now = datetime(2026, 12, 30, 7, 5, tzinfo=timezone.utc)
        client = FakeClient(rows=[sub])
        with HeartbeatCapture() as cap, \
                patch.object(ds, "_get_service_client", return_value=client), \
                patch.object(ds, "_compile_market_digest",
                             new=AsyncMock(return_value="<p>x</p>")), \
                patch.object(ds, "send_alert_email",
                             new=AsyncMock(return_value=True)):
            result = run(ds.send_pending_digests(now=now))
        assert result == {"status": "success", "checked": 1,
                          "sent": 1, "failed": 0}
        _start, complete = cap.start_and_complete("digest")
        assert complete["status"] == "success"
        assert complete["checked"] == 1 and complete["sent"] == 1
        assert complete["failed"] == 0

    def test_cleanup_heartbeats_with_deleted_count(self):
        client = FakeClient(rows=[])
        with HeartbeatCapture() as cap, \
                patch.object(cleanup, "_get_service_client",
                             return_value=client):
            result = run(cleanup.cleanup_stale_subscriptions())
        assert result == {"status": "success", "deleted_count": 0}
        _start, complete = cap.start_and_complete("cleanup")
        assert complete["status"] == "success"
        assert complete["deleted_count"] == 0

    def test_digest_failed_send_counts_as_failed(self):
        sub = {"id": "d1", "email": "user@example.com",
               "criteria": {"market": "Lagos", "frequency": "daily"},
               "unsubscribe_token": "unsub", "last_fired_at": None,
               "digest_hour": 7}
        now = datetime(2026, 12, 30, 7, 5, tzinfo=timezone.utc)
        client = FakeClient(rows=[sub])
        with patch.object(ds, "_get_service_client", return_value=client), \
                patch.object(ds, "_compile_market_digest",
                             new=AsyncMock(return_value="<p>x</p>")), \
                patch.object(ds, "send_alert_email",
                             new=AsyncMock(return_value=False)):
            result = run(ds.send_pending_digests(now=now))
        assert result["status"] == "success"
        assert result["sent"] == 0 and result["failed"] == 1


# --- 2.3 Digest catch-up ------------------------------------------------------


class TestDigestCatchUp:
    """2.3 (FM2, Q5): a digest whose due hour was missed sends at the
    next run instead of waiting 24 hours."""

    def _digest_sub(self, hour, last_fired_at):
        return {"id": "d1", "email": "user@example.com",
                "criteria": {"market": "Lagos", "frequency": "daily"},
                "unsubscribe_token": "unsub",
                "last_fired_at": last_fired_at, "digest_hour": hour}

    def _run_sender(self, sub, now):
        client = FakeClient(rows=[sub])
        with patch.object(ds, "_get_service_client", return_value=client), \
                patch.object(ds, "_compile_market_digest",
                             new=AsyncMock(return_value="<p>x</p>")), \
                patch.object(ds, "send_alert_email",
                             new=AsyncMock(return_value=True)) as mail:
            result = run(ds.send_pending_digests(now=now))
        return result, mail

    def test_missed_due_hour_sends_at_next_run(self):
        # Due 08:00, last sent yesterday 08:00, the 08:00 run was
        # skipped, the 09:05 run catches it up.
        last = datetime(2026, 12, 29, 8, 0, tzinfo=timezone.utc).isoformat()
        now = datetime(2026, 12, 30, 9, 5, tzinfo=timezone.utc)
        result, mail = self._run_sender(self._digest_sub(8, last), now)
        assert result["sent"] == 1
        assert mail.await_count == 1

    def test_no_send_before_the_hour(self):
        # Last sent yesterday 08:00, now 07:05 today: the hour has not
        # come round yet, so nothing sends.
        last = datetime(2026, 12, 29, 8, 0, tzinfo=timezone.utc).isoformat()
        now = datetime(2026, 12, 30, 7, 5, tzinfo=timezone.utc)
        result, mail = self._run_sender(self._digest_sub(8, last), now)
        assert result["sent"] == 0
        assert mail.await_count == 0

    def test_no_second_send_in_the_same_hour_window(self):
        # Sent today 08:00, now 09:05: already sent for this cycle.
        last = datetime(2026, 12, 30, 8, 0, tzinfo=timezone.utc).isoformat()
        now = datetime(2026, 12, 30, 9, 5, tzinfo=timezone.utc)
        result, mail = self._run_sender(self._digest_sub(8, last), now)
        assert result["sent"] == 0
        assert mail.await_count == 0

    def test_first_send_still_waits_for_its_hour(self):
        # Never sent: the first send waits for the chosen hour, it is
        # not sent early at the next run.
        now = datetime(2026, 12, 30, 9, 5, tzinfo=timezone.utc)
        result, mail = self._run_sender(self._digest_sub(8, None), now)
        assert result["sent"] == 0
        assert mail.await_count == 0
        now = datetime(2026, 12, 30, 8, 5, tzinfo=timezone.utc)
        result, mail = self._run_sender(self._digest_sub(8, None), now)
        assert result["sent"] == 1


# --- 2.4 Missed-run detection -------------------------------------------------


class TestMissedRunDetection:
    """2.4 (FM2, Q9): no successful heartbeat in the last 2 hours
    flags the operator by email; a normal run does not."""

    def _heartbeat_row(self, created_at, status="success"):
        return {"message": hb.HEARTBEAT_MESSAGE,
                "details": {"worker": "evaluator", "phase": "complete",
                            "status": status, "run_id": "r1"},
                "created_at": created_at}

    def test_no_heartbeat_in_two_hours_flags_by_email(self):
        now = datetime(2026, 12, 30, 10, 0, tzinfo=timezone.utc)
        old = self._heartbeat_row(
            (now - timedelta(hours=3)).isoformat())
        client = FakeClient(rows=[old])
        with patch.object(oa, "send_email",
                          new=AsyncMock(return_value=True)) as mail:
            result = run(oa.check_missed_worker_runs(now=now, client=client))
        assert result["status"] == "flagged"
        assert result["sent"] is True
        mail.assert_awaited_once()
        assert mail.await_args.args[0] == "john.albarka.ibrahim@gmail.com"
        assert "heartbeat" in mail.await_args.args[1].lower()

    def test_empty_heartbeat_log_flags_by_email(self):
        now = datetime(2026, 12, 30, 10, 0, tzinfo=timezone.utc)
        client = FakeClient(rows=[])
        with patch.object(oa, "send_email",
                          new=AsyncMock(return_value=True)) as mail:
            result = run(oa.check_missed_worker_runs(now=now, client=client))
        assert result["status"] == "flagged"
        assert result["sent"] is True
        assert result["last_heartbeat_at"] is None
        mail.assert_awaited_once()

    def test_healthy_run_does_not_flag(self):
        now = datetime(2026, 12, 30, 10, 0, tzinfo=timezone.utc)
        recent = self._heartbeat_row(
            (now - timedelta(minutes=30)).isoformat())
        client = FakeClient(rows=[recent])
        with patch.object(oa, "send_email",
                          new=AsyncMock(return_value=True)) as mail:
            result = run(oa.check_missed_worker_runs(now=now, client=client))
        assert result["status"] == "ok"
        mail.assert_not_awaited()

    def test_error_heartbeat_alone_does_not_count_as_healthy(self):
        now = datetime(2026, 12, 30, 10, 0, tzinfo=timezone.utc)
        error_row = self._heartbeat_row(
            (now - timedelta(minutes=30)).isoformat(), status="error")
        client = FakeClient(rows=[error_row])
        with patch.object(oa, "send_email",
                          new=AsyncMock(return_value=True)) as mail:
            result = run(oa.check_missed_worker_runs(now=now, client=client))
        assert result["status"] == "flagged"
        mail.assert_awaited_once()

    def test_already_notified_inside_window_does_not_resend(self):
        now = datetime(2026, 12, 30, 10, 0, tzinfo=timezone.utc)
        notice = {"message": oa.OPERATOR_ALERT_MESSAGE,
                  "details": {"alert": oa.ALERT_MISSED_WORKER_RUNS,
                              "sent": True},
                  "created_at": (now - timedelta(minutes=30)).isoformat()}
        client = FakeClient(rows=[notice])
        with patch.object(oa, "send_email",
                          new=AsyncMock(return_value=True)) as mail:
            result = run(oa.check_missed_worker_runs(now=now, client=client))
        assert result["status"] == "flagged"
        assert result["sent"] is False
        assert result["already_notified"] is True
        mail.assert_not_awaited()

    def test_check_failure_returns_error_not_flagged(self):
        now = datetime(2026, 12, 30, 10, 0, tzinfo=timezone.utc)
        client = FakeClient(
            fail_execute_with=ConnectionRefusedError("dead host"))
        with patch.object(oa, "send_email",
                          new=AsyncMock(return_value=True)) as mail:
            result = run(oa.check_missed_worker_runs(now=now, client=client))
        assert result["status"] == "error"
        mail.assert_not_awaited()

    def test_heartbeat_check_endpoint_maps_flagged_to_502(self):
        now = datetime(2026, 12, 30, 10, 0, tzinfo=timezone.utc)
        client = FakeClient(rows=[])
        with patch.object(oa, "_get_service_client", return_value=client), \
                patch.object(oa, "send_email",
                             new=AsyncMock(return_value=True)):
            resp = run(alert_routes.trigger_scheduler_heartbeat_check(
                _internal_request()))
        assert resp.status_code == 502
        body = json.loads(resp.body.decode())
        assert body["status"] == "flagged"

    def test_heartbeat_check_endpoint_is_200_when_healthy(self):
        # Built against the real clock: a heartbeat 30 minutes ago is
        # inside the 2 hour window, so the endpoint answers 200.
        recent = self._heartbeat_row(
            (datetime.now(timezone.utc) - timedelta(minutes=30)).isoformat())
        client = FakeClient(rows=[recent])
        with patch.object(oa, "_get_service_client", return_value=client), \
                patch.object(oa, "send_email",
                             new=AsyncMock(return_value=True)) as mail:
            resp = run(alert_routes.trigger_scheduler_heartbeat_check(
                _internal_request()))
        assert resp.status_code == 200
        body = json.loads(resp.body.decode())
        assert body["status"] == "ok"
        mail.assert_not_awaited()


# --- 2.5 Wake probe ------------------------------------------------------------


class TestWakeProbe:
    """2.5 (FM9): the wake workflow probes the cheap GET /health with
    a 120s budget, matching the alert scheduler's own wake."""

    def test_render_wake_uses_health_with_120s(self):
        text = (Path(__file__).parent.parent / ".github" / "workflows"
                / "render-wake.yml").read_text()
        assert 'curl --fail --silent --show-error --max-time 120 "${base_url}/health"' in text
        assert '"${base_url}/api/v1/ready"' not in text
        assert "--max-time 30" not in text

    def test_alert_scheduler_wake_still_uses_health_with_120s(self):
        text = (Path(__file__).parent.parent / ".github" / "workflows"
                / "alert-scheduler.yml").read_text()
        assert '"$base/health"' in text
        assert "--max-time 120" in text
        assert "check-scheduler-heartbeat" in text
