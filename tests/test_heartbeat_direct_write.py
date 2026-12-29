"""Direct heartbeat writes (29 Dec 2026 finding).

On 29 Dec 2026 at 19:35 UTC a cleanup run dispatched during a deploy
rollout returned success, but only its start heartbeat reached
app_logs: the completion row was lost when the structured logger's
database handler disabled itself after its first failure, so the
heartbeat check answered 502 for a run that had succeeded. Heartbeat
rows are therefore written by a direct, synchronous insert with the
service-role client, not through the logger.

All calls mocked: no Supabase, Resend, Groq or network calls happen
here. The dummy env values are exported by the test run, not by this
file. DISABLE_DB_LOGGING=1 is set by the test run, so each test that
needs the insert patches hb._db_logging_enabled on.
"""

import json
import logging
from unittest.mock import MagicMock, patch

import services.worker_heartbeat as hb
from services.observability import DatabaseLogHandler, JsonFormatter


class FakeTable:
    def __init__(self, client):
        self.client = client
        self._pending = None

    def insert(self, row):
        self._pending = row
        return self

    def execute(self):
        self.client.executes += 1
        if self.client.fail_executes > 0:
            self.client.fail_executes -= 1
            self._pending = None
            raise ConnectionError("simulated database failure")
        if self._pending is not None:
            self.client.inserted.append(self._pending)
            self._pending = None
        result = MagicMock()
        result.data = []
        return result


class FakeClient:
    """Records inserts; fails the first fail_executes execute() calls."""

    def __init__(self, fail_executes=0):
        self.inserted = []
        self.executes = 0
        self.fail_executes = fail_executes
        self._table = FakeTable(self)

    def table(self, _name):
        return self._table


class StderrCapture:
    """Collects parsed heartbeat JSON lines from the heartbeat logger."""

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


def _insert_on(client):
    """Patches the heartbeat client getter and the db-logging switch on."""
    return (
        patch.object(hb, "_get_service_client", return_value=client),
        patch.object(hb, "_db_logging_enabled", return_value=True),
    )


def test_success_insert_has_exact_row_shape():
    client = FakeClient()
    patch_client, patch_flag = _insert_on(client)
    with patch_client, patch_flag, StderrCapture() as cap:
        hb.log_heartbeat("evaluator", "run-1", "complete", "success",
                         checked=2, fired=1, failed=0)
    assert len(client.inserted) == 1
    row = client.inserted[0]
    assert row["message"] == hb.HEARTBEAT_MESSAGE
    assert row["level"] == "INFO"
    assert row["logger"] == "services.worker_heartbeat"
    assert row["details"] == {
        "worker": "evaluator", "run_id": "run-1",
        "phase": "complete", "status": "success",
        "checked": 2, "fired": 1, "sent": 0, "failed": 0,
    }
    assert "created_at" not in row
    assert len(cap.rows) == 1
    assert cap.rows[0]["details"] == row["details"]


def test_start_and_complete_share_run_id():
    client = FakeClient()
    patch_client, patch_flag = _insert_on(client)
    with patch_client, patch_flag:
        hb.log_heartbeat("cleanup", "run-2", "start", "started")
        hb.log_heartbeat("cleanup", "run-2", "complete", "success",
                         deleted_count=0)
    assert len(client.inserted) == 2
    assert [r["details"]["phase"] for r in client.inserted] == [
        "start", "complete"]
    assert client.inserted[0]["details"]["run_id"] == \
        client.inserted[1]["details"]["run_id"] == "run-2"
    assert client.inserted[1]["details"]["deleted_count"] == 0


def test_error_status_keeps_error_level_and_text():
    client = FakeClient()
    patch_client, patch_flag = _insert_on(client)
    with patch_client, patch_flag:
        hb.log_heartbeat("digest", "run-3", "complete", "error",
                         error="boom")
    assert len(client.inserted) == 1
    row = client.inserted[0]
    assert row["level"] == "ERROR"
    assert row["details"]["status"] == "error"
    assert row["details"]["error"] == "boom"


def test_insert_failure_never_raises_and_retries_once(capsys):
    client = FakeClient(fail_executes=99)
    patch_client, patch_flag = _insert_on(client)
    with patch_client, patch_flag:
        hb.log_heartbeat("evaluator", "run-4", "complete", "success")
    assert client.executes == 2
    assert client.inserted == []
    err = capsys.readouterr().err
    assert "database insert failed" in err
    assert "run-4" in err


def test_transient_failure_recovers_on_retry():
    client = FakeClient(fail_executes=1)
    patch_client, patch_flag = _insert_on(client)
    with patch_client, patch_flag:
        hb.log_heartbeat("evaluator", "run-5", "complete", "success")
    assert client.executes == 2
    assert len(client.inserted) == 1
    assert client.inserted[0]["details"]["run_id"] == "run-5"


def test_disabled_database_handler_does_not_stop_the_row():
    """Regression for the 29 Dec 2026 loss: the logger's database
    handler is disabled after its first failure, and the heartbeat row
    still lands, because the insert no longer goes through it."""
    handler = DatabaseLogHandler()
    handler._warn_once("simulated first failure")
    assert handler._disabled
    client = FakeClient()
    patch_client, patch_flag = _insert_on(client)
    hb.logger.addHandler(handler)
    try:
        with patch_client, patch_flag:
            hb.log_heartbeat("cleanup", "run-6", "complete", "success",
                             deleted_count=0)
    finally:
        hb.logger.removeHandler(handler)
    assert len(client.inserted) == 1
    assert client.inserted[0]["details"]["run_id"] == "run-6"


def test_insert_skipped_when_db_logging_disabled():
    client = FakeClient()
    with patch.object(hb, "_get_service_client",
                      return_value=client), \
            patch.object(hb, "_db_logging_enabled",
                         return_value=False), \
            StderrCapture() as cap:
        hb.log_heartbeat("evaluator", "run-7", "complete", "success")
    assert client.inserted == []
    assert client.executes == 0
    assert len(cap.rows) == 1
    assert cap.rows[0]["details"]["run_id"] == "run-7"


def test_no_client_falls_back_to_stderr_only(capsys):
    with patch.object(hb, "_get_service_client",
                      return_value=None), \
            patch.object(hb, "_db_logging_enabled", return_value=True):
        hb.log_heartbeat("evaluator", "run-8", "complete", "success")
    err = capsys.readouterr().err
    assert "database insert failed" in err
    assert "run-8" in err
