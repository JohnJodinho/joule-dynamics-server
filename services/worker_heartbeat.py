"""Worker heartbeat rows (Phase 2 Workstream 2, item 2.2, finding FM2).

Every worker run writes two rows to public.app_logs, one at start and
one at completion, with matching run ids. A missed run is then a gap in
the heartbeat, not an absence of evidence, and the Tier 3 missed-run
check in services/operator_alerts.py reads these rows.

Message: "[worker-heartbeat]". Details carry worker, run_id, phase
("start" or "complete"), status ("started", "success" or "error") and
the run counts (checked, fired, sent, failed, plus deleted_count for
cleanup). The error text is included only on a failed completion, and
never holds a secret, key, token or session id.

Write path, changed 29 Dec 2026 after a live loss: the rows used to go
through the structured logger, whose database handler batches rows for
up to a second and disables itself after its first failure. On 29 Dec
2026 at 19:35 UTC a cleanup run dispatched during a deploy rollout
returned success, but only its start row reached app_logs; the
completion row sat in the handler buffer or was lost when the handler
disabled itself, the heartbeat check then answered 502, and the Tier 3
missed-run notice went out for a run that had succeeded. So the rows
are now written by a direct, synchronous insert with the service-role
client: the insert returns before the worker returns, no batching and
no shared logger state can eat a row. The structured logger here
writes to stderr only, so the Render log stream still holds the row
and no second database row is created.
"""

import json
import logging
import sys
import time
import uuid

from services.observability import (
    JsonFormatter,
    _db_logging_enabled,
    _sanitize_details,
    get_request_id,
    get_route,
    get_session_id,
)

HEARTBEAT_MESSAGE = "[worker-heartbeat]"

_RETRY_DELAY_SECONDS = 0.5

_client = None
_logger = None


def _get_stderr_logger() -> logging.Logger:
    """A logger writing JSON lines to stderr only, never to the database.

    Built by hand instead of setup_logger, because setup_logger also
    attaches the database queue handler, which would write a second
    app_logs row for every heartbeat. The name stays
    "services.worker_heartbeat" so existing log capture keeps working.
    """
    global _logger
    if _logger is not None:
        return _logger
    logger = logging.getLogger("services.worker_heartbeat")
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        logger.propagate = False
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
    _logger = logger
    return logger


logger = _get_stderr_logger()


def new_run_id() -> str:
    """A fresh run id, shared by the start and completion rows of one run."""
    return uuid.uuid4().hex


def _get_service_client():
    """Lazy service-role client for the direct heartbeat insert.

    Cached after the first build. Returns None when the Supabase URL
    or service-role key is not configured, so a misconfigured worker
    falls back to the stderr record instead of raising.
    """
    global _client
    if _client is not None:
        return _client
    try:
        import config

        url = config.SUPABASE_URL
        key = config.SUPABASE_SERVICE_ROLE_KEY
        if not url or not key:
            return None
        from supabase import create_client

        try:
            from supabase.lib.client_options import ClientOptions

            _client = create_client(
                url, key,
                options=ClientOptions(postgrest_client_timeout=5))
        except Exception:
            _client = create_client(url, key)
    except Exception:
        return None
    return _client


def _insert_row(row: dict) -> bool:
    """Insert one heartbeat row, with one retry on a transient failure.

    Retry choice: exactly one retry, after 0.5 seconds, with the
    cached client dropped first so the retry builds a fresh client
    instead of reusing a possibly dead connection. Two attempts at a
    5 second client timeout bound the worst case at about 10 seconds.
    A failure after the retry is not raised: the row is written to
    stderr with a db_insert_failed marker, so the Render log stream
    still holds it, and the worker keeps going.
    """
    global _client
    last_exc: Exception | None = None
    for attempt in range(2):
        client = _get_service_client()
        if client is None:
            last_exc = RuntimeError(
                "no Supabase service client for heartbeat insert")
            break
        try:
            client.table("app_logs").insert(row).execute()
            return True
        except Exception as exc:
            last_exc = exc
            _client = None
            if attempt == 0:
                time.sleep(_RETRY_DELAY_SECONDS)
    try:
        print(
            "[worker-heartbeat] database insert failed, "
            f"row kept in stream only: {last_exc} "
            f"{json.dumps(row, default=str)}",
            file=sys.stderr, flush=True)
    except Exception:
        pass
    return False


def log_heartbeat(
    worker: str,
    run_id: str,
    phase: str,
    status: str,
    checked: int = 0,
    fired: int = 0,
    sent: int = 0,
    failed: int = 0,
    deleted_count: int | None = None,
    error: str | None = None,
) -> None:
    """Write one heartbeat row for a worker run.

    Logging never raises and never breaks the worker. The row is
    inserted directly into public.app_logs, synchronously, before this
    call returns; a stderr JSON line with the same payload is written
    as well, so the Render log stream holds the row even if the insert
    fails. The insert is skipped only when database logging is
    disabled for tests (DISABLE_DB_LOGGING=1 or disable_db_logging()),
    the same switch that silences the structured logger; the stderr
    line is still written. The Tier 3 check reads the same row shape
    as before, so it needs no change.
    """
    try:
        details = {
            "worker": worker,
            "run_id": run_id,
            "phase": phase,
            "status": status,
            "checked": checked,
            "fired": fired,
            "sent": sent,
            "failed": failed,
        }
        if deleted_count is not None:
            details["deleted_count"] = deleted_count
        if error:
            details["error"] = str(error)
        level = "ERROR" if status == "error" else "INFO"
        row = {
            "level": level,
            "logger": "services.worker_heartbeat",
            "request_id": get_request_id(),
            "session_id": get_session_id(),
            "route": get_route(),
            "message": HEARTBEAT_MESSAGE,
            "details": _sanitize_details(details),
        }
        try:
            if status == "error":
                logger.error(HEARTBEAT_MESSAGE, extra={"details": details})
            else:
                logger.info(HEARTBEAT_MESSAGE, extra={"details": details})
        except Exception:
            pass
        if _db_logging_enabled():
            _insert_row(row)
    except Exception:
        pass
