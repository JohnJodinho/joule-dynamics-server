"""Structured logging for the Joule Dynamics backend (OBS-01).

Every log record is one JSON object with timestamp, level, logger name,
request id, session id, route, message and a details object for
structured extras (tool name, latency, token usage, model).

Records go to two places, never to a local file:

- stderr, as one JSON line each, so they appear in the Render log stream.
- the ``public.app_logs`` table in Supabase, written by a background
  listener thread in small batches, so logging never slows a request.

The request id is set per request by middleware in main.py and carried
in a context variable. The session id is set by the chat routes from
the resolved session. The route is the request path. Records emitted
outside a request (startup, workers) carry empty request and session
ids and an empty route.

The database writer disables itself after the first failure instead of
retrying on every record, and it never raises: logging must never break
the app. Set DISABLE_DB_LOGGING=1 (or call disable_db_logging()) in
tests so no Supabase call is attempted.
"""

import atexit
import json
import logging
import logging.handlers
import queue
import threading
import traceback
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

request_id_var: ContextVar[str] = ContextVar("request_id", default="")
session_id_var: ContextVar[str] = ContextVar("session_id", default="")
route_var: ContextVar[str] = ContextVar("route", default="")


def set_request_id(request_id: str) -> None:
    request_id_var.set(request_id or "")


def set_session_id(session_id: str) -> None:
    session_id_var.set(session_id or "")


def set_route(route: str) -> None:
    route_var.set(route or "")


def get_request_id() -> str:
    return request_id_var.get()


def get_session_id() -> str:
    return session_id_var.get()


def get_route() -> str:
    return route_var.get()


class DbCallCounter:
    """Per-request count of database calls, for the db_summary row.

    One counter lives on the request context (see db_counter_var). The
    logging helper in this module increments it on every per-call row,
    and the agent loop reads it when the turn ends. The app_logs
    INSERTs themselves never pass through the helper, so the count
    cannot include the logging of the count.
    """

    def __init__(self) -> None:
        self.total = 0
        self.by_operation: Dict[str, int] = {}
        self.by_name: Dict[str, int] = {}
        self.total_ms = 0.0

    def record(self, operation: str, name: str, latency_ms: float) -> None:
        self.total += 1
        self.by_operation[operation] = self.by_operation.get(operation, 0) + 1
        self.by_name[name] = self.by_name.get(name, 0) + 1
        self.total_ms += latency_ms

    def summary(self, path_used: str) -> Dict[str, Any]:
        return {
            "db_calls_total": self.total,
            "db_calls_by_operation": dict(self.by_operation),
            "db_calls_by_name": dict(self.by_name),
            "db_total_ms": round(self.total_ms, 1),
            "path_used": path_used,
        }


db_counter_var: ContextVar[Optional[DbCallCounter]] = ContextVar(
    "db_call_counter", default=None)


def reset_db_counter() -> DbCallCounter:
    """Starts a fresh per-request counter and returns it.

    Called by the chat routes before the session lookup, so the
    session liveness SELECT counts toward the turn it belongs to.
    """
    counter = DbCallCounter()
    db_counter_var.set(counter)
    return counter


def ensure_db_counter() -> DbCallCounter:
    """Returns the current per-request counter, creating one if needed.

    Called at the start of a chat turn so turns entered without the
    route (tests, workers) still get a summary row.
    """
    counter = db_counter_var.get()
    if counter is None:
        counter = reset_db_counter()
    return counter


def get_db_counter() -> Optional[DbCallCounter]:
    return db_counter_var.get()


def record_db_call(operation: str, name: str, latency_ms: float) -> None:
    """Adds one call to the current per-request counter, if there is one."""
    counter = db_counter_var.get()
    if counter is not None:
        counter.record(operation, name, latency_ms)


def log_db_call(
    logger: logging.Logger,
    *,
    db_call: str,
    operation: str,
    table: str,
    latency_ms: float,
    rows_returned: int,
    status: str,
    error: Optional[str] = None,
    args_keys: Any = (),
    payload_bytes: Optional[int] = None,
) -> None:
    """Logs one row per database call and counts it for the turn summary.

    Details carry parameter names only, never values: values can hold
    property names, and the alert path can hold email addresses.
    """
    details: Dict[str, Any] = {
        "db_call": db_call,
        "operation": operation,
        "table": table,
        "latency_ms": round(latency_ms, 1),
        "rows_returned": rows_returned,
        "status": status,
        "args_keys": sorted(str(k) for k in args_keys),
    }
    if payload_bytes is not None:
        details["payload_bytes"] = payload_bytes
    if status == "error" and error is not None:
        details["error"] = error
    logger.info(
        f"[db] {db_call} {operation} {status}",
        extra={"details": details},
    )
    record_db_call(operation, db_call, latency_ms)


class JsonFormatter(logging.Formatter):
    """Formats one log record as one JSON object."""

    def format(self, record: logging.LogRecord) -> str:
        details = getattr(record, "details", None)
        if not isinstance(details, dict):
            details = {}
        obj: Dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(
                record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "request_id": getattr(record, "request_id", None)
            or get_request_id(),
            "session_id": getattr(record, "session_id", None)
            or get_session_id(),
            "route": getattr(record, "route", None) or get_route(),
            "message": record.getMessage(),
            "details": details,
        }
        if record.exc_info:
            obj["exception"] = "".join(
                traceback.format_exception(*record.exc_info))
        return json.dumps(obj, default=str)


def _sanitize_details(details: Dict[str, Any]) -> Dict[str, Any]:
    """Keeps only JSON-safe values, stringifying anything else."""
    clean: Dict[str, Any] = {}
    for key, value in details.items():
        try:
            json.dumps(value)
            clean[str(key)] = value
        except (TypeError, ValueError):
            clean[str(key)] = str(value)
    return clean


class DatabaseLogHandler(logging.Handler):
    """Writes log records to public.app_logs in small batches.

    Runs in the queue listener thread, never on a request thread. The
    Supabase client is created lazily on the first flush. Any failure
    disables the handler after one stderr warning, so a dead database
    cannot slow or break logging.
    """

    _BATCH_SIZE = 20
    _FLUSH_AFTER_SECONDS = 1.0

    def __init__(self) -> None:
        super().__init__()
        self._buffer: List[Dict[str, Any]] = []
        self._last_flush = 0.0
        self._disabled = False
        self._client: Any = None
        self._client_tried = False
        self._lock = threading.Lock()

    def _get_client(self) -> Any:
        if self._client_tried:
            return self._client
        self._client_tried = True
        try:
            import config
            url = config.SUPABASE_URL
            key = config.SUPABASE_SERVICE_ROLE_KEY
            if not url or not key:
                return None
            from supabase import create_client
            try:
                from supabase.lib.client_options import ClientOptions
                self._client = create_client(
                    url, key,
                    options=ClientOptions(postgrest_client_timeout=5))
            except Exception:
                self._client = create_client(url, key)
        except Exception as exc:
            self._warn_once(f"database log client unavailable: {exc}")
        return self._client

    def _warn_once(self, message: str) -> None:
        if not self._disabled:
            try:
                import sys
                print(f"[db-log] disabled: {message}", file=sys.stderr,
                      flush=True)
            except Exception:
                pass
        self._disabled = True

    def emit(self, record: logging.LogRecord) -> None:
        if self._disabled:
            return
        try:
            details = getattr(record, "details", None)
            if not isinstance(details, dict):
                details = {}
            row = {
                "level": record.levelname,
                "logger": record.name,
                "request_id": getattr(record, "request_id", "") or "",
                "session_id": getattr(record, "session_id", "") or "",
                "route": getattr(record, "route", "") or "",
                "message": record.getMessage(),
                "details": _sanitize_details(details),
            }
            if record.exc_info:
                row["details"] = dict(row["details"])
                row["details"]["exception"] = "".join(
                    traceback.format_exception(*record.exc_info))
            import time
            with self._lock:
                self._buffer.append(row)
                now = time.monotonic()
                if (len(self._buffer) >= self._BATCH_SIZE
                        or now - self._last_flush >= self._FLUSH_AFTER_SECONDS):
                    self._flush_locked()
        except Exception:
            self.handleError(record)

    def _flush_locked(self) -> None:
        if not self._buffer:
            return
        rows, self._buffer = self._buffer, []
        import time
        self._last_flush = time.monotonic()
        client = self._get_client()
        if client is None:
            self._warn_once("no Supabase client for database logs")
            return
        try:
            client.table("app_logs").insert(rows).execute()
        except Exception as exc:
            self._warn_once(f"database log insert failed: {exc}")

    def flush(self) -> None:
        with self._lock:
            self._flush_locked()

    def close(self) -> None:
        try:
            self.flush()
        finally:
            super().close()


class _ContextStampingQueueHandler(logging.handlers.QueueHandler):
    """QueueHandler that stamps request context onto the record first.

    Context variables live on the thread that logs, and the listener
    thread cannot see them, so the context is copied onto the record
    here, in the originating thread, before it is queued.
    """

    def emit(self, record: logging.LogRecord) -> None:
        try:
            record.request_id = get_request_id()
            record.session_id = get_session_id()
            record.route = get_route()
        except Exception:
            pass
        super().emit(record)


_queue: Optional[queue.Queue] = None
_listener: Optional[logging.handlers.QueueListener] = None
_db_handler: Optional[DatabaseLogHandler] = None
_listener_lock = threading.Lock()
_db_logging_disabled = False


def _db_logging_enabled() -> bool:
    if _db_logging_disabled:
        return False
    import os
    return os.environ.get("DISABLE_DB_LOGGING", "") != "1"


def disable_db_logging() -> None:
    """Stops database logging for this process (tests)."""
    global _db_logging_disabled
    _db_logging_disabled = True
    listener = _listener
    if listener is not None:
        try:
            listener.stop()
        except Exception:
            pass


def _ensure_queue_listener() -> Optional[queue.Queue]:
    global _queue, _listener, _db_handler
    if _queue is not None:
        return _queue
    with _listener_lock:
        if _queue is not None:
            return _queue
        if not _db_logging_enabled():
            return None
        _queue = queue.Queue()
        _db_handler = DatabaseLogHandler()
        _listener = logging.handlers.QueueListener(
            _queue, _db_handler, respect_handler_level=True)
        _listener.start()
        atexit.register(_shutdown_listener)
        return _queue


def _shutdown_listener() -> None:
    listener = _listener
    if listener is not None:
        try:
            listener.stop()
        except Exception:
            pass


def setup_logger(name: str) -> logging.Logger:
    """Returns a logger writing one JSON object per record to stderr
    and, unless database logging is disabled, to public.app_logs.

    No log is written to any local file: the rotating file handler
    that used to write logs/app.log is removed entirely (OBS-01).
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        logger.propagate = False
        stderr_handler = logging.StreamHandler()
        stderr_handler.setFormatter(JsonFormatter())
        logger.addHandler(stderr_handler)
        log_queue = _ensure_queue_listener()
        if log_queue is not None:
            logger.addHandler(_ContextStampingQueueHandler(log_queue))
    return logger
