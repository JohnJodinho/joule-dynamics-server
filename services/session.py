"""
Database backed session history store (SES-01).

History lives in the `sessions` table, one row per session, so a restart
or a second worker does not lose or split it. The table is created by
misc/phase4_sessions_table.sql, which is not applied by this code.

Session ids are issued by the server only. A token is the raw 128 bit id
(32 hex chars), a dot, then the HMAC-SHA256 hex of the raw id, signed with
the server secret. The secret is SESSION_SIGNING_KEY, falling back to
INTERNAL_API_KEY when SESSION_SIGNING_KEY is unset. The secret value is
never logged and never hard coded here.

Public function names are unchanged from the in-memory store, so existing
callers keep working: get_history, append_message, get_context_window,
clear_session, active_session_count. Expired rows read as empty. No row is
created for an unverified id; issue_session_id is the only writer of new
rows for fresh ids, and append_message only writes for a row that already
exists or for an id the routes have verified.
"""

import hashlib
import hmac
import secrets
import string
import time
from datetime import datetime, timedelta, timezone

import config
from services.observability import log_db_call, setup_logger
from services.supabase_service import supabase_admin

logger = setup_logger(__name__)

MAX_HISTORY_MESSAGES = 10
SESSION_TTL_SECONDS = 3600

_TABLE = "sessions"


def _now() -> datetime:
    """Current UTC time, timezone aware."""
    return datetime.now(timezone.utc)


def _expiry(moment: datetime) -> datetime:
    """Expiry instant for a session touched at `moment`."""
    return moment + timedelta(seconds=SESSION_TTL_SECONDS)


def _signing_secret() -> str:
    """Server secret for signing session ids.

    SESSION_SIGNING_KEY first, INTERNAL_API_KEY as fallback. Read at call
    time so tests can set the config value without reimporting.
    """
    return getattr(config, "SESSION_SIGNING_KEY", "") or getattr(
        config, "INTERNAL_API_KEY", ""
    )


def _parse_instant(value):
    """Parses a stored timestamptz value to an aware datetime, or None."""
    if value is None:
        return None
    if isinstance(value, datetime):
        instant = value
    else:
        try:
            instant = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except ValueError:
            return None
    if instant.tzinfo is None:
        instant = instant.replace(tzinfo=timezone.utc)
    return instant


def _is_expired(row: dict, now: datetime) -> bool:
    """True when the row is past its expiry, or has no usable expiry."""
    expires_at = _parse_instant(row.get("expires_at"))
    if expires_at is not None:
        return now >= expires_at
    updated_at = _parse_instant(row.get("updated_at"))
    if updated_at is not None:
        return (now - updated_at).total_seconds() > SESSION_TTL_SECONDS
    return True


def _fetch_row(session_id: str):
    """Returns the sessions row for `session_id`, or None when absent."""
    started = time.monotonic()
    try:
        res = (
            supabase_admin.table(_TABLE)
            .select("id,messages,created_at,updated_at,expires_at")
            .eq("id", session_id)
            .execute()
        )
    except Exception as e:
        log_db_call(
            logger,
            db_call="table:sessions",
            operation="select",
            table=_TABLE,
            latency_ms=(time.monotonic() - started) * 1000,
            rows_returned=0,
            status="error",
            error=str(e)[:500],
            args_keys=["session_id"],
        )
        raise
    rows = res.data or []
    log_db_call(
        logger,
        db_call="table:sessions",
        operation="select",
        table=_TABLE,
        latency_ms=(time.monotonic() - started) * 1000,
        rows_returned=len(rows),
        status="ok",
        args_keys=["session_id"],
    )
    return rows[0] if rows else None


def _insert_row(session_id: str, messages: list, now: datetime) -> None:
    """Inserts a fresh row for `session_id`."""
    started = time.monotonic()
    try:
        supabase_admin.table(_TABLE).insert(
            {
                "id": session_id,
                "messages": messages,
                "created_at": now.isoformat(),
                "updated_at": now.isoformat(),
                "expires_at": _expiry(now).isoformat(),
            }
        ).execute()
    except Exception as e:
        log_db_call(
            logger,
            db_call="table:sessions",
            operation="insert",
            table=_TABLE,
            latency_ms=(time.monotonic() - started) * 1000,
            rows_returned=0,
            status="error",
            error=str(e)[:500],
            args_keys=["session_id", "messages", "now"],
        )
        raise
    log_db_call(
        logger,
        db_call="table:sessions",
        operation="insert",
        table=_TABLE,
        latency_ms=(time.monotonic() - started) * 1000,
        rows_returned=1,
        status="ok",
        args_keys=["session_id", "messages", "now"],
    )


def _update_row(session_id: str, messages: list, now: datetime) -> None:
    """Replaces the message list and refreshes the expiry of a live row."""
    started = time.monotonic()
    try:
        supabase_admin.table(_TABLE).update(
            {
                "messages": messages,
                "updated_at": now.isoformat(),
                "expires_at": _expiry(now).isoformat(),
            }
        ).eq("id", session_id).execute()
    except Exception as e:
        log_db_call(
            logger,
            db_call="table:sessions",
            operation="update",
            table=_TABLE,
            latency_ms=(time.monotonic() - started) * 1000,
            rows_returned=0,
            status="error",
            error=str(e)[:500],
            args_keys=["session_id", "messages", "now"],
        )
        raise
    log_db_call(
        logger,
        db_call="table:sessions",
        operation="update",
        table=_TABLE,
        latency_ms=(time.monotonic() - started) * 1000,
        rows_returned=1,
        status="ok",
        args_keys=["session_id", "messages", "now"],
    )


def issue_session_id() -> str:
    """Creates a signed server issued session id and its database row.

    Raises RuntimeError when no signing secret is configured, so issuance
    fails closed instead of signing with an empty secret.
    """
    secret = _signing_secret()
    if not secret:
        raise RuntimeError("Session signing secret is not configured")
    raw_id = secrets.token_hex(16)
    signature = hmac.new(
        secret.encode("utf-8"), raw_id.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    _insert_row(raw_id, [], _now())
    return f"{raw_id}.{signature}"


def verify_session_token(token) -> str | None:
    """Returns the raw id when `token` is a valid server issued token.

    Returns None for a missing, malformed or forged token, and when no
    signing secret is configured. Comparison uses hmac.compare_digest.
    """
    if not isinstance(token, str):
        return None
    parts = token.split(".")
    if len(parts) != 2:
        return None
    raw_id, signature = parts
    if len(raw_id) != 32 or any(c not in string.hexdigits for c in raw_id):
        return None
    if len(signature) != 64 or any(c not in string.hexdigits for c in signature):
        return None
    secret = _signing_secret()
    if not secret:
        return None
    expected = hmac.new(
        secret.encode("utf-8"), raw_id.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    if not hmac.compare_digest(expected, signature.lower()):
        return None
    return raw_id.lower()


def session_state(session_id: str) -> str:
    """Returns "live", "expired" or "unknown" for a session id.

    Phase 2 WS5 (G1, Q2): the routes tell an expired session apart
    from an invalid one, so an expired chat is answered with the
    expired wording and a fresh start, not a "not valid" message.
    Raises on a database error, as is_session_live does.
    """
    try:
        row = _fetch_row(session_id)
    except Exception as exc:
        logger.error(f"Session lookup failed: {exc}")
        raise
    if row is None:
        return "unknown"
    return "expired" if _is_expired(row, _now()) else "live"


def is_session_live(session_id: str) -> bool:
    """True only when a row exists for `session_id` and it has not expired."""
    try:
        row = _fetch_row(session_id)
    except Exception as exc:
        logger.error(f"Session lookup failed: {exc}")
        raise
    if row is None:
        return False
    return not _is_expired(row, _now())


def get_history(session_id: str) -> list[dict]:
    """Returns the stored message list, or an empty list when the session
    is unknown or expired. Never creates a row."""
    try:
        row = _fetch_row(session_id)
    except Exception as exc:
        logger.error(f"Session history read failed: {exc}")
        raise
    if row is None or _is_expired(row, _now()):
        return []
    return list(row.get("messages") or [])


def append_message(session_id: str, message: dict) -> bool:
    """Appends a message and trims to the 10 message cap.

    A missing row is inserted; an expired row is replaced with a fresh
    list holding only this message. Callers only reach here with a
    verified id, so no row is created for an unverified id.

    Returns True when storing this message dropped older messages
    past the cap (Phase 2 WS5, G1), so the caller can surface the
    trim notice on the reply the first time it happens in a session.
    """
    now = _now()
    row = _fetch_row(session_id)
    if row is None:
        _insert_row(session_id, [message], now)
        return False
    if _is_expired(row, now):
        _update_row(session_id, [message], now)
        return False
    history = list(row.get("messages") or [])
    history.append(message)
    trimmed = len(history) > MAX_HISTORY_MESSAGES
    if trimmed:
        history = history[-MAX_HISTORY_MESSAGES:]
    _update_row(session_id, history, now)
    return trimmed


def get_context_window(session_id: str, limit: int = 6) -> list[dict]:
    """Returns the last `limit` messages for injection into an LLM context."""
    return list(get_history(session_id)[-limit:])


def clear_session(session_id: str) -> None:
    """Deletes the session row (e.g. user logout)."""
    supabase_admin.table(_TABLE).delete().eq("id", session_id).execute()


def active_session_count() -> int:
    """Returns the number of sessions that have not expired."""
    now = _now()
    res = (
        supabase_admin.table(_TABLE)
        .select("id")
        .gt("expires_at", now.isoformat())
        .execute()
    )
    return len(res.data or [])
