"""Tier 3 operator alerting: missed scheduler runs (Phase 2 WS2, item 2.4).

Reporting contract, finding FM2: if no successful worker heartbeat row
exists in the last 2 hours, flag it. The channel is email to the
operator address John chose in Q9 (config.OPERATOR_ALERT_EMAIL), sent
through the existing email service (Resend), so no new mail channel is
built here.

The check reads public.app_logs through the service role client, the
same client the database log handler writes with. It looks for
"[worker-heartbeat]" rows with phase "complete" and status "success"
in the window. A notice is sent at most once per window: if an
"[operator-alert]" row for the same alert already exists in the
window, the check returns flagged without sending again.

This module never raises for a missed run. A missed run is a result
("flagged"), not an exception. It returns {"status": "error"} only
when the check itself could not run, so the caller can fail honestly
instead of reporting a check that never happened.
"""

from datetime import datetime, timedelta, timezone

from config import (
    OPERATOR_ALERT_EMAIL,
    OPERATOR_MISSED_RUN_HOURS,
    SUPABASE_SERVICE_ROLE_KEY,
    SUPABASE_URL,
)
from services.email_service import send_email
from services.observability import setup_logger
from services.worker_heartbeat import HEARTBEAT_MESSAGE

logger = setup_logger(__name__)

OPERATOR_ALERT_MESSAGE = "[operator-alert]"
ALERT_MISSED_WORKER_RUNS = "missed_worker_runs"


def _get_service_client():
    """Lazy-import Supabase service client to avoid circular imports."""
    from supabase import create_client

    return create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)


def _is_success_heartbeat(row: dict) -> bool:
    details = row.get("details") or {}
    return (
        isinstance(details, dict)
        and details.get("phase") == "complete"
        and details.get("status") == "success"
    )


def _is_same_alert(row: dict, alert: str) -> bool:
    details = row.get("details") or {}
    return isinstance(details, dict) and details.get("alert") == alert


async def check_missed_worker_runs(
    now: datetime | None = None,
    client=None,
    send_notice: bool = True,
) -> dict:
    """Check for a successful worker heartbeat in the last window.

    Returns {"status": "ok"} when a heartbeat was seen, {"status":
    "flagged"} when none was seen (with "sent" saying whether the
    notice email went out, and "already_notified" when one was already
    sent inside the window), or {"status": "error"} when the app_logs
    read itself failed.
    """
    now = now or datetime.now(timezone.utc)
    window_start = now - timedelta(hours=OPERATOR_MISSED_RUN_HOURS)
    client = client or _get_service_client()
    try:
        result = (
            client.table("app_logs")
            .select("message, details, created_at")
            .in_("message", [HEARTBEAT_MESSAGE, OPERATOR_ALERT_MESSAGE])
            .gte("created_at", window_start.isoformat())
            .execute()
        )
    except Exception as exc:
        logger.error(f"[operator-alert] heartbeat check failed: {exc}")
        return {"status": "error", "message": str(exc)}

    rows = result.data or []
    # Recency is checked here in Python as well as in the query, so a
    # row only counts when its own timestamp is inside the window. A
    # row with no parseable timestamp cannot prove recency and is
    # ignored for both the healthy check and the dedup check.
    recent_rows = []
    for row in rows:
        created_at = row.get("created_at")
        if not created_at:
            continue
        try:
            stamped = datetime.fromisoformat(
                str(created_at).replace("Z", "+00:00"))
        except ValueError:
            continue
        if stamped >= window_start:
            recent_rows.append(row)
    heartbeats = [r for r in recent_rows
                  if r.get("message") == HEARTBEAT_MESSAGE]
    if any(_is_success_heartbeat(r) for r in heartbeats):
        return {
            "status": "ok",
            "checked_heartbeats": len(heartbeats),
            "message": (
                "A successful worker heartbeat was seen in the last "
                f"{OPERATOR_MISSED_RUN_HOURS} hours."
            ),
        }

    last_heartbeat = max(
        (r.get("created_at") for r in rows
         if r.get("message") == HEARTBEAT_MESSAGE and r.get("created_at")),
        default=None,
    )
    already_notified = any(
        r.get("message") == OPERATOR_ALERT_MESSAGE
        and _is_same_alert(r, ALERT_MISSED_WORKER_RUNS)
        for r in recent_rows
    )
    if already_notified:
        return {
            "status": "flagged",
            "sent": False,
            "already_notified": True,
            "last_heartbeat_at": last_heartbeat,
            "message": "No successful worker heartbeat in the window; already notified.",
        }

    subject = "Pulse AI operator alert: no scheduler heartbeat in 2 hours"
    body = (
        "<p>No Pulse AI worker run has reported a successful heartbeat "
        f"in the last {OPERATOR_MISSED_RUN_HOURS} hours.</p>"
        f"<p>Last heartbeat seen: {last_heartbeat or 'none in the window'}.</p>"
        "<p>Check the alert-scheduler workflow runs in GitHub Actions. "
        "If the schedule is skipping runs, alerts are evaluated late "
        "and digests wait for the next run that fires.</p>"
    )
    sent = False
    if send_notice:
        sent = await send_email(OPERATOR_ALERT_EMAIL, subject, body)
    logger.info(
        OPERATOR_ALERT_MESSAGE,
        extra={"details": {
            "alert": ALERT_MISSED_WORKER_RUNS,
            "sent": sent,
            "last_heartbeat_at": last_heartbeat,
            "window_hours": OPERATOR_MISSED_RUN_HOURS,
        }},
    )
    return {
        "status": "flagged",
        "sent": sent,
        "already_notified": False,
        "last_heartbeat_at": last_heartbeat,
        "message": (
            "No successful worker heartbeat in the last "
            f"{OPERATOR_MISSED_RUN_HOURS} hours."
        ),
    }


# --- Phase 2 Workstream 7: operator alerting, Tiers 1 to 3 -------------------
#
# Tier 1 (log only) is verified, not built, in the paths that retry:
# groq_call already logs a warning row per retry and an info row on
# success (services/groq_client.py), so a transient failure that
# retried and succeeded is visible in app_logs and fires nothing.
# The one silent retry path was the embedding client: _request in
# services/embedding_service.py retried 429, 503 and 504 with no log
# row at all. That file now logs a row when a retried request
# succeeds. Worker sends have no in-run retry: a failed send is
# retried by the next worker run, and the run's failed count carries
# it (see the background-send check below).
#
# Tier 2 is the daily failure summary (send_daily_failure_summary).
# Tier 3 is the immediate notice: daily quota exhausted
# (notify_daily_quota_exhausted), missed scheduler runs (the WS2
# check_missed_worker_runs above, reused unchanged), background sends
# failing three runs in a row, embedding failing three turns in a
# row, and Supabase down for more than one check in a row. Every
# Tier 3 notice is sent at most once per window for its alert, and
# the dedup is a prior "[operator-alert]" row for the same alert
# inside the window, the same pattern the WS2 check already uses.
# No new table is added: every count below is read from the app_logs
# rows the code already writes.

ALERT_DAILY_QUOTA_EXHAUSTED = "daily_quota_exhausted"
ALERT_BACKGROUND_SEND_FAILURES = "background_send_failures"
ALERT_EMBEDDING_FAILURES = "embedding_failures"
ALERT_SUPABASE_DOWN = "supabase_down"
ALERT_DAILY_FAILURE_SUMMARY = "daily_failure_summary"

# Failure modes for the Tier 2 summary, from Phase 1 section H.
# rpc:<name> carries the RPC or table name from the [db] row.
_FAILURE_MODE_GROQ_CALL = "groq_call"
_FAILURE_MODE_EMBED = "embed"
_FAILURE_MODE_RESEND_SEND = "resend_send"
_FAILURE_MODE_DIGEST_SEND = "digest_send"
_FAILURE_MODE_SESSION_STORE = "session_store"
_FAILURE_MODE_DASHBOARD_READ = "dashboard_read"
_FAILURE_MODE_ADMISSION_CONTROL = "admission_control"
_FAILURE_MODE_CAP_HIT = "cap_hit"

_GROQ_FAILURE_STATUSES = frozenset({
    "retry",
    "error",
    "daily_limit",
    "timeout",
    "retry_skipped_deadline",
})

_EMBED_FAILURE_PREFIXES = (
    "Methodology RAG retrieval failed",
    "Methodology RAG embedding failed",
)
_EMBED_SUCCESS_MESSAGE = "[rag] methodology_retrieval"
_DB_MESSAGE_PREFIX = "[db] "
_CAP_HIT_MESSAGE = "[agent_loop] cap_hit"
_EMAIL_FAILED_PREFIX = "[email] failed"


def _parse_row_time(row: dict):
    """The created_at of a log row as an aware datetime, or None."""
    created_at = row.get("created_at")
    if not created_at:
        return None
    try:
        return datetime.fromisoformat(str(created_at).replace("Z", "+00:00"))
    except ValueError:
        return None


def _rows_in_window(rows: list, window_start: datetime) -> list:
    """Rows whose own timestamp is inside the window. A row with no
    parseable timestamp cannot prove recency and is ignored."""
    kept = []
    for row in rows:
        stamped = _parse_row_time(row)
        if stamped is not None and stamped >= window_start:
            kept.append(row)
    return kept


def _fetch_rows(client, messages: list, since: datetime):
    """app_logs rows for the given messages since a time, or None
    when the read itself failed. Recency is also checked in Python
    by _rows_in_window, so a row only counts when its own timestamp
    is inside the window."""
    try:
        result = (
            client.table("app_logs")
            .select("message, details, created_at, request_id")
            .in_("message", messages)
            .gte("created_at", since.isoformat())
            .execute()
        )
    except Exception as exc:
        logger.error(f"[operator-alert] app_logs read failed: {exc}")
        return None
    return result.data or []


def _fetch_all_rows(client, since: datetime):
    """Every app_logs row since a time, or None when the read failed.
    Used by the Tier 2 summary, which classifies rows by message
    instead of fetching one message at a time."""
    try:
        result = (
            client.table("app_logs")
            .select("message, details, created_at, request_id")
            .gte("created_at", since.isoformat())
            .execute()
        )
    except Exception as exc:
        logger.error(f"[operator-alert] app_logs read failed: {exc}")
        return None
    return result.data or []


def _already_notified(rows: list, alert: str, window_start: datetime) -> bool:
    """True when an "[operator-alert]" row for this alert already
    exists inside the window."""
    return any(
        row.get("message") == OPERATOR_ALERT_MESSAGE
        and _is_same_alert(row, alert)
        for row in _rows_in_window(rows, window_start)
    )


def _log_alert(alert: str, sent: bool, extra: dict | None = None) -> None:
    """One "[operator-alert]" row for a notice, so the next check in
    the window sees it and does not send again."""
    details = {"alert": alert, "sent": sent}
    if extra:
        details.update(extra)
    logger.info(OPERATOR_ALERT_MESSAGE, extra={"details": details})


async def _send_notice(alert: str, subject: str, body: str,
                       send_notice: bool, extra: dict | None = None) -> bool:
    """Sends one operator email and logs the alert row. Returns
    whether the mail went out."""
    sent = False
    if send_notice:
        sent = await send_email(OPERATOR_ALERT_EMAIL, subject, body)
    _log_alert(alert, sent, extra)
    return sent


# --- Tier 3a: daily quota exhausted ------------------------------------------


async def notify_daily_quota_exhausted(
    now: datetime | None = None,
    client=None,
    send_notice: bool = True,
) -> dict:
    """Tier 3 notice for the first daily-limit 429 of a UTC day.

    The route calls this when it answers DAILY_LIMIT_EXCEEDED. A
    second exhausted turn the same day finds the first notice row
    and sends nothing. The window is the UTC calendar day, so the
    notice resets with the Groq daily quota at midnight UTC.
    Returns {"status": "sent"} (with "sent"), {"status":
    "already_notified"} (no second mail), or {"status": "error"}
    when the app_logs read itself failed.
    """
    now = now or datetime.now(timezone.utc)
    day_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    client = client or _get_service_client()
    rows = _fetch_rows(
        client, [OPERATOR_ALERT_MESSAGE], day_start)
    if rows is None:
        return {"status": "error", "message": "app_logs read failed"}
    if _already_notified(rows, ALERT_DAILY_QUOTA_EXHAUSTED, day_start):
        return {
            "status": "already_notified",
            "sent": False,
            "message": "Daily quota notice already sent today.",
        }
    subject = "Pulse AI operator alert: daily AI allowance used up"
    body = (
        "<p>The daily Groq allowance is used up. Chat is answering "
        "with the daily-limit message until the quota resets at "
        "midnight UTC.</p>"
        "<p>No action is needed unless the allowance keeps running "
        "out early in the day. The options then are a paid Groq tier "
        "or fewer turns per day.</p>"
    )
    sent = await _send_notice(
        ALERT_DAILY_QUOTA_EXHAUSTED, subject, body, send_notice)
    return {
        "status": "sent",
        "sent": sent,
        "message": "Daily quota exhausted; operator notified.",
    }


# --- Tier 3c: background sends failing three runs in a row -------------------


def _worker_completion_streak(rows: list, worker: str) -> int:
    """Consecutive most recent completion rows for one worker whose
    run reported failed sends. A completion with failed 0, or an
    error completion (the fetch failed, so nothing was sent), breaks
    the streak: a fetch failure is a Supabase problem, not a send
    problem, and the Supabase check below covers it."""
    completions = [
        row for row in rows
        if row.get("message") == HEARTBEAT_MESSAGE
        and isinstance(row.get("details"), dict)
        and row["details"].get("worker") == worker
        and row["details"].get("phase") == "complete"
    ]
    completions.sort(
        key=lambda row: _parse_row_time(row) or datetime.min.replace(
            tzinfo=timezone.utc),
        reverse=True,
    )
    streak = 0
    for row in completions:
        details = row.get("details") or {}
        if (details.get("status") == "success"
                and (details.get("failed") or 0) > 0):
            streak += 1
        else:
            break
    return streak


async def check_consecutive_background_send_failures(
    now: datetime | None = None,
    client=None,
    send_notice: bool = True,
) -> dict:
    """Tier 3 notice when the evaluator or the digest sender reports
    failed sends on three consecutive worker runs.

    The streak is read from the heartbeat completion rows the
    workers already write (failed count per run), so no new table
    is needed. A run with no failed sends breaks the streak. One
    notice goes out per worker per 24 hours while the streak holds.
    Returns {"status": "ok"} when no worker is on a streak of 3,
    {"status": "flagged"} when one is, or {"status": "error"} when
    the app_logs read itself failed.
    """
    now = now or datetime.now(timezone.utc)
    window_start = now - timedelta(hours=72)
    dedup_start = now - timedelta(hours=24)
    client = client or _get_service_client()
    rows = _fetch_rows(
        client, [HEARTBEAT_MESSAGE, OPERATOR_ALERT_MESSAGE], window_start)
    if rows is None:
        return {"status": "error", "message": "app_logs read failed"}
    recent = _rows_in_window(rows, window_start)
    flagged_workers = {
        worker: _worker_completion_streak(recent, worker)
        for worker in ("evaluator", "digest")
    }
    flagged_workers = {
        worker: streak
        for worker, streak in flagged_workers.items()
        if streak >= 3
    }
    if not flagged_workers:
        return {"status": "ok", "message": "No worker on a 3-run send-failure streak."}
    if _already_notified(rows, ALERT_BACKGROUND_SEND_FAILURES, dedup_start):
        return {
            "status": "flagged",
            "sent": False,
            "already_notified": True,
            "workers": flagged_workers,
            "message": "Background sends failing 3 runs in a row; already notified.",
        }
    names = ", ".join(
        f"{worker} ({streak} runs)" for worker, streak
        in sorted(flagged_workers.items()))
    subject = "Pulse AI operator alert: background sends failing 3 runs in a row"
    body = (
        f"<p>Background mail sends have failed on 3 consecutive runs: {names}.</p>"
        "<p>Each failed send leaves the subscription to retry on the "
        "next run, so subscribers are getting nothing while this holds. "
        "Check whether Resend is down before anything else.</p>"
    )
    sent = await _send_notice(
        ALERT_BACKGROUND_SEND_FAILURES, subject, body, send_notice,
        extra={"workers": flagged_workers})
    return {
        "status": "flagged",
        "sent": sent,
        "already_notified": False,
        "workers": flagged_workers,
        "message": "Background sends failing 3 runs in a row.",
    }


# --- Tier 3: embedding failing three turns in a row --------------------------


async def check_embedding_failure_streak(
    now: datetime | None = None,
    client=None,
    send_notice: bool = True,
) -> dict:
    """Tier 3 notice when methodology retrieval fails for 3 turns in
    a row.

    Counted only on the methodology path, because it is the one
    embedding path with both a failure row ("Methodology RAG
    retrieval failed") and a success row ("[rag]
    methodology_retrieval") in app_logs, so a successful turn breaks
    the streak and the count is honest. Amara RAG and tool discovery
    log a failure row but no success row, so a later successful turn
    would not break their streak and counting them would over-fire;
    those two paths are recorded as unproven for this trigger, not
    counted. Turns are told apart by request_id.
    Returns {"status": "ok"}, {"status": "flagged"} or {"status":
    "error"} as for the other streak checks.
    """
    now = now or datetime.now(timezone.utc)
    window_start = now - timedelta(hours=24)
    client = client or _get_service_client()
    # The failure messages carry an error suffix, so an exact-match
    # query cannot fetch them. Read the whole window and filter in
    # Python, as the Tier 2 summary does.
    rows = _fetch_all_rows(client, window_start)
    if rows is None:
        return {"status": "error", "message": "app_logs read failed"}
    recent = _rows_in_window(rows, window_start)
    recent.sort(
        key=lambda row: _parse_row_time(row) or datetime.min.replace(
            tzinfo=timezone.utc),
        reverse=True,
    )
    failed_turns: set[str] = set()
    for row in recent:
        message = row.get("message") or ""
        if message == _EMBED_SUCCESS_MESSAGE:
            break
        if any(message.startswith(prefix)
               for prefix in _EMBED_FAILURE_PREFIXES):
            key = (
                str(row.get("request_id") or "")
                + "|" + str(row.get("created_at") or "")
            )
            failed_turns.add(key)
    if len(failed_turns) < 3:
        return {"status": "ok", "message": "Embedding has not failed 3 turns in a row."}
    if _already_notified(rows, ALERT_EMBEDDING_FAILURES, window_start):
        return {
            "status": "flagged",
            "sent": False,
            "already_notified": True,
            "failed_turns": len(failed_turns),
            "message": "Embedding failing 3 turns in a row; already notified.",
        }
    subject = "Pulse AI operator alert: embedding failing 3 turns in a row"
    body = (
        f"<p>Methodology retrieval has failed on {len(failed_turns)} "
        "turns in a row. Methodology questions are being answered "
        "without retrieved documents.</p>"
        "<p>Check the embedding service health endpoint before "
        "anything else.</p>"
    )
    sent = await _send_notice(
        ALERT_EMBEDDING_FAILURES, subject, body, send_notice,
        extra={"failed_turns": len(failed_turns)})
    return {
        "status": "flagged",
        "sent": sent,
        "already_notified": False,
        "failed_turns": len(failed_turns),
        "message": "Embedding failing 3 turns in a row.",
    }


# --- Tier 3: Supabase down for more than one check in a row ------------------


async def check_supabase_failure_streak(
    now: datetime | None = None,
    client=None,
    send_notice: bool = True,
) -> dict:
    """Tier 3 notice when the database is down for more than one
    check in a row.

    A check here is one worker run: the evaluator and digest
    heartbeats already record a completion row with status "error"
    when their Supabase fetch fails. Two consecutive error
    completions (distinct run ids) mean the database failed two
    checks running, so this flags Tier 3; a single failed check is
    Tier 2 only and stays in the daily summary. The readiness probe
    itself writes no log row, so it cannot be counted from app_logs;
    the worker heartbeats are the checks that leave rows.
    Returns {"status": "ok"}, {"status": "flagged"} or {"status":
    "error"} as for the other streak checks.
    """
    now = now or datetime.now(timezone.utc)
    window_start = now - timedelta(hours=24)
    client = client or _get_service_client()
    rows = _fetch_rows(
        client, [HEARTBEAT_MESSAGE, OPERATOR_ALERT_MESSAGE], window_start)
    if rows is None:
        return {"status": "error", "message": "app_logs read failed"}
    recent = _rows_in_window(rows, window_start)
    completions = [
        row for row in recent
        if row.get("message") == HEARTBEAT_MESSAGE
        and isinstance(row.get("details"), dict)
        and row["details"].get("phase") == "complete"
    ]
    completions.sort(
        key=lambda row: _parse_row_time(row) or datetime.min.replace(
            tzinfo=timezone.utc),
        reverse=True,
    )
    error_runs: set[str] = set()
    for row in completions:
        details = row.get("details") or {}
        if details.get("status") == "error":
            error_runs.add(str(details.get("run_id") or row.get("created_at")))
        else:
            break
    if len(error_runs) < 2:
        return {"status": "ok", "message": "Supabase has not failed two checks in a row."}
    if _already_notified(rows, ALERT_SUPABASE_DOWN, window_start):
        return {
            "status": "flagged",
            "sent": False,
            "already_notified": True,
            "failed_checks": len(error_runs),
            "message": "Supabase down for more than one check; already notified.",
        }
    subject = "Pulse AI operator alert: database down for more than one check"
    body = (
        f"<p>Supabase has failed {len(error_runs)} worker checks in a "
        "row. Chat is answering 503 at the session check and no "
        "alerts are being evaluated.</p>"
        "<p>Check Supabase status before anything else.</p>"
    )
    sent = await _send_notice(
        ALERT_SUPABASE_DOWN, subject, body, send_notice,
        extra={"failed_checks": len(error_runs)})
    return {
        "status": "flagged",
        "sent": sent,
        "already_notified": False,
        "failed_checks": len(error_runs),
        "message": "Supabase down for more than one check in a row.",
    }


# --- Combined check, run by the heartbeat endpoint ---------------------------


async def check_operator_alerts(
    now: datetime | None = None,
    client=None,
    send_notice: bool = True,
) -> dict:
    """Runs every Tier 3 check that reads app_logs: missed worker
    runs, background send streak, embedding streak, and Supabase
    streak. The heartbeat endpoint calls this once per scheduled
    run, so every check is evaluated hourly after the workers, and
    again on the daily cleanup run. Returns {"status": "ok"} when
    nothing flagged, {"status": "flagged"} when any check flagged,
    or {"status": "error"} when a check could not run and nothing
    flagged.
    """
    now = now or datetime.now(timezone.utc)
    checks = {
        "missed_worker_runs": await check_missed_worker_runs(
            now=now, client=client, send_notice=send_notice),
        "background_send_failures": await check_consecutive_background_send_failures(
            now=now, client=client, send_notice=send_notice),
        "embedding_failures": await check_embedding_failure_streak(
            now=now, client=client, send_notice=send_notice),
        "supabase_down": await check_supabase_failure_streak(
            now=now, client=client, send_notice=send_notice),
    }
    statuses = [result.get("status") for result in checks.values()]
    if "flagged" in statuses:
        status = "flagged"
    elif "error" in statuses:
        status = "error"
    else:
        status = "ok"
    return {"status": status, "checks": checks}


# --- Tier 2: daily failure summary -------------------------------------------


def classify_failure_row(row: dict) -> str | None:
    """The section H failure mode for one app_logs row, or None when
    the row is not a failure. Success rows, operator alert rows and
    unclassified rows are not counted: the summary lists failure
    counts only."""
    message = row.get("message") or ""
    details = row.get("details") or {}
    if not isinstance(details, dict):
        details = {}
    if message == OPERATOR_ALERT_MESSAGE:
        return None
    if message.startswith("[groq_call]"):
        if details.get("status") in _GROQ_FAILURE_STATUSES:
            return _FAILURE_MODE_GROQ_CALL
        return None
    if message.startswith(_DB_MESSAGE_PREFIX):
        if details.get("status") == "error":
            name = details.get("db_call") or ""
            if details.get("operation") != "rpc" and details.get("table"):
                name = details.get("table")
            return f"rpc:{name}"
        return None
    if any(message.startswith(prefix)
           for prefix in _EMBED_FAILURE_PREFIXES):
        return _FAILURE_MODE_EMBED
    if message.startswith("[tools] discover_tools failed"):
        return _FAILURE_MODE_EMBED
    if message.startswith("Embedding service failed for RAG chat"):
        return _FAILURE_MODE_EMBED
    if message.startswith(_EMAIL_FAILED_PREFIX):
        return _FAILURE_MODE_RESEND_SEND
    if message.startswith("[evaluator] alert email failed"):
        return _FAILURE_MODE_RESEND_SEND
    if message.startswith("[digest] digest email failed"):
        return _FAILURE_MODE_DIGEST_SEND
    if message.startswith("[digest] digest failed"):
        return _FAILURE_MODE_DIGEST_SEND
    if message.startswith("[evaluator] failed to fetch subscriptions"):
        return "rpc:alert_subscriptions"
    if message.startswith("[digest] failed to fetch digest subs"):
        return "rpc:alert_subscriptions"
    if message.startswith("Session lookup failed"):
        return _FAILURE_MODE_SESSION_STORE
    if message.startswith("Dashboard read failed"):
        return _FAILURE_MODE_DASHBOARD_READ
    if details.get("failure_point") == "admission_control":
        return _FAILURE_MODE_ADMISSION_CONTROL
    if message == _CAP_HIT_MESSAGE:
        return _FAILURE_MODE_CAP_HIT
    return None


def build_daily_failure_summary(rows: list, now: datetime) -> dict:
    """Counts failures by failure mode over the given rows (already
    limited to the last 24 hours). Returns the counts dict, empty
    when no failure rows were found."""
    counts: dict[str, int] = {}
    for row in rows:
        mode = classify_failure_row(row)
        if mode is not None:
            counts[mode] = counts.get(mode, 0) + 1
    return counts


def render_daily_failure_summary(counts: dict, now: datetime) -> str:
    """The summary email body: a header line and one count per
    failure mode, and nothing else."""
    header = (
        "Pulse AI daily failure summary for the 24 hours to "
        f"{now.strftime('%Y-%m-%d %H:%M')} UTC."
    )
    if not counts:
        return header + "\nNo failures recorded."
    lines = [header] + [
        f"{mode}: {count}"
        for mode, count in sorted(counts.items())
    ]
    return "\n".join(lines)


async def send_daily_failure_summary(
    now: datetime | None = None,
    client=None,
    send_notice: bool = True,
) -> dict:
    """Tier 2 daily failure summary: one short email to the operator
    listing the failure counts by mode for the last 24 hours, and
    nothing else. Sent once per day: a prior summary row for the
    same alert inside the last 24 hours means already sent, and no
    second mail goes out. Returns {"status": "sent"} (with "sent"
    and "counts"), {"status": "already_sent"}, or {"status":
    "error"} when the app_logs read itself failed.
    """
    now = now or datetime.now(timezone.utc)
    window_start = now - timedelta(hours=24)
    client = client or _get_service_client()
    rows = _fetch_all_rows(client, window_start)
    if rows is None:
        return {"status": "error", "message": "app_logs read failed"}
    recent = _rows_in_window(rows, window_start)
    counts = build_daily_failure_summary(recent, now)
    if _already_notified(rows, ALERT_DAILY_FAILURE_SUMMARY, window_start):
        return {
            "status": "already_sent",
            "sent": False,
            "counts": counts,
            "message": "Daily failure summary already sent in the last 24 hours.",
        }
    body = render_daily_failure_summary(counts, now)
    html_body = "<p>" + body.replace("\n", "</p><p>") + "</p>"
    sent = await _send_notice(
        ALERT_DAILY_FAILURE_SUMMARY,
        "Pulse AI daily failure summary",
        html_body, send_notice,
        extra={"counts": counts})
    return {
        "status": "sent",
        "sent": sent,
        "counts": counts,
        "message": "Daily failure summary sent.",
    }
