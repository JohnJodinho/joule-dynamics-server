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
