"""Background worker: sends periodic digest emails for digest-type subscriptions.

The scheduler calls this every hour. A digest is sent when its chosen
hour has come round since it was last sent (Phase 2 WS2 2.3, decision
Q5: a missed digest sends at the next run, not a day late). A digest
that has never been sent waits for its first chosen hour; after that,
any run after the hour counts, so a skipped run at the due hour is
caught up by the next run that fires.
"""

from datetime import datetime, timedelta, timezone

from config import SUPABASE_SERVICE_ROLE_KEY, SUPABASE_URL
from services.email_service import build_criteria_summary, send_alert_email
from services.observability import setup_logger
from services.supabase_service import execute_tool_rpc
from services.worker_heartbeat import log_heartbeat, new_run_id
from workers.alert_evaluator import unwrap_rpc_result

logger = setup_logger(__name__)


def _get_service_client():
    """Lazy-import Supabase service client to avoid circular imports at module level."""
    from supabase import create_client
    return create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)


async def _compile_market_digest(market: str) -> str:
    """Compile a market digest from the live RPC shapes proved on 24 Dec 2026."""
    today = datetime.now(timezone.utc).date()
    snapshot = await execute_tool_rpc("get_market_snapshot", {
        "p_market": market,
        "p_start_date": (today - timedelta(days=6)).strftime("%Y-%m-%d"),
        "p_end_date": today.strftime("%Y-%m-%d"),
    })
    averages = await execute_tool_rpc("get_market_averages", {"market_param": market})
    spikes = await execute_tool_rpc("get_spike_alerts", {
        "p_market": market,
        "threshold_param": 25,
        "days_param": 7,
        "p_limit": 15,
    })

    body = f"<h3>Market Digest: {market}</h3>"
    body += "<h4>Snapshot</h4>"

    _rows, snap_data = unwrap_rpc_result(snapshot)
    if snap_data:
        body += (
            f"<p>Active Properties: {snap_data.get('active_properties', 'not available')}, "
            f"Avg Rate: {snap_data.get('avg_nightly_rate', 'not available')}/night, "
            f"Availability: {snap_data.get('availability_rate_pct', 'not available')}%</p>"
        )

    _rows, avg_data = unwrap_rpc_result(averages)
    if avg_data:
        body += "<h4>Market Averages</h4>"
        body += (
            f"<p>{avg_data.get('active_properties_with_rates', 'not available')} active "
            f"properties with rates. Average nightly rate "
            f"{avg_data.get('avg_nightly_rate', 'not available')}, trailing 7 day average "
            f"{avg_data.get('avg_trailing_7d_rate', 'not available')}, range "
            f"{avg_data.get('min_nightly_rate', 'not available')} to "
            f"{avg_data.get('max_nightly_rate', 'not available')} per night.</p>"
        )

    spike_data, _summary = unwrap_rpc_result(spikes, "items")
    if spike_data:
        body += "<h4>Notable Spikes (at or above 25%)</h4><ul>"
        for s in spike_data:
            body += (
                f"<li>{s.get('property_name', 'Unknown property')}: "
                f"{s.get('pct_above_trailing_avg', 'unknown')}% above trailing average "
                f"at {s.get('nightly_rate', 'unknown')}/night</li>"
            )
        body += "</ul>"
    else:
        body += "<p>No significant spikes in the last 7 days.</p>"

    return body


DEFAULT_DIGEST_HOUR_UTC = 8

_COLUMNS_WITH_TIMEZONE = (
    "id, email, criteria, unsubscribe_token, last_fired_at, digest_hour, "
    "subscriber_timezone"
)
_COLUMNS_WITHOUT_TIMEZONE = (
    "id, email, criteria, unsubscribe_token, last_fired_at, digest_hour"
)


def _fetch_digest_subs(client):
    """Fetch active confirmed digest subscriptions, tolerating a
    missing subscriber_timezone column. Phase 2 WS5 (G3): the column
    lands with the pending migration; until then the select retries
    without it, so digests keep sending."""
    try:
        result = (
            client.table("alert_subscriptions")
            .select(_COLUMNS_WITH_TIMEZONE)
            .eq("status", "active")
            .eq("confirmed", True)
            .eq("criteria_type", "digest")
            .execute()
        )
        return result.data or []
    except Exception as exc:
        text = str(exc)
        if "subscriber_timezone" not in text:
            raise
        logger.warning(
            "[digest] subscriber_timezone column missing; fetching "
            "digest subs without it")
        result = (
            client.table("alert_subscriptions")
            .select(_COLUMNS_WITHOUT_TIMEZONE)
            .eq("status", "active")
            .eq("confirmed", True)
            .eq("criteria_type", "digest")
            .execute()
        )
        return result.data or []


def backfill_missing_digest_hours(client=None) -> int:
    """Give every active confirmed digest row without a chosen hour
    the default 08:00 UTC, and log each one. Phase 2 WS5 (G3):
    legacy rows with a NULL digest_hour used to be skipped forever
    with an error log; now they are sent at the default hour instead.
    Returns the number of rows backfilled.
    """
    client = client or _get_service_client()
    try:
        result = (
            client.table("alert_subscriptions")
            .select("id")
            .eq("status", "active")
            .eq("confirmed", True)
            .eq("criteria_type", "digest")
            .is_("digest_hour", "null")
            .execute()
        )
    except Exception as exc:
        logger.error(f"[digest] backfill fetch failed: {exc}")
        return 0
    rows = result.data or []
    count = 0
    for row in rows:
        try:
            client.table("alert_subscriptions").update({
                "digest_hour": DEFAULT_DIGEST_HOUR_UTC,
            }).eq("id", row["id"]).execute()
            count += 1
            logger.info(
                "[digest] backfilled missing digest_hour to 08:00 UTC "
                f"for subscription {row['id']}")
        except Exception as exc:
            logger.error(
                f"[digest] backfill failed for subscription {row['id']}: {exc}")
    return count


async def send_pending_digests(now: datetime | None = None) -> dict:
    """Send digests whose chosen hour has come round since the last send.

    Returns the run counts, including "failed": digests that could not
    be sent (no chosen hour, a mail failure, or a per-subscription
    error). A failed fetch returns {"status": "error"} with zero
    counts (item 2.1). A heartbeat row is written at start and at
    completion, sharing one run id (item 2.2).
    """
    now = now or datetime.now(timezone.utc)
    run_id = new_run_id()
    log_heartbeat("digest", run_id, "start", "started")
    client = _get_service_client()
    # Phase 2 WS5 (G3): legacy rows with no chosen hour get the
    # default 08:00 UTC before the run, instead of being skipped
    # forever with an error log.
    backfill_missing_digest_hours(client)
    try:
        subs = _fetch_digest_subs(client)
    except Exception as exc:
        logger.error(f"[digest] failed to fetch digest subs: {exc}")
        log_heartbeat("digest", run_id, "complete", "error", error=str(exc))
        return {"status": "error", "message": str(exc),
                "checked": 0, "sent": 0, "failed": 0}

    sent_count = 0
    checked_count = 0
    failed_count = 0

    for sub in subs:
        checked_count += 1
        digest_hour = sub.get("digest_hour")
        if digest_hour is None:
            logger.error(
                f"[digest] subscription {sub['id']} has no chosen digest_hour; skipping"
            )
            failed_count += 1
            continue
        if not _is_send_window(sub, now):
            continue

        criteria = sub["criteria"] or {}
        frequency = criteria.get("frequency", "weekly")
        if not _is_due(sub.get("last_fired_at"), frequency, now=now):
            continue

        try:
            market = criteria.get("market", "All Markets")
            digest_body = await _compile_market_digest(market)
            summary = build_criteria_summary("digest", criteria)

            sent = await send_alert_email(sub["email"], summary, digest_body, sub["unsubscribe_token"])
        except Exception as exc:
            logger.error(
                f"[digest] digest failed for subscription {sub['id']}: {exc}; "
                "last_fired_at left unchanged so the next run retries"
            )
            failed_count += 1
            continue
        now_iso = now.isoformat()
        if not sent:
            logger.error(
                f"[digest] digest email failed for subscription {sub['id']}; "
                "last_fired_at left unchanged so the next run retries"
            )
            client.table("alert_subscriptions").update({
                "last_checked_at": now_iso,
            }).eq("id", sub["id"]).execute()
            failed_count += 1
            continue

        client.table("alert_subscriptions").update({
            "last_fired_at": now_iso,
            "last_checked_at": now_iso,
        }).eq("id", sub["id"]).execute()

        sent_count += 1
        logger.info(f"[digest] sent digest for sub {sub['id']}")

    logger.info(
        f"[digest] run complete: checked={checked_count} sent={sent_count} "
        f"failed={failed_count}"
    )
    log_heartbeat(
        "digest", run_id, "complete", "success",
        checked=checked_count, sent=sent_count, failed=failed_count)
    return {"status": "success", "checked": checked_count,
            "sent": sent_count, "failed": failed_count}


def _is_send_window(sub: dict, now: datetime) -> bool:
    """True when the digest hour has come round since the last send.

    A digest that has never been sent waits for its first chosen hour,
    so a new subscription is not sent early. After that, the send
    window opens at the chosen hour and stays open until the digest
    is sent, so a run skipped at the due hour is caught up by the
    next run (Q5), instead of waiting for the same hour tomorrow.
    """
    digest_hour = int(sub["digest_hour"])
    last_fired_at = sub.get("last_fired_at")
    if not last_fired_at:
        return now.hour == digest_hour
    fired_dt = datetime.fromisoformat(last_fired_at.replace("Z", "+00:00"))
    occurrence = now.replace(hour=digest_hour, minute=0, second=0, microsecond=0)
    if occurrence > now:
        occurrence -= timedelta(days=1)
    return occurrence > fired_dt


def _is_due(last_fired_at: str | None, frequency: str, now: datetime | None = None) -> bool:
    """Check if a digest subscription is due for sending."""
    if not last_fired_at:
        return True
    now = now or datetime.now(timezone.utc)
    fired_dt = datetime.fromisoformat(last_fired_at.replace("Z", "+00:00"))
    elapsed = now - fired_dt
    if frequency == "daily":
        return elapsed.total_seconds() >= 23 * 3600
    return elapsed.days >= 6
