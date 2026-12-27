"""Background worker: sends periodic digest emails for digest-type subscriptions.

The scheduler calls this every hour. A digest is sent only when the current
UTC hour matches the subscriber chosen digest_hour (decision 11), and only
when the daily or weekly frequency is due.
"""

from datetime import datetime, timedelta, timezone

from config import SUPABASE_SERVICE_ROLE_KEY, SUPABASE_URL
from services.email_service import build_criteria_summary, send_alert_email
from services.observability import setup_logger
from services.supabase_service import execute_tool_rpc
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


async def send_pending_digests(now: datetime | None = None) -> dict:
    """Send digests whose chosen hour is the current UTC hour and that are due."""
    now = now or datetime.now(timezone.utc)
    client = _get_service_client()
    try:
        result = (
            client.table("alert_subscriptions")
            .select("id, email, criteria, unsubscribe_token, last_fired_at, digest_hour")
            .eq("status", "active")
            .eq("confirmed", True)
            .eq("criteria_type", "digest")
            .execute()
        )
    except Exception as exc:
        logger.error(f"[digest] failed to fetch digest subs: {exc}")
        return {"status": "error", "message": str(exc)}

    subs = result.data or []
    sent_count = 0
    checked_count = 0

    for sub in subs:
        checked_count += 1
        digest_hour = sub.get("digest_hour")
        if digest_hour is None:
            logger.error(
                f"[digest] subscription {sub['id']} has no chosen digest_hour; skipping"
            )
            continue
        if int(digest_hour) != now.hour:
            continue

        criteria = sub["criteria"] or {}
        frequency = criteria.get("frequency", "weekly")
        if not _is_due(sub.get("last_fired_at"), frequency, now=now):
            continue

        market = criteria.get("market", "All Markets")
        digest_body = await _compile_market_digest(market)
        summary = build_criteria_summary("digest", criteria)

        sent = await send_alert_email(sub["email"], summary, digest_body, sub["unsubscribe_token"])
        now_iso = now.isoformat()
        if not sent:
            logger.error(
                f"[digest] digest email failed for subscription {sub['id']}; "
                "last_fired_at left unchanged so the next run retries"
            )
            client.table("alert_subscriptions").update({
                "last_checked_at": now_iso,
            }).eq("id", sub["id"]).execute()
            continue

        client.table("alert_subscriptions").update({
            "last_fired_at": now_iso,
            "last_checked_at": now_iso,
        }).eq("id", sub["id"]).execute()

        sent_count += 1
        logger.info(f"[digest] sent digest for sub {sub['id']}")

    logger.info(f"[digest] run complete: checked={checked_count} sent={sent_count}")
    return {"status": "success", "checked": checked_count, "sent": sent_count}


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
