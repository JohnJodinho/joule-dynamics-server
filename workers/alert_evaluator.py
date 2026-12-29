"""Background worker: evaluates active alert subscriptions against fresh data.

Reuses existing Supabase RPCs via execute_tool_rpc(). Each evaluator reads
the live RPC return shape proved on 24 Dec 2026 and returns
(condition_met, alert_body, fired_value). The fired value is stored on the
subscription so the same data does not fire again (ALR-02).
"""

from datetime import datetime, timezone, timedelta

from config import ALERT_COOLDOWN_HOURS, SUPABASE_SERVICE_ROLE_KEY, SUPABASE_URL
from services.email_service import build_criteria_summary, send_alert_email
from services.observability import setup_logger
from services.supabase_service import execute_tool_rpc
from services.worker_heartbeat import log_heartbeat, new_run_id

logger = setup_logger(__name__)


def _get_service_client():
    """Lazy-import Supabase service client to avoid circular imports at module level."""
    from supabase import create_client
    return create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)


def unwrap_rpc_result(result, list_key=None):
    """Unwrap a live RPC result into a (rows, summary) pair.

    Live shapes: a summary dict with an items, examples, newly_added or
    untracked_or_removed list, a plain summary dict, or a bare list.
    A legacy data key is still accepted so old payloads do not break.
    """
    if isinstance(result, list):
        return result, {}
    if not isinstance(result, dict):
        return [], {}
    if list_key and isinstance(result.get(list_key), list):
        return result[list_key], result
    data = result.get("data")
    if isinstance(data, list):
        return data, result
    if isinstance(data, dict):
        return [data], data
    for key in ("items", "examples", "newly_added", "untracked_or_removed"):
        if isinstance(result.get(key), list):
            return result[key], result
    return [], result


def _is_in_cooldown(sub: dict, cooldown_hours: int = ALERT_COOLDOWN_HOURS) -> bool:
    """Check if subscription is in cooldown window."""
    last_fired = sub.get("last_fired_at")
    if not last_fired:
        return False
    fired_dt = datetime.fromisoformat(last_fired.replace("Z", "+00:00"))
    return datetime.now(timezone.utc) - fired_dt < timedelta(hours=cooldown_hours)


def _has_changed(current, stored, criteria: dict) -> bool:
    """True when the current fired value differs enough from the stored one.

    Numeric values must move by more than the criteria threshold where the
    criteria carry one (spike threshold_pct, anomaly deviation_threshold).
    Other values fire on any change. No stored value always counts as changed.
    """
    if stored is None:
        return True
    if isinstance(current, (int, float)) and not isinstance(current, bool) \
            and isinstance(stored, (int, float)) and not isinstance(stored, bool):
        threshold = criteria.get("threshold_pct", criteria.get("deviation_threshold", 0))
        try:
            threshold = float(threshold or 0)
        except (TypeError, ValueError):
            threshold = 0
        return abs(float(current) - float(stored)) > threshold
    return current != stored


async def _evaluate_spike(criteria: dict) -> tuple[bool, str, object]:
    """Check spike condition using get_spike_alerts RPC (live key: items)."""
    market = criteria.get("market")
    threshold = criteria.get("threshold_pct", 25)
    result = await execute_tool_rpc("get_spike_alerts", {
        "threshold_param": threshold,
        "p_market": market,
        "p_limit": 5,
        "days_param": 1,
    })
    data, _summary = unwrap_rpc_result(result, "items")
    if not data:
        return False, "", None
    names = [
        f"{r.get('property_name', 'Unknown property')} ({r.get('pct_above_trailing_avg', 'unknown')}%)"
        for r in data[:5]
    ]
    body = f"<h3>Price Spike Alert: {market or 'All Markets'}</h3>"
    body += f"<p>{len(data)} properties spiked at or above {threshold}%:</p><ul>"
    body += "".join(f"<li>{n}</li>" for n in names) + "</ul>"
    pcts = [float(r["pct_above_trailing_avg"]) for r in data
            if isinstance(r.get("pct_above_trailing_avg"), (int, float))]
    return True, body, max(pcts) if pcts else len(data)


async def _evaluate_rate_change(criteria: dict) -> tuple[bool, str, object]:
    """Check rate change using get_market_rate_changes (live keys:
    total_change_events and examples with property_name and pct_change)."""
    market = criteria.get("market")
    direction = criteria.get("direction", "both")
    result = await execute_tool_rpc("get_market_rate_changes", {
        "p_market": market,
        "p_days": 1,
        "p_limit": 5,
    })
    examples, data = unwrap_rpc_result(result, "examples")
    total = data.get("total_change_events", 0)
    if not total:
        return False, "", None
    if direction == "up" and not data.get("increases", 0):
        return False, "", None
    if direction == "down" and not data.get("decreases", 0):
        return False, "", None
    body = f"<h3>Rate Change Alert: {market or 'All Markets'}</h3>"
    body += f"<p>{total} rate change events in the last scrape cycle.</p>"
    if examples:
        body += "<ul>"
        body += "".join(
            f"<li>{e.get('property_name', 'Unknown property')}: "
            f"{e.get('from_rate', 'unknown')} to {e.get('to_rate', 'unknown')} "
            f"({e.get('pct_change', 'unknown')}%, {e.get('direction', '')})</li>"
            for e in examples[:5]
        )
        body += "</ul>"
    value = data.get("avg_abs_pct_change")
    return True, body, float(value) if isinstance(value, (int, float)) else total


async def _evaluate_price_threshold(criteria: dict) -> tuple[bool, str, object]:
    """Check price threshold using get_property_snapshot RPC."""
    prop = criteria.get("property_search", "")
    operator = criteria.get("operator", "below")
    value = criteria.get("value", 0)
    result = await execute_tool_rpc("get_property_snapshot", {"p_property_search": prop})
    _rows, data = unwrap_rpc_result(result)
    rate = data.get("nightly_rate")
    if rate is None:
        rate = data.get("current_rate")
    if rate is None:
        return False, "", None
    rate = float(rate)
    condition_met = (operator == "below" and rate < value) or (operator == "above" and rate > value)
    if not condition_met:
        return False, "", None
    name = data.get("property_name", prop)
    body = "<h3>Price Threshold Alert</h3>"
    body += f"<p><strong>{name}</strong> is now at <strong>{rate}/night</strong> "
    body += f"({operator} your threshold of {value}).</p>"
    return True, body, rate


async def _evaluate_availability(criteria: dict) -> tuple[bool, str, object]:
    """Check availability change using get_property_snapshot RPC."""
    prop = criteria.get("property_search", "")
    watch_for = criteria.get("watch_for", "any")
    result = await execute_tool_rpc("get_property_snapshot", {"p_property_search": prop})
    _rows, data = unwrap_rpc_result(result)
    is_available = data.get("is_available")
    if is_available is None:
        return False, "", None
    if watch_for == "available" and not is_available:
        return False, "", None
    if watch_for == "unavailable" and is_available:
        return False, "", None
    status_text = "available" if is_available else "unavailable"
    name = data.get("property_name", prop)
    body = "<h3>Availability Alert</h3>"
    body += f"<p><strong>{name}</strong> is now <strong>{status_text}</strong>.</p>"
    return True, body, 1 if is_available else 0


def _filter_market(rows: list, market) -> list:
    if not market:
        return rows
    return [r for r in rows if market.lower() in (r.get("market", "") or "").lower()]


async def _evaluate_new_listing(criteria: dict) -> tuple[bool, str, object]:
    """Check new listings using get_recently_changed_tracking (live key: newly_added)."""
    market = criteria.get("market")
    result = await execute_tool_rpc("get_recently_changed_tracking", {"p_days": 1})
    added, _summary = unwrap_rpc_result(result, "newly_added")
    added = _filter_market(added, market)
    if not added:
        return False, "", None
    body = f"<h3>New Listing Alert: {market or 'All Markets'}</h3>"
    body += f"<p>{len(added)} new properties added to tracking:</p><ul>"
    body += "".join(f"<li>{r.get('property_name', 'Unknown property')}</li>" for r in added[:5]) + "</ul>"
    return True, body, sorted(r.get("property_name", "") for r in added)


async def _evaluate_tracking_removed(criteria: dict) -> tuple[bool, str, object]:
    """Check removed listings using get_recently_changed_tracking
    (live key: untracked_or_removed)."""
    market = criteria.get("market")
    result = await execute_tool_rpc("get_recently_changed_tracking", {"p_days": 1})
    removed, _summary = unwrap_rpc_result(result, "untracked_or_removed")
    removed = _filter_market(removed, market)
    if not removed:
        return False, "", None
    body = f"<h3>Tracking Removed Alert: {market or 'All Markets'}</h3>"
    body += f"<p>{len(removed)} properties removed from tracking:</p><ul>"
    body += "".join(f"<li>{r.get('property_name', 'Unknown property')}</li>" for r in removed[:5]) + "</ul>"
    return True, body, sorted(r.get("property_name", "") for r in removed)


async def _evaluate_anomaly(criteria: dict) -> tuple[bool, str, object]:
    """Check pricing anomalies using get_rate_anomaly_report RPC."""
    prop = criteria.get("property_search", "")
    threshold = criteria.get("deviation_threshold", 25)
    result = await execute_tool_rpc("get_rate_anomaly_report", {
        "p_property_search": prop,
        "p_days": 7,
        "p_deviation_threshold": threshold,
    })
    _rows, data = unwrap_rpc_result(result)
    anomaly_count = data.get("anomaly_count", 0)
    if not anomaly_count:
        return False, "", None
    name = data.get("property_name", prop)
    body = "<h3>Pricing Anomaly Alert</h3>"
    body += f"<p><strong>{name}</strong> has {anomaly_count} anomalous pricing events "
    body += f"(at or above {threshold}% deviation from baseline).</p>"
    return True, body, anomaly_count


async def _evaluate_volatility(criteria: dict) -> tuple[bool, str, object]:
    """Check volatility ranking using get_most_volatile_properties (live key: items)."""
    market = criteria.get("market")
    top_n = criteria.get("top_n", 5)
    result = await execute_tool_rpc("get_most_volatile_properties", {
        "p_market": market,
        "p_limit": top_n,
        "p_days": 7,
    })
    data, _summary = unwrap_rpc_result(result, "items")
    if not data:
        return False, "", None
    body = f"<h3>Volatility Alert: {market or 'All Markets'}</h3>"
    body += f"<p>Top {len(data)} most volatile properties:</p><ul>"
    for r in data[:top_n]:
        name = r.get("property_name", "Unknown property")
        body += (
            f"<li>{name}: rate standard deviation {r.get('rate_stddev', 'unknown')}, "
            f"{r.get('spike_count', 'unknown')} spikes over "
            f"{r.get('observation_count', 'unknown')} observations</li>"
        )
    body += "</ul>"
    stddevs = [float(r["rate_stddev"]) for r in data
               if isinstance(r.get("rate_stddev"), (int, float))]
    return True, body, max(stddevs) if stddevs else len(data)


async def _evaluate_trend_reversal(criteria: dict) -> tuple[bool, str, object]:
    """Check market trend using get_market_trend (live shape: one summary dict
    with early_period_avg, recent_period_avg, pct_change, trend_direction)."""
    market = criteria.get("market")
    watch_for = criteria.get("watch_for", "falling")
    result = await execute_tool_rpc("get_market_trend", {
        "p_market": market,
        "p_days": 14,
    })
    _rows, data = unwrap_rpc_result(result)
    properties = data.get("properties_analyzed")
    if properties is not None and properties < 7:
        return False, "", None
    pct_change = data.get("pct_change")
    early = data.get("early_period_avg")
    recent = data.get("recent_period_avg")
    if pct_change is None or early is None or recent is None:
        return False, "", None
    direction = "falling" if float(pct_change) < 0 else "rising"
    if direction != watch_for:
        return False, "", None
    body = f"<h3>Trend Reversal Alert: {market}</h3>"
    body += f"<p>Market rates are now <strong>{direction}</strong>. "
    body += f"The average moved from {float(early):.0f} to {float(recent):.0f} "
    body += f"({float(pct_change):.2f}%) over the period.</p>"
    return True, body, float(pct_change)


_EVALUATORS = {
    "spike": _evaluate_spike,
    "rate_change": _evaluate_rate_change,
    "price_threshold": _evaluate_price_threshold,
    "availability_change": _evaluate_availability,
    "new_listing": _evaluate_new_listing,
    "tracking_removed": _evaluate_tracking_removed,
    "anomaly": _evaluate_anomaly,
    "volatility": _evaluate_volatility,
    "trend_reversal": _evaluate_trend_reversal,
}

# Criteria types that name a single property (WS1 1.5).
_PROPERTY_SEARCH_TYPES = ("price_threshold", "availability_change", "anomaly")


def _snapshot_has_match(result) -> bool:
    """True when a get_property_snapshot result names a real property.

    A no-match lookup returns {"status": "success", "data": []} (the RPC
    returns NULL), or a dict with no property_name.
    """
    if not isinstance(result, dict) or result.get("status") == "error":
        return False
    if result.get("property_name"):
        return True
    data = result.get("data")
    if isinstance(data, dict):
        return bool(data.get("property_name"))
    if isinstance(data, list):
        return any(
            isinstance(row, dict) and row.get("property_name") for row in data
        )
    return False


async def _mark_needs_attention(client, sub_id: str) -> None:
    try:
        _update_subscription(client, sub_id, {"needs_attention": True})
    except Exception as exc:
        logger.error(
            f"[evaluator] could not mark subscription {sub_id} needs_attention: {exc}"
        )


def _update_subscription(client, sub_id, fields: dict) -> None:
    client.table("alert_subscriptions").update(fields).eq("id", sub_id).execute()


async def _evaluate_subscription_outcome(sub: dict) -> str:
    """Evaluate one subscription against live data.

    Returns "fired" only when mail was sent, "failed" when the
    subscription could not be evaluated or its mail could not be sent,
    and "no_fire" otherwise. The plain boolean wrapper below keeps the
    old call shape for existing callers and tests.
    """
    criteria_type = sub["criteria_type"]
    if criteria_type == "digest":
        return "no_fire"

    evaluator = _EVALUATORS.get(criteria_type)
    if not evaluator:
        logger.error(
            f"[evaluator] unknown criteria_type {criteria_type} on subscription {sub['id']}; "
            "marking needs_attention"
        )
        try:
            _update_subscription(_get_service_client(), sub["id"], {"needs_attention": True})
        except Exception as exc:
            logger.error(f"[evaluator] could not mark subscription {sub['id']} needs_attention: {exc}")
        return "failed"

    criteria = sub["criteria"] or {}
    # WS1 1.5: a property search that matches nothing can never fire.
    # Flag it for attention instead of silently returning no-fire on
    # every run. A lookup error is not a no-match, so it falls through
    # to the evaluator as before.
    if criteria_type in _PROPERTY_SEARCH_TYPES and criteria.get("property_search"):
        try:
            snapshot = await execute_tool_rpc(
                "get_property_snapshot",
                {"p_property_search": criteria["property_search"]},
            )
        except Exception as exc:
            logger.error(
                f"[evaluator] snapshot lookup failed for sub {sub['id']}: {exc}"
            )
            snapshot = None
        if snapshot is not None and not _snapshot_has_match(snapshot):
            logger.warning(
                f"[evaluator] sub {sub['id']} property search "
                f"'{criteria['property_search']}' matched nothing; "
                "marking needs_attention"
            )
            await _mark_needs_attention(_get_service_client(), sub["id"])
            return "no_fire"

    condition_met, alert_body, fired_value = await evaluator(criteria)
    if not condition_met:
        return "no_fire"

    if not _has_changed(fired_value, sub.get("last_fired_value"), criteria):
        logger.info(f"[evaluator] sub {sub['id']} not fired: no change since last alert")
        return "no_fire"

    if _is_in_cooldown(sub):
        logger.info(f"[evaluator] sub {sub['id']} in cooldown, skipping")
        return "no_fire"

    summary = build_criteria_summary(criteria_type, criteria)
    sent = await send_alert_email(sub["email"], summary, alert_body, sub["unsubscribe_token"])
    now_iso = datetime.now(timezone.utc).isoformat()
    if not sent:
        logger.error(
            f"[evaluator] alert email failed for subscription {sub['id']}; "
            "last_fired_at left unchanged so the next run retries"
        )
        _update_subscription(_get_service_client(), sub["id"], {"last_checked_at": now_iso})
        return "failed"

    _update_subscription(_get_service_client(), sub["id"], {
        "last_fired_at": now_iso,
        "last_checked_at": now_iso,
        "last_fired_value": fired_value,
        "needs_attention": False,
    })
    logger.info(f"[evaluator] fired alert for sub {sub['id']}: {criteria_type}")
    return "fired"


async def _evaluate_subscription(sub: dict) -> bool:
    """Evaluate one subscription against live data. True only if mail was sent."""
    return await _evaluate_subscription_outcome(sub) == "fired"


async def evaluate_all_active_subscriptions() -> dict:
    """Fetch all active subscriptions, evaluate each, fire if condition met.

    Returns the run counts, including "failed": subscriptions that could
    not be evaluated or whose mail could not be sent. A failed fetch
    returns {"status": "error"} with zero counts (item 2.1). A heartbeat
    row is written at start and at completion, sharing one run id
    (item 2.2).
    """
    run_id = new_run_id()
    log_heartbeat("evaluator", run_id, "start", "started")
    client = _get_service_client()
    try:
        result = (
            client.table("alert_subscriptions")
            .select(
                "id, email, criteria_type, criteria, unsubscribe_token, "
                "last_fired_at, last_fired_value, needs_attention"
            )
            .eq("status", "active")
            .eq("confirmed", True)
            .execute()
        )
    except Exception as exc:
        logger.error(f"[evaluator] failed to fetch subscriptions: {exc}")
        log_heartbeat(
            "evaluator", run_id, "complete", "error", error=str(exc))
        return {"status": "error", "message": str(exc),
                "checked": 0, "fired": 0, "failed": 0}

    subs = result.data or []
    logger.info(f"[evaluator] evaluating {len(subs)} active subscriptions")

    fired_count = 0
    checked_count = 0
    failed_count = 0
    now_iso = datetime.now(timezone.utc).isoformat()

    for sub in subs:
        checked_count += 1
        try:
            outcome = await _evaluate_subscription_outcome(sub)
        except Exception as exc:
            failed_count += 1
            logger.error(f"[evaluator] error evaluating sub {sub['id']}: {exc}")
            continue
        if outcome == "fired":
            fired_count += 1
        elif outcome == "failed":
            failed_count += 1
        else:
            client.table("alert_subscriptions").update({
                "last_checked_at": now_iso,
            }).eq("id", sub["id"]).execute()

    logger.info(
        f"[evaluator] run complete: checked={checked_count} fired={fired_count} "
        f"failed={failed_count}"
    )
    log_heartbeat(
        "evaluator", run_id, "complete", "success",
        checked=checked_count, fired=fired_count, failed=failed_count)
    return {"status": "success", "checked": checked_count,
            "fired": fired_count, "failed": failed_count}
