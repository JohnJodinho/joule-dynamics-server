"""Alert subscription lifecycle: create (pending), confirm, unsubscribe."""

import re
import secrets
from datetime import datetime, timedelta, timezone

from supabase import create_client

from config import (
    CONFIRMATION_EXPIRY_HOURS,
    MAX_SUBSCRIPTIONS_PER_EMAIL,
    SUPABASE_SERVICE_ROLE_KEY,
    SUPABASE_URL,
)
from services.email_service import (
    build_criteria_summary,
    send_confirmation_email,
    send_subscription_active_email,
)
from services.alert_tool_schema import VALID_CRITERIA_TYPES
from services.observability import setup_logger
from services.supabase_service import execute_tool_rpc

logger = setup_logger(__name__)

# Criteria types that name a single property. Their property_search is
# validated against known properties at subscribe time (Phase 2 WS1 1.5).
_PROPERTY_SEARCH_TYPES = ("price_threshold", "availability_change", "anomaly")

_service_client = create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _snapshot_matches(result) -> bool:
    """True when a get_property_snapshot result names a real property.

    The RPC returns NULL (no row) when nothing matches, which
    _call_supabase_rpc turns into {"status": "success", "data": []}.
    A match carries property_name, either at the top level of the RPC
    JSON or inside its data payload.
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


async def _check_property_search(criteria_type: str, criteria: dict):
    """Validate property_search against known properties (WS1 1.5).

    Returns None when the criteria name no property or the property
    resolves. Returns an error dict when the search matches nothing
    (400) or the lookup itself failed (503, fail closed).
    """
    if criteria_type not in _PROPERTY_SEARCH_TYPES:
        return None
    prop = (criteria or {}).get("property_search")
    if not prop:
        return None
    try:
        result = await execute_tool_rpc(
            "get_property_snapshot", {"p_property_search": prop}
        )
    except Exception as exc:
        logger.error(f"[alert_service] property lookup failed: {exc}")
        return {
            "status": "error",
            "status_code": 503,
            "message": "Could not check the property just now. Please try again.",
        }
    if isinstance(result, dict) and result.get("status") == "error":
        logger.error("[alert_service] property lookup failed")
        return {
            "status": "error",
            "status_code": 503,
            "message": "Could not check the property just now. Please try again.",
        }
    if not _snapshot_matches(result):
        return {
            "status": "error",
            "status_code": 400,
            "message": (
                f'No property matching "{prop}" was found in the tracked listings, '
                "so this alert could not be created. Please check the property "
                "name and try again."
            ),
        }
    return None


async def _find_duplicate_subscription(email: str, criteria_type: str, criteria: dict):
    """Return the existing active or pending row for the same alert, if any.

    Matches on (email, criteria_type, criteria) in Python, so JSONB key
    order cannot hide a duplicate. Raises on a lookup failure so the
    caller fails closed.
    """
    result = (
        _service_client.table("alert_subscriptions")
        .select("id, criteria_type, criteria, status")
        .eq("email", email)
        .in_("status", ["active", "pending"])
        .execute()
    )
    for row in result.data or []:
        if row.get("criteria_type") == criteria_type and (
            row.get("criteria") or {}
        ) == criteria:
            return row
    return None


def _parse_digest_hour(value) -> int | None:
    """Parse a subscriber chosen digest hour and return the UTC hour.

    Phase 2 WS5 (G3, Q4): the hour is asked in West Africa Time
    (WAT, UTC+1) and stored in UTC, so a subscriber asking for 8am
    gets a stored hour of 7. None if invalid.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        value = value.strip().split(":")[0]
        if not value.isdigit():
            return None
    try:
        hour = int(value)
    except (TypeError, ValueError):
        return None
    if not 0 <= hour <= 23:
        return None
    return (hour - 1) % 24


def _insert_subscription_row(row: dict) -> None:
    """Insert a subscription row, tolerating a missing subscriber_timezone
    column. Phase 2 WS5 (G3): the column lands with the pending
    migration; until then the insert retries without the key, so a
    subscription is never lost for a column that does not exist yet.
    Any other error is re-raised.
    """
    try:
        _service_client.table("alert_subscriptions").insert(row).execute()
    except Exception as exc:
        text = str(exc)
        if "subscriber_timezone" in text and (
            "column" in text.lower() or "PGRST204" in text
        ):
            logger.warning(
                "[alert_service] subscriber_timezone column missing; "
                "inserting subscription without it")
            fallback = {k: v for k, v in row.items() if k != "subscriber_timezone"}
            _service_client.table("alert_subscriptions").insert(fallback).execute()
            return
        raise


async def create_pending_subscription(
    email: str,
    criteria_type: str,
    criteria: dict,
    raw_text: str,
    digest_hour=None,
) -> dict:
    """INSERT pending subscription and send confirmation email.

    Validates the email and criteria type before any insert (ALR-04), stores
    a digest subscriber chosen hour in the digest_hour column (decision 11),
    and never reports a confirmation mail as sent when the send failed
    (RES-01). The row stays pending when the mail fails.
    """
    criteria = dict(criteria or {})
    if digest_hour is None:
        for key in ("digest_hour", "digest_time", "digest_time_utc"):
            if key in criteria:
                digest_hour = criteria.pop(key)
                break
    else:
        for key in ("digest_hour", "digest_time", "digest_time_utc"):
            criteria.pop(key, None)

    if not email or not _EMAIL_RE.match(str(email).strip()):
        return {
            "status": "error",
            "status_code": 400,
            "message": "A valid email address is required to create a subscription.",
        }
    if criteria_type not in VALID_CRITERIA_TYPES:
        return {
            "status": "error",
            "status_code": 400,
            "message": (
                "Alert type must be one of: " + ", ".join(VALID_CRITERIA_TYPES) + "."
            ),
        }

    parsed_digest_hour = None
    if criteria_type == "digest":
        parsed_digest_hour = _parse_digest_hour(digest_hour)
        if parsed_digest_hour is None:
            return {
                "status": "error",
                "status_code": 400,
                "message": (
                    "Please choose the hour of day (0 to 23, West Africa "
                    "Time) at which the digest should be sent."
                ),
            }

    property_error = await _check_property_search(criteria_type, criteria)
    if property_error is not None:
        return property_error

    try:
        active_count = await _count_active_subscriptions(email)
    except Exception as exc:
        logger.error(f"[alert_service] subscription count failed, failing closed: {exc}")
        return {
            "status": "error",
            "status_code": 503,
            "message": "Could not check existing subscriptions. Please try again.",
        }
    if active_count >= MAX_SUBSCRIPTIONS_PER_EMAIL:
        return {
            "status": "limit_reached",
            "message": (
                f"You already have {active_count} active alert subscriptions on this email address. "
                f"The maximum is {MAX_SUBSCRIPTIONS_PER_EMAIL}. "
                "To add a new one, you'd need to unsubscribe from an existing alert first. "
                "Check your email for unsubscribe links in any previous alert emails."
            ),
        }

    try:
        duplicate = await _find_duplicate_subscription(email, criteria_type, criteria)
    except Exception as exc:
        logger.error(f"[alert_service] duplicate check failed, failing closed: {exc}")
        return {
            "status": "error",
            "status_code": 503,
            "message": "Could not check existing subscriptions. Please try again.",
        }
    if duplicate is not None:
        summary = build_criteria_summary(criteria_type, criteria)
        state = "pending confirmation" if duplicate.get("status") == "pending" else "active"
        return {
            "status": "duplicate",
            "status_code": 409,
            "message": (
                f"You already have this alert: {summary}. "
                f"It is currently {state}, so no new subscription was created. "
                "To change it, unsubscribe from the existing alert first."
            ),
        }

    confirmation_token = secrets.token_urlsafe(32)
    unsubscribe_token = secrets.token_urlsafe(32)

    row = {
            "email": email,
            "criteria_type": criteria_type,
            "criteria": criteria,
            "raw_request_text": raw_text,
            "confirmation_token": confirmation_token,
            "unsubscribe_token": unsubscribe_token,
            "confirmed": False,
            "status": "pending",
    }
    if parsed_digest_hour is not None:
        row["digest_hour"] = parsed_digest_hour
        # Phase 2 WS5 (G3): the subscriber timezone rides on the row,
        # defaulting to Africa/Lagos. The column lands with the
        # pending migration; until then the insert falls back to
        # dropping the key, so subscriptions keep working.
        row["subscriber_timezone"] = "Africa/Lagos"

    try:
        _insert_subscription_row(row)
    except Exception as exc:
        logger.error(f"[alert_service] insert failed: {exc}")
        return {"status": "error", "message": "Failed to create subscription. Please try again."}

    summary = build_criteria_summary(criteria_type, criteria)
    sent = await send_confirmation_email(email, confirmation_token, summary)
    if not sent:
        logger.error(
            f"[alert_service] confirmation email failed for {email}: {criteria_type}; "
            "subscription left pending"
        )
        return {
            "status": "error",
            "status_code": 502,
            "message": (
                "The subscription was recorded but the confirmation email "
                "could not be sent, so the alert is not active. "
                "Please try again later."
            ),
        }

    logger.info(f"[alert_service] pending subscription created for {email}: {criteria_type}")
    return {
        "status": "pending",
        "message": (
            f"Alert subscription created! A confirmation email has been sent to {email}. "
            "Please click the link in that email to activate the alert. "
            "it won't start monitoring until you confirm."
        ),
    }


async def confirm_subscription(token: str) -> dict:
    """Confirm a pending subscription via confirmation token.

    Sets confirmed=true, status='active', sends subscription-active email.
    """
    try:
        result = (
            _service_client.table("alert_subscriptions")
            .select("id, email, criteria_type, criteria, unsubscribe_token, status, created_at")
            .eq("confirmation_token", token)
            .execute()
        )
    except Exception as exc:
        logger.error(f"[alert_service] confirm lookup failed: {exc}")
        return {"status": "error", "message": "Unable to process confirmation."}

    if not result.data:
        return {"status": "error", "message": "This confirmation link is not valid. Please subscribe again in Pulse chat."}

    sub = result.data[0]
    if sub["status"] == "active":
        return {"status": "already_active", "message": "This subscription is already active."}

    if sub["status"] != "pending":
        return {"status": "error", "message": "This subscription cannot be confirmed."}

    created_at = sub.get("created_at")
    if created_at:
        try:
            created_dt = datetime.fromisoformat(str(created_at).replace("Z", "+00:00"))
        except ValueError:
            created_dt = None
        if created_dt is not None and datetime.now(timezone.utc) - created_dt > timedelta(
            hours=CONFIRMATION_EXPIRY_HOURS
        ):
            # The row is kept, not deleted: the expired page offers a
            # one-tap resend, which refreshes this same row (WS1 1.3).
            # The cleanup worker still removes stale pending rows.
            return {
                "status": "expired",
                "message": (
                    "This confirmation link has expired. "
                    "Use the button below to send a fresh confirmation email."
                ),
                "email": sub["email"],
            }

    try:
        _service_client.table("alert_subscriptions").update({
            "confirmed": True,
            "status": "active",
            "confirmed_at": datetime.now(timezone.utc).isoformat(),
        }).eq("id", sub["id"]).execute()
    except Exception as exc:
        logger.error(f"[alert_service] confirm update failed: {exc}")
        return {"status": "error", "message": "Unable to activate subscription."}

    active_sent = await send_subscription_active_email(
        to=sub["email"],
        criteria_type=sub["criteria_type"],
        criteria=sub["criteria"],
        unsubscribe_token=sub["unsubscribe_token"],
    )

    if not active_sent:
        logger.error(
            f"[alert_service] subscription active email failed for subscription {sub['id']}"
        )
    logger.info(f"[alert_service] subscription confirmed: {sub['id']}")
    return {"status": "active", "message": "Your alert subscription is now active!"}


async def resend_confirmation(token: str = None, email: str = None) -> dict:
    """Send a fresh confirmation mail for an expired link (WS1 1.3).

    Takes the expired confirmation token or the subscriber email, finds
    the pending row, refreshes its confirmation token and created_at,
    and sends a fresh confirmation mail. The old link stops working
    because the token is replaced. Returns an error when no pending
    subscription can be found, so the user subscribes again in chat.
    """
    sub = None
    if token:
        try:
            result = (
                _service_client.table("alert_subscriptions")
                .select("id, email, criteria_type, criteria, status, created_at")
                .eq("confirmation_token", token)
                .execute()
            )
        except Exception as exc:
            logger.error(f"[alert_service] resend lookup failed: {exc}")
            return {"status": "error", "message": "Unable to resend the confirmation email."}
        if result.data:
            sub = result.data[0]
    if sub is None and email:
        try:
            result = (
                _service_client.table("alert_subscriptions")
                .select("id, email, criteria_type, criteria, status, created_at")
                .eq("email", email)
                .eq("status", "pending")
                .execute()
            )
        except Exception as exc:
            logger.error(f"[alert_service] resend lookup failed: {exc}")
            return {"status": "error", "message": "Unable to resend the confirmation email."}
        rows = result.data or []
        if rows:
            sub = max(rows, key=lambda row: str(row.get("created_at") or ""))

    if sub is None:
        return {
            "status": "error",
            "message": (
                "No pending subscription was found for that link. "
                "Please subscribe again in Pulse chat."
            ),
        }
    if sub["status"] == "active":
        return {"status": "already_active", "message": "This subscription is already active."}
    if sub["status"] != "pending":
        return {
            "status": "error",
            "message": (
                "This subscription cannot be confirmed. "
                "Please subscribe again in Pulse chat."
            ),
        }

    fresh_token = secrets.token_urlsafe(32)
    try:
        _service_client.table("alert_subscriptions").update({
            "confirmation_token": fresh_token,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }).eq("id", sub["id"]).execute()
    except Exception as exc:
        logger.error(
            f"[alert_service] resend token refresh failed: subscription_id={sub['id']}"
        )
        return {"status": "error", "message": "Unable to resend the confirmation email."}

    summary = build_criteria_summary(sub["criteria_type"], sub["criteria"])
    sent = await send_confirmation_email(sub["email"], fresh_token, summary)
    if not sent:
        logger.error(
            f"[alert_service] resend confirmation email failed for subscription {sub['id']}"
        )
        return {
            "status": "error",
            "status_code": 502,
            "message": (
                "The confirmation email could not be sent. "
                "Please try again later."
            ),
        }

    logger.info(f"[alert_service] confirmation resent for subscription {sub['id']}")
    return {
        "status": "pending",
        "message": (
            f"A fresh confirmation email has been sent to {sub['email']}. "
            "Please click the link in that email to activate the alert."
        ),
    }


async def unsubscribe(token: str) -> dict:
    """Unsubscribe from an alert subscription via unsubscribe token."""
    try:
        result = (
            _service_client.table("alert_subscriptions")
            .select("id, status")
            .eq("unsubscribe_token", token)
            .execute()
        )
    except Exception as exc:
        logger.error(f"[alert_service] unsubscribe lookup failed: {exc}")
        return {"status": "error", "message": "Unable to process unsubscribe request."}

    if not result.data:
        return {"status": "error", "message": "Invalid unsubscribe link."}

    sub = result.data[0]
    if sub["status"] == "unsubscribed":
        return {"status": "already_unsubscribed", "message": "You've already unsubscribed from this alert."}

    try:
        # WS1 1.1: set status only. Nulling unsubscribe_token fails on
        # the NOT NULL column (F1) and the token must stay so a second
        # click reaches the already-unsubscribed branch.
        _service_client.table("alert_subscriptions").update({
            "status": "unsubscribed",
        }).eq("id", sub["id"]).execute()
    except Exception as exc:
        # WS1 1.2: log the subscription id and the constraint code only.
        # Never log the exception text or the row: either can carry a
        # live token (F3).
        code_match = re.search(r"\b(\d{5})\b", str(exc))
        code = code_match.group(1) if code_match else "unknown"
        logger.error(
            f"[alert_service] unsubscribe update failed: "
            f"subscription_id={sub['id']} code={code}"
        )
        return {"status": "error", "message": "Unable to process unsubscribe request."}

    logger.info(f"[alert_service] unsubscribed: {sub['id']}")
    return {"status": "unsubscribed", "message": "You've been unsubscribed. You won't receive any more alerts for this subscription."}


async def _count_active_subscriptions(email: str) -> int:
    """Count active + pending subscriptions for rate-limiting."""
    try:
        result = (
            _service_client.table("alert_subscriptions")
            .select("id", count="exact")
            .eq("email", email)
            .in_("status", ["active", "pending"])
            .execute()
        )
        return result.count or 0
    except Exception as exc:
        logger.error(f"[alert_service] count failed: {exc}")
        raise
