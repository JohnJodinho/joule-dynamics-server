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

logger = setup_logger(__name__)

_service_client = create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _parse_digest_hour(value) -> int | None:
    """Parse a subscriber chosen digest hour (0 to 23, UTC). None if invalid."""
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
    return hour if 0 <= hour <= 23 else None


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
                    "Please choose the hour of day (0 to 23, UTC) at which "
                    "the digest should be sent."
                ),
            }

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

    try:
        _service_client.table("alert_subscriptions").insert(row).execute()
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
        return {"status": "error", "message": "Invalid or expired confirmation link."}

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
            try:
                _service_client.table("alert_subscriptions").delete().eq(
                    "id", sub["id"]
                ).execute()
            except Exception as exc:
                logger.error(f"[alert_service] expired row delete failed: {exc}")
            return {
                "status": "expired",
                "message": "This confirmation link has expired. Please subscribe again.",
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
        _service_client.table("alert_subscriptions").update({
            "status": "unsubscribed",
            "unsubscribe_token": None,
        }).eq("id", sub["id"]).execute()
    except Exception as exc:
        logger.error(f"[alert_service] unsubscribe update failed: {exc}")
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
