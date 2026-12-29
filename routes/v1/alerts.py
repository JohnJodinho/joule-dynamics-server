"""Alert subscription management endpoints (confirmation, unsubscribe, worker trigger)."""

import html

from fastapi import APIRouter, Form, Request, status
from fastapi.responses import HTMLResponse, JSONResponse

from config import INTERNAL_ALLOWED_IPS, INTERNAL_API_KEY
from services.alert_service import confirm_subscription, resend_confirmation, unsubscribe
from services.observability import setup_logger
from services.rate_limiter import get_client_ip

logger = setup_logger(__name__)

router = APIRouter(
    prefix="/api/v1",
    tags=["Alert Subscriptions"],
)

_PAGE_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} | Pulse AI</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    background: #f4f6fb;
    color: #1a1a2e;
    min-height: 100vh;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 24px 16px;
  }}
  .card {{
    background: #ffffff;
    border: 1px solid #e5e8f0;
    border-radius: 16px;
    box-shadow: 0 8px 30px rgba(26, 26, 46, 0.08);
    max-width: 520px;
    width: 100%;
    padding: 40px 32px 32px;
    text-align: center;
  }}
  .icon {{
    width: 64px;
    height: 64px;
    border-radius: 50%;
    margin: 0 auto 20px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 30px;
    font-weight: 700;
  }}
  .icon.success {{ background: #e6f6ec; color: #1e7d46; }}
  .icon.error {{ background: #fdecea; color: #c0392b; }}
  .icon.expired {{ background: #fff4e0; color: #9a6a00; }}
  h1 {{ font-size: 24px; margin: 0 0 12px; line-height: 1.3; }}
  p {{ font-size: 16px; line-height: 1.6; color: #44465e; margin: 0 0 12px; }}
  .button {{
    display: inline-block;
    background: #4361ee;
    color: #ffffff;
    border: none;
    border-radius: 8px;
    padding: 14px 28px;
    font-size: 16px;
    font-weight: 600;
    cursor: pointer;
    text-decoration: none;
    margin-top: 16px;
  }}
  .button:hover {{ background: #3550d8; }}
  .note {{ font-size: 14px; color: #777a90; margin-top: 20px; }}
  .footer {{
    margin-top: 28px;
    font-size: 13px;
    color: #999;
    text-align: center;
  }}
  .footer strong {{ color: #1a1a2e; }}
  @media (max-width: 480px) {{
    .card {{ padding: 32px 20px 24px; }}
    h1 {{ font-size: 21px; }}
    p {{ font-size: 15px; }}
  }}
</style>
</head>
<body>
<main class="card">
<div class="icon {kind}">{icon}</div>
<h1>{heading}</h1>
<p>{message}</p>
{extra}
</main>
<p class="footer"><strong>Pulse AI</strong> &middot; Real Estate Intelligence by Joule Dynamics</p>
</body>
</html>
"""


def _page(kind: str, icon: str, title: str, heading: str, message: str, extra: str = "") -> str:
    """Render a branded production page. No em dashes in any text."""
    return _PAGE_TEMPLATE.format(
        kind=html.escape(kind),
        icon=html.escape(icon),
        title=html.escape(title),
        heading=html.escape(heading),
        message=html.escape(message),
        extra=extra,
    )


@router.get("/alerts/confirm", response_class=HTMLResponse)
async def confirm_alert(token: str):
    """Confirms a pending alert subscription via token link click."""
    if not token:
        return HTMLResponse(
            _page("error", "!", "Invalid Link", "Invalid Link",
                  "No confirmation token was provided. Please subscribe again in Pulse chat."),
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    result = await confirm_subscription(token)

    if result["status"] in ("active", "already_active"):
        return HTMLResponse(
            _page("success", "\u2713", "Subscription Confirmed", "Subscription Confirmed!",
                  result["message"]),
            status_code=status.HTTP_200_OK,
        )

    if result["status"] == "expired":
        resend_form = (
            '<form method="post" action="/api/v1/alerts/resend-confirmation">'
            f'<input type="hidden" name="token" value="{html.escape(token)}">'
            '<button class="button" type="submit">Send a fresh confirmation email</button>'
            "</form>"
            '<p class="note">The new link is valid for 48 hours.</p>'
        )
        return HTMLResponse(
            _page("expired", "\u23f1", "Link Expired", "This Link Has Expired",
                  result["message"], extra=resend_form),
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    return HTMLResponse(
        _page("error", "!", "Confirmation Failed", "Confirmation Failed",
              result["message"]),
        status_code=status.HTTP_400_BAD_REQUEST,
    )


@router.post("/alerts/resend-confirmation", response_class=HTMLResponse)
async def resend_confirmation_link(token: str = Form(default=""), email: str = Form(default="")):
    """One-tap resend: sends a fresh confirmation email for an expired link."""
    if not token and not email:
        return HTMLResponse(
            _page("error", "!", "Invalid Link", "Invalid Link",
                  "No confirmation token or email was provided. Please subscribe again in Pulse chat."),
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    result = await resend_confirmation(token=token or None, email=email or None)

    if result["status"] == "pending":
        return HTMLResponse(
            _page("success", "\u2713", "Confirmation Email Sent", "Check Your Inbox",
                  result["message"]),
            status_code=status.HTTP_200_OK,
        )

    if result["status"] == "already_active":
        return HTMLResponse(
            _page("success", "\u2713", "Already Active", "Already Active",
                  result["message"]),
            status_code=status.HTTP_200_OK,
        )

    return HTMLResponse(
        _page("error", "!", "Resend Failed", "Resend Failed",
              result["message"]),
        status_code=status.HTTP_400_BAD_REQUEST,
    )


@router.get("/alerts/unsubscribe", response_class=HTMLResponse)
async def unsubscribe_alert(token: str):
    """Unsubscribes from an active alert subscription."""
    if not token:
        return HTMLResponse(
            _page("error", "!", "Invalid Link", "Invalid Link",
                  "No unsubscribe token was provided."),
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    result = await unsubscribe(token)

    if result["status"] == "unsubscribed":
        return HTMLResponse(
            _page("success", "\u2713", "Unsubscribed", "You Have Been Unsubscribed",
                  result["message"]),
            status_code=status.HTTP_200_OK,
        )

    if result["status"] == "already_unsubscribed":
        return HTMLResponse(
            _page("success", "\u2713", "Already Unsubscribed", "Already Unsubscribed",
                  result["message"]),
            status_code=status.HTTP_200_OK,
        )

    return HTMLResponse(
        _page("error", "!", "Unsubscribe Failed", "Unsubscribe Failed",
              result["message"]),
        status_code=status.HTTP_400_BAD_REQUEST,
    )


def _ip_matches(client_ip: str, entry: str) -> bool:
    """True when client_ip equals the entry, or falls in its CIDR."""
    import ipaddress
    try:
        if "/" in entry:
            return ipaddress.ip_address(client_ip) in ipaddress.ip_network(
                entry, strict=False)
        return client_ip == entry
    except ValueError:
        return client_ip == entry


def _is_internal_authorized(request: Request) -> bool:
    """Verify internal API key header, then the IP allow list (SEC-06).

    The header check is the first barrier and always applies. When
    INTERNAL_ALLOWED_IPS is set, the caller IP must also match one
    entry (plain IP or CIDR). When it is empty there is no IP check:
    the GitHub Actions runner IPs change on every run.
    """
    provided_key = request.headers.get("X-Internal-Key", "")
    if not (INTERNAL_API_KEY and provided_key == INTERNAL_API_KEY):
        return False
    if not INTERNAL_ALLOWED_IPS:
        return True
    client_ip = get_client_ip(request)
    if any(_ip_matches(client_ip, entry)
           for entry in INTERNAL_ALLOWED_IPS):
        return True
    logger.warning(
        f"Internal call denied for IP {client_ip}: not in allow list")
    return False


def _worker_response(result: dict) -> JSONResponse:
    """Map a worker result dict to an honest HTTP status (item 2.1).

    A worker that reports {"status": "error"} answers 502, so the
    scheduler's curl --fail fails the run instead of recording a green
    run while nothing was evaluated, sent or cleaned (finding FM1).
    A successful run answers 200 and carries the worker counts
    (checked, fired, sent, failed) in the body.
    """
    if isinstance(result, dict) and result.get("status") == "error":
        return JSONResponse(
            status_code=status.HTTP_502_BAD_GATEWAY, content=result)
    return JSONResponse(status_code=status.HTTP_200_OK, content=result)


@router.post("/internal/evaluate-alerts")
async def trigger_alert_evaluation(request: Request):
    """Internal endpoint: evaluates all active subscriptions. Secured by X-Internal-Key header."""
    if not _is_internal_authorized(request):
        return JSONResponse(status_code=status.HTTP_403_FORBIDDEN, content={"error": "Forbidden"})

    from workers.alert_evaluator import evaluate_all_active_subscriptions
    return _worker_response(await evaluate_all_active_subscriptions())


@router.post("/internal/send-digests")
async def trigger_send_digests(request: Request):
    """Internal endpoint: sends pending market digests. Secured by X-Internal-Key header."""
    if not _is_internal_authorized(request):
        return JSONResponse(status_code=status.HTTP_403_FORBIDDEN, content={"error": "Forbidden"})

    from workers.digest_sender import send_pending_digests
    return _worker_response(await send_pending_digests())


@router.post("/internal/cleanup-alerts")
async def trigger_cleanup_alerts(request: Request):
    """Internal endpoint: deletes unconfirmed stale subscriptions. Secured by X-Internal-Key header."""
    if not _is_internal_authorized(request):
        return JSONResponse(status_code=status.HTTP_403_FORBIDDEN, content={"error": "Forbidden"})

    from workers.alert_cleanup import cleanup_stale_subscriptions
    return _worker_response(await cleanup_stale_subscriptions())


@router.post("/internal/check-scheduler-heartbeat")
async def trigger_scheduler_heartbeat_check(request: Request):
    """Internal endpoint: Tier 3 operator checks (items 2.4 and WS7).

    Runs the missed-run check plus the three streak checks
    (background sends, embedding, Supabase) in one call. Answers
    200 when nothing flagged, 502 when any check flagged (a notice
    was sent, or was already sent inside its window) or when a check
    itself failed, so a scheduled check run fails visibly instead of
    going green on a missed run. Secured by X-Internal-Key header.
    """
    if not _is_internal_authorized(request):
        return JSONResponse(status_code=status.HTTP_403_FORBIDDEN, content={"error": "Forbidden"})

    from services.operator_alerts import check_operator_alerts
    result = await check_operator_alerts()
    if result.get("status") == "ok":
        return JSONResponse(status_code=status.HTTP_200_OK, content=result)
    return JSONResponse(status_code=status.HTTP_502_BAD_GATEWAY, content=result)


@router.post("/internal/send-daily-summary")
async def trigger_daily_failure_summary(request: Request):
    """Internal endpoint: Tier 2 daily failure summary (WS7).

    Sends one short email to the operator listing the failure
    counts by mode for the last 24 hours, and nothing else. Answers
    200 when the summary was sent, or when it was already sent in
    the last 24 hours (a no-op, not a failure), and 502 when the
    app_logs read itself failed. Secured by X-Internal-Key header.
    """
    if not _is_internal_authorized(request):
        return JSONResponse(status_code=status.HTTP_403_FORBIDDEN, content={"error": "Forbidden"})

    from services.operator_alerts import send_daily_failure_summary
    result = await send_daily_failure_summary()
    if result.get("status") == "error":
        return JSONResponse(status_code=status.HTTP_502_BAD_GATEWAY, content=result)
    return JSONResponse(status_code=status.HTTP_200_OK, content=result)


@router.post("/internal/run-all-workers")
async def trigger_all_workers(request: Request):
    """Internal endpoint: sequentially runs alert evaluation, digests, and cleanup."""
    if not _is_internal_authorized(request):
        return JSONResponse(status_code=status.HTTP_403_FORBIDDEN, content={"error": "Forbidden"})

    from workers.alert_cleanup import cleanup_stale_subscriptions
    from workers.alert_evaluator import evaluate_all_active_subscriptions
    from workers.digest_sender import send_pending_digests

    eval_result = await evaluate_all_active_subscriptions()
    digest_result = await send_pending_digests()
    cleanup_result = await cleanup_stale_subscriptions()

    results = {
        "evaluator": eval_result,
        "digests": digest_result,
        "cleanup": cleanup_result,
        "cleaned_subscriptions": cleanup_result.get("deleted_count", 0),
    }
    if any(
        isinstance(r, dict) and r.get("status") == "error"
        for r in (eval_result, digest_result, cleanup_result)
    ):
        results["status"] = "error"
        return JSONResponse(
            status_code=status.HTTP_502_BAD_GATEWAY, content=results)
    results["status"] = "success"
    return JSONResponse(status_code=status.HTTP_200_OK, content=results)
