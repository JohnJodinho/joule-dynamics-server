"""
Real Estate Intelligence Layer, v1 API routes.

Endpoints:
  POST /api/v1/real-estate/chat:          non-streaming JSON response (backwards compat)
  POST /api/v1/real-estate/chat/stream:   SSE streaming response (preferred)
  GET  /api/v1/real-estate/chat/starters: suggested prompt starters
"""
import asyncio
import json
import logging
import time
from datetime import date, datetime, timedelta, timezone
from typing import Any, AsyncIterator, Dict, List, Optional

from fastapi import APIRouter, Query, Request, Response, status
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from services.groq_service import (
    ChatTurnBusy,
    admission_message,
    chat_turn_busy,
    log_admission_rejection,
    process_chat_message,
    stream_chat_message,
)
from services.groq_client import DailyLimitExceeded, is_structural_error
from services.prompts import PULSE_GREETING
from services.rate_limiter import get_client_ip, limiter
from services.session import (
    get_history,
    is_session_live,
    issue_session_id,
    session_state,
    verify_session_token,
)
from services.supabase_service import supabase_admin
from services.observability import reset_db_counter, set_session_id, setup_logger

logger = setup_logger(__name__)

# BE-02: a non-streaming chat turn is capped at 30 seconds end to end.
# A timeout answers 504, so a hung upstream cannot hold the worker.
_CHAT_TIMEOUT_SECONDS = 30

router = APIRouter(
    prefix="/api/v1/real-estate",
    tags=["Real Estate Intelligence Layer v1"],
)


class ChatRequest(BaseModel):
    message:    str                         = Field(..., min_length=1, max_length=2000)
    session_id: Optional[str]               = Field(default=None, max_length=128)
    context:    Optional[Dict[str, Any]]    = Field(default_factory=dict)
    # FE-09 / FE-14: the page sends the property the user picked in the
    # chart (or the filter), the row count shown, and the picked property
    # ids. They ride in the session context the agent loop sees, so the
    # model answers for the picked property without asking which one.
    selected_property_id:   Optional[str]       = Field(default=None, max_length=128)
    selected_property_name: Optional[str]       = Field(default=None, max_length=512)
    row_count:              Optional[int]       = Field(default=None, ge=0)
    property_ids:           Optional[List[str]] = Field(default=None)


def _merge_chat_context(payload: "ChatRequest") -> Dict[str, Any]:
    """Merges the request body context with the FE-09 / FE-14 fields.

    The widget sends URL filters as `context`; the picked property, the
    row count and the picked property ids arrive as top level fields and
    are folded into the same dict the agent loop receives, so nothing the
    page knows is lost on the way to the model.
    """
    ctx: Dict[str, Any] = dict(payload.context or {})
    if payload.selected_property_id:
        ctx["selected_property_id"] = payload.selected_property_id
    if payload.selected_property_name:
        ctx["selected_property_name"] = payload.selected_property_name
    if payload.row_count is not None:
        ctx["row_count"] = payload.row_count
    if payload.property_ids:
        ctx["property_ids"] = list(payload.property_ids)
    return ctx


class ChatResponse(BaseModel):
    reply:            str
    path_used:        str
    tools_called:     List[Dict[str, Any]] = []
    suggested_actions: List[str]           = []
    sources:          List[str]           = []
    # Phase 2 WS4: machine-readable cap state. Both optional with
    # neutral defaults, so existing clients are unaffected.
    degraded:         bool = False
    notice:           str = ""
    # Phase 2 follow-on (final evaluation): the agent loop already
    # returns cap_hit, but without this field the non-streaming
    # response dropped it, while the SSE done event carries it.
    # Same neutral default as degraded and notice above.
    cap_hit:          bool = False


class ErrorDetail(BaseModel):
    code:      str
    message:   str
    retryable: bool = False


class ErrorResponse(BaseModel):
    error: ErrorDetail


def _error(code: str, message: str, retryable: bool, http_status: int) -> JSONResponse:
    """Formats standardized JSON error response."""
    return JSONResponse(
        status_code=http_status,
        content={"error": {"code": code, "message": message, "retryable": retryable}},
    )


def _sse_error_stream(code: str, message: str):
    """Yield a single SSE error event then close."""
    payload = json.dumps({"type": "error", "code": code, "message": message})
    yield f"event: error\ndata: {payload}\n\n"


def _check_rate_limit(client_key: str):
    """Raises HTTPException(429) via the limiter if limit exceeded."""
    limiter.check_rate_limit(client_key)


# ── Server issued sessions (SES-01) ──────────────────────────────────────
# Session ids are issued by the server only. A token is the raw 128 bit id
# plus an HMAC-SHA256 signature (see services/session.py). Only a verified
# token reaches the chat routes, and the rate limit is keyed by the
# verified raw id, so rotating ids cannot reset the chat limit: issuance
# itself is rate limited by caller IP with the same limiter.
# Cookie name: session_id. The token is also returned in the body, and the
# frontend stores it in localStorage and sends it in every chat request.


def _token_from_request(request: Request, supplied: Optional[str]) -> Optional[str]:
    """Session token from the request body or query, else the cookie."""
    if supplied:
        return supplied
    return request.cookies.get("session_id")


_SESSION_EXPIRED_MESSAGE = (
    "This chat has expired. Please start a new chat."
)


def _resolve_session_status(request: Request, supplied: Optional[str]) -> tuple:
    """Verifies the supplied token and returns (raw_id, status).

    status is "ok", "invalid" or "expired". Phase 2 WS5 (G1, Q2):
    an expired session is told apart from an invalid one, so an
    expired chat is answered with the expired wording and a fresh
    start. A database error propagates, and the caller answers 503.
    """
    token = _token_from_request(request, supplied)
    if not token:
        return None, "invalid"
    raw_id = verify_session_token(token)
    if raw_id is None:
        return None, "invalid"
    state = session_state(raw_id)
    if state == "expired":
        return raw_id, "expired"
    if state != "live":
        return None, "invalid"
    return raw_id, "ok"


def _resolve_session_id(request: Request, supplied: Optional[str]) -> Optional[str]:
    """Verifies the supplied token and returns the raw id, or None.

    None covers every rejection: missing, malformed, forged, unknown or
    expired. Callers answer all of them with a 400 INVALID_SESSION.
    Kept for compatibility; new code uses _resolve_session_status.
    """
    raw_id, status = _resolve_session_status(request, supplied)
    return raw_id if status == "ok" else None


def _rate_limit_error_response(rate_exc: Exception) -> JSONResponse:
    """Standard 429 body for a rate limit failure."""
    return _error(
        code="RATE_LIMIT_EXCEEDED",
        message=str(getattr(rate_exc, "detail", "Too many requests. Please wait before trying again.")),
        retryable=True,
        http_status=status.HTTP_429_TOO_MANY_REQUESTS,
    )


def _admission_rejection_response(retry_after_seconds: int) -> JSONResponse:
    """Phase 2 WS6: the 429 answer for a turn that arrives while
    another turn holds the admission slot. Answered immediately, with
    a Retry-After header carrying the same N seconds as the message.
    Logs exactly one [agent_loop] admission_rejected row; the gate in
    agent_loop logs its own row only when it raises, so a turn
    answered here is never logged twice."""
    log_admission_rejection(retry_after_seconds)
    return JSONResponse(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        headers={"Retry-After": str(retry_after_seconds)},
        content={"error": {
            "code": "TURN_BUSY",
            "message": admission_message(retry_after_seconds),
            "retryable": True,
        }},
    )


@router.post(
    "/session",
    summary="Issue a server signed session id",
    responses={
        429: {"model": ErrorResponse, "description": "Rate limit exceeded"},
        503: {"model": ErrorResponse, "description": "Session signing not configured"},
    },
)
async def create_session(request: Request, response: Response):
    """Issues a random 128 bit session id signed with the server secret.

    Issuance is rate limited by caller IP with the same limiter as chat
    (10 per minute, 50 per day), so rotating ids cannot reset the chat
    limit. The token is returned in the body and set as an HttpOnly
    cookie. The database row for the id is created at issuance.
    """
    client_ip = get_client_ip(request)
    try:
        # Phase 2 WS5 (G1): kind "issue" names the issuance limit
        # when it trips, instead of the chat wording.
        limiter.check_rate_limit(f"issue:{client_ip}", kind="issue")
    except Exception as rate_exc:
        return _rate_limit_error_response(rate_exc)
    try:
        token = issue_session_id()
    except RuntimeError:
        logger.error("Session issuance failed: no signing secret configured")
        return _error(
            code="SESSION_UNAVAILABLE",
            message="Sessions are temporarily unavailable. Please try again in a moment.",
            retryable=True,
            http_status=status.HTTP_503_SERVICE_UNAVAILABLE,
        )
    response.set_cookie(
        key="session_id",
        value=token,
        max_age=3600,
        httponly=True,
        secure=True,
        samesite="none",
        path="/api/v1/real-estate",
    )
    # FE-25: the session carries the one backend greeting, so the widget
    # opens with the backend's own words instead of a hard coded copy.
    return {"session_id": token, "greeting": PULSE_GREETING}


@router.get(
    "/session/history",
    summary="Fetch the stored history for a server issued session id",
    responses={
        400: {"model": ErrorResponse, "description": "Invalid session id"},
        404: {"model": ErrorResponse, "description": "Session unknown or expired"},
    },
)
async def get_session_history(
    request: Request,
    session_id: Optional[str] = Query(default=None),
):
    """Returns the stored messages for a verified session id.

    The id comes from the session_id query parameter, or the session_id
    cookie when no query parameter is given. An invalid signature gets a
    400; a valid id that is unknown or expired gets a 404.
    """
    token = _token_from_request(request, session_id)
    if not token:
        return _error(
            code="INVALID_SESSION",
            message="A valid session id is required.",
            retryable=False,
            http_status=status.HTTP_400_BAD_REQUEST,
        )
    raw_id = verify_session_token(token)
    if raw_id is None:
        return _error(
            code="INVALID_SESSION",
            message="The session id is not valid. Please start a new chat.",
            retryable=False,
            http_status=status.HTTP_400_BAD_REQUEST,
        )
    if not is_session_live(raw_id):
        # Phase 2 WS5 (G1, Q2): an expired session keeps the 404, but
        # with the expired wording; an unknown id says unknown.
        if session_state(raw_id) == "expired":
            return _error(
                code="SESSION_NOT_FOUND",
                message=_SESSION_EXPIRED_MESSAGE,
                retryable=False,
                http_status=status.HTTP_404_NOT_FOUND,
            )
        return _error(
            code="SESSION_NOT_FOUND",
            message="The session is unknown. Please start a new chat.",
            retryable=False,
            http_status=status.HTTP_404_NOT_FOUND,
        )
    # FE-25: the greeting rides along so a stored session with no turns
    # yet still opens with the backend's greeting, not a widget copy.
    return {"session_id": raw_id, "messages": get_history(raw_id), "greeting": PULSE_GREETING}


@router.post(
    "/chat",
    response_model=ChatResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Bad request / validation failure"},
        429: {"model": ErrorResponse, "description": "Rate limit exceeded"},
        503: {"model": ErrorResponse, "description": "Upstream AI or database service unavailable"},
        500: {"model": ErrorResponse, "description": "Unexpected server error"},
    },
    summary="Send a message to the Real Estate Intelligence Assistant (non-streaming)",
)
async def handle_real_estate_chat(payload: ChatRequest, request: Request):
    """Handles non-streaming conversational turns for backward compatibility."""
    # Phase 2 workstream 3.1: start the per-request database counter
    # before the session lookup, so the liveness SELECT counts toward
    # this turn. The summary row is logged at the end of
    # process_chat_message.
    reset_db_counter()
    try:
        raw_id, session_status = _resolve_session_status(request, payload.session_id)
    except Exception:
        return _error(
            code="UPSTREAM_UNAVAILABLE",
            message="The session store is temporarily unavailable. Please try again in a moment.",
            retryable=True,
            http_status=status.HTTP_503_SERVICE_UNAVAILABLE,
        )
    if session_status == "expired":
        return _error(
            code="SESSION_EXPIRED",
            message=_SESSION_EXPIRED_MESSAGE,
            retryable=False,
            http_status=status.HTTP_400_BAD_REQUEST,
        )
    if raw_id is None:
        return _error(
            code="INVALID_SESSION",
            message="A valid session id is required. Please start a new chat.",
            retryable=False,
            http_status=status.HTTP_400_BAD_REQUEST,
        )
    # OBS-01: the session id rides on every log record for this turn.
    set_session_id(raw_id)
    try:
        _check_rate_limit(raw_id)
    except Exception as rate_exc:
        return _rate_limit_error_response(rate_exc)

    # Phase 2 WS6: admission control, one turn at a time. Answered
    # immediately with 429 when another turn holds the slot; the
    # client retries. Checked here, before the turn starts, so the
    # rejection is instant and never waits on the 30 second budget.
    busy, retry_after = chat_turn_busy()
    if busy:
        return _admission_rejection_response(retry_after)

    try:
        result = await asyncio.wait_for(
            process_chat_message(
                user_query=payload.message,
                session_id=raw_id,
                session_context=_merge_chat_context(payload),
            ),
            timeout=_CHAT_TIMEOUT_SECONDS,
        )
        return ChatResponse(
            reply=result["reply"],
            path_used=result["path_used"],
            tools_called=result.get("tools_called", []),
            suggested_actions=result.get("suggested_actions", []),
            sources=result.get("sources", []),
            degraded=result.get("degraded", False),
            notice=result.get("notice", ""),
            cap_hit=result.get("cap_hit", False),
        )

    except asyncio.TimeoutError:
        logger.warning(f"Chat turn timed out [{raw_id}] after {_CHAT_TIMEOUT_SECONDS}s")
        return _error(
            code="UPSTREAM_TIMEOUT",
            message="The AI service took too long to respond. Please try again in a moment.",
            retryable=True,
            http_status=status.HTTP_504_GATEWAY_TIMEOUT,
        )
    except Exception as exc:
        # Phase 2 WS7 Tier 3a: the first daily-limit 429 of the day
        # notifies the operator. The user answer is unchanged.
        if isinstance(exc, DailyLimitExceeded):
            await _notify_daily_quota_exhausted_best_effort()
        return _handle_exception(exc, raw_id)


@router.post(
    "/chat/stream",
    summary="Send a message to Pulse AI, receives Server-Sent Events stream",
    response_class=StreamingResponse,
    responses={
        200: {
            "description": "SSE stream. Events: status | tool_call | token | done | error",
            "content": {"text/event-stream": {}},
        },
        429: {"model": ErrorResponse, "description": "Rate limit exceeded"},
    },
)
async def handle_real_estate_chat_stream(payload: ChatRequest, request: Request):
    """SSE streaming endpoint providing status, tool calls, and text tokens."""
    # Phase 2 workstream 3.1: start the per-request database counter
    # before the session lookup, as in the non-streaming handler. The
    # summary row is logged at the end of stream_chat_message.
    reset_db_counter()
    try:
        raw_id, session_status = _resolve_session_status(request, payload.session_id)
    except Exception:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"error": {"code": "UPSTREAM_UNAVAILABLE", "message": "The session store is temporarily unavailable. Please try again in a moment.", "retryable": True}},
        )
    if session_status == "expired":
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"error": {"code": "SESSION_EXPIRED", "message": _SESSION_EXPIRED_MESSAGE, "retryable": False}},
        )
    if raw_id is None:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"error": {"code": "INVALID_SESSION", "message": "A valid session id is required. Please start a new chat.", "retryable": False}},
        )
    # OBS-01: the session id rides on every log record for this turn.
    set_session_id(raw_id)
    try:
        _check_rate_limit(raw_id)
    except Exception as rate_exc:
        msg = str(getattr(rate_exc, "detail", "Too many requests. Please wait before trying again."))
        return StreamingResponse(
            _sse_error_stream("RATE_LIMIT_EXCEEDED", msg),
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            media_type="text/event-stream",
        )

    # Phase 2 WS6: admission control, as in the non-streaming
    # handler. Checked eagerly here, before the StreamingResponse is
    # built, so a rejected stream is an HTTP 429 with Retry-After,
    # not a stalled SSE stream. The gate in stream_chat_message is
    # the second line of defence for the race between this check and
    # the first event; it answers with an SSE error event instead.
    busy, retry_after = chat_turn_busy()
    if busy:
        return _admission_rejection_response(retry_after)

    async def event_generator() -> AsyncIterator[str]:
        # Phase 2 WS5 (FM5, Q8): the stream runs under the same 30
        # second budget as the non-streaming route. When the budget
        # fires, the stream ends with an SSE error event, never a
        # silent stall.
        deadline = time.monotonic() + _CHAT_TIMEOUT_SECONDS
        stream = stream_chat_message(
            user_query=payload.message,
            session_id=raw_id,
            session_context=_merge_chat_context(payload),
        )
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    logger.warning(f"SSE stream timed out [{raw_id}] after {_CHAT_TIMEOUT_SECONDS}s")
                    err_payload = json.dumps({
                        "type": "error",
                        "code": "STREAM_TIMEOUT",
                        "message": "The AI service took too long to respond. Please try again in a moment.",
                    })
                    yield f"event: error\ndata: {err_payload}\n\n"
                    return
                try:
                    event = await asyncio.wait_for(stream.__anext__(), timeout=remaining)
                except asyncio.TimeoutError:
                    logger.warning(f"SSE stream timed out [{raw_id}] after {_CHAT_TIMEOUT_SECONDS}s")
                    err_payload = json.dumps({
                        "type": "error",
                        "code": "STREAM_TIMEOUT",
                        "message": "The AI service took too long to respond. Please try again in a moment.",
                    })
                    yield f"event: error\ndata: {err_payload}\n\n"
                    return
                event_type = event.get("type", "token")
                data = json.dumps(event)
                yield f"event: {event_type}\ndata: {data}\n\n"
        except StopAsyncIteration:
            return
        except asyncio.CancelledError:
            raise
        except ChatTurnBusy as exc:
            # Phase 2 WS6: the race fallback. The route's eager check
            # passed, but another turn took the slot before this
            # stream's first event. The gate already logged the one
            # rejection row, so this only answers with the same
            # try-again message as an SSE error event.
            err_payload = json.dumps({
                "type": "error",
                "code": "TURN_BUSY",
                "message": admission_message(exc.retry_after_seconds),
                "retry_after_seconds": exc.retry_after_seconds,
            })
            yield f"event: error\ndata: {err_payload}\n\n"
        except DailyLimitExceeded as exc:
            # Phase 2 WS5 (FM4): a daily-limit 429 ends the stream
            # with a named error event, not the generic stream error.
            # Phase 2 WS7 Tier 3a: the first one of the day notifies
            # the operator. The streamed answer is unchanged.
            await _notify_daily_quota_exhausted_best_effort()
            logger.warning(f"SSE stream daily limit [{raw_id}]: {exc}")
            err_payload = json.dumps({
                "type": "error",
                "code": "DAILY_LIMIT_EXCEEDED",
                "message": "The daily AI allowance is used up. Chat will be back tomorrow.",
            })
            yield f"event: error\ndata: {err_payload}\n\n"
        except Exception as exc:
            logger.error(f"SSE stream error [{raw_id}]: {exc}", exc_info=True)
            err_payload = json.dumps({
                "type": "error",
                "code": "STREAM_ERROR",
                "message": "An error occurred while generating the response. Please try again.",
            })
            yield f"event: error\ndata: {err_payload}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@router.get(
    "/chat/starters",
    summary="Return suggested starter prompts for the chat UI",
)
async def get_starter_prompts():
    """Returns curated starter prompts for initial user suggestions."""
    return {
        "starters": [
            "What markets are you currently tracking?",
            "Which properties have the biggest rate spike today?",
            "What does the 7-day trailing average mean?",
            "Show me the most volatile properties across all markets.",
            "Are there any 25%+ price spikes this week?",
            "What's the average nightly rate in Abuja right now?",
            "Compare the top 3 available Airbnb properties.",
        ]
    }


# ── Dashboard reads (SEC-01) ─────────────────────────────────────────────
# The browser used to query Supabase views and RPCs direct with the
# publishable key. Those reads now go through these routes, which use the
# service role client, so anon grants on the views and RPCs can be revoked.
# Only the fields the pages need are returned. No Supabase key is ever sent
# to the browser from here.


def _dashboard_error(exc: Exception) -> JSONResponse:
    """Maps a Supabase failure on a dashboard route to a 503."""
    logger.error(f"Dashboard read failed: {exc}")
    return _error(
        code="UPSTREAM_UNAVAILABLE",
        message="Dashboard data is temporarily unavailable. Please try again in a moment.",
        retryable=True,
        http_status=status.HTTP_503_SERVICE_UNAVAILABLE,
    )


def _parse_ids(raw: Optional[str]) -> Optional[List[str]]:
    """Parses a comma separated id list, dropping blanks."""
    if not raw:
        return None
    ids = [part.strip() for part in raw.split(",") if part.strip()]
    return ids or None


def _gone_listings(
    market: Optional[str],
    platform: Optional[str],
    bedrooms: Optional[int],
    is_active: Optional[bool],
    ids: Optional[List[str]],
) -> List[Dict[str, Any]]:
    """FE-35 fix round 1: target properties with no rate_history row in
    the last 24 hours, named so the reporting strip can state the basis
    and name the gone listings.

    The target set uses the same filters as the get_dashboard_kpis RPC,
    so the list matches the KPI tracked count the strip is compared
    against. A property that reported in the last 24 hours is not gone.
    No DDL: this reads the existing tables through the service client.
    """
    props_query = supabase_admin.table("properties").select("id, name, market")
    if market is not None:
        props_query = props_query.eq("market", market)
    if platform is not None:
        props_query = props_query.eq("platform", platform)
    if bedrooms is not None:
        props_query = props_query.eq("bedrooms", bedrooms)
    if is_active is not None:
        props_query = props_query.eq("is_active", is_active)
    if ids is not None:
        props_query = props_query.in_("id", ids)
    props = props_query.execute().data or []
    cutoff = (datetime.now(timezone.utc) - timedelta(hours=24)).isoformat()
    recent = (
        supabase_admin.table("rate_history")
        .select("property_id")
        .gte("created_at", cutoff)
        .limit(10000)
        .execute()
    ).data or []
    reported = {row.get("property_id") for row in recent}
    gone = [
        {"id": p.get("id"), "name": p.get("name"), "market": p.get("market")}
        for p in props
        if p.get("id") not in reported
    ]
    gone.sort(key=lambda g: ((g.get("market") or ""), (g.get("name") or "")))
    return gone


def _last_seen_avg(market_name: str) -> tuple[Optional[float], int]:
    """FE-37 fix round 1: the last seen average for one market, from the
    get_market_averages RPC Pulse already uses, so the card and Pulse
    agree. The RPC takes the latest priced row per active property from
    v_rate_volatility, so a market whose latest rows all carry no rate
    (Lagos) still has a rate. Returns (average or None, priced count).
    """
    try:
        res = supabase_admin.rpc(
            "get_market_averages", {"market_param": market_name}
        ).execute()
    except Exception as exc:  # noqa: BLE001 - one market must not break the list
        logger.warning("get_market_averages failed for %s: %s", market_name, exc)
        return None, 0
    data = res.data or {}
    if not isinstance(data, dict):
        return None, 0
    raw_avg = data.get("avg_nightly_rate")
    avg = float(raw_avg) if raw_avg is not None else None
    priced = int(data.get("active_properties_with_rates") or 0)
    return avg, priced


@router.get(
    "/dashboard/kpis",
    summary="Dashboard KPIs for the current filters (service role read)",
)
async def get_dashboard_kpis(
    market: Optional[str] = Query(default=None),
    platform: Optional[str] = Query(default=None),
    bedrooms: Optional[int] = Query(default=None),
    is_active: Optional[bool] = Query(default=None),
    property_ids: Optional[str] = Query(default=None),
    start_date: Optional[str] = Query(default=None),
    end_date: Optional[str] = Query(default=None),
):
    """Calls the 7 argument get_dashboard_kpis overload and returns its full
    result, which since Phase 11 (RET-01) is only the real_estate block.
    The zero argument overload was dropped in Phase 11 (DAT-04), so only
    the 7 argument form exists."""
    params: Dict[str, Any] = {}
    if market is not None:
        params["p_market"] = market
    if platform is not None:
        params["p_platform"] = platform
    if bedrooms is not None:
        params["p_bedrooms"] = bedrooms
    if is_active is not None:
        params["p_is_active"] = is_active
    ids = _parse_ids(property_ids)
    if ids is not None:
        params["p_property_ids"] = ids
    if start_date is not None:
        params["p_start_date"] = start_date
    if end_date is not None:
        params["p_end_date"] = end_date
    try:
        res = supabase_admin.rpc("get_dashboard_kpis", params).execute()
    except Exception as exc:
        return _dashboard_error(exc)
    data = res.data
    # FE-35 fix round 1: name the listings that did not report in the
    # last 24 hours, so the strip can state the basis and name the gone
    # listings. A failure here must not break the KPI call; the frontend
    # falls back to the row based counts it already computes.
    try:
        gone = _gone_listings(market, platform, bedrooms, is_active, ids)
        if isinstance(data, dict) and isinstance(data.get("real_estate"), dict):
            data["real_estate"]["gone_listings"] = gone
    except Exception as exc:  # noqa: BLE001 - KPI must survive this
        logger.warning("gone_listings failed: %s", exc)
    return data


def _default_date_window(
    start_date: Optional[str], end_date: Optional[str]
) -> tuple[Optional[str], Optional[str]]:
    """DAT-11: the filtered fetch carries a 7 day window by default.

    When the caller picks no dates at all, the window is the last 7 days
    of stay dates (today minus 7 days through today). An explicit date on
    either side wins over the default for that side only.
    """
    if start_date is None and end_date is None:
        today = date.today()
        return (today - timedelta(days=7)).isoformat(), today.isoformat()
    return start_date, end_date


def _apply_volatility_filters(
    query,
    market: Optional[str],
    markets: Optional[str],
    platform: Optional[str],
    bedrooms: Optional[int],
    is_active: Optional[bool],
    property_ids: Optional[str],
    start_date: Optional[str],
    end_date: Optional[str],
):
    """Applies the shared dashboard filters to a v_rate_volatility query."""
    if market is not None:
        query = query.eq("market", market)
    market_list = _parse_ids(markets)
    if market_list is not None:
        query = query.in_("market", market_list)
    if platform is not None:
        query = query.eq("platform", platform)
    if bedrooms is not None:
        query = query.eq("bedrooms", bedrooms)
    if is_active is not None:
        query = query.eq("is_active", is_active)
    ids = _parse_ids(property_ids)
    if ids is not None:
        query = query.in_("property_id", ids)
    if start_date is not None:
        query = query.gte("stay_date", start_date)
    if end_date is not None:
        query = query.lte("stay_date", end_date)
    return query


@router.get(
    "/dashboard/volatility",
    summary="Filtered v_rate_volatility rows for the dashboard",
)
async def get_dashboard_volatility(
    market: Optional[str] = Query(default=None),
    markets: Optional[str] = Query(default=None),
    platform: Optional[str] = Query(default=None),
    bedrooms: Optional[int] = Query(default=None),
    is_active: Optional[bool] = Query(default=None),
    property_ids: Optional[str] = Query(default=None),
    start_date: Optional[str] = Query(default=None),
    end_date: Optional[str] = Query(default=None),
    limit: int = Query(default=2500, ge=1, le=2500),
):
    """Filtered rate rows, newest first, capped at 2500 rows like the old
    browser query. One comma separated markets value covers the country
    filter, which the page expands to markets itself."""
    try:
        query = (
            supabase_admin.table("v_rate_volatility")
            .select("*")
            .order("recorded_at", desc=True)
            .order("stay_date", desc=True)
            .limit(limit)
        )
        query = _apply_volatility_filters(
            query, market, markets, platform, bedrooms, is_active,
            property_ids, start_date, end_date,
        )
        res = query.execute()
    except Exception as exc:
        return _dashboard_error(exc)
    return res.data


@router.get(
    "/dashboard/volatility/paged",
    summary="Filtered v_rate_volatility rows in pages of 500 with a total count",
)
async def get_dashboard_volatility_paged(
    market: Optional[str] = Query(default=None),
    markets: Optional[str] = Query(default=None),
    platform: Optional[str] = Query(default=None),
    bedrooms: Optional[int] = Query(default=None),
    is_active: Optional[bool] = Query(default=None),
    property_ids: Optional[str] = Query(default=None),
    start_date: Optional[str] = Query(default=None),
    end_date: Optional[str] = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=500, ge=1, le=500),
):
    """FE-02 / DAT-11: the filtered rows in pages of 500 with the true
    total, so the page can show the cut off and load every page on
    scroll instead of silently truncating at 2500. The 7 day default
    window from DAT-11 applies when the caller picks no dates."""
    start_date, end_date = _default_date_window(start_date, end_date)
    offset = (page - 1) * page_size
    try:
        count_query = _apply_volatility_filters(
            supabase_admin.table("v_rate_volatility").select(
                "property_id", count="exact"
            ),
            market, markets, platform, bedrooms, is_active,
            property_ids, start_date, end_date,
        )
        count_res = count_query.limit(1).execute()
        total = count_res.count if count_res.count is not None else 0

        rows_query = _apply_volatility_filters(
            supabase_admin.table("v_rate_volatility")
            .select("*")
            .order("recorded_at", desc=True)
            .order("stay_date", desc=True)
            .range(offset, offset + page_size - 1),
            market, markets, platform, bedrooms, is_active,
            property_ids, start_date, end_date,
        )
        rows_res = rows_query.execute()
    except Exception as exc:
        return _dashboard_error(exc)
    return {
        "rows": rows_res.data or [],
        "total": total,
        "page": page,
        "page_size": page_size,
        "loaded": len(rows_res.data or []),
    }


@router.get(
    "/dashboard/properties",
    summary="Distinct tracked properties for the filter dropdowns",
)
async def get_dashboard_properties():
    """One entry per property from v_rate_volatility, deduplicated server
    side. Replaces the once only wide browser fetch the page used for its
    filter dropdowns."""
    try:
        res = (
            supabase_admin.table("v_rate_volatility")
            .select("property_id, property_name, market, platform, bedrooms, is_active")
            .order("recorded_at", desc=True)
            .limit(2500)
            .execute()
        )
    except Exception as exc:
        return _dashboard_error(exc)
    seen: Dict[str, Dict[str, Any]] = {}
    for row in res.data or []:
        pid = row.get("property_id")
        if pid and pid not in seen:
            seen[pid] = {
                "id": pid,
                "name": row.get("property_name"),
                "market": row.get("market"),
                "platform": row.get("platform"),
                "bedrooms": row.get("bedrooms"),
            }
    props = sorted(
        seen.values(),
        key=lambda p: ((p.get("market") or ""), (p.get("name") or "")),
    )
    return props


# FE-08: country for a market name. The four tracked markets are known;
# anything new the database adds later shows under its own name with
# country "Other" until a mapping is added here, and the market list
# itself always comes from the database, never from a hardcoded file.
_MARKET_COUNTRIES: Dict[str, str] = {
    "NYC/NJ Metro": "United States",
    "Miami": "United States",
    "Lagos": "Nigeria",
    "Abuja": "Nigeria",
}


@router.get(
    "/dashboard/markets",
    summary="Tracked markets from the database with country and counts",
)
async def get_dashboard_markets():
    """FE-08: the market list from the get_tracked_markets RPC, so a
    market added in the database appears on the page with no frontend
    edit. Country comes from the small server side map above."""
    try:
        res = supabase_admin.rpc("get_tracked_markets", {}).execute()
    except Exception as exc:
        return _dashboard_error(exc)
    markets = []
    for row in res.data or []:
        name = (row.get("market") or "").strip()
        if not name:
            continue
        # FE-37 fix round 1: the last seen average from the
        # get_market_averages RPC, so a market whose latest rows all
        # carry no rate still shows a rate on its card.
        last_seen_avg, priced = _last_seen_avg(name)
        markets.append({
            "market": name,
            "country": _MARKET_COUNTRIES.get(name, "Other"),
            "active_properties": row.get("active_properties"),
            "last_seen_avg": last_seen_avg,
            "priced_properties": priced,
        })
    markets.sort(key=lambda m: m["market"])
    return markets


@router.get(
    "/dashboard/property/{property_id}",
    summary="One tracked property with its latest rate row",
)
async def get_dashboard_property(property_id: str):
    """FE-12: the property behind /real-estate/:id. Profile fields come
    from the properties table; the latest rate row comes from
    v_rate_volatility. A missing id answers 404."""
    try:
        res = (
            supabase_admin.table("properties")
            .select(
                "id, name, market, platform, bedrooms, url, latitude, "
                "longitude, is_active, host_name, avg_rating, review_count"
            )
            .eq("id", property_id)
            .limit(1)
            .execute()
        )
    except Exception as exc:
        return _dashboard_error(exc)
    rows = res.data or []
    if not rows:
        return _error(
            code="PROPERTY_NOT_FOUND",
            message="No tracked property has that id.",
            retryable=False,
            http_status=status.HTTP_404_NOT_FOUND,
        )
    prop = dict(rows[0])
    try:
        latest = (
            supabase_admin.table("v_rate_volatility")
            .select(
                "nightly_rate, recorded_at, stay_date, currency, "
                "trailing_avg_rate, pct_above_trailing_avg, is_available"
            )
            .eq("property_id", property_id)
            .order("recorded_at", desc=True)
            .limit(1)
            .execute()
        )
        prop["latest_rate"] = (latest.data or [None])[0]
    except Exception as exc:
        return _dashboard_error(exc)
    return prop


@router.get(
    "/dashboard/scrape-health",
    summary="Latest scrape health per job type and platform",
)
async def get_dashboard_scrape_health():
    """All rows of v_scrape_health, one per job type and platform."""
    try:
        res = supabase_admin.table("v_scrape_health").select("*").execute()
    except Exception as exc:
        return _dashboard_error(exc)
    return res.data


@router.get(
    "/dashboard/recent-runs",
    summary="Recent scrape runs, newest first",
)
async def get_dashboard_recent_runs(
    job_type: Optional[str] = Query(default=None),
    limit: int = Query(default=5, ge=1, le=100),
):
    """Recent rows of v_recent_runs. Pass job_type to match a substring,
    such as REAL_ESTATE. The page asks for 5 real estate runs."""
    try:
        query = (
            supabase_admin.table("v_recent_runs")
            .select("*")
            .order("started_at", desc=True)
            .limit(limit)
        )
        if job_type is not None:
            query = query.ilike("job_type", f"%{job_type}%")
        res = query.execute()
    except Exception as exc:
        return _dashboard_error(exc)
    return res.data


@router.get(
    "/dashboard/runs",
    summary="Recent scrape runs for the health strip",
)
async def get_dashboard_runs(
    limit: int = Query(default=100, ge=1, le=500),
):
    """Recent rows of v_recent_runs with no job filter. The health strip
    reads these and picks the latest run per job type itself. Capped at
    100 rows by default; the old browser fetch had no cap on a view that
    holds every scrape run."""
    try:
        res = (
            supabase_admin.table("v_recent_runs")
            .select("*")
            .order("started_at", desc=True)
            .limit(limit)
            .execute()
        )
    except Exception as exc:
        return _dashboard_error(exc)
    return res.data


async def _notify_daily_quota_exhausted_best_effort() -> None:
    """Tier 3 notice for a daily-limit 429, best effort and bounded.

    Called by the chat routes when they answer DAILY_LIMIT_EXCEEDED.
    The notice itself is deduped to once per UTC day inside
    services.operator_alerts. A failure here must never change the
    answer the user gets, so every error is logged and swallowed,
    and the call is capped at 5 seconds.
    """
    try:
        from services.operator_alerts import notify_daily_quota_exhausted
        await asyncio.wait_for(notify_daily_quota_exhausted(), timeout=5)
    except Exception as exc:
        logger.warning(f"Daily quota operator notice failed: {exc}")


def _handle_exception(exc: Exception, session_id: str) -> JSONResponse:
    """Classifies runtime exceptions and maps to structured error responses."""
    # Phase 2 WS6: the race fallback for the non-streaming route.
    # The eager check passed, but another turn took the slot before
    # process_chat_message started. The gate already logged the one
    # rejection row, so this only answers 429 with Retry-After.
    if isinstance(exc, ChatTurnBusy):
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            headers={"Retry-After": str(exc.retry_after_seconds)},
            content={"error": {
                "code": "TURN_BUSY",
                "message": admission_message(exc.retry_after_seconds),
                "retryable": True,
            }},
        )

    # Phase 2 WS5 (FM4): a daily-limit 429 is its own answer: 429
    # with the daily message and retryable false, not the 504
    # UPSTREAM_TIMEOUT with retryable true.
    if isinstance(exc, DailyLimitExceeded):
        logger.warning(f"Daily Groq limit [{session_id}]: {exc}")
        return _error(
            code="DAILY_LIMIT_EXCEEDED",
            message="The daily AI allowance is used up. Chat will be back tomorrow.",
            retryable=False,
            http_status=status.HTTP_429_TOO_MANY_REQUESTS,
        )

    if isinstance(exc, asyncio.TimeoutError):
        logger.warning(f"Upstream timeout [{session_id}]: {exc}")
        return _error(
            code="UPSTREAM_TIMEOUT",
            message="The AI service took too long to respond. Please try again in a moment.",
            retryable=True,
            http_status=status.HTTP_504_GATEWAY_TIMEOUT,
        )

    err_str = str(exc).lower()

    if is_structural_error(exc):
        logger.error(f"Structural Groq error [{session_id}]: {exc}")
        return _error(
            code="UPSTREAM_BAD_REQUEST",
            message="The AI service rejected a request due to a configuration issue.",
            retryable=False,
            http_status=status.HTTP_503_SERVICE_UNAVAILABLE,
        )

    if any(k in err_str for k in ("503", "connection", "timeout", "service unavailable")):
        logger.warning(f"Upstream unavailable [{session_id}]: {exc}")
        return _error(
            code="UPSTREAM_UNAVAILABLE",
            message="The AI service is temporarily unavailable. Please try again in a moment.",
            retryable=True,
            http_status=status.HTTP_503_SERVICE_UNAVAILABLE,
        )

    if "429" in err_str or "rate limit" in err_str:
        logger.warning(f"LLM rate limit hit [{session_id}]: {exc}")
        return _error(
            code="LLM_RATE_LIMIT",
            message="The AI service is under high load. Please wait a few seconds and try again.",
            retryable=True,
            http_status=status.HTTP_429_TOO_MANY_REQUESTS,
        )

    logger.error(f"Unexpected error [{session_id}]: {exc}", exc_info=True)
    return _error(
        code="INTERNAL_ERROR",
        message="An unexpected error occurred. Please try again shortly.",
        retryable=True,
        http_status=status.HTTP_500_INTERNAL_SERVER_ERROR,
    )
