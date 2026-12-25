"""
Real Estate Intelligence Layer — v1 API routes.

Endpoints:
  POST /api/v1/real-estate/chat          — non-streaming JSON response (backwards compat)
  POST /api/v1/real-estate/chat/stream   — SSE streaming response (preferred)
  GET  /api/v1/real-estate/chat/starters — suggested prompt starters
"""
import json
import logging
from typing import Any, AsyncIterator, Dict, List, Optional

from fastapi import APIRouter, Query, Request, status
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from services.groq_service import process_chat_message, stream_chat_message
from services.groq_client import is_structural_error
from services.rate_limiter import limiter
from services.supabase_service import supabase_admin
from services.observability import setup_logger

logger = setup_logger(__name__)

router = APIRouter(
    prefix="/api/v1/real-estate",
    tags=["Real Estate Intelligence Layer — v1"],
)


class ChatRequest(BaseModel):
    message:    str                         = Field(..., min_length=1, max_length=2000)
    session_id: str                         = Field(..., min_length=1, max_length=128)
    context:    Optional[Dict[str, Any]]    = Field(default_factory=dict)


class ChatResponse(BaseModel):
    reply:            str
    path_used:        str
    tools_called:     List[Dict[str, Any]] = []
    suggested_actions: List[str]           = []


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
    client_key = payload.session_id or request.client.host
    try:
        _check_rate_limit(client_key)
    except Exception as rate_exc:
        return _error(
            code="RATE_LIMIT_EXCEEDED",
            message=str(getattr(rate_exc, "detail", "Too many requests. Please wait before trying again.")),
            retryable=True,
            http_status=status.HTTP_429_TOO_MANY_REQUESTS,
        )

    try:
        result = await process_chat_message(
            user_query=payload.message,
            session_id=payload.session_id,
            session_context=payload.context or {},
        )
        return ChatResponse(
            reply=result["reply"],
            path_used=result["path_used"],
            tools_called=result.get("tools_called", []),
            suggested_actions=result.get("suggested_actions", []),
        )

    except Exception as exc:
        return _handle_exception(exc, payload.session_id)


@router.post(
    "/chat/stream",
    summary="Send a message to Pulse AI — receives Server-Sent Events stream",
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
    client_key = payload.session_id or request.client.host
    try:
        _check_rate_limit(client_key)
    except Exception as rate_exc:
        msg = str(getattr(rate_exc, "detail", "Too many requests. Please wait before trying again."))
        return StreamingResponse(
            _sse_error_stream("RATE_LIMIT_EXCEEDED", msg),
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            media_type="text/event-stream",
        )

    async def event_generator() -> AsyncIterator[str]:
        try:
            async for event in stream_chat_message(
                user_query=payload.message,
                session_id=payload.session_id,
                session_context=payload.context or {},
            ):
                event_type = event.get("type", "token")
                data = json.dumps(event)

                if event_type in ("status", "tool_call", "token", "done"):
                    yield f"event: {event_type}\ndata: {data}\n\n"
                else:
                    yield f"event: {event_type}\ndata: {data}\n\n"

        except Exception as exc:
            logger.error(f"SSE stream error [{payload.session_id}]: {exc}", exc_info=True)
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
    result. Callers read only the block they need. The zero argument
    overload is ambiguous through PostgREST, so it is never called."""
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
    return res.data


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
        res = query.execute()
    except Exception as exc:
        return _dashboard_error(exc)
    return res.data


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


def _handle_exception(exc: Exception, session_id: str) -> JSONResponse:
    """Classifies runtime exceptions and maps to structured error responses."""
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
