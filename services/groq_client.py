"""
Groq SDK singleton, model constants, and retry-aware API wrapper.
"""

import asyncio
import time
import json
from typing import Any

from groq import Groq
from services.observability import setup_logger
from config import (
    GROQ_API_KEY,
    GROQ_ROUTE_MODEL,
    GROQ_FALLBACK_ROUTE_MODEL,
    GROQ_SYNTHESIS_MODEL,
    GROQ_FALLBACK_SYNTHESIS_MODEL,
)

logger = setup_logger(__name__)

# BE-02: every Groq call is capped at 30 seconds. A timeout is not
# retried: the caller answers it with a 504, so a hung upstream cannot
# hold a worker past 35 seconds.
GROQ_CALL_TIMEOUT_SECONDS = 30

groq_client = Groq(api_key=GROQ_API_KEY)

# The SDK's own create method, kept to tell a real client from a test
# fake: the raw-response path below runs only when the client still
# carries this exact method, so patched or fake clients keep calling
# plain create and existing tests keep passing.
_SDK_CREATE_FUNC = groq_client.chat.completions.create.__func__

_RATELIMIT_REQUESTS_HEADER = "x-ratelimit-remaining-requests"
_RATELIMIT_TOKENS_HEADER = "x-ratelimit-remaining-tokens"


def _ratelimit_remaining(headers) -> dict:
    """Remaining Groq quota read from response headers, or None each
    when the headers carry no count. Header names match case
    insensitively, since httpx and dict headers differ in case."""
    remaining = {
        "ratelimit_remaining_requests": None,
        "ratelimit_remaining_tokens": None,
    }
    if not headers:
        return remaining
    lowered = {}
    try:
        for key, value in dict(headers).items():
            lowered[str(key).lower()] = value
    except (TypeError, ValueError):
        return remaining
    for header, field in (
        (_RATELIMIT_REQUESTS_HEADER, "ratelimit_remaining_requests"),
        (_RATELIMIT_TOKENS_HEADER, "ratelimit_remaining_tokens"),
    ):
        raw = lowered.get(header)
        if raw is None:
            continue
        try:
            remaining[field] = int(raw)
        except (TypeError, ValueError):
            continue
    return remaining


def _headers_from_error(exc: Exception) -> dict:
    """Response headers carried by a failed Groq call, if any."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return {}
    try:
        return dict(headers)
    except (TypeError, ValueError):
        return {}


def _is_sdk_create(create) -> bool:
    """True only when `create` is the Groq SDK's own method on a real
    client: a bound method whose underlying function is the one captured
    at import. Patched functions and test fakes fail this check."""
    func = getattr(create, "__func__", None)
    return func is not None and func is _SDK_CREATE_FUNC


def _invoke_create(client, kwargs: dict):
    """Calls chat.completions.create on `client` and returns the parsed
    completion plus the response headers.

    On a real SDK client the raw-response path runs, so the rate-limit
    headers are visible. On a patched or fake client the plain create
    call runs instead, and the headers come back empty.
    """
    completions = client.chat.completions
    create = getattr(completions, "create", None)
    raw = getattr(completions, "with_raw_response", None)
    if raw is not None and create is not None and _is_sdk_create(create):
        raw_create = getattr(raw, "create", None)
        if raw_create is not None:
            raw_resp = raw_create(**kwargs)
            headers = dict(getattr(raw_resp, "headers", {}) or {})
            return raw_resp.parse(), headers
    return create(**kwargs), {}

_STRUCTURAL_ERROR_CODES = frozenset({
    "tool_use_failed",
    "invalid_request_error",
    "context_length_exceeded",
    "json_validate_failed",
})

_RETRYABLE_HTTP_STATUSES = frozenset({429, 500, 502, 503, 504})


def is_structural_error(exc: Exception) -> bool:
    """Return True if error is caused by bad payload/schema, NOT transient."""
    body = getattr(exc, "body", {}) or {}
    if isinstance(body, dict):
        code = body.get("error", {}).get("code", "") or ""
        msg = body.get("error", {}).get("message", "") or ""
        if code in _STRUCTURAL_ERROR_CODES:
            return True
        if "tool choice is none" in msg.lower():
            return True
    status = getattr(getattr(exc, "response", None), "status_code", None)
    return status == 400


def is_retryable_error(exc: Exception) -> bool:
    """Return True if error is transient and worth retrying."""
    if is_structural_error(exc):
        return False
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status in _RETRYABLE_HTTP_STATUSES:
        return True
    return status is None


async def groq_call(
    *,
    model: str,
    messages: list,
    tools: list = None,
    tool_choice: str = "none",
    max_tokens: int = 1000,
    temperature: float = 0.2,
    max_retries: int = 3,
    base_delay: float = 1.0,
    response_format: dict = None,
    seed: int | None = None,
    top_p: float | None = None,
):
    """
    Async Groq completion call with deterministic exponential backoff.
    Raises immediately on structural 400 errors without retrying, and
    raises TimeoutError without retrying when the 30 second call
    timeout (BE-02) fires, so the route can answer with a 504.

    BE-06 determinism: callers pass seed and top_p (router and action
    resolver use seed 42 and top_p 1.0; retrieval and synthesis use
    seed 42 and top_p 0.9), so the same question returns the same tool
    calls. Retries use a fixed exponential backoff with no random
    jitter, so the measured path has no jitter to account for.
    """
    last_exc = None

    for attempt in range(max_retries):
        try:
            kwargs = dict(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            if seed is not None:
                kwargs["seed"] = seed
            if top_p is not None:
                kwargs["top_p"] = top_p
            if tools:
                kwargs["tools"] = tools
                kwargs["tool_choice"] = tool_choice
            if response_format:
                kwargs["response_format"] = response_format

            loop = asyncio.get_event_loop()
            started = time.monotonic()
            result, headers = await asyncio.wait_for(
                loop.run_in_executor(
                    None,
                    lambda: _invoke_create(groq_client, kwargs),
                ),
                timeout=GROQ_CALL_TIMEOUT_SECONDS,
            )
            # OBS-01: token usage, latency and model for every Groq call.
            # Workstream 3.3: the remaining request and token counts from
            # the Groq response headers ride on the same row, so the
            # quota left after each call is visible in app_logs.
            latency_ms = (time.monotonic() - started) * 1000
            usage = getattr(result, "usage", None)
            logger.info(
                f"[groq_call] model={model} ok "
                f"latency_ms={latency_ms:.0f}",
                extra={"details": {
                    "model": model,
                    "latency_ms": round(latency_ms, 1),
                    "prompt_tokens": getattr(
                        usage, "prompt_tokens", None),
                    "completion_tokens": getattr(
                        usage, "completion_tokens", None),
                    "total_tokens": getattr(
                        usage, "total_tokens", None),
                    "tools": bool(tools),
                    **_ratelimit_remaining(headers),
                }},
            )
            return result

        except asyncio.TimeoutError:
            logger.warning(
                f"[groq_call] {model} timed out after {GROQ_CALL_TIMEOUT_SECONDS}s; not retrying",
                extra={"details": {
                    "model": model,
                    "latency_ms": GROQ_CALL_TIMEOUT_SECONDS * 1000,
                    "status": "timeout",
                }},
            )
            raise TimeoutError(
                f"groq_call: model={model} timed out after {GROQ_CALL_TIMEOUT_SECONDS}s"
            ) from None
        except Exception as exc:
            last_exc = exc
            if is_structural_error(exc):
                raise
            if is_retryable_error(exc):
                # BE-06: fixed exponential backoff, no random jitter,
                # so retries are deterministic on the measured path.
                delay = base_delay * (2 ** attempt)
                logger.warning(
                    f"[groq_call] {model} attempt {attempt + 1}/{max_retries} "
                    f"retrying in {delay:.1f}s. Error: {exc}",
                    extra={"details": {
                        "model": model,
                        "status": "retry",
                        "attempt": attempt + 1,
                        "max_retries": max_retries,
                        **_ratelimit_remaining(
                            _headers_from_error(exc)),
                    }},
                )
                await asyncio.sleep(delay)
            else:
                raise

    raise RuntimeError(
        f"groq_call: all {max_retries} retries exhausted for model={model}"
    ) from last_exc


def groq_call_sync(
    *,
    model: str,
    messages: list,
    client=None,
    temperature: float = 0.2,
    max_tokens: int = 1000,
    seed: int | None = None,
    top_p: float | None = None,
):
    """Synchronous single-attempt Groq completion with the same
    [groq_call] log row as the async wrapper: model, latency, token
    usage, and the remaining counts from the response headers.

    Used by the Amara RAG route, which runs in a worker thread and
    cannot await groq_call. Amara keeps its own primary to fallback
    sequence in routes/v1/rag.py, so this helper retries nothing: one
    attempt, one row, and the exception propagates to the caller.
    """
    kwargs = dict(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    if seed is not None:
        kwargs["seed"] = seed
    if top_p is not None:
        kwargs["top_p"] = top_p
    use_client = client if client is not None else groq_client
    started = time.monotonic()
    try:
        result, headers = _invoke_create(use_client, kwargs)
    except Exception as exc:
        latency_ms = (time.monotonic() - started) * 1000
        logger.warning(
            f"[groq_call] model={model} error "
            f"latency_ms={latency_ms:.0f}",
            extra={"details": {
                "model": model,
                "latency_ms": round(latency_ms, 1),
                "status": "error",
                "error": str(exc)[:500],
                **_ratelimit_remaining(_headers_from_error(exc)),
            }},
        )
        raise
    latency_ms = (time.monotonic() - started) * 1000
    usage = getattr(result, "usage", None)
    logger.info(
        f"[groq_call] model={model} ok "
        f"latency_ms={latency_ms:.0f}",
        extra={"details": {
            "model": model,
            "latency_ms": round(latency_ms, 1),
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
            "total_tokens": getattr(usage, "total_tokens", None),
            "tools": False,
            **_ratelimit_remaining(headers),
        }},
    )
    return result


def extract_failed_generation(exc: Exception) -> str:
    """Pull the failed_generation string from a Groq 400 body, or return empty string."""
    body = getattr(exc, "body", {}) or {}
    if isinstance(body, dict):
        return body.get("error", {}).get("failed_generation", "") or ""
    return ""
