"""
Groq SDK singleton, model constants, and retry-aware API wrapper.
"""

import asyncio
import re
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
    GROQ_MAX_MAIN_MODEL_CALLS_PER_TURN,
    GROQ_MAX_FALLBACK_CALLS_PER_TURN,
    GROQ_MAX_RETRIES_PER_CALL,
)

logger = setup_logger(__name__)

# Phase 2 WS4 (C1): the per-turn call budget. One object is created
# per turn and discarded at the end of it, so concurrent turns each get
# their own budget and the cap never leaks across turns. The budget
# counts attempts, not logical calls: every HTTP request to the main
# model is one unit (a first try, each retry, the action resolver's
# fallback to the main model). Fallback-model calls count against the
# fallback counter the same way, so a dead main model cannot burn the
# fallback daily quota without bound.


class BudgetExhausted(Exception):
    """Raised when a per-turn budget counter is empty. Callers tell
    this apart from a rate limit: a budget hit degrades the turn with
    a named reply, a rate limit moves to the fallback model."""


class MainModelBudget:
    """Per-turn budget for main-model and fallback-model attempts."""

    def __init__(
        self,
        main_cap: int | None = None,
        fallback_cap: int | None = None,
        max_retries: int | None = None,
        turn_deadline: float | None = None,
    ):
        self.main_cap = main_cap or GROQ_MAX_MAIN_MODEL_CALLS_PER_TURN
        self.fallback_cap = (
            fallback_cap or GROQ_MAX_FALLBACK_CALLS_PER_TURN)
        self.max_retries = max_retries or GROQ_MAX_RETRIES_PER_CALL
        # turn_deadline is a time.monotonic() value: the end of the
        # 30 second route budget for this turn. groq_call never starts
        # a retry that cannot finish before it.
        self.turn_deadline = turn_deadline
        self.main_remaining = self.main_cap
        self.fallback_remaining = self.fallback_cap
        self.spent_main = 0
        self.spent_fallback = 0
        # Cap-hit state for the turn, read by the agent loop after the
        # loop ends: whether any cap fired, whether a retrieval round
        # was skipped because of the cap, and the degraded reply state.
        self.cap_hit = False
        self.rounds_skipped = False
        self.degraded = False
        self.notice = ""
        self._cap_hit_phases: set[str] = set()

    @property
    def remaining(self) -> int:
        """Main-model attempts left this turn."""
        return self.main_remaining

    @property
    def spent(self) -> dict:
        """Attempts spent so far, for the cap_hit log row."""
        return {"main": self.spent_main, "fallback": self.spent_fallback}

    def remaining_for(self, model: str) -> int:
        """Attempts left for one model: the main counter for the main
        model, the fallback counter for every other model."""
        if model == GROQ_SYNTHESIS_MODEL:
            return self.main_remaining
        return self.fallback_remaining

    def cap_for(self, model: str) -> int:
        """The configured cap for one model, for the cap_hit row."""
        if model == GROQ_SYNTHESIS_MODEL:
            return self.main_cap
        return self.fallback_cap

    def acquire(self, model: str) -> None:
        """Spends one attempt for a model, before the request is sent,
        so a call that times out or fails still counts. Raises
        BudgetExhausted without calling or sleeping when the counter
        for that model is empty."""
        if model == GROQ_SYNTHESIS_MODEL:
            if self.main_remaining <= 0:
                raise BudgetExhausted(
                    "Main-model call budget exhausted for this turn "
                    f"(cap {self.main_cap})")
            self.main_remaining -= 1
            self.spent_main += 1
            return
        if self.fallback_remaining <= 0:
            raise BudgetExhausted(
                "Fallback-model call budget exhausted for this turn "
                f"(cap {self.fallback_cap})")
        self.fallback_remaining -= 1
        self.spent_fallback += 1

    def note_cap_hit(self, phase: str, model: str) -> dict | None:
        """Records a cap hit in one phase (retrieval, synthesis,
        resolver). Returns the details for the [agent_loop] cap_hit
        log row on the first hit in that phase, None after, so a turn
        logs at most one row per phase."""
        self.cap_hit = True
        if phase in self._cap_hit_phases:
            return None
        self._cap_hit_phases.add(phase)
        from services.observability import get_request_id, get_session_id

        return {
            "cap": self.cap_for(model),
            "spent": self.spent,
            "model": model,
            "phase": phase,
            "request_id": get_request_id(),
            "session_id": get_session_id(),
        }


# BE-02: every Groq call is capped at 30 seconds. A timeout is not
# retried: the caller answers it with a 504, so a hung upstream cannot
# hold a worker past 35 seconds.
GROQ_CALL_TIMEOUT_SECONDS = 30

# Phase 2 WS4: a typical Groq call takes a few seconds. A retry is
# never started when the sleep plus a call of this length would run
# past the turn deadline. This is a conservative estimate, not a
# measured median; the deadline check only needs an order of magnitude.
_TYPICAL_CALL_SECONDS = 5.0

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


class DailyLimitExceeded(Exception):
    """Raised when Groq answers 429 for the per-day limit (RPD).

    A daily limit never recovers inside the turn, so it is never
    retried: the caller moves to the next model at once, and when
    every model reports it, the route answers with the daily message
    instead of a timeout. Carries the model, the Groq error code and
    the remaining request count from the response headers, so the log
    row names the limit type.
    """

    def __init__(self, model: str, groq_code: str = "",
                 remaining_requests=None, message: str = ""):
        super().__init__(
            message or f"Daily Groq limit reached for model={model}")
        self.model = model
        self.limit_type = "daily"
        self.groq_code = groq_code
        self.remaining_requests = remaining_requests


def _groq_error_text(exc: Exception) -> str:
    """The error message text Groq sent, from the body or the exception."""
    body = getattr(exc, "body", {}) or {}
    if isinstance(body, dict):
        message = body.get("error", {}).get("message", "") or ""
        if message:
            return str(message)
    return str(exc)


def _groq_error_code(exc: Exception) -> str:
    """The error code Groq sent, such as rate_limit_exceeded, or empty."""
    body = getattr(exc, "body", {}) or {}
    if isinstance(body, dict):
        return str(body.get("error", {}).get("code", "") or "")
    return ""


_DAILY_LIMIT_MARKERS = (
    "per day",
    "requests per day",
    "(rpd)",
    "daily limit",
    "daily quota",
    "requests/day",
)

_PER_MINUTE_LIMIT_MARKERS = (
    "per minute",
    "requests per minute",
    "tokens per minute",
    "(rpm)",
    "(tpm)",
)


def classify_rate_limit(exc: Exception) -> str | None:
    """Names the limit type behind a Groq 429, or None when it is not
    a rate limit at all.

    Groq names the limit in the error message: a daily limit reads
    "requests per day (RPD)" and a per-minute limit reads "requests
    per minute (RPM)" or "tokens per minute (TPM)". The distinction
    decides the retry: a daily limit is never retried, a per-minute
    limit is retried once after the wait Groq names.
    """
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status != 429:
        return None
    text = _groq_error_text(exc).lower()
    if any(marker in text for marker in _DAILY_LIMIT_MARKERS):
        return "daily"
    if any(marker in text for marker in _PER_MINUTE_LIMIT_MARKERS):
        return "per-minute"
    return None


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
    """Return True if error is transient and worth retrying.

    Phase 2 WS5 (FM4, L3): a daily-limit 429 is not retryable. The
    quota is gone until the next day, so retrying only burns attempts
    and stretches the turn toward the 30 second budget.
    """
    if is_structural_error(exc):
        return False
    if classify_rate_limit(exc) == "daily":
        return False
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status in _RETRYABLE_HTTP_STATUSES:
        return True
    return status is None


_RETRY_AFTER_PATTERNS = (
    # Groq names the wait in the 429 message: "Please try again in 6s"
    # for RPM, "Please try again in 0.9s" for TPM in the Stage 3b window.
    re.compile(r"try again in\s+([0-9]+(?:\.[0-9]+)?)\s*s", re.IGNORECASE),
    re.compile(r"retry[ -]after[:\s]+([0-9]+(?:\.[0-9]+)?)\s*s?", re.IGNORECASE),
)


def _retry_after_seconds(exc: Exception) -> float | None:
    """The wait Groq names for a 429, in seconds, from the retry-after
    response header or the error message. None when Groq names none,
    so the caller falls back to exponential backoff."""
    headers = _headers_from_error(exc)
    if headers:
        lowered = {str(k).lower(): v for k, v in dict(headers).items()}
        raw = lowered.get("retry-after")
        if raw is not None:
            try:
                return float(raw)
            except (TypeError, ValueError):
                pass
    body = getattr(exc, "body", {}) or {}
    texts = [str(exc)]
    if isinstance(body, dict):
        message = body.get("error", {}).get("message", "") or ""
        if message:
            texts.append(str(message))
    for text in texts:
        for pattern in _RETRY_AFTER_PATTERNS:
            match = pattern.search(text)
            if match:
                try:
                    return float(match.group(1))
                except (TypeError, ValueError):
                    continue
    return None


def _retry_delay(exc: Exception, attempt: int, base_delay: float) -> float:
    """The wait before the next attempt. On a 429, the wait Groq names
    in the error message wins over the fixed exponential backoff;
    every other retryable error keeps the deterministic backoff."""
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status == 429:
        named = _retry_after_seconds(exc)
        if named is not None:
            return named
    # BE-06: fixed exponential backoff, no random jitter, so retries
    # are deterministic on the measured path.
    return base_delay * (2 ** attempt)


def _log_groq_call_failure(model: str, started: float,
                           exc: Exception) -> None:
    """One [groq_call] row for a failed attempt, so the app_logs
    ledger counts attempts, not just successes. The row mirrors the
    sync variant's error row: model, latency, error text, Groq code
    and the remaining counts from the response headers. Without it a
    structural 400 or any other non-retryable failure left no row at
    all, and an ok-row ledger undercounted what Groq actually saw."""
    latency_ms = (time.monotonic() - started) * 1000
    logger.warning(
        f"[groq_call] model={model} error latency_ms={latency_ms:.0f}",
        extra={"details": {
            "model": model,
            "latency_ms": round(latency_ms, 1),
            "status": "error",
            "error": str(exc)[:500],
            "groq_code": _groq_error_code(exc),
            **_ratelimit_remaining(_headers_from_error(exc)),
        }},
    )


def _log_groq_call_stream_success(model: str, started: float) -> None:
    """One [groq_call] row for a streamed synthesis attempt that
    answered, so the app_logs ledger counts it like a non-streaming
    call. The stream exposes no usage object (the call does not pass
    stream_options include_usage), so the token counts are absent;
    the row carries model, latency and status, plus a stream marker
    so the ledger can tell streamed rows apart."""
    latency_ms = (time.monotonic() - started) * 1000
    logger.info(
        f"[groq_call] model={model} ok "
        f"latency_ms={latency_ms:.0f}",
        extra={"details": {
            "model": model,
            "latency_ms": round(latency_ms, 1),
            "status": "ok",
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
            "tools": False,
            "stream": True,
        }},
    )


def _log_groq_call_timeout(model: str, timeout_seconds: float) -> None:
    """One [groq_call] row for a call that timed out, mirroring the
    timeout row groq_call writes. The latency is the timeout the
    caller actually waited, passed in because the caller may run
    under its own timeout value."""
    logger.warning(
        f"[groq_call] {model} timed out after "
        f"{timeout_seconds}s; not retrying",
        extra={"details": {
            "model": model,
            "latency_ms": timeout_seconds * 1000,
            "status": "timeout",
        }},
    )


async def groq_call(
    *,
    model: str,
    messages: list,
    tools: list = None,
    tool_choice: str = "none",
    max_tokens: int = 1000,
    temperature: float = 0.2,
    max_retries: int | None = None,
    base_delay: float = 1.0,
    response_format: dict = None,
    seed: int | None = None,
    top_p: float | None = None,
    budget: "MainModelBudget | None" = None,
    turn_deadline: float | None = None,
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

    Phase 2 WS4: max_retries defaults to GROQ_MAX_RETRIES_PER_CALL.
    When a budget is passed, attempts_allowed is min(max_retries,
    budget.remaining) for that model, the budget is decremented before
    each attempt is sent, and a BudgetExhausted is raised without
    calling or sleeping when the counter for the model is empty. On a
    429 the retry honours the wait Groq names instead of the fixed
    backoff, and no retry is started when the sleep plus a typical
    call would run past the turn deadline on the budget.

    Phase 2 WS5 (FM4, L3): a daily-limit 429 raises
    DailyLimitExceeded at once, with zero retries, and the log row
    names the limit type and the remaining count from the response
    headers. A per-minute 429 retries after the wait Groq names, and
    no retry starts when the turn is already past about 20 seconds
    (the deadline check below). turn_deadline is a time.monotonic()
    value for callers that carry no budget, such as the router; the
    budget deadline wins when both are given.

    Failed attempts log a [groq_call] row marked error, the same as
    the sync variant, so the ledger counts attempts, not just
    successes. When the loop ends, the final error names the attempts
    actually made: a retry skipped by the deadline check is reported
    as such, never as retries exhausted.
    """
    if max_retries is None:
        max_retries = GROQ_MAX_RETRIES_PER_CALL
    last_exc = None
    attempts_made = 0
    retry_skipped_deadline = False

    if budget is not None:
        attempts_allowed = min(max_retries, budget.remaining_for(model))
        if attempts_allowed <= 0:
            raise BudgetExhausted(
                f"groq_call: budget exhausted for model={model} "
                f"(cap {budget.cap_for(model)})")
        budget_limited = attempts_allowed < max_retries
    else:
        attempts_allowed = max_retries
        budget_limited = False

    # The deadline no retry may cross: the budget deadline when the
    # turn carries one, else the explicit turn_deadline from the
    # caller. A turn at 20 seconds with a 6 second named wait plus a
    # typical 5 second call would land past the 30 second budget, so
    # the check below refuses the retry.
    effective_deadline = turn_deadline
    if budget is not None and budget.turn_deadline is not None:
        effective_deadline = budget.turn_deadline

    for attempt in range(attempts_allowed):
        attempts_made = attempt + 1
        if budget is not None:
            # Decrement before sending, so a timed-out or failed call
            # still counts. Raises BudgetExhausted when empty.
            budget.acquire(model)
        try:
            started = time.monotonic()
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
                _log_groq_call_failure(model, started, exc)
                raise
            # Phase 2 WS5 (FM4): a daily-limit 429 is never retried.
            # Log the limit type, the Groq error code and the remaining
            # count from the headers, then raise DailyLimitExceeded so
            # the caller moves to the next model at once and the route
            # can answer with the daily message when every model
            # reports it.
            if classify_rate_limit(exc) == "daily":
                remaining = _ratelimit_remaining(_headers_from_error(exc))
                logger.warning(
                    f"[groq_call] {model} daily limit reached; not retrying",
                    extra={"details": {
                        "model": model,
                        "status": "daily_limit",
                        "limit_type": "daily",
                        "groq_code": _groq_error_code(exc),
                        **remaining,
                    }},
                )
                raise DailyLimitExceeded(
                    model=model,
                    groq_code=_groq_error_code(exc),
                    remaining_requests=remaining.get(
                        "ratelimit_remaining_requests"),
                    message=str(exc),
                ) from exc
            if is_retryable_error(exc):
                if attempt + 1 >= attempts_allowed:
                    break
                delay = _retry_delay(exc, attempt, base_delay)
                if effective_deadline is not None:
                    if (time.monotonic() + delay + _TYPICAL_CALL_SECONDS
                            > effective_deadline):
                        # A retry that cannot finish inside the turn
                        # budget is never started; the caller moves on
                        # to the fallback model instead. Remember the
                        # skip, so the final error says how many
                        # attempts were actually made.
                        retry_skipped_deadline = True
                        logger.warning(
                            f"[groq_call] {model} skipping retry: turn "
                            f"past 20s, delay {delay:.1f}s would pass "
                            "the deadline",
                            extra={"details": {
                                "model": model,
                                "status": "retry_skipped_deadline",
                                "limit_type": classify_rate_limit(exc),
                                "groq_code": _groq_error_code(exc),
                                **_ratelimit_remaining(
                                    _headers_from_error(exc)),
                            }},
                        )
                        break
                logger.warning(
                    f"[groq_call] {model} attempt {attempt + 1}/{attempts_allowed} "
                    f"retrying in {delay:.1f}s. Error: {exc}",
                    extra={"details": {
                        "model": model,
                        "status": "retry",
                        "attempt": attempt + 1,
                        "max_retries": attempts_allowed,
                        "limit_type": classify_rate_limit(exc),
                        "groq_code": _groq_error_code(exc),
                        **_ratelimit_remaining(
                            _headers_from_error(exc)),
                    }},
                )
                await asyncio.sleep(delay)
            else:
                _log_groq_call_failure(model, started, exc)
                raise

    if budget_limited and budget is not None \
            and budget.remaining_for(model) <= 0:
        # The attempts ran out because the budget did, not because the
        # retry count did: say so, so the caller can tell a budget hit
        # apart from a rate limit and move to the fallback model.
        raise BudgetExhausted(
            f"groq_call: budget exhausted for model={model} "
            f"(cap {budget.cap_for(model)})"
        ) from last_exc

    if retry_skipped_deadline:
        # Fewer attempts were made than allowed: the retry was never
        # started, so the error says how many were actually made
        # instead of claiming the retries were exhausted.
        raise RuntimeError(
            f"groq_call: {attempts_made} of {attempts_allowed} attempts "
            f"made for model={model}; retry skipped, turn past deadline"
        ) from last_exc

    raise RuntimeError(
        f"groq_call: all {attempts_allowed} attempts failed for model={model}"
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
