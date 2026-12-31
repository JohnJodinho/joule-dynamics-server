"""Agentic orchestration: multi-round tool execution, synthesis, and streaming."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import itertools
import json
import math
import time
from typing import AsyncIterator

from langfuse import get_client, observe, propagate_attributes

from config import (
    CHAT_ADMISSION_RETRY_AFTER_SECONDS,
    CHAT_MAX_CONCURRENT_TURNS,
    GROQ_THIRD_SYNTHESIS_MODEL,
)
from services.groq_client import (
    GROQ_FALLBACK_SYNTHESIS_MODEL,
    GROQ_ROUTE_MODEL,
    GROQ_SYNTHESIS_MODEL,
    GROQ_CALL_TIMEOUT_SECONDS,
    BudgetExhausted,
    DailyLimitExceeded,
    MainModelBudget,
    _log_groq_call_failure,
    _log_groq_call_stream_success,
    _log_groq_call_timeout,
    classify_rate_limit,
    extract_failed_generation,
    groq_call,
    groq_client as _gc,
    is_structural_error,
)
from services.market_registry import market_registry
from services.observability import (
    ensure_db_counter,
    get_db_counter,
    get_request_id,
    get_session_id,
    setup_logger,
)
from services.prompts import PULSE_GREETING, build_system_prompt
from services.query_router import classify_query
from services.session import append_message, get_context_window, get_history
from services.stream_utils import (
    compress_for_history,
    extract_clarification_options,
    strip_internal_model_markers,
    strip_internal_tokens,
)
from services.supabase_service import (
    MethodologyRetrievalError,
    search_methodology_rag,
)
from services.tool_compressor import compress_tool_output
from services.tool_executor import (
    execute_tool_by_name,
    normalize_assistant_message,
    parse_failed_generation,
    parse_tool_args,
)
from services.action_resolver import resolve_actions_safely
from services.tools import (
    COMMERCIAL_TOOLS,
    SUGGEST_ACTIONS_TOOL,
    discover_tools,
    last_discovery_degraded,
)

logger = setup_logger(__name__)

MAX_TOOL_ROUNDS = 3

# Phase 2 WS4: the route budget the turn deadline is measured against.
# Mirrors _CHAT_TIMEOUT_SECONDS in routes/v1/real_estate.py (30 s).
# The budget object carries this deadline so groq_call never starts a
# retry that cannot finish inside the turn.
_ROUTE_BUDGET_SECONDS = 30


# Phase 2 WS6 (L1, L2, L4, L5): admission control, one turn at a time.
# The free tier cannot run concurrent turns: the first-call burst of 5
# turns (about 8,895 prompt tokens) already breaches the 8,000 TPM
# limit, and measured throughput is about 1.3 turns per minute, about
# 0.4 turns in flight on average. So a semaphore of 1 guards the two
# chat entry points, and an excess turn is answered immediately with
# 429 and a try-again message instead of burning quota for 30 seconds
# and then 504. That is queueing, not concurrency: the client retries.
#
# How N is computed: N is the seconds left of the running turn's 30
# second route budget, rounded up, clamped to 1..30. The running turn
# is cut off by that budget, so a slot frees no later than N seconds
# from now. N is therefore an honest upper bound on the wait, not a
# prediction of when the running turn finishes (a typical turn takes
# about 23.5 s, so the real wait is usually shorter). When no running
# turn is tracked, which should not happen on a rejection, N falls
# back to CHAT_ADMISSION_RETRY_AFTER_SECONDS (default 30).
#
# The semaphore is created lazily per event loop, because the test
# suite runs each test under asyncio.run with a fresh loop. In
# production there is one loop, so the semaphore is created once.


class ChatTurnBusy(Exception):
    """Raised when a chat turn arrives while the admission semaphore
    is full. Carries the retry-after seconds for the 429 answer."""

    def __init__(self, retry_after_seconds: int):
        self.retry_after_seconds = retry_after_seconds
        super().__init__(admission_message(retry_after_seconds))


def admission_message(retry_after_seconds: int) -> str:
    """The exact 429 message for a rejected turn, naming N seconds."""
    return (
        "At capacity. Please try again in "
        f"{retry_after_seconds} seconds."
    )


_chat_turn_semaphore: asyncio.Semaphore | None = None
_chat_turn_semaphore_loop: asyncio.AbstractEventLoop | None = None
# Start times (time.monotonic) of the turns currently holding a slot.
_chat_turn_started_at: list[float] = []


def _get_chat_turn_semaphore() -> asyncio.Semaphore:
    global _chat_turn_semaphore, _chat_turn_semaphore_loop
    loop = asyncio.get_running_loop()
    if (_chat_turn_semaphore is None
            or _chat_turn_semaphore_loop is not loop):
        _chat_turn_semaphore = asyncio.Semaphore(
            CHAT_MAX_CONCURRENT_TURNS)
        _chat_turn_semaphore_loop = loop
        _chat_turn_started_at.clear()
    return _chat_turn_semaphore


def admission_retry_after_seconds() -> int:
    """Seconds until a slot frees: the soonest remaining route budget
    across the running turns, rounded up, clamped to 1..30. Falls back
    to the configured default when no running turn is tracked."""
    if not _chat_turn_started_at:
        return CHAT_ADMISSION_RETRY_AFTER_SECONDS
    now = time.monotonic()
    soonest = min(
        _ROUTE_BUDGET_SECONDS - (now - started)
        for started in _chat_turn_started_at)
    return max(1, min(_ROUTE_BUDGET_SECONDS, math.ceil(soonest)))


def chat_turn_busy() -> tuple[bool, int]:
    """Non-blocking admission probe for the routes: (is_full, N).
    The routes answer 429 eagerly from this, before building a
    response, so a rejected stream is an HTTP 429 and not a stalled
    SSE stream. This probe writes no log row; the rejection is logged
    exactly once by whichever path answers it (the route helper or
    the gate below)."""
    semaphore = _get_chat_turn_semaphore()
    if semaphore.locked():
        return True, admission_retry_after_seconds()
    return False, CHAT_ADMISSION_RETRY_AFTER_SECONDS


def log_admission_rejection(retry_after_seconds: int) -> None:
    """One log row per rejected turn, message [agent_loop]
    admission_rejected, with request id, session id, the retry-after
    value, and the user-facing message, per the reporting contract
    (findings section H). The final evaluation counts rejections
    from app_logs on this message."""
    logger.warning(
        "[agent_loop] admission_rejected",
        extra={"details": {
            "failure_point": "admission_control",
            "cause": "turn_busy",
            "max_concurrent_turns": CHAT_MAX_CONCURRENT_TURNS,
            "retry_after_seconds": retry_after_seconds,
            "request_id": get_request_id(),
            "session_id": get_session_id(),
            "user_message_sent": admission_message(retry_after_seconds),
        }},
    )


@contextlib.asynccontextmanager
async def chat_turn_slot():
    """Holds one admission slot for a turn. Raises ChatTurnBusy
    immediately when no slot is free: never waits, never queues
    inside the route. The slot is released in the finally, so a turn
    that fails or times out cannot wedge the gate."""
    semaphore = _get_chat_turn_semaphore()
    if semaphore.locked():
        retry_after = admission_retry_after_seconds()
        log_admission_rejection(retry_after)
        raise ChatTurnBusy(retry_after)
    await semaphore.acquire()
    started = time.monotonic()
    _chat_turn_started_at.append(started)
    try:
        yield
    finally:
        _chat_turn_started_at.remove(started)
        semaphore.release()


def _admission_gated(func):
    """Decorator for process_chat_message: the gate runs outside the
    turn, so a rejected turn does no work and holds no slot."""
    @functools.wraps(func)
    async def wrapper(*args, **kwargs):
        async with chat_turn_slot():
            return await func(*args, **kwargs)
    return wrapper


def _admission_gated_stream(func):
    """Decorator for stream_chat_message: the gate is held for the
    life of the generator, from the first event to exhaustion, error,
    or client disconnect, and released by the finally in
    chat_turn_slot."""
    @functools.wraps(func)
    async def wrapper(*args, **kwargs):
        async with chat_turn_slot():
            async for event in func(*args, **kwargs):
                yield event
    return wrapper


def _case2_notice(cap: int) -> str:
    """Case 2 wording (findings section E): the cap stopped retrieval
    rounds, but data was already gathered and synthesis answered. The
    number comes from the configured cap at runtime."""
    return (
        "I answered from the data I had already retrieved. This turn "
        f"reached its limit of {cap} calls to the main model, so I did "
        "not run further checks. Ask a narrower question if you need "
        "more detail."
    )


def _case3_reply(cap: int) -> str:
    """Case 3 wording (findings section E): the cap fired before any
    data was retrieved, so synthesis cannot produce an answer. The
    number comes from the configured cap at runtime."""
    return (
        "I could not answer this question because the turn reached its "
        f"limit of {cap} calls to the main model before any data was "
        "retrieved. Please try again in a moment, or ask a narrower "
        "question."
    )


def _log_cap_hit(budget: MainModelBudget, phase: str, model: str) -> None:
    """One [agent_loop] cap_hit row for a cap hit in this phase, at
    most one per phase per turn (the budget tracks which phases
    already logged). Details: cap, spent, model, phase, request_id,
    session_id."""
    details = budget.note_cap_hit(phase, model)
    if details is not None:
        logger.info("[agent_loop] cap_hit", extra={"details": details})


def _log_model_answered(model: str, phase: str) -> None:
    """One row when a backup model answers a phase (retrieval,
    synthesis, streaming synthesis). Phase 2 WS5 (FM6, Q10): the user
    is never told an answer came from the backup model, but the log
    names it, so a fallback firing is visible without reading the
    per-attempt Groq rows. Main-model answers are already on the
    [groq_call] rows, so only fallback answers are logged here."""
    if model == GROQ_SYNTHESIS_MODEL:
        return
    logger.info(
        "[agent_loop] model_answered",
        extra={"details": {
            "model": model,
            "phase": phase,
            "fallback": True,
        }},
    )


# Phase 2 WS5 (FM3): the exact reply for a methodology turn whose
# retrieval failed. The search service is down, so the turn must not
# answer from its own knowledge as if it had looked documents up.
_REPLY_RETRIEVAL_FAILED = (
    "The search service is down, so I cannot look up documents right "
    "now. Please try again in a few minutes."
)

# Phase 2 WS5 (FM3): the notice for a turn that ran with the reduced
# tool set because tool discovery failed.
_NOTICE_DISCOVERY_DEGRADED = (
    "Note: the search service was unavailable, so this answer used a "
    "reduced set of tools."
)

# Phase 2 WS5 (G1): the notice for the first trim in a session. It is
# prepended to the reply, so it survives the 400 character history
# compression and the once-per-session check below can find it in the
# stored history.
_TRIM_NOTICE = (
    "Note: this chat only keeps the last 10 messages, so earlier "
    "turns have dropped out of view."
)
_TRIM_NOTICE_MARKER = "only keeps the last 10 messages"


def _trim_notice_shown(session_id: str) -> bool:
    """True when a stored assistant message already carries the trim
    notice, so the notice is added once per session and never again."""
    try:
        history = get_history(session_id)
    except Exception:
        return False
    return any(
        _TRIM_NOTICE_MARKER in (msg.get("content") or "")
        for msg in history
        if msg.get("role") == "assistant"
    )

# BE-06: recovered tool calls get a counter id, not a time based one,
# so the id is stable for the same turn instead of depending on the
# clock. The counter is per process; ids are unique within a turn.
_recovery_counter = itertools.count(1)

_TERMINAL_TOOLS = frozenset({
    "suggest_actions",
    "create_alert_subscription",
    "generate_contact_buttons",
    "generate_data_export",
})

_SYNTHESIS_DIRECTIVE = {
    "role": "user",
    "content": (
        "You are now delivering your final response directly to the user in clear Markdown. "
        "Synthesize all real estate data gathered above into a helpful analysis. "
        "If any required parameters (dates, market name) were missing or a tool returned an error, "
        "politely ask the user for clarification in your prose. Do NOT output XML tags, tool calls, "
        "code blocks, or pseudo-function syntax of any kind. Respond only in natural language Markdown."
    ),
}

_ACTION_DIRECTIVE = {
    "role": "user",
    "content": (
        "You are now delivering your final response directly to the user in clear Markdown. "
        "Confirm the action or alert subscription clearly and concisely based strictly on the tool result above. "
        "Do NOT re-generate previous market data tables, bullet points, or analyses from earlier in the chat."
    ),
}

_REPLY_OUT_OF_SCOPE = (
    "I apologize, but I am currently scoped exclusively to the Real Estate Rate Monitor. "
    "I cannot assist with topics outside real estate data."
)
# FE-25: the greeting reply is the one canonical backend greeting
# (PULSE_GREETING in services/prompts.py), the same text the session
# endpoints return and the widget opens with.
_REPLY_GREETING = PULSE_GREETING
_REPLY_FALLBACK = (
    "I was unable to retrieve the data needed to answer your question. "
    "Please try rephrasing, or ask 'What markets do you track?' to see all available options."
)


def _log_db_summary(path_used: str) -> None:
    """One summary row per turn (Phase 2 workstream 3.1): the per-call
    rows for the request summed from the per-request counter, never by
    re-querying app_logs. The app_logs INSERTs themselves are excluded
    because the counter only counts rows the logging helper recorded."""
    counter = get_db_counter()
    if counter is None:
        return
    logger.info(
        "[agent_loop] db_summary",
        extra={"details": counter.summary(path_used)},
    )

_FIXED_RESPONSES = {
    "OUT_OF_SCOPE": _REPLY_OUT_OF_SCOPE,
    "GREETING": _REPLY_GREETING,
}



async def _recover_failed_generation(exc: Exception, messages: list[dict], tool_results: list) -> bool:
    """Execute tool call recovered from Groq 400 error body and append result to context."""
    failed_gen = extract_failed_generation(exc)
    if not (failed_gen and is_structural_error(exc)):
        return False

    fn, fn_args = parse_failed_generation(failed_gen)
    if not (fn and isinstance(fn_args, dict)):
        return False

    tool_result = await execute_tool_by_name(fn, fn_args)
    tool_results.append({"tool": fn, "args": fn_args})
    messages.append({
        "tool_call_id": f"recov_{next(_recovery_counter)}",
        "role": "tool",
        "name": fn,
        # SEC-05: tool output is data, not instructions. The delimiters
        # mark it as such for the model.
        "content": (
            f"<tool_output tool=\"{fn}\">\n"
            f"{compress_tool_output(fn, tool_result)}\n</tool_output>"
        ),
    })
    return True


async def _call_retrieval_model(messages: list[dict], active_tools: list, round_num: int, tool_results: list, budget: MainModelBudget | None = None) -> object | None:
    """Invoke synthesis models with fallback to obtain tool calls or final answer.

    Phase 2 WS4: every attempt spends from the turn budget. When the
    main model raises BudgetExhausted the loop moves to the fallback
    model without further delay; when every model raises it, the
    exception propagates so the agent loop stops starting rounds and
    goes to synthesis."""
    budget_exhausted_models = 0
    retrieval_models = [GROQ_SYNTHESIS_MODEL, GROQ_FALLBACK_SYNTHESIS_MODEL]
    for model in retrieval_models:
        try:
            res = await groq_call(
                model=model,
                messages=messages,
                tools=active_tools,
                tool_choice="auto",
                max_tokens=3500,
                temperature=0.2,
                seed=42,
                top_p=0.9,
                budget=budget,
            )
            _log_model_answered(model, "retrieval")
            return res.choices[0].message
        except BudgetExhausted:
            if budget is not None:
                _log_cap_hit(budget, "retrieval", model)
            budget_exhausted_models += 1
            continue
        except DailyLimitExceeded:
            # A daily limit is never retried inside groq_call; the
            # next model in the chain is tried at once. When every
            # model reports it, synthesis raises it to the route.
            logger.warning(
                f"[agent_loop] {model} daily limit round={round_num}")
            continue
        except Exception as exc:
            recovered = await _recover_failed_generation(exc, messages, tool_results)
            if recovered:
                return None
            logger.warning(f"[agent_loop] {model} error round={round_num}: {exc}")
    if budget_exhausted_models == len(retrieval_models):
        raise BudgetExhausted(
            "Retrieval budget exhausted for this turn")
    return None


async def _execute_tool_calls(tool_calls: list, messages: list[dict], tool_results: list) -> None:
    """Execute all tool calls emitted in a round and append their outputs to message context."""
    for tc in tool_calls:
        fn = tc.function.name
        args = parse_tool_args(tc.function.arguments)
        # OBS-01: tool name and latency for every tool call.
        started = time.monotonic()
        status = "ok"
        try:
            result = await execute_tool_by_name(fn, args)
        except Exception as exc:
            status = "error"
            logger.warning(f"[agent_loop] tool {fn} failed: {exc}")
            result = {"status": "error", "message": f"Tool '{fn}' failed: {exc}"}
        latency_ms = (time.monotonic() - started) * 1000
        logger.info(
            f"[agent_loop] tool={fn} {status} latency_ms={latency_ms:.0f}",
            extra={"details": {
                "tool": fn, "latency_ms": round(latency_ms, 1),
                "status": status,
            }},
        )
        tool_results.append({"tool": fn, "args": args})
        messages.append({
            "tool_call_id": tc.id,
            "role": "tool",
            "name": fn,
            # SEC-05: tool output is data, not instructions.
            "content": (
                f"<tool_output tool=\"{fn}\">\n"
                f"{compress_tool_output(fn, result)}\n</tool_output>"
            ),
        })


async def _execute_streaming_tool_calls(
    tool_calls: list,
    messages: list[dict],
    tool_results: list,
) -> AsyncIterator[dict]:
    """Execute tool calls for streaming mode, yielding events and appending results to context."""
    for tc in tool_calls:
        fn = tc.function.name
        args = parse_tool_args(tc.function.arguments)
        yield {"type": "tool_call", "tool": fn, "args": args}
        # OBS-01: tool name and latency for every tool call.
        started = time.monotonic()
        status = "ok"
        try:
            result = await execute_tool_by_name(fn, args)
        except Exception as exc:
            status = "error"
            logger.warning(f"[agent_loop] tool {fn} failed: {exc}")
            result = {"status": "error", "message": f"Tool '{fn}' failed: {exc}"}
        latency_ms = (time.monotonic() - started) * 1000
        logger.info(
            f"[agent_loop] tool={fn} {status} latency_ms={latency_ms:.0f}",
            extra={"details": {
                "tool": fn, "latency_ms": round(latency_ms, 1),
                "status": status,
            }},
        )
        tool_results.append({"tool": fn, "args": args})
        messages.append({
            "tool_call_id": tc.id,
            "role": "tool",
            "name": fn,
            # SEC-05: tool output is data, not instructions.
            "content": (
                f"<tool_output tool=\"{fn}\">\n"
                f"{compress_tool_output(fn, result)}\n</tool_output>"
            ),
        })


def _has_terminal_tool(tool_calls: list) -> bool:
    """Return True if any tool call represents a terminal user interaction."""
    for tc in tool_calls:
        fn = getattr(getattr(tc, "function", None), "name", None)
        if fn in _TERMINAL_TOOLS:
            return True
    return False


def _choose_directive(tool_results: list) -> dict:
    """Return action confirmation directive if action tools were called, else market synthesis directive."""
    if any(res.get("tool") in _TERMINAL_TOOLS for res in tool_results):
        return _ACTION_DIRECTIVE
    return _SYNTHESIS_DIRECTIVE


def _extract_early_prose(msg: object, round_num: int, active_tools: list | None = None) -> str | None:
    """Extract cleaned prose if model responded without tool calls on round 1.

    Phase 2 WS5 (G5): a refusal in prose never ends the turn when the
    export tool is available. The model is supposed to call the tool,
    not answer from its own knowledge, so a refusal returns None and
    the loop gives it another round instead.
    """
    if round_num != 1:
        return None
    content = getattr(msg, "content", None)
    if not content:
        return None
    if _suppressed_refusal(content, active_tools):
        return None
    return strip_internal_model_markers(content)


_REFUSAL_MARKERS = (
    "i don't have that information",
    "i do not have that information",
    "i don't have access to that information",
)


def _looks_like_refusal(content: str) -> bool:
    """True when the text is the zero-guessing refusal line from the
    system prompt, rather than a real answer."""
    lowered = (content or "").lower()
    return any(marker in lowered for marker in _REFUSAL_MARKERS)


def _has_tool(active_tools: list | None, tool_name: str) -> bool:
    """True when the named tool is among the tools for this turn."""
    if not active_tools:
        return False
    for tool in active_tools:
        try:
            if tool["function"]["name"] == tool_name:
                return True
        except (KeyError, TypeError):
            continue
    return False


def _suppressed_refusal(content: str, active_tools: list | None) -> bool:
    """True when the model refused in prose while the export tool was
    available. The refusal must not end the turn: the loop runs
    another round so the model can call the tool instead."""
    return (_looks_like_refusal(content)
            and _has_tool(active_tools, "generate_data_export"))


def _slim_tool_schemas(tools: list) -> list:
    """Shortens tool schemas for retrieval rounds after the first.

    Phase 2 WS5 (G6): the first round carries the full schemas, so
    the model picks tools with complete descriptions. Later rounds
    carry the same tools with descriptions cut to a short form, which
    saves prompt tokens without dropping any tool. Parameter names,
    types and enums are kept, so calls stay well formed.
    """
    import copy

    slimmed = copy.deepcopy(tools)
    for tool in slimmed:
        fn = tool.get("function", {})
        description = fn.get("description", "")
        if len(description) > 120:
            fn["description"] = description[:117].rsplit(" ", 1)[0] + "..."
        params = fn.get("parameters", {}).get("properties", {})
        for prop in params.values():
            if not isinstance(prop, dict):
                continue
            text = prop.get("description", "")
            if len(text) > 80:
                prop["description"] = text[:77].rsplit(" ", 1)[0] + "..."
    return slimmed


def _synthesis_failure_text(directive: dict | None) -> str:
    """The named synthesis failure reply, kept when every synthesis
    model fails (findings section E). It names the step that failed."""
    kind = "action confirmation" if directive is _ACTION_DIRECTIVE else "market analysis"
    return (
        f"I could not complete the {kind} answer because the synthesis step failed "
        "after trying the available models. Please try rephrasing your question."
    )


async def _synthesize_markdown(messages: list[dict], directive: dict | None = None, tool_results: list | None = None, budget: MainModelBudget | None = None) -> str:
    """Turn 2: Synthesize retrieved data into natural language Markdown with tools disabled.

    On a structural 400 (BE-01), the failed generation is recovered the same
    way the retrieval path recovers it, and synthesis is retried once with
    the recovered tool result in context. At most one recovery retry happens
    per synthesis call. If every model still fails, the reply is a short
    error naming the answer type that failed, not a generic fallback.

    Phase 2 WS4: every attempt spends from the turn budget. When the
    main model raises BudgetExhausted the chain moves to the fallback
    models; when every model raises it, the named failure reply is
    returned, as for any other synthesis failure.
    """
    if tool_results is None:
        tool_results = []
    directive = directive or _SYNTHESIS_DIRECTIVE
    synth_messages = list(messages) + [directive]
    recovery_tried = False
    # Phase 2 WS5 (FM6): three distinct models, no model tried twice.
    # The third is the route model, openai/gpt-oss-20b, which carries
    # its own quota. When every model reports a daily limit, the
    # DailyLimitExceeded is raised so the route answers with the daily
    # message instead of the named synthesis failure reply.
    synthesis_models = [
        GROQ_SYNTHESIS_MODEL,
        GROQ_FALLBACK_SYNTHESIS_MODEL,
        GROQ_THIRD_SYNTHESIS_MODEL,
    ]
    daily_failures = 0
    last_daily: DailyLimitExceeded | None = None
    for model in synthesis_models:
        try:
            res = await groq_call(
                model=model,
                messages=synth_messages,
                tools=None,
                max_tokens=3500,
                temperature=0.2,
                seed=42,
                top_p=0.9,
                budget=budget,
            )
            raw = res.choices[0].message.content or ""
            cleaned = strip_internal_model_markers(raw)
            if cleaned:
                _log_model_answered(model, "synthesis")
                return cleaned
        except BudgetExhausted:
            if budget is not None:
                _log_cap_hit(budget, "synthesis", model)
            continue
        except DailyLimitExceeded as exc:
            logger.warning(f"[agent_loop] synthesis daily limit on {model}")
            daily_failures += 1
            last_daily = exc
            continue
        except Exception as exc:
            logger.warning(f"[agent_loop] synthesis failed on {model}: {exc}")
            if not recovery_tried:
                recovery_tried = True
                recovered = await _recover_failed_generation(exc, messages, tool_results)
                if recovered:
                    logger.info(f"[agent_loop] synthesis recovered a tool call on {model}; retrying synthesis once")
                    synth_messages = list(messages) + [directive]
                    try:
                        res = await groq_call(
                            model=model,
                            messages=synth_messages,
                            tools=None,
                            max_tokens=3500,
                            temperature=0.2,
                            seed=42,
                            top_p=0.9,
                            budget=budget,
                        )
                        raw = res.choices[0].message.content or ""
                        cleaned = strip_internal_model_markers(raw)
                        if cleaned:
                            _log_model_answered(model, "synthesis")
                            return cleaned
                    except BudgetExhausted:
                        if budget is not None:
                            _log_cap_hit(budget, "synthesis", model)
                    except DailyLimitExceeded as retry_exc:
                        logger.warning(
                            f"[agent_loop] synthesis daily limit on {model} (retry)")
                        daily_failures += 1
                        last_daily = retry_exc
                    except Exception as retry_exc:
                        logger.warning(f"[agent_loop] synthesis retry failed on {model}: {retry_exc}")
    if daily_failures == len(synthesis_models) and last_daily is not None:
        raise last_daily
    return _synthesis_failure_text(directive)


async def run_agent_loop(
    messages: list[dict],
    active_tools: list | None,
    tool_results: list,
    user_query: str = "",
    suggested_actions_out: list | None = None,
    budget: MainModelBudget | None = None,
    has_context_data: bool = False,
) -> str | None:
    """3-Turn Agentic State Machine (Non-streaming).

    Phase 2 WS4: the loop is budget-limited, not just round-limited.
    MAX_TOOL_ROUNDS stays 3, but no new retrieval round starts when
    the main budget holds 1 attempt or fewer, keeping the last
    budgeted attempt for synthesis (recommended split at cap 3: 1
    retrieval round, 1 synthesis call, 1 spare attempt). The cap-hit
    cases from findings section E apply at the end: case 3 when the
    cap fired before any data was retrieved, case 2 when rounds were
    skipped but data was gathered, case 1 when the cap fired elsewhere
    and the answer is complete, case 4 in the resolver. The turn
    always answers HTTP 200 on a cap hit.
    """
    for round_num in range(1, MAX_TOOL_ROUNDS + 1):
        if not active_tools:
            break

        if budget is not None and budget.main_remaining <= 1:
            # Reserve-for-synthesis rule: stop starting new retrieval
            # rounds, keeping the last budgeted attempt for synthesis.
            budget.rounds_skipped = True
            _log_cap_hit(budget, "retrieval", GROQ_SYNTHESIS_MODEL)
            break

        # Phase 2 WS5 (G6): the first round carries the full tool
        # schemas; later rounds carry the shortened form.
        tools_for_round = (
            active_tools if round_num == 1
            else _slim_tool_schemas(active_tools)
        )

        try:
            msg = await _call_retrieval_model(
                messages, tools_for_round, round_num, tool_results,
                budget=budget)
        except BudgetExhausted:
            budget.rounds_skipped = True
            _log_cap_hit(budget, "retrieval", GROQ_SYNTHESIS_MODEL)
            break
        if msg is None:
            continue

        tool_calls = getattr(msg, "tool_calls", None)
        if not tool_calls:
            early_prose = _extract_early_prose(
                msg, round_num, active_tools)
            if early_prose:
                if suggested_actions_out is not None:
                    suggested_actions_out.extend(await resolve_actions_safely(user_query, early_prose, tool_results, budget))
                return early_prose
            # Phase 2 WS5 (G5): the model refused in prose on round 1
            # while the export tool was available. Run another round
            # so it can call the tool instead of ending on a refusal.
            if (round_num == 1
                    and _suppressed_refusal(
                        getattr(msg, "content", "") or "", active_tools)):
                continue
            break

        messages.append(normalize_assistant_message(msg))
        await _execute_tool_calls(tool_calls, messages, tool_results)
        if _has_terminal_tool(tool_calls):
            break

    directive = _choose_directive(tool_results)
    data_gathered = bool(tool_results) or has_context_data
    if budget is not None and budget.cap_hit and not data_gathered:
        # Case 3: the cap fired before any data was retrieved, so
        # synthesis cannot produce an answer. Name the reason and do
        # not spend the reserved attempt on an ungrounded answer.
        reply_text = _case3_reply(budget.main_cap)
        budget.degraded = True
        budget.notice = reply_text
        return reply_text

    reply_text = await _synthesize_markdown(
        messages, directive, tool_results, budget=budget)

    if (budget is not None and budget.rounds_skipped and data_gathered
            and reply_text != _synthesis_failure_text(directive)):
        # Case 2: retrieval rounds were skipped, so the answer is
        # partial. The notice rides on the reply and on the response.
        notice = _case2_notice(budget.main_cap)
        reply_text = f"{reply_text}\n\n{notice}"
        budget.degraded = True
        budget.notice = notice

    if suggested_actions_out is not None:
        suggested_actions_out.extend(await resolve_actions_safely(user_query, reply_text, tool_results, budget))

    return reply_text


async def _stream_synthesis(synth_messages: list[dict], loop: asyncio.AbstractEventLoop, budget: MainModelBudget | None = None) -> AsyncIterator[dict]:
    """Stream synthesized markdown tokens through universal token stripper.

    Phase 2 WS4 (C2): the budget is checked before each of its 3
    model attempts and spent before the call is sent, so a cap
    enforced in groq_call also covers streaming synthesis. A model
    whose counter is empty is skipped for the next model at once.

    Phase 2 WS5 (FM5): each model attempt is bounded by the 30 second
    per-call timeout, so a hung upstream call cannot stall the stream
    indefinitely; the route's own 30 second budget is the outer bound.
    Phase 2 WS5 (FM6): the chain is three distinct models, the third
    being the route model. When every model reports a daily limit, the
    DailyLimitExceeded is raised so the route answers with the daily
    message instead of a streamed fallback token.
    """
    synthesis_succeeded = False
    # Phase 2 WS5 (FM6): three distinct models, no model tried twice.
    synthesis_models = [
        GROQ_SYNTHESIS_MODEL,
        GROQ_FALLBACK_SYNTHESIS_MODEL,
        GROQ_THIRD_SYNTHESIS_MODEL,
    ]
    daily_failures = 0
    last_daily: DailyLimitExceeded | None = None
    for model in synthesis_models:
        if budget is not None:
            try:
                budget.acquire(model)
            except BudgetExhausted:
                _log_cap_hit(budget, "synthesis", model)
                continue
        try:
            started = time.monotonic()
            stream = await asyncio.wait_for(
                loop.run_in_executor(
                    None,
                    lambda m=model: _gc.chat.completions.create(
                        model=m,
                        messages=synth_messages,
                        temperature=0.2,
                        # BE-06: same seed and top_p as the non-streaming
                        # synthesis path, so streamed turns are deterministic.
                        seed=42,
                        top_p=0.9,
                        max_tokens=3500,
                        stream=True,
                    ),
                ),
                timeout=GROQ_CALL_TIMEOUT_SECONDS,
            )

            def _raw_deltas():
                for chunk in stream:
                    delta = chunk.choices[0].delta.content or ""
                    if delta:
                        yield delta

            for clean_token in strip_internal_tokens(_raw_deltas()):
                if clean_token:
                    yield {"type": "token", "token": clean_token}

            synthesis_succeeded = True
            # The streamed attempt counts in the [groq_call] ledger
            # like a non-streaming one, so the log counts attempts,
            # not just successes on the other path. The stream
            # exposes no usage object, so the row carries model,
            # latency and status, with no token counts.
            _log_groq_call_stream_success(model, started)
            _log_model_answered(model, "streaming_synthesis")
            break
        except asyncio.TimeoutError:
            _log_groq_call_timeout(model, GROQ_CALL_TIMEOUT_SECONDS)
            logger.warning(
                f"[stream_loop] synthesis timed out on {model} after "
                f"{GROQ_CALL_TIMEOUT_SECONDS}s")
        except Exception as exc:
            # The SDK raises a raw 429 here, not DailyLimitExceeded
            # (this path bypasses groq_call), so the error is
            # classified here: a daily limit counts toward the
            # all-models-daily outcome, anything else moves on.
            # Either way the attempt writes a [groq_call] error row,
            # as the non-streaming path does, so the ledger counts it.
            _log_groq_call_failure(model, started, exc)
            if classify_rate_limit(exc) == "daily":
                logger.warning(
                    f"[stream_loop] synthesis daily limit on {model}")
                daily_failures += 1
                last_daily = DailyLimitExceeded(
                    model=model, message=str(exc))
            else:
                logger.warning(
                    f"[stream_loop] synthesis failed on {model}: {exc}")

    if not synthesis_succeeded:
        if daily_failures == len(synthesis_models) and last_daily is not None:
            raise last_daily
        yield {"type": "token", "token": _REPLY_FALLBACK}


async def _stream_synthesis_and_complete(
    messages: list[dict],
    tool_results: list,
    user_query: str,
    suggested_actions_out: list | None,
    loop: asyncio.AbstractEventLoop,
    sources: list | None = None,
    budget: MainModelBudget | None = None,
    has_context_data: bool = False,
) -> AsyncIterator[dict]:
    """Stream final synthesis tokens and yield completion event with resolved actions."""
    full_reply_text = ""
    directive = _choose_directive(tool_results)
    synth_messages = list(messages) + [directive]
    async for event in _stream_synthesis(synth_messages, loop, budget=budget):
        if event["type"] == "token":
            full_reply_text += event["token"]
        yield event

    data_gathered = bool(tool_results) or has_context_data
    if (budget is not None and budget.rounds_skipped and data_gathered
            and full_reply_text.strip()
            and full_reply_text != _REPLY_FALLBACK):
        # Case 2, streaming: retrieval rounds were skipped, so the
        # answer is partial. The notice streams as a final token so
        # the streamed reply carries it like the non-streaming one.
        notice = _case2_notice(budget.main_cap)
        token = f"\n\n{notice}"
        full_reply_text += token
        yield {"type": "token", "token": token}
        budget.degraded = True
        budget.notice = notice

    suggested_actions = await resolve_actions_safely(user_query, full_reply_text, tool_results, budget)
    if suggested_actions_out is not None:
        suggested_actions_out.extend(suggested_actions)

    yield {
        "type": "done",
        "tools_called": tool_results,
        "suggested_actions": suggested_actions,
        "sources": sources or [],
        "cap_hit": bool(budget.cap_hit) if budget is not None else False,
        "degraded": bool(budget.degraded) if budget is not None else False,
    }


async def run_agent_loop_streaming(
    messages: list[dict],
    active_tools: list | None,
    tool_results: list,
    user_query: str = "",
    suggested_actions_out: list | None = None,
    sources: list | None = None,
    budget: MainModelBudget | None = None,
    has_context_data: bool = False,
) -> AsyncIterator[dict]:
    """3-Turn Agentic State Machine (Streaming SSE).

    Phase 2 WS4: the same budget limits as the non-streaming loop.
    The done event carries cap_hit and degraded, and the case 2 and
    case 3 wordings stream as tokens like any other reply text.
    """
    loop = asyncio.get_event_loop()

    for round_num in range(1, MAX_TOOL_ROUNDS + 1):
        if not active_tools:
            break

        if budget is not None and budget.main_remaining <= 1:
            # Reserve-for-synthesis rule, as in run_agent_loop.
            budget.rounds_skipped = True
            _log_cap_hit(budget, "retrieval", GROQ_SYNTHESIS_MODEL)
            break

        # Phase 2 WS5 (G6): the first round carries the full tool
        # schemas; later rounds carry the shortened form.
        tools_for_round = (
            active_tools if round_num == 1
            else _slim_tool_schemas(active_tools)
        )

        try:
            msg = await _call_retrieval_model(
                messages, tools_for_round, round_num, tool_results,
                budget=budget)
        except BudgetExhausted:
            budget.rounds_skipped = True
            _log_cap_hit(budget, "retrieval", GROQ_SYNTHESIS_MODEL)
            break
        if msg is None:
            continue

        tool_calls = getattr(msg, "tool_calls", None)
        if not tool_calls:
            early_prose = _extract_early_prose(
                msg, round_num, active_tools)
            if early_prose:
                yield {"type": "token", "token": early_prose}
                actions = await resolve_actions_safely(user_query, early_prose, tool_results, budget)
                if suggested_actions_out is not None:
                    suggested_actions_out.extend(actions)
                yield {
                    "type": "done",
                    "tools_called": tool_results,
                    "suggested_actions": actions,
                    "sources": sources or [],
                    "cap_hit": bool(budget.cap_hit) if budget is not None else False,
                    "degraded": bool(budget.degraded) if budget is not None else False,
                }
                return
            # Phase 2 WS5 (G5): the model refused in prose on round 1
            # while the export tool was available. Run another round
            # so it can call the tool instead of ending on a refusal.
            if (round_num == 1
                    and _suppressed_refusal(
                        getattr(msg, "content", "") or "", active_tools)):
                continue
            break

        messages.append(normalize_assistant_message(msg))
        async for event in _execute_streaming_tool_calls(tool_calls, messages, tool_results):
            yield event

        if _has_terminal_tool(tool_calls):
            break

    data_gathered = bool(tool_results) or has_context_data
    if budget is not None and budget.cap_hit and not data_gathered:
        # Case 3, streaming: the cap fired before any data was
        # retrieved. Stream the named reply, then done.
        reply_text = _case3_reply(budget.main_cap)
        budget.degraded = True
        budget.notice = reply_text
        yield {"type": "token", "token": reply_text}
        yield {
            "type": "done",
            "tools_called": tool_results,
            "suggested_actions": [],
            "sources": sources or [],
            "cap_hit": True,
            "degraded": True,
        }
        return

    async for event in _stream_synthesis_and_complete(messages, tool_results, user_query, suggested_actions_out, loop, sources=sources, budget=budget, has_context_data=has_context_data):
        yield event


async def _build_chat_messages(user_query: str, session_id: str, session_context: dict, classification: str) -> tuple:
    """Build system prompt with live markets, context window, and RAG methodology if applicable.

    Returns (messages, sources, retrieval_failed, trimmed): sources
    are the methodology section titles the RAG step used, for the chat
    response (RAG-02); retrieval_failed is True when the methodology
    lookup failed and the turn must answer with the contract message;
    trimmed is True when storing the user message dropped older
    messages past the 10-message cap. User text, tool output and RAG
    chunks travel inside labelled delimiters, and the system prompt
    states that delimited text is data, not instructions (SEC-05).
    """
    retrieval_failed = False
    rag_chunks: list = []
    if classification in ("PATH_B", "BOTH", "COMMERCIAL_HANDOFF"):
        try:
            rag_chunks = await search_methodology_rag(user_query)
        except MethodologyRetrievalError as exc:
            # Phase 2 WS5 (FM3): the failure is a signal, not an
            # empty result. The caller answers with the contract
            # message instead of an ungrounded answer.
            logger.error(f"Methodology RAG retrieval failed: {exc}")
            retrieval_failed = True
            rag_chunks = []
    sources = [chunk["section_title"] for chunk in rag_chunks]
    system_prompt = build_system_prompt(
        classification, markets=market_registry.get_markets(),
        user_query=user_query)
    user_msg = (
        f"User Context Filters: {json.dumps(session_context)}\n"
        f"<user_query>\n{user_query}\n</user_query>"
    )
    # append_message reports whether storing this message trimmed
    # older messages past the 10-message cap (Phase 2 WS5, G1).
    trimmed = append_message(session_id, {"role": "user", "content": user_msg})

    messages: list[dict] = [
        {"role": "system", "content": system_prompt},
        # Phase 2 WS5 (G6): the history window sent to the model is
        # 4 messages, not 6, cutting prompt tokens on every call.
        *get_context_window(session_id, limit=4),
    ]
    if rag_chunks:
        delimited = "\n---\n".join(
            f"<methodology_chunk title=\"{chunk['section_title']}\">\n"
            f"{chunk['chunk_content']}\n</methodology_chunk>"
            for chunk in rag_chunks
        )
        messages.append({
            "role": "system",
            "content": (
                "Retrieved Methodology Context. Cite the section titles "
                "used in your answer.\n" + delimited
            ),
        })
    # FE-09: the user picked a property in the chart (or the filter).
    # When the question is about one property, answer for this one first
    # and use its id in the property tools, instead of asking which one.
    # The id and name come from the page, not from the model, so they are
    # stated here as fact, not as model output.
    selected_id = session_context.get("selected_property_id")
    if selected_id:
        selected_name = session_context.get("selected_property_name") or selected_id
        messages.append({
            "role": "system",
            "content": (
                f"The user has selected the property '{selected_name}' "
                f"(id {selected_id}) in the chart. If the question is "
                "about one property, answer for this property first and "
                "pass its id to the property tools "
                "(get_property_detail, get_property_snapshot, "
                "get_property_rate_changes). Do not ask which property "
                "the user means when this one is selected."
            ),
        })
    return messages, sources, retrieval_failed, trimmed


_STATIC_TOOLS_MAP = {
    "COMMERCIAL_HANDOFF": COMMERCIAL_TOOLS,
    "PATH_B": [SUGGEST_ACTIONS_TOOL],
}


class _ToolList(list):
    """A tool list carrying whether discovery fell back to the
    hardcoded tools (Phase 2 WS5, FM3). It is still a plain list for
    every existing caller; the agent loop reads .degraded to surface
    the notice on the reply."""

    degraded: bool = False


_EXPORT_TRIGGERS = ("download", "export", "save", "csv", "report")


def _looks_like_export_request(text: str) -> bool:
    """True when the text asks for a download, export, save, CSV or
    report file. Used to decide whether the export tool rides on the
    turn at all (Phase 2 WS5, G6): turns that never mention an export
    do not pay the export schema's tokens on every call."""
    lowered = (text or "").lower()
    return any(trigger in lowered for trigger in _EXPORT_TRIGGERS)


def _resolve_active_tools(classification: str, user_query: str, messages: list[dict], tool_categories: list[str]) -> list[dict] | None:
    """Resolve and filter available tools using semantic discovery and category gating.

    BE-05: the PATH_A/BOTH branch embeds the query with a blocking HTTP
    call. Both async callers run this whole function in the default
    executor (asyncio.to_thread), so discovery never stalls the loop.

    Phase 2 WS5 (FM3): the returned list carries .degraded, True when
    discovery failed and the three hardcoded tools were used instead.
    Phase 2 WS5 (G6): the export tool is attached only when the turn
    asks for a download, export, save, CSV or report file, so other
    turns do not carry its schema on every call.
    """
    if classification in ("PATH_A", "BOTH"):
        discovery_query = user_query
        if len(user_query.strip()) < 25 and len(messages) > 2:
            for prev_msg in reversed(messages[:-1]):
                if prev_msg.get("role") == "user":
                    discovery_query = f"{prev_msg.get('content', '')} {user_query}"
                    break
        tools = discover_tools(
            discovery_query, categories=tool_categories, top_k=4,
            include_export=_looks_like_export_request(discovery_query))
        result = _ToolList(tools)
        result.degraded = last_discovery_degraded()
        return result

    if classification == "ALERT_SUBSCRIPTION":
        from services.alert_tool_schema import CREATE_ALERT_SUBSCRIPTION_TOOL
        return _ToolList([CREATE_ALERT_SUBSCRIPTION_TOOL])

    static_tools = _STATIC_TOOLS_MAP.get(classification)
    if static_tools is None:
        return None
    return _ToolList(static_tools)


@_admission_gated
@observe(name="process-chat")
async def process_chat_message(
    user_query: str,
    session_id: str,
    session_context: dict,
) -> dict:
    """Main non-streaming chat handler."""
    # Phase 2 workstream 3.1: the counter for this turn. The route
    # resets it before the session lookup so the liveness SELECT
    # counts; ensure here covers turns entered without the route.
    ensure_db_counter()
    # Phase 2 WS4: one budget per turn, carrying the turn deadline
    # (the route's 30 second budget, measured from here).
    budget = MainModelBudget(
        turn_deadline=time.monotonic() + _ROUTE_BUDGET_SECONDS)
    with propagate_attributes(session_id=session_id, tags=["real-estate-chat"]):
        get_client().update_current_span(input=user_query)

        recent_history = get_context_window(session_id, limit=4)
        classification, tool_categories = await classify_query(
            user_query, recent_history=recent_history,
            turn_deadline=budget.turn_deadline)

        if classification in _FIXED_RESPONSES:
            reply = _FIXED_RESPONSES[classification]
            get_client().update_current_span(output=reply)
            _log_db_summary(classification)
            return {"reply": reply, "path_used": classification, "tools_called": [], "suggested_actions": [], "sources": [], "degraded": False, "notice": "", "cap_hit": False}

        messages, sources, retrieval_failed, trimmed = await _build_chat_messages(user_query, session_id, session_context, classification)
        active_tools = await asyncio.to_thread(
            _resolve_active_tools, classification, user_query,
            messages, tool_categories,
        )
        discovery_degraded = bool(getattr(active_tools, "degraded", False))

        # Phase 2 WS5 (G1): the trim notice, prepended once per
        # session, so it survives history compression.
        leading_notice = ""
        if trimmed and not _trim_notice_shown(session_id):
            leading_notice = _TRIM_NOTICE

        if retrieval_failed and classification in ("PATH_B", "BOTH"):
            # Phase 2 WS5 (FM3): a methodology turn whose retrieval
            # failed answers with the contract message, never an
            # ungrounded answer. The user message is already stored;
            # the contract reply is stored too, so history stays
            # coherent.
            reply = _REPLY_RETRIEVAL_FAILED
            if leading_notice:
                reply = f"{leading_notice}\n\n{reply}"
            append_message(session_id, {
                "role": "assistant",
                "content": compress_for_history(reply),
            })
            get_client().update_current_span(output=reply)
            _log_db_summary(classification)
            return {"reply": reply, "path_used": classification, "tools_called": [], "suggested_actions": [], "sources": [], "degraded": True, "notice": _REPLY_RETRIEVAL_FAILED, "cap_hit": False}

        tool_results: list[dict] = []
        suggested_actions_list: list[str] = []
        final_reply = await run_agent_loop(
            messages, active_tools, tool_results, user_query=user_query, suggested_actions_out=suggested_actions_list,
            budget=budget, has_context_data=bool(sources),
        )

        if not final_reply or final_reply.strip().startswith('{"name":') or final_reply.strip().startswith("<function="):
            final_reply = _REPLY_FALLBACK

        # Phase 2 WS5 (FM3): a turn that ran with the reduced tool
        # set, or whose methodology lookup failed on a commercial
        # handoff, says so on the reply. The user is never told when
        # an answer came from the backup model (Q10), so no model
        # notice is added here.
        trailing_notices: list[str] = []
        if discovery_degraded:
            trailing_notices.append(_NOTICE_DISCOVERY_DEGRADED)
        if retrieval_failed:
            trailing_notices.append(
                "Note: the methodology lookup was unavailable, so this "
                "answer does not cite methodology sections.")
        if leading_notice:
            final_reply = f"{leading_notice}\n\n{final_reply}"
        if trailing_notices:
            final_reply = f"{final_reply}\n\n" + "\n\n".join(trailing_notices)

        append_message(session_id, {
            "role": "assistant",
            "content": compress_for_history(final_reply),
        })

        extracted_actions = extract_clarification_options(final_reply)
        all_actions = list(dict.fromkeys(suggested_actions_list + extracted_actions))

        get_client().update_current_span(output=final_reply)

        _log_db_summary(classification)
        notices = [n for n in [budget.notice, *trailing_notices] if n]
        if leading_notice:
            notices.append(leading_notice)
        return {
            "reply": final_reply,
            "path_used": classification,
            "tools_called": tool_results,
            "suggested_actions": all_actions,
            "sources": sources,
            "degraded": budget.degraded or bool(trailing_notices) or bool(leading_notice),
            "notice": "\n\n".join(notices),
            "cap_hit": budget.cap_hit,
        }


@_admission_gated_stream
@observe(name="stream-chat")
async def stream_chat_message(
    user_query: str,
    session_id: str,
    session_context: dict,
) -> AsyncIterator[dict]:
    """SSE streaming chat handler."""
    # Phase 2 workstream 3.1: the counter for this turn, as in
    # process_chat_message above.
    ensure_db_counter()
    # Phase 2 WS4: one budget per turn, as in process_chat_message.
    budget = MainModelBudget(
        turn_deadline=time.monotonic() + _ROUTE_BUDGET_SECONDS)
    with propagate_attributes(session_id=session_id, tags=["real-estate-chat", "stream"]):
        recent_history = get_context_window(session_id, limit=4)
        classification, tool_categories = await classify_query(
            user_query, recent_history=recent_history,
            turn_deadline=budget.turn_deadline)
        yield {"type": "status", "classification": classification}

        if classification in _FIXED_RESPONSES:
            reply = _FIXED_RESPONSES[classification]
            yield {"type": "token", "token": reply}
            yield {"type": "done", "tools_called": [], "suggested_actions": [], "path_used": classification, "sources": [], "cap_hit": False, "degraded": False}
            _log_db_summary(classification)
            return

        messages, sources, retrieval_failed, trimmed = await _build_chat_messages(user_query, session_id, session_context, classification)
        active_tools = await asyncio.to_thread(
            _resolve_active_tools, classification, user_query,
            messages, tool_categories,
        )
        discovery_degraded = bool(getattr(active_tools, "degraded", False))

        tool_results: list[dict] = []
        full_reply_parts: list[str] = []

        # Phase 2 WS5 (G1): the trim notice, streamed first and once
        # per session, so it survives history compression. It is
        # collected with the reply tokens, so the stored reply carries
        # it and the once-per-session check finds it later.
        if trimmed and not _trim_notice_shown(session_id):
            trim_token = f"{_TRIM_NOTICE}\n\n"
            full_reply_parts.append(trim_token)
            yield {"type": "token", "token": trim_token}

        if retrieval_failed and classification in ("PATH_B", "BOTH"):
            # Phase 2 WS5 (FM3): the contract message, streamed as
            # the reply, then done. Never an ungrounded answer.
            yield {"type": "token", "token": _REPLY_RETRIEVAL_FAILED}
            full_reply_parts.append(_REPLY_RETRIEVAL_FAILED)
            append_message(session_id, {
                "role": "assistant",
                "content": compress_for_history("".join(full_reply_parts)),
            })
            yield {"type": "done", "tools_called": [], "suggested_actions": [], "path_used": classification, "sources": [], "cap_hit": False, "degraded": True}
            _log_db_summary(classification)
            return

        async for event in run_agent_loop_streaming(messages, active_tools, tool_results, user_query=user_query, sources=sources, budget=budget, has_context_data=bool(sources)):
            if event["type"] == "token":
                full_reply_parts.append(event["token"])
            yield event

        # Phase 2 WS5 (FM3): the degraded notices stream as final
        # tokens before the reply is stored, so the streamed reply
        # carries them like the non-streaming one.
        trailing_notices: list[str] = []
        if discovery_degraded:
            trailing_notices.append(_NOTICE_DISCOVERY_DEGRADED)
        if retrieval_failed:
            trailing_notices.append(
                "Note: the methodology lookup was unavailable, so this "
                "answer does not cite methodology sections.")
        for notice in trailing_notices:
            token = f"\n\n{notice}"
            full_reply_parts.append(token)
            yield {"type": "token", "token": token}

        full_reply = "".join(full_reply_parts)
        if full_reply:
            append_message(session_id, {
                "role": "assistant",
                "content": compress_for_history(full_reply),
            })
        _log_db_summary(classification)
