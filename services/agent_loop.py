"""Agentic orchestration: multi-round tool execution, synthesis, and streaming."""

from __future__ import annotations

import asyncio
import itertools
import json
import time
from typing import AsyncIterator

from langfuse import get_client, observe, propagate_attributes

from services.groq_client import (
    GROQ_FALLBACK_ROUTE_MODEL,
    GROQ_FALLBACK_SYNTHESIS_MODEL,
    GROQ_ROUTE_MODEL,
    GROQ_SYNTHESIS_MODEL,
    BudgetExhausted,
    MainModelBudget,
    extract_failed_generation,
    groq_call,
    groq_client as _gc,
    is_structural_error,
)
from services.market_registry import market_registry
from services.observability import (
    ensure_db_counter,
    get_db_counter,
    setup_logger,
)
from services.prompts import PULSE_GREETING, build_system_prompt
from services.query_router import classify_query
from services.session import append_message, get_context_window
from services.stream_utils import (
    compress_for_history,
    extract_clarification_options,
    strip_internal_model_markers,
    strip_internal_tokens,
)
from services.supabase_service import search_methodology_rag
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
)

logger = setup_logger(__name__)

MAX_TOOL_ROUNDS = 3

# Phase 2 WS4: the route budget the turn deadline is measured against.
# Mirrors _CHAT_TIMEOUT_SECONDS in routes/v1/real_estate.py (30 s).
# The budget object carries this deadline so groq_call never starts a
# retry that cannot finish inside the turn.
_ROUTE_BUDGET_SECONDS = 30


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
            return res.choices[0].message
        except BudgetExhausted:
            if budget is not None:
                _log_cap_hit(budget, "retrieval", model)
            budget_exhausted_models += 1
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


def _extract_early_prose(msg: object, round_num: int) -> str | None:
    """Extract cleaned prose if model responded without tool calls on round 1."""
    if round_num != 1:
        return None
    content = getattr(msg, "content", None)
    if not content:
        return None
    return strip_internal_model_markers(content)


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
    for model in [GROQ_SYNTHESIS_MODEL, GROQ_FALLBACK_SYNTHESIS_MODEL, GROQ_FALLBACK_ROUTE_MODEL]:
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
                return cleaned
        except BudgetExhausted:
            if budget is not None:
                _log_cap_hit(budget, "synthesis", model)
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
                            return cleaned
                    except BudgetExhausted:
                        if budget is not None:
                            _log_cap_hit(budget, "synthesis", model)
                    except Exception as retry_exc:
                        logger.warning(f"[agent_loop] synthesis retry failed on {model}: {retry_exc}")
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

        try:
            msg = await _call_retrieval_model(
                messages, active_tools, round_num, tool_results,
                budget=budget)
        except BudgetExhausted:
            budget.rounds_skipped = True
            _log_cap_hit(budget, "retrieval", GROQ_SYNTHESIS_MODEL)
            break
        if msg is None:
            continue

        tool_calls = getattr(msg, "tool_calls", None)
        if not tool_calls:
            early_prose = _extract_early_prose(msg, round_num)
            if early_prose:
                if suggested_actions_out is not None:
                    suggested_actions_out.extend(await resolve_actions_safely(user_query, early_prose, tool_results, budget))
                return early_prose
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
    """
    synthesis_succeeded = False
    for model in [GROQ_SYNTHESIS_MODEL, GROQ_FALLBACK_SYNTHESIS_MODEL, GROQ_FALLBACK_ROUTE_MODEL]:
        if budget is not None:
            try:
                budget.acquire(model)
            except BudgetExhausted:
                _log_cap_hit(budget, "synthesis", model)
                continue
        try:
            stream = await loop.run_in_executor(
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
            break
        except Exception as exc:
            logger.warning(f"[stream_loop] synthesis failed on {model}: {exc}")

    if not synthesis_succeeded:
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

        try:
            msg = await _call_retrieval_model(
                messages, active_tools, round_num, tool_results,
                budget=budget)
        except BudgetExhausted:
            budget.rounds_skipped = True
            _log_cap_hit(budget, "retrieval", GROQ_SYNTHESIS_MODEL)
            break
        if msg is None:
            continue

        tool_calls = getattr(msg, "tool_calls", None)
        if not tool_calls:
            early_prose = _extract_early_prose(msg, round_num)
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

    Returns (messages, sources): sources are the methodology section
    titles the RAG step used, for the chat response (RAG-02). User text,
    tool output and RAG chunks travel inside labelled delimiters, and the
    system prompt states that delimited text is data, not instructions
    (SEC-05).
    """
    rag_chunks = await search_methodology_rag(user_query) if classification in ("PATH_B", "BOTH", "COMMERCIAL_HANDOFF") else []
    sources = [chunk["section_title"] for chunk in rag_chunks]
    system_prompt = build_system_prompt(classification, markets=market_registry.get_markets())
    user_msg = (
        f"User Context Filters: {json.dumps(session_context)}\n"
        f"<user_query>\n{user_query}\n</user_query>"
    )
    append_message(session_id, {"role": "user", "content": user_msg})

    messages: list[dict] = [
        {"role": "system", "content": system_prompt},
        *get_context_window(session_id),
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
    return messages, sources


_STATIC_TOOLS_MAP = {
    "COMMERCIAL_HANDOFF": COMMERCIAL_TOOLS,
    "PATH_B": [SUGGEST_ACTIONS_TOOL],
}


def _resolve_active_tools(classification: str, user_query: str, messages: list[dict], tool_categories: list[str]) -> list[dict] | None:
    """Resolve and filter available tools using semantic discovery and category gating.

    BE-05: the PATH_A/BOTH branch embeds the query with a blocking HTTP
    call. Both async callers run this whole function in the default
    executor (asyncio.to_thread), so discovery never stalls the loop.
    """
    if classification in ("PATH_A", "BOTH"):
        discovery_query = user_query
        if len(user_query.strip()) < 25 and len(messages) > 2:
            for prev_msg in reversed(messages[:-1]):
                if prev_msg.get("role") == "user":
                    discovery_query = f"{prev_msg.get('content', '')} {user_query}"
                    break
        return discover_tools(discovery_query, categories=tool_categories, top_k=4)

    if classification == "ALERT_SUBSCRIPTION":
        from services.alert_tool_schema import CREATE_ALERT_SUBSCRIPTION_TOOL
        return [CREATE_ALERT_SUBSCRIPTION_TOOL]

    return _STATIC_TOOLS_MAP.get(classification)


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
        classification, tool_categories = await classify_query(user_query, recent_history=recent_history)

        if classification in _FIXED_RESPONSES:
            reply = _FIXED_RESPONSES[classification]
            get_client().update_current_span(output=reply)
            _log_db_summary(classification)
            return {"reply": reply, "path_used": classification, "tools_called": [], "suggested_actions": [], "sources": [], "degraded": False, "notice": "", "cap_hit": False}

        messages, sources = await _build_chat_messages(user_query, session_id, session_context, classification)
        active_tools = await asyncio.to_thread(
            _resolve_active_tools, classification, user_query,
            messages, tool_categories,
        )

        tool_results: list[dict] = []
        suggested_actions_list: list[str] = []
        final_reply = await run_agent_loop(
            messages, active_tools, tool_results, user_query=user_query, suggested_actions_out=suggested_actions_list,
            budget=budget, has_context_data=bool(sources),
        )

        if not final_reply or final_reply.strip().startswith('{"name":') or final_reply.strip().startswith("<function="):
            final_reply = _REPLY_FALLBACK

        append_message(session_id, {
            "role": "assistant",
            "content": compress_for_history(final_reply),
        })

        extracted_actions = extract_clarification_options(final_reply)
        all_actions = list(dict.fromkeys(suggested_actions_list + extracted_actions))

        get_client().update_current_span(output=final_reply)

        _log_db_summary(classification)
        return {
            "reply": final_reply,
            "path_used": classification,
            "tools_called": tool_results,
            "suggested_actions": all_actions,
            "sources": sources,
            "degraded": budget.degraded,
            "notice": budget.notice,
            "cap_hit": budget.cap_hit,
        }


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
        classification, tool_categories = await classify_query(user_query, recent_history=recent_history)
        yield {"type": "status", "classification": classification}

        if classification in _FIXED_RESPONSES:
            reply = _FIXED_RESPONSES[classification]
            yield {"type": "token", "token": reply}
            yield {"type": "done", "tools_called": [], "suggested_actions": [], "path_used": classification, "sources": [], "cap_hit": False, "degraded": False}
            _log_db_summary(classification)
            return

        messages, sources = await _build_chat_messages(user_query, session_id, session_context, classification)
        active_tools = await asyncio.to_thread(
            _resolve_active_tools, classification, user_query,
            messages, tool_categories,
        )

        tool_results: list[dict] = []
        full_reply_parts: list[str] = []

        async for event in run_agent_loop_streaming(messages, active_tools, tool_results, user_query=user_query, sources=sources, budget=budget, has_context_data=bool(sources)):
            if event["type"] == "token":
                full_reply_parts.append(event["token"])
            yield event

        full_reply = "".join(full_reply_parts)
        if full_reply:
            append_message(session_id, {
                "role": "assistant",
                "content": compress_for_history(full_reply),
            })
        _log_db_summary(classification)
