"""Admission control for the Amara RAG route (routes/v1/rag.py).

John's decision 29 Dec 2026: "Amara gets its own gate as well."
The Amara route is not gated by the chat gate in services/agent_loop
(Phase 2 WS6), which guards only process_chat_message and
stream_chat_message. Amara shares the same Groq 120b and 20b quotas
through a direct client, so a busy Amara turn would draw on the same
daily quotas with no logging. This module is the Amara gate: a
separate semaphore, independent of the chat semaphore, with the same
shape and the same user-facing wording.

The free tier cannot run concurrent turns: the same first-call burst
that breaches the 8,000 TPM limit for chat applies here, since the
models and quotas are shared. So a semaphore of 1 guards the Amara
entry point, and an excess turn is answered immediately with 429 and
a try-again message instead of burning quota for 30 seconds and then
504. That is queueing, not concurrency: the client retries.

How N is computed: N is the seconds left of the running turn's 30
second route budget, rounded up, clamped to 1..30. The running turn
is cut off by that budget, so a slot frees no later than N seconds
from now. N is therefore an honest upper bound on the wait, not a
prediction of when the running turn finishes. When no running turn
is tracked, which should not happen on a rejection, N falls back to
RAG_ADMISSION_RETRY_AFTER_SECONDS (default 30).

The semaphore is created lazily per event loop, because the test
suite runs each test under asyncio.run with a fresh loop. In
production there is one loop, so the semaphore is created once.

The 429 wording is the same literal as the chat gate, defined here
rather than imported from agent_loop, so this module stays decoupled
from the chat orchestration imports. If the wording ever changes,
change it in both places and in both test files.
"""

from __future__ import annotations

import asyncio
import contextlib
import math
import time

from config import (
    RAG_ADMISSION_RETRY_AFTER_SECONDS,
    RAG_MAX_CONCURRENT_TURNS,
)
from services.observability import (
    get_request_id,
    get_session_id,
    setup_logger,
)

logger = setup_logger(__name__)

# BE-02: a RAG turn is capped at 30 seconds end to end, mirroring
# _RAG_TIMEOUT_SECONDS in routes/v1/rag.py.
_RAG_ROUTE_BUDGET_SECONDS = 30


class RagTurnBusy(Exception):
    """Raised when an Amara turn arrives while the admission semaphore
    is full. Carries the retry-after seconds for the 429 answer."""

    def __init__(self, retry_after_seconds: int):
        self.retry_after_seconds = retry_after_seconds
        super().__init__(rag_admission_message(retry_after_seconds))


def rag_admission_message(retry_after_seconds: int) -> str:
    """The exact 429 message for a rejected Amara turn, naming N seconds."""
    return (
        "At capacity. Please try again in "
        f"{retry_after_seconds} seconds."
    )


_rag_turn_semaphore: asyncio.Semaphore | None = None
_rag_turn_semaphore_loop: asyncio.AbstractEventLoop | None = None
# Start times (time.monotonic) of the turns currently holding a slot.
_rag_turn_started_at: list[float] = []


def _get_rag_turn_semaphore() -> asyncio.Semaphore:
    global _rag_turn_semaphore, _rag_turn_semaphore_loop
    loop = asyncio.get_running_loop()
    if (_rag_turn_semaphore is None
            or _rag_turn_semaphore_loop is not loop):
        _rag_turn_semaphore = asyncio.Semaphore(
            RAG_MAX_CONCURRENT_TURNS)
        _rag_turn_semaphore_loop = loop
        _rag_turn_started_at.clear()
    return _rag_turn_semaphore


def rag_admission_retry_after_seconds() -> int:
    """Seconds until a slot frees: the soonest remaining route budget
    across the running turns, rounded up, clamped to 1..30. Falls back
    to the configured default when no running turn is tracked."""
    if not _rag_turn_started_at:
        return RAG_ADMISSION_RETRY_AFTER_SECONDS
    now = time.monotonic()
    soonest = min(
        _RAG_ROUTE_BUDGET_SECONDS - (now - started)
        for started in _rag_turn_started_at)
    return max(1, min(_RAG_ROUTE_BUDGET_SECONDS, math.ceil(soonest)))


def rag_turn_busy() -> tuple[bool, int]:
    """Non-blocking admission probe for the route: (is_full, N).
    The route answers 429 eagerly from this, before doing any work,
    so a rejected turn is an HTTP 429 and not a stalled turn. This
    probe writes no log row; the rejection is logged exactly once by
    whichever path answers it (the route helper or the gate below)."""
    semaphore = _get_rag_turn_semaphore()
    if semaphore.locked():
        return True, rag_admission_retry_after_seconds()
    return False, RAG_ADMISSION_RETRY_AFTER_SECONDS


def log_rag_admission_rejection(retry_after_seconds: int) -> None:
    """One log row per rejected Amara turn, message [rag]
    admission_rejected, with request id, session id, the retry-after
    value, and the user-facing message, per the reporting contract
    (findings section H). The Amara route has no session id, so that
    field is empty; the request id is filled by the route. The final
    evaluation counts rejections from app_logs on this message."""
    logger.warning(
        "[rag] admission_rejected",
        extra={"details": {
            "failure_point": "admission_control",
            "cause": "turn_busy",
            "route": "rag_chat",
            "max_concurrent_turns": RAG_MAX_CONCURRENT_TURNS,
            "retry_after_seconds": retry_after_seconds,
            "request_id": get_request_id(),
            "session_id": get_session_id(),
            "user_message_sent": rag_admission_message(retry_after_seconds),
        }},
    )


@contextlib.asynccontextmanager
async def rag_turn_slot():
    """Holds one admission slot for an Amara turn. Raises RagTurnBusy
    immediately when no slot is free: never waits, never queues
    inside the route. The slot is released in the finally, so a turn
    that fails or times out cannot wedge the gate."""
    semaphore = _get_rag_turn_semaphore()
    if semaphore.locked():
        retry_after = rag_admission_retry_after_seconds()
        log_rag_admission_rejection(retry_after)
        raise RagTurnBusy(retry_after)
    await semaphore.acquire()
    started = time.monotonic()
    _rag_turn_started_at.append(started)
    try:
        yield
    finally:
        _rag_turn_started_at.remove(started)
        semaphore.release()
