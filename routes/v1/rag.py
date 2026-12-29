"""
RAG Chat, v1 API routes.

Endpoints:
  POST /api/v1/rag/chat: Amara Home & Kitchen customer support RAG chat
  POST /api/v1/rag/refresh: Reload the knowledge base embeddings without a restart

Embedding model (Phase 7): bge-base-768-v1 (BGE), 768 dims, the single
model for every caller in this backend. Amara embeds its KB docs with
input_type "document" and user questions with input_type "query", using
the Amara normalize flag from config.
"""
import asyncio
import os
from typing import Optional

from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse
from groq import Groq
from pydantic import BaseModel, Field

import config
from services.embedding_service import embed_texts
from services.groq_client import groq_call_sync
from services.observability import setup_logger
from services.rag_admission import (
    RagTurnBusy,
    log_rag_admission_rejection,
    rag_admission_message,
    rag_turn_busy,
    rag_turn_slot,
)
from services.rate_limiter import get_client_ip, limiter
from kb_docs import KB_DOCS

# Phase 2 workstream 3.2: the Amara route logs through setup_logger,
# like every other service, so its records reach app_logs instead of
# stopping at stderr.
logger = setup_logger(__name__)

# BE-02: a RAG turn is capped at 30 seconds end to end. A timeout
# answers 504, so a hung upstream cannot hold the worker.
_RAG_TIMEOUT_SECONDS = 30

# Phase 7, RAG-01: a retrieved doc must score at least this similar to
# the question, or the turn answers that no matching doc was found.
_SIMILARITY_THRESHOLD = 0.5

# Phase 7, RAG-05: Amara model names, decided 24 Dec 2026.
_AMARA_PRIMARY_MODEL = "openai/gpt-oss-120b"
_AMARA_FALLBACK_MODEL = "openai/gpt-oss-20b"

_NO_MATCH_REPLY = (
    "I could not find a matching document in the Amara knowledge base "
    "for that question. Please rephrase it, or ask about delivery, "
    "returns, refunds, tracking, payment, warranty, or store policies."
)

router = APIRouter(
    prefix="/api/v1/rag",
    tags=["RAG Chat v1"],
)

_kb_embeddings = None
_groq_client = None


def _get_kb_embeddings():
    """Lazily embeds the local knowledge base through the remote inference API."""
    global _kb_embeddings
    if _kb_embeddings is None:
        _kb_embeddings = embed_texts(
            [doc["text"] for doc in KB_DOCS],
            normalize_embeddings=config.AMARA_EMBEDDING_NORMALIZE,
            input_type="document",
        )
    return _kb_embeddings


def _reload_kb_embeddings():
    """Reloads the knowledge base embeddings, used by the refresh endpoint."""
    global _kb_embeddings
    _kb_embeddings = None
    return _get_kb_embeddings()


def _get_groq():
    """Lazily initializes the Groq client instance."""
    global _groq_client
    if _groq_client is None:
        _groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY", ""))
    return _groq_client


SYSTEM_PROMPT = """You are the customer support assistant for Amara Home & Kitchen, an online kitchenware and home-goods retailer.
Answer ONLY using the information provided below. Keep answers short, 2-4 sentences.
If the answer isn't in the information provided, say you'll connect them with a human team member rather than guessing.
Never invent policies, prices, or timelines that aren't in the information.

INFORMATION:
{context}
"""


class RagChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)


class RagChatResponse(BaseModel):
    answer: str
    sources: list = []


def _retrieve(question: str, top_k: int = 3) -> list:
    """Retrieves the top k knowledge base chunks scoring at least 0.5 similar.

    Returns a list of dicts with title, text and similarity. Below the
    threshold the list is empty, so the turn answers that no matching
    doc was found instead of answering from the least bad docs.
    """
    kb = _get_kb_embeddings()
    q_emb = embed_texts(
        [question],
        normalize_embeddings=config.AMARA_EMBEDDING_NORMALIZE,
        input_type="query",
    )[0]
    sims = kb @ q_emb
    # BE-06: stable descending sort; ties keep doc index order, so the
    # same question returns the same ranking every time.
    top_idx = (-sims).argsort(kind="stable")[:top_k]
    results = []
    for i in top_idx:
        similarity = float(sims[i])
        if similarity < _SIMILARITY_THRESHOLD:
            continue
        results.append({
            "title": KB_DOCS[i].get("id", f"doc {i}"),
            "text": KB_DOCS[i]["text"],
            "similarity": similarity,
        })
    return results


def _ask_groq(question: str, context: str, model: str = _AMARA_PRIMARY_MODEL) -> str:
    """Invokes Groq chat completion with the provided context and system prompt.

    Phase 2 workstream 3.2: the call goes through groq_call_sync, the
    synchronous form of the groq_call wrapper, so the Amara model,
    latency, token usage and remaining quota land in app_logs as a
    [groq_call] row. The client still comes from _get_groq, so the
    route keeps its lazy client and its primary to fallback sequence
    in _run_rag is unchanged.
    """
    resp = groq_call_sync(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT.format(
                context=context)},
            {"role": "user", "content": question},
        ],
        client=_get_groq(),
        temperature=0.2,
        # BE-06: same seed and top_p as the real-estate synthesis path.
        seed=42,
        top_p=0.9,
        max_tokens=300,
    )
    return resp.choices[0].message.content


class _EmbeddingUnavailable(Exception):
    """Raised when the embedding service fails, so the route answers 503."""


class _UpstreamUnavailable(Exception):
    """Raised when both Groq models fail, so the route answers 503."""


def _run_rag(question: str) -> tuple:
    """Blocking RAG work: retrieve context, ask Groq with one fallback.

    Runs in a worker thread under the 30 second route timeout (BE-02).
    Returns (answer, sources): the titles of the docs the answer used.
    A question with no doc above the similarity threshold answers with
    the no-match reply and no Groq call.
    """
    try:
        retrieved = _retrieve(question)
    except Exception as exc:
        logger.error(f"Embedding service failed for RAG chat: {exc}")
        raise _EmbeddingUnavailable() from exc
    if not retrieved:
        return _NO_MATCH_REPLY, []
    sources = [item["title"] for item in retrieved]
    context = "\n".join(item["text"] for item in retrieved)
    try:
        return _ask_groq(question, context, model=_AMARA_PRIMARY_MODEL), sources
    except Exception as primary_err:
        logger.warning(
            f"Primary model failed for RAG chat: {primary_err}. Falling back.")
        try:
            return _ask_groq(question, context, model=_AMARA_FALLBACK_MODEL), sources
        except Exception as fallback_err:
            logger.error(f"Fallback model also failed: {fallback_err}")
            raise _UpstreamUnavailable() from fallback_err


def _rag_busy_response(retry_after_seconds: int) -> JSONResponse:
    """The 429 answer for an Amara turn that arrives while another
    turn holds the admission slot. Answered immediately, with a
    Retry-After header carrying the same N seconds as the message.
    Writes no log row: the caller logs, or the gate already did."""
    return JSONResponse(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        headers={"Retry-After": str(retry_after_seconds)},
        content={"error": {
            "code": "RAG_BUSY",
            "message": rag_admission_message(retry_after_seconds),
            "retryable": True,
        }},
    )


def _rag_admission_rejection_response(
        retry_after_seconds: int) -> JSONResponse:
    """The 429 answer from the probe path. Logs exactly one [rag]
    admission_rejected row; the gate logs its own row only when it
    raises, so a turn answered here is never logged twice."""
    log_rag_admission_rejection(retry_after_seconds)
    return _rag_busy_response(retry_after_seconds)


@router.post(
    "/chat",
    response_model=RagChatResponse,
    responses={
        429: {"description": "Rate limit exceeded"},
        503: {"description": "AI service unavailable"},
        504: {"description": "AI service timed out"},
        500: {"description": "Unexpected server error"},
    },
    summary="Customer support RAG chat (Amara Home & Kitchen)",
)
async def rag_chat(req: RagChatRequest, request: Request):
    """Answers customer queries based on the Amara Home & Kitchen knowledge base."""
    # Amara gate (John's decision 29 Dec 2026: "Amara gets its own
    # gate as well"): the probe runs first, so a rejected turn does
    # no work and does not consume the per-IP rate limit. The slot
    # below guards the race between the probe and the work.
    busy, retry_after = rag_turn_busy()
    if busy:
        return _rag_admission_rejection_response(retry_after)
    # Same rate limit check as the real estate chat routes (SEC-04). The
    # RAG route has no session id, so the caller IP is the key. A per key
    # daily cap that cannot be reset by rotating session ids waits for the
    # server issued session id in Phase 4 (SES-01).
    client_key = get_client_ip(request)
    try:
        limiter.check_rate_limit(client_key)
    except Exception as rate_exc:
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            content={"error": {"code": "RATE_LIMIT_EXCEEDED",
                               "message": str(getattr(rate_exc, "detail", "Too many requests. Please wait before trying again.")),
                               "retryable": True}},
        )
    try:
        async with rag_turn_slot():
            answer, sources = await asyncio.wait_for(
                asyncio.to_thread(_run_rag, req.question),
                timeout=_RAG_TIMEOUT_SECONDS,
            )
    except RagTurnBusy as exc:
        # Race between the probe and the slot: the gate already
        # logged its row, so answer 429 without logging again.
        return _rag_busy_response(exc.retry_after_seconds)
    except asyncio.TimeoutError:
        logger.warning(f"RAG chat timed out after {_RAG_TIMEOUT_SECONDS}s")
        return JSONResponse(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            content={"error": {"code": "UPSTREAM_TIMEOUT",
                               "message": "The AI service took too long to respond. Please try again in a moment.",
                               "retryable": True}},
        )
    except _EmbeddingUnavailable:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"error": {"code": "EMBEDDING_SERVICE_UNAVAILABLE",
                               "message": "The search service is temporarily unavailable.", "retryable": True}},
        )
    except _UpstreamUnavailable:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"error": {"code": "UPSTREAM_UNAVAILABLE",
                               "message": "The AI service is temporarily unavailable.", "retryable": True}},
        )
    return RagChatResponse(answer=answer, sources=sources)


@router.post(
    "/refresh",
    responses={
        503: {"description": "AI service unavailable"},
        500: {"description": "Unexpected server error"},
    },
    summary="Reload the Amara knowledge base embeddings without a restart",
)
async def rag_refresh():
    """Reloads the Amara KB embeddings so a KB edit appears without a restart."""
    try:
        embeddings = await asyncio.to_thread(_reload_kb_embeddings)
    except Exception as exc:
        logger.error(f"KB refresh failed: {exc}")
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"error": {"code": "EMBEDDING_SERVICE_UNAVAILABLE",
                               "message": "The search service is temporarily unavailable.", "retryable": True}},
        )
    return {"reloaded": True, "documents": len(KB_DOCS),
            "dimensions": int(embeddings.shape[1]) if hasattr(embeddings, "shape") else None}
