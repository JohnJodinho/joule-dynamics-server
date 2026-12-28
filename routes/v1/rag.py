"""
RAG Chat — v1 API routes.

Endpoints:
  POST /api/v1/rag/chat — Amara Home & Kitchen customer support RAG chat
"""
import asyncio
import logging
import os
from typing import Optional

from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse
from groq import Groq
from pydantic import BaseModel, Field

from services.embedding_service import embed_texts
from services.rate_limiter import get_client_ip, limiter
from kb_docs import KB_DOCS

logger = logging.getLogger(__name__)

# BE-02: a RAG turn is capped at 30 seconds end to end. A timeout
# answers 504, so a hung upstream cannot hold the worker.
_RAG_TIMEOUT_SECONDS = 30

router = APIRouter(
    prefix="/api/v1/rag",
    tags=["RAG Chat — v1"],
)

_kb_embeddings = None
_groq_client = None


def _get_kb_embeddings():
    """Lazily embeds the local knowledge base through the remote inference API."""
    global _kb_embeddings
    if _kb_embeddings is None:
        _kb_embeddings = embed_texts(
            [doc["text"] for doc in KB_DOCS], normalize_embeddings=True
        )
    return _kb_embeddings


def _get_groq():
    """Lazily initializes the Groq client instance."""
    global _groq_client
    if _groq_client is None:
        _groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY", ""))
    return _groq_client


SYSTEM_PROMPT = """You are the customer support assistant for Amara Home & Kitchen, an online kitchenware and home-goods retailer.
Answer ONLY using the information provided below. Keep answers short — 2-4 sentences.
If the answer isn't in the information provided, say you'll connect them with a human team member rather than guessing.
Never invent policies, prices, or timelines that aren't in the information.

INFORMATION:
{context}
"""


class RagChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)


class RagChatResponse(BaseModel):
    answer: str


def _retrieve(question: str, top_k: int = 3) -> list:
    """Retrieves the top k most relevant knowledge base chunks for a question."""
    kb = _get_kb_embeddings()
    q_emb = embed_texts([question], normalize_embeddings=True)[0]
    sims = kb @ q_emb
    top_idx = sims.argsort()[::-1][:top_k]
    return [KB_DOCS[i]["text"] for i in top_idx]


def _ask_groq(question: str, context: str, model: str = "llama-3.3-70b-versatile") -> str:
    """Invokes Groq chat completion with the provided context and system prompt."""
    client = _get_groq()
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT.format(
                context=context)},
            {"role": "user", "content": question},
        ],
        temperature=0.2,
        max_tokens=300,
    )
    return resp.choices[0].message.content


class _EmbeddingUnavailable(Exception):
    """Raised when the embedding service fails, so the route answers 503."""


class _UpstreamUnavailable(Exception):
    """Raised when both Groq models fail, so the route answers 503."""


def _run_rag(question: str) -> str:
    """Blocking RAG work: retrieve context, ask Groq with one fallback.

    Runs in a worker thread under the 30 second route timeout (BE-02).
    """
    try:
        context_chunks = _retrieve(question)
    except Exception as exc:
        logger.error(f"Embedding service failed for RAG chat: {exc}")
        raise _EmbeddingUnavailable() from exc
    context = "\n".join(context_chunks)
    try:
        return _ask_groq(question, context,
                         model="llama-3.3-70b-versatile")
    except Exception as primary_err:
        logger.warning(
            f"Primary model failed for RAG chat: {primary_err}. Falling back.")
        try:
            return _ask_groq(question, context,
                             model="llama-3.1-8b-instant")
        except Exception as fallback_err:
            logger.error(f"Fallback model also failed: {fallback_err}")
            raise _UpstreamUnavailable() from fallback_err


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
        answer = await asyncio.wait_for(
            asyncio.to_thread(_run_rag, req.question),
            timeout=_RAG_TIMEOUT_SECONDS,
        )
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
    return RagChatResponse(answer=answer)
