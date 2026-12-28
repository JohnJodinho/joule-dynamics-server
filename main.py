"""
Application entry point for the Joule Dynamics Intelligence API.
"""

import os
from contextlib import asynccontextmanager
import uvicorn
from fastapi import FastAPI, APIRouter, Request
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

load_dotenv()

from config import ALLOWED_ORIGINS, EMBEDDING_API_BASE_URL
from urllib.parse import urlparse

from langfuse import get_client
from openinference.instrumentation.groq import GroqInstrumentor

langfuse = get_client()
if not langfuse.auth_check():
    print("WARNING: Langfuse auth failed - check your keys ✋")

GroqInstrumentor().instrument()

from services.observability import setup_logger
logger = setup_logger(__name__)

import unified_ingest
from services.market_registry import market_registry


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup work, after the routes mount (BE-04).

    The methodology ingest and the market registry refresh used to run
    at import time, before the routes mounted, and a failure in either
    one stopped the app from starting at all. They now run here, and
    the app still starts when either fails: the failure is logged and
    the endpoint that needs the missing data answers degraded instead.
    """
    try:
        unified_ingest.ensure_ingested()
    except Exception as exc:
        logger.error(f"Startup ingest failed, continuing without it: {exc}")
    try:
        market_registry.refresh()
        logger.info(f"Market registry initialized: {market_registry.get_markets()}")
    except Exception as exc:
        logger.error(f"Market registry refresh failed at startup, continuing: {exc}")
    logger.info(f"Embedding service host: {urlparse(EMBEDDING_API_BASE_URL).netloc or EMBEDDING_API_BASE_URL}")
    yield


app = FastAPI(
    title="Joule Dynamics Intelligence API",
    description="Real Estate Rate Monitor + RAG Customer Support",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)


@app.get("/", summary="Service root")
async def root():
    """DEP-05: service name, version and a link to the readiness probe."""
    return {
        "service": "Joule Dynamics Intelligence API",
        "version": "1.0.0",
        "ready": "/api/v1/ready",
    }


from routes import v1_router
app.include_router(v1_router)

from routes.v1.rag import router as _rag_router, rag_chat, RagChatRequest
_compat = APIRouter(tags=["Deprecated — use /api/v1/rag/chat"])


@_compat.post("/api/rag/chat", deprecated=True, include_in_schema=False)
def rag_chat_compat(req: RagChatRequest, request: Request):
    """Deprecated: forwards to /api/v1/rag/chat for backwards compatibility."""
    return rag_chat(req, request)


app.include_router(_compat)
