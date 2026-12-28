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

from services.observability import (
    set_request_id,
    set_route,
    setup_logger,
)
logger = setup_logger(__name__)

from langfuse import get_client
from openinference.instrumentation.groq import GroqInstrumentor

langfuse = get_client()
try:
    _langfuse_ok = langfuse.auth_check()
except Exception as exc:
    # auth_check raises on bad credentials and on transport errors
    # (langfuse 5.x). A failed check must never stop the app starting.
    _langfuse_ok = False
    logger.warning(f"Langfuse auth check raised, continuing: {exc}")
if not _langfuse_ok:
    logger.warning("Langfuse auth failed - check your keys")

GroqInstrumentor().instrument()

import unified_ingest
from services.market_registry import market_registry


class RequestIdMiddleware:
    """OBS-01: one request id per request, carried in a context
    variable so every log record for the request shares it, and
    returned on the X-Request-Id response header.

    Pure ASGI middleware, so it does not touch the response body:
    the SSE chat stream passes through unchanged.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        import uuid
        request_id = uuid.uuid4().hex
        set_request_id(request_id)
        set_route(scope.get("path", ""))

        async def send_with_header(message):
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                headers.append((b"x-request-id", request_id.encode()))
                message = {**message, "headers": headers}
            await send(message)

        try:
            await self.app(scope, receive, send_with_header)
        finally:
            set_request_id("")
            set_route("")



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

# OBS-01: request ids for log correlation. Added after CORS so it is
# the outermost middleware and sees every request first.
app.add_middleware(RequestIdMiddleware)


def _setup_tracing() -> None:
    """OBS-01: OpenTelemetry tracing for requests and model calls.

    Spans are exported only when OTEL_EXPORTER_OTLP_ENDPOINT is set;
    without an endpoint the provider drops spans and tracing costs
    nothing. A failure here never stops the app from starting.
    """
    try:
        from opentelemetry import trace
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
        from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider

        provider = TracerProvider(
            resource=Resource.create(
                {"service.name": "joule-dynamics-server"}))
        if os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                OTLPSpanExporter,
            )
            from opentelemetry.sdk.trace.export import BatchSpanProcessor
            provider.add_span_processor(
                BatchSpanProcessor(OTLPSpanExporter()))
        trace.set_tracer_provider(provider)
        FastAPIInstrumentor().instrument_app(app)
        HTTPXClientInstrumentor().instrument()
    except Exception as exc:
        logger.warning(f"OpenTelemetry setup failed, continuing: {exc}")


_setup_tracing()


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
