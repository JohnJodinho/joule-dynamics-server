"""
Health check routes — v1.

Endpoints:
  GET /health            — root-level liveness probe (Docker / load balancer)
  GET /api/v1/health     — versioned health check
  GET /api/v1/ready      — readiness probe (BE-04): 200 only when
                           Supabase, Groq and the embedding service
                           all answer, otherwise 503 naming the
                           dependency that failed.
"""
import asyncio

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from services.observability import setup_logger

logger = setup_logger(__name__)

router = APIRouter(tags=["Health"])


@router.get("/health", summary="Liveness probe")
@router.get("/api/v1/health", summary="Versioned health check")
async def health():
    return {"status": "ok", "version": "v1"}


def _check_supabase() -> None:
    """One light read against the live database. Raises on failure."""
    from services.supabase_service import supabase
    supabase.table("properties").select("id").limit(1).execute()


def _check_groq() -> None:
    """One light call to the Groq API. Raises on failure."""
    from services.groq_client import groq_client
    groq_client.models.list()


def _check_embedding() -> None:
    """One models call to the embedding service. Raises on failure."""
    from services.embedding_service import _model_info
    _model_info()


@router.get("/api/v1/ready", summary="Readiness probe")
async def ready():
    """BE-04: 200 only when every dependency answers.

    Each check runs in the default executor because the clients are
    synchronous. A failing check is logged in full here and reported
    to the caller only as "error", so no upstream detail leaks; the
    response names the failed dependency in "failing". The check list
    is built here, not at import time, so tests can patch one check.
    """
    checks: dict = {}
    failing: list = []
    for name, check in (
        ("supabase", _check_supabase),
        ("groq", _check_groq),
        ("embedding", _check_embedding),
    ):
        try:
            await asyncio.to_thread(check)
            checks[name] = "ok"
        except Exception as exc:
            logger.error(f"Readiness check failed for {name}: {exc}")
            checks[name] = "error"
            failing.append(name)
    if failing:
        return JSONResponse(
            status_code=503,
            content={"status": "not_ready", "checks": checks, "failing": failing},
        )
    return {"status": "ready", "checks": checks}
