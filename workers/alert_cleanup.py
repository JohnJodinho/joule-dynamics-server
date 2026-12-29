"""Cleanup job: deletes unconfirmed subscriptions older than the expiry window."""

from datetime import datetime, timezone, timedelta

from config import CONFIRMATION_EXPIRY_HOURS, SUPABASE_SERVICE_ROLE_KEY, SUPABASE_URL
from services.observability import setup_logger
from services.worker_heartbeat import log_heartbeat, new_run_id

logger = setup_logger(__name__)


def _get_service_client():
    """Lazy-import Supabase service client to avoid circular imports at module level."""
    from supabase import create_client
    return create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)


async def cleanup_stale_subscriptions() -> dict:
    """Delete pending subscriptions where created_at < now() - expiry window.

    Returns {"status": "success", "deleted_count": n} on a completed run,
    or {"status": "error", "message": ..., "deleted_count": 0} when the
    delete itself failed. A failure no longer reports as a success with
    a zero count (Phase 2 WS2 2.1, finding FM1). A heartbeat row is
    written at start and at completion (item 2.2).
    """
    run_id = new_run_id()
    log_heartbeat("cleanup", run_id, "start", "started")
    client = _get_service_client()
    cutoff = (datetime.now(timezone.utc) - timedelta(hours=CONFIRMATION_EXPIRY_HOURS)).isoformat()

    try:
        result = (
            client.table("alert_subscriptions")
            .delete()
            .eq("status", "pending")
            .lt("created_at", cutoff)
            .execute()
        )
        count = len(result.data) if result.data else 0
        logger.info(f"[cleanup] deleted {count} stale pending subscriptions")
        log_heartbeat("cleanup", run_id, "complete", "success", deleted_count=count)
        return {"status": "success", "deleted_count": count}
    except Exception as exc:
        logger.error(f"[cleanup] failed: {exc}")
        log_heartbeat(
            "cleanup", run_id, "complete", "error", deleted_count=0, error=str(exc))
        return {"status": "error", "message": str(exc), "deleted_count": 0}
