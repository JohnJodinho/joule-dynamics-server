"""Worker heartbeat rows (Phase 2 Workstream 2, item 2.2, finding FM2).

Every worker run writes two rows to public.app_logs through the normal
structured logger, so the rows land in the database exactly like any
other log record and cost no extra client: one row at start, one row at
completion, with matching run ids. A missed run is then a gap in the
heartbeat, not an absence of evidence, and the Tier 3 missed-run check
in services/operator_alerts.py reads these rows.

Message: "[worker-heartbeat]". Details carry worker, run_id, phase
("start" or "complete"), status ("started", "success" or "error") and
the run counts (checked, fired, sent, failed, plus deleted_count for
cleanup). The error text is included only on a failed completion, and
never holds a secret, key, token or session id.
"""

import uuid

from services.observability import setup_logger

logger = setup_logger(__name__)

HEARTBEAT_MESSAGE = "[worker-heartbeat]"


def new_run_id() -> str:
    """A fresh run id, shared by the start and completion rows of one run."""
    return uuid.uuid4().hex


def log_heartbeat(
    worker: str,
    run_id: str,
    phase: str,
    status: str,
    checked: int = 0,
    fired: int = 0,
    sent: int = 0,
    failed: int = 0,
    deleted_count: int | None = None,
    error: str | None = None,
) -> None:
    """Write one heartbeat row for a worker run.

    Logging never raises and never breaks the worker: the database log
    handler disables itself after its first failure, and the stderr
    record still reaches the Render log stream.
    """
    details = {
        "worker": worker,
        "run_id": run_id,
        "phase": phase,
        "status": status,
        "checked": checked,
        "fired": fired,
        "sent": sent,
        "failed": failed,
    }
    if deleted_count is not None:
        details["deleted_count"] = deleted_count
    if error:
        details["error"] = str(error)
    if status == "error":
        logger.error(HEARTBEAT_MESSAGE, extra={"details": details})
    else:
        logger.info(HEARTBEAT_MESSAGE, extra={"details": details})
