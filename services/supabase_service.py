import asyncio
import json
import os
import re
import time
from datetime import date as dt_date
from supabase import create_client, Client
from supabase.lib.client_options import ClientOptions
from services.embedding_service import aembed_texts, stored_embedding_dims
from services.observability import log_db_call, setup_logger
import config
from config import SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY

logger = setup_logger(__name__)

# Phase 2 WS5 (FM7): every Supabase call fails fast instead of eating
# the 30 second chat budget. One timeout, set here and used by the
# client below and by run_supabase_call: 5 seconds per call.
SUPABASE_CALL_TIMEOUT_SECONDS = 5

# Phase 2 WS5 (FM3): a methodology retrieval failure is a failure, not
# an empty result. Callers answer it with the contract message instead
# of an ungrounded answer.
class MethodologyRetrievalError(Exception):
    """Raised when methodology RAG cannot retrieve: the embedding call
    or the match_re_methodology RPC failed. The caller must not answer
    from no context as if retrieval had simply found nothing."""


async def run_supabase_call(call):
    """Runs one synchronous Supabase call in a thread, bounded by the
    5 second call timeout. A hung database fails fast with
    asyncio.TimeoutError, which the callers log and map to a 503, so a
    slow database never turns a chat turn into a 504."""
    return await asyncio.wait_for(
        asyncio.to_thread(call),
        timeout=SUPABASE_CALL_TIMEOUT_SECONDS,
    )


_SUPABASE_OPTIONS = ClientOptions(
    postgrest_client_timeout=SUPABASE_CALL_TIMEOUT_SECONDS)

# Backend data client. Uses the service role key, not the publishable key:
# SEC-01 revokes the anon grants on the views and RPCs, so a client holding
# the publishable key can no longer read them. The backend is trusted
# server side code, so it reads through the service role key. The
# publishable key is not used by any backend code after this change.
supabase: Client = create_client(
    SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY, options=_SUPABASE_OPTIONS)

# Service role client: bypasses RLS. Used only by backend dashboard routes
# (SEC-01) so the browser never calls Supabase direct. Never expose this
# client or its key to the frontend.
supabase_admin: Client = create_client(
    SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY, options=_SUPABASE_OPTIONS)

_PYTHON_SIDE_TOOLS = {"generate_data_export", "geocode_address",
                      "suggest_actions", "generate_contact_buttons"}
_VALID_POSITIONS = {"top", "bottom", "middle"}


def is_valid_uuid(val) -> bool:
    """Validates whether a value is a valid UUID string."""
    if not isinstance(val, str):
        return False
    return bool(re.match(r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$', val.lower()))


def _first_val(d: dict, *keys, default=None):
    """Returns the first non-empty, non-None value among keys in dict d, or default."""
    for k in keys:
        val = d.get(k)
        if val is not None and val != "":
            return val
    return default


def _clamp(value, lo, hi, default=None):
    """Clamps an integer parameter to [lo, hi]. Returns default on missing or invalid value."""
    if value is None:
        return default
    try:
        return max(lo, min(int(value), hi))
    except (ValueError, TypeError):
        return default


def _cast_error(field: str, expected: str) -> dict:
    """Tool error dict for a bad LLM argument, same status/message shape
    as the other normaliser errors (BE-03). The model can correct the
    named field instead of the turn ending as a 500."""
    return {"status": "error", "message": f"Invalid value for '{field}': expected {expected}."}


def _norm_rank_pos(pos) -> str:
    """Normalizes rank position to 'top', 'bottom', or 'middle'."""
    pos_str = str(pos or "top").lower()
    return pos_str if pos_str in _VALID_POSITIONS else "top"


def _norm_kpis(args: dict) -> dict:
    """Normalizes parameters for get_real_estate_kpis."""
    bedrooms = _first_val(args, "p_bedrooms", "bedrooms")
    if bedrooms is not None:
        try:
            bedrooms = int(bedrooms)
        except (ValueError, TypeError):
            return _cast_error("p_bedrooms", "an integer")
    return {
        "p_market": _first_val(args, "p_market", "market"),
        "p_platform": _first_val(args, "p_platform", "platform"),
        "p_bedrooms": bedrooms,
        "p_is_active": args.get("p_is_active") if "p_is_active" in args else True,
        "p_property_ids": _first_val(args, "p_property_ids", "property_ids"),
        "p_start_date": _first_val(args, "p_start_date", "start_date"),
        "p_end_date": _first_val(args, "p_end_date", "end_date"),
    }


def _norm_market_averages(args: dict) -> dict:
    """Normalizes parameters for get_market_averages."""
    market = _first_val(args, "market_param", "p_market", "market")
    return {"market_param": str(market)} if market else {}


def _norm_market_snapshot(args: dict) -> dict:
    """Normalizes parameters for get_market_snapshot with date range validation."""
    market = _first_val(args, "p_market", "market")
    if not market:
        return {"status": "error", "message": "p_market is required for get_market_snapshot. Call get_tracked_markets to see available markets."}
    start, end, error = _validate_snapshot_dates(args)
    if error is not None:
        return error
    return {
        "p_market": market,
        "p_start_date": start,
        "p_end_date": end,
    }


def _norm_market_trend(args: dict) -> dict:
    """Normalizes parameters for get_market_trend."""
    market = _first_val(args, "p_market", "market")
    if not market:
        return {"status": "error", "message": "p_market is required for get_market_trend. Call get_tracked_markets to see available markets."}
    days = _clamp(_first_val(args, "p_days", "days"), 7, 90, default=config.RATE_WINDOW_DAYS["trend"])
    plat = _first_val(args, "p_platform", "platform")
    is_act = args.get("p_is_active") if "p_is_active" in args else True
    return {
        "p_market": market,
        "p_days": days,
        "p_platform": str(plat) if plat else None,
        "p_is_active": bool(is_act),
    }


def _norm_spike_alerts(args: dict) -> dict:
    """Normalizes parameters for get_spike_alerts."""
    thresh_raw = _first_val(args, "threshold_param",
                            "p_threshold", "threshold", default=25.0)
    try:
        thresh = float(thresh_raw)
    except (ValueError, TypeError):
        return _cast_error("threshold_param", "a number")
    days = _clamp(_first_val(args, "days_param",
                  "p_days", "days"), 1, 30, default=config.RATE_WINDOW_DAYS["spike"])
    market = _first_val(args, "p_market", "market")
    limit = _clamp(_first_val(args, "p_limit", "limit"), 1, 15, default=8)
    pos = _norm_rank_pos(_first_val(args, "p_rank_position", "rank_position"))
    return {
        "threshold_param": max(5.0, min(thresh, 100.0)),
        "days_param": days,
        "p_market": str(market) if market else None,
        "p_limit": limit,
        "p_rank_position": pos,
    }


def _norm_rate_anomaly_report(args: dict) -> dict:
    """Normalizes parameters for get_rate_anomaly_report."""
    search = _first_val(args, "p_property_search",
                        "p_search", "p_market", "property_search")
    days = _clamp(_first_val(args, "p_days", "days"), 1, 90, default=config.RATE_WINDOW_DAYS["anomaly"])
    dev_raw = _first_val(args, "p_deviation_threshold",
                         "p_threshold", "deviation_threshold", default=25.0)
    try:
        dev = float(dev_raw)
    except (ValueError, TypeError):
        return _cast_error("p_deviation_threshold", "a number")
    return {
        "p_property_search": str(search) if search else None,
        "p_days": days,
        "p_deviation_threshold": max(5.0, min(dev, 100.0)),
    }


def _norm_most_volatile_properties(args: dict) -> dict:
    """Normalizes parameters for get_most_volatile_properties."""
    market = _first_val(args, "p_market", "market")
    days = _clamp(_first_val(args, "p_days", "days"), 7, 90, default=config.RATE_WINDOW_DAYS["volatile"])
    limit = _clamp(_first_val(args, "p_limit", "limit"), 1, 15, default=5)
    pos = _norm_rank_pos(_first_val(args, "p_rank_position", "rank_position"))
    return {
        "p_market": market,
        "p_days": days,
        "p_limit": limit,
        "p_rank_position": pos,
    }


def _norm_property_snapshot(args: dict) -> dict:
    """Normalizes parameters for get_property_snapshot."""
    search = _first_val(args, "p_property_search",
                        "p_property_id", "property_search", "property_id")
    if not search:
        return {"status": "error", "message": "get_property_snapshot requires p_property_search (UUID or property title)."}
    return {"p_property_search": str(search)}


def _norm_property_rate_changes(args: dict) -> dict:
    """Normalizes parameters for get_property_rate_changes."""
    search = _first_val(args, "property_search", "p_property_search",
                        "p_property_id", "property_id", default="")
    if not search:
        return {"status": "error", "message": "get_property_rate_changes requires a property name or UUID. Ask the user which property they mean."}
    start = _first_val(args, "start_date", "p_start_date")
    end = _first_val(args, "end_date", "p_end_date")
    days = _clamp(_first_val(args, "days_param",
                  "p_days", "days"), 1, 90, default=config.RATE_WINDOW_DAYS["rate_changes"])
    comp = _clamp(args.get("compare_window_days"), 1, 14, default=1)
    limit = _clamp(_first_val(args, "p_limit", "limit"), 1, 30, default=14)
    return {
        "property_search": str(search),
        "days_param": days,
        "compare_window_days": comp,
        "start_date": start,
        "end_date": end,
        "p_limit": limit,
    }


def _norm_compare_properties(args: dict) -> dict:
    """Normalizes parameters for compare_properties."""
    ids = _first_val(args, "p_property_ids", "property_ids", default=[])
    if not isinstance(ids, list) or len(ids) < 2:
        return {"status": "error", "message": "compare_properties requires a list of 2-5 property names or UUIDs in p_property_ids."}
    return {"p_property_ids": ids[:5]}


def _norm_search_properties(args: dict) -> dict:
    """Normalizes parameters for search_properties."""
    search = _first_val(args, "p_search", "p_query", "query")
    market = _first_val(args, "p_market", "market")
    platform = _first_val(args, "p_platform", "platform")
    bedrooms = _first_val(args, "p_bedrooms", "bedrooms")
    if bedrooms is not None:
        try:
            bedrooms = int(bedrooms)
        except (ValueError, TypeError):
            return _cast_error("p_bedrooms", "an integer")
    avail = args.get(
        "p_available") if "p_available" in args else args.get("available")
    is_act = args.get("p_is_active") if "p_is_active" in args else True
    pos = _norm_rank_pos(_first_val(args, "p_rank_position", "rank_position"))
    sort_by = _first_val(args, "p_sort_by", "sort_by", default="rate")
    limit = _clamp(_first_val(args, "p_limit", "limit"), 1, 20, default=6)
    return {
        "p_search": str(search) if search else None,
        "p_market": str(market) if market else None,
        "p_platform": str(platform) if platform else None,
        "p_bedrooms": bedrooms,
        "p_available": bool(avail) if avail is not None else None,
        "p_is_active": bool(is_act) if is_act is not None else None,
        "p_rank_position": pos,
        "p_sort_by": str(sort_by),
        "p_limit": limit,
    }


def _norm_availability_rate(args: dict) -> dict:
    """Normalizes parameters for get_availability_rate."""
    market = _first_val(args, "p_market", "market")
    platform = _first_val(args, "p_platform", "platform")
    return {
        "p_market": str(market) if market else None,
        "p_platform": str(platform) if platform else None,
    }


def _norm_nearby_properties(args: dict) -> dict:
    """Normalizes parameters for get_nearby_properties."""
    lat = _first_val(args, "p_latitude", "latitude")
    lon = _first_val(args, "p_longitude", "longitude")
    if lat is None or lon is None:
        return {
            "status": "error",
            "message": "get_nearby_properties requires p_latitude and p_longitude. Call geocode_address first if you only have an address."
        }
    rad_raw = _first_val(args, "p_radius_km", "radius_km", default=5.0)
    try:
        rad = max(0.1, min(float(rad_raw), 20.0))
    except (ValueError, TypeError):
        return _cast_error("p_radius_km", "a number")
    limit = _clamp(_first_val(args, "p_limit", "limit"), 1, 20, default=6)
    try:
        lat_f = float(lat)
        lon_f = float(lon)
    except (ValueError, TypeError):
        return _cast_error("p_latitude and p_longitude", "numbers")
    return {
        "p_latitude": lat_f,
        "p_longitude": lon_f,
        "p_radius_km": rad,
        "p_limit": limit,
    }


def _norm_distance_km(args: dict) -> dict:
    """Normalizes parameters for get_distance_km."""
    p_a = _first_val(args, "property_a_id",
                     "p_from_property_id", "from_property_id")
    p_b = _first_val(args, "property_b_id",
                     "p_to_property_id", "to_property_id")
    if not is_valid_uuid(p_a) or not is_valid_uuid(p_b):
        return {"status": "error", "message": "Invalid UUID format. Both property IDs must be valid UUIDs."}
    return {
        "property_a_id": p_a,
        "property_b_id": p_b,
    }


def _norm_tracked_markets(args: dict) -> dict:
    """Normalizes parameters for get_tracked_markets."""
    plat = _first_val(args, "p_platform", "platform")
    return {"p_platform": str(plat) if plat else None}


def _norm_recently_changed_tracking(args: dict) -> dict:
    """Normalizes parameters for get_recently_changed_tracking."""
    days = _clamp(_first_val(args, "p_days", "days"), 1, 90, default=30)
    return {"p_days": days}


def _norm_property_detail(args: dict) -> dict:
    """Normalizes parameters for get_property_detail."""
    search = _first_val(args, "p_property_search",
                        "property_search", "property_id", "name")
    if not search:
        return {"status": "error", "message": "get_property_detail requires p_property_search (UUID or property title)."}
    days = _clamp(_first_val(args, "p_history_days",
                  "history_days", "days"), 1, 30, default=14)
    return {
        "p_property_search": str(search),
        "p_history_days": days,
    }


def _norm_market_rate_changes(args: dict) -> dict:
    """Normalizes parameters for get_market_rate_changes."""
    market = _first_val(args, "p_market", "market")
    days = _clamp(_first_val(args, "p_days", "days"), 1, 30, default=config.RATE_WINDOW_DAYS["rate_changes"])
    limit = _clamp(_first_val(args, "p_limit", "limit"), 1, 5, default=5)
    return {
        "p_market": str(market) if market else None,
        "p_days": days,
        "p_limit": limit,
    }


_TOOL_NORMALIZERS = {
    "get_real_estate_kpis": _norm_kpis,
    "get_market_averages": _norm_market_averages,
    "get_market_snapshot": _norm_market_snapshot,
    "get_market_trend": _norm_market_trend,
    "get_spike_alerts": _norm_spike_alerts,
    "get_rate_anomaly_report": _norm_rate_anomaly_report,
    "get_most_volatile_properties": _norm_most_volatile_properties,
    "get_property_snapshot": _norm_property_snapshot,
    "get_property_rate_changes": _norm_property_rate_changes,
    "compare_properties": _norm_compare_properties,
    "search_properties": _norm_search_properties,
    "get_availability_rate": _norm_availability_rate,
    "get_nearby_properties": _norm_nearby_properties,
    "get_distance_km": _norm_distance_km,
    "get_tracked_markets": _norm_tracked_markets,
    "get_recently_changed_tracking": _norm_recently_changed_tracking,
    "get_property_detail": _norm_property_detail,
    "get_market_rate_changes": _norm_market_rate_changes,
}


# Principal table each tool RPC reads, for the per-call database rows.
# Most RPCs span several tables or a view; those map to empty, per the
# Phase 1 section D design, rather than naming a table they barely touch.
_RPC_PRINCIPAL_TABLE = {
    "get_property_snapshot": "properties",
    "get_property_detail": "properties",
    "get_market_trend": "rate_history",
    "get_property_rate_changes": "rate_history",
    "get_market_rate_changes": "rate_history",
    "get_recently_changed_tracking": "properties",
    "match_re_methodology": "re_knowledge_base",
}


def _rows_returned(raw) -> int:
    """Row count for a database payload: a list counts its items, a
    JSON object counts 1 when it carries a payload and 0 when empty."""
    if raw is None:
        return 0
    if isinstance(raw, list):
        return len(raw)
    if isinstance(raw, dict):
        data = raw.get("data")
        if isinstance(data, list):
            return len(data)
        return 1 if raw else 0
    return 1


def _payload_bytes(raw) -> int:
    try:
        return len(json.dumps(raw, default=str))
    except (TypeError, ValueError):
        return 0


async def _call_supabase_rpc(func_name: str, clean_args: dict) -> dict:
    """Invokes Supabase RPC with cleaned parameters and formats response.

    Logs one database row per call (Phase 2 workstream 3.1): the RPC
    name, the principal table, latency around .execute(), the row
    count, and the parameter names only, never the values.
    """
    query_params = {k: v for k, v in clean_args.items() if v is not None}
    started = time.monotonic()
    try:
        # Phase 2 WS5 (FM7): the call runs in a thread under the 5
        # second bound, so a slow database fails fast instead of
        # eating the chat budget.
        res = await run_supabase_call(
            lambda: supabase.rpc(func_name, query_params).execute())
    except Exception as e:
        latency_ms = (time.monotonic() - started) * 1000
        log_db_call(
            logger,
            db_call=func_name,
            operation="rpc",
            table=_RPC_PRINCIPAL_TABLE.get(func_name, ""),
            latency_ms=latency_ms,
            rows_returned=0,
            status="error",
            error=str(e)[:500],
            args_keys=query_params.keys(),
        )
        err_msg = str(e)
        if "PGRST202" in err_msg:
            return {
                "status": "error",
                "message": f"Tool argument schema mismatch for '{func_name}'. Ensure parameters strictly match pulse_ai_revamped_rpcs.sql."
            }
        return {"status": "error", "message": err_msg}
    latency_ms = (time.monotonic() - started) * 1000
    raw = res.data
    log_db_call(
        logger,
        db_call=func_name,
        operation="rpc",
        table=_RPC_PRINCIPAL_TABLE.get(func_name, ""),
        latency_ms=latency_ms,
        rows_returned=_rows_returned(raw),
        status="ok",
        args_keys=query_params.keys(),
        payload_bytes=_payload_bytes(raw),
    )

    if raw is None:
        return {"status": "success", "data": []}

    if isinstance(raw, dict):
        if "status" not in raw:
            raw["status"] = "success"
        return raw

    return {"status": "success", "data": raw}


def _validate_snapshot_dates(args: dict) -> tuple[str | None, str | None, dict | None]:
    """Validates a snapshot date range, returning (start, end, error).

    The error dict matches the normalizer shape, so callers return it
    directly. Shared by the single-market normalizer and the
    all-markets path below, so both enforce the same window rules.
    """
    start = _first_val(args, "p_start_date", "start_date")
    end = _first_val(args, "p_end_date", "end_date")
    if not start or not end:
        return None, None, {"status": "error", "message": "get_market_snapshot requires both p_start_date and p_end_date."}
    try:
        d1 = dt_date.fromisoformat(start)
        d2 = dt_date.fromisoformat(end)
        if d2 < d1:
            return None, None, {"status": "error", "message": "p_end_date must be after p_start_date."}
        if (d2 - d1).days > 90:
            return None, None, {"status": "error", "message": "Date range cannot exceed 90 days for get_market_snapshot."}
    except ValueError:
        return None, None, {"status": "error", "message": "Invalid date format. Use YYYY-MM-DD for p_start_date and p_end_date."}
    return start, end, None


async def _market_snapshot_all_markets(args: dict) -> dict:
    """Runs get_market_snapshot once per tracked market and merges the
    results, for an export or snapshot request that names no market
    (Phase 2 WS5, G5, Q7: no market named defaults to all tracked
    markets). The merged payload uses the items envelope, so the tool
    compressor renders one row per market. A market whose call fails
    is skipped and logged, so one bad market does not lose the rest.
    """
    start, end, error = _validate_snapshot_dates(args)
    if error is not None:
        return error
    tracked = await _call_supabase_rpc("get_tracked_markets", {})
    markets = []
    if isinstance(tracked, dict) and tracked.get("status") == "success":
        data = tracked.get("data")
        if isinstance(data, list):
            markets = [row.get("market") for row in data
                       if isinstance(row, dict) and row.get("market")]
    if not markets:
        logger.warning("[supabase] all-markets snapshot: no tracked markets found")
        return {
            "status": "error",
            "message": "No tracked markets were found, so there is no snapshot to return.",
        }
    items = []
    for market in markets:
        result = await _call_supabase_rpc("get_market_snapshot", {
            "p_market": market,
            "p_start_date": start,
            "p_end_date": end,
        })
        if not isinstance(result, dict) or result.get("status") == "error":
            logger.warning(
                f"[supabase] all-markets snapshot: {market} failed, skipped")
            continue
        row = {k: v for k, v in result.items() if k != "status"}
        row.setdefault("market", market)
        items.append(row)
    if not items:
        return {
            "status": "error",
            "message": "The market snapshots could not be read. Please try again in a moment.",
        }
    return {"status": "success", "items": items}


async def execute_tool_rpc(func_name: str, args: dict) -> dict:
    """Executes a read-only Supabase RPC matching the tool schema."""
    if func_name in _PYTHON_SIDE_TOOLS:
        return {
            "status": "error",
            "message": f"Tool '{func_name}' is handled client-side and must not route to Supabase."
        }

    # Phase 2 WS5 (G5, Q7): a snapshot request with no market covers
    # every tracked market instead of failing on a missing p_market.
    if func_name == "get_market_snapshot" and not _first_val(
            args, "p_market", "market"):
        return await _market_snapshot_all_markets(args)

    normalizer = _TOOL_NORMALIZERS.get(func_name)
    if not normalizer:
        return {
            "status": "error",
            "message": f"Unknown tool name: '{func_name}'"
        }

    clean_args = normalizer(args)
    if "status" in clean_args and clean_args["status"] == "error":
        return clean_args

    return await _call_supabase_rpc(func_name, clean_args)


async def search_methodology_rag(query: str, top_k: int = 3) -> list:
    """Embeds query and retrieves top matching methodology documentation chunks.

    Returns a list of dicts with section_title, chunk_content and
    similarity. The threshold is METHODOLOGY_RAG_THRESHOLD from config,
    0.5, matching the match_re_methodology SQL default. Rows whose stored
    vector is not 768-dim are skipped and logged (RAG-03 query-time size
    check), so one stale row cannot poison the answer.

    Phase 2 WS5 (FM3): a retrieval failure raises
    MethodologyRetrievalError instead of returning a silent []. An
    empty list now means the search ran and found nothing, so the
    caller can tell a failed search apart from an empty one and answer
    honestly.
    """
    # BE-05: embed off the event loop, so a slow embedding call
    # cannot stall other chat turns sharing this worker.
    try:
        vector = (await aembed_texts(
            query,
            normalize_embeddings=config.REAL_ESTATE_EMBEDDING_NORMALIZE,
            input_type="query",
        ))[0].tolist()
    except Exception as e:
        logger.error(f"Methodology RAG retrieval failed: {e}")
        raise MethodologyRetrievalError(
            f"Methodology RAG embedding failed: {e}") from e
    rpc_args = {
        "query_embedding": vector,
        "match_threshold": config.METHODOLOGY_RAG_THRESHOLD,
        "match_count": top_k,
    }
    started = time.monotonic()
    try:
        res = await run_supabase_call(
            lambda: supabase.rpc("match_re_methodology", rpc_args).execute())
        rows = res.data or []
    except Exception as e:
        log_db_call(
            logger,
            db_call="match_re_methodology",
            operation="rpc",
            table="re_knowledge_base",
            latency_ms=(time.monotonic() - started) * 1000,
            rows_returned=0,
            status="error",
            error=str(e)[:500],
            args_keys=rpc_args.keys(),
        )
        logger.error(f"Methodology RAG retrieval failed: {e}")
        raise MethodologyRetrievalError(
            f"Methodology RAG lookup failed: {e}") from e
    log_db_call(
        logger,
        db_call="match_re_methodology",
        operation="rpc",
        table="re_knowledge_base",
        latency_ms=(time.monotonic() - started) * 1000,
        rows_returned=len(rows),
        status="ok",
        args_keys=rpc_args.keys(),
        payload_bytes=_payload_bytes(rows),
    )
    results = [
        {
            "section_title": item.get("section_title", ""),
            "chunk_content": item.get("chunk_content", ""),
            "similarity": item.get("similarity"),
        }
        for item in rows
    ]
    if not results:
        _log_methodology_retrieval(results, [])
        return results
    started = time.monotonic()
    try:
        check = await run_supabase_call(
            lambda: supabase.table("re_knowledge_base").select(
                "section_title, embedding").in_(
                    "section_title",
                    [row["section_title"] for row in results]).execute())
        stored_dims = {
            row["section_title"]: stored_embedding_dims(row.get("embedding"))
            for row in (check.data or [])
        }
    except Exception as e:
        log_db_call(
            logger,
            db_call="table:re_knowledge_base",
            operation="select",
            table="re_knowledge_base",
            latency_ms=(time.monotonic() - started) * 1000,
            rows_returned=0,
            status="error",
            error=str(e)[:500],
            args_keys=["section_title"],
        )
        logger.error(f"Methodology RAG dimension check failed: {e}")
        _log_methodology_retrieval(results, results)
        return results
    log_db_call(
        logger,
        db_call="table:re_knowledge_base",
        operation="select",
        table="re_knowledge_base",
        latency_ms=(time.monotonic() - started) * 1000,
        rows_returned=len(check.data or []),
        status="ok",
        args_keys=["section_title"],
        payload_bytes=_payload_bytes(check.data or []),
    )
    kept = []
    for row in results:
        dims = stored_dims.get(row["section_title"])
        if dims is not None and dims != config.EMBEDDING_DIMENSIONS:
            logger.warning(
                "Skipping methodology chunk with a %s-dim stored vector "
                "(expected %s): %s",
                dims, config.EMBEDDING_DIMENSIONS, row["section_title"])
            continue
        kept.append(row)
    _log_methodology_retrieval(results, kept)
    return kept


def _log_methodology_retrieval(retrieved: list, kept: list) -> None:
    """One retrieval row per methodology turn (Phase 2 workstream 3.2):
    the chunk titles and similarity values the turn retrieved, and how
    many survived the dimension check. The failure row stays in the
    caller: a retrieval failure logs an error, not this row."""
    logger.info(
        "[rag] methodology_retrieval",
        extra={"details": {
            "retrieved": len(retrieved),
            "kept": len(kept),
            "chunks": [
                {
                    "section_title": row.get("section_title", ""),
                    "similarity": row.get("similarity"),
                }
                for row in kept
            ],
        }},
    )
