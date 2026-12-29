"""Client for the authenticated remote embedding inference API.

Single model for every caller (Phase 7): bge-base-768-v1 (BGE), 768 dims,
served by the shared inference service. Every call sends input_type,
"query" for user queries and "document" for documents and ingest. A BGE
call without input_type is never sent: embed_texts raises instead.
"""

import asyncio
import json
import time
from functools import partial
from typing import Sequence

import numpy as np
import requests

import config
from config import EMBEDDING_API_BASE_URL, EMBEDDING_MODEL_API_KEY
from services.observability import setup_logger

logger = setup_logger(__name__)
# BGE rejects input longer than 2048 characters rather than truncating it,
# so callers must stay inside the limit. The client enforces it here.
_MAX_INPUT_CHARS = 2048
_VALID_INPUT_TYPES = ("query", "document")
# BE-02 timeout: every Groq call is capped at 30 seconds, and the same
# budget bounds embedding calls (BE-05), so a hung upstream cannot hold
# a worker past 35 seconds.
EMBEDDING_REQUEST_TIMEOUT_SECONDS = 30
# BE-05: model info is cached for one hour, not forever. The Space can
# gain or lose a model alias, and a permanent cache would never notice.
_MODEL_INFO_TTL_SECONDS = 3600
_model_info_cache: dict = {"value": None, "fetched_at": 0.0}

_session = requests.Session()
_session.headers.update({
    "Authorization": f"Bearer {EMBEDDING_MODEL_API_KEY}",
    "Content-Type": "application/json",
})


def _request(method, url: str, **kwargs) -> requests.Response:
    kwargs.setdefault("timeout", EMBEDDING_REQUEST_TIMEOUT_SECONDS)
    for attempt in range(3):
        response = method(url, **kwargs)
        if response.status_code not in {429, 503, 504}:
            # Phase 2 WS7 Tier 1: a request that retried and then
            # succeeded used to be silent. Log one row so the
            # transient failure is visible in app_logs and fires no
            # Tier 3 notice.
            if attempt > 0:
                logger.info(
                    "[embedding] request succeeded after retry",
                    extra={"details": {
                        "failure_point": "embed",
                        "attempts": attempt + 1,
                        "retried_status": response.status_code,
                    }},
                )
            response.raise_for_status()
            return response
        if attempt == 2:
            response.raise_for_status()

        retry_after = response.headers.get("Retry-After")
        try:
            # BE-06: fixed backoff, no random jitter, so retries are
            # deterministic on the measured path.
            delay = min(float(retry_after), 30.0) if retry_after else 0.5 * (2 ** attempt)
        except ValueError:
            delay = 0.5 * (2 ** attempt)
        time.sleep(delay)

    raise RuntimeError("Embedding API request failed after retries")


def stored_embedding_dims(value) -> int:
    """Number of elements in a stored pgvector value.

    PostgREST returns a pgvector column as a JSON string such as
    "[0.1, 0.2, ...]", not a list, so len() on it measures characters
    (about 9,521 for a 768-dim vector) and every row looks stale.
    Parse the string and count its elements instead. Lists and tuples
    are measured directly. None, an empty value, or anything
    unparseable measures 0, so it is treated as stale, never as
    768-dim.
    """
    if isinstance(value, (list, tuple)):
        return len(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return 0
        try:
            parsed = json.loads(text)
        except ValueError:
            parsed = None
        if isinstance(parsed, list):
            return len(parsed)
        body = text.strip("[]{}")
        try:
            return len([float(p) for p in body.split(",") if p.strip()])
        except ValueError:
            return len(text)
    return 0


def _model_info() -> dict:
    """Model record for the configured alias, cached for one hour (BE-05).

    Returns the cached record while it is younger than the TTL, so a
    burst of chat turns makes one models call an hour at most. A
    missing key or an alias the Space does not expose still raises.
    """
    now = time.monotonic()
    cached = _model_info_cache["value"]
    if cached is not None and now - _model_info_cache["fetched_at"] < _MODEL_INFO_TTL_SECONDS:
        return cached
    if not EMBEDDING_MODEL_API_KEY:
        raise RuntimeError("EMBEDDING_MODEL_API_KEY is not configured")

    response = _request(
        _session.get,
        f"{EMBEDDING_API_BASE_URL}/v1/models",
        timeout=EMBEDDING_REQUEST_TIMEOUT_SECONDS,
    )
    models = response.json().get("data", [])
    for model in models:
        if model.get("alias") == config.EMBEDDING_MODEL_ALIAS:
            _model_info_cache["value"] = model
            _model_info_cache["fetched_at"] = now
            return model
    raise RuntimeError(f"Embedding API does not expose model {config.EMBEDDING_MODEL_ALIAS}")


def _clear_model_info_cache() -> None:
    """Drops the cached model record, so the next call re-fetches it."""
    _model_info_cache["value"] = None
    _model_info_cache["fetched_at"] = 0.0


# Existing callers and tests clear the cache through this name.
_model_info.cache_clear = _clear_model_info_cache


async def aembed_texts(
    texts: str | Sequence[str],
    normalize_embeddings: bool = True,
    input_type: str | None = None,
) -> np.ndarray:
    """Async wrapper for embed_texts (BE-05).

    Runs the blocking HTTP call in the default executor, so an async
    caller never stalls the event loop while the embedding service
    answers. Same arguments and return value as embed_texts.
    """
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        None,
        partial(
            embed_texts,
            texts,
            normalize_embeddings=normalize_embeddings,
            input_type=input_type,
        ),
    )


def embed_texts(
    texts: str | Sequence[str],
    normalize_embeddings: bool = True,
    input_type: str | None = None,
) -> np.ndarray:
    """Embed one or more texts, splitting requests by the API's advertised limit.

    input_type is required: "query" for user queries, "document" for
    documents and ingest. A call without it raises instead of sending a
    request the BGE model would reject with HTTP 400.
    """
    if isinstance(texts, str):
        texts = [texts]
    texts = list(texts)
    if not texts:
        return np.empty((0, config.EMBEDDING_DIMENSIONS), dtype=np.float32)
    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("texts must contain non-empty strings")
    if input_type not in _VALID_INPUT_TYPES:
        raise ValueError(
            "input_type is required and must be 'query' or 'document'")
    if any(len(text) > _MAX_INPUT_CHARS for text in texts):
        raise ValueError(
            f"texts must be at most {_MAX_INPUT_CHARS} characters each")

    model_info = _model_info()
    batch_limit = int(model_info["max_input_texts"])
    dimensions = int(model_info["dimensions"])
    if dimensions != config.EMBEDDING_DIMENSIONS:
        raise RuntimeError(
            f"Embedding API model {config.EMBEDDING_MODEL_ALIAS} reports {dimensions} "
            f"dimensions, expected {config.EMBEDDING_DIMENSIONS}")
    vectors = []

    for start in range(0, len(texts), batch_limit):
        batch = texts[start: start + batch_limit]
        response = _request(
            _session.post,
            f"{EMBEDDING_API_BASE_URL}/v1/embeddings",
            json={
                "model": config.EMBEDDING_MODEL_ALIAS,
                "input": batch,
                "normalize_embeddings": normalize_embeddings,
                "input_type": input_type,
            },
            timeout=EMBEDDING_REQUEST_TIMEOUT_SECONDS,
        )
        result = response.json()
        if result.get("model") != config.EMBEDDING_MODEL_ALIAS or result.get("dimensions") != dimensions:
            raise RuntimeError(
                "Embedding API returned an unexpected model or dimension")

        items = sorted(result.get("data", []),
                       key=lambda item: item.get("index", -1))
        if len(items) != len(batch) or [item.get("index") for item in items] != list(range(len(batch))):
            raise RuntimeError(
                "Embedding response count or ordering did not match request")
        batch_vectors = [item.get("embedding", []) for item in items]
        if any(len(vector) != dimensions for vector in batch_vectors):
            raise RuntimeError(
                "Embedding API returned a vector with an unexpected dimension")
        vectors.extend(batch_vectors)

    return np.asarray(vectors, dtype=np.float32)
