"""Client for the authenticated remote embedding inference API.

Single model for every caller (Phase 7): bge-base-768-v1 (BGE), 768 dims,
served by the shared inference service. Every call sends input_type,
"query" for user queries and "document" for documents and ingest. A BGE
call without input_type is never sent: embed_texts raises instead.
"""

import json
import random
import time
from functools import lru_cache
from typing import Sequence

import numpy as np
import requests

import config
from config import EMBEDDING_API_BASE_URL, EMBEDDING_MODEL_API_KEY
# BGE rejects input longer than 2048 characters rather than truncating it,
# so callers must stay inside the limit. The client enforces it here.
_MAX_INPUT_CHARS = 2048
_VALID_INPUT_TYPES = ("query", "document")

_session = requests.Session()
_session.headers.update({
    "Authorization": f"Bearer {EMBEDDING_MODEL_API_KEY}",
    "Content-Type": "application/json",
})


def _request(method, url: str, **kwargs) -> requests.Response:
    for attempt in range(3):
        response = method(url, **kwargs)
        if response.status_code not in {429, 503, 504}:
            response.raise_for_status()
            return response
        if attempt == 2:
            response.raise_for_status()

        retry_after = response.headers.get("Retry-After")
        try:
            delay = min(float(retry_after), 30.0) if retry_after else 0.5 * \
                (2 ** attempt) + random.uniform(0, 0.25)
        except ValueError:
            delay = 0.5 * (2 ** attempt) + random.uniform(0, 0.25)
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


@lru_cache(maxsize=1)
def _model_info() -> dict:
    if not EMBEDDING_MODEL_API_KEY:
        raise RuntimeError("EMBEDDING_MODEL_API_KEY is not configured")

    response = _request(
        _session.get,
        f"{EMBEDDING_API_BASE_URL}/v1/models",
        timeout=10,
    )
    models = response.json().get("data", [])
    for model in models:
        if model.get("alias") == config.EMBEDDING_MODEL_ALIAS:
            return model
    raise RuntimeError(f"Embedding API does not expose model {config.EMBEDDING_MODEL_ALIAS}")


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
            timeout=10,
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
