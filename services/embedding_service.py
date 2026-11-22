"""Client for the authenticated remote embedding inference API."""

import random
import time
from functools import lru_cache
from typing import Sequence

import numpy as np
import requests

from config import EMBEDDING_API_BASE_URL, EMBEDDING_MODEL_API_KEY

MODEL_ALIAS = "minilm-384-v1"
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


@lru_cache(maxsize=1)
def _model_info() -> dict:
    if not EMBEDDING_MODEL_API_KEY:
        raise RuntimeError("EMBEDDING_MODEL_API_KEY is not configured")

    response = _request(
        _session.get,
        f"{EMBEDDING_API_BASE_URL}/v1/models",
        timeout=(5, 15),
    )
    models = response.json().get("data", [])
    for model in models:
        if model.get("alias") == MODEL_ALIAS:
            return model
    raise RuntimeError(f"Embedding API does not expose model {MODEL_ALIAS}")


def embed_texts(
    texts: str | Sequence[str],
    normalize_embeddings: bool = True,
) -> np.ndarray:
    """Embed one or more texts, splitting requests by the API's advertised limit."""
    if isinstance(texts, str):
        texts = [texts]
    texts = list(texts)
    if not texts:
        return np.empty((0, 384), dtype=np.float32)
    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("texts must contain non-empty strings")

    model_info = _model_info()
    batch_limit = int(model_info["max_input_texts"])
    dimensions = int(model_info["dimensions"])
    vectors = []

    for start in range(0, len(texts), batch_limit):
        batch = texts[start: start + batch_limit]
        response = _request(
            _session.post,
            f"{EMBEDDING_API_BASE_URL}/v1/embeddings",
            json={
                "model": MODEL_ALIAS,
                "input": batch,
                "normalize_embeddings": normalize_embeddings,
            },
            timeout=(5, 100),
        )
        result = response.json()
        if result.get("model") != MODEL_ALIAS or result.get("dimensions") != dimensions:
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
