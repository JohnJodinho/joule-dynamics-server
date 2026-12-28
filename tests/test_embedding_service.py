from unittest.mock import Mock

import pytest

import services.embedding_service as embedding_service


def _bge_model_info():
    return {"alias": "bge-base-768-v1",
            "dimensions": 768, "max_input_texts": 4}


def test_embed_texts_discovers_limit_and_batches_in_order(monkeypatch):
    embedding_service._model_info.cache_clear()
    monkeypatch.setattr(embedding_service,
                        "EMBEDDING_MODEL_API_KEY", "test-key")
    batches = []

    def fake_request(method, url, **kwargs):
        if url.endswith("/v1/models"):
            response = Mock()
            response.json.return_value = {"data": [_bge_model_info()]}
            return response

        batch = kwargs["json"]["input"]
        batches.append(kwargs["json"])
        response = Mock()
        response.json.return_value = {
            "model": "bge-base-768-v1",
            "dimensions": 768,
            "data": [
                {"index": index, "embedding": [float(index)] * 768}
                for index in reversed(range(len(batch)))
            ],
        }
        return response

    monkeypatch.setattr(embedding_service, "_request", fake_request)
    vectors = embedding_service.embed_texts(
        [f"text {index}" for index in range(9)],
        normalize_embeddings=True, input_type="query",
    )
    embedding_service._model_info.cache_clear()

    assert vectors.shape == (9, 768)
    # The fake returns the within-batch index as the embedding value, so
    # batches of [4, 4, 1] give [0, 1, 2, 3, 0, 1, 2, 3, 0], in order.
    assert vectors[:, 0].tolist() == [0.0, 1.0, 2.0, 3.0,
                                      0.0, 1.0, 2.0, 3.0, 0.0]
    assert [len(body["input"]) for body in batches] == [4, 4, 1]
    assert all(body["model"] == "bge-base-768-v1" for body in batches)
    assert all(body["normalize_embeddings"] for body in batches)
    assert all(body["input_type"] == "query" for body in batches)


def test_embed_texts_rejects_unexpected_dimensions(monkeypatch):
    monkeypatch.setattr(
        embedding_service,
        "_model_info",
        lambda: _bge_model_info(),
    )

    def fake_request(method, url, **kwargs):
        response = Mock()
        response.json.return_value = {
            "model": "bge-base-768-v1",
            "dimensions": 384,
            "data": [],
        }
        return response

    monkeypatch.setattr(embedding_service, "_request", fake_request)

    with pytest.raises(RuntimeError, match="unexpected model or dimension"):
        embedding_service.embed_texts(["query"], input_type="query")


def test_embed_texts_rejects_blank_input_before_api_call(monkeypatch):
    def fail_if_called():
        raise AssertionError("model discovery should not run for blank input")

    monkeypatch.setattr(embedding_service, "_model_info", fail_if_called)

    with pytest.raises(ValueError, match="non-empty strings"):
        embedding_service.embed_texts([" "], input_type="query")


def test_embed_texts_requires_input_type(monkeypatch):
    """A BGE call without input_type is never sent (RAG-05)."""
    def fail_if_called(*args, **kwargs):
        raise AssertionError("no request may be sent without input_type")

    monkeypatch.setattr(embedding_service, "_request", fail_if_called)
    monkeypatch.setattr(embedding_service, "_model_info", fail_if_called)

    with pytest.raises(ValueError, match="input_type is required"):
        embedding_service.embed_texts(["hello"])
    with pytest.raises(ValueError, match="input_type is required"):
        embedding_service.embed_texts(["hello"], input_type="text")


def test_embed_texts_empty_input_returns_768_dims():
    vectors = embedding_service.embed_texts([], input_type="query")
    assert vectors.shape == (0, 768)


def test_embed_texts_rejects_overlong_input(monkeypatch):
    monkeypatch.setattr(
        embedding_service, "_model_info", lambda: _bge_model_info())

    def fail_if_called(*args, **kwargs):
        raise AssertionError("no request may be sent for overlong input")

    monkeypatch.setattr(embedding_service, "_request", fail_if_called)

    with pytest.raises(ValueError, match="at most 2048 characters"):
        embedding_service.embed_texts(["x" * 2049], input_type="query")
