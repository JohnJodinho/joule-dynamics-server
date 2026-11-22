from unittest.mock import Mock

import services.embedding_service as embedding_service


def test_embed_texts_discovers_limit_and_batches_in_order(monkeypatch):
    embedding_service._model_info.cache_clear()
    monkeypatch.setattr(embedding_service,
                        "EMBEDDING_MODEL_API_KEY", "test-key")
    batches = []

    def fake_request(method, url, **kwargs):
        if url.endswith("/v1/models"):
            response = Mock()
            response.json.return_value = {
                "data": [{
                    "alias": "minilm-384-v1",
                    "dimensions": 384,
                    "max_input_texts": 8,
                }]
            }
            return response

        batch = kwargs["json"]["input"]
        batches.append(kwargs["json"])
        response = Mock()
        response.json.return_value = {
            "model": "minilm-384-v1",
            "dimensions": 384,
            "data": [
                {"index": index, "embedding": [float(index)] * 384}
                for index in reversed(range(len(batch)))
            ],
        }
        return response

    monkeypatch.setattr(embedding_service, "_request", fake_request)
    vectors = embedding_service.embed_texts(
        [f"text {index}" for index in range(9)], normalize_embeddings=True
    )
    embedding_service._model_info.cache_clear()

    assert vectors.shape == (9, 384)
    assert vectors[:, 0].tolist() == [float(index)
                                      for index in range(8)] + [0.0]
    assert [len(body["input"]) for body in batches] == [8, 1]
    assert all(body["model"] == "minilm-384-v1" for body in batches)
    assert all(body["normalize_embeddings"] for body in batches)


def test_embed_texts_rejects_unexpected_dimensions(monkeypatch):
    monkeypatch.setattr(
        embedding_service,
        "_model_info",
        lambda: {"alias": "minilm-384-v1",
                 "dimensions": 384, "max_input_texts": 8},
    )

    def fake_request(method, url, **kwargs):
        response = Mock()
        response.json.return_value = {
            "model": "minilm-384-v1",
            "dimensions": 768,
            "data": [],
        }
        return response

    monkeypatch.setattr(embedding_service, "_request", fake_request)

    import pytest
    with pytest.raises(RuntimeError, match="unexpected model or dimension"):
        embedding_service.embed_texts(["query"])


def test_embed_texts_rejects_blank_input_before_api_call(monkeypatch):
    def fail_if_called():
        raise AssertionError("model discovery should not run for blank input")

    monkeypatch.setattr(embedding_service, "_model_info", fail_if_called)

    import pytest
    with pytest.raises(ValueError, match="non-empty strings"):
        embedding_service.embed_texts([" "])
