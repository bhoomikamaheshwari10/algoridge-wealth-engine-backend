
import numpy as np
import pytest

from app.modules.module5_ai_explanations.rag.embeddings import (
    EmbeddingService,
    EmbeddingServiceError,
)


class FakeEmbeddingModel:
    def encode(
        self,
        texts,
        batch_size,
        convert_to_numpy,
        normalize_embeddings,
        show_progress_bar,
    ):
        assert batch_size == 32
        assert convert_to_numpy is True
        assert normalize_embeddings is True
        assert show_progress_bar is False

        return np.array([
            [1.0] + [0.0] * 383
            for _ in texts
        ])


def test_embed_texts_returns_normalized_vectors():
    service = EmbeddingService(model=FakeEmbeddingModel())

    vectors = service.embed_texts(["portfolio risk", "asset allocation"])

    assert len(vectors) == 2
    assert len(vectors[0]) == 384
    assert vectors[0][0] == 1.0
    assert sum(value ** 2 for value in vectors[0]) == pytest.approx(1.0)


def test_embed_query_returns_single_vector():
    service = EmbeddingService(model=FakeEmbeddingModel())

    vector = service.embed_query("Explain portfolio volatility")

    assert len(vector) == 384


def test_empty_text_list_returns_empty_list():
    service = EmbeddingService(model=FakeEmbeddingModel())

    assert service.embed_texts([]) == []


@pytest.mark.parametrize(
    "texts",
    [
        [""],
        ["valid text", "   "],
        [None],
    ],
)
def test_embed_texts_rejects_invalid_input(texts):
    service = EmbeddingService(model=FakeEmbeddingModel())

    with pytest.raises(ValueError):
        service.embed_texts(texts)


def test_embed_query_rejects_empty_input():
    service = EmbeddingService(model=FakeEmbeddingModel())

    with pytest.raises(ValueError):
        service.embed_query("   ")


def test_unexpected_vector_dimension_raises_error():
    class InvalidDimensionModel:
        def encode(self, *args, **kwargs):
            return np.array([[1.0, 2.0]])

    service = EmbeddingService(model=InvalidDimensionModel())

    with pytest.raises(EmbeddingServiceError):
        service.embed_texts(["test"])


def test_model_failure_raises_service_error():
    class BrokenModel:
        def encode(self, *args, **kwargs):
            raise RuntimeError("Model failed")

    service = EmbeddingService(model=BrokenModel())

    with pytest.raises(EmbeddingServiceError):
        service.embed_texts(["test"])
