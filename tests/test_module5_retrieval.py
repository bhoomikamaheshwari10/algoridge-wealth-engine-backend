
import pytest
from qdrant_client import QdrantClient

from app.modules.module5_ai_explanations.rag.retrieval import (
    FinancialKnowledgeStore,
    RetrievalServiceError,
)


class FakeEmbeddingService:
    def embed_texts(self, texts):
        return [self._vector(text) for text in texts]

    def embed_query(self, text):
        return self._vector(text)

    @staticmethod
    def _vector(text):
        vector = [0.0] * 384
        vector[0 if "risk" in text.lower() else 1] = 1.0
        return vector


@pytest.fixture
def knowledge_store(tmp_path):
    client = QdrantClient(path=str(tmp_path / "qdrant"))

    store = FinancialKnowledgeStore(
        embedding_service=FakeEmbeddingService(),
        client=client,
    )

    yield store

    store.close()


def sample_chunks():
    return [
        {
            "text": "Portfolio risk depends on volatility and asset correlation.",
            "source": "risk_guide.pdf",
            "page": 2,
            "file_type": "pdf",
            "chunk_index": 0,
        },
        {
            "text": "Asset allocation distributes investments across asset classes.",
            "source": "allocation.txt",
            "page": None,
            "file_type": "txt",
            "chunk_index": 0,
        },
    ]


def test_index_chunks_returns_indexed_count(knowledge_store):
    count = knowledge_store.index_chunks(sample_chunks())

    assert count == 2


def test_indexed_chunks_can_be_retrieved(knowledge_store):
    knowledge_store.index_chunks(sample_chunks())

    results = knowledge_store.search("Explain portfolio risk", limit=2)

    assert len(results) == 2
    assert results[0]["source"] == "risk_guide.pdf"
    assert results[0]["page"] == 2
    assert results[0]["score"] > 0


def test_repeated_indexing_does_not_create_duplicates(knowledge_store):
    chunks = sample_chunks()

    knowledge_store.index_chunks(chunks)
    knowledge_store.index_chunks(chunks)

    count = knowledge_store.client.count(
        collection_name=knowledge_store.collection_name,
        exact=True,
    )

    assert count.count == 2


def test_empty_chunks_return_zero(knowledge_store):
    assert knowledge_store.index_chunks([]) == 0


def test_invalid_chunk_text_is_rejected(knowledge_store):
    with pytest.raises(ValueError):
        knowledge_store.index_chunks([
            {"text": "   "}
        ])


@pytest.mark.parametrize("query", ["", "   ", None])
def test_invalid_search_query_is_rejected(knowledge_store, query):
    with pytest.raises(ValueError):
        knowledge_store.search(query)


def test_invalid_search_limit_is_rejected(knowledge_store):
    with pytest.raises(ValueError):
        knowledge_store.search("portfolio risk", limit=0)


def test_invalid_score_threshold_is_rejected(knowledge_store):
    with pytest.raises(ValueError):
        knowledge_store.search(
            "portfolio risk",
            score_threshold=2.0,
        )


def test_data_persists_after_reopening_qdrant(tmp_path):
    database_path = str(tmp_path / "persistent_qdrant")

    first_client = QdrantClient(path=database_path)

    first_store = FinancialKnowledgeStore(
        embedding_service=FakeEmbeddingService(),
        client=first_client,
    )

    first_store.index_chunks(sample_chunks())
    first_store.close()

    second_client = QdrantClient(path=database_path)

    second_store = FinancialKnowledgeStore(
        embedding_service=FakeEmbeddingService(),
        client=second_client,
    )

    try:
        results = second_store.search("portfolio risk", limit=1)

        assert len(results) == 1
        assert results[0]["source"] == "risk_guide.pdf"
    finally:
        second_store.close()


def test_embedding_failure_is_wrapped(knowledge_store):
    class BrokenEmbeddingService:
        def embed_texts(self, texts):
            raise RuntimeError("Embedding failed")

        def embed_query(self, text):
            raise RuntimeError("Embedding failed")

    store = FinancialKnowledgeStore(
        embedding_service=BrokenEmbeddingService(),
        client=knowledge_store.client,
    )

    with pytest.raises(RetrievalServiceError):
        store.index_chunks(sample_chunks())
